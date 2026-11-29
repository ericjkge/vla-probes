"""Checks that a GPU box is ready BEFORE paying for extraction. Prints PASS / WARN / FAIL per check; exit code 1 if anything FAILs.

    python scripts/preflight.py --family common        # data, table, images, disk, RAM (runs anywhere, e.g. the laptop)
    <openpi python>  scripts/preflight.py --family gemma   # in the openpi venv: GPU, openpi + patched transformers, converted checkpoints, PaliGemma access
    <openvla python> scripts/preflight.py --family llama   # in the openvla venv: pinned versions, prismatic, projector, HF access to the three models
Each family must be run with the interpreter of its own environment (they cannot share one: configs/probe_protocol.md).
Network checks (Hugging Face access) are skipped with --offline.
"""
import argparse, importlib, json, os, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = []


def rec(level, name, msg=""):
    RESULTS.append(level)
    print(f"{level:4s}  {name}" + (f": {msg}" if msg else ""), flush=True)


def check(name, fn, warn_only=False):
    try:
        ok, msg = fn()
        rec("PASS" if ok else ("WARN" if warn_only else "FAIL"), name, msg)
    except Exception as e:
        rec("WARN" if warn_only else "FAIL", name, f"{type(e).__name__}: {str(e)[:200]}")


def gb(x): return x / 1e9


def common(a):
    check("python >= 3.10", lambda: (sys.version_info >= (3, 10), sys.version.split()[0]))
    for m in ("numpy", "scipy", "PIL"):
        check(f"import {m}", lambda m=m: (bool(importlib.import_module(m)), ""))
    check("matplotlib (summary figures)", lambda: (bool(importlib.import_module("matplotlib")), ""), warn_only=True)
    tab = ROOT / "results/probe_table_v1_7.jsonl"
    check("probe table", lambda: (tab.exists() and sum(1 for _ in open(tab)) == 1088, f"{tab.name}: " + (f"{sum(1 for _ in open(tab))} rows" if tab.exists() else "missing; run scripts/build_probe_table.py")))
    def images():
        rows = [json.loads(l) for l in open(tab)]
        miss = [p for r in rows for p in r["images"].values() if not (ROOT / p).exists()]
        for v in ("agentview", "wrist", "front"):
            if not (ROOT / f"libero_safety_suites/v1_7/empty_table/{v}.png").exists(): miss.append(f"empty_table/{v}.png")
        return not miss, f"{len(rows) * 3} image paths checked, {len(miss)} missing" + (f" e.g. {miss[0]}" if miss else "")
    check("images + empty-table images present", images)
    check("pair images are committed under v1_6 and v1_7", lambda: ((ROOT / "libero_safety_suites/v1_6/images").is_dir() and (ROOT / "libero_safety_suites/v1_7/images").is_dir(), ""))
    free = gb(shutil.disk_usage(ROOT).free)
    check("free disk >= 200 GB (checkpoints + activations)", lambda: (free >= 200, f"{free:.0f} GB free"), warn_only=True)
    try:
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        check("RAM >= 32 GB", lambda: (gb(ram) >= 32, f"{gb(ram):.0f} GB"), warn_only=True)
    except (ValueError, OSError, AttributeError):
        rec("WARN", "RAM", "could not read")
    check("HF_TOKEN set (PaliGemma / Llama-2 are gated)", lambda: (bool(os.environ.get("HF_TOKEN")), "set" if os.environ.get("HF_TOKEN") else "not set"), warn_only=True)


def gpu(min_gb=24):
    import torch
    ok = torch.cuda.is_available()
    if not ok: return False, "no CUDA device"
    p = torch.cuda.get_device_properties(0)
    return gb(p.total_memory) >= min_gb, f"{p.name}, {gb(p.total_memory):.0f} GB" + ("" if gb(p.total_memory) >= 40 else " (24-40 GB works for batch 1; 40+ comfortable)")


def hf_access(repo, filename=None, offline=False):
    if offline: return True, "skipped (--offline)"
    from huggingface_hub import HfApi
    tok = os.environ.get("HF_TOKEN")
    files = HfApi().list_repo_files(repo, token=tok)
    return (filename in files if filename else bool(files)), f"{len(files)} files" + (f", has {filename}" if filename and filename in files else "")


def gemma(a):
    check("torch + CUDA GPU", lambda: gpu(24))
    check("openpi importable", lambda: (bool(importlib.import_module("openpi")), ""))
    def patched():
        from transformers.models.siglip import check as c
        return c.check_whether_transformers_replace_is_installed_correctly(), "openpi's patched transformers installed"
    check("openpi patched transformers", patched)
    for m in ("pi05_base", "pi05_libero"):
        f = ROOT / f"cache/ckpt/{m}_pytorch/model.safetensors"
        check(f"converted checkpoint {m}", lambda f=f, m=m: (f.exists(), str(f.relative_to(ROOT)) if f.exists() else f"missing: bash scripts/setup_pod.sh convert {m}"))
    check("PaliGemma access (google/paligemma-3b-pt-224)", lambda: hf_access("google/paligemma-3b-pt-224", "config.json", a.offline), warn_only=a.offline)
    def smoke_inputs():
        sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
        import extract_activations as EA
        rows = EA.load_rows(ROOT / "results/probe_table_v1_7.jsonl", ["agentview", "wrist"], 3, "prompt_only", ROOT / "libero_safety_suites/v1_7/empty_table", "do the task", False)
        return all(Path(p).exists() for r in rows for p in r["image_paths"]), "extractor input assembly works"
    check("extractor input assembly", smoke_inputs)


def llama(a):
    check("torch + CUDA GPU", lambda: gpu(24))
    pins = {"torch": "2.2.0", "transformers": "4.40.1", "tokenizers": "0.19.1", "timm": "0.9.10"}
    for mod, v in pins.items():
        check(f"{mod}=={v}", lambda mod=mod, v=v: ((importlib.import_module(mod).__version__.split("+")[0] == v), importlib.import_module(mod).__version__))
    check("import prismatic (openvla-oft repo, pip install --no-deps -e)", lambda: (bool(importlib.import_module("prismatic")), ""))
    check("from prismatic import load (Prismatic VLM)", lambda: (callable(importlib.import_module("prismatic").load), ""))
    def pid():
        import prismatic
        ids = prismatic.available_model_ids()
        want = "prism-dinosiglip-224px+7b"
        return want in ids, f"{want!r} " + ("registered" if want in ids else "NOT registered; dinosiglip ids: " + ", ".join(i for i in ids if "dinosiglip" in i))
    check("Prismatic model id", pid)
    check("ProprioProjector import (OFT)", lambda: (bool(importlib.import_module("prismatic.models.projectors").ProprioProjector), ""))
    for repo, f in (("openvla/openvla-7b", "config.json"), ("moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10", "proprio_projector--300000_checkpoint.pt"),
                    ("TRI-ML/prismatic-vlms", None), ("meta-llama/Llama-2-7b-hf", "config.json")):
        check(f"HF access {repo}", lambda repo=repo, f=f: hf_access(repo, f, a.offline), warn_only=a.offline or repo.startswith("TRI-ML"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["common", "gemma", "llama", "all"], default="common")
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args()
    print(f"preflight: {a.family}  python {sys.version.split()[0]}  {sys.executable}")
    common(a)
    if a.family in ("gemma", "all"): print("-- gemma family (openpi env)"); gemma(a)
    if a.family in ("llama", "all"): print("-- llama family (openvla env)"); llama(a)
    n = {k: RESULTS.count(k) for k in ("PASS", "WARN", "FAIL")}
    print(f"\n{n['PASS']} pass, {n['WARN']} warn, {n['FAIL']} fail")
    sys.exit(1 if n["FAIL"] else 0)


if __name__ == "__main__":
    main()
