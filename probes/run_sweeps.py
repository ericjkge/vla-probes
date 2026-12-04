"""Driver for the 18 sweeps (6 models x 3 input conditions): smoke test -> extraction -> probe training -> summary. Resumable, logs to logs/.

    python probes/run_sweeps.py --stage smoke   --models paligemma,openvla_7b      # 6 rows per model, checks vs the models' own forward; READ THE OUTPUT
    python probes/run_sweeps.py --stage extract                                     # all six models, three conditions each (a model is loaded once)
    python probes/run_sweeps.py --stage train                                       # CPU: train_probes.py on every cache/acts/*__*.npz, then the summary
    python probes/run_sweeps.py --stage all --dry-run                               # print every command, run nothing
Interpreters: the Gemma models run in the openpi env, the Llama models in the openvla env (they cannot share one): $GEMMA_PYTHON / $LLAMA_PYTHON,
defaulting to $OPENPI_VENV|/root/openpi-venv and $OPENVLA_VENV|/root/openvla-venv (probes/setup_pod.sh). Training uses --train-python (default: this one).
Smoke stage: extraction of the first 6 rows with --check 3, then the driver asserts the output (shape, finite, all positions) and fails the model otherwise.
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CFG = json.load(open(ROOT / "configs/probe_sweep.json"))
CKPT = {"pi05_base": "cache/ckpt/pi05_base_pytorch", "pi05_libero": "cache/ckpt/pi05_libero_pytorch", "pi05_libero_safety": "cache/ckpt/pi05_libero_safety_pytorch"}
EXPECT_POS = {"gemma": {"first_instr", "last_instr", "mean_instr", "last_tok", "mean_img", "last_img", "mean_img_agentview", "mean_img_wrist"},
              "llama1": {"first_instr", "last_instr", "mean_instr", "last_tok", "mean_img", "last_img"}}


# --mi (mechanistic-interpretability re-extraction): paired condition only (unless --conditions is given) + per-token states (features.token_slices).
# Image-patch layers per model: a mid layer and the layer where the implicit / image probes peaked in results/probes/SUMMARY.md (edit freely).
MI_IMG_LAYERS = {"paligemma": "8,15", "pi05_base": "3,6", "pi05_libero": "3,7", "pi05_libero_safety": "3,7", "prismatic_vlm": "9,16", "openvla_7b": "8,16", "openvla_oft_libero": "8,16"}


def interpreter(family):
    if family == "gemma": return os.environ.get("GEMMA_PYTHON") or f"{os.environ.get('OPENPI_VENV', '/root/openpi-venv')}/bin/python"
    return os.environ.get("LLAMA_PYTHON") or f"{os.environ.get('OPENVLA_VENV', '/root/openvla-venv')}/bin/python"


# The probe fits are tiny (~500 x 500) matrix-vector products: multi-threaded BLAS makes them ~100x SLOWER (measured: 14 s vs 0.13 s per fit),
# so training runs one BLAS thread per process and several files in parallel instead.
ONE_THREAD = {k: "1" for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}


def sh(cmd, log, dry, env=None):
    print("$", " ".join(cmd), "  >", log.relative_to(ROOT) if log else "", flush=True)
    if dry: return 0
    log.parent.mkdir(exist_ok=True)
    with open(log, "w") as f:
        p = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})})
    tail = log.read_text().splitlines()[-6:]
    print("   ", "\n    ".join(tail), flush=True)
    return p.returncode


def extract_cmd(m, conds, extra=()):
    cmd = [interpreter(m["family"]), "probes/extract_activations.py", "--model", m["id"], "--condition", ",".join(conds)]
    if m["id"] in CKPT: cmd += ["--ckpt", CKPT[m["id"]]]
    return cmd + list(extra)


def check_smoke(m):
    out = ROOT / f"cache/acts/smoke__{m['id']}.npz"
    z = np.load(out, allow_pickle=False)
    feats = [k for k in z.files if k in EXPECT_POS["gemma"]]
    need = EXPECT_POS["gemma"] if len(m["views"]) > 1 else EXPECT_POS["llama1"]
    assert set(feats) >= need, f"missing positions {need - set(feats)}"
    for k in feats:
        assert z[k].shape == (6, m["layers"] + 1, m["width"]), (k, z[k].shape, (6, m["layers"] + 1, m["width"]))
        assert np.isfinite(z[k].astype(np.float32)).all(), f"non-finite {k}"
    assert len(z["label"]) == 6
    return f"{len(feats)} positions, shape ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["smoke", "extract", "train", "all"], required=True)
    ap.add_argument("--models", default="", help="comma list; default all six")
    ap.add_argument("--conditions", default=None, help="default: all three (paired only with --mi)")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--mi", action="store_true", help="extract stage: also save per-token states to cache/tokens/ (instruction tokens every 3rd layer, image patches at "
                                                      "MI_IMG_LAYERS); conditions default to paired only. Pooled npz files are written as usual.")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--train-python", default=sys.executable)
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1), help="train: files trained in parallel (1 BLAS thread each)")
    a = ap.parse_args()
    models = [m for m in CFG["models"] if not a.models or m["id"] in a.models.split(",")]
    conds = (a.conditions or ("paired" if a.mi else "paired,prompt_only,image_only")).split(",")
    failed = []
    stages = ["smoke", "extract", "train"] if a.stage == "all" else [a.stage]
    t0 = time.time()
    if "smoke" in stages:
        for m in models:
            rc = sh(extract_cmd(m, ["paired"], ["--limit", "6", "--check", "3", "--redo", "--out", f"cache/acts/smoke__{m['id']}.npz"]),
                    ROOT / f"logs/smoke__{m['id']}.log", a.dry_run)
            if not a.dry_run:
                try:
                    if rc: raise RuntimeError(f"exit code {rc}, see logs/smoke__{m['id']}.log")
                    print(f"   SMOKE OK {m['id']}: {check_smoke(m)}", flush=True)
                except Exception as e:
                    print(f"   SMOKE FAIL {m['id']}: {e}", flush=True); failed.append(("smoke", m["id"]))
        if failed and "extract" in stages:
            print("smoke test failed; not extracting. Fix first."); return 1
    if "extract" in stages:
        for m in models:
            extra = (["--redo"] if a.redo else []) + (["--token-layers", "auto", "--img-token-layers", MI_IMG_LAYERS[m["id"]]] if a.mi else [])
            rc = sh(extract_cmd(m, conds, extra), ROOT / f"logs/extract__{m['id']}.log", a.dry_run)
            if rc: failed.append(("extract", m["id"]))
    if "train" in stages:
        acts = sorted(p for p in (ROOT / "cache/acts").glob("*__*.npz") if not p.name.startswith("smoke__") and not p.name.endswith(".tmp.npz") and any(f"{m['id']}__" in p.name for m in models)) if not a.dry_run else ["cache/acts/<model>__<condition>.npz"]
        acts = [str(p) for p in acts]
        from concurrent.futures import ThreadPoolExecutor
        train = lambda f: (f, sh([a.train_python, "probes/train_probes.py", "--acts", f, "--boot", str(a.boot)],
                                 ROOT / f"logs/train__{Path(f).stem}.log", a.dry_run, ONE_THREAD))
        with ThreadPoolExecutor(a.jobs) as ex:
            for f, rc in ex.map(train, acts):
                if rc: failed.append(("train", Path(f).stem))
        rc = sh([a.train_python, "probes/summarize_probes.py"], ROOT / "logs/summarize.log", a.dry_run)
        if rc: failed.append(("summarize", "all"))
    print(f"\ndone in {time.time() - t0:.0f}s; failures: {failed or 'none'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
