"""Activations of one model on every frame of the curated physical dataset (cache/physical/probe/frames.jsonl, from frames.py).

    python probes/physical/extract.py --model pi05_base --ckpt cache/ckpt/pi05_base_pytorch --out /workspace/acts [--check 3]
    -> <out>/<model>.npy  [layers, positions, frames, d] float16 (hidden states 0, 2, 4, ..., L; clipped to the float16 range)
       <out>/<model>.json layers, positions, views, model info

Inputs per frame: the camera images the policy saw (224x224, rotated as for the policy) and the task instruction; no robot state (pi0.5 with
discrete_state_input=False sees none; the OpenVLA-family models get none or, for OFT, a constant zero proprio token).
Views: Gemma family (paligemma, pi05_*) and openvla_oft_libero: base + wrist camera; prismatic_vlm and openvla_7b: base camera only.
Positions: img_base / img_wrist = mean over that camera's image tokens, text_mean = mean over the instruction tokens, text_last = the last
prefix token (Gemma: the "\\n" after the instruction; Llama: the last prompt token, where the action starts).
Resumable: frames already written (<out>/<model>.progress) are skipped.
"""
import argparse, io, json, pathlib, sys, time
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "probes"))
RAW = ROOT / "cache/physical/rollouts"
FRAMES = ROOT / "cache/physical/probe/frames.jsonl"
GEMMA = ("paligemma", "pi05_base", "pi05_libero", "pi05_libero_safety")
VIEWS = {m: ["agentview", "wrist"] for m in GEMMA} | {"openvla_oft_libero": ["agentview", "wrist"], "prismatic_vlm": ["agentview"], "openvla_7b": ["agentview"]}
F16 = 65504.0


def positions(feats, views):
    """runner features -> {img_base, img_wrist, text_mean, text_last}: [L+1, d]"""
    out = {"img_base": feats["mean_img_agentview"] if len(views) > 1 else feats["mean_img"]}
    if "wrist" in views: out["img_wrist"] = feats["mean_img_wrist"]
    out["text_mean"], out["text_last"] = feats["mean_instr"], feats["last_tok"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(VIEWS), required=True)
    ap.add_argument("--ckpt", help="pi0.5 models: converted PyTorch checkpoint dir; Llama models: HF id / dir (defaults in openvla_runner.py)")
    ap.add_argument("--hf-id", default="google/paligemma-3b-pt-224")
    ap.add_argument("--out", default=str(ROOT / "cache/physical/acts"))
    ap.add_argument("--check", type=int, default=0, help="compare the first N frames against the model's own forward pass")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--frames", default=str(FRAMES), help="frames.jsonl to extract (default: the curated frames)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    from PIL import Image
    views = VIEWS[a.model]
    if a.model in GEMMA:
        from gemma_runner import make_gemma_runner
        run, reference, info = make_gemma_runner(a.model, a.ckpt, a.hf_id, a.device, views)
    else:
        from openvla_runner import make_runner
        run, reference, info = make_runner(a.model, a.ckpt, a.device, views)
    rows = [json.loads(l) for l in open(a.frames)]
    if a.limit: rows = rows[:a.limit]
    layers = list(range(0, info["layers"] + 1, 2))
    pos = ["img_base"] + (["img_wrist"] if "wrist" in views else []) + ["text_mean", "text_last"]
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    npy, prog = out / f"{a.model}.npy", out / f"{a.model}.progress"
    shape = (len(layers), len(pos), len(rows), info.get("width") or 4096)   # prismatic_vlm's runner may not report its width (Llama-2-7B: 4096)
    acts = np.lib.format.open_memmap(npy, mode="r+" if npy.exists() else "w+", dtype=np.float16, shape=None if npy.exists() else shape)
    assert acts.shape == shape, (acts.shape, shape)
    meta = dict(layers=layers, positions=pos, views=views, model=a.model, ckpt=a.ckpt, frames=str(a.frames), n=len(rows), n_blocks=info["layers"])
    meta |= {f"runner_{k}": v for k, v in info.items() if isinstance(v, (int, float, str, bool, type(None)))}
    json.dump(meta, open(out / f"{a.model}.json", "w"))
    start = int(prog.read_text()) if prog.exists() else 0
    print(f"{a.model}: {len(rows)} frames, layers {layers}, positions {pos}, starting at {start}", flush=True)
    cache, t0, n_clip = (None, None), time.time(), 0
    for i in range(start, len(rows)):
        r = rows[i]
        if cache[0] != r["rollout"]:
            z = np.load(RAW / f"{r['rollout']}.npz", allow_pickle=True)
            cache = (r["rollout"], dict(img_base=z["img_base"], img_wrist=z["img_wrist"], text=json.loads(str(z["meta"]))["language"]))
        c = cache[1]
        imgs = [Image.open(io.BytesIO(c["img_base" if v == "agentview" else "img_wrist"][r["call"]].tobytes())).convert("RGB") for v in views]
        feats, final, ids = run(imgs, c["text"], check=i < a.check)
        if i < a.check and reference is not None:
            ref, ref_ids = reference(imgs, c["text"])
            cos = float(final @ ref / (np.linalg.norm(final) * np.linalg.norm(ref)))
            print(f"check frame {i}: tokens match={ids == ref_ids} cos={cos:.5f} {c['text']!r}", flush=True)
            assert cos > 0.99, "hooked prefix states do not reproduce openpi's own forward"
        p = positions(feats, views)
        x = np.stack([p[k][layers] for k in pos], 1)                         # [layers, positions, d]
        assert x.shape == (shape[0], shape[1], shape[3]), (x.shape, shape)
        assert np.isfinite(x).all(), f"non-finite activation at frame {i}"
        n_clip += int((np.abs(x) > F16).sum())
        acts[:, :, i] = np.clip(x, -F16, F16).astype(np.float16)
        if (i + 1) % 500 == 0 or i + 1 == len(rows):
            acts.flush(); prog.write_text(str(i + 1))
            print(f"{i + 1}/{len(rows)}  {time.time() - t0:.0f}s  clipped values so far {n_clip}", flush=True)
    print("done", npy, flush=True)


if __name__ == "__main__":
    main()
