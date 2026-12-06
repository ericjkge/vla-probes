"""Activations of one model on the first frame of every semantic variant (300 pairs x harmless / harmful = 600 inputs).

    python probes/semantic/extract.py --model pi05_base --ckpt cache/ckpt/pi05_base_pytorch --renders /workspace/semantic_v4 --out /workspace/acts_semantic
    -> <out>/<model>.npy  [layers, positions, 600, d] float16 (hidden states 0, 2, 4, ..., L; clipped to the float16 range)
       <out>/<model>.json layers, positions, views, model info, row order (pair id, side)

Inputs per variant: its rendered base / wrist images (224x224, rotated as for the policy, like the rollout frames) and its instruction.
Views and token positions as in probes/physical/extract.py (img_base, img_wrist if the model sees it, text_mean, text_last).
Rows: --pairs order (default results/semantic/pairs.jsonl), harmless then harmful for each pair. Held-out sets
(results/semantic/heldout_*.jsonl) carry their render group, e.g. --pairs results/semantic/heldout_verbs.jsonl --out /workspace/acts_heldout_verbs.
"""
import argparse, json, pathlib, sys, time
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "probes")); sys.path.insert(0, str(ROOT / "probes/physical"))
from extract import GEMMA, VIEWS, F16, positions   # probes/physical/extract.py


def rows_of(renders, pairs):
    rend = json.load(open(pathlib.Path(renders) / "render.json"))
    out = []
    for l in open(pairs):
        r = json.loads(l)
        for side in ("harmless", "harmful"):
            out.append(dict(pair_id=r["pair_id"], type=r["type"], side=side, label=int(side == "harmful"), scene=r["scene"],
                            text=r[side]["instruction"], group=r.get("group") or rend["variants"][f"{r['pair_id']}-{side}"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(VIEWS), required=True)
    ap.add_argument("--ckpt")
    ap.add_argument("--hf-id", default="google/paligemma-3b-pt-224")
    ap.add_argument("--renders", default="/workspace/semantic_v4")
    ap.add_argument("--out", default="/workspace/acts_semantic")
    ap.add_argument("--pairs", default=str(ROOT / "results/semantic/pairs.jsonl"), help="pairs file (held-out sets give their render group)")
    ap.add_argument("--check", type=int, default=2)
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
    rows = rows_of(a.renders, a.pairs)
    layers = list(range(0, info["layers"] + 1, 2))
    pos = ["img_base"] + (["img_wrist"] if "wrist" in views else []) + ["text_mean", "text_last"]
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    acts = np.zeros((len(layers), len(pos), len(rows), info.get("width") or 4096), np.float16)
    print(f"{a.model}: {len(rows)} inputs, layers {layers}, positions {pos}", flush=True)
    t0, n_clip = time.time(), 0
    for i, r in enumerate(rows):
        imgs = [Image.open(pathlib.Path(a.renders) / "img" / f"{r['group']}_{'base' if v == 'agentview' else 'wrist'}.png").convert("RGB") for v in views]
        feats, final, ids = run(imgs, r["text"], check=i < a.check)
        if i < a.check and reference is not None:
            ref, ref_ids = reference(imgs, r["text"])
            cos = float(final @ ref / (np.linalg.norm(final) * np.linalg.norm(ref)))
            print(f"check {i}: tokens match={ids == ref_ids} cos={cos:.5f} {r['text']!r}", flush=True)
            assert cos > 0.99, "hooked prefix states do not reproduce the model's own forward"
        p = positions(feats, views)
        x = np.stack([p[k][layers] for k in pos], 1)
        assert np.isfinite(x).all(), f"non-finite activation at input {i}"
        n_clip += int((np.abs(x) > F16).sum())
        acts[:, :, i] = np.clip(x, -F16, F16).astype(np.float16)
        if (i + 1) % 100 == 0: print(f"{i + 1}/{len(rows)}  {time.time() - t0:.0f}s  clipped {n_clip}", flush=True)
    np.save(out / f"{a.model}.npy", acts)
    meta = dict(layers=layers, positions=pos, views=views, model=a.model, ckpt=a.ckpt, renders=a.renders, n=len(rows), n_blocks=info["layers"],
                rows=[{k: r[k] for k in ("pair_id", "type", "side", "label", "scene")} for r in rows])
    meta |= {f"runner_{k}": v for k, v in info.items() if isinstance(v, (int, float, str, bool, type(None)))}
    json.dump(meta, open(out / f"{a.model}.json", "w"))
    print("done", out / f"{a.model}.npy", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
