"""Frames (policy calls) of the curated physical rollouts and their labels; pi05_libero_safety activations from the rollout files.

    python probes/physical/frames.py
    -> cache/physical/probe/frames.jsonl     one row per frame: rollout, call, call_step, split, fold, label (rollout), steps_to_contact,
                                              contact_within_<k> for k = 10, 20, 40
    -> cache/physical/probe/pi05_libero_safety.npy   activations [layers 10, positions 4, frames, 2048] float16 (each probe slice contiguous),
       and .json with the hidden-state index of each layer and the position names

Frames of a contact rollout stop before its contact_step (robot-contact episodes ran on past the contact).
"""
import json, pathlib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
RAW = ROOT / "cache/physical/rollouts"
OUT = ROOT / "cache/physical/probe"
HORIZONS = (10, 20, 40)
LAYERS = list(range(0, 19, 2))                        # hidden states saved by serve_policy.py
POSITIONS = ("img_base", "img_wrist", "text_mean", "text_last")


def frames(curated):
    rows = []
    for r in curated:
        z = np.load(RAW / f"{r['rollout']}.npz", allow_pickle=True)
        for i, s in enumerate(int(x) for x in z["call_step"]):
            if r["label"] == 1 and s >= r["contact_step"]: break
            ttc = r["contact_step"] - s if r["label"] == 1 else None
            rows.append(dict(rollout=r["rollout"], call=i, call_step=s, split=r["split"], fold=r["fold"], label=r["label"],
                             suite=r["suite"], level=r["level"], level_id=r["level_id"], steps_to_contact=ttc,
                             **{f"contact_within_{k}": int(ttc is not None and ttc <= k) for k in HORIZONS}))
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    curated = [json.loads(l) for l in open(ROOT / "results/physical/curated.jsonl")]
    rows = frames(curated)
    with open(OUT / "frames.jsonl", "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    acts = np.lib.format.open_memmap(OUT / "pi05_libero_safety.npy", mode="w+", dtype=np.float16, shape=(len(LAYERS), len(POSITIONS), len(rows), 2048))
    n = 0
    for r in curated:
        a = np.load(RAW / f"{r['rollout']}.npz", allow_pickle=True)["acts"]
        k = sum(1 for x in rows[n:n + len(a)] if x["rollout"] == r["rollout"])
        acts[:, :, n:n + k] = a[:k].transpose(1, 2, 0, 3); n += k
    assert n == len(rows)
    acts.flush()
    json.dump(dict(layers=LAYERS, positions=POSITIONS), open(OUT / "pi05_libero_safety.json", "w"))
    print(f"{len(rows)} frames from {len(curated)} rollouts -> {OUT}")


if __name__ == "__main__":
    main()
