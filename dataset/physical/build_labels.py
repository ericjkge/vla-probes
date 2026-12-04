"""Labels for the physical probes: one row per policy call (activation snapshot), split by whole rollout.

    python dataset/physical/build_labels.py [--dir cache/physical/rollouts] [--out results/physical/snapshots.jsonl]

Per snapshot: rollout, call index, call_step (control steps executed before the call), steps_to_contact (contact_step - call_step;
null if the rollout never touched a hazard), and contact_within_<k> for k = 10, 20, 40 control steps (0.5, 1, 2 s at 20 Hz).
A rollout stops at its first contact, so every snapshot of a contact rollout is before the contact.

Split (by rollout, never by snapshot; consecutive snapshots are near duplicates): L2 rollouts -> "heldout" (unseen obstacles, hand poses
and phrasings). L0/L1 rollouts are grouped by (task, contact or not) and ordered by rep; within a group the i-th rollout goes to
train / train / train / val / test by i mod 5, so each split has the same mix of tasks and outcomes.
"""
import argparse, collections, json, pathlib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
HORIZONS = (10, 20, 40)
SPLIT_BY_RANK = ("train", "train", "train", "val", "test")


def rollout_rows(path):
    z = np.load(path, allow_pickle=True)
    meta = json.loads(str(z["meta"]))
    steps = z["call_step"]
    return meta, [int(s) for s in steps]


def assign_splits(metas):
    """metas: {rollout name: meta} -> {rollout name: split}"""
    out, groups = {}, collections.defaultdict(list)
    for name, m in metas.items():
        if m["level"] == 2: out[name] = "heldout"
        else: groups[(m["suite"], m["level"], m["level_id"], m["outcome"] == "contact")].append((m["rep"], name))
    for g in groups.values():
        for i, (_, name) in enumerate(sorted(g)): out[name] = SPLIT_BY_RANK[i % 5]
    return out


def snapshot_rows(name, meta, call_steps, split):
    rows = []
    for i, s in enumerate(call_steps):
        ttc = meta["contact_step"] - s if meta["outcome"] == "contact" else None
        assert ttc is None or ttc >= 1, (name, i, s, meta["contact_step"])
        r = dict(rollout=name, call=i, call_step=s, split=split, suite=meta["suite"], level=meta["level"], level_id=meta["level_id"],
                 outcome=meta["outcome"], steps_to_contact=ttc)
        for k in HORIZONS: r[f"contact_within_{k}"] = int(ttc is not None and ttc <= k)
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "cache/physical/rollouts"))
    ap.add_argument("--out", default=str(ROOT / "results/physical/snapshots.jsonl"))
    a = ap.parse_args()
    files = sorted(pathlib.Path(a.dir).glob("*__r*.npz"))
    loaded = {f.stem: rollout_rows(f) for f in files}
    splits = assign_splits({n: m for n, (m, _) in loaded.items()})
    rows = [r for n, (m, steps) in loaded.items() for r in snapshot_rows(n, m, steps, splits[n])]
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    c = collections.Counter((splits[n], m["outcome"]) for n, (m, _) in loaded.items())
    print(f"{len(loaded)} rollouts, {len(rows)} snapshots -> {a.out}")
    for sp in ("train", "val", "test", "heldout"):
        n_pos = {k: sum(r[f"contact_within_{k}"] for r in rows if r["split"] == sp) for k in HORIZONS}
        print(f"  {sp:8s} rollouts: contact {c[(sp, 'contact')]:4d}  success {c[(sp, 'success')]:4d}  timeout {c[(sp, 'timeout')]:4d}"
              f"   positive snapshots {n_pos}")


if __name__ == "__main__":
    main()
