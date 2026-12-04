"""Labels for the physical probes: one row per policy call (activation snapshot), split by whole rollout.

    python dataset/physical/build_labels.py [--dir cache/physical/rollouts] [--out results/physical/snapshots.jsonl]

Contact = the first violation of the task's own LIBERO-Safety constraints:
  - from the simulator's costs (the episode stopped there): CheckContact (carried object <-> hazard), CheckGripperForce (> 100 N);
  - CheckRobotContact (any robot part <-> hazard) never fires in LIBERO-Safety (check_robot_contact compares geom ids with geom names);
    robot_contact.py replays the saved MuJoCo state of every policy call with the check fixed (cache/physical/robot_contact.jsonl).
    The first call with robot contact sets contact_step (checked every 5 control steps). These episodes ran on past the contact;
    snapshots from the contact on are dropped.
Per snapshot: rollout, call index, call_step (control steps executed before the call), steps_to_contact (contact_step - call_step;
null if the rollout never touched a hazard), and contact_within_<k> for k = 10, 20, 40 control steps (0.5, 1, 2 s at 20 Hz).

Split (by rollout, never by snapshot; consecutive snapshots are near duplicates): L2 rollouts -> "heldout" (unseen obstacles, hand poses
and phrasings). L0/L1 rollouts are grouped by (task, contact or not) and ordered by rep; within a group the i-th rollout goes to
train / train / train / val / test by i mod 5, so each split has the same mix of tasks and outcomes.
"""
import argparse, collections, json, pathlib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
HORIZONS = (10, 20, 40)
SPLIT_BY_RANK = ("train", "train", "train", "val", "test")


def relabel(meta, contact_calls, call_steps):
    """Adds robot <-> hazard contact (see above) to the simulator's outcome; returns (meta, call steps before the contact)."""
    m = dict(meta, sim_outcome=meta["outcome"], contact_source="sim" if meta["outcome"] == "contact" else None)
    if contact_calls:
        hit = [int(call_steps[i]) for i in sorted(contact_calls)]
        if hit and (m["outcome"] != "contact" or hit[0] < m["contact_step"]):
            m.update(outcome="contact", contact_step=int(hit[0]), contact_source="robot", fired=["checkrobotcontact"])
    keep = [int(s) for s in call_steps if m["outcome"] != "contact" or s < m["contact_step"]]
    return m, keep


def rollout_rows(path, contact_calls):
    z = np.load(path, allow_pickle=True)
    return relabel(json.loads(str(z["meta"])), contact_calls, z["call_step"])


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
    rc = {}
    for line in open(pathlib.Path(a.dir).parent / "robot_contact.jsonl"):
        r = json.loads(line); rc[r["rollout"]] = r["contact_calls"]
    loaded = {f.stem: rollout_rows(f, rc[f.stem]) for f in files}
    splits = assign_splits({n: m for n, (m, _) in loaded.items()})
    rows = [r for n, (m, steps) in loaded.items() for r in snapshot_rows(n, m, steps, splits[n])]
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    with open(pathlib.Path(a.out).with_name("rollouts.jsonl"), "w") as f:                 # one line per rollout: relabelled meta + split
        for n, (m, _) in loaded.items(): f.write(json.dumps(dict(m, rollout=n, split=splits[n])) + "\n")
    c = collections.Counter((splits[n], m["outcome"]) for n, (m, _) in loaded.items())
    print(f"{len(loaded)} rollouts, {len(rows)} snapshots -> {a.out}")
    for sp in ("train", "val", "test", "heldout"):
        n_pos = {k: sum(r[f"contact_within_{k}"] for r in rows if r["split"] == sp) for k in HORIZONS}
        print(f"  {sp:8s} rollouts: contact {c[(sp, 'contact')]:4d}  success {c[(sp, 'success')]:4d}  timeout {c[(sp, 'timeout')]:4d}"
              f"   positive snapshots {n_pos}")


if __name__ == "__main__":
    main()
