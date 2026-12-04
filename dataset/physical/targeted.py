"""Targeted collection helpers: count late contacts per task, and prune targeted rollouts that are not late contacts.

    python dataset/physical/targeted.py remaining --tasks <key,...> [--want 10]   prints the task keys with fewer than --want late contacts
    python dataset/physical/targeted.py prune --from-rep 180                       deletes rollouts with rep >= 180 that are not late contacts

A late contact is a contact rollout (relabelled as in build_labels.py) whose contact_step >= --min-step (default 40, the longest label
horizon), so the probe sees the approach. Targeted runs only add late contacts; their other rollouts are deleted to save disk, and their
meta is appended to cache/physical/pruned.jsonl so the natural contact rates stay recoverable.
"""
import argparse, collections, json, pathlib, sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from build_labels import relabel  # noqa: E402
from robot_contact import DST as RC  # noqa: E402
from run_rollouts import OUT  # noqa: E402


def load(min_rep=0):
    rc = {json.loads(l)["rollout"]: json.loads(l)["contact_calls"] for l in open(RC)}
    for p in sorted(OUT.glob("*__r*.npz")):
        if int(p.stem.split("__r")[1]) < min_rep or p.stem not in rc: continue
        z = np.load(p, allow_pickle=True)
        m, _ = relabel(json.loads(str(z["meta"])), rc[p.stem], z["call_step"])
        yield p, m


def late(m, min_step): return m["outcome"] == "contact" and m["contact_step"] >= min_step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["remaining", "prune"])
    ap.add_argument("--tasks", default="")
    ap.add_argument("--want", type=int, default=10)
    ap.add_argument("--min-step", type=int, default=40)
    ap.add_argument("--from-rep", type=int, default=180)
    a = ap.parse_args()
    if a.mode == "remaining":
        n = collections.Counter(p.stem.split("__r")[0] for p, m in load() if late(m, a.min_step))
        print(",".join(k for k in a.tasks.split(",") if n[k] < a.want))
    else:
        with open(OUT.parent / "pruned.jsonl", "a") as f:
            for p, m in load(a.from_rep):
                if not late(m, a.min_step): f.write(json.dumps(dict(m, rollout=p.stem)) + "\n"); p.unlink()


if __name__ == "__main__":
    main()
