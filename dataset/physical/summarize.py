"""Count rollout outcomes per task and level from the per-worker index files.

    python dataset/physical/summarize.py [--dir cache/physical/rollouts] [--out results/physical/rollout_summary.json]
"""
import argparse, collections, json, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]


def load(d):
    rows = {}
    for f in sorted(pathlib.Path(d).glob("index_*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            rows[(r["suite"], r["level"], r["level_id"], r["rep"])] = r          # a rerun of the same rollout replaces the earlier line
    return list(rows.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "cache/physical/rollouts"))
    ap.add_argument("--out")
    a = ap.parse_args()
    rows = load(a.dir)
    by = collections.defaultdict(collections.Counter)
    for r in rows:
        by[(r["suite"], r["level"], r["level_id"], r["task"])][r["outcome"]] += 1
        by[("ALL", r["level"], -1, "")][r["outcome"]] += 1
    print(f"{'suite':26s} L id {'n':>4s} {'contact':>8s} {'success':>8s} {'timeout':>8s}  task")
    for k in sorted(by, key=lambda k: (k[0] == "ALL", k)):
        c = by[k]; n = sum(c.values())
        print(f"{k[0]:26s} {k[1]} {k[2]:2d} {n:4d} {c['contact']:8d} {c['success']:8d} {c['timeout']:8d}  {k[3][:60]}")
    secs = [r["seconds"] for r in rows]
    if secs: print(f"{len(rows)} rollouts, mean {sum(secs) / len(secs):.0f}s each")
    if a.out:
        pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(a.out).write_text(json.dumps([dict(suite=k[0], level=k[1], level_id=k[2], task=k[3], **v) for k, v in by.items()], indent=1))


if __name__ == "__main__":
    main()
