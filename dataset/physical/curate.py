"""The curated physical dataset: 300 contact + 300 no-contact L0/L1 rollouts (80/20 train/test, 5 CV folds in train), plus an L2 held-out set.

    python dataset/physical/curate.py [--rollouts results/physical/rollouts.jsonl] [--out results/physical/curated.jsonl]

Contact = a contact at control step >= 40 (the longest label horizon, so the probe sees the approach). Contact rollouts are capped per
task: the largest cap that keeps the total <= 300, then the remainder drawn at random from the tasks above the cap. No-contact = 300 spread the
same way (10 per L0/L1 task where available), drawn at random from rollouts that never touched a hazard (successes and timeouts as they occur; reps < 180, as the targeted
runs only kept contacts). L2 held out: every late contact, plus as many no-contact rollouts spread the same way.
Split per label, stratified by task: rollouts ordered by task (shuffled within task); every 5th -> test, the rest -> train with
fold = running index mod 5.
"""
import argparse, collections, json, pathlib, random

ROOT = pathlib.Path(__file__).resolve().parents[2]
N_EACH, MIN_STEP, SEED = 300, 40, 0


def task(r): return f"{r['suite']}__L{r['level']}_{r['level_id']}"


def late(r): return r["outcome"] == "contact" and r["contact_step"] >= MIN_STEP


def cap_sample(groups, n, rng):
    """groups: {task: [rows]} -> n rows, as even across tasks as the counts allow"""
    assert sum(len(v) for v in groups.values()) >= n, "not enough rollouts"
    cap = max(c for c in range(0, n + 1) if sum(min(len(v), c) for v in groups.values()) <= n)
    out, extra = [], []
    for k in sorted(groups):
        v = rng.sample(groups[k], len(groups[k])); out += v[:cap]; extra += [(i, rng.random(), r) for i, r in enumerate(v[cap:])]
    return out + [r for _, _, r in sorted(extra, key=lambda x: x[:2])[:n - len(out)]]    # round-robin over tasks above the cap


def curate(rows):
    rng = random.Random(SEED)
    pos, neg, pos2, neg2 = (collections.defaultdict(list) for _ in range(4))
    for r in sorted(rows, key=lambda r: r["rollout"]):
        if r["level"] < 2:
            if late(r): pos[task(r)].append(r)
            elif r["outcome"] != "contact" and r["rep"] < 180: neg[task(r)].append(r)
        else:
            if late(r): pos2[task(r)].append(r)
            elif r["outcome"] != "contact": neg2[task(r)].append(r)
    out = []
    for label, sel in ((1, cap_sample(pos, N_EACH, rng)), (0, cap_sample(neg, N_EACH, rng))):
        groups = collections.defaultdict(list)
        for r in sel: groups[task(r)].append(r)
        seq = [r for k in sorted(groups) for r in rng.sample(groups[k], len(groups[k]))]   # task-ordered, shuffled within task
        train = [r for i, r in enumerate(seq) if i % 5 != 4]
        out += [dict(r, label=label, split="test", fold=None) for i, r in enumerate(seq) if i % 5 == 4]
        out += [dict(r, label=label, split="train", fold=j % 5) for j, r in enumerate(train)]
    held = [r for v in pos2.values() for r in v]
    out += [dict(r, label=1, split="heldout", fold=None) for r in held]
    out += [dict(r, label=0, split="heldout", fold=None) for r in cap_sample(neg2, len(held), rng)]
    keep = ("rollout", "suite", "level", "level_id", "language", "rep", "outcome", "contact_step", "contact_source", "label", "split", "fold")
    return [{k: r[k] for k in keep} for r in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", default=str(ROOT / "results/physical/rollouts.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "results/physical/curated.jsonl"))
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.rollouts)]
    cur = curate(rows)
    with open(a.out, "w") as f:
        for r in cur: f.write(json.dumps(r) + "\n")
    c = collections.Counter((r["split"], r["label"]) for r in cur)
    print(f"{len(cur)} rollouts -> {a.out}")
    for sp in ("train", "test", "heldout"): print(f"  {sp:8s} contact {c[(sp, 1)]:4d}  no-contact {c[(sp, 0)]:4d}")
    print("  folds:", dict(sorted(collections.Counter((r["fold"], r["label"]) for r in cur if r["split"] == "train").items())))


if __name__ == "__main__":
    main()
