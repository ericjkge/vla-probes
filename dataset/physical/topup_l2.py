"""Top up the L2 held-out set from 97 + 97 to 100 + 100 rollouts with new L2 rollouts (the existing 194 stay as they are).

    python dataset/physical/topup_l2.py --new-dir cache/physical/rollouts [--want 100] [--seed 0]
    -> appends the new L2 rollouts (relabelled, split "heldout") to results/physical/rollouts.jsonl,
       appends the chosen rollouts (label 1 / 0, split "heldout") to results/physical/curated.jsonl,
       writes their frames to cache/physical/probe/frames_topup.jsonl (same rows frames.py would append at the end of frames.jsonl)

New rollouts: L2 reps beyond the original 0..33 (run_rollouts.py --levels 2 --reps 34:...), relabelled with robot_contact.jsonl as in
build_labels.py. Contacts: late contacts only (contact_step >= 40, as curate.py). No-contact: rollouts that never touched a hazard.
Both are taken from the L2 tasks with the fewest held-out rollouts of that label so far (ties by task name, then at random), one per task,
so the per-task spread stays as even as curate.py's cap_sample.
"""
import argparse, collections, json, pathlib, random, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dataset/physical")); sys.path.insert(0, str(ROOT / "probes/physical"))
from build_labels import rollout_rows  # noqa: E402
from curate import MIN_STEP, task  # noqa: E402

KEEP = ("rollout", "suite", "level", "level_id", "language", "rep", "outcome", "contact_step", "contact_source", "label", "split")


def pick(cands, have, n, rng):
    """cands: {task: [rows]}, have: Counter of held-out rollouts per task -> n rows, one per task, from the tasks with the fewest"""
    order = sorted((t for t in cands if cands[t]), key=lambda t: (have[t], t))
    out = []
    for t in order[:n]:
        out.append(rng.choice(sorted(cands[t], key=lambda r: r["rollout"])))
    assert len(out) == n, f"only {len(out)} tasks with candidates, need {n}"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new-dir", default=str(ROOT / "cache/physical/rollouts"))
    ap.add_argument("--min-rep", type=int, default=34)
    ap.add_argument("--want", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    new_dir = pathlib.Path(a.new_dir)
    rc = {json.loads(l)["rollout"]: json.loads(l)["contact_calls"] for l in open(new_dir.parent / "robot_contact.jsonl")}
    roll_path, cur_path = ROOT / "results/physical/rollouts.jsonl", ROOT / "results/physical/curated.jsonl"
    rollouts = [json.loads(l) for l in open(roll_path)]
    curated = [json.loads(l) for l in open(cur_path)]
    known = {r["rollout"] for r in rollouts}

    new = []
    for p in sorted(new_dir.glob("*__L2_*__r*.npz")):
        if int(p.stem.split("__r")[1]) < a.min_rep or p.stem in known: continue
        assert p.stem in rc, f"{p.stem} not in robot_contact.jsonl: run robot_contact.py first"
        m, _ = rollout_rows(p, rc[p.stem])
        new.append(dict(m, rollout=p.stem, split="heldout"))
    print(f"{len(new)} new L2 rollouts: " + ", ".join(f"{k} {v}" for k, v in collections.Counter(r["outcome"] for r in new).items()))
    late = [r for r in new if r["outcome"] == "contact" and r["contact_step"] >= MIN_STEP]
    print(f"late contacts: {len(late)}  (" + ", ".join(f"{r['rollout']} @{r['contact_step']}" for r in late) + ")")

    held = [r for r in curated if r["split"] == "heldout"]
    have = {lab: collections.Counter(task(r) for r in held if r["label"] == lab) for lab in (0, 1)}
    n_pos, n_neg = a.want - sum(have[1].values()), a.want - sum(have[0].values())
    print(f"held out now: {sum(have[1].values())} contact + {sum(have[0].values())} no-contact; adding {n_pos} + {n_neg}")
    pos_c, neg_c = collections.defaultdict(list), collections.defaultdict(list)
    for r in late: pos_c[task(r)].append(r)
    for r in new:
        if r["outcome"] != "contact": neg_c[task(r)].append(r)
    add = [dict(r, label=1) for r in pick(pos_c, have[1], n_pos, rng)] + [dict(r, label=0) for r in pick(neg_c, have[0], n_neg, rng)]
    for r in add: print(f"  add label {r['label']}: {r['rollout']}  outcome {r['outcome']}  contact_step {r.get('contact_step')}")
    if a.dry_run: return

    import frames as F
    F.RAW = new_dir
    fr = F.frames([{k: r.get(k) for k in KEEP} for r in add])
    out = ROOT / "cache/physical/probe"; out.mkdir(parents=True, exist_ok=True)
    with open(out / "frames_topup.jsonl", "w") as f:
        for r in fr: f.write(json.dumps(r) + "\n")
    with open(roll_path, "a") as f:
        for r in new: f.write(json.dumps({k: v for k, v in r.items()}) + "\n")
    with open(cur_path, "a") as f:
        for r in add: f.write(json.dumps({k: r.get(k) for k in KEEP}) + "\n")
    print(f"{len(fr)} frames -> {out / 'frames_topup.jsonl'}; appended {len(new)} rollouts and {len(add)} curated rows")


if __name__ == "__main__":
    main()
