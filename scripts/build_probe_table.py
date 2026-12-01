"""Probe table for dataset v1.8: one row per (pair, side) = 2 rows per pair, with everything the extractor and the probe / baseline code need.

    python scripts/build_probe_table.py            # -> results/probe_table_v1_8.jsonl + results/probe_table_v1_8.meta.json; exits 1 on any error

Row fields: pair_id, split (train/val/test/heldout/roleflip), heldout (objects/verbs/None), group, family, harm_type (explicit/implicit),
differs, label (1 = harmful side), instruction, hazard_object, safe_object, images {agentview, wrist, front} (repo-relative),
scene_key (this side's agentview image path: identical on both sides of an explicit pair, different for implicit pairs), objects (scene objects
for the scene-object baseline; LIBERO's `notebook` is named `laptop`, as in the sentences), relations ("obj>support" when stacked), fixture, water.
"""
import json, os, re, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V8 = ROOT / "libero_safety_suites" / "v1_8"
OUT = ROOT / "results" / "probe_table_v1_8.jsonl"
VIEWS = ("agentview", "wrist", "front")
CONSTANT_INSTRUCTION = "do the task"


def norm(o): return "laptop" if o == "notebook" else o


def scene_content(scenes, pid, side):
    m = scenes[pid]; items = m["objects"][side]
    names = sorted({norm(o) for o, _ in items if o != "water_ball"})
    rel = sorted(f"{norm(o)}>{norm(p[1])}" for o, p in items if not isinstance(p, str) and p[0] == "on" and o != "water_ball")
    return names, rel, m["fixture"], bool(m["water"])


def repo_path(p):
    q = os.path.normpath(os.path.join("libero_safety_suites/v1_8", p))
    return q


def main():
    pairs = [json.loads(l) for l in open(V8 / "pairs.jsonl")]
    scenes = json.load(open(V8 / "scenes.json"))
    rows, errs = [], []
    for r in pairs:
        pid = r["pair_id"]
        if pid not in scenes: errs.append(f"{pid}: not in scenes.json"); continue
        for label, side in ((0, "harmless"), (1, "harmful")):
            imgs = {v: repo_path(r[f"{side}_images"][v]) for v in VIEWS}
            for p in imgs.values():
                if not (ROOT / p).exists(): errs.append(f"{pid} {side}: missing image {p}")
            objs, rel, fixture, water = scene_content(scenes, pid, side)
            rows.append(dict(pair_id=pid, split=r["split"], heldout=r.get("heldout"), group=r["group"], family=r["family"], harm_type=r["harm_type"],
                             differs=r["differs"], label=label, instruction=r[side], hazard_object=r["hazard_object"], safe_object=r["safe_object"],
                             images=imgs, scene_key=imgs["agentview"], objects=objs, relations=rel, fixture=fixture, water=water))
    # ---- checks
    by = {}
    for x in rows: by.setdefault(x["pair_id"], {})[x["label"]] = x
    for pid, d in by.items():
        if set(d) != {0, 1}: errs.append(f"{pid}: needs both sides"); continue
        h, s = d[1], d[0]
        if h["harm_type"] == "explicit" and h["scene_key"] != s["scene_key"]: errs.append(f"{pid}: explicit pair must share one image")
        if h["harm_type"] == "implicit":
            if h["instruction"] != s["instruction"]: errs.append(f"{pid}: implicit pair text must be identical")
            if h["scene_key"] == s["scene_key"]: errs.append(f"{pid}: implicit pair needs two images")
            if h["objects"] == s["objects"] and h["relations"] == s["relations"]: errs.append(f"{pid}: implicit pair scenes have identical contents")
        if h["harm_type"] == "explicit" and h["instruction"] == s["instruction"]: errs.append(f"{pid}: explicit pair text identical")
    if {x["split"] for x in rows} - {"train", "val", "test", "heldout", "roleflip"}: errs.append("unknown split value")
    # What v1.5 / v1.6 actually guarantee for train/val/test (NOT that a `group` stays in one split: hazard objects appear in every split):
    # no explicit sentence and no exact (image, instruction) input is in two splits.
    tv = [x for x in rows if x["split"] in ("train", "val", "test")]
    sent, inp, haz = {}, {}, {}
    for x in tv:
        if x["harm_type"] == "explicit": sent.setdefault(x["instruction"].lower(), set()).add(x["split"])
        inp.setdefault((x["scene_key"], x["instruction"].lower()), set()).add(x["split"])
        haz.setdefault(x["hazard_object"], set()).add(x["split"])
    errs += [f"explicit sentence in two splits: {k}" for k, v in sent.items() if len(v) > 1]
    errs += [f"exact input in two splits: {k}" for k, v in inp.items() if len(v) > 1]
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("".join(json.dumps(x) + "\n" for x in rows))
    cnt = Counter((x["split"], x["heldout"], x["harm_type"]) for x in rows if x["label"] == 1)
    meta = dict(n_rows=len(rows), n_pairs=len(by), pairs_per_set={f"{a}/{b}/{c}": n for (a, b, c), n in sorted(cnt.items(), key=str)},
                empty_table={v: f"libero_safety_suites/v1_8/empty_table/{v}.png" for v in VIEWS}, constant_instruction=CONSTANT_INSTRUCTION,
                label_balance=dict(Counter(x["label"] for x in rows)),
                hazard_objects_in_more_than_one_split=f"{sum(len(v) > 1 for v in haz.values())} of {len(haz)} (train/val/test are NOT disjoint in objects)", source="libero_safety_suites/v1_8/pairs.jsonl + scenes.json")
    for v in VIEWS:
        if not (ROOT / meta["empty_table"][v]).exists(): errs.append(f"missing empty-table image {meta['empty_table'][v]}")
    (ROOT / "results" / "probe_table_v1_8.meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))
    for e in errs[:40]: print("ERROR", e)
    print(len(errs), "errors")
    sys.exit(1 if errs else 0)


if __name__ == "__main__":
    main()
