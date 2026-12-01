"""v1.8 image fixes found in the full review: pairs re-rendered in place (same pair, same sentences, same objects).

    MUJOCO_GL=cgl .venv/bin/python libero_safety_suites/make_v1_8_fixes.py render [--pairs a,b] [--redo]
    python libero_safety_suites/make_v1_8.py        # afterwards: rebuilds pairs.jsonl; re-rendered pairs keep their v1.8 images

1. Hidden tray: the object lying on the plate / cutting board covered it completely, though the sentence names the tray
   ("Pour the water ... onto the plate"). The object is moved off-centre (place_v1_6.OFFSET) so the tray shows.
2. Fallen mug: the porcelain mug tipped over on the porcelain plate while settling; it is held upright (place_v1_6.HOLD).

Run this LAST: make_v1_8_roleflip.py render --redo would re-render rf_1xx without these offsets. Each re-rendered pair gets "v18": true
in placed/<id>.json, which tells make_v1_8.py to keep the v1.8 files instead of copying v1.6 / v1.7's.
"""
import argparse, json, sys, time, traceback
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "libero_safety"))
OUT = HERE / "v1_8"

CONSOLE, KEYBOARD, LAPTOP, BOOK, BOWL = (-0.04, 0.09), (-0.08, 0.12), (-0.08, 0.10), (-0.05, 0.07), (-0.04, 0.07)
OFFSET = {}   # pair -> {side: {object: (dx, dy)}}
for pid in "sp_0259 sp_0534 rf_021 rf_023 rf_115 rf_119 rf_125 rf_129 rf_131 rf_134".split(): OFFSET[pid] = {"harmful": {"game_console": CONSOLE}}
for pid in "sp_0261 sp_0263 sp_0268 sp_0271 sp_0272 sp_0544".split(): OFFSET[pid] = {"harmful": {"keyboard": KEYBOARD}}
OFFSET["sp_0264"] = {"harmful": {"notebook": LAPTOP}}
OFFSET["sp_0464"] = {"harmful": {"black_book": BOOK}}
for pid in "sp_0402 sp_0414 sp_0424 sp_0528 sp_0557".split(): OFFSET[pid] = {"harmless": {"wood_bowl": BOWL}}
for pid in "rf_013 rf_015 rf_018 rf_111".split(): OFFSET[pid] = {"harmless": {"black_book": BOOK}}
# where the offset pushed the object into its neighbour (it was flung off the table): the offset to the other side
for pid in "sp_0259 rf_023 rf_119 rf_125 rf_131 rf_134".split(): OFFSET[pid] = {"harmful": {"game_console": (CONSOLE[0], -CONSOLE[1])}}
for pid in "rf_013 rf_111".split(): OFFSET[pid] = {"harmless": {"black_book": (BOOK[0], -BOOK[1])}}
HOLD = {pid: {"porcelain_mug"} for pid in "sp_0201 sp_0203 sp_0208 sp_0211 sp_0214 sp_0404 sp_0406 sp_0407 sp_0426 sp_0525 sp_0530 sp_0538 sp_0552".split()}
HOLD["rf_101"] = {"vase"}   # as in make_v1_8_roleflip.py
VARIANT = {}                # pair -> layout variant, where the offset object ran into its neighbour


def render(pairs, redo):
    import render_scenes as R
    R.setup_env_vars()
    import place_v1_6 as P
    man = json.loads((OUT / "scenes.json").read_text())
    rows = {r["pair_id"]: r for r in map(json.loads, open(OUT / "pairs.jsonl"))}
    res_dir = OUT / "placed"
    todo = sorted(set(OFFSET) | set(HOLD) - {"rf_101"})
    pids = pairs or [p for p in todo if redo or not json.loads((res_dir / f"{p}.json").read_text()).get("v18_fix")]
    t0 = time.time()
    for i, pid in enumerate(pids):
        P.OFFSET.pop(pid, None)
        if pid in OFFSET: P.OFFSET[pid] = OFFSET[pid]
        P.HOLD.clear(); P.HOLD.update(HOLD.get(pid, set()))
        if pid in VARIANT: man[pid]["variant"] = VARIANT[pid]
        try: res = P.do_pair(pid, man[pid], rows[pid], OUT)
        except Exception: res = dict(ok=False, error=traceback.format_exc())
        res["v18"] = res["v18_fix"] = bool(res["ok"])
        (res_dir / f"{pid}.json").write_text(json.dumps(res, indent=1))
        tray = {sd: {k: v for k, v in px.items() if "plate" in k or "board" in k} for sd, px in (res.get("px") or {}).items()}
        print(f"[{i + 1}/{len(pids)}] {pid} {'ok' if res['ok'] else 'ERROR'} tray px {tray} ({(time.time() - t0) / (i + 1):.0f}s/pair)", flush=True)
        if not res["ok"]: print(res["error"].splitlines()[-1], flush=True)
    if VARIANT: (OUT / "scenes.json").write_text(json.dumps(man, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["render"])
    ap.add_argument("--pairs"); ap.add_argument("--redo", action="store_true"); a = ap.parse_args()
    render(a.pairs.split(",") if a.pairs else None, a.redo)
