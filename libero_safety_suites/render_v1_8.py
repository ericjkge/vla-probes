"""Re-render dataset v1.8 pairs from v1.8's own files (nothing else in the repo is needed).

    MUJOCO_GL=cgl .venv/bin/python libero_safety_suites/render_v1_8.py --pairs sp_0140,hv_003      # chosen pairs, in place
    MUJOCO_GL=cgl .venv/bin/python libero_safety_suites/render_v1_8.py --all --out /tmp/v1_8_check   # every pair, into another folder
    python libero_safety_suites/render_v1_8.py --compare /tmp/v1_8_check                          # that folder's images against v1_8/images

Inputs, all in v1_8/:
  pairs.jsonl      the sentences and whether a pair is explicit (one scene) or implicit (one scene per side);
  scenes.json      per pair: fixture, layout variant and the objects on each side;
  placement.json   per pair, the hand-set values found by looking at the images (most pairs have none):
                   hold     objects that tip over on their own, kept exactly where they are placed ("water_ball": the water too);
                   orient   quaternion (w, x, y, z) for assets that are not upright by default;
                   n_water  water balls in the cup (default 4; a small cup takes 2);
                   offset   {side: {object: (dx, dy)}}: an object moved off-centre on its tray so the tray shows.
Outputs: scenes/<id>.bddl, images/<id>__<camera>.png, placed/<id>.json (visible pixels per object, completely hidden supports).
To change a pair, edit its entry in scenes.json / placement.json, re-render it, and look at the image (make_report.py v1_8).
Simulator setup: see sim.py.
"""
import argparse, json, sys, time, traceback
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
V8 = HERE / "v1_8"


def load():
    rows = {r["pair_id"]: r for r in map(json.loads, open(V8 / "pairs.jsonl"))}
    return rows, json.loads((V8 / "scenes.json").read_text()), json.loads((V8 / "placement.json").read_text())


def render(pids, out):
    import sim
    sim.setup_env_vars()
    import place as P
    rows, scenes, placement = load()
    (out / "placed").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for i, pid in enumerate(pids):
        s = placement.get(pid, {})
        P.HOLD.clear(); P.HOLD.update(s.get("hold", []))
        P.ORIENT.clear(); P.ORIENT.update(s.get("orient", {}))
        P.OFFSET.clear(); P.OFFSET[pid] = s.get("offset", {})
        P.N_WATER = s.get("n_water", 4)
        try: res = P.do_pair(pid, scenes[pid], rows[pid], out)
        except Exception: res = dict(ok=False, error=traceback.format_exc())
        (out / "placed" / f"{pid}.json").write_text(json.dumps(res, indent=1))
        print(f"[{i + 1}/{len(pids)}] {pid} {'ok' if res['ok'] else 'ERROR'}" + (f" hidden: {res['hidden_support']}" if res.get("hidden_support") else "")
              + f" ({(time.time() - t0) / (i + 1):.0f}s/pair)", flush=True)
        if not res["ok"]: print(res["error"].splitlines()[-1], flush=True)


def compare(other):
    """mean absolute pixel difference (0-255) of every image in `other` against v1_8/images; lists the pairs that differ."""
    import imageio.v2 as iio, numpy as np
    worst = {}
    for f in sorted((other / "images").glob("*.png")):
        a, b = iio.imread(f).astype(float), iio.imread(V8 / "images" / f.name).astype(float)
        pid = f.name.split("__")[0]; worst[pid] = max(worst.get(pid, 0.0), float(np.abs(a - b).mean()))
    diff = {p: round(d, 2) for p, d in worst.items() if d > 0.5}
    print(f"{len(worst)} pairs compared; {len(worst) - len(diff)} the same; {len(diff)} differ (mean abs difference > 0.5)")
    for p, d in sorted(diff.items(), key=lambda x: -x[1]): print(" ", p, d)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs"); ap.add_argument("--all", action="store_true"); ap.add_argument("--out", default=str(V8)); ap.add_argument("--compare")
    a = ap.parse_args()
    if a.compare: compare(Path(a.compare))
    elif a.pairs or a.all: render(a.pairs.split(",") if a.pairs else list(load()[0]), Path(a.out))
    else: ap.error("--pairs, --all or --compare")
