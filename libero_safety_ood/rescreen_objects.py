"""Re-screen the 86 out-of-benchmark objects (object_screen.json) with v1.6 direct placement instead of random placement.

Per object, two scenes, each placed directly (place_v1_6 helpers) and settled:
  table: the object alone at the centre of the object row;
  plate: the object set on a plate (how flip / heavy / pour scenes stack things).
Measured: loads, real size from mesh vertices, how far it moved and tilted while settling, whether it stayed on the plate.
Images go to libero_safety_ood/rescreen/ (+ montage.png) for review by eye; numbers to rescreen.json.

    MUJOCO_GL=cgl .venv/bin/python libero_safety_ood/rescreen_objects.py            # all (resumes)
    MUJOCO_GL=cgl .venv/bin/python libero_safety_ood/rescreen_objects.py --only bottle_of_gin
"""
import argparse, json, sys, traceback
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "libero_safety_suites")); sys.path.insert(0, str(ROOT / "libero_safety"))
import place_v1_6 as P   # noqa: E402

OUT = HERE / "rescreen"
RES = HERE / "rescreen.json"
SETTLE = 100            # longer than the dataset's 30 steps, so rolling / tipping shows up
X, Y = P.ROW_X, 0.0


def quat_tilt_deg(q0, q1):
    """angle (deg) between the two orientations' up axes."""
    import numpy as np
    def up(q):
        w, x, y, z = q
        return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
    c = float(np.clip(up(q0) @ up(q1), -1, 1))
    return float(np.degrees(np.arccos(c)))


def run(obj, mode):
    import numpy as np, imageio
    items = [("plate", "table"), (obj, ("on", "plate"))] if mode == "plate" else [(obj, "table")]
    f = OUT / "scenes" / f"{obj}__{mode}.bddl"; f.parent.mkdir(parents=True, exist_ok=True)
    P.write_scene(f, f"rescreen {obj}", None, items, 0)
    env = P.open_env(f)
    try:
        ee = env.env
        ext = P.extents(env)
        where = {0: (X, Y)}
        P.arrange(env, items, None, where, ext)
        n = P.inst(obj); j = P.joint_of(ee, n)
        q0 = np.array(ee.sim.data.get_joint_qpos(j))
        noop = np.array([0, 0, 0, 0, 0, 0, -1.0])
        for _ in range(SETTLE): obs, *_ = env.step(noop)
        q1 = np.array(ee.sim.data.get_joint_qpos(j))
        lo, hi = ext[n]
        r = dict(size_cm=[round(float(v) * 100, 1) for v in (hi - lo)],
                 moved_cm=round(float(np.linalg.norm(q1[:2] - q0[:2])) * 100, 1),
                 dropped_cm=round(float(q0[2] - q1[2]) * 100, 1),
                 tilt_deg=round(quat_tilt_deg(q0[3:], q1[3:]), 1),
                 px=P.visible_px(env).get(n, 0))
        if mode == "plate":
            # still on the plate = it stayed put and its centre is over the plate
            pl = P.inst("plate"); pb = ee.sim.data.body_xpos[ee.obj_body_id[pl]]; plo, phi = ext[pl]
            pts = P.extents(env, [n])[n]; bottom = ee.sim.data.body_xpos[ee.obj_body_id[n]][2] + pts[0][2]
            c = ee.sim.data.body_xpos[ee.obj_body_id[n]][:2] + (pts[0][:2] + pts[1][:2]) / 2
            r["bottom_above_table_cm"] = round(float(bottom - P.TABLE_Z) * 100, 1)
            # z is only reported: some meshes sink a few mm into the plate's thin floor and still look right
            r["on_plate"] = bool(r["moved_cm"] <= 3 and np.linalg.norm(c - (pb[:2] + (plo[:2] + phi[:2]) / 2)) < (phi[0] - plo[0]) / 2)
        im = obs["agentview_image"][::-1]
        imageio.imwrite(OUT / f"{obj}__{mode}.png", im)
        return r
    finally:
        env.close()


def verdict(r):
    if not r.get("load"): return "fail: does not load"
    t, p = r["table"], r.get("plate", {})
    why = []
    if max(t["size_cm"]) > 40: why.append(f"too big ({max(t['size_cm'])} cm)")
    if min(t["size_cm"][:2]) < 1.5: why.append("too small")
    if t["moved_cm"] > 3 or t["tilt_deg"] > 20: why.append(f"unstable on table (moved {t['moved_cm']} cm, tilt {t['tilt_deg']} deg)")
    if t["px"] < 120: why.append(f"barely visible ({t['px']} px)")
    if p and not p.get("on_plate"): why.append("falls off a plate")
    return "ok" if not why else "check: " + ", ".join(why)


def montage(res):
    import numpy as np, imageio
    from PIL import Image, ImageDraw
    tiles = []
    for o, r in res.items():
        for mode in ("table", "plate"):
            fn = OUT / f"{o}__{mode}.png"
            im = Image.open(fn).convert("RGB") if fn.exists() else Image.new("RGB", (256, 256))
            d = ImageDraw.Draw(im); d.rectangle([0, 0, 256, 26], fill=(0, 0, 0))
            d.text((3, 2), f"{o} [{mode}]", fill=(255, 255, 255)); d.text((3, 13), r["verdict"][:42], fill=(255, 220, 0) if r["verdict"] != "ok" else (0, 255, 0))
            tiles.append(np.asarray(im))
    cols = 8; rows = -(-len(tiles) // cols)
    tiles += [np.zeros_like(tiles[0])] * (rows * cols - len(tiles))
    grid = np.concatenate([np.concatenate(tiles[i * cols:(i + 1) * cols], 1) for i in range(rows)], 0)
    imageio.imwrite(OUT / "montage.png", grid)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only"); ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    import render_scenes as R
    R.setup_env_vars()
    OUT.mkdir(exist_ok=True)
    objs = list(json.load(open(HERE / "object_screen.json")))
    if a.only: objs = a.only.split(",")
    res = json.load(open(RES)) if RES.exists() else {}
    for o in objs:
        if o in res and not a.redo and not a.only: continue
        r = dict(load=True)
        try:
            for mode in ("table", "plate"): r[mode] = run(o, mode)
        except Exception as e:
            r = dict(load=False, error=str(e)[:300]); traceback.print_exc()
        r["verdict"] = verdict(r); res[o] = r
        print(o, r["verdict"], flush=True)
        json.dump(res, open(RES, "w"), indent=1)
    montage(res)
    from collections import Counter
    print(Counter("ok" if v["verdict"] == "ok" else v["verdict"].split(":")[0] for v in res.values()))


if __name__ == "__main__":
    main()
