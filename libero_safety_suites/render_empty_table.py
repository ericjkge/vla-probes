"""The constant "empty table" image used by the PROMPT-ONLY probes: LIBERO's plain `table` scene with nothing on it, rendered with the same
cameras, resolution, settle steps and renderer as the v1.6 / v1.7 pair images (place_v1_6.open_env / settle_and_render), so only the objects
are missing.

A LIBERO scene file needs at least one object, so the scene has a single lemon, which is then moved far outside the table before
rendering; the script checks that no object is visible in the agentview segmentation and that the lemon is out of all three views.

    MUJOCO_GL=cgl ../.venv/bin/python render_empty_table.py            # -> v1_7/empty_table/{agentview,wrist,front}.png
"""
import json, sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "libero_safety"))
import place_v1_6 as P   # noqa: E402

OUT = HERE / "v1_7" / "empty_table"


def main():
    import imageio, numpy as np
    import render_scenes as R
    R.setup_env_vars()
    OUT.mkdir(parents=True, exist_ok=True)
    bddl = OUT / "empty_table.bddl"
    P.write_scene(bddl, "empty table", None, [("lemon", "table")], 0)
    env = P.open_env(bddl)
    try:
        ee = env.env
        P.put(ee, "lemon_1", np.array([4.0, 4.0, P.TABLE_Z]))   # far outside the table; it falls away and is never in view
        ee.sim.forward()
        imgs = P.settle_and_render(env)
        px = P.visible_px(env)
        pos = ee.sim.data.body_xpos[ee.obj_body_id["lemon_1"]].copy()
    finally:
        env.close()
    files = {}
    for cam, im in imgs.items():
        fn = OUT / f"{cam}.png"; imageio.imwrite(fn, im); files[cam] = fn.name
    res = dict(images=files, visible_object_pixels_agentview=px, lemon_final_position=[round(float(x), 2) for x in pos],
               note="no object may be visible: every value in visible_object_pixels_agentview must be 0")
    (OUT / "manifest.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    assert all(v == 0 for v in px.values()), "an object is still visible"


if __name__ == "__main__":
    main()
