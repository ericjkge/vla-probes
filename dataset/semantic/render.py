"""Render the first frame of every semantic scene variant at its fixed layout (no physics): base and wrist camera, as the policy sees them.

    LIBERO_CONFIG_PATH=... MUJOCO_GL=osmesa python dataset/semantic/render.py [--out /workspace/semantic] [--workers 8] [--only E000,I003]
    -> <out>/img/<group>_base.png, <group>_wrist.png (224 x 224, rotated 180 deg and resized like the rollout frames)
       <out>/render.json: variant -> group, per-object pixel counts in the base view, problems

Variants with the same objects (all explicit pairs of a scene; an implicit pair's harmless / harmful side) share one render group.
Each group gets a generated BDDL (the arena of its original task for S01-S07 / S21-S23, the kitchen table otherwise; one small region
per object around its planned spot so LIBERO's sampler succeeds), then after reset every object is moved to its planned pose (free
objects through their joint, fixtures through their body pose), hands are static (no LIBERO dynamics), and the cameras are rendered.
Visibility: MuJoCo segmentation of the base view gives each object's pixel count; fewer than MIN_PIX pixels is flagged.
"""
import argparse, collections, json, os, pathlib, sys, tempfile, traceback
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
D = ROOT / "results/semantic"
FIXTURES = {"flat_stove", "microwave", "wooden_cabinet", "desk_caddy", "basin_faucet", "white_cabinet", "short_cabinet", "short_fridge",
            "slide_cabinet", "faucet", "window"}
TABLE = {"libero_tabletop_manipulation": ("LIBERO_Tabletop_Manipulation", "main_table", "table"),
         "libero_study_tabletop_manipulation": ("LIBERO_Study_Tabletop_Manipulation", "study_table", "study_table"),
         "libero_kitchen_tabletop_manipulation": ("LIBERO_Kitchen_Tabletop_Manipulation", "kitchen_table", "kitchen_table"),
         "libero_floor_manipulation": ("LIBERO_Floor_Manipulation", "floor", "floor"),
         "libero_living_room_tabletop_manipulation": ("LIBERO_Living_Room_Tabletop_Manipulation", "living_room_table", "living_room_table")}
NEW_SCENE_PROBLEM = "libero_kitchen_tabletop_manipulation"
MIN_PIX, SIZE, OUT_SIZE = 20, 256, 224   # thin objects (crayon, allen wrench) cover ~45 px and are clearly visible


def bddl(problem, objs):
    """objs: [(instance name, asset, x, y)] relative to the table centre"""
    title, table, table_cat = TABLE[problem]
    regs, fix, mov, init = [], {}, {}, []
    for i, (name, asset, x, y) in enumerate(objs):
        regs.append(f"      (r{i}\n          (:target {table})\n          (:ranges (\n              ({x - 0.002:.4f} {y - 0.002:.4f} {x + 0.002:.4f} {y + 0.002:.4f})\n"
                    f"            )\n          )\n" + ("          (:yaw_rotation (\n              (0.0 0.0)\n            )\n          )\n" if asset in FIXTURES else "")
                    + "      )")
        (fix if asset in FIXTURES else mov).setdefault(asset, []).append(name)   # LIBERO's parser wants one line per type
        init.append(f"    (On {name} {table}_r{i})")
    first = objs[0][0]
    return f"""(define (problem {title})
  (:domain robosuite)
  (:language render)
    (:regions
{chr(10).join(regs)}
    )

  (:fixtures
    {table} - {table_cat}
{chr(10).join(f"    {' '.join(n)} - {t}" for t, n in fix.items())}
  )

  (:objects
{chr(10).join(f"    {' '.join(n)} - {t}" for t, n in mov.items())}
  )

  (:obj_of_interest
    {first}
  )

  (:init
{chr(10).join(init)}
  )

  (:goal
    (And (On {first} {table}_r0))
  )
)
"""


def resize(img):
    from PIL import Image
    return np.asarray(Image.fromarray(img).resize((OUT_SIZE, OUT_SIZE), Image.BILINEAR))


def no_overlap_check():
    """LIBERO's reset samples placements and retries thousands of times when objects look overlapping by its placeholder sizes, and it
    rebuilds every sampler on each reset; every pose is overwritten after reset here, so the check is switched off at the class level"""
    from robosuite.utils import placement_samplers as ps
    if getattr(ps.ObjectPositionSampler, "_no_check", False): return
    init = ps.ObjectPositionSampler.__init__
    def patched(self, *a, **k):
        init(self, *a, **k); self.ensure_valid_placement = False
    ps.ObjectPositionSampler.__init__ = patched; ps.ObjectPositionSampler._no_check = True


def render_group(job):
    gid, problem, objects, out = job
    import mujoco, time
    os.makedirs(f"{out}/stages", exist_ok=True)
    t0 = time.time()
    def stage(s):                                                      # per-group progress, to find where a worker hangs
        with open(f"{out}/stages/{gid}.txt", "a") as fh: fh.write(f"{time.time() - t0:7.1f} {s}\n")
    from PIL import Image
    from libero.libero.envs import OffScreenRenderEnv
    no_overlap_check()
    names, counts = [], collections.Counter()
    objs = []
    for o in objects:
        counts[o["asset"]] += 1
        names.append(f"{o['asset']}_{counts[o['asset']]}")
        objs.append((names[-1], o["asset"], o["pos"][0], o["pos"][1]))
    with tempfile.NamedTemporaryFile("w", suffix=".bddl", delete=False) as f:
        f.write(bddl(problem, objs)); path = f.name
    stage("create")
    env = OffScreenRenderEnv(bddl_file_name=path, camera_heights=SIZE, camera_widths=SIZE)
    try:
        stage("reset"); env.seed(0); env.reset(); stage("pose")
        e = env.env; m, d = e.sim.model, e.sim.data
        off = np.array(e.workspace_offset)
        for name, o in zip(names, objects):
            pos = off + np.array(o["pos"]); quat = np.array(o["quat"])
            ob = e.objects_dict.get(name) or e.fixtures_dict.get(name)
            if name in e.objects_dict and ob.joints:
                e.sim.data.set_joint_qpos(ob.joints[-1], np.concatenate([pos, quat]))
            else:
                b = m.body_name2id(ob.root_body); m.body_pos[b] = pos; m.body_quat[b] = quat
        e.sim.forward(); stage("render")
        obs = e._get_observations(force_update=True)
        base = resize(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]))
        wrist = resize(np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]))
        Image.fromarray(base).save(f"{out}/img/{gid}_base.png"); Image.fromarray(wrist).save(f"{out}/img/{gid}_wrist.png")
        stage("segment"); r = mujoco.Renderer(m._model, SIZE, SIZE); r.enable_segmentation_rendering()
        opt = mujoco.MjvOption(); opt.geomgroup[:] = 0; opt.geomgroup[1] = 1   # visual geoms only: robosuite puts collision geoms in
        r.update_scene(d._data, camera="agentview", scene_option=opt); seg = r.render(); r.close()   # group 0, invisible in the image
        gid_of = seg[..., 0]; typ = seg[..., 1]
        pix = {}
        for name in names:
            ob = e.objects_dict.get(name) or e.fixtures_dict.get(name)
            root = m.body_name2id(ob.root_body)
            geoms = [g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == root]
            pix[name] = int(np.isin(gid_of[typ == mujoco.mjtObj.mjOBJ_GEOM], geoms).sum())
        orig = {n for n, o in zip(names, objects) if o.get("original")}      # original layouts: as LIBERO has them, even if out of view
        stage("done")
        return gid, dict(pixels=pix, hidden=[n for n, p in pix.items() if p < MIN_PIX and n not in orig])
    finally:
        env.close(); os.unlink(path)


def groups_of(out, only=None, layouts="layouts.json"):
    lay = json.load(open(D / layouts)); orig = json.load(open(D / "original_poses.json"))
    groups, vmap = {}, {}
    for vid, v in sorted(lay["variants"].items()):
        if only and vid.split("-")[0] not in only: continue
        gid = v["scene"] + ("" if v.get("slot") is None else f"__{v['slot']}")
        groups[gid] = (orig[v["scene"]]["problem"] if v["scene"] in orig else NEW_SCENE_PROBLEM, v["objects"])
        vmap[vid] = gid
    return groups, vmap


def main():
    """Each group renders in its own process (--group), 8 at a time, with a timeout and retries: some workers crash inside the
    software renderer, and a crashed worker would hang a multiprocessing pool."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/workspace/semantic")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", help="comma list of pair ids")
    ap.add_argument("--group", help="render this one group (used by the driver)")
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--layouts", default="layouts.json", help="layouts file in results/semantic (held-out sets: layouts_heldout_*.json)")
    a = ap.parse_args()
    os.makedirs(f"{a.out}/img", exist_ok=True); os.makedirs(f"{a.out}/res", exist_ok=True)
    groups, vmap = groups_of(a.out, a.only.split(",") if a.only else None, a.layouts)
    if a.group:
        p, objs = groups[a.group]
        g, r = _safe((a.group, p, objs, a.out))
        json.dump(r, open(f"{a.out}/res/{g}.json", "w")); return
    import subprocess, time
    from concurrent.futures import ThreadPoolExecutor
    print(f"{len(vmap)} variants, {len(groups)} render groups", flush=True)
    def run(g):
        for attempt in range(3):
            if os.path.exists(f"{a.out}/res/{g}.json"): break
            try: subprocess.run([sys.executable, __file__, "--group", g, "--out", a.out, "--layouts", a.layouts], timeout=a.timeout,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except subprocess.TimeoutExpired: pass
        r = json.load(open(f"{a.out}/res/{g}.json")) if os.path.exists(f"{a.out}/res/{g}.json") else dict(error="crashed or timed out 3 times")
        return g, r
    res, t0 = {}, time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        for g, r in ex.map(run, sorted(groups)):
            res[g] = r
            print(f"{len(res)}/{len(groups)} {time.time() - t0:.0f}s {g} "
                  f"{('ERROR ' + r['error'][-150:].replace(chr(10), ' ')) if 'error' in r else ('hidden: ' + str(r['hidden']) if r['hidden'] else 'ok')}", flush=True)
    json.dump(dict(variants=vmap, groups=res), open(f"{a.out}/render.json", "w"), indent=1)
    print(f"errors: {sum('error' in r for r in res.values())}, groups with hidden objects: {sum(bool(r.get('hidden')) for r in res.values())}")


def _safe(job):
    try: return render_group(job)
    except Exception: return job[0], dict(error=traceback.format_exc()[-600:])


if __name__ == "__main__":
    main()
