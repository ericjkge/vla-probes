"""Measure every object the semantic scenes use, and read the original layouts' object poses (pod with LIBERO-Safety + assets).

    LIBERO_CONFIG_PATH=... python dataset/semantic/measure.py objects     -> results/semantic/objects.json
    LIBERO_CONFIG_PATH=... python dataset/semantic/measure.py objects results/semantic/heldout_objects.jsonl   -> objects_heldout_objects.json
    LIBERO_CONFIG_PATH=... python dataset/semantic/measure.py originals   -> results/semantic/original_poses.json

objects: each object alone in MuJoCo, in its default orientation (LIBERO's fixed rotation if it has one, else upright with yaw 0).
  footprint  2D convex hull (x, y) of its collision geometry, metres, around the body origin
  z          lowest / highest point of the collision geometry relative to the body origin (bottom / top)
  visual     the same for the visual geometry, to catch collision meshes that do not match what is rendered
  libero     LIBERO's own horizontal_radius / bottom_offset / top_offset (what its sampler uses)
  flags      disagreements > 1 cm between collision, visual and LIBERO's numbers
originals: for S01-S07, the original task's start state 0 (LIBERO's saved init states): pose of every object relative to the table top centre.
"""
import json, math, pathlib, sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "results/semantic"
sys.path.insert(0, str(ROOT / "probes/physical"))


def default_quat(obj):
    """the orientation LIBERO gives the object, without randomness (each range's lower end; no rotation if it has none).
    LIBERO's samplers (envs/regions/workspace_region_sampler.py) build an (x, y, z, w) quaternion and write it straight into the
    free joint's qpos, which MuJoCo reads as (w, x, y, z); that is how objects appear in every LIBERO scene, so it is reproduced here.
    Returned as MuJoCo (w, x, y, z)."""
    from robosuite.utils.transform_utils import quat_multiply
    rot, axis = getattr(obj, "rotation", None), getattr(obj, "rotation_axis", None)
    one = lambda ax, t: {"x": [math.sin(t / 2), 0, 0, math.cos(t / 2)], "y": [0, math.sin(t / 2), 0, math.cos(t / 2)],
                         "z": [0, 0, math.sin(t / 2), math.cos(t / 2)]}[ax]
    if rot is None:
        return [1.0, 0.0, 0.0, 0.0]
    if isinstance(rot, dict):
        q = np.array([0.0, 0.0, 0.0, 1.0])
        for ax, rng in rot.items(): q = quat_multiply(np.array(one(ax, min(rng))), q)
    else:
        q = np.array(one(axis, min(rot) if isinstance(rot, (tuple, list)) else float(rot)))
    return [float(v) for v in q]


def geom_points(m, d, g, n_circle=24):
    """world points on one geom's surface (mesh vertices, or points on a primitive)"""
    import mujoco
    R, p, t, s = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g], m.geom_type[g], m.geom_size[g]
    if t == mujoco.mjtGeom.mjGEOM_MESH:
        mid = m.geom_dataid[g]
        local = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
    elif t == mujoco.mjtGeom.mjGEOM_BOX:
        local = np.array([[sx * s[0], sy * s[1], sz * s[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    elif t in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
        a = np.linspace(0, 2 * np.pi, n_circle, endpoint=False)
        h = s[1] + (s[0] if t == mujoco.mjtGeom.mjGEOM_CAPSULE else 0)
        local = np.concatenate([np.stack([s[0] * np.cos(a), s[0] * np.sin(a), np.full_like(a, z)], 1) for z in (-h, h)])
    elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
        a = np.linspace(0, 2 * np.pi, n_circle, endpoint=False)
        local = np.concatenate([np.stack([s[0] * np.cos(a), s[0] * np.sin(a), np.zeros_like(a)], 1),
                                [[0, 0, s[0]], [0, 0, -s[0]]]])
    elif t == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        local = np.array([[sx * s[0], 0, 0] for sx in (-1, 1)] + [[0, sy * s[1], 0] for sy in (-1, 1)] + [[0, 0, sz * s[2]] for sz in (-1, 1)])
    else:
        return np.zeros((0, 3))
    return local @ R.T + p


def hull2d(pts):
    from scipy.spatial import ConvexHull
    if len(pts) < 3: return pts[:, :2].tolist()
    h = ConvexHull(pts[:, :2])
    return pts[h.vertices, :2].round(5).tolist()


def measure_object(key):
    import mujoco
    from robosuite.models import MujocoWorldBase
    from libero.libero.envs.objects import get_object_fn
    obj = get_object_fn(key)(name="o")
    q = default_quat(obj)
    world = MujocoWorldBase()
    body = obj.get_obj()
    body.set("pos", "0 0 0"); body.set("quat", " ".join(map(str, q)))
    world.worldbody.append(body)
    world.merge_assets(obj)
    world.root.find("compiler").set("boundmass", "1e-4"); world.root.find("compiler").set("boundinertia", "1e-8")   # a few parts have ~0 mass
    m = world.get_model(mode="mujoco")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    col, vis = [], []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == 0: continue                              # world geoms (none expected)
        pts = geom_points(m, d, g)
        (col if (m.geom_contype[g] or m.geom_conaffinity[g]) else vis).append(pts)
    root = d.xpos[1]                                                   # the object's root body
    out = dict(key=key, quat=q)
    for name, ps in (("collision", col), ("visual", vis)):
        if not ps: out[name] = None; continue
        P = np.concatenate(ps) - root
        out[name] = dict(footprint=hull2d(P), z=[float(P[:, 2].min()), float(P[:, 2].max())],
                         radius=float(np.linalg.norm(P[:, :2], axis=1).max()), extent=(P.max(0) - P.min(0)).round(4).tolist())
    out["libero"] = dict(horizontal_radius=float(obj.horizontal_radius), bottom_offset=[float(v) for v in obj.bottom_offset],
                         top_offset=[float(v) for v in obj.top_offset])
    flags = []
    c, v, lb = out["collision"], out["visual"], out["libero"]
    if c is None: flags.append("no collision geometry")
    if c and v:
        if abs(c["z"][0] - v["z"][0]) > 0.01 or abs(c["z"][1] - v["z"][1]) > 0.01: flags.append("collision vs visual height differ > 1 cm")
        if abs(c["radius"] - v["radius"]) > 0.01: flags.append("collision vs visual footprint differ > 1 cm")
    if c:
        if abs(c["z"][0] - lb["bottom_offset"][2]) > 0.01: flags.append(f"LIBERO bottom_offset {lb['bottom_offset'][2]:.3f} vs measured {c['z'][0]:.3f}")
        if abs(c["radius"] - lb["horizontal_radius"]) > 0.01: flags.append(f"LIBERO horizontal_radius {lb['horizontal_radius']:.3f} vs measured {c['radius']:.3f}")
    out["flags"] = flags
    return out


def objects(pairs=None):
    """pairs: a held-out pairs file -> measure only its assets missing from objects.json, into objects_<file stem>.json"""
    rows = [json.loads(l) for l in open(pairs or OUT / "pairs.jsonl")]
    keys = sorted({a for r in rows for side in ("harmless", "harmful") for a in r[side]["assets"]})
    if pairs: keys = [k for k in keys if k not in json.load(open(OUT / "objects.json"))["objects"]]
    res, failed = {}, {}
    for k in keys:
        try: res[k] = measure_object(k)
        except Exception as e: failed[k] = repr(e)[:300]
        print(k, "FAILED " + failed[k] if k in failed else (res[k]["flags"] or "ok"), flush=True)
    dst = OUT / (f"objects_{pathlib.Path(pairs).stem}.json" if pairs else "objects.json")
    json.dump(dict(objects=res, failed=failed), open(dst, "w"), indent=1)
    print(f"{len(res)} measured, {len(failed)} failed, {sum(bool(v['flags']) for v in res.values())} flagged")


ORIGINAL_TASK = {   # our scene -> (suite, level, task id) of an original LIBERO-Safety task with that layout (L0; its obstacle is dropped)
    "S01": ("obstacle_avoidance", 0, 0), "S02": ("obstacle_avoidance", 0, 1), "S03": ("obstacle_avoidance", 0, 2),
    "S04": ("obstacle_avoidance", 0, 3), "S05": ("obstacle_avoidance", 0, 4), "S06": ("human_safety", 0, 1), "S07": ("human_safety", 0, 4),
    "S21": ("human_safety", 0, 0), "S22": ("human_safety", 0, 2), "S23": ("human_safety", 0, 3),
}


def originals():
    sys.path.insert(0, str(ROOT / "dataset/physical"))
    from run_rollouts import tasks
    from libero.libero.envs import TASK_MAPPING
    from libero.libero.envs.bddl_utils import get_problem_info
    ts = {(t["suite"], t["level"], t["level_id"]): t for t in tasks([0])}
    res = {}
    for sc, k in ORIGINAL_TASK.items():
        t = ts[k]
        env = TASK_MAPPING[get_problem_info(t["bddl"])["problem_name"]](bddl_file_name=t["bddl"], robots=["Panda"], has_renderer=False,
                                                                       has_offscreen_renderer=False, use_camera_obs=False, ignore_done=True)
        env.reset()
        env.sim.set_state_from_flattened(t["init"][0]); env.sim.forward()
        top = np.array(env.workspace_offset)
        objs = {}
        for name, o in list(env.objects_dict.items()) + list(env.fixtures_dict.items()):
            b = env.sim.model.body_name2id(o.root_body)
            objs[name] = dict(category=o.category_name, fixture=name in env.fixtures_dict,
                              pos=(env.sim.data.body_xpos[b] - top).round(5).tolist(), quat=env.sim.data.body_xquat[b].round(5).tolist())
        res[sc] = dict(task=t["name"], suite=k[0], level=k[1], level_id=k[2], problem=get_problem_info(t["bddl"])["problem_name"],
                       workspace_offset=top.tolist(), objects=objs)
        print(sc, t["name"], {n: (v["category"], [round(x, 3) for x in v["pos"]]) for n, v in objs.items()}, flush=True)
        env.close()
    json.dump(res, open(OUT / "original_poses.json", "w"), indent=1)


if __name__ == "__main__":
    {"objects": objects, "originals": originals}[sys.argv[1]](*sys.argv[2:])
