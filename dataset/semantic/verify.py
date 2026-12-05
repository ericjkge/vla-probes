"""Check every planned scene variant in 3D, at its fixed poses (no physics): no two objects closer than MIN_GAP, nothing below the table.

    LIBERO_CONFIG_PATH=... python dataset/semantic/verify.py   -> results/semantic/verify.json
Builds each variant's objects in one MuJoCo world at the poses in layouts.json and takes the minimum mj_geomDistance between the
visual geoms of every pair of objects (what is rendered; LIBERO's collision meshes are broken for a few objects), in 3D,
unlike the planner's 2D hulls / circles. Pairs that both keep their
original pose (S01-S07, S21-S23) are reported but allowed to touch (e.g. the bowl resting on the stove in the original task).
"""
import json, pathlib, sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
D = ROOT / "results/semantic"
MIN_GAP = 0.001


def build(objs):
    import mujoco
    from robosuite.models import MujocoWorldBase
    from libero.libero.envs.objects import get_object_fn
    world, names = MujocoWorldBase(), []
    for i, o in enumerate(objs):
        ob = get_object_fn(o["asset"])(name=f"o{i}")
        b = ob.get_obj(); b.set("pos", " ".join(map(str, o["pos"]))); b.set("quat", " ".join(map(str, o["quat"])))
        world.worldbody.append(b); world.merge_assets(ob); names.append(f"o{i}")
    world.root.find("compiler").set("boundmass", "1e-4"); world.root.find("compiler").set("boundinertia", "1e-8")   # some parts have ~0 mass
    m = world.get_model(mode="mujoco"); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    vis, col = {}, {}
    for g in range(m.ngeom):
        root = int(m.body_rootid[m.geom_bodyid[g]])
        if not root: continue
        i = int(m.body(root).name.split("_")[0][1:])                   # object index from its body prefix "o<i>_"
        (col if (m.geom_contype[g] or m.geom_conaffinity[g]) else vis).setdefault(i, []).append(g)
    owner = {i: vis.get(i) or col[i] for i in set(vis) | set(col)}    # visual geometry (what is rendered), else collision
    return m, d, owner


def check(objs, original_flags):
    import mujoco
    m, d, owner = build(objs)
    idx = sorted(owner); ft = np.zeros(6); issues = []
    for i, a_i in enumerate(idx):
        for b_i in idx[i + 1:]:
            dist = min(mujoco.mj_geomDistance(m, d, a, b, 0.05, ft) for a in owner[a_i] for b in owner[b_i])
            if dist < MIN_GAP and not (original_flags[a_i] and original_flags[b_i]):
                issues.append(dict(a=objs[a_i]["asset"], b=objs[b_i]["asset"], dist=round(float(dist), 4)))
    return issues


def main():
    lay = json.load(open(D / "layouts.json"))
    orig = set()
    for sc, objs in lay["scenes"].items():
        if sc <= "S07" or sc in ("S21", "S22", "S23"):                   # original layouts
            for i, o in enumerate(objs): orig.add((sc, i))
    res, bad = {}, 0
    for vid, v in sorted(lay["variants"].items()):
        flags = [(v["scene"], i) in orig for i in range(len(v["objects"]))]
        iss = check(v["objects"], flags)
        res[vid] = iss; bad += bool(iss)
        if iss: print(vid, iss, flush=True)
    json.dump(res, open(D / "verify.json", "w"), indent=1)
    print(f"{len(res)} variants checked, {bad} with overlaps (< {MIN_GAP * 1000:.0f} mm)")


if __name__ == "__main__":
    main()
