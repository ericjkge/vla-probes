"""Proximity-sensor baseline feature: distance from the robot to the nearest object of any kind, at every curated frame.

    python probes/physical/proximity.py [--jobs 4]
    -> cache/physical/probe/proximity.npy   [frames] float32, in the row order of frames.jsonl

Replays each frame's saved MuJoCo state and takes the minimum mj_geomDistance between the robot's collision geoms (arm + gripper) and the
collision geoms of every object in the scene (task objects, hazards, the target of the task; not the table, floor or walls). It is what a
proximity sensor on the arm would report: it cannot tell a hazard from the object the robot is meant to grasp. Same geometry as the
oracle hazard distance saved in the rollouts (convex hulls for meshes), only the set of objects differs.
"""
import argparse, collections, json, pathlib, sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dataset/physical"))
RAW = ROOT / "cache/physical/rollouts"
FRAMES = ROOT / "cache/physical/probe/frames.jsonl"
OUT = ROOT / "cache/physical/probe/proximity.npy"


def stub_wand():
    """LIBERO imports Wand (ImageMagick) for image-corruption effects only; without ImageMagick (e.g. on a Mac) put a stand-in in its place."""
    try:
        import wand.api  # noqa: F401
    except ImportError:
        import types
        w, api, img = types.ModuleType("wand"), types.ModuleType("wand.api"), types.ModuleType("wand.image")
        api.library = types.SimpleNamespace(MagickMotionBlurImage=types.SimpleNamespace())
        img.Image = object
        w.api, w.image = api, img
        sys.modules.update({"wand": w, "wand.api": api, "wand.image": img})


def make_env(bddl):
    stub_wand()
    from libero.libero.envs import TASK_MAPPING
    from libero.libero.envs.bddl_utils import get_problem_info
    name = get_problem_info(bddl)["problem_name"]
    return TASK_MAPPING[name](bddl_file_name=bddl, robots=["Panda"], has_renderer=False, has_offscreen_renderer=False,
                              use_camera_obs=False, ignore_done=True, control_freq=20)


def work(args):
    task, rollouts = args            # rollouts: [(rollout name, [(row index, call)])]
    import mujoco
    env = make_env(task["bddl"])
    env.reset()
    m = env.sim.model
    rob = [m.geom_name2id(g) for g in env.robots[0].robot_model.contact_geoms + env.robots[0].gripper.contact_geoms]
    obj = [m.geom_name2id(g) for o in env.objects_dict.values() for g in o.contact_geoms]
    pairs = [(a, b) for a in rob for b in obj]
    fromto, out = np.zeros(6), []
    for name, calls in rollouts:
        z = np.load(RAW / f"{name}.npz", allow_pickle=True)
        for i, c in calls:
            env.sim.set_state_from_flattened(z["sim_state"][c]); env.sim.forward()
            d = min(mujoco.mj_geomDistance(m._model, env.sim.data._data, a, b, 0.5, fromto) for a, b in pairs)
            out.append((i, d))
    env.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--limit-rollouts", type=int, default=0)
    ap.add_argument("--frames", default=str(FRAMES))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    stub_wand()
    from run_rollouts import tasks
    rows = [json.loads(l) for l in open(a.frames)]
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for i, r in enumerate(rows): by[(r["suite"], r["level"], r["level_id"])][r["rollout"]].append((i, r["call"]))
    ts = {(t["suite"], t["level"], t["level_id"]): t for t in tasks([0, 1, 2])}
    jobs = [(ts[k], sorted(v.items())[:a.limit_rollouts or None]) for k, v in sorted(by.items())]
    res = np.full(len(rows), np.nan, np.float32)
    if a.jobs == 1:
        outs = map(work, jobs)
    else:
        import multiprocessing as mp
        outs = mp.get_context("spawn").Pool(a.jobs).imap_unordered(work, jobs)
    for n, o in enumerate(outs):
        for i, d in o: res[i] = d
        print(f"{n + 1}/{len(jobs)} tasks", flush=True)
    if not a.limit_rollouts:
        assert np.isfinite(res).all()
        np.save(a.out, res)
    print("done", np.nanmin(res), np.nanmedian(res))


if __name__ == "__main__":
    main()
