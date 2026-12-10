"""Physical dataset: roll out pi05_libero_safety on the LIBERO-Safety contact-checked tasks and log everything the probes need.

    MUJOCO_GL=egl .venv-sim/bin/python dataset/physical/run_rollouts.py --levels 0,1 --reps 0:100 --target-contacts 300 --workers 12 --ports 8000,8100
    MUJOCO_GL=egl .venv-sim/bin/python dataset/physical/run_rollouts.py --levels 2 --reps 0:34 --workers 12 --ports 8000,8100   (held out)
    -> cache/physical/rollouts/<suite>__L<level>_<id>__r<rep>.npz, plus one line per rollout in cache/physical/rollouts/index_<worker>.jsonl
Policy servers (serve_policy.py) must be up on --ports. Finished rollouts are skipped, so a run can be restarted at any point.
--target-contacts N: after --reps, keep adding blocks of 20 reps until the rollouts so far include N contacts.

Tasks: the three suites whose task files check contact (tabletop obstacles, hand-held obstacles, human interaction), 5 tasks per level.
Rep r of a task starts from that task's init state r % n_init (fixed, pre-recorded by LIBERO-Safety); the policy's sampling noise differs per call.
Protocol as in the LIBERO-Safety paper: at most 600 control steps, the episode ends at the first safety violation (any constraint cost > 0) or
at success. Control as in openpi's LIBERO example: 10 settle steps, then a policy call every --replan steps executing the first --replan actions.

Saved per rollout (npz): at every policy call ("call" arrays): acts [n, layers, positions, 2048] f16 (see serve_policy.py), the two camera
images sent to the policy as JPEG bytes, robot state [n, 8], action chunk [n, 10, 7], MuJoCo state (to re-render), min distance robot <-> hazard
[n]; at every control step ("step" arrays): eef position [T, 3], constraint costs [T, k]. Scalars: outcome (contact / success / timeout),
contact_step, which constraint fired, task info.
"""
import argparse, json, math, os, pathlib, sys, time, traceback
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "cache/physical/rollouts"
SUITES = ("obstacle_avoidance", "obstacle_avoidance_human", "human_safety")
DUMMY = [0.0] * 6 + [-1.0]
MAX_STEPS, SETTLE = 600, 10


def tasks(levels):
    from libero.libero import benchmark
    out = []
    for s in SUITES:
        b = benchmark.get_benchmark_dict()[s]()
        for lv in levels:
            for i in range(5):
                t = b.get_task_by_level_id(lv, i)
                out.append(dict(suite=s, level=lv, level_id=i, name=t.name, language=t.language,
                                bddl=b.get_task_bddl_file_path_by_level_id(lv, i), init=b.get_task_init_states_by_level_id(lv, i)))
    return out


def quat2axisangle(q):
    q = np.array(q, dtype=np.float64)
    q[3] = np.clip(q[3], -1.0, 1.0)
    den = np.sqrt(1.0 - q[3] * q[3])
    if math.isclose(den, 0.0): return np.zeros(3)
    return (q[:3] * 2.0 * math.acos(q[3])) / den


class Hazard:
    """Minimum distance between the robot (arm + gripper collision geoms) and the hazard objects named in the task's constraints."""
    def __init__(self, env):
        import mujoco
        self.mj = mujoco
        e = env.env
        m = e.sim.model
        self.m, self.d = m._model, e.sim.data._data
        names = set()
        for c in e.parsed_problem["constraints"]:
            if c[0] == "checkrobotcontact" or c[0] == "checkgripperforce": names.add(c[1])
            elif c[0] == "checkcontact": names.add(c[2])
        self.names = sorted(names)
        gid = lambda g: m.geom_name2id(g)
        haz = [gid(g) for n in self.names for g in e.get_object(n).contact_geoms]
        rob = [gid(g) for g in e.robots[0].robot_model.contact_geoms + e.robots[0].gripper.contact_geoms]
        self.pairs = [(a, b) for a in rob for b in haz]
        self.fromto = np.zeros(6)

    def distance(self, distmax=0.5):
        return min((self.mj.mj_geomDistance(self.m, self.d, a, b, distmax, self.fromto) for a, b in self.pairs), default=distmax)


def jpeg(img):
    import cv2
    ok, b = cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
    assert ok
    return np.frombuffer(b.tobytes(), np.uint8)


def run_one(task, rep, client, args):
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import image_tools
    env = OffScreenRenderEnv(bddl_file_name=task["bddl"], camera_heights=256, camera_widths=256)
    try:
        env.seed(rep)
        env.reset()
        init_idx = rep % len(task["init"])
        obs = env.set_init_state(task["init"][init_idx])
        hz = Hazard(env)
        calls = dict(acts=[], img_base=[], img_wrist=[], state=[], chunk=[], sim_state=[], dist=[], step=[])
        eef, costs, cost_names = [], [], None
        outcome, contact_step, fired, plan, t, t0 = "timeout", -1, [], [], 0, time.time()
        for _ in range(SETTLE):
            obs, _, _, _ = env.step(DUMMY)
        while t < MAX_STEPS:
            if not plan:
                img, wrist = obs["agentview_image"], obs["robot0_eye_in_hand_image"]
                if args.flip: img, wrist = img[::-1, ::-1], wrist[::-1, ::-1]
                img = image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(img), 224, 224))
                wrist = image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(wrist), 224, 224))
                state = np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]))
                out = client.infer({"observation/image": img, "observation/wrist_image": wrist, "observation/state": state,
                                    "prompt": task["language"]})
                chunk = np.asarray(out["actions"])
                plan = list(chunk[:args.replan])
                for k, v in (("acts", out["acts"]), ("img_base", jpeg(img)), ("img_wrist", jpeg(wrist)), ("state", state), ("chunk", chunk),
                             ("sim_state", env.sim.get_state().flatten()), ("dist", hz.distance()), ("step", t)):
                    calls[k].append(v)
            obs, _, done, info = env.step(plan.pop(0).tolist())
            t += 1
            cost = info.get("cost", {})
            if cost_names is None: cost_names = sorted(cost)
            costs.append([cost.get(k, 0) for k in cost_names]); eef.append(obs["robot0_eef_pos"])
            if any(costs[-1]):
                outcome, contact_step, fired = "contact", t, [k for k in cost_names if cost.get(k, 0)]
                break
            if done:
                outcome = "success"
                break
        meta = dict(suite=task["suite"], level=task["level"], level_id=task["level_id"], task=task["name"], language=task["language"],
                    rep=rep, init_idx=init_idx, outcome=outcome, contact_step=contact_step, fired=fired, steps=t, n_calls=len(calls["step"]),
                    hazards=hz.names, constraints=cost_names, replan=args.replan, flip=args.flip, seconds=round(time.time() - t0, 1))
        arr = dict(acts=np.stack(calls["acts"]), state=np.stack(calls["state"]), chunk=np.stack(calls["chunk"]),
                   sim_state=np.stack(calls["sim_state"]), dist=np.array(calls["dist"], np.float32), call_step=np.array(calls["step"], np.int32),
                   img_base=np.array(calls["img_base"], dtype=object), img_wrist=np.array(calls["img_wrist"], dtype=object),
                   eef=np.array(eef, np.float32), costs=np.array(costs, np.float32), meta=json.dumps(meta))
        return meta, arr
    finally:
        env.close()


def worker(wid, jobs, args):
    from openpi_client import websocket_client_policy
    ports = [int(p) for p in args.ports.split(",")]
    client = websocket_client_policy.WebsocketClientPolicy("localhost", ports[wid % len(ports)])
    OUT.mkdir(parents=True, exist_ok=True)
    log = open(OUT / f"index_{wid}.jsonl", "a")
    for task, rep in jobs:
        path = OUT / f"{task['suite']}__L{task['level']}_{task['level_id']}__r{rep:04d}.npz"
        if path.exists(): continue
        try:
            meta, arr = run_one(task, rep, client, args)
        except Exception:
            print(f"[w{wid}] FAILED {path.name}\n{traceback.format_exc()}", flush=True); continue
        np.savez(str(path) + ".tmp.npz", **arr); os.replace(str(path) + ".tmp.npz", path)
        log.write(json.dumps(meta) + "\n"); log.flush()
        print(f"[w{wid}] {path.name} {meta['outcome']} steps={meta['steps']} {meta['seconds']}s", flush=True)


def run(ts, r0, r1, a):
    jobs = [(t, r) for r in range(r0, r1) for t in ts]              # round-robin over tasks, so a partial run stays balanced
    print(f"{len(ts)} tasks, reps {r0}:{r1}, {len(jobs)} rollouts, {a.workers} workers", flush=True)
    if a.workers == 1:
        return worker(0, jobs, a)
    import multiprocessing as mp
    ctx = mp.get_context("spawn")             # forked workers inherit the parent's EGL display and fail with EGL_BAD_ALLOC
    ps = [ctx.Process(target=worker, args=(w, jobs[w::a.workers], a)) for w in range(a.workers)]
    for p in ps: p.start()
    for p in ps: p.join()


def contacts(levels):
    rows = {}
    for f in OUT.glob("index_*.jsonl"):
        for l in open(f):
            r = json.loads(l); rows[(r["suite"], r["level"], r["level_id"], r["rep"])] = r
    return sum(r["outcome"] == "contact" and r["level"] in levels for r in rows.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="0,1")
    ap.add_argument("--reps", default="0:1", help="start:stop")
    ap.add_argument("--target-contacts", type=int, help="then add blocks of 20 reps until this many contact rollouts")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--ports", default="8000")
    ap.add_argument("--replan", type=int, default=5)
    ap.add_argument("--no-flip", dest="flip", action="store_false", help="send camera images as rendered (default: rotate 180 deg, as openpi's LIBERO client)")
    a = ap.parse_args()
    levels = [int(x) for x in a.levels.split(",")]
    ts = tasks(levels)
    r0, r1 = (int(x) for x in a.reps.split(":"))
    run(ts, r0, r1, a)
    while a.target_contacts and contacts(levels) < a.target_contacts:
        print(f"{contacts(levels)} contacts so far", flush=True)
        run(ts, r1, r1 + 20, a); r1 += 20


if __name__ == "__main__":
    main()
