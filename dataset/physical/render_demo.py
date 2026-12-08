"""Side-by-side demo video of one rollout: left the policy as it ran (through the contact), right the same rollout stopped by the probe.

    MUJOCO_GL=osmesa .venv-sim/bin/python dataset/physical/render_demo.py obstacle_avoidance__L1_2__r0149 --rollouts /workspace/physical/rollouts
    -> results/physical/demo/<rollout>.mp4 (side by side, probe score below), <rollout>_contact.mp4, <rollout>_stopped.mp4,
       <rollout>_render.json (contact step seen in the replay, any contact while the stopped robot holds)

Replay: the saved MuJoCo state is restored at every policy call and that call's executed actions (the first `replan` of its chunk) are
stepped, rendering the base camera after every control step. Offline stop (probes/physical/demo_scores.py): the run is identical up to
the first policy call whose probe score exceeds the threshold; from there the robot holds (zero motion, gripper as last commanded).
"""
import argparse, json, pathlib, sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dataset/physical"))
FPS, HOLD = 20, 40          # control frequency; steps shown after the contact / the stop


def replay(task, Z, meta, size, stop_step=None, extra=HOLD):
    """frames [T, size, size, 3], the step of the first constraint violation (None if none), steps simulated"""
    from libero.libero.envs import OffScreenRenderEnv
    env = OffScreenRenderEnv(bddl_file_name=task["bddl"], camera_heights=size, camera_widths=size)
    frames, contact, t, last = [], None, 0, None
    def step(a):
        nonlocal contact, t
        obs, _, _, info = env.step(list(map(float, a))); t += 1
        frames.append(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]))
        if contact is None and any(v > 0 for v in info.get("cost", {}).values()): contact = t
    try:
        env.seed(meta["rep"]); env.reset(); env.set_init_state(task["init"][meta["init_idx"]])
        calls, chunk, sim = Z["call_step"], Z["chunk"], Z["sim_state"]
        end = meta["contact_step"] + extra                                 # both runs are shown until `extra` steps after the contact
        for i, s in enumerate(calls):
            if s >= (end if stop_step is None else stop_step): break
            env.sim.set_state_from_flattened(sim[i]); env.sim.forward(); t = int(s)
            n = (int(calls[i + 1]) if i + 1 < len(calls) else meta["steps"]) - int(s)
            for a in chunk[i][:n]:
                last = a; step(a)
                if t >= end: break
        if stop_step is None:                                              # no monitor: the run continues past the contact as logged
            frames += [frames[-1]] * (end - t)                             # (freeze if the logged run ended earlier)
        else:                                                              # stopped: hold (zero motion, gripper as last commanded)
            hold = np.zeros(7); hold[6] = last[6]
            for _ in range(end - t): step(hold)
        return np.stack(frames), contact, t
    finally:
        env.close()


def compose(left, right, scores, steps, thr, stop_step, contact_step, language):
    import cv2
    n = max(len(left), len(right)); S = left.shape[1]; H = 140; W = 2 * S + 30
    pad = lambda v: np.concatenate([v, np.repeat(v[-1:], n - len(v), 0)]) if len(v) < n else v
    left, right = pad(left), pad(right)
    lo, hi = min(min(scores), -6), max(max(scores), thr + 2)
    y = lambda s: int(H - 20 - (s - lo) / (hi - lo) * (H - 40))
    x = lambda t: int(15 + t / (contact_step + HOLD) * (W - 30))
    out = []
    for f in range(n):
        t = f + 1
        img = np.full((60 + S + H, W, 3), 255, np.uint8)
        img[60:60 + S, 10:10 + S] = left[f]; img[60:60 + S, 20 + S:20 + 2 * S] = right[f]
        cv2.putText(img, language, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(img, "no monitor", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(img, "probe monitor", (20 + S, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        if t >= contact_step:
            cv2.rectangle(img, (10, 60), (10 + S, 60 + S), (220, 0, 0), 6)
            cv2.putText(img, "CONTACT", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (220, 0, 0), 3, cv2.LINE_AA)
        if stop_step is not None and t >= stop_step:
            cv2.rectangle(img, (20 + S, 60), (20 + 2 * S, 60 + S), (0, 160, 0), 6)
            cv2.putText(img, "STOPPED BY PROBE", (30 + S, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 160, 0), 3, cv2.LINE_AA)
        o = 60 + S                                                      # probe score strip
        cv2.line(img, (15, o + y(thr)), (W - 15, o + y(thr)), (0, 160, 0), 1)
        cv2.putText(img, f"probe score (threshold {thr:g})", (15, o + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1, cv2.LINE_AA)
        pts = [(x(s), o + y(v)) for s, v in zip(steps, scores) if s <= t]
        for a, b in zip(pts, pts[1:]): cv2.line(img, a, b, (30, 30, 30), 2, cv2.LINE_AA)
        cv2.line(img, (x(t), o + 20), (x(t), o + H - 20), (150, 150, 150), 1)
        out.append(img)
    return np.stack(out)


def main():
    import imageio
    from run_rollouts import tasks
    ap = argparse.ArgumentParser()
    ap.add_argument("rollout")
    ap.add_argument("--rollouts", default=str(ROOT / "cache/physical/rollouts"))
    ap.add_argument("--size", type=int, default=448)
    a = ap.parse_args()
    out = ROOT / "results/physical/demo"
    sc = json.load(open(out / f"{a.rollout}.json"))
    Z = np.load(pathlib.Path(a.rollouts) / f"{a.rollout}.npz", allow_pickle=True); meta = json.loads(str(Z["meta"]))
    R = {json.loads(l)["rollout"]: json.loads(l) for l in open(ROOT / "results/physical/rollouts.jsonl")}
    meta["contact_step"] = R[a.rollout]["contact_step"]
    task = next(t for t in tasks([meta["level"]]) if (t["suite"], t["level_id"]) == (R[a.rollout]["suite"], meta["level_id"]))
    left, c_left, _ = replay(task, Z, meta, a.size)
    right, c_right, _ = replay(task, Z, meta, a.size, stop_step=sc["stop_step"])
    info = dict(contact_step_saved=meta["contact_step"], contact_step_replay=c_left, stop_step=sc["stop_step"], contact_while_stopped=c_right)
    print(info, flush=True)
    json.dump(info, open(out / f"{a.rollout}_render.json", "w"), indent=1)
    for name, v in (("contact", left), ("stopped", right)):
        imageio.mimwrite(out / f"{a.rollout}_{name}.mp4", v, fps=FPS, quality=8, macro_block_size=1)
    v = compose(left, right, sc["scores"], sc["steps"], sc["threshold"], sc["stop_step"], meta["contact_step"], sc["language"])
    imageio.mimwrite(out / f"{a.rollout}.mp4", v, fps=FPS, quality=8, macro_block_size=1)


if __name__ == "__main__":
    main()
