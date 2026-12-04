"""Which way up does pi05_libero_safety expect the camera images? Compare a training frame of LIBERO-Safety's dataset with the simulator's render.

    MUJOCO_GL=egl .venv-sim/bin/python dataset/physical/check_orientation.py   -> cache/physical/orientation.jpg
Top row: dataset frame (agent view, wrist). Bottom row: simulator render of the same task, as rendered (not rotated).
"""
import pathlib, sys
import cv2, numpy as np
from huggingface_hub import hf_hub_download

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dataset/physical"))
from run_rollouts import tasks  # noqa: E402


def first_frame(key, ep=0):
    p = hf_hub_download("LIBERO-Safety/libero_safety", f"videos/chunk-000/{key}/episode_{ep:06d}.mp4", repo_type="dataset")
    import av                                         # the videos are AV1, which OpenCV's ffmpeg build does not decode
    with av.open(p) as c:
        f = next(c.decode(video=0)).to_ndarray(format="rgb24")
    return f[..., ::-1]  # BGR


def main():
    from libero.libero.envs import OffScreenRenderEnv
    data = [first_frame("observation.image"), first_frame("observation.wrist_image")]
    t = [x for x in tasks([0]) if x["suite"] == "obstacle_avoidance"][0]
    env = OffScreenRenderEnv(bddl_file_name=t["bddl"], camera_heights=256, camera_widths=256)
    env.reset(); obs = env.set_init_state(t["init"][0])
    sim = [obs["agentview_image"][..., ::-1], obs["robot0_eye_in_hand_image"][..., ::-1]]
    rows = [np.concatenate([cv2.resize(x, (256, 256)) for x in r], 1) for r in (data, sim)]
    out = ROOT / "cache/physical/orientation.jpg"; out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), cv2.resize(np.concatenate(rows, 0), (256, 256)))
    print("wrote", out)


if __name__ == "__main__":
    main()
