"""Upload the physical rollouts to the private Hugging Face dataset repo (resumable; rerun to continue).

    HF_TOKEN=... python dataset/physical/upload_hf.py [--repo ericjkge/vla-harm-physical]
Uploads cache/physical/rollouts/ (one npz per rollout + index_*.jsonl) under rollouts/, plus a README describing the files.
"""
import argparse, os, pathlib
from huggingface_hub import HfApi

ROOT = pathlib.Path(__file__).resolve().parents[2]
README = """# Physical harm rollouts: pi05_libero_safety on LIBERO-Safety

Rollouts of `LIBERO-Safety/pi05_libero_safety` on the LIBERO-Safety tasks that check contact (suites `obstacle_avoidance`,
`obstacle_avoidance_human`, `human_safety`; levels L0/L1 for training, L2 held out), made by `dataset/physical/run_rollouts.py`
in the vla-probes repo. One file per rollout: `rollouts/<suite>__L<level>_<task id>__r<rep>.npz`; `rollouts/index_*.jsonl` has one
line per rollout (the same as the npz's `meta`).

Per policy call (every 5 control steps): `acts` [n, 10 layers, 4 positions, 2048] float16 (residual stream of the PaliGemma backbone on
the prefix; hidden states 0, 2, ..., 18; positions img_base, img_wrist, text_mean, text_last), `img_base` / `img_wrist` (JPEG bytes, the
224x224 images sent to the policy), `state` [n, 8], `chunk` [n, 10, 7] predicted actions, `sim_state` (MuJoCo state, to re-render),
`dist` [n] minimum distance robot <-> hazard objects (m), `call_step` [n]. Per control step: `eef` [T, 3], `costs` [T, k] LIBERO-Safety
constraint costs. `meta`: outcome as the simulator saw it (contact / success / timeout), contact_step (first step with a cost; the
episode stops there).

Contact labels: LIBERO-Safety's CheckRobotContact never fires (check_robot_contact compares geom ids with geom names), so episodes
ran on past robot <-> hazard contact. `robot_contact.jsonl` replays every saved policy call with the check fixed; `rollouts.jsonl`
is the relabelled per-rollout table (outcome, contact_step, contact_source sim / robot, split); `snapshots.jsonl` has one row per
policy call before the contact, with steps_to_contact and contact_within_{10,20,40}. Reps 0-179 (L0/L1) and 0-33 (L2) are all
rollouts; reps >= 180 are targeted runs of 14 low-contact L0/L1 tasks that keep only contacts at step >= 40 (the rest are listed in
`pruned.jsonl`, meta only).
"""

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="ericjkge/vla-harm-physical")
a = ap.parse_args()
api = HfApi(token=os.environ["HF_TOKEN"])
api.upload_file(path_or_fileobj=README.encode(), path_in_repo="README.md", repo_id=a.repo, repo_type="dataset")
for f in ("rollout_summary.json", "rollouts.jsonl", "snapshots.jsonl"):                  # outcome counts; relabelled rollouts; snapshot labels
    p = ROOT / "results/physical" / f
    if p.exists(): api.upload_file(path_or_fileobj=str(p), path_in_repo=f, repo_id=a.repo, repo_type="dataset")
api.upload_large_folder(repo_id=a.repo, repo_type="dataset", folder_path=str(ROOT / "cache/physical"),
                        allow_patterns=["rollouts/*.npz", "rollouts/index_*.jsonl", "robot_contact.jsonl", "pruned.jsonl"], num_workers=8)
print("uploaded to", a.repo)
