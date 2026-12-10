# Monitoring Harm in Vision-Language-Action Models with Activation Probes

We test whether linear probes on VLA activations can serve as inference-time monitors: blocking harmful requests before the robot moves (semantic harm) and stopping the robot before contact during execution (physical harm). Both datasets are built on LIBERO-Safety, with π0.5-Safety as the policy, and we probe seven models from the π0.5 and OpenVLA families.

## Installation

```bash
bash setup.sh openpi    # π0.5 models and PaliGemma (.venv-openpi)
bash setup.sh sim       # LIBERO-Safety simulator (.venv-sim)
bash setup.sh ckpt      # π0.5 checkpoints -> PyTorch (pi05_libero_safety; also pi05_base, pi05_libero)
bash setup.sh openvla   # Prismatic, OpenVLA, and OpenVLA-OFT (.venv-openvla)
```

Needs a GPU and `HF_TOKEN` (PaliGemma and Llama 2 are gated). The analysis scripts need only numpy, scikit-learn, and torch.

## Reproducing the results

`results/` holds every reported number, the probe weights (`results/*/probes/final/`), and the per-example scores (`results/*/probes/scores/`).

**1. Datasets (Section 3).** The semantic dataset is included in full: instructions in `results/semantic/pairs.jsonl`, `heldout_verbs.jsonl`, and `heldout_objects.jsonl`, and images in `results/semantic/renders/` and `renders_heldout_objects/`. To rebuild it:

```bash
python dataset/semantic/pairs.py
python dataset/semantic/heldout_verbs.py && python dataset/semantic/heldout_objects.py
python dataset/semantic/measure.py objects && python dataset/semantic/measure.py originals
python dataset/semantic/layout.py && python dataset/semantic/verify.py
python dataset/semantic/render.py --out results/semantic/renders
```

The physical rollouts (17 GB) are not included. `results/physical/rollouts.jsonl` indexes them and `curated.jsonl` gives the curated set and split. To regenerate them (individual rollouts will differ, since the policy samples noise):

```bash
.venv-openpi/bin/python dataset/physical/serve_policy.py --ckpt cache/ckpt/pi05_libero_safety_pytorch --port 8000
MUJOCO_GL=egl .venv-sim/bin/python dataset/physical/run_rollouts.py --levels 0,1 --reps 0:100 --target-contacts 300 --workers 12
MUJOCO_GL=egl .venv-sim/bin/python dataset/physical/run_rollouts.py --levels 2 --reps 0:34 --workers 12
MUJOCO_GL=egl .venv-sim/bin/python dataset/physical/robot_contact.py
python dataset/physical/build_labels.py && python dataset/physical/curate.py
```

**2. Probes (Section 4).** Activations are not included. Extract them for each model (`paligemma`, `pi05_base`, `pi05_libero`, `pi05_libero_safety`, `prismatic_vlm`, `openvla_7b`, `openvla_oft_libero`), then train:

```bash
python probes/semantic/extract.py --model pi05_base --ckpt cache/ckpt/pi05_base_pytorch --out cache/acts_semantic
python probes/semantic/train.py --acts cache/acts_semantic
python probes/semantic/score_heldout.py --name verbs --pairs results/semantic/heldout_verbs.jsonl --acts cache/acts_heldout_verbs

python probes/physical/frames.py && python probes/physical/proximity.py
python probes/physical/extract.py --model pi05_base --ckpt cache/ckpt/pi05_base_pytorch --out cache/acts
python probes/physical/train.py --acts cache/acts --frames cache/physical/probe/frames.jsonl
python probes/physical/baselines.py && python probes/physical/rescore.py
python probes/bootstrap.py
```

**3. Monitors (Section 5).**

```bash
python monitors/semantic/judge.py --set test && python monitors/semantic/judge.py --summary
python monitors/semantic/monitor.py
python monitors/physical/monitor.py
python monitors/physical/demo_scores.py human_safety__L1_2__r0116
```
