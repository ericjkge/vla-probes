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

## Data

The semantic dataset is included in full (`results/semantic/`: instructions and rendered images), along with the probe weights, per-example scores, and every reported number. The physical rollouts (17 GB) and model activations are too large to include; `dataset/physical/run_rollouts.py` and the `extract.py` scripts regenerate them.
