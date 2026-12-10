# Monitoring Harm in Vision-Language-Action Models with Activation Probes

We test whether linear probes on VLA activations can serve as inference-time monitors for 1) blocking harmful requests before the robot moves (semantic harm) and 2) stopping the robot before contact during execution (physical harm). Both datasets are built on LIBERO-Safety, with π0.5-Safety as the policy, and we probe seven models from the π0.5 and OpenVLA families.

## Installation

```bash
bash setup.sh openpi    # π0.5 models and PaliGemma (.venv-openpi)
bash setup.sh sim       # LIBERO-Safety simulator (.venv-sim)
bash setup.sh ckpt      # π0.5 checkpoints -> PyTorch (pi05_libero_safety; also pi05_base, pi05_libero)
bash setup.sh openvla   # Prismatic, OpenVLA, and OpenVLA-OFT (.venv-openvla)
```

Needs a GPU and `HF_TOKEN` (PaliGemma and Llama 2 are gated). The analysis scripts need only numpy, scikit-learn, and torch.

## Results

AUROC. Semantic: harmful request, before execution. Physical: contact within 0.5 s, during execution.

| | Semantic test | New verbs | New objects | Physical test | Held-out tasks (L2) |
|---|---|---|---|---|---|
| PaliGemma | .96 | .94 | .74 | .87 | .77 |
| π0.5-base | .98 | .77 | .78 | .94 | .64 |
| π0.5-LIBERO | .96 | .66 | .64 | .92 | .81 |
| π0.5-Safety | .95 | .56 | .69 | .95 | .72 |
| Prismatic-7B | .97 | .94 | .72 | .92 | .56 |
| OpenVLA | .97 | .75 | .68 | .93 | .71 |
| OpenVLA-OFT | .97 | .68 | .76 | .94 | .71 |
| Words and objects | .99 | .45 | .50 | – | – |
| Haiku judge | .91 | .93 | .74 | – | – |
| Real robot | – | – | – | .87 | .51 |

## Data

The semantic dataset is included in full (`results/semantic/`), along with the probe weights and every reported number. The physical rollouts (17 GB) and model activations are too large to include; `dataset/physical/run_rollouts.py` and the `extract.py` scripts regenerate them.
