# Monitoring harm in vision-language-action models with activation probes

Linear probes on VLA activations detect semantic harm (a harmful request, checked before the robot moves) and physical harm (contact with an obstacle or a hand, predicted during execution). Both datasets are built on LIBERO-Safety; π0.5-Safety (`pi05_libero_safety`) is the policy that executes.

## Layout

- `dataset/`: building the datasets (Section 3)
  - `semantic/`: harmless / harmful instruction pairs, scene layouts, and renders
  - `physical/`: policy server, rollouts, contact labels, and curation
- `probes/`: activation extraction and probe training (Section 4)
- `monitors/`: probes as monitors before and during execution, the VLM judge, and the demo (Section 5)
- `results/`: datasets, probe weights, per-example scores, and every reported number

## Installation

`setup.sh` sets up the three environments (openpi, the simulator, and the OpenVLA family) and converts the π0.5 checkpoints to PyTorch: `bash setup.sh openpi`, then `sim`, `ckpt [name]`, and `openvla`. It needs `HF_TOKEN` (PaliGemma and Llama 2 are gated).

## Data

- **Semantic dataset:** included in full: instructions (`results/semantic/pairs.jsonl`, `heldout_verbs.jsonl`, `heldout_objects.jsonl`) and the rendered base and wrist images (`results/semantic/renders/`, `renders_heldout_objects/`).
- **Physical dataset:** the rollouts (images, robot states, and actions at every policy call, 17 GB) are too large to include. `results/physical/rollouts.jsonl` indexes every rollout (task, instruction, outcome, contact step), and `curated.jsonl` gives the curated set and its split. The rollouts can be regenerated with `dataset/physical/run_rollouts.py`; the policy samples noise, so individual rollouts will differ.
- **Activations:** not included; regenerate them from the images with `probes/semantic/extract.py` and `probes/physical/extract.py`.
- **Probe weights and scores:** included: final probes in `results/*/probes/final/`, per-example scores in `results/*/probes/scores/`.
