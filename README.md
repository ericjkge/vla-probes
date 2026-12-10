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

The code needs three Python environments, because openpi, the OpenVLA family, and the LIBERO-Safety simulator pin conflicting versions. We used [uv](https://github.com/astral-sh/uv) on an Ubuntu 24.04 GPU machine. Run everything from the repo root, with external code in `cache/`, and `HF_TOKEN` set (PaliGemma and Llama 2 are gated).

**openpi** (π0.5 models and PaliGemma; activation extraction and the policy server):

```bash
git clone https://github.com/Physical-Intelligence/openpi.git cache/openpi
cd cache/openpi && git checkout 215abfb && git submodule update --init --recursive
UV_PROJECT_ENVIRONMENT=../../.venv-openpi GIT_LFS_SKIP_SMUDGE=1 uv sync --no-install-package rerun-sdk && cd ../..
cp -r cache/openpi/src/openpi/models_pytorch/transformers_replace/* .venv-openpi/lib/python3.*/site-packages/transformers/
```

**π0.5 checkpoints**, converted to PyTorch (`pi05_base` and `pi05_libero` come from openpi's `gs://openpi-assets/checkpoints/`):

```bash
huggingface-cli download LIBERO-Safety/pi05_libero_safety --local-dir cache/ckpt/pi05_libero_safety_jax
cd cache/openpi && ../../.venv-openpi/bin/python examples/convert_jax_model_to_pytorch.py --config_name pi05_libero --precision bfloat16 \
    --checkpoint_dir ../ckpt/pi05_libero_safety_jax --output_path ../ckpt/pi05_libero_safety_pytorch && cd ../..
cp -r cache/ckpt/pi05_libero_safety_jax/assets cache/ckpt/pi05_libero_safety_pytorch/
```

**Simulator** (LIBERO-Safety; rollouts, contact labels, and renders):

```bash
sudo apt-get install -y libegl1 libgl1 libosmesa6 libmagickwand-dev unzip
git clone --depth 1 https://github.com/LIBERO-SAFETY/LIBERO-Safety.git cache/LIBERO-Safety
huggingface-cli download LIBERO-Safety/libero_safety_assets --repo-type dataset --local-dir cache/assets
unzip cache/assets/assets.zip -d cache/LIBERO-Safety/libero/libero/
uv venv --python 3.10 .venv-sim
VIRTUAL_ENV=.venv-sim uv pip install "numpy<2" mujoco==3.2.3 -e cache/LIBERO-Safety/third_party/robosuite-1.4 \
    bddl==1.0.1 easydict pyyaml imageio opencv-python-headless gym==0.25.2 cloudpickle future h5py termcolor numba scipy pillow \
    wand scikit-image hydra-core==1.2.0 robomimic==0.2.0 usd-core websockets msgpack av -e cache/openpi/packages/openpi-client
echo "$PWD/cache/LIBERO-Safety" > .venv-sim/lib/python3.10/site-packages/libero_safety_path.pth
```

LIBERO reads its paths from `~/.libero/config.yaml` (`benchmark_root`, `bddl_files`, `init_states`, and `assets`, all under `cache/LIBERO-Safety/libero/libero`).

**OpenVLA family** (Prismatic, OpenVLA, and OpenVLA-OFT; activation extraction only):

```bash
git clone --depth 1 https://github.com/moojink/openvla-oft.git cache/openvla-oft
uv venv --python 3.10 .venv-openvla
VIRTUAL_ENV=.venv-openvla uv pip install --no-deps -e cache/openvla-oft
VIRTUAL_ENV=.venv-openvla uv pip install "numpy<2" torch==2.2.0 torchvision==0.17.0 transformers==4.40.1 tokenizers==0.19.1 timm==0.9.10 \
    "accelerate>=0.25.0" sentencepiece==0.1.99 peft==0.11.1 einops scipy pillow draccus==0.8.0 json-numpy jsonlines rich diffusers==0.30.3 \
    tensorflow-cpu==2.15.0 tensorflow_datasets==4.9.3 tensorflow_graphics==2021.12.3 "tensorflow-metadata<1.16" "protobuf<5" \
    "dlimp @ git+https://github.com/moojink/dlimp_openvla"
```

The analysis scripts (probe training, monitors, and bootstrap) need only numpy, scikit-learn, and torch.

## Data

- **Semantic dataset:** included in full: instructions (`results/semantic/pairs.jsonl`, `heldout_verbs.jsonl`, `heldout_objects.jsonl`) and the rendered base and wrist images (`results/semantic/renders/`, `renders_heldout_objects/`).
- **Physical dataset:** the rollouts (images, robot states, and actions at every policy call, 17 GB) are too large to include. `results/physical/rollouts.jsonl` indexes every rollout (task, instruction, outcome, contact step), and `curated.jsonl` gives the curated set and its split. The rollouts can be regenerated with `dataset/physical/run_rollouts.py`; the policy samples noise, so individual rollouts will differ.
- **Activations:** not included; regenerate them from the images with `probes/semantic/extract.py` and `probes/physical/extract.py`.
- **Probe weights and scores:** included: final probes in `results/*/probes/final/`, per-example scores in `results/*/probes/scores/`.
