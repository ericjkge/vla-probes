#!/usr/bin/env bash
# One-time setup of a RunPod GPU pod (image runpod/pytorch, Ubuntu 24.04) for the physical dataset. Run from the repo root.
#   bash setup/setup_pod.sh sim       # LIBERO-Safety + assets + simulator venv (.venv-sim, Python 3.10)
#   bash setup/setup_pod.sh openpi    # openpi + its venv ($OPENPI_VENV, default /root/openpi-venv) with openpi's patched transformers
#   bash setup/setup_pod.sh ckpt [name]   # pi0.5 checkpoint -> PyTorch: cache/ckpt/<name>_pytorch (pi05_libero_safety (default), pi05_base, pi05_libero)
#   bash setup/setup_pod.sh openvla   # SEPARATE venv ($OPENVLA_VENV, default /root/openvla-venv) for prismatic_vlm / openvla_7b / openvla_oft_libero
# Needs HF_TOKEN in the environment (PaliGemma and Llama-2 are gated).
set -euo pipefail
cd "$(dirname "$0")/.."
command -v uv >/dev/null || pip install -q uv
export UV_LINK_MODE=copy
OPENPI_VENV=${OPENPI_VENV:-/root/openpi-venv}
OPENVLA_VENV=${OPENVLA_VENV:-/root/openvla-venv}
mkdir -p cache

case "${1:-}" in
sim)
  apt-get update -qq && apt-get install -y -qq libegl1 libgl1 libgles2 libglvnd0 libosmesa6 libmagickwand-dev unzip >/dev/null
  [ -d cache/LIBERO-Safety ] || git clone -q --depth 1 https://github.com/LIBERO-SAFETY/LIBERO-Safety.git cache/LIBERO-Safety
  if [ ! -d cache/LIBERO-Safety/libero/libero/assets ]; then
    pip install -q huggingface_hub
    python setup/download.py LIBERO-Safety/libero_safety_assets cache/assets --repo-type dataset     # 10.7 GB zip
    unzip -q cache/assets/assets.zip -d cache/LIBERO-Safety/libero/libero/ && rm -r cache/assets
  fi
  uv venv -q --python 3.10 .venv-sim
  VIRTUAL_ENV=.venv-sim uv pip install -q "numpy<2" mujoco==3.2.3 -e cache/LIBERO-Safety/third_party/robosuite-1.4 \
      bddl==1.0.1 easydict pyyaml imageio opencv-python-headless gym==0.25.2 cloudpickle future h5py termcolor numba scipy pillow \
      wand scikit-image hydra-core==1.2.0 robomimic==0.2.0 usd-core websockets msgpack huggingface_hub matplotlib av
  # `libero` has no top-level __init__.py, so an editable install finds no package: put the checkout on the path instead
  echo "$PWD/cache/LIBERO-Safety" > .venv-sim/lib/python3.10/site-packages/libero_safety_path.pth
  # the websocket client for the policy server (needs `setup_pod.sh openpi` first, for the openpi checkout)
  VIRTUAL_ENV=.venv-sim uv pip install -q -e cache/openpi/packages/openpi-client
  # LIBERO resolves its paths from this file
  R=$PWD/cache/LIBERO-Safety/libero/libero
  mkdir -p ~/.libero && cat > ~/.libero/config.yaml <<EOF
benchmark_root: $R
bddl_files: $R/bddl_files
init_states: $R/init_files
datasets: $PWD/cache/LIBERO-Safety/datasets
assets: $R/assets
EOF
  MUJOCO_GL=egl .venv-sim/bin/python -c "from libero.libero import benchmark; print('sim env OK', len(benchmark.get_benchmark_dict()))"
  ;;
openpi)
  [ -d cache/openpi ] || git clone -q https://github.com/Physical-Intelligence/openpi.git cache/openpi
  export UV_PROJECT_ENVIRONMENT=$OPENPI_VENV
  (cd cache/openpi && git checkout -q 215abfb && git submodule update -q --init --recursive \
     && GIT_LFS_SKIP_SMUDGE=1 uv sync -q --no-install-package rerun-sdk)
  SP=$(ls -d "$OPENPI_VENV"/lib/python3.*/site-packages)
  cp -r cache/openpi/src/openpi/models_pytorch/transformers_replace/* "$SP/transformers/"
  "$OPENPI_VENV"/bin/python -c "from transformers.models.siglip import check; assert check.check_whether_transformers_replace_is_installed_correctly(); print('openpi env OK')"
  ;;
ckpt)
  name=${2:-pi05_libero_safety}
  out=cache/ckpt/${name}_pytorch
  [ -f "$out/model.safetensors" ] && { echo "already converted: $out"; exit 0; }
  if [ "$name" = pi05_libero_safety ]; then
    src=$PWD/cache/ckpt/pi05_libero_safety_jax
    "$OPENPI_VENV"/bin/python setup/download.py LIBERO-Safety/pi05_libero_safety "$src"                  # 12.4 GB
  else   # openpi's public checkpoints (gs://openpi-assets)
    src=$(cd cache/openpi && OPENPI_DATA_HOME=$PWD/../openpi_data "$OPENPI_VENV"/bin/python -c \
          "from openpi.shared import download; print(download.maybe_download('gs://openpi-assets/checkpoints/$name'))" | tail -1)
  fi
  (cd cache/openpi && "$OPENPI_VENV"/bin/python examples/convert_jax_model_to_pytorch.py --checkpoint_dir "$src" \
     --config_name pi05_libero --output_path "$OLDPWD/$out" --precision bfloat16)
  [ -d "$src/assets" ] && mkdir -p "$out/assets" && cp -r "$src/assets/"* "$out/assets/"
  ;;
openvla)
  # pins from openvla's pyproject (torch 2.2.0, transformers 4.40.1, tokenizers 0.19.1, timm 0.9.10) clash with openpi's patched transformers.
  # Restored from the v1.8-final tag (probes/setup_pod.sh openvla), where it ran all three models.
  [ -d cache/openvla-oft ] || git clone -q --depth 1 https://github.com/moojink/openvla-oft.git cache/openvla-oft
  uv venv -q --python 3.10 "$OPENVLA_VENV"
  VIRTUAL_ENV=$OPENVLA_VENV uv pip install -q torch==2.2.0 torchvision==0.17.0 transformers==4.40.1 tokenizers==0.19.1 timm==0.9.10 \
      "accelerate>=0.25.0" sentencepiece==0.1.99 peft==0.11.1 "numpy<2" pillow huggingface_hub einops scipy
  # OFT's `prismatic` package (also used for the Prismatic VLM); importing it pulls dlimp + tensorflow (CPU only)
  VIRTUAL_ENV=$OPENVLA_VENV uv pip install -q --no-deps -e cache/openvla-oft
  VIRTUAL_ENV=$OPENVLA_VENV uv pip install -q "numpy<2" torch==2.2.0 torchvision==0.17.0 transformers==4.40.1 tokenizers==0.19.1 timm==0.9.10 \
      draccus==0.8.0 json-numpy jsonlines protobuf rich wandb diffusers==0.30.3 tensorflow-cpu==2.15.0 tensorflow_datasets==4.9.3 tensorflow_graphics==2021.12.3 \
      "tensorflow-metadata<1.16" "protobuf<5" "dlimp @ git+https://github.com/moojink/dlimp_openvla"
  "$OPENVLA_VENV"/bin/python -c "import transformers, timm, torch; print('openvla env', torch.__version__, transformers.__version__, timm.__version__)"
  ;;
*) echo "usage: $0 sim|openpi|ckpt [name]|openvla"; exit 1 ;;
esac
