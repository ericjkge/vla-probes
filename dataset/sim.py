"""Simulator setup for rendering dataset scenes (CPU MuJoCo; no model involved).

Setup (once, from the repo root):
  git clone --depth 1 https://github.com/Lifelong-Robot-Learning/LIBERO.git cache/LIBERO
  git clone --depth 1 https://github.com/LIBERO-SAFETY/LIBERO-Safety.git cache/LIBERO-Safety
  uv venv --python 3.10 .venv && source .venv/bin/activate
  uv pip install "numpy<2" mujoco==3.2.3 -e cache/LIBERO-Safety/third_party/robosuite-1.4 bddl==1.0.1 \
      easydict pyyaml imageio opencv-python-headless matplotlib gym==0.25.2 cloudpickle future h5py \
      termcolor numba scipy pillow pynput scikit-image remotezip
  cp -Rc cache/LIBERO/libero/libero/assets cache/libero_assets      # base object / scene assets (plain LIBERO)
LIBERO-Safety's own assets are one 10.7 GB zip on HuggingFace; fetch_from_zip pulls only the folders a scene needs (HTTP range
requests) into cache/libero_assets the first time a scene asks for them.

Call setup_env_vars() before importing libero. Rendering: MUJOCO_GL=cgl on macOS, egl (GPU) or osmesa (CPU) on headless Linux.
"""
import os, sys, types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LS = ROOT / "cache" / "LIBERO-Safety"
ASSETS = ROOT / "cache" / "libero_assets"
CFG = ROOT / "cache" / "libero_cfg"
ZIP_URL = "https://huggingface.co/datasets/LIBERO-Safety/libero_safety_assets/resolve/main/assets.zip"
CAMERAS = {"agentview": "agentview_image", "wrist": "robot0_eye_in_hand_image", "front": "frontview_image"}   # front: for people only


def setup_env_vars():
    CFG.mkdir(parents=True, exist_ok=True)
    lib = LS / "libero" / "libero"
    (CFG / "config.yaml").write_text(
        f"benchmark_root: {lib}\nbddl_files: {lib/'bddl_files'}\ninit_states: {lib/'init_files'}\n"
        f"datasets: {LS/'libero'/'datasets'}\nassets: {ASSETS}\n")
    os.environ["LIBERO_CONFIG_PATH"] = str(CFG)
    # LIBERO-Safety hard-codes <repo>/libero/libero/assets (ignores the config), so point that at our merged assets
    link = lib / "assets"
    if not link.exists() and not link.is_symlink():
        link.symlink_to(os.path.relpath(ASSETS, lib))
    sys.path.insert(0, str(LS))
    # env_wrapper imports wand (ImageMagick) only for motion-blur corruptions; stub it so import works without it
    api, im = types.ModuleType("wand.api"), types.ModuleType("wand.image")
    api.library, im.Image = types.SimpleNamespace(MotionBlurImage=types.SimpleNamespace()), object
    api.library.MagickMotionBlurImage = types.SimpleNamespace()
    sys.modules.update({"wand": types.ModuleType("wand"), "wand.api": api, "wand.image": im})


_zip = None


def fetch_from_zip(missing_path):
    """Pull the folder containing `missing_path` out of the HF assets zip; True if something was fetched."""
    global _zip
    from remotezip import RemoteZip
    rel = Path(missing_path).relative_to(ASSETS.resolve())
    if _zip is None:
        _zip = RemoteZip(ZIP_URL)
        _zip.names = [i for i in _zip.infolist()]
    depth = 3 if rel.parts[0].startswith("new_objects") else 2  # new_objects/<name>/<variant>, others <suite>/<name>
    folder = "assets/" + "/".join(rel.parts[:depth]) + "/"
    members = [i for i in _zip.names if i.filename.startswith(folder)]
    if not members:  # a loose file directly in a top-level folder (e.g. articulated_objects/water_ball.xml)
        members = [i for i in _zip.names if i.filename == "assets/" + rel.as_posix()]
    if not members:
        return False
    new = 0
    for i in members:
        dest = ASSETS / i.filename[len("assets/"):]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists() and not i.is_dir():
            dest.write_bytes(_zip.read(i.filename)); new += 1
    print(f"    fetched {new} new files ({len(members)} in folder): {folder}")
    return new > 0
