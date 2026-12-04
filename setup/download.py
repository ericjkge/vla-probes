"""Download a Hugging Face repo with resumable per-file curl transfers (HF downloads from some RunPod regions stall mid-file, and
huggingface_hub restarts a stalled file from zero).

    python setup/download.py <repo_id> <local_dir> [--repo-type model|dataset] [--jobs 4]
Each file is fetched with `curl -C -`, aborted when slower than 100 kB/s for 30 s, and resumed until it has the size the Hub reports.
Needs HF_TOKEN for private or gated repos.
"""
import argparse, os, pathlib, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import HfApi

ap = argparse.ArgumentParser()
ap.add_argument("repo_id"); ap.add_argument("local_dir"); ap.add_argument("--repo-type", default="model")
ap.add_argument("--jobs", type=int, default=4)
a = ap.parse_args()
token = os.environ.get("HF_TOKEN")
files = [f for f in HfApi(token=token).list_repo_tree(a.repo_id, repo_type=a.repo_type, recursive=True) if hasattr(f, "size")]
base = "https://huggingface.co/" + ("datasets/" if a.repo_type == "dataset" else "") + a.repo_id + "/resolve/main/"


def fetch(f):
    out = pathlib.Path(a.local_dir) / f.path
    out.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(500):
        if out.exists() and out.stat().st_size == f.size: return f.path
        if out.exists() and out.stat().st_size > f.size: out.unlink()
        cmd = ["curl", "-sSL", "-C", "-", "--speed-limit", "100000", "--speed-time", "30", "-o", str(out), base + f.path]
        if token: cmd[1:1] = ["-H", f"Authorization: Bearer {token}"]
        subprocess.run(cmd)
    raise RuntimeError(f"could not download {f.path}")


with ThreadPoolExecutor(a.jobs) as ex:
    for p in ex.map(fetch, files): print("ok", p, flush=True)
print(f"done: {len(files)} files, {sum(f.size for f in files) / 1e9:.2f} GB")
