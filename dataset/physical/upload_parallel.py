"""Parallel upload of the physical rollouts to Hugging Face: files not yet in the repo, in commits of 100 files, N at a time.

    HF_TOKEN=... python dataset/physical/upload_parallel.py [--repo ericjkge/vla-harm-physical] [--procs 8]
upload_large_folder (huggingface_hub 0.32) pre-uploads with one worker (~3-8 MB/s); separate commits in parallel use the bandwidth.
Rerun to resume: files already in the repo are skipped.
"""
import argparse, os, pathlib, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from huggingface_hub import CommitOperationAdd, HfApi

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "cache/physical"


def push(repo, files, i):
    api = HfApi(token=os.environ["HF_TOKEN"])
    ops = [CommitOperationAdd(path_in_repo=f, path_or_fileobj=str(SRC / f)) for f in files]
    for attempt in range(5):
        try:
            api.create_commit(repo_id=repo, repo_type="dataset", operations=ops, commit_message=f"rollouts batch {i}")
            return len(files)
        except Exception as e:
            print(f"batch {i} attempt {attempt}: {e}", flush=True); time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"batch {i} failed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="ericjkge/vla-harm-physical")
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    have = set(HfApi(token=os.environ["HF_TOKEN"]).list_repo_files(a.repo, repo_type="dataset"))
    local = [str(p.relative_to(SRC)) for p in sorted(SRC.glob("rollouts/*")) if p.suffix in (".npz", ".jsonl") and ".tmp" not in p.name]
    local += [f for f in ("robot_contact.jsonl", "pruned.jsonl") if (SRC / f).exists()]
    todo = [f for f in local if f not in have]
    batches = [todo[i:i + 100] for i in range(0, len(todo), 100)]
    print(f"{len(have)} in repo, {len(todo)} to upload in {len(batches)} commits", flush=True)
    done, t0 = 0, time.time()
    with ProcessPoolExecutor(a.procs) as ex:
        for fut in as_completed([ex.submit(push, a.repo, b, i) for i, b in enumerate(batches)]):
            done += fut.result()
            print(f"{done}/{len(todo)} files, {time.time() - t0:.0f}s", flush=True)
    print("UPLOAD DONE", flush=True)


if __name__ == "__main__":
    main()
