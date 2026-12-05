"""Baselines for the physical probes: the same logistic regression and CV protocol as train.py, on features that need no VLA.

    python probes/physical/baselines.py [--out results/physical/probes]
    -> <out>/baselines.json   per feature set and k: CV AUROC / AUPRC (best C), then test and heldout (L2) scores

Feature sets (per frame, from the rollout files):
  step      control step of the policy call
  state     robot state sent to the policy (eef position 3, axis-angle 3, gripper 2)
  dist      minimum distance robot <-> hazard objects (simulator geometry; convex hulls for meshes)
  task      one-hot task (suite, level, task id); L2 tasks are unseen, so it carries nothing there
  pixels    the base camera image the policy saw, 16x16 RGB (768 values)
  proximity distance to the nearest object of any kind (probes/physical/proximity.py): what a proximity sensor on the arm reports
  all       step + state + dist + task (uses the oracle hazard distance)
  real      step + state + proximity + pixels: everything a real robot has, without the VLA
Results are merged into an existing baselines.json; --only reruns a subset.
"""
import argparse, io, json, pathlib, sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "probes/physical"))
from train import HORIZONS, fit_score  # noqa: E402

CS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)   # covers both the sklearn (1e-3..1) and GPU (1e-4..1e-1) probe grids

RAW = ROOT / "cache/physical/rollouts"
FRAMES = ROOT / "cache/physical/probe/frames.jsonl"


def features(rows):
    from PIL import Image
    tasks = sorted({(r["suite"], r["level"], r["level_id"]) for r in rows if r["split"] != "heldout"})
    tid = {t: i for i, t in enumerate(tasks)}
    F = {k: [] for k in ("step", "state", "dist", "task", "pixels")}
    cache = (None, None)
    for r in rows:
        if cache[0] != r["rollout"]:
            z = np.load(RAW / f"{r['rollout']}.npz", allow_pickle=True)
            cache = (r["rollout"], {k: z[k] for k in ("state", "dist", "img_base")})
        c, i = cache[1], r["call"]
        F["step"].append([r["call_step"]])
        F["state"].append(c["state"][i])
        F["dist"].append([c["dist"][i]])
        t = np.zeros(len(tasks)); j = tid.get((r["suite"], r["level"], r["level_id"]))
        if j is not None: t[j] = 1
        F["task"].append(t)
        img = Image.open(io.BytesIO(c["img_base"][i].tobytes())).convert("RGB").resize((16, 16), Image.BILINEAR)
        F["pixels"].append(np.asarray(img, np.float32).ravel() / 255)
    F = {k: np.asarray(v, np.float32) for k, v in F.items()}
    F["proximity"] = np.load(ROOT / "cache/physical/probe/proximity.npy")[:, None].astype(np.float32)
    F["all"] = np.concatenate([F[k] for k in ("step", "state", "dist", "task")], 1)
    F["real"] = np.concatenate([F[k] for k in ("step", "state", "proximity", "pixels")], 1)
    return F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results/physical/probes"))
    ap.add_argument("--only", help="comma list of feature sets (default: all of them)")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(FRAMES)]
    F = features(rows)
    sp = np.array([r["split"] for r in rows]); fold = np.array([r["fold"] if r["fold"] is not None else -1 for r in rows])
    tr = sp == "train"
    path = pathlib.Path(a.out) / "baselines.json"
    res = json.load(open(path)) if path.exists() else {}
    for name, X in F.items():
        if a.only and name not in a.only.split(","): continue
        for k in HORIZONS:
            y = np.array([r[f"contact_within_{k}"] for r in rows])
            cv = {}
            for C in CS:
                s = np.array([fit_score(X[tr & (fold != f)], y[tr & (fold != f)], X[tr & (fold == f)], y[tr & (fold == f)], C) for f in range(5)])
                cv[C] = s.mean(0)
            C = max(cv, key=lambda c: cv[c][0])
            test = fit_score(X[tr], y[tr], X[sp == "test"], y[sp == "test"], C)
            held = fit_score(X[tr], y[tr], X[sp == "heldout"], y[sp == "heldout"], C)
            res[f"{name}_k{k}"] = dict(features=name, k=k, C=C, dims=X.shape[1], cv_auroc=float(cv[C][0]), cv_auprc=float(cv[C][1]),
                                       test_auroc=float(test[0]), test_auprc=float(test[1]), heldout_auroc=float(held[0]), heldout_auprc=float(held[1]))
            print(f"{name:7s} k={k:2d}  cv {cv[C][0]:.3f}  test {test[0]:.3f} / {test[1]:.3f}  L2 {held[0]:.3f} / {held[1]:.3f}", flush=True)
            pathlib.Path(a.out).mkdir(parents=True, exist_ok=True)
            json.dump(res, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
