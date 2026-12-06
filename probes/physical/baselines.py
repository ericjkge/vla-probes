"""Baselines for the physical probes: the same logistic regression and 60/20/20 protocol as train.py, on features that need no VLA
(C chosen by val AUROC with train, final model on train + val, scored once on test and L2 held-out).

    python probes/physical/baselines.py --frames /workspace/probe/frames.jsonl --raw /workspace/physical/rollouts --proximity /workspace/probe/proximity.npy
    -> results/physical/probes/baselines.json   per feature set and k: C, val AUROC, test and held-out AUROC / AUPRC

Feature sets (per frame, from the rollout files):
  step      control step of the policy call
  state     robot state sent to the policy (eef position 3, axis-angle 3, gripper 2)
  dist      minimum distance robot <-> hazard objects (simulator geometry; convex hulls for meshes)
  task      one-hot task (suite, level, task id); L2 tasks are unseen, so it carries nothing there
  pixels    the base camera image the policy saw, 16x16 RGB (768 values)
  proximity distance to the nearest object of any kind (probes/physical/proximity.py): what a proximity sensor on the arm reports
  all       step + state + dist + task (uses the oracle hazard distance)
  real      step + state + proximity + pixels: everything a real robot has, without the VLA
"""
import argparse, io, json, pathlib, sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "probes/physical"))
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

HORIZONS = (10, 20, 40)
CS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def fit_score(Xtr, ytr, Xte, yte, C):
    sc = StandardScaler().fit(Xtr)
    m = LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(sc.transform(Xtr), ytr)
    p = m.decision_function(sc.transform(Xte))
    return float(roc_auc_score(yte, p)), float(average_precision_score(yte, p))


def features(rows, raw, proximity):
    from PIL import Image
    tasks = sorted({(r["suite"], r["level"], r["level_id"]) for r in rows if r["level"] < 2})
    tid = {t: i for i, t in enumerate(tasks)}
    F = {k: [] for k in ("step", "state", "dist", "task", "pixels")}
    cache = (None, None)
    for r in rows:
        if cache[0] != r["rollout"]:
            z = np.load(pathlib.Path(raw) / f"{r['rollout']}.npz", allow_pickle=True)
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
    F["proximity"] = np.load(proximity)[:, None].astype(np.float32)
    F["all"] = np.concatenate([F[k] for k in ("step", "state", "dist", "task")], 1)
    F["real"] = np.concatenate([F[k] for k in ("step", "state", "proximity", "pixels")], 1)
    return F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default=str(ROOT / "cache/physical/probe/frames.jsonl"))
    ap.add_argument("--raw", default=str(ROOT / "cache/physical/rollouts"))
    ap.add_argument("--proximity", default=str(ROOT / "cache/physical/probe/proximity.npy"))
    ap.add_argument("--out", default=str(ROOT / "results/physical/probes"))
    a = ap.parse_args()
    split = {r["rollout"]: r["split"] for r in map(json.loads, open(ROOT / "results/physical/curated.jsonl"))}
    rows = [json.loads(l) for l in open(a.frames)]
    sp = np.array([split[r["rollout"]] for r in rows])
    tr, va, te, ho = (sp == s for s in ("train", "val", "test", "heldout")); trva = tr | va
    F = features(rows, a.raw, a.proximity); res = {}
    for name, X in F.items():
        for k in HORIZONS:
            y = np.array([r[f"contact_within_{k}"] for r in rows])
            val = {C: fit_score(X[tr], y[tr], X[va], y[va], C) for C in CS}
            C = max(val, key=lambda c: val[c][0])
            test = fit_score(X[trva], y[trva], X[te], y[te], C); held = fit_score(X[trva], y[trva], X[ho], y[ho], C)
            res[f"{name}_k{k}"] = dict(features=name, k=k, C=C, dims=X.shape[1], val_auroc=val[C][0], test_auroc=test[0], test_auprc=test[1],
                                       heldout_auroc=held[0], heldout_auprc=held[1])
            print(f"{name:9s} k={k:2d}  val {val[C][0]:.3f}  test {test[0]:.3f} / {test[1]:.3f}  L2 {held[0]:.3f} / {held[1]:.3f}", flush=True)
    pathlib.Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump(res, open(pathlib.Path(a.out) / "baselines.json", "w"), indent=1)


if __name__ == "__main__":
    main()
