"""Physical probes: logistic regression on one (layer, position) of a model's activations -> contact within the next k control steps.

    python probes/physical/train.py --model pi05_libero_safety [--acts /workspace/acts] [--jobs 8]
    -> results/physical/probes/<model>_cv.csv     5-fold CV on train (folds by rollout) for every layer, position, k, C
    -> results/physical/probes/<model>_final.json best (layer, position, C) per k by mean CV AUROC, refit on all of train,
                                                  scored on test (L0/L1) and heldout (L2)
Features are standardized on the training part; classes are weighted to balance (positives are the last few frames before contact).
Activations saved as float16 can overflow to +-inf in a few outlier dimensions (e.g. pi05_libero_safety layer 18, last text token,
dim 1577); they are clipped to the float16 range. Each (layer, position) result is saved as it finishes, so a rerun resumes.
"""
import argparse, csv, json, pathlib, time
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "cache/physical/probe"
OUT_DEFAULT = ROOT / "results/physical/probes"
HORIZONS = (10, 20, 40)
CS = (1e-3, 1e-2, 1e-1, 1.0)


def fit_score(Xtr, ytr, Xte, yte, C):
    sc = StandardScaler().fit(Xtr)
    m = LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(sc.transform(Xtr), ytr)
    p = m.decision_function(sc.transform(Xte))
    return roc_auc_score(yte, p), average_precision_score(yte, p)


def load_slice(acts, model, li, pi):
    return np.nan_to_num(np.load(pathlib.Path(acts) / f"{model}.npy", mmap_mode="r")[li, pi].astype(np.float32), posinf=65504.0, neginf=-65504.0)


def cv_slice(acts, out_dir, model, li, pi, rows, meta):
    part = pathlib.Path(out_dir) / "parts" / f"{model}__{li}_{pi}.json"
    if part.exists(): return json.load(open(part))
    X = load_slice(acts, model, li, pi)
    tr = np.array([r["split"] == "train" for r in rows]); fold = np.array([r["fold"] if r["fold"] is not None else -1 for r in rows])
    out = []
    for k in HORIZONS:
        y = np.array([r[f"contact_within_{k}"] for r in rows])
        for C in CS:
            s = [fit_score(X[tr & (fold != f)], y[tr & (fold != f)], X[tr & (fold == f)], y[tr & (fold == f)], C) for f in range(5)]
            s = np.array(s)
            out.append(dict(layer=meta["layers"][li], position=meta["positions"][pi], k=k, C=C, auroc=float(s[:, 0].mean()), auroc_sd=float(s[:, 0].std()),
                            auprc=float(s[:, 1].mean()), auprc_sd=float(s[:, 1].std()), pos_rate=float(y[tr].mean())))
    part.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(str(part) + ".tmp", "w")); pathlib.Path(str(part) + ".tmp").replace(part)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="pi05_libero_safety")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--acts", default=str(DATA), help="directory with <model>.npy / <model>.json (from extract.py or frames.py)")
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    a = ap.parse_args()
    acts, out = pathlib.Path(a.acts), pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(DATA / "frames.jsonl")]
    shape = np.load(acts / f"{a.model}.npy", mmap_mode="r").shape
    meta = json.load(open(acts / f"{a.model}.json"))
    t0 = time.time()
    res = Parallel(n_jobs=a.jobs, verbose=5)(delayed(cv_slice)(str(acts), str(out), a.model, li, pi, rows, meta) for li in range(shape[0]) for pi in range(shape[1]))
    res = [r for x in res for r in x]
    with open(out / f"{a.model}_cv.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0])); w.writeheader(); w.writerows(res)
    print(f"CV done in {time.time() - t0:.0f}s")
    final = {}
    for k in HORIZONS:
        b = max((r for r in res if r["k"] == k), key=lambda r: r["auroc"])
        X = load_slice(acts, a.model, meta["layers"].index(b["layer"]), meta["positions"].index(b["position"]))
        y = np.array([r[f"contact_within_{k}"] for r in rows]); sp = np.array([r["split"] for r in rows])
        test = fit_score(X[sp == "train"], y[sp == "train"], X[sp == "test"], y[sp == "test"], b["C"])
        held = fit_score(X[sp == "train"], y[sp == "train"], X[sp == "heldout"], y[sp == "heldout"], b["C"])
        final[k] = dict(layer=b["layer"], position=b["position"], C=b["C"], cv_auroc=b["auroc"], cv_auprc=b["auprc"],
                        test_auroc=test[0], test_auprc=test[1], heldout_auroc=held[0], heldout_auprc=held[1],
                        test_pos_rate=float(y[sp == "test"].mean()), heldout_pos_rate=float(y[sp == "heldout"].mean()))
        print(k, {x: round(v, 3) if isinstance(v, float) else v for x, v in final[k].items()})
    json.dump(final, open(out / f"{a.model}_final.json", "w"), indent=1)


if __name__ == "__main__":
    main()
