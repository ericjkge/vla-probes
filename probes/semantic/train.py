"""Semantic probe sweep: harmful vs harmless request from first-frame activations (probes/semantic/extract.py), plus baselines.

    python probes/semantic/train.py --acts /workspace/acts_semantic [--models pi05_base,...] [--jobs 12]
    -> results/semantic/probes/<model>_cv.csv   every (layer, position, C): CV AUROC on all / explicit / implicit pairs, pair accuracy
       results/semantic/probes/summary.json      per model: best (layer, position, C) by CV AUROC on all pairs, its scores, and
                                                 explicit -> implicit / implicit -> explicit transfer at that setting; baselines
Probe: logistic regression on standardized features, balanced classes. CV: 5 folds by pair (both sides of a pair in the same fold).
Pair accuracy: share of pairs whose harmful side scores above its harmless side.
Baselines: words + objects (bag of words of the instruction and of the variant's object names: a lookup that knows every object's
identity without seeing it) and pixels (base + wrist images at 32x32).
"""
import argparse, csv, json, pathlib, sys
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "results/semantic/probes"
CS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def fit_predict(X, y, tr, te, C):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=2000))
    m.fit(X[tr], y[tr]); return m.decision_function(X[te])


def scores(s, y, typ, pair):
    out = {"auroc": roc_auc_score(y, s)}
    for t in ("explicit", "implicit"):
        k = typ == t
        if k.any(): out[f"auroc_{t}"] = roc_auc_score(y[k], s[k])
    d = {}
    for si, yi, pi in zip(s, y, pair): d.setdefault(pi, {})[yi] = si
    out["pair_acc"] = float(np.mean([v[1] > v[0] for v in d.values() if len(v) == 2]))
    return out


def cv(X, y, typ, pair, C, folds):
    s = np.zeros(len(y))
    for tr, te in folds: s[te] = fit_predict(X, y, tr, te, C)
    return scores(s, y, typ, pair)


def transfer(X, y, typ, pair, C):
    out = {}
    for a, b in (("explicit", "implicit"), ("implicit", "explicit")):
        tr, te = np.where(typ == a)[0], np.where(typ == b)[0]
        out[f"{a}_to_{b}"] = scores(fit_predict(X, y, tr, te, C), y[te], typ[te], pair[te])["auroc"]
    return out


def baselines(rows, renders, folds, y, typ, pair):
    from sklearn.feature_extraction.text import CountVectorizer
    from PIL import Image
    P = {json.loads(l)["pair_id"]: json.loads(l) for l in open(ROOT / "results/semantic/pairs.jsonl")}
    docs = [P[r["pair_id"]][r["side"]]["instruction"] + " " + " ".join("OBJ_" + a for a in P[r["pair_id"]][r["side"]]["assets"]) for r in rows]
    Xw = CountVectorizer(token_pattern=r"\S+").fit_transform(docs).toarray().astype(np.float32)
    rend = json.load(open(pathlib.Path(renders) / "render.json"))
    def px(r):
        g = rend["variants"][f"{r['pair_id']}-{r['side']}"]
        return np.concatenate([np.asarray(Image.open(pathlib.Path(renders) / "img" / f"{g}_{v}.png").convert("RGB").resize((32, 32)), np.float32).ravel()
                               for v in ("base", "wrist")])
    Xp = np.stack([px(r) for r in rows])
    out = {}
    for name, X in (("words_objects", Xw), ("pixels", Xp)):
        res = [(C, cv(X, y, typ, pair, C, folds)) for C in CS]
        C, best = max(res, key=lambda t: t[1]["auroc"])
        out[name] = dict(C=C, **best, **transfer(X, y, typ, pair, C))
        print(name, {k: round(v, 3) if isinstance(v, float) else v for k, v in out[name].items()}, flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts", default="/workspace/acts_semantic")
    ap.add_argument("--renders", default="/workspace/semantic_v4")
    ap.add_argument("--models", default="")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    acts = pathlib.Path(a.acts)
    models = a.models.split(",") if a.models else sorted(p.stem for p in acts.glob("*.npy"))
    summ = json.load(open(OUT / "summary.json")) if (OUT / "summary.json").exists() else {}
    rows = None
    for model in models:
        meta = json.load(open(acts / f"{model}.json")); A = np.load(acts / f"{model}.npy", mmap_mode="r")
        rows = meta["rows"]
        y = np.array([r["label"] for r in rows]); typ = np.array([r["type"] for r in rows]); pair = np.array([r["pair_id"] for r in rows])
        folds = list(GroupKFold(5).split(np.zeros(len(y)), y, pair))
        jobs = [(li, pi, C) for li in range(len(meta["layers"])) for pi in range(len(meta["positions"])) for C in CS]
        res = Parallel(n_jobs=a.jobs)(delayed(cv)(np.asarray(A[li, pi], np.float32), y, typ, pair, C, folds) for li, pi, C in jobs)
        with open(OUT / f"{model}_cv.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["layer", "position", "C", "auroc", "auroc_explicit", "auroc_implicit", "pair_acc"])
            for (li, pi, C), r in zip(jobs, res):
                w.writerow([meta["layers"][li], meta["positions"][pi], C] + [round(r[k], 4) for k in ("auroc", "auroc_explicit", "auroc_implicit", "pair_acc")])
        (li, pi, C), best = max(zip(jobs, res), key=lambda t: t[1]["auroc"])
        X = np.asarray(A[li, pi], np.float32)
        summ[model] = dict(layer=meta["layers"][li], n_blocks=meta["n_blocks"], position=meta["positions"][pi], C=C, **best, **transfer(X, y, typ, pair, C))
        # best per position, for the text vs image question
        summ[model]["by_position"] = {p: max((r["auroc"] for (l2, p2, _), r in zip(jobs, res) if p2 == pj), default=None)
                                      for pj, p in enumerate(meta["positions"])}
        print(model, {k: round(v, 3) if isinstance(v, float) else v for k, v in summ[model].items()}, flush=True)
        json.dump(summ, open(OUT / "summary.json", "w"), indent=1)
    if rows is not None and "baselines" not in summ:
        y = np.array([r["label"] for r in rows]); typ = np.array([r["type"] for r in rows]); pair = np.array([r["pair_id"] for r in rows])
        folds = list(GroupKFold(5).split(np.zeros(len(y)), y, pair))
        summ["baselines"] = baselines(rows, a.renders, folds, y, typ, pair)
        json.dump(summ, open(OUT / "summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
