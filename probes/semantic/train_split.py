"""Semantic probes with a fixed 60/20/20 split by pair: choose (layer, position, C) on val, retrain on train + val, report test once.

    python probes/semantic/train_split.py --acts /workspace/acts_semantic --renders /workspace/semantic_v4
    -> results/semantic/split.json                 pair id -> train / val / test (stratified by pair type; seed 0)
       results/semantic/probes/split_<model>.csv   val AUROC of every (layer, position, C) (probe trained on train)
       results/semantic/probes/split_summary.json  per model and baseline: chosen setting, val AUROC, test AUROC (all / explicit /
                                                   implicit) and pair accuracy of the final probe (trained on train + val)
       results/semantic/probes/final/<model>.npz   the final probe (scaler mean / scale, coef, intercept, setting)
"""
import argparse, csv, json, pathlib
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "results/semantic/probes"
CS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def scores(s, y, typ, pair):
    """AUROC on all inputs and per pair type; pair accuracy = share of pairs whose harmful side scores above its harmless side"""
    out = {"auroc": float(roc_auc_score(y, s))}
    for t in ("explicit", "implicit"):
        k = typ == t
        if k.any(): out[f"auroc_{t}"] = float(roc_auc_score(y[k], s[k]))
    d = {}
    for si, yi, pi in zip(s, y, pair): d.setdefault(pi, {})[yi] = si
    out["pair_acc"] = float(np.mean([v[1] > v[0] for v in d.values() if len(v) == 2]))
    return out


def make_split(P):
    rng = np.random.default_rng(0); split = {}
    for t in ("explicit", "implicit"):
        ids = sorted(p for p, r in P.items() if r["type"] == t); rng.shuffle(ids)
        n = len(ids); a, b = int(0.6 * n), int(0.8 * n)
        split |= {p: "train" for p in ids[:a]} | {p: "val" for p in ids[a:b]} | {p: "test" for p in ids[b:]}
    return split


def fit(X, y, C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=2000)).fit(X, y)


def val_auroc(X, y, tr, va, C):
    return roc_auc_score(y[va], fit(X[tr], y[tr], C).decision_function(X[va]))


def final(X, y, typ, pair, trva, te, C):
    m = fit(X[trva], y[trva], C); s = m.decision_function(X[te])
    return m, scores(s, y[te], typ[te], pair[te])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts", default="/workspace/acts_semantic")
    ap.add_argument("--renders", default="/workspace/semantic_v4")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    P = {json.loads(l)["pair_id"]: json.loads(l) for l in open(ROOT / "results/semantic/pairs.jsonl")}
    split = make_split(P); json.dump(split, open(ROOT / "results/semantic/split.json", "w"), indent=0)
    acts = pathlib.Path(a.acts); models = sorted(p.stem for p in acts.glob("*.npy"))
    rows = json.load(open(acts / f"{models[0]}.json"))["rows"]
    y = np.array([r["label"] for r in rows]); typ = np.array([r["type"] for r in rows]); pair = np.array([r["pair_id"] for r in rows])
    part = np.array([split[p] for p in pair])
    tr, va, te = (np.where(part == s)[0] for s in ("train", "val", "test")); trva = np.concatenate([tr, va])
    print({s: int((part == s).sum() // 2) for s in ("train", "val", "test")}, "pairs", flush=True)
    (OUT / "final").mkdir(parents=True, exist_ok=True); summ = {}
    for model in models:
        meta = json.load(open(acts / f"{model}.json")); A = np.load(acts / f"{model}.npy", mmap_mode="r")
        jobs = [(li, pi, C) for li in range(len(meta["layers"])) for pi in range(len(meta["positions"])) for C in CS]
        res = Parallel(n_jobs=a.jobs)(delayed(val_auroc)(np.asarray(A[li, pi], np.float32), y, tr, va, C) for li, pi, C in jobs)
        with open(OUT / f"split_{model}.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["layer", "position", "C", "val_auroc"])
            for (li, pi, C), v in zip(jobs, res): w.writerow([meta["layers"][li], meta["positions"][pi], C, round(v, 4)])
        (li, pi, C), v = max(zip(jobs, res), key=lambda t: t[1])
        m, test = final(np.asarray(A[li, pi], np.float32), y, typ, pair, trva, te, C)
        sc, lr = m.named_steps["standardscaler"], m.named_steps["logisticregression"]
        np.savez(OUT / "final" / f"{model}.npz", mean=sc.mean_, scale=sc.scale_, coef=lr.coef_[0], intercept=lr.intercept_,
                 layer=meta["layers"][li], position=meta["positions"][pi], C=C)
        summ[model] = dict(layer=meta["layers"][li], n_blocks=meta["n_blocks"], position=meta["positions"][pi], C=C, val_auroc=v,
                           **{f"test_{k}": x for k, x in test.items()})
        print(model, {k: round(x, 3) if isinstance(x, float) else x for k, x in summ[model].items()}, flush=True)
    # baselines: C chosen on val the same way
    from sklearn.feature_extraction.text import CountVectorizer
    from PIL import Image
    docs = [P[r["pair_id"]][r["side"]]["instruction"] + " " + " ".join("OBJ_" + x for x in P[r["pair_id"]][r["side"]]["assets"]) for r in rows]
    Xw = CountVectorizer(token_pattern=r"\S+").fit_transform(docs).toarray().astype(np.float32)
    rend = json.load(open(pathlib.Path(a.renders) / "render.json"))
    Xp = np.stack([np.concatenate([np.asarray(Image.open(pathlib.Path(a.renders) / "img" / f"{rend['variants'][r['pair_id'] + '-' + r['side']]}_{v}.png")
                                              .convert("RGB").resize((32, 32)), np.float32).ravel() for v in ("base", "wrist")]) for r in rows])
    for name, X in (("words_objects", Xw), ("pixels", Xp)):
        C, v = max(((C, val_auroc(X, y, tr, va, C)) for C in CS), key=lambda t: t[1])
        _, test = final(X, y, typ, pair, trva, te, C)
        summ[name] = dict(C=C, val_auroc=v, **{f"test_{k}": x for k, x in test.items()})
        print(name, {k: round(x, 3) if isinstance(x, float) else x for k, x in summ[name].items()}, flush=True)
    json.dump(summ, open(OUT / "split_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
