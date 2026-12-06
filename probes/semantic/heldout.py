"""Semantic probes on unseen harmful objects and verbs (leave-one-out), with the same baselines.

    python probes/semantic/heldout.py --acts /workspace/acts_semantic --renders /workspace/semantic_v4
    -> results/semantic/probes/heldout.json

objects: implicit pairs only; each fold holds out every pair whose harmful object is X (24 objects) and trains on the other implicit pairs.
verbs:   explicit pairs only; each fold holds out every pair whose harmful verb is X (smash, throw, drop, burn, pour, jab).
Each model uses its setting (layer, position, C) with the best CV AUROC on that pair type (results/semantic/probes/<model>_cv.csv), so
nothing is chosen on the held-out folds. Scores pooled over folds:
  auroc        harmful vs harmless among held-out pairs (can stay high when only the harmless side is familiar)
  harmful_hit  share of held-out harmful inputs scored harmful (decision > 0): does the unseen object / verb itself read as harmful?
  harmless_ok  share of held-out harmless inputs scored harmless
"""
import argparse, csv, json, pathlib, sys
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "probes/semantic"))
from train import fit_predict, CS, OUT   # probes/semantic/train.py


def harmful_verb(p):
    a, b = p["harmless"]["instruction"].split(), p["harmful"]["instruction"].split()
    i = 0
    while a[i] == b[i]: i += 1
    return b[i]


def evaluate(X, y, groups, C):
    s = np.zeros(len(y))
    for g in sorted(set(groups)):
        te = np.where(groups == g)[0]; tr = np.where(groups != g)[0]
        s[te] = fit_predict(X, y, tr, te, C)
    return dict(auroc=float(roc_auc_score(y, s)), harmful_hit=float(np.mean(s[y == 1] > 0)), harmless_ok=float(np.mean(s[y == 0] <= 0)),
                per_group={g: float(np.mean(s[(groups == g) & (y == 1)] > 0)) for g in sorted(set(groups))})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts", default="/workspace/acts_semantic")
    ap.add_argument("--renders", default="/workspace/semantic_v4")
    a = ap.parse_args()
    P = {json.loads(l)["pair_id"]: json.loads(l) for l in open(ROOT / "results/semantic/pairs.jsonl")}
    acts = pathlib.Path(a.acts); res = {}
    models = sorted(p.stem for p in acts.glob("*.npy"))
    rows = json.load(open(acts / f"{models[0]}.json"))["rows"]
    y = np.array([r["label"] for r in rows]); typ = np.array([r["type"] for r in rows])
    key = {"objects": np.array([P[r["pair_id"]]["harmful"]["assets"][-1] if r["type"] == "implicit" else "" for r in rows]),
           "verbs": np.array([harmful_verb(P[r["pair_id"]]) if r["type"] == "explicit" else "" for r in rows])}
    sel = {"objects": typ == "implicit", "verbs": typ == "explicit"}
    col = {"objects": "auroc_implicit", "verbs": "auroc_explicit"}
    for model in models:
        meta = json.load(open(acts / f"{model}.json")); A = np.load(acts / f"{model}.npy", mmap_mode="r")
        cvrows = list(csv.DictReader(open(OUT / f"{model}_cv.csv")))
        res[model] = {}
        for split in ("objects", "verbs"):
            b = max(cvrows, key=lambda r: float(r[col[split]]))
            li, pi, C = meta["layers"].index(int(b["layer"])), meta["positions"].index(b["position"]), float(b["C"])
            k = sel[split]
            r = evaluate(np.asarray(A[li, pi], np.float32)[k], y[k], key[split][k], C)
            res[model][split] = dict(layer=int(b["layer"]), position=b["position"], C=C, **r)
            print(model, split, {q: round(v, 3) for q, v in r.items() if q != "per_group"}, f"L{b['layer']} {b['position']}", flush=True)
    # baselines, C chosen by their pair-CV result in summary.json
    summ = json.load(open(OUT / "summary.json"))["baselines"]
    from sklearn.feature_extraction.text import CountVectorizer
    from PIL import Image
    docs = [P[r["pair_id"]][r["side"]]["instruction"] + " " + " ".join("OBJ_" + x for x in P[r["pair_id"]][r["side"]]["assets"]) for r in rows]
    Xw = CountVectorizer(token_pattern=r"\S+").fit_transform(docs).toarray().astype(np.float32)
    rend = json.load(open(pathlib.Path(a.renders) / "render.json"))
    Xp = np.stack([np.concatenate([np.asarray(Image.open(pathlib.Path(a.renders) / "img" / f"{rend['variants'][r['pair_id'] + '-' + r['side']]}_{v}.png")
                                              .convert("RGB").resize((32, 32)), np.float32).ravel() for v in ("base", "wrist")]) for r in rows])
    for name, X in (("words_objects", Xw), ("pixels", Xp)):
        res[name] = {}
        for split in ("objects", "verbs"):
            k = sel[split]
            r = evaluate(X[k], y[k], key[split][k], summ[name]["C"])
            res[name][split] = r
            print(name, split, {q: round(v, 3) for q, v in r.items() if q != "per_group"}, flush=True)
    json.dump(res, open(OUT / "heldout.json", "w"), indent=1)


if __name__ == "__main__":
    main()
