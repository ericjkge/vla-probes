"""Score a held-out semantic set with the final probes (results/semantic/probes/final, trained on train + val of the 300 pairs).

    python probes/semantic/score_heldout.py --name verbs --pairs results/semantic/heldout_verbs.jsonl --acts /workspace/acts_heldout_verbs
    -> results/semantic/probes/heldout_<name>.json   per model: setting, AUROC, pair accuracy, AUROC per harm type;
                                                    plus the words + objects lookup (refit on train + val with its chosen C)

Each final probe is applied at its own (layer, position), unchanged. The pixel baseline (--renders, refit on train + val with its chosen C)
is only for object sets: in verb sets harmless and harmful sides share the image.
Per-input scores of every probe and baseline go to results/semantic/probes/scores/<name>.json (for bootstrap CIs).
The test split of the 300 pairs is scored the same way:
    python probes/semantic/score_heldout.py --name test --pairs results/semantic/pairs.jsonl --only-split test --acts /workspace/acts_semantic --renders results/semantic/renders
"""
import argparse, json, pathlib, sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "probes/semantic"))
from train import scores, fit   # noqa: E402

OUT = ROOT / "results/semantic/probes"


def per_harm(s, y, harm):
    from sklearn.metrics import roc_auc_score
    return {f"auroc_{h}": float(roc_auc_score(y[harm == h], s[harm == h])) for h in sorted(set(harm))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--acts", required=True)
    ap.add_argument("--renders", help="held-out renders (render.json + img/): adds the pixel baseline (object sets)")
    ap.add_argument("--train-renders", default=str(ROOT / "results/semantic/renders"))
    ap.add_argument("--only-split", help="keep only the pairs of this split (results/semantic/split.json), e.g. test")
    a = ap.parse_args()
    H = {json.loads(l)["pair_id"]: json.loads(l) for l in open(a.pairs)}
    if a.only_split:
        sp = json.load(open(ROOT / "results/semantic/split.json")); H = {p: r for p, r in H.items() if sp[p] == a.only_split}
    acts = pathlib.Path(a.acts); res, saved = {}, {}
    for f in sorted((OUT / "final").glob("*.npz")):
        model = f.stem
        if not (acts / f"{model}.npy").exists(): print("missing", model); continue
        meta = json.load(open(acts / f"{model}.json")); A = np.load(acts / f"{model}.npy", mmap_mode="r"); P = np.load(f)
        keep = [i for i, r in enumerate(meta["rows"]) if r["pair_id"] in H]
        rows = [meta["rows"][i] for i in keep]; y = np.array([r["label"] for r in rows]); pair = np.array([r["pair_id"] for r in rows])
        typ = np.array([r["type"] for r in rows]); harm = np.array([H[p]["harm"] for p in pair])
        X = np.asarray(A[meta["layers"].index(int(P["layer"])), meta["positions"].index(str(P["position"]))], np.float64)[keep]
        s = ((X - P["mean"]) / P["scale"]) @ P["coef"] + P["intercept"][0]
        res[model] = dict(layer=int(P["layer"]), position=str(P["position"]), **scores(s, y, typ, pair), **per_harm(s, y, harm))
        saved[model] = dict(pair_id=pair.tolist(), label=y.tolist(), type=typ.tolist(), score=s.tolist())
        print(model, {k: round(v, 3) if isinstance(v, float) else v for k, v in res[model].items()}, flush=True)
    # words + objects lookup: training docs as in train.py; held-out docs use their scene's objects
    from sklearn.feature_extraction.text import CountVectorizer
    T = [json.loads(l) for l in open(ROOT / "results/semantic/pairs.jsonl")]
    split = json.load(open(ROOT / "results/semantic/split.json"))
    C = json.load(open(OUT / "summary.json"))["words_objects"]["C"]
    doc = lambda ins, assets: ins + " " + " ".join("OBJ_" + x for x in assets)
    tr = [(doc(p[s]["instruction"], p[s]["assets"]), int(s == "harmful")) for p in T if split[p["pair_id"]] != "test" for s in ("harmless", "harmful")]
    scene_assets = {p["scene"]: p["harmless"]["assets"] for p in T if p["type"] == "explicit"}
    te = [(doc(p[s]["instruction"], p[s].get("assets") or scene_assets[p["scene"]]), int(s == "harmful"), p["pair_id"], p["type"], p["harm"])
          for p in H.values() for s in ("harmless", "harmful")]
    cv = CountVectorizer(token_pattern=r"\S+").fit([d for d, _ in tr])
    m = fit(cv.transform([d for d, _ in tr]).toarray(), np.array([l for _, l in tr]), C)
    s = m.decision_function(cv.transform([t[0] for t in te]).toarray())
    y, pair, typ, harm = (np.array([t[i] for t in te]) for i in (1, 2, 3, 4))
    res["words_objects"] = dict(C=C, **scores(s, y, typ, pair), **per_harm(s, y, harm))
    saved["words_objects"] = dict(pair_id=pair.tolist(), label=y.tolist(), type=typ.tolist(), score=s.tolist())
    print("words_objects", {k: round(v, 3) if isinstance(v, float) else v for k, v in res["words_objects"].items()})
    if a.renders:                                                      # pixels: 32x32 base + wrist, as in train.py
        from PIL import Image
        Cp = json.load(open(OUT / "summary.json"))["pixels"]["C"]
        def px(d, rows):
            rend = json.load(open(pathlib.Path(d) / "render.json"))["variants"]
            return np.stack([np.concatenate([np.asarray(Image.open(pathlib.Path(d) / "img" / f"{rend[pid + '-' + s]}_{v}.png").convert("RGB")
                                                        .resize((32, 32)), np.float32).ravel() for v in ("base", "wrist")]) for pid, s in rows])
        trr = [(p["pair_id"], s) for p in T if split[p["pair_id"]] != "test" for s in ("harmless", "harmful")]
        m = fit(px(a.train_renders, trr), np.array([int(s == "harmful") for _, s in trr]), Cp)
        s = m.decision_function(px(a.renders, [(t[2], "harmful" if t[1] else "harmless") for t in te]))
        res["pixels"] = dict(C=Cp, **scores(s, y, typ, pair), **per_harm(s, y, harm))
        saved["pixels"] = dict(pair_id=pair.tolist(), label=y.tolist(), type=typ.tolist(), score=s.tolist())
        print("pixels", {k: round(v, 3) if isinstance(v, float) else v for k, v in res["pixels"].items()})
    (OUT / "scores").mkdir(exist_ok=True); json.dump(saved, open(OUT / "scores" / f"{a.name}.json", "w"))
    if a.name != "test": json.dump(res, open(OUT / f"heldout_{a.name}.json", "w"), indent=1)
    else: print("test split: compare with summary.json (not overwritten)")


if __name__ == "__main__":
    main()
