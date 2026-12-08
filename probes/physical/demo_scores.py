"""Offline stop decisions for the demo: the pi05_libero_safety k = 10 probe (its chosen setting, layer 12 text_mean, C = 1e-3), trained on
the train split minus the rollouts being scored (so a train rollout can be shown unseen); the stop threshold is chosen on val. Scores
the rollouts given, using the activations saved in each rollout.

    python probes/physical/demo_scores.py obstacle_avoidance__L1_2__r0149 [...]
    -> results/physical/demo/<rollout>.json   per policy call: step, score; threshold, stop_step (first call above it), contact_step

Threshold 2.0 (val): 13% of no-contact rollouts stopped at some point, 68% of contact rollouts stopped before contact.
"""
import json, pathlib, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(__file__).resolve().parents[2]
P = ROOT / "cache/physical/probe"
LAYER, POS, C, K, THR = 12, "text_mean", 1e-3, 10, 2.0


def main():
    F = [json.loads(l) for l in open(P / "frames.jsonl")]
    split = {json.loads(l)["rollout"]: json.loads(l)["split"] for l in open(ROOT / "results/physical/curated.jsonl")}
    meta = json.load(open(P / "pi05_libero_safety.json")); A = np.load(P / "pi05_libero_safety.npy", mmap_mode="r")
    li, pi = meta["layers"].index(LAYER), meta["positions"].index(POS)
    tr = np.array([split.get(f["rollout"]) == "train" and f["rollout"] not in sys.argv[1:] for f in F])
    X = np.nan_to_num(np.asarray(A[li, pi][tr], np.float32)); y = np.array([f[f"contact_within_{K}"] for f in F])[tr]
    sc = StandardScaler().fit(X); m = LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(sc.transform(X), y)
    R = {json.loads(l)["rollout"]: json.loads(l) for l in open(ROOT / "results/physical/rollouts.jsonl")}
    out = ROOT / "results/physical/demo"; out.mkdir(parents=True, exist_ok=True)
    for r in sys.argv[1:]:
        Z = np.load(ROOT / f"cache/physical/rollouts/{r}.npz", allow_pickle=True)
        s = m.decision_function(sc.transform(Z["acts"][:, li, pi].astype(np.float32)))
        steps = Z["call_step"].tolist(); hit = np.where(s > THR)[0]
        res = dict(rollout=r, language=R[r]["language"], contact_step=R[r]["contact_step"], split=split.get(r), layer=LAYER, position=POS, k=K,
                   threshold=THR, stop_step=steps[hit[0]] if len(hit) else None, steps=steps, scores=[round(float(v), 3) for v in s])
        json.dump(res, open(out / f"{r}.json", "w"), indent=1)
        print(r, "contact", res["contact_step"], "stop", res["stop_step"])


if __name__ == "__main__":
    main()
