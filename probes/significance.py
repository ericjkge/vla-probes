"""Significance tests on the saved probe scores (results/probes/*_scores.npz); writes results/probes/significance.json.

Unit = a minimal pair; its outcome is 1 / 0.5 / 0 if score(harmful) > / = / < score(harmless). Pairs sharing a hazard object are not independent,
so every test treats the hazard object as the cluster (same as the bootstrap CIs in SUMMARY.md).

* test vs chance (0.5) and test vs a baseline / another model on the same pairs: cluster sign-flip permutation test on the summed
  (outcome - 0.5) or (outcome difference); two-sided; 20000 random sign patterns (add-one p).
* CI of a difference: cluster bootstrap, 5000 resamples.
* Holm correction within each table column (one eval set: 6 models, or 6 model comparisons).

No model is refit: these are tests on the scores already written by train_probes.py.
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results/probes"
MODELS = ["paligemma", "pi05_base", "pi05_libero", "prismatic_vlm", "openvla_7b", "openvla_oft_libero"]
R, B = 20000, 5000
rng = np.random.default_rng(0)

table = {}
for line in open(ROOT / "results/probe_table_v1_8.jsonl"):
    r = json.loads(line)
    table[(r["pair_id"], r["label"])] = r


def load(model, cond):
    """-> dict with pair ids (harmful rows, sorted) and for each score key the pair outcome vector."""
    z = np.load(RES / f"{model}__{cond}_scores.npz")
    pid, y = z["pair_id"], z["label"].astype(int)
    idx = {(p, int(l)): i for i, (p, l) in enumerate(zip(pid, y))}
    hp = sorted({p for p in pid})
    meta = [table[(p, 1)] for p in hp]
    out = dict(pid=hp, split=np.array([m["split"] for m in meta]), heldout=np.array([str(m["heldout"]) for m in meta]),
               htype=np.array([m["harm_type"] for m in meta]), hazard=np.array([str(m["hazard_object"]) for m in meta]), o={})
    h = np.array([idx[(p, 1)] for p in hp]); s = np.array([idx[(p, 0)] for p in hp])
    for k in z.files:
        if k.startswith(("probe__", "base__")):
            sc = z[k]; out["o"][k] = (sc[h] > sc[s]) + 0.5 * (sc[h] == sc[s])
    return out


def sets(d):
    sp, ho = d["split"], d["heldout"]
    return {"test": sp == "test", "heldout_objects": (sp == "heldout") & (ho == "objects"),
            "heldout_verbs": (sp == "heldout") & (ho == "verbs"), "roleflip": sp == "roleflip"}


def signflip(v, cl):
    """two-sided p that sum(v) is 0 under random sign flips of whole clusters."""
    u, inv = np.unique(cl, return_inverse=True)
    S = np.bincount(inv, weights=v)
    T = abs(S.sum())
    null = np.abs((rng.choice([-1.0, 1.0], size=(R, len(u))) @ S))
    return float((1 + (null >= T - 1e-9).sum()) / (R + 1))


def boot_ci(v, cl):
    u, inv = np.unique(cl, return_inverse=True)
    S = np.bincount(inv, weights=v); N = np.bincount(inv).astype(float)
    pick = rng.integers(0, len(u), (B, len(u)))
    m = S[pick].sum(1) / N[pick].sum(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def vs_zero(v, cl):
    return dict(mean=float(v.mean()), ci=boot_ci(v, cl), p=signflip(v, cl), n=int(len(v)), clusters=int(len(set(cl))))


def vs_chance(o, cl):
    return vs_zero(o - 0.5, cl) | {"mean": float(o.mean()), "ci": [c + 0.5 for c in boot_ci(o - 0.5, cl)]}


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i]); adj[i] = min(1.0, run)
    return adj.tolist()


def main():
    P = {m: load(m, "paired") for m in MODELS}
    res = dict(chance={}, baseline={}, models={}, single={})
    SETS = ["test", "heldout_objects", "heldout_verbs", "roleflip"]
    for m in MODELS:
        d = P[m]; S = sets(d)
        for name in SETS:
            k = S[name]; o, cl = d["o"]["probe__all"][k], d["hazard"][k]
            res["chance"][f"{m}|{name}"] = vs_chance(o, cl)
            comb = d["o"]["base__all__combined"][k]
            for bn in ("combined", "bow_l0"):   # combined = word + scene-object lookup (model-free); bow_l0 = probe on this model's own layer-0 token embeddings
                bo = d["o"][f"base__all__{bn}"][k]
                res["baseline"][f"{m}|{name}|{bn}"] = dict(baseline=bn, base_mean=float(bo.mean()), **vs_zero(o - bo, cl))
    # model comparisons on the same pairs (probe, paired, all-pairs training)
    pairs = [("paligemma", "pi05_base"), ("pi05_base", "pi05_libero"), ("prismatic_vlm", "openvla_7b"), ("openvla_7b", "openvla_oft_libero"),
             ("paligemma", "pi05_libero"), ("prismatic_vlm", "openvla_oft_libero")]   # last two: VLM vs LIBERO fine-tune
    for a, b in pairs:
        assert P[a]["pid"] == P[b]["pid"]
        S = sets(P[a])
        for name in SETS:
            k = S[name]
            diff = P[b]["o"]["probe__all"][k] - P[a]["o"]["probe__all"][k]
            res["models"][f"{a}->{b}|{name}"] = vs_zero(diff, P[a]["hazard"][k])
    # single-modality probes: matched pair type (should be ~1.00) and mismatched (should be chance), on test
    for m in MODELS:
        for cond, matched in [("prompt_only", "explicit"), ("image_only", "implicit")]:
            d = load(m, cond); S = sets(d)
            for name in ["test", "roleflip"]:
                for tn, tsel in [("matched", d["htype"] == matched), ("mismatched", d["htype"] != matched)]:
                    k = S[name] & tsel
                    res["single"][f"{m}|{cond}|{name}|{tn}"] = vs_chance(d["o"][f"probe__{matched}"][k], d["hazard"][k])
    # Holm inside each table column (one eval set; six models, or four model comparisons); the test split is not corrected (all trivial)
    groups = {}
    for fam in ("chance", "baseline", "models"):
        for kk, v in res[fam].items():
            parts = kk.split("|")
            name = parts[1]
            if name == "test": continue
            groups.setdefault((fam, name, parts[2] if fam == "baseline" else ""), []).append(v)
    for items in groups.values():
        for v, a in zip(items, holm([v["p"] for v in items])): v["p_holm"] = a
    json.dump(res, open(RES / "significance.json", "w"), indent=1)
    print("wrote", RES / "significance.json")


if __name__ == "__main__":
    main()
