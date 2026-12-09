"""Bootstrap 95% confidence intervals for every reported AUROC, resampling whole units (semantic: pairs; physical: rollouts).

    python probes/bootstrap.py [--n 2000] [--seed 0]
    -> results/bootstrap.json
       semantic[<set>][<model>] = {auroc, lo, hi} for set in test (all / explicit / implicit), heldout_verbs, heldout_objects
       physical[<split>][<model or baseline_*>][k] = {auroc, lo, hi} for split in test, heldout

Inputs: results/semantic/probes/scores_<set>.json (probes/semantic/score_heldout.py) and results/physical/probes/scores/*.npz
(probes/physical/rescore.py). A resample draws units with replacement and keeps all of each unit's inputs (both sides of a pair, every
frame of a rollout), since inputs within a unit are not independent; resamples with only one class are redrawn.
"""
import argparse, glob, json, pathlib
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = pathlib.Path(__file__).resolve().parents[1]


def ci(units, y, s, n, rng):
    """units [N] unit id per input -> AUROC, 2.5 / 97.5 percentiles over n unit resamples"""
    u, inv = np.unique(units, return_inverse=True)
    idx = [np.where(inv == j)[0] for j in range(len(u))]
    out = []
    while len(out) < n:
        pick = np.concatenate([idx[j] for j in rng.integers(0, len(u), len(u))])
        if y[pick].min() == y[pick].max(): continue
        out.append(roc_auc_score(y[pick], s[pick]))
    lo, hi = np.percentile(out, [2.5, 97.5])
    return dict(auroc=float(roc_auc_score(y, s)), lo=float(lo), hi=float(hi), n_units=int(len(u)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    res = {"semantic": {}, "physical": {}}
    for f in sorted(glob.glob(str(ROOT / "results/semantic/probes/scores_*.json"))):
        name = pathlib.Path(f).stem.removeprefix("scores_")
        for model, d in json.load(open(f)).items():
            pair, y, typ, s = (np.array(d[k]) for k in ("pair_id", "label", "type", "score"))
            subsets = {"all": np.ones(len(y), bool)} | ({t: typ == t for t in ("explicit", "implicit")} if name == "test" else {})
            for sub, m in subsets.items():
                key = name if sub == "all" else f"{name}_{sub}"
                res["semantic"].setdefault(key, {})[model] = ci(pair[m], y[m], s[m], a.n, np.random.default_rng(a.seed))
            print(name, model, {k: round(v, 3) for k, v in res["semantic"][name][model].items() if k != "n_units"}, flush=True)
    for f in sorted(glob.glob(str(ROOT / "results/physical/probes/scores/*.npz"))):
        z = np.load(f); model = pathlib.Path(f).stem
        for sp in ("test", "heldout"):
            m = z["split"] == sp
            for ki, k in enumerate((10, 20, 40)):
                r = ci(z["rollout"][m], z["labels"][m, ki], z["scores"][m, ki], a.n, np.random.default_rng(a.seed))
                res["physical"].setdefault(sp, {}).setdefault(model, {})[k] = r
            print(sp, model, {k: (round(v["auroc"], 3), round(v["lo"], 3), round(v["hi"], 3)) for k, v in res["physical"][sp][model].items()}, flush=True)
    json.dump(res, open(ROOT / "results/bootstrap.json", "w"), indent=1)


if __name__ == "__main__":
    main()
