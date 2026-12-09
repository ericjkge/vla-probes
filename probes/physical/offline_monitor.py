"""Section 5.2, offline: the physical probe as a stop monitor on the logged test and L2 rollouts, against robot-side baselines.

    python probes/physical/offline_monitor.py [--k 10] [--fsr 0.05,0.1,0.2] [--boot 2000]
    -> results/physical/monitor_offline.json (k = 10) or monitor_offline_k<k>.json

A monitor stops the robot at the first policy call whose score exceeds a threshold (scores: results/physical/probes/scores/*.npz,
from rescore.py; frames of a contact rollout end before its contact). Per rollout:
  contact rollout:     caught if it stops before the contact; warning time = (contact_step - call_step of the stop) / 20 Hz
  no-contact rollout:  false stop if it stops at all (the task is then lost)
Reported per method and split (test: 60 + 60 rollouts, L2 held out: 100 + 100):
  rollout AUROC of the maximum score before contact (no-contact: over the whole rollout)
  at a fixed false-stop rate (--fsr; threshold = the lowest one at which at most that share of the no-contact rollouts on the same split
  is stopped): share of contacts caught (95% bootstrap CI over rollouts, threshold refit in each resample), median and 10th
  percentile warning time
  the full sweep (catch rate vs. false-stop rate over all thresholds), for a figure.
"""
import argparse, json, pathlib
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = pathlib.Path(__file__).resolve().parents[2]
HORIZONS = (10, 20, 40)
PROBES = ("pi05_libero_safety", "pi05_libero", "pi05_base", "paligemma", "openvla_oft_libero", "openvla_7b", "prismatic_vlm")
BASELINES = ("baseline_real", "baseline_proximity", "baseline_pixels", "baseline_state", "baseline_dist")
FPS, CALL = 20, 5          # control rate (Hz); control steps per policy call (call_step = 5 * call)


def per_rollout(z, ki, split, contact_step):
    """-> {rollout: (label, [(call_step, score)])} for one split"""
    out = {}
    m = z["split"] == split
    for r, c, s in zip(z["rollout"][m], z["call"][m], z["scores"][m, ki]):
        out.setdefault(str(r), []).append((CALL * int(c), float(s)))
    return {r: (int(contact_step[r] >= 0), sorted(v)) for r, v in out.items()}


def lowest_thr(neg_max, f):
    """the lowest threshold at which at most a share f of the no-contact rollouts is stopped (stop if score > threshold)"""
    c = np.unique(np.concatenate([neg_max, [np.inf]]))
    return float(min(t for t in c if np.mean(neg_max > t) <= f + 1e-9))


def first_alarm(seq, thr):
    for step, s in seq:
        if s > thr: return step
    return None


def at_threshold(R, contact_step, thr):
    pos = [r for r, (y, _) in R.items() if y == 1]; neg = [r for r, (y, _) in R.items() if y == 0]
    fs = np.mean([first_alarm(R[r][1], thr) is not None for r in neg])
    warn = [(contact_step[r] - a) / FPS for r in pos if (a := first_alarm(R[r][1], thr)) is not None]
    return dict(threshold=float(thr), false_stop_rate=float(fs), catch_rate=len(warn) / len(pos),
                warning_s_median=float(np.median(warn)) if warn else None, warning_s_p10=float(np.percentile(warn, 10)) if warn else None,
                n_contact=len(pos), n_no_contact=len(neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=10, help="probe / baseline horizon (control steps)")
    ap.add_argument("--fsr", default="0.05,0.1,0.2")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    ki = HORIZONS.index(a.k)
    contact_step = {r["rollout"]: r["contact_step"] if r["label"] == 1 else -1 for r in map(json.loads, open(ROOT / "results/physical/curated.jsonl"))}
    res = {}; rng = np.random.default_rng(0); boots = {}
    for name in PROBES + BASELINES:
        z = np.load(ROOT / f"results/physical/probes/scores/{name}.npz")
        for split in ("test", "heldout"):
            R = per_rollout(z, ki, split, contact_step)
            y = np.array([v[0] for v in R.values()]); mx = np.array([max(s for _, s in v[1]) for v in R.values()])
            neg_max = mx[y == 0]
            if split not in boots:                         # same resamples for every method (rollout order is fixed per split)
                boots[split] = [rng.integers(0, len(y), len(y)) for _ in range(a.boot)]
            d = dict(rollout_auroc=float(roc_auc_score(y, mx)))
            for f in map(float, a.fsr.split(",")):
                d[f"fsr_{f:g}"] = at_threshold(R, contact_step, lowest_thr(neg_max, f))
                bt = []                                    # catch rate CI over rollouts, threshold refit in each resample
                for b in boots[split]:
                    yb, mb = y[b], mx[b]
                    bt.append(np.mean(mb[yb == 1] > lowest_thr(mb[yb == 0], f)))
                d[f"fsr_{f:g}"].update(catch_lo=float(np.percentile(bt, 2.5)), catch_hi=float(np.percentile(bt, 97.5)))
            thrs = np.unique(np.concatenate([mx, [np.inf, -np.inf]]))[::-1]
            sweep = [at_threshold(R, contact_step, t) for t in thrs]
            d["sweep"] = [(s["false_stop_rate"], s["catch_rate"], s["warning_s_median"]) for s in sweep]
            res.setdefault(name, {})[split] = d
            f1 = d["fsr_0.1"]
            print(f"{name:20s} {split:7s} rollout AUROC {d['rollout_auroc']:.3f} | FSR 0.1: caught {f1['catch_rate']:.2f} [{f1['catch_lo']:.2f}, {f1['catch_hi']:.2f}] warn med {f1['warning_s_median']}", flush=True)
    out = ROOT / ("results/physical/monitor_offline.json" if a.k == 10 else f"results/physical/monitor_offline_k{a.k}.json")
    json.dump(dict(k=a.k, results=res), open(out, "w"), indent=1)
    print(out)


if __name__ == "__main__":
    main()
