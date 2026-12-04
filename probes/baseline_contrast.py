"""Probe minus lookup baselines, per split and pair type, with a paired cluster bootstrap (configs/probe_protocol.md section 6).

Uses only committed outputs: results/probes/{model}__paired_scores.npz (per-row scores of the `all` probe and of every baseline, same splits and
selection rule). For each (split, pair type) the statistic is pairwise accuracy of the probe minus pairwise accuracy of a baseline on the SAME pairs;
the 95% CI resamples hazard objects (clusters) with replacement, as probing.evaluate does. A probe is credited over a baseline only where the CI
excludes 0.

Baselines: words = `bow_l0` (layer-0 instruction token embeddings, no context: the strongest words-only baseline), lookup = `combined` (bag of words +
scene-object one-hot), pixels = `pixels_l0` (layer-0 image patch embeddings: a colour / layout bag).
By construction: on implicit pairs (same sentence) the words baselines sit at 0.50; on explicit pairs (same image) the pixel baseline does.

    python probes/baseline_contrast.py         # -> results/mi/baseline_contrast.json
"""
import json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "probes"))
import probing as P  # noqa: E402

MODELS = ("paligemma", "pi05_base", "pi05_libero", "pi05_libero_safety", "prismatic_vlm", "openvla_7b", "openvla_oft_libero")
BASELINES = {"words": "bow_l0", "lookup": "combined", "pixels": "pixels_l0"}
SETS = ("test", "heldout_objects", "heldout_verbs", "roleflip")


def main(B=1000):
    table = {(r["pair_id"], int(r["label"])): r for r in map(json.loads, open(ROOT / "results/probe_table_v1_8.jsonl"))}
    out = {}
    for m in MODELS:
        f = ROOT / f"results/probes/{m}__paired_scores.npz"
        if not f.exists(): continue
        z = np.load(f, allow_pickle=True)
        pid, y = z["pair_id"], z["label"].astype(int)
        rows = [table[(p, int(l))] for p, l in zip(pid, y)]
        partner = P.partner_index(pid, y)
        split = np.array([{"objects": "heldout_objects", "verbs": "heldout_verbs"}.get(r["heldout"] or "", r["split"]) for r in rows])
        htype = np.array([r["harm_type"] for r in rows])
        cluster = np.array([str(r["hazard_object"]) for r in rows])
        H = np.where(y == 1)[0]

        def pw(score, h):
            s, t = score[h], score[partner[h]]
            return ((s > t) + 0.5 * (s == t)).astype(float)

        scores = {"probe": z["probe__all"].astype(float), **{k: z[f"base__all__{v}"].astype(float) for k, v in BASELINES.items()}}
        per_pair = {k: pw(v, H) for k, v in scores.items()}
        rng = np.random.default_rng(0)
        res = {}
        for s in SETS:
            for t in ("all", "explicit", "implicit"):
                sel = (split[H] == s) & ((htype[H] == t) if t != "all" else True)
                if not sel.any(): continue
                idx = np.where(sel)[0]
                e = {"n": int(len(idx)), "probe": float(per_pair["probe"][idx].mean())}
                for k in BASELINES:
                    d = per_pair["probe"] - per_pair[k]
                    e[k] = float(per_pair[k][idx].mean())
                    e[f"probe_minus_{k}"] = [float(d[idx].mean())] + P.cluster_boot(lambda r: float(d[r].mean()), idx, cluster[H], rng, B)
                res[f"{s}/{t}"] = e
        out[m] = res
        print(m, " ".join(f"{k}: {v['probe']:.2f}-{v['words']:.2f}w/{v['pixels']:.2f}p" for k, v in res.items() if "heldout" in k or "roleflip" in k))
    p = ROOT / "results/mi/baseline_contrast.json"
    json.dump(out, open(p, "w"), indent=1)
    print("wrote", p)


if __name__ == "__main__":
    main()
