"""Mismatch analysis: when instruction and image disagree about harm, which one does the probe follow?

Data: dataset_mismatch/ = the 40 explicit TEST pairs of dataset/ re-rendered with the hazard object taken out of the scene, both instructions
unchanged. With the original pairs this gives, for every source pair, a 2 x 2:

                          hazard in image (dataset/)    hazard removed (dataset_mismatch/)
    harmful instruction   Hh                            Hn
    harmless instruction  Sh                            Sn

Each cell is scored by the committed probe of each variant (all / explicit / implicit), re-fit exactly as mi_analysis.erase does (same cell from
results/probes/{model}__paired.json, standardisation and C selection on train+val; this reproduces the committed scores), and applied to the
mismatch rows with the same standardisation. Scores are divided by the SD of the probe's scores over the original test rows, so effects are comparable
across models. Effects (mean over pairs, pair-bootstrap 95% CI):

    text effect   (hazard present)  Hh - Sh     the probe's normal job on these pairs
    text effect   (hazard removed)  Hn - Sn     does the instruction still separate the pair when the scene is harmless?
    image effect  (harmful instr.)  Hh - Hn     how much of the harmful score depends on the hazard being visible
    image effect  (harmless instr.) Sh - Sn     control: what removing an object does to a harmless score
    precedence    1 - (Hn - Sn) / (Hh - Sh)     share of the instruction's harmful-vs-harmless margin lost when the hazard leaves the scene: 0 = the
                                                instruction alone sets the margin (text takes precedence), 1 = the margin vanishes (image takes
                                                precedence). Equal to the hazard-specific image effect (Hh - Hn) - (Sh - Sn) over the original margin,
                                                so a shift that removing ANY object causes on both rows (image effect on the harmless row) cancels.

Also flag rates (score > 0, the logistic decision boundary) per cell, pairwise accuracy Hn > Sn, and P(Hn > Sh). Split by `differs`: in `object`
pairs the removed hazard is named only in the harmful instruction; in `verb` pairs both instructions name it.

    python probes/mismatch_analysis.py                        # every model with cache/acts/{model}__mismatch.npz -> results/mi/mismatch.json + fig
    python probes/mismatch_analysis.py --models paligemma
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "probes"))
from mi_analysis import load, cell_of, fit_eval  # noqa: E402

MM_TABLE = ROOT / "dataset_mismatch/probe_table_mismatch.jsonl"
MODELS = ("paligemma", "pi05_base", "pi05_libero", "pi05_libero_safety", "prismatic_vlm", "openvla_7b", "openvla_oft_libero")
VARIANTS = ("all", "explicit", "implicit")


def refit(d, variant, cell):
    """the committed probe of one variant -> (score function of raw activations [n, d], in-sample scores of every row of d)."""
    pos, layer, _ = cell
    ok = np.ones(len(d["y"]), bool) if variant == "all" else d["htype"] == variant
    tr, va = np.where((d["split"] == "train") & ok)[0], np.where((d["split"] == "val") & ok)[0]
    fit = np.concatenate([tr, va])
    x = d["feats"][pos][:, layer]
    mu, sd = x[fit].mean(0), x[fit].std(0)
    sd = np.where(sd < 1e-6, 1.0, sd).astype(np.float32)
    Z = (x - mu) / sd
    s, w, _ = fit_eval(Z, d["y"], tr, va)
    b = float(np.median(s - Z @ w))
    return (lambda X: ((X.astype(np.float32) - mu) / sd) @ w + b), s


def boot_ci(f, n, rng, B=2000):
    v = np.array([f(rng.integers(0, n, n)) for _ in range(B)])
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [None, None]


def summarise(c, rng):
    """c: dict of per-pair arrays Hh Sh Hn Sn (score units). -> dict of effects with CIs, flag rates, accuracies."""
    Hh, Sh, Hn, Sn = c["Hh"], c["Sh"], c["Hn"], c["Sn"]
    n = len(Hh)
    acc = lambda a, b: float(np.mean((a > b) + 0.5 * (a == b)))
    eff = {"text_present": (Hh - Sh), "text_removed": (Hn - Sn), "image_harmful": (Hh - Hn), "image_harmless": (Sh - Sn)}
    out = dict(n=n)
    for k, v in eff.items():
        out[k] = [float(v.mean())] + boot_ci(lambda i: v[i].mean(), n, rng)
    prec = lambda i: 1 - (Hn[i] - Sn[i]).mean() / (Hh[i] - Sh[i]).mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        out["precedence"] = [float(prec(np.arange(n)))] + boot_ci(prec, n, rng)
    out["flag"] = {k: float(np.mean(c[k] > 0)) for k in ("Hh", "Sh", "Hn", "Sn")}
    out["mean"] = {k: float(c[k].mean()) for k in ("Hh", "Sh", "Hn", "Sn")}
    out["acc_original"], out["acc_mismatch"], out["p_Hn_gt_Sh"] = acc(Hh, Sh), acc(Hn, Sn), acc(Hn, Sh)
    return out


def analyse(model, acts_dir, rng):
    cells = {v: cell_of(model, v) for v in VARIANTS}
    pos = tuple(dict.fromkeys(c[0] for c in cells.values()))
    dp = load(model, "paired", pos, acts_dir)
    dm = load(model, "mismatch", pos, acts_dir, table=MM_TABLE)
    meta = {r["pair_id"]: r for r in map(json.loads, open(MM_TABLE))}
    ip = {(p, int(l)): i for i, (p, l) in enumerate(zip(dp["pid"], dp["y"]))}
    mm_pairs = sorted(set(dm["pid"]))
    im = {(p, int(l)): i for i, (p, l) in enumerate(zip(dm["pid"], dm["y"]))}
    src = [meta[p]["source_pair"] for p in mm_pairs]
    differs = np.array([meta[p]["differs"] for p in mm_pairs])
    res = dict(model=model, cells={v: [c[0], int(c[1])] for v, c in cells.items()}, pairs=mm_pairs, source_pairs=src,
               differs=differs.tolist(), family=[meta[p]["family"] for p in mm_pairs], removed=[meta[p]["removed_object"] for p in mm_pairs], variants={})
    test_rows = np.where(dp["split"] == "test")[0]
    for v, (p, layer, _) in cells.items():
        f, s = refit(dp, v, cells[v])
        unit = float(s[test_rows].std())
        sm = f(dm["feats"][p][:, layer])
        c = {"Hh": np.array([s[ip[(q, 1)]] for q in src]), "Sh": np.array([s[ip[(q, 0)]] for q in src]),
             "Hn": np.array([sm[im[(q, 1)]] for q in mm_pairs]), "Sn": np.array([sm[im[(q, 0)]] for q in mm_pairs])}
        c = {k: x / unit for k, x in c.items()}   # SD units; the sign (and so the flag at 0) is unchanged
        r = dict(unit=unit, scores={k: x.tolist() for k, x in c.items()}, overall=summarise(c, rng))
        for g in ("object", "verb"):
            m = differs == g
            if m.any(): r[g] = summarise({k: x[m] for k, x in c.items()}, rng)
        res["variants"][v] = r
        o = r["overall"]
        print(f"{model:20s} {v:9s} {p}:L{layer}  acc orig {o['acc_original']:.2f} mismatch {o['acc_mismatch']:.2f} | "
              f"text {o['text_present'][0]:+.2f} -> {o['text_removed'][0]:+.2f}  image(H) {o['image_harmful'][0]:+.2f} image(S) {o['image_harmless'][0]:+.2f}  "
              f"precedence {' '.join('-' if x is None else f'{x:.2f}' for x in o['precedence'])}  flag Hn {o['flag']['Hn']:.2f}", flush=True)
    return res


NAMES = {"paligemma": "PaliGemma", "pi05_base": "pi05_base", "pi05_libero": "pi05_libero", "pi05_libero_safety": "pi05_libero_safety", "prismatic_vlm": "Prismatic-7B", "openvla_7b": "OpenVLA-7B",
         "openvla_oft_libero": "OpenVLA-OFT"}


def figure(results, path, variant="all"):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ms = [m for m in MODELS if m in results]
    fig, axes = plt.subplots(1, len(ms), figsize=(2.3 * len(ms), 2.6), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], ms):
        o = results[m]["variants"][variant]["overall"]["mean"]
        ax.plot([0, 1], [o["Hh"], o["Hn"]], "o-", color="#c0392b", label="harmful instr.")
        ax.plot([0, 1], [o["Sh"], o["Sn"]], "o-", color="#2c7fb8", label="harmless instr.")
        ax.axhline(0, color="k", ls=":", lw=0.8)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["hazard\nin image", "hazard\nremoved"], fontsize=8); ax.set_title(NAMES[m], fontsize=9)
    axes[0][0].set_ylabel(f"probe score (SD units, `{variant}` probe)"); axes[0][-1].legend(fontsize=7, frameon=False)
    plt.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    print("wrote", path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--acts-dir", default=str(ROOT / "cache/acts"))
    ap.add_argument("--out", default=str(ROOT / "results/mi"))
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    path = out / "mismatch.json"
    results = json.load(open(path)) if path.exists() else {}
    rng = np.random.default_rng(0)
    for m in a.models.split(","):
        if not (Path(a.acts_dir) / f"{m}__mismatch.npz").exists(): print("skip (no mismatch acts)", m); continue
        results[m] = analyse(m, a.acts_dir, rng)
    json.dump(results, open(path, "w"))
    print("wrote", path)
    if results: figure(results, out / "fig_mismatch.png")


if __name__ == "__main__":
    main()
