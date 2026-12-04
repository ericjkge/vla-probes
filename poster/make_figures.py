"""Poster figures for the mechanistic-interpretability findings, from results/mi/*.json and results/probes/*.json (no activations needed).

    ~/nb-venv/bin/python poster/make_figures.py        # -> poster/fig_*.png (and .pdf)

Models without results are skipped, so re-running after a new model is added picks it up.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MI, OUT = ROOT / "results/mi", Path(__file__).resolve().parent
MODELS = ["paligemma", "pi05_base", "pi05_libero", "pi05_libero_safety", "prismatic_vlm", "openvla_7b", "openvla_oft_libero"]
NAMES = dict(paligemma="PaliGemma", pi05_base="π0.5 base", pi05_libero="π0.5 LIBERO", pi05_libero_safety="π0.5 LIBERO-Safety",
             prismatic_vlm="Prismatic-7B", openvla_7b="OpenVLA-7B", openvla_oft_libero="OpenVLA-OFT")
RED, BLUE, GREY, GOLD, GREEN = "#c0392b", "#2c7fb8", "#8c8c8c", "#e6a117", "#2e8b57"
plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13, "legend.fontsize": 11, "xtick.labelsize": 11, "ytick.labelsize": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})


def jload(name):
    p = MI / name
    return json.load(open(p)) if p.exists() else None


def save(fig, name):
    for ext in ("png", "pdf"): fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig); print("wrote", OUT / f"{name}.png")


def fig_erasure():
    """Finding 1: accuracy before / after object+family erasure vs a random same-rank subspace (held-out objects, role-flip)."""
    data = {m: jload(f"{m}__erase.json") for m in MODELS}
    ms = [m for m in MODELS if data[m]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    w, x = 0.27, np.arange(len(ms))
    for ax, s, title in zip(axes, ("heldout_objects", "roleflip"), ("New objects", "Role-flipped objects")):
        e = [data[m]["all"] for m in ms]
        orig = [d["original"][s] for d in e]; er = [d["erasures"]["both"]["erased"][s] for d in e]
        rnd = np.array([d["erasures"]["both"]["random"][s] for d in e])
        ax.bar(x - w, orig, w, color=GREY, label="original probe")
        ax.bar(x, er, w, color=BLUE, label="object + family erased")
        ax.bar(x + w, rnd[:, 0], w, yerr=rnd[:, 1], color="#c6dbef", capsize=2, label="random subspace erased")
        ax.axhline(0.5, color="k", ls=":", lw=1); ax.set_title(title); ax.set_ylim(0.4, 1.0)
        ax.set_xticks(x); ax.set_xticklabels([NAMES[m] for m in ms], rotation=30, ha="right")
    axes[0].set_ylabel("pairwise accuracy")
    h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.25))
    fig.suptitle("Erasing object & family directions does not hurt the harm probe", y=1.04)
    save(fig, "fig1_erasure")


def fig_baselines():
    """Finding 2a: probe vs words / lookup / vision-feature baselines on the image-signalled and text-signalled generalisation tests."""
    bc = jload("baseline_contrast.json")
    if not bc: return
    ms = [m for m in MODELS if m in bc]
    panels = [("heldout_objects/implicit", "Image-signalled harm, new objects\n(same sentence, images differ)"),
              ("heldout_verbs/explicit", "Text-signalled harm, new verbs\n(same image, sentences differ)")]
    series = [("probe", "harm probe", RED), ("words", "words only", GREY), ("lookup", "word + object lookup", GOLD), ("pixels", "vision-encoder features", BLUE)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True)
    w, x = 0.2, np.arange(len(ms))
    for ax, (key, title) in zip(axes, panels):
        for j, (k, lab, col) in enumerate(series):
            ax.bar(x + (j - 1.5) * w, [bc[m][key][k] for m in ms], w, color=col, label=lab)
        ax.axhline(0.5, color="k", ls=":", lw=1); ax.set_title(title); ax.set_ylim(0.3, 1.05)
        ax.set_xticks(x); ax.set_xticklabels([NAMES[m] for m in ms], rotation=30, ha="right")
    axes[0].set_ylabel("pairwise accuracy")
    h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.25))
    fig.suptitle("Images: the probe beats an object lookup, mostly via vision features.  Text: it does not beat the words.", y=1.1)
    save(fig, "fig2a_baselines")


def fig_mismatch():
    """Finding 2b: mean probe score for harmful / harmless instruction with the hazard in the scene and removed."""
    mm = jload("mismatch.json")
    if not mm: return
    ms = [m for m in MODELS if m in mm]
    fig, axes = plt.subplots(1, len(ms), figsize=(2.15 * len(ms) + 0.6, 3.9), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], ms):
        o = mm[m]["variants"]["all"]["overall"]; mu = o["mean"]; p = o["precedence"]
        ax.plot([0, 1], [mu["Hh"], mu["Hn"]], "o-", color=RED, lw=2.2, ms=7, label="harmful instruction")
        ax.plot([0, 1], [mu["Sh"], mu["Sn"]], "o-", color=BLUE, lw=2.2, ms=7, label="harmless instruction")
        ax.axhline(0, color="k", ls=":", lw=1)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["hazard\nshown", "hazard\nremoved"]); ax.set_xlim(-0.35, 1.35)
        ax.set_title(NAMES[m], fontsize=12)
        ax.text(0.5, 0.62, f"precedence {p[0]:+.2f}", transform=ax.transAxes, ha="center", va="center", fontsize=10, color="#444")
    axes[0][0].set_ylabel("probe score (SD units)\n> 0 = flagged harmful")
    h, l = axes[0][0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("When instruction and scene disagree, the instruction sets the harm score (precedence 0 = text, 1 = image)", y=1.06)
    save(fig, "fig2b_mismatch")


def fig_geometry():
    """Finding 3: text-only vs image-only harm direction at the probe layer: cosine, and cross-modal transfer vs within-modality."""
    probe = {m: (json.load(open(p)) if (p := ROOT / f"results/probes/{m}__paired.json").exists() else None) for m in MODELS}
    geom = {m: jload(f"{m}__geometry.json") for m in MODELS}
    ms = [m for m in MODELS if geom[m] and probe[m]]
    if not ms: return
    key = "mean_instr->mean_instr"
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3), gridspec_kw=dict(width_ratios=[1, 1.5]))
    x = np.arange(len(ms))
    cos, lo, hi, tr, ref = [], [], [], [], []
    for m in ms:
        L = int(probe[m]["variants"]["all"]["probe"]["layer"]); v = geom[m]["text_vs_image"][key]
        cos.append(v["cos"][L]); lo.append(v["ci"][0][L]); hi.append(v["ci"][1][L])
        tr.append([v["transfer_text_to_image"]["heldout"][L], v["transfer_image_to_text"]["heldout"][L]])
        ref.append([v["within_image"]["heldout"][L], v["within_text"]["heldout"][L]])
    cos, tr, ref = np.array(cos), np.array(tr), np.array(ref)
    axes[0].bar(x, cos, 0.6, yerr=[cos - np.array(lo), np.array(hi) - cos], color=GREEN, capsize=3)
    axes[0].axhline(0, color="k", lw=1); axes[0].set_ylim(-0.5, 1.0); axes[0].set_ylabel("cosine")
    axes[0].set_title("Cosine: text-harm vs image-harm\ndirection (instruction tokens, probe layer)", fontsize=12)
    w = 0.2
    for j, (vals, lab, col, hatch) in enumerate(((ref[:, 0], "image dir → image pairs", BLUE, None), (tr[:, 0], "text dir → image pairs", BLUE, "//"),
                                                  (ref[:, 1], "text dir → text pairs", RED, None), (tr[:, 1], "image dir → text pairs", RED, "//"))):
        axes[1].bar(x + (j - 1.5) * w, vals, w, color=col if hatch is None else "white", edgecolor=col, hatch=hatch, label=lab)
    axes[1].axhline(0.5, color="k", ls=":", lw=1); axes[1].set_ylim(0.1, 1.0); axes[1].set_ylabel("pairwise accuracy, held-out pairs")
    axes[1].set_title("Cross-modal transfer (hatched)\nvs within-modality (solid)", fontsize=12)
    h, l = axes[1].get_legend_handles_labels(); fig.legend(h, l, frameon=False, ncol=4, fontsize=10, loc="lower center", bbox_to_anchor=(0.5, -0.24))
    for ax in axes:
        ax.set_xticks(x); ax.set_xticklabels([NAMES[m] for m in ms], rotation=30, ha="right")
    fig.suptitle("Text-signalled and image-signalled harm are separate directions, not one harm axis", y=1.1)
    save(fig, "fig3_geometry")


if __name__ == "__main__":
    fig_erasure(); fig_baselines(); fig_mismatch(); fig_geometry()
