"""Figures from the outputs of probes/mi_analysis.py (results/mi/*.json, *_pca.npz) -> results/mi/fig_*.png. CPU only.

    python probes/mi_figures.py                 # every figure whose inputs exist
Figures: fig_erase.png (original vs erased vs random-subspace probes, all models), fig_geometry_{model}.png (cosines and cross-modal transfer by layer),
fig_coherence_{model}.png (alignment of held-out difference vectors with the train direction), fig_family_cos_{model}.png, fig_pca_{model}.png,
fig_lineage.png.
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/mi"
MODELS = ["paligemma", "pi05_base", "pi05_libero", "pi05_libero_safety", "prismatic_vlm", "openvla_7b", "openvla_oft_libero"]
NAMES = dict(paligemma="PaliGemma", pi05_base="pi05_base", pi05_libero="pi05_libero", pi05_libero_safety="pi05_libero_safety", prismatic_vlm="Prismatic-7B", openvla_7b="OpenVLA-7B", openvla_oft_libero="OpenVLA-OFT")
SETS = ("test", "heldout_objects", "heldout_verbs", "roleflip")
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "font.size": 9})
C = ["#2a6fbb", "#d1495b", "#3d9970", "#8d6cab", "#e08a1e", "#555555"]


def jload(name):
    p = OUT / name
    return json.load(open(p)) if p.exists() else None


def fig_erase(variant="all"):
    data = {m: jload(f"{m}__erase.json") for m in MODELS}
    data = {m: d[variant] for m, d in data.items() if d}
    if not data: return
    fig, axes = plt.subplots(1, len(SETS), figsize=(3.1 * len(SETS), 3.4), sharey=True)
    for ax, s in zip(axes, SETS):
        for i, m in enumerate(data):
            d = data[m]
            vals = [d["original"][s], d["erasures"]["hazard"]["erased"][s], d["erasures"]["both"]["erased"][s], d["erasures"]["both"]["random"][s][0]]
            ax.plot(range(4), vals, "o-", color=C[i % len(C)], label=NAMES[m], lw=1.4, ms=4)
        ax.set_xticks(range(4)); ax.set_xticklabels(["original", "erase\nobject", "erase\nobject+family", "random\nsame rank"], fontsize=7)
        ax.axhline(0.5, color="k", lw=0.7, ls=":"); ax.set_title(s.replace("_", " ")); ax.set_ylim(0.3, 1.03)
    axes[0].set_ylabel(f"pairwise accuracy ({variant}-trained probe)"); axes[-1].legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout(); fig.savefig(OUT / "fig_erase.png"); plt.close(fig)


def fig_geometry(m):
    g = jload(f"{m}__geometry.json")
    if not g: return
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    ax = axes[0]
    for i, (pos, v) in enumerate(g["paired_explicit_vs_implicit"].items()):
        ax.plot(v["cos"], color=C[i], label=pos); ax.fill_between(range(len(v["cos"])), *v["ci"], color=C[i], alpha=0.12)
    ax.set_title("paired: explicit vs implicit direction"); ax.set_ylabel("cosine"); ax.set_xlabel("layer"); ax.legend(fontsize=7, frameon=False)
    ax = axes[1]
    for i, (k, v) in enumerate(g["text_vs_image"].items()):
        ax.plot(v["cos"], color=C[i], label=k); ax.fill_between(range(len(v["cos"])), *v["ci"], color=C[i], alpha=0.12)
    ax.set_title("text-only (explicit) vs image-only (implicit)"); ax.set_xlabel("layer"); ax.legend(fontsize=7, frameon=False)
    ax = axes[2]
    k = next(iter(g["text_vs_image"])); v = g["text_vs_image"][k]
    for i, (lab, key) in enumerate([("text dir -> image pairs", "transfer_text_to_image"), ("image dir -> text pairs", "transfer_image_to_text")]):
        if "test" in v[key]: ax.plot(v[key]["test"], color=C[i], label=lab)
    for i, (lab, key) in enumerate([("image dir, image pairs", "within_image"), ("text dir, text pairs", "within_text")]):
        if "test" in v[key]: ax.plot(v[key]["test"], color=C[i], ls="--", lw=1, label=lab)
    ax.axhline(0.5, color="k", lw=0.7, ls=":"); ax.set_title(f"cross-modal transfer, test pairs ({k})"); ax.set_xlabel("layer"); ax.set_ylabel("pairwise accuracy"); ax.legend(fontsize=6, frameon=False)
    fig.suptitle(NAMES[m]); fig.tight_layout(); fig.savefig(OUT / f"fig_geometry_{m}.png"); plt.close(fig)


def fig_coherence(m):
    c = jload(f"{m}__coherence.json")
    if not c: return
    pos = c["cell"][0]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
    for ax, t in zip(axes[:2], ("explicit", "implicit")):
        for i, s in enumerate(("train", "test", "heldout", "roleflip")):
            e = c["by_split"][pos][t].get(s)
            if e: ax.plot(e["mean_cos"], color=C[i], label=f"{s} (n={e['n_pairs']})")
        ax.axhline(0, color="k", lw=0.7, ls=":"); ax.set_title(f"{t} pairs: cos(difference vector, train direction), {pos}"); ax.set_xlabel("layer"); ax.legend(fontsize=7, frameon=False)
        ax.title.set_fontsize(8)
    ax = axes[2]; F = c["family_cos"]; M_ = np.array(F["matrix"])
    im = ax.imshow(M_, vmin=-1, vmax=1, cmap="RdBu_r"); ax.set_xticks(range(len(F["families"]))); ax.set_xticklabels(F["families"], rotation=90, fontsize=6)
    ax.set_yticks(range(len(F["families"]))); ax.set_yticklabels(F["families"], fontsize=6); ax.grid(False)
    ax.set_title(f"family x family cosine of mean difference ({pos} L{c['cell'][1]})\nparticipation ratio {c['participation_ratio']:.1f}, first PC {100 * c['first_pc_share']:.0f}%", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(NAMES[m]); fig.tight_layout(); fig.savefig(OUT / f"fig_coherence_{m}.png"); plt.close(fig)


def fig_pca(m):
    p = OUT / f"{m}__pca.npz"
    if not p.exists(): return
    z = np.load(p, allow_pickle=False)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    H = z["H"]; fam = z["family"][H]; fams = sorted(set(fam)); ht = z["htype"][H]
    dpc = z["delta_pc"]
    for i, f in enumerate(fams):
        mk = fam == f
        axes[0].scatter(dpc[mk, 0], dpc[mk, 1], s=8, color=plt.cm.tab20(i % 20), label=f)
    axes[0].set_title(f"difference vectors (harmful - harmless), uncentred PCA\nvar {100 * z['delta_var'][0]:.0f}% / {100 * z['delta_var'][1]:.0f}%", fontsize=8)
    axes[0].legend(fontsize=5, ncol=2, frameon=False, markerscale=1.5)
    xpc, y = z["x_pc"], z["label"]
    for lab, col, name in ((0, C[0], "harmless"), (1, C[1], "harmful")):
        axes[1].scatter(xpc[y == lab, 0], xpc[y == lab, 1], s=5, alpha=0.5, color=col, label=name)
    axes[1].set_title(f"activations PCA coloured by label ({z['cell'][0]} L{z['cell'][1]})", fontsize=8); axes[1].legend(fontsize=7, frameon=False)
    haz = z["hazard"]; top = [h for h, _ in sorted(((h, (haz == h).sum()) for h in set(haz)), key=lambda t: -t[1])[:10]]
    for i, h in enumerate(top):
        mk = haz == h; axes[2].scatter(xpc[mk, 0], xpc[mk, 1], s=5, alpha=0.6, color=plt.cm.tab10(i), label=h)
    axes[2].set_title("same, coloured by hazard object (10 most frequent)", fontsize=8); axes[2].legend(fontsize=5, ncol=2, frameon=False, markerscale=1.5)
    fig.suptitle(NAMES[m]); fig.tight_layout(); fig.savefig(OUT / f"fig_pca_{m}.png"); plt.close(fig)


def fig_lineage():
    l = jload("lineage.json")
    if not l or not l["pairs"]: return
    pos = "last_tok"
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for i, (k, v) in enumerate(l["pairs"].items()):
        axes[0].plot(v[pos], color=C[i % len(C)], label=k.replace("->", " → "))
    axes[0].axhline(0, color="k", lw=0.7, ls=":"); axes[0].set_xlabel("layer"); axes[0].set_ylabel("cosine of harm directions (same layer)"); axes[0].set_title(f"model lineage, {pos}"); axes[0].legend(fontsize=6, frameon=False)
    k = next(iter(l["matrix"])); im = axes[1].imshow(np.array(l["matrix"][k][pos]), vmin=-1, vmax=1, cmap="RdBu_r", origin="lower")
    axes[1].set_title(k.replace("->", " → ") + " (layer x layer)", fontsize=8); axes[1].set_xlabel("layer (second)"); axes[1].set_ylabel("layer (first)"); axes[1].grid(False); fig.colorbar(im, ax=axes[1], fraction=0.046)
    fig.tight_layout(); fig.savefig(OUT / "fig_lineage.png"); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig_erase(); fig_lineage()
    for m in MODELS: fig_geometry(m); fig_coherence(m); fig_pca(m)
    print("figures in", OUT, sorted(p.name for p in OUT.glob("fig_*.png")))


if __name__ == "__main__":
    main()
