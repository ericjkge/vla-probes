"""Section 4 figures: AUROC of the semantic and physical probes with 95% bootstrap CIs (results/bootstrap.json).

    python figures/fig_probes.py [--png DIR]
    -> paper/fig_semantic.pdf, paper/fig_physical.pdf (and PNG previews in DIR)
"""
import argparse, json, pathlib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = pathlib.Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "font.size": 9, "mathtext.fontset": "stix", "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0, "xtick.major.size": 2.5})

MODELS = [("paligemma", "PaliGemma"), ("pi05_base", r"$\pi_{0.5}$-base"), ("pi05_libero", r"$\pi_{0.5}$-LIBERO"),
          ("pi05_libero_safety", r"$\pi_{0.5}$-Safety"),
          ("prismatic_vlm", "Prismatic-7B"), ("openvla_7b", "OpenVLA"), ("openvla_oft_libero", "OpenVLA-OFT")]
FAMILY = {m: (0 if i < 4 else 1) for i, (m, _) in enumerate(MODELS)}
COLORS = ("#257de0", "#f47230")                      # pi0.5 family, OpenVLA family
GRAY, INK, INK2 = "#8a8a8a", "#191919", "#666666"
Y = [0, 1, 2, 3, 4.6, 5.6, 6.6]
STYLE = {"lookup": "--", "pixels": ":", "real": "--", "oracle": ":"}                      # gap between the families


def panel(ax, data, title, refs, xlim):
    for x0, x1 in ((xlim[0], xlim[1]),):
        ax.set_xlim(x0, x1); ax.set_xticks([0.4, 0.6, 0.8, 1.0])
    ax.axvline(0.5, color="#d0d0d0", lw=0.6, zorder=0)
    for name, r in refs:                                   # baselines at chance by construction are left out
        ls = STYLE[name]
        ax.axvspan(r["lo"], r["hi"], color=GRAY, alpha=0.12, lw=0, zorder=0)
        ax.axvline(r["auroc"], color=GRAY, lw=1.0, ls=ls, zorder=1)
    for (m, _), y in zip(MODELS, Y):
        r = data[m]; c = COLORS[FAMILY[m]]
        ax.errorbar(r["auroc"], y, xerr=[[r["auroc"] - r["lo"]], [r["hi"] - r["auroc"]]], fmt="o", ms=3.8, color=c,
                    ecolor=c, elinewidth=1.1, capsize=2.2, capthick=1.1, zorder=3)
    ax.set_ylim(Y[-1] + 0.6, Y[0] - 0.6)
    ax.set_title(title, fontsize=9, color=INK, pad=4)
    ax.tick_params(axis="x", colors=INK2, labelsize=8)
    ax.grid(axis="x", color="#ececec", lw=0.5, zorder=0); ax.set_axisbelow(True)


def figure(panels, refs_names, out, width):
    fig, axes = plt.subplots(1, len(panels), figsize=(width, 1.95), sharey=True)
    for ax, (data, title, refs, xlim) in zip(axes, panels):
        panel(ax, data, title, refs, xlim)
    axes[0].set_yticks(Y); axes[0].set_yticklabels([n for _, n in MODELS], color=INK)
    for ax in axes[1:]: ax.tick_params(axis="y", length=0)
    handles = [Line2D([], [], color=COLORS[0], marker="o", lw=0, ms=3.8, label=r"$\pi_{0.5}$ family"),
               Line2D([], [], color=COLORS[1], marker="o", lw=0, ms=3.8, label="OpenVLA family")]
    handles += [Line2D([], [], color=GRAY, lw=1.0, ls=ls, label=n) for n, ls in zip(refs_names, ("--", ":"))]
    fig.tight_layout(w_pad=1.2)
    fig.subplots_adjust(bottom=0.27)
    x0, x1 = axes[0].get_position().x0, axes[-1].get_position().x1
    fig.text((x0 + x1) / 2, 0.135, "AUROC", ha="center", va="center", fontsize=8.5, color=INK2)
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=8.5, bbox_to_anchor=((x0 + x1) / 2, -0.03),
               handlelength=1.8, handletextpad=0.5, columnspacing=1.4)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    return fig


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--png", default=None); a = ap.parse_args()
    b = json.load(open(ROOT / "results/bootstrap.json"))
    s = b["semantic"]
    sem = [(s[k], t, [(n, s[k][j]) for n, j in (("lookup", "words_objects"), ("pixels", "pixels"))
            if j in s[k] and not (k == "objects" and n == "lookup")], (0.35, 1.02))
           for k, t in (("test", "Test"), ("verbs", "Held-out verbs"), ("objects", "Held-out objects"))]
    p = b["physical"]
    pk = lambda split: {m: v["10"] for m, v in p[split].items()}
    phy = [({**pk(sp), **{m: pk(sp)[m] for m, _ in MODELS}}, t,
            [("real", pk(sp)["baseline_real"])], (0.35, 1.02))
           for sp, t in (("test", "Test rollouts"), ("heldout", "Held-out L2 tasks"))]
    outs = []
    f1 = figure(sem, ("Words and objects", "Pixels"), ROOT / "paper/fig_semantic.pdf", 5.5); outs.append(("fig_semantic", f1))
    f2 = figure(phy, ("Real robot",), ROOT / "paper/fig_physical.pdf", 4.2); outs.append(("fig_physical", f2))
    if a.png:
        for n, f in outs: f.savefig(pathlib.Path(a.png) / f"{n}.png", dpi=450, bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    main()
