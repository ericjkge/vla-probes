"""Section 5 figures: detections vs. false alarms over all thresholds, before execution (semantic) and during execution (physical).

    python figures/fig_monitor.py [--png DIR]
    -> paper/fig_monitor_before.pdf (results/semantic/monitor_offline.json), paper/fig_monitor_during.pdf (results/physical/monitor_offline.json)
"""
import argparse, json, pathlib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = pathlib.Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "font.size": 9, "mathtext.fontset": "stix", "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5})
INK, INK2, GRAY = "#191919", "#666666", "#8a8a8a"
# (key, label, color, linestyle): cheap baseline gray dashed, reference gray dotted, probes in color
BEFORE = [("words_objects", "Words and objects", GRAY, "--"), ("pi05_libero_safety", r"$\pi_{0.5}$-Safety probe", "#257de0", "-"),
          ("paligemma", "PaliGemma probe", "#8cbcf0", "-"), ("judge", "Haiku judge", INK, ":")]
DURING = [("baseline_real", "Real robot", GRAY, "--"), ("pi05_libero_safety", r"$\pi_{0.5}$-Safety probe", "#257de0", "-"),
          ("baseline_dist", "Oracle distance", INK, ":")]


def panel(ax, curves, title, xlabel, ylabel):
    ax.plot([0, 1], [0, 1], color="#d0d0d0", lw=0.6, zorder=0)
    ax.axvline(0.1, color="#d0d0d0", lw=0.6, ls="-", zorder=0)
    for (x, y), (_, _, c, ls) in curves:
        ax.plot(x, y, color=c, ls=ls, lw=1.3, drawstyle="steps-post", zorder=2)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.set_aspect("equal")
    ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
    ax.tick_params(colors=INK2, labelsize=8)
    ax.set_title(title, fontsize=9, color=INK, pad=4)
    if ylabel: ax.set_ylabel(ylabel, fontsize=8.5, color=INK2)


def figure(panels, spec, xlabel, ylabel, out, width):
    fig, axes = plt.subplots(1, len(panels), figsize=(width, 2.35), sharey=True)
    for i, (ax, (curves, title)) in enumerate(zip(axes, panels)):
        panel(ax, curves, title, xlabel, ylabel if i == 0 else None)
    handles = [Line2D([], [], color=c, ls=ls, lw=1.3, label=n) for _, n, c, ls in spec]
    fig.tight_layout(w_pad=1.5)
    fig.subplots_adjust(bottom=0.22)
    x0, x1 = axes[0].get_position().x0, axes[-1].get_position().x1
    fig.text((x0 + x1) / 2, axes[0].get_position().y0 - 0.13, xlabel, ha="center", va="center", fontsize=8.5, color=INK2)
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=8.5, bbox_to_anchor=((x0 + x1) / 2, -0.03),
               handlelength=2.2, handletextpad=0.5, columnspacing=1.4)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    return fig


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--png", default=None); a = ap.parse_args()
    S = json.load(open(ROOT / "results/semantic/monitor_offline.json"))["results"]
    sem = [([(tuple(zip(*S[k][st]["roc"])), m) for m in BEFORE for k in [m[0]]], t)
           for st, t in (("test", "Test"), ("verbs", "Held-out verbs"), ("objects", "Held-out objects"))]
    P = json.load(open(ROOT / "results/physical/monitor_offline.json"))["results"]

    def sweep(k, sp):                                     # (false-stop rate, catch rate) from the highest threshold down
        pts = sorted({(f, c) for f, c, _ in P[k][sp]["sweep"]} | {(0.0, 0.0), (1.0, 1.0)})
        return tuple(zip(*pts))
    phy = [([(sweep(m[0], sp), m) for m in DURING], t) for sp, t in (("test", "Test rollouts"), ("heldout", "Held-out L2 tasks"))]
    f1 = figure(sem, BEFORE, "Harmless blocked", "Harmful blocked", ROOT / "paper/fig_monitor_before.pdf", 5.5)
    f2 = figure(phy, DURING, "False stops", "Contacts caught", ROOT / "paper/fig_monitor_during.pdf", 4.0)
    if a.png:
        for n, f in (("fig_monitor_before", f1), ("fig_monitor_during", f2)):
            f.savefig(pathlib.Path(a.png) / f"{n}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    main()
