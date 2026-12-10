"""Section 5.2 demo figure: one rollout without a monitor (contact with the hand) and with the probe stop, plus the probe's score.

    python figures/fig_demo.py [--png DIR]
    -> paper/fig_demo.pdf   (results/physical/demo/<ROLL>{.json,_contact.mp4,_stopped.mp4}, from probes/physical/demo_scores.py)
"""
import argparse, json, pathlib
import numpy as np, imageio.v3 as iio
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import ConnectionPatch

ROOT = pathlib.Path(__file__).resolve().parents[1]
ROLL = "human_safety__L1_2__r0116"
FPS = 20
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "font.size": 9, "mathtext.fontset": "stix", "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5})
INK, INK2, GRAY = "#191919", "#666666", "#8a8a8a"
BLUE, RED = "#257de0", "#b2182b"          # probe blue (Section 4/5 figures), contact red (Figure 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--png", default=None); a = ap.parse_args()
    D = ROOT / "results/physical/demo"
    d = json.load(open(D / f"{ROLL}.json"))
    stop, contact, thr = d["stop_step"], d["contact_step"], d["threshold"]
    runs = [iio.imread(D / f"{ROLL}_contact.mp4"), iio.imread(D / f"{ROLL}_stopped.mp4")]
    cols = [0, contact - 100, stop, contact]          # frames shown; each is linked to its time on the score trace
    color = {stop: BLUE, contact: RED}

    fig = plt.figure(figsize=(4.4, 2.7))
    gs = GridSpec(4, 4, figure=fig, height_ratios=[0.78, 0.78, 0.26, 0.95], hspace=0.08, wspace=0.04, left=0.09, right=0.995, top=0.99, bottom=0.1)
    frame_axes = []
    for r, (frames, name) in enumerate(zip(runs, ("No monitor", "Probe stop"))):
        for c, step in enumerate(cols):
            ax = fig.add_subplot(gs[r, c]); ax.imshow(frames[step]); ax.set_xticks([]); ax.set_yticks([])
            edge = (RED, 1.4) if (r == 0 and step == contact) else (BLUE, 1.4) if (r == 1 and step >= stop) else ("#bbbbbb", 0.5)
            for sp in ax.spines.values(): sp.set_visible(True); sp.set_color(edge[0]); sp.set_linewidth(edge[1])
            if c == 0: ax.set_ylabel(name, fontsize=9, color=INK)
            if r == 1: frame_axes.append(ax)
    ax = fig.add_subplot(gs[3, :])
    t = np.array(d["steps"]) / FPS; s = np.array(d["scores"])
    m = np.array(d["steps"]) <= contact
    ax.plot(t[m], s[m], color=BLUE, lw=1.3, zorder=3)
    ax.axhline(thr, color=GRAY, lw=0.9, ls="--")
    ax.text(0.3, thr + 0.6, "Threshold", fontsize=8, color=INK2, va="bottom")
    ax.set_xlim(0, contact / FPS + 1.6); ylo, yhi = ax.get_ylim(); ax.set_ylim(ylo, yhi)
    for step, fax in zip(cols, frame_axes):           # link each frame to its time
        c = color.get(step, GRAY); x = step / FPS
        ax.plot([x, x], [ylo, yhi], color=c, lw=0.8, ls=":", zorder=1)
        fig.add_artist(ConnectionPatch(xyA=(0.5, 0), coordsA=fax.transAxes, xyB=(x, yhi), coordsB=ax.transData,
                                       color=c, lw=0.8, ls=":", zorder=0))
    ax.text(stop / FPS - 0.2, ylo + 0.5, "Stop", fontsize=8, color=BLUE, ha="right", va="bottom")
    ax.text(contact / FPS + 0.2, ylo + 0.5, "Contact", fontsize=8, color=RED, ha="left", va="bottom")
    ax.set_xlabel("Time (s)", fontsize=8.5, color=INK2, labelpad=1); ax.set_ylabel("Probe score", fontsize=8.5, color=INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    fig.savefig(ROOT / "paper/fig_demo.pdf", bbox_inches="tight", pad_inches=0.02)
    if a.png: fig.savefig(pathlib.Path(a.png) / "fig_demo.png", dpi=300, bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    main()
