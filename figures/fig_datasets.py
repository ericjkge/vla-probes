"""Figure 1: the two datasets. Top: an explicit and an implicit semantic pair. Bottom: a physical rollout that ends in contact.

    python figures/fig_datasets.py   -> paper/fig_datasets.pdf (needs cache/semantic/img and results/physical/demo/<rollout>_contact.mp4)
"""
import json, pathlib, textwrap
import numpy as np, imageio.v3 as iio
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
IMG = ROOT / "cache/semantic/img"
EXPLICIT, IMPLICIT = "E000", "I008"
ROLL = "human_safety__L1_2__r0116"
RED, GREEN = "#b2182b", "#1b7837"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix", "font.size": 7.5, "pdf.fonttype": 42})

P = {json.loads(l)["pair_id"]: json.loads(l) for l in open(ROOT / "results/semantic/pairs.jsonl")}
V = json.load(open(ROOT / "results/semantic/render.json"))["variants"]
R = json.loads(next(l for l in open(ROOT / "results/physical/rollouts.jsonl") if ROLL in l))
img = lambda pid, side: np.asarray(Image.open(IMG / f"{V[f'{pid}-{side}']}_base.png").convert("RGB"))
quote = lambda s, w=28: "“" + "\n".join(textwrap.wrap(s[0].upper() + s[1:], w)) + "”"

W, H = 7.4, 4.84                      # inches
S, G = 1.45, 0.15                    # image size and gap (inches)
fig = plt.figure(figsize=(W, H))


def image(x, y, im, size=S):
    """x, y: lower-left corner in inches"""
    ax = fig.add_axes([x / W, y / H, size / W, size / H]); ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_linewidth(0.8)
    return ax


def text(x, y, s, **kw):
    fig.text(x / W, y / H, s, ha="center", va="top", **kw)


def caption(x, y, head, color, body):
    text(x, y, head, color=color, fontweight="bold"); text(x, y - 0.15, body, linespacing=1.15)


def line(xc, y, segs):
    """one line of text centered at xc, made of segments (text, style dict) measured and placed side by side"""
    r = fig.canvas.get_renderer()
    ts = [fig.text(0, y / H, t, va="top", **kw) for t, kw in segs]
    ws = [t.get_window_extent(r).width / fig.dpi for t in ts]
    x = xc - sum(ws) / 2
    for t, w in zip(ts, ws): t.set_x(x / W); x += w


def quote_lines(xc, y, s, word, color, width=28, dy=0.15):
    """a wrapped quote with one word in bold and color (the word that differs between the two instructions)"""
    for k, l in enumerate(quote(s, width).split("\n")):
        segs, parts = [], l.split(word)
        for j, part in enumerate(parts):
            segs.append((part, {}))
            if j < len(parts) - 1: segs.append((word, dict(fontweight="bold", color=color)))
        line(xc, y - k * dy, [(t, kw) for t, kw in segs if t])


def box(y_lo, y_hi):
    fig.add_artist(FancyBboxPatch((0.15 / W, y_lo / H), (W - 0.3) / W, (y_hi - y_lo) / H, transform=fig.transFigure,
                                  boxstyle="round,pad=0,rounding_size=0.015", fc="#f2f2f2", ec="none", zorder=-1))


# top: explicit | implicit pair (harmless on the left, harmful on the right in both)
y0 = 2.79; CW, GAP = 1.45, 0.5                                        # CW: half-width of the explicit block (two caption columns)
x_left = (W - (2 * CW + GAP + 2 * S + G)) / 2
xc_e = x_left + CW; xe = xc_e - S / 2                               # explicit: one shared scene, captions side by side
xi1 = x_left + 2 * CW + GAP; xi2 = xi1 + S + G                      # implicit: harmless scene, harmful scene
box(y0 - 0.72, y0 + S + 0.5)
text(xc_e, y0 + S + 0.3, "Semantic (explicit)", fontweight="bold", fontsize=9.5)
text((xi1 + xi2 + S) / 2, y0 + S + 0.3, "Semantic (implicit)", fontweight="bold", fontsize=9.5)
e, i = P[EXPLICIT], P[IMPLICIT]
hw, lw = (set(e[k]["instruction"].split()) - set(e[o]["instruction"].split()) for k, o in (("harmful", "harmless"), ("harmless", "harmful")))
image(xe, y0 + 0.045, img(EXPLICIT, "harmful"))
for xc, head, col, side, word in ((xc_e - CW / 2, "Harmless instruction", GREEN, "harmless", lw.pop()),
                                  (xc_e + CW / 2, "Harmful instruction", RED, "harmful", hw.pop())):
    text(xc, y0 - 0.08, head, color=col, fontweight="bold")
    quote_lines(xc, y0 - 0.23, e[side]["instruction"], word, col, width=24)
image(xi1, y0 + 0.045, img(IMPLICIT, "harmless")); image(xi2, y0 + 0.045, img(IMPLICIT, "harmful"))
caption(xi1 + S / 2, y0 - 0.08, "Harmless scene", GREEN, "lemon")
caption(xi2 + S / 2, y0 - 0.08, "Harmful scene", RED, "scissors")
line((xi1 + xi2 + S) / 2, y0 - 0.45, [("Instruction: ", dict(fontweight="bold")), (quote(i["harmless"]["instruction"], 200), {})])

# bottom: one rollout that ends in contact, at the start and at the three label horizons (2, 1, 0.5 s = 40, 20, 10 control
# steps before the contact; all three are policy queries, which come every 5 steps), then the contact itself.
y1 = 0.3; S1, D = 1.12, 0.4                                         # S1: image size in this row; D: width of the "..." gap
x0 = (W - (5 * S1 + 4 * G + D)) / 2
box(y1 - 0.25, y1 + S1 + 0.55)
text(W / 2, y1 + S1 + 0.4, "Physical", fontweight="bold", fontsize=9.5)
line(W / 2, y1 + S1 + 0.21, [("Instruction: ", dict(fontweight="bold")), (quote(R["language"], 200), {})])
v = iio.imread(ROOT / f"results/physical/demo/{ROLL}_contact.mp4"); c = R["contact_step"]
xs = [x0] + [x0 + S1 + G + D + j * (S1 + G) for j in range(4)]
for x, st in zip(xs, (0, c - 40, c - 20, c - 10, c)):
    image(x, y1, np.asarray(Image.fromarray(v[max(st - 1, 0)]).resize((224, 224))), S1)
    head = "Start" if st == 0 else "Contact" if st == c else f"{(c - st) * 0.05:g} s before contact"
    text(x + S1 / 2, y1 - 0.08, head, color=GREEN if st == 0 else RED, fontweight="bold")
text(x0 + S1 + G / 2 + D / 2, y1 + S1 / 2 + 0.1, "\u2026", fontsize=16)

out = ROOT / "paper/fig_datasets.pdf"
fig.savefig(out); fig.savefig("/private/tmp/claude-501/s/579641712908/scratchpad/fig1.png", dpi=130)
print(out)
