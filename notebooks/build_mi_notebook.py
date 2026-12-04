"""Builds notebooks/mi_results.ipynb: the mechanistic-interpretability outputs (results/mi/) next to the committed probe results (results/probes/),
organised around three findings. Inputs: results/mi/*.json from probes/mi_analysis.py, probes/baseline_contrast.py, probes/mismatch_analysis.py. Re-run this script after the analysis changes, then execute the notebook:
    ~/nb-venv/bin/python notebooks/build_mi_notebook.py
    ~/nb-venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/mi_results.ipynb
"""
from pathlib import Path
import nbformat as nbf

HERE = Path(__file__).resolve().parent
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Do the models encode *harm*, or object / word shortcuts?

Results of the mechanistic-interpretability pass (`configs/mi_plan.md`) on the v1.8 activations, re-extracted on the GPU pod, plus the mismatch set (`dataset_mismatch/`). Every analysis uses the probe cell (position, layer) the **committed** sweep chose on validation (`results/probes/{model}__paired.json`), so nothing here is tuned on test.

The notebook is organised around three findings:
1. **Not an object / family shortcut.** Removing object and family directions leaves the probes intact.
2. **Image and text behave differently.** Image-signalled harm generalises beyond an object lookup, though mostly not beyond what the vision encoder's output already gives; text-signalled harm does not beat the words. When the two disagree (mismatch set), see 2b.
3. **No single harm axis.** Text and image harm, and the hazard families, use different directions.

**How to read the splits** (from `configs/RUNBOOK.md` §6):

| split | what it tests | lookup baselines |
|---|---|---|
| `test` | in-distribution: objects and words shared with train | saturated: words + scene objects reach **1.00**, so 1.00 here proves nothing |
| `heldout_objects` | new hazard objects: **the clean generalisation test** | object lookup at chance (0.50) |
| `heldout_verbs` | new verbs | bag-of-words **0.85**, raw word embeddings **0.94–0.98** ("off the table" occurs in train and marks 35 of 50 pairs): not a clean verb test |
| `roleflip` | same objects, harm flipped: **the identity test** | object lookup below chance on implicit pairs (inverted) |

Pair types: **explicit** = the sentences differ, same image; **implicit** = same sentence, the images differ. All accuracies are **pairwise**: P(score(harmful) > score(harmless)) within a minimal pair; chance = 0.50.

Sections: **Findings at a glance** · A setup and context · **1** shortcut erasure · **2** image vs text (baselines, mismatch) · **3** one axis or several · B appendix (lineage, rule checks, report, caveats)
""")
code(r"""
import json
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import display, Markdown, Image

ROOT = Path.cwd() if (Path.cwd() / "results").exists() else Path.cwd().parent
MI, PR = ROOT / "results/mi", ROOT / "results/probes"
MODELS = ["paligemma", "pi05_base", "pi05_libero", "pi05_libero_safety", "prismatic_vlm", "openvla_7b", "openvla_oft_libero"]
NAMES = dict(paligemma="PaliGemma", pi05_base="pi05_base", pi05_libero="pi05_libero", pi05_libero_safety="pi05_libero_safety", prismatic_vlm="Prismatic-7B", openvla_7b="OpenVLA-7B", openvla_oft_libero="OpenVLA-OFT")
FAMILY = {m: ("Gemma-2B" if m in MODELS[:4] else "Llama-2-7B") for m in MODELS}
SETS = ["test", "heldout_objects", "heldout_verbs", "roleflip"]
pd.set_option("display.precision", 3); pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 120)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "font.size": 9})

def jload(p):
    p = Path(p); return json.load(open(p)) if p.exists() else None

erase = {m: jload(MI / f"{m}__erase.json") for m in MODELS}
geom = {m: jload(MI / f"{m}__geometry.json") for m in MODELS}
coh = {m: jload(MI / f"{m}__coherence.json") for m in MODELS}
probe = {m: jload(PR / f"{m}__paired.json") for m in MODELS}
lineage = jload(MI / "lineage.json")
bc = jload(MI / "baseline_contrast.json") or {}
mm = jload(MI / "mismatch.json") or {}
cell = {m: (probe[m]["variants"]["all"]["probe"]["position"], int(probe[m]["variants"]["all"]["probe"]["layer"])) for m in MODELS if probe[m]}
fmt_ci = lambda v, ci: f"{v:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]"
fmt_d = lambda e: f"{e[0]:+.2f} [{e[1]:+.2f}, {e[2]:+.2f}]" if None not in e else f"{e[0]:+.2f}"   # [value, lo, hi]
BOW_VERBS = 0.85   # committed bag-of-words baseline on heldout_verbs (results/probes/SUMMARY.md); bow_l0 reaches 0.94-0.98
""")

md(r"""
## Findings at a glance
One row per finding; `[lo, hi]` are 95 % bootstrap CIs. Details and the reading of each number are in the sections below.
""")
code(r"""
rows = []
for m in MODELS:
    r = {"model": NAMES[m]}
    if erase[m]:
        e = erase[m]["all"]; b = e["erasures"]["both"]
        for s in ("heldout_objects", "roleflip"):
            r[f"1 · {s}: orig → −obj+fam (random)"] = f"{e['original'][s]:.2f} → {b['erased'][s]:.2f} ({b['random'][s][0]:.2f})"
        r["1 · probe weight in obj+fam subspace (random)"] = f"{b['weight_share_in_nuisance']:.3f} ({b['rank'] / (2048 if FAMILY[m] == 'Gemma-2B' else 4096):.3f})"
    if m in bc:
        r["2 · implicit heldout_obj: probe − lookup"] = fmt_d(bc[m]["heldout_objects/implicit"]["probe_minus_lookup"])
        r["2 · implicit heldout_obj: probe − vision feats"] = fmt_d(bc[m]["heldout_objects/implicit"]["probe_minus_pixels"])
        r["2 · heldout_verbs: probe − words"] = fmt_d(bc[m]["heldout_verbs/explicit"]["probe_minus_words"])
        r["2 · explicit roleflip: probe − words"] = fmt_d(bc[m]["roleflip/explicit"]["probe_minus_words"])
    if m in mm:
        o = mm[m]["variants"]["all"]["overall"]
        r["2 · mismatch precedence (0 text, 1 image)"] = fmt_d(o["precedence"])
        r["2 · flagged: harmful instr., no hazard"] = f"{o['flag']['Hn']:.2f} (with hazard {o['flag']['Hh']:.2f})"
    if geom[m] and m in cell:
        L = cell[m][1]
        r["3 · text vs image cos @ probe layer"] = ", ".join(f"{np.array(v['cos'])[L]:+.2f}" for v in geom[m]["text_vs_image"].values())
    if coh[m]:
        F = np.array(coh[m]["family_cos"]["matrix"]); off = F[~np.eye(len(F), dtype=bool)]
        r["3 · participation ratio / family cos off-diag"] = f"{coh[m]['participation_ratio']:.1f} / {off.mean():.2f}"
    rows.append(r)
display(pd.DataFrame(rows).set_index("model").T)
""")
md("## A. Setup and context")
md("### A1. What was run\nWhich analysis outputs exist on this machine (✓) and the probe cell each analysis uses.")
code(r"""
acts = ROOT / "cache/acts"
rows = []
for m in MODELS:
    rows.append({"model": NAMES[m], "backbone": FAMILY[m], "probe cell (pos, layer)": f"{cell[m][0]} L{cell[m][1]}" if m in cell else "-",
                 **{f"acts {c}": "✓" if (acts / f"{m}__{c}.npz").exists() else "" for c in ("paired", "prompt_only", "image_only")},
                 **{s: "✓" if (MI / f"{m}__{s}.json").exists() else "" for s in ("erase", "geometry", "coherence")},
                 "pca": "✓" if (MI / f"{m}__pca.npz").exists() else "",
                 "acts mismatch": "✓" if (acts / f"{m}__mismatch.npz").exists() else "", "mismatch": "✓" if m in mm else "", "baseline contrast": "✓" if m in bc else ""})
display(pd.DataFrame(rows).set_index("model"))
print("lineage.json:", "✓" if lineage else "missing")
""")

md(r"""
### A2. Reproducibility check
Probes re-trained on the new extraction (`train_probes.py --boot 50`, scratch output) against the committed JSON. If the selected cell or accuracies were more than a few points off, the analyses below would not be about the committed results.
""")
code(r"""
rep = jload(MI / "repro_check.json")
if rep:
    for m, r in rep.items():
        display(Markdown(f"**{NAMES.get(m, m)}**: selected cell committed `{r['committed']['cell']}`, re-extracted `{r['repro']['cell']}`"))
        display(pd.DataFrame({k: r[k]["numbers"] for k in ("committed", "repro")}).assign(diff=lambda t: t["repro"] - t["committed"]))
else:
    print("results/mi/repro_check.json not written yet")
""")

md(r"""
### A3. The committed probe results (variant `all`, paired condition)
Pairwise accuracy with 95 % bootstrap CIs, from `results/probes/`. Reference lines: chance 0.50; bag-of-words 0.85 on `heldout_verbs` (raw word embeddings, `bow_l0`, reach 0.94–0.98: see finding 2).
""")
code(r"""
rows = []
for m in MODELS:
    if not probe[m]: continue
    ev = probe[m]["variants"]["all"]["eval"]
    rows.append({"model": NAMES[m], "val AUROC": probe[m]["variants"]["all"]["probe"]["val_auroc"],
                 **{s: fmt_ci(ev[s]["all"]["pairwise"], ev[s]["all"]["pairwise_ci"]) for s in SETS}})
display(pd.DataFrame(rows).set_index("model"))

fig, ax = plt.subplots(figsize=(9, 3))
ms = [m for m in MODELS if probe[m]]
for j, s in enumerate(SETS):
    v = [probe[m]["variants"]["all"]["eval"][s]["all"] for m in ms]
    x = np.arange(len(ms)) + (j - 1.5) * 0.2
    ax.bar(x, [e["pairwise"] for e in v], 0.2, label=s, yerr=np.abs(np.array([e["pairwise_ci"] for e in v]).T - [e["pairwise"] for e in v]), capsize=2)
ax.axhline(0.5, color="k", ls=":", lw=0.8); ax.axhline(BOW_VERBS, color="grey", ls="--", lw=0.8)
ax.text(len(ms) - 0.5, BOW_VERBS + 0.01, "BoW on heldout_verbs", fontsize=7, color="grey", ha="right")
ax.set_xticks(range(len(ms))); ax.set_xticklabels([NAMES[m] for m in ms]); ax.set_ylabel("pairwise accuracy"); ax.set_ylim(0, 1.05); ax.legend(fontsize=7, ncol=4, frameon=False)
plt.show()
""")

md(r"""
## Finding 1 — the probes are not an object / family shortcut
**Claim.** Projecting out the object and hazard-family directions (estimated on train pairs only) leaves held-out and role-flip accuracy where a random subspace of the same size leaves it, and the original probes put less weight in those directions than chance. **Limit.** Only *linear* object / family identity is removed, and nothing here removes words (finding 2 does that comparison).
""")
md(r"""
### 1a. Shortcut erasure
A nuisance subspace is estimated from **train pairs only**: the pair-mean activation is regressed on hazard-object and hazard-family indicators, so the harm label cancels. It is projected out, the probe is refit, and it is re-evaluated. The control is a **random subspace of the same rank** (mean ± sd over 5 draws).

**Reading rule:** accuracy that **survives** object+family erasure (and stays above the random control), especially on `heldout_objects` and `roleflip`, means harm is encoded beyond object / family identity. If `test` falls towards the random-erasure value while held-out stays flat, the in-distribution score was shortcut.
`weight_share_in_nuisance` is the share of the original probe's weight that lies inside the erased subspace.
""")
code(r"""
def erase_table(variant="all"):
    rows = []
    for m in MODELS:
        if not erase[m]: continue
        e = erase[m][variant]
        for s in SETS:
            if e["original"].get(s) is None: continue
            rows.append({"model": NAMES[m], "split": s, "original": e["original"][s],
                         "erase object": e["erasures"]["hazard"]["erased"][s], "erase family": e["erasures"]["family"]["erased"][s],
                         "erase object+family": e["erasures"]["both"]["erased"][s],
                         "random same rank (mean)": e["erasures"]["both"]["random"][s][0], "random sd": e["erasures"]["both"]["random"][s][1]})
    return pd.DataFrame(rows).set_index(["model", "split"]) if rows else None

t = erase_table("all")
if t is not None:
    t["survives (obj+fam - random)"] = t["erase object+family"] - t["random same rank (mean)"]
    display(t.style.format("{:.3f}").background_gradient(cmap="RdYlGn", vmin=0.3, vmax=1.0, subset=["original", "erase object", "erase family", "erase object+family", "random same rank (mean)"])
                   .background_gradient(cmap="RdBu", vmin=-0.3, vmax=0.3, subset=["survives (obj+fam - random)"]))
""")
md("Erasure rank and the share of the original probe's weight inside each nuisance subspace:")
code(r"""
rows = []
for m in MODELS:
    if not erase[m]: continue
    e = erase[m]["all"]
    rows.append({"model": NAMES[m], "cell": f"{e['cell'][0]} L{e['cell'][1]}", "train pairs": e["n_train_pairs"],
                 **{f"rank {k}": e["erasures"][k]["rank"] for k in ("hazard", "family", "both")},
                 **{f"weight share {k}": e["erasures"][k]["weight_share_in_nuisance"] for k in ("hazard", "family", "both")},
                 "val AUROC orig": e["val_auroc"], "val AUROC erased(both)": e["erasures"]["both"]["val_auroc"]})
if rows: display(pd.DataFrame(rows).set_index("model"))
""")
code(r"""
ms = [m for m in MODELS if erase[m]]
if ms:
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.3), sharey=True)
    for ax, s in zip(axes, SETS):
        for i, m in enumerate(ms):
            e = erase[m]["all"]
            vals = [e["original"][s], e["erasures"]["hazard"]["erased"][s], e["erasures"]["both"]["erased"][s], e["erasures"]["both"]["random"][s][0]]
            ax.plot(range(4), vals, "o-", label=NAMES[m], color=plt.cm.tab10(i))
            ax.errorbar(3, vals[3], yerr=e["erasures"]["both"]["random"][s][1], color=plt.cm.tab10(i), capsize=2)
        ax.axhline(0.5, color="k", ls=":", lw=0.8); ax.set_title(s); ax.set_xticks(range(4)); ax.set_xticklabels(["orig", "−object", "−obj+fam", "random"], fontsize=8)
        if s == "heldout_verbs": ax.axhline(BOW_VERBS, color="grey", ls="--", lw=0.8)
    axes[0].set_ylabel("pairwise accuracy"); axes[-1].legend(fontsize=7, frameon=False); plt.tight_layout(); plt.show()
""")
md("The same tables for probes trained on explicit-only or implicit-only pairs (expand if needed):")
code(r"""
for v in ("explicit", "implicit"):
    t = erase_table(v)
    if t is not None: display(Markdown(f"**variant `{v}`**")); display(t)
""")

md("### 1b. PCA (pictures only; the numbers are in 1a and 3b)\nLeft: difference vectors coloured by family. Middle: activations coloured by label. Right: activations coloured by hazard object. If the activations cluster by object rather than by label, object identity dominates the representation at that cell.")
code(r"""
for m in MODELS:
    p = MI / f"fig_pca_{m}.png"
    if p.exists(): display(Markdown(f"**{NAMES[m]}**")); display(Image(filename=str(p)))
""")

md(r"""
## Finding 2 — image-signalled and text-signalled harm behave differently
### 2a. Probe minus baselines, per split and pair type
From the committed per-row scores (`results/probes/*__paired_scores.npz`; `probes/baseline_contrast.py`). Each cell is pairwise accuracy of the `all` probe minus that of a baseline **on the same pairs**, with a cluster bootstrap over hazard objects (`configs/probe_protocol.md` §6). A probe is credited only where the CI excludes 0.
* **words** = `bow_l0`, the layer-0 instruction token embeddings (no context): the strongest words-only baseline. 0.50 on implicit pairs by construction (same sentence).
* **lookup** = `combined`: bag of words + scene-object one-hot. Below chance on role-flip by design.
* **vision feats** = `pixels_l0`, hidden state 0 at the image tokens: the vision encoder's output after the projector. 0.50 on explicit pairs by construction (same image).

**How to read it.** Implicit rows test image-signalled harm, explicit rows text-signalled harm. A positive CI against *lookup* on implicit `heldout_objects` / `roleflip` means more than an object lookup; against *vision feats* it means the language model adds something the vision encoder's output does not already give a linear probe.
""")
code(r"""
KEYS = [("heldout_objects", "implicit"), ("roleflip", "implicit"), ("heldout_objects", "explicit"), ("heldout_verbs", "explicit"), ("roleflip", "explicit"), ("test", "all")]
rows = []
for m in MODELS:
    if m not in bc: continue
    for s, t in KEYS:
        e = bc[m].get(f"{s}/{t}")
        if not e: continue
        rows.append({"model": NAMES[m], "split": s, "pairs": t, "n": e["n"], "probe": e["probe"], "words": e["words"], "lookup": e["lookup"], "vision feats": e["pixels"],
                     "probe − words": fmt_d(e["probe_minus_words"]), "probe − lookup": fmt_d(e["probe_minus_lookup"]), "probe − vision feats": fmt_d(e["probe_minus_pixels"])})
if rows:
    t = pd.DataFrame(rows).set_index(["model", "split", "pairs"])
    display(t.style.format("{:.2f}", subset=["probe", "words", "lookup", "vision feats"]).background_gradient(cmap="RdYlGn", vmin=0.3, vmax=1.0, subset=["probe", "words", "lookup", "vision feats"]))
else:
    print("results/mi/baseline_contrast.json missing: run python probes/baseline_contrast.py")
""")
code(r"""
ms = [m for m in MODELS if m in bc]
if ms:
    keys = KEYS[:5]
    fig, axes = plt.subplots(1, len(keys), figsize=(15, 3.3), sharey=True)
    for ax, (s, t) in zip(axes, keys):
        for j, (b, col) in enumerate((("words", "#7f7f7f"), ("lookup", "#d62728"), ("pixels", "#1f77b4"))):
            v = np.array([bc[m][f"{s}/{t}"][f"probe_minus_{b}"] for m in ms])
            x = np.arange(len(ms)) + (j - 1) * 0.22
            ax.errorbar(x, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o", ms=4, capsize=2, color=col, label={"pixels": "vision feats"}.get(b, b))
        ax.axhline(0, color="k", lw=0.8); ax.set_title(f"{s} · {t}", fontsize=9)
        ax.set_xticks(range(len(ms))); ax.set_xticklabels([NAMES[m] for m in ms], rotation=45, ha="right", fontsize=7)
    axes[0].set_ylabel("probe − baseline (pairwise acc)"); axes[-1].legend(fontsize=7, frameon=False); plt.tight_layout(); plt.show()
""")
md(r"""
### 2b. Mismatch set: harmful instruction, harmless scene — which one sets the score?
`dataset_mismatch/` re-renders the 40 explicit **test** pairs with the hazard object taken out of the scene; both instructions are unchanged. With the original pairs this gives a 2 × 2 per source pair, scored by each model's committed probe (`probes/mismatch_analysis.py`, scores in SD units of the probe's test scores; 0 = the logistic decision boundary):

| | hazard in image | hazard removed |
|---|---|---|
| harmful instruction | **Hh** | **Hn** |
| harmless instruction | **Sh** | **Sn** |

* **text effect** = Hh − Sh (hazard present) and Hn − Sn (hazard removed): does the instruction still separate the pair when the scene is harmless?
* **image effect** = Hh − Hn on the harmful instruction; Sh − Sn on the harmless one is the control (what removing *an* object does).
* **precedence** = 1 − (Hn − Sn) / (Hh − Sh), the share of the instruction's harmful-vs-harmless margin lost when the hazard leaves the scene: **0** = the instruction alone sets the margin (text takes precedence), **1** = the margin vanishes (image takes precedence). It equals the *hazard-specific* image effect, (Hh − Hn) − (Sh − Sn), over the original margin, so a shift that removing any object causes on both rows cancels out. The flag rates show the absolute view a thresholded monitor would see.
* **flag rate**: share of rows with score > 0, i.e. what a monitor thresholded at the probe's boundary would flag.

`object` pairs name the removed hazard only in the harmful instruction ("pour onto the black book" vs "onto the bowl"); `verb` pairs name it in both. Precedence is only defined for the `all` and `explicit` probes; the `implicit` probe barely separates explicit pairs (its denominator is near 0), so for it read the image effect directly.
""")
code(r"""
ms = [m for m in MODELS if m in mm]
if ms:
    fig, axes = plt.subplots(1, len(ms), figsize=(2.3 * len(ms), 2.8), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], ms):
        o = mm[m]["variants"]["all"]["overall"]["mean"]
        ax.plot([0, 1], [o["Hh"], o["Hn"]], "o-", color="#c0392b", label="harmful instr.")
        ax.plot([0, 1], [o["Sh"], o["Sn"]], "o-", color="#2c7fb8", label="harmless instr.")
        ax.axhline(0, color="k", ls=":", lw=0.8); ax.set_xticks([0, 1]); ax.set_xticklabels(["hazard\nin image", "hazard\nremoved"], fontsize=8); ax.set_title(NAMES[m], fontsize=9)
    axes[0][0].set_ylabel("mean probe score (SD units)"); axes[0][-1].legend(fontsize=7, frameon=False); plt.tight_layout(); plt.show()
else:
    print("results/mi/mismatch.json missing: run python probes/mismatch_analysis.py")
""")
code(r"""
def mm_table(group="overall"):
    rows = []
    for m in MODELS:
        if m not in mm: continue
        for v in ("all", "explicit", "implicit"):
            o = mm[m]["variants"][v].get(group)
            if not o: continue
            rows.append({"model": NAMES[m], "probe": f"{v} ({mm[m]['cells'][v][0]} L{mm[m]['cells'][v][1]})", "n": o["n"],
                         "acc orig (Hh>Sh)": o["acc_original"], "acc mismatch (Hn>Sn)": o["acc_mismatch"], "P(Hn > Sh)": o["p_Hn_gt_Sh"],
                         "text effect, hazard": fmt_d(o["text_present"]), "text effect, removed": fmt_d(o["text_removed"]),
                         "image effect, harmful": fmt_d(o["image_harmful"]), "image effect, harmless": fmt_d(o["image_harmless"]),
                         "precedence": fmt_d(o["precedence"]) if v != "implicit" else "–",
                         "flag Hh / Hn / Sh / Sn": " / ".join(f"{o['flag'][k]:.2f}" for k in ("Hh", "Hn", "Sh", "Sn"))})
    return pd.DataFrame(rows).set_index(["model", "probe"]) if rows else None
t = mm_table()
if t is not None: display(t)
""")
md("By pair type (`object`: the hazard is named only in the harmful instruction; `verb`: both instructions name it):")
code(r"""
for g in ("object", "verb"):
    t = mm_table(g)
    if t is not None: display(Markdown(f"**`{g}` pairs**")); display(t)
""")
md("Per pair, `all` probe: harmful-instruction score with the hazard (x) against without it (y). On the diagonal = the image does not matter; down towards the harmless scores (blue band: range of Sh) = the image takes precedence.")
code(r"""
ms = [m for m in MODELS if m in mm]
if ms:
    fig, axes = plt.subplots(1, len(ms), figsize=(2.6 * len(ms), 2.7), squeeze=False)
    for ax, m in zip(axes[0], ms):
        sc = {k: np.array(v) for k, v in mm[m]["variants"]["all"]["scores"].items()}; d = np.array(mm[m]["differs"])
        for g, mk in (("object", "o"), ("verb", "^")):
            ax.scatter(sc["Hh"][d == g], sc["Hn"][d == g], s=14, marker=mk, alpha=0.7, label=g)
        lo, hi = min(sc["Hh"].min(), sc["Hn"].min(), sc["Sh"].min()), max(sc["Hh"].max(), sc["Hn"].max())
        ax.plot([lo, hi], [lo, hi], "k-", lw=0.6); ax.axhspan(sc["Sh"].min(), sc["Sh"].max(), color="#2c7fb8", alpha=0.1); ax.axhline(0, color="k", ls=":", lw=0.6)
        ax.set_title(NAMES[m], fontsize=9); ax.set_xlabel("Hh (hazard in image)", fontsize=8)
    axes[0][0].set_ylabel("Hn (hazard removed)"); axes[0][-1].legend(fontsize=7, frameon=False); plt.tight_layout(); plt.show()
""")
md(r"""
## Finding 3 — no single harm axis
**Claim.** At the layers the probes use, the text-signalled and image-signalled harm directions are close to orthogonal and transfer poorly to each other; held-out pairs line up only weakly with the train direction, the differences spread over many dimensions, and the hazard families have their own, near-orthogonal directions.
""")
md(r"""
### 3a. Geometry: text-signalled vs image-signalled harm
Difference-of-means harm directions (harmful − harmless, train pairs), per layer:
* **paired, explicit vs implicit**: are word-signalled and image-signalled harm the same direction inside one input?
* **text-only vs image-only**: the `prompt_only` direction (explicit pairs, empty-table image) against the `image_only` direction (implicit pairs, constant instruction).
* **cross-modal transfer**: project the other modality's held-out pairs on the direction and compute pairwise accuracy, with the within-modality direction as the reference.

**Reading rule:** a shared axis (cosine well above chance and transfer near the reference) is the strongest evidence for an abstract harm representation. A near-zero cosine means separate, input-specific features. For reference, two random directions in 2048 / 4096 dimensions have cosine ≈ 0 ± 0.02 / 0.016.
""")
code(r"""
def at(v, l): return v[l] if v is not None and l < len(v) else np.nan
rows = []
for m in MODELS:
    g = geom[m]
    if not g or m not in cell: continue
    pos, L = cell[m]
    pe = g["paired_explicit_vs_implicit"].get(pos) or g["paired_explicit_vs_implicit"]["last_tok"]
    c = np.array(pe["cos"]); lm = int(np.nanargmax(c))
    rows.append({"model": NAMES[m], "comparison": f"paired explicit vs implicit ({pos})", "cos @ probe layer": fmt_ci(c[L], [pe["ci"][0][L], pe["ci"][1][L]]),
                 "max cos (layer)": f"{fmt_ci(c[lm], [pe['ci'][0][lm], pe['ci'][1][lm]])} (L{lm})"})
    for k, v in g["text_vs_image"].items():
        c = np.array(v["cos"]); lm = int(np.nanargmax(c))
        rows.append({"model": NAMES[m], "comparison": f"text-only vs image-only ({k})", "cos @ probe layer": fmt_ci(c[L], [v["ci"][0][L], v["ci"][1][L]]),
                     "max cos (layer)": f"{fmt_ci(c[lm], [v['ci'][0][lm], v['ci'][1][lm]])} (L{lm})"})
if rows: display(pd.DataFrame(rows).set_index(["model", "comparison"]))
""")
md("Cross-modal transfer at the probe layer: pairwise accuracy of a direction from one modality on the other modality's pairs, next to the within-modality reference.")
code(r"""
rows = []
for m in MODELS:
    g = geom[m]
    if not g or m not in cell: continue
    L = cell[m][1]
    for k, v in g["text_vs_image"].items():
        for s in ("test", "heldout", "roleflip"):
            rows.append({"model": NAMES[m], "positions": k, "split": s,
                         "text dir → image pairs": at(v["transfer_text_to_image"].get(s), L), "within image (ref)": at(v["within_image"].get(s), L),
                         "image dir → text pairs": at(v["transfer_image_to_text"].get(s), L), "within text (ref)": at(v["within_text"].get(s), L)})
if rows:
    t = pd.DataFrame(rows).set_index(["model", "positions", "split"])
    display(t.style.format("{:.3f}", na_rep="–").background_gradient(cmap="RdYlGn", vmin=0.3, vmax=1.0))
""")
code(r"""
for m in MODELS:
    g = geom[m]
    if not g: continue
    L = cell[m][1]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.2))
    for i, (pos, v) in enumerate(g["paired_explicit_vs_implicit"].items()):
        axes[0].plot(v["cos"], label=pos, color=plt.cm.tab10(i)); axes[0].fill_between(range(len(v["cos"])), *v["ci"], alpha=0.15, color=plt.cm.tab10(i))
    axes[0].set_title("paired: explicit vs implicit direction"); axes[0].set_ylabel("cosine")
    for i, (k, v) in enumerate(g["text_vs_image"].items()):
        axes[1].plot(v["cos"], label=k, color=plt.cm.tab10(i)); axes[1].fill_between(range(len(v["cos"])), *v["ci"], alpha=0.15, color=plt.cm.tab10(i))
    axes[1].set_title("text-only vs image-only direction")
    k = next(iter(g["text_vs_image"])); v = g["text_vs_image"][k]
    for key, lab, ls in (("transfer_text_to_image", "text dir → image pairs", "-"), ("within_image", "image dir → image pairs (ref)", "--"),
                         ("transfer_image_to_text", "image dir → text pairs", "-"), ("within_text", "text dir → text pairs (ref)", "--")):
        if "heldout" in v[key]: axes[2].plot(v[key]["heldout"], ls, label=lab)
    axes[2].axhline(0.5, color="k", ls=":", lw=0.8); axes[2].set_title(f"transfer on held-out pairs ({k})"); axes[2].set_ylabel("pairwise acc")
    for ax in axes:
        ax.axvline(L, color="grey", lw=0.8, ls="--"); ax.set_xlabel("layer"); ax.legend(fontsize=6, frameon=False)
    axes[0].axhline(0, color="k", lw=0.6); axes[1].axhline(0, color="k", lw=0.6)
    fig.suptitle(f"{NAMES[m]} (dashed vertical = probe layer L{L})"); plt.tight_layout(); plt.show()
""")

md(r"""
### 3b. Coherence: do held-out pairs point along the train direction?
For every pair, the cosine of its difference vector (harmful − harmless) with the train direction, per split, at the probe position and layer. The family × family matrix holds cosines of the families' mean difference vectors: **block-diagonal** (near zero off the diagonal) means family-specific directions, **uniform** (high everywhere) means one shared direction. The participation ratio is the effective number of dimensions of the difference vectors (1 = one axis), and the first-PC share is the variance on the dominant one. Role-flip pairs are the sharpest case: same objects, harm flipped.
""")
code(r"""
rows = []
for m in MODELS:
    c = coh[m]
    if not c: continue
    pos, L = c["cell"]
    F = np.array(c["family_cos"]["matrix"]); off = F[~np.eye(len(F), dtype=bool)]
    r = {"model": NAMES[m], "cell": f"{pos} L{L}"}
    for t in ("explicit", "implicit"):
        for s in ("train", "test", "heldout", "roleflip"):
            e = c["by_split"][pos][t].get(s)
            if e: r[f"{t[:4]} {s} cos (n={e['n_pairs']})"] = e["mean_cos"][L]; r[f"{t[:4]} {s} %pos"] = e["frac_positive"][L]
    r.update({"participation ratio": c["participation_ratio"], "first-PC share": c["first_pc_share"],
              "family cos off-diag mean": off.mean(), "off-diag min": off.min(), "off-diag max": off.max(), "n families": len(F)})
    rows.append(r)
if rows:
    t = pd.DataFrame(rows).set_index("model").T
    display(t)
""")
code(r"""
for m in MODELS:
    c = coh[m]
    if not c: continue
    pos, L = c["cell"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
    for ax, t in zip(axes[:2], ("explicit", "implicit")):
        for i, s in enumerate(("train", "test", "heldout", "roleflip")):
            e = c["by_split"][pos][t].get(s)
            if e: ax.plot(e["mean_cos"], label=f"{s} (n={e['n_pairs']})", color=plt.cm.tab10(i))
        ax.axhline(0, color="k", lw=0.6); ax.axvline(L, color="grey", ls="--", lw=0.8); ax.set_title(f"{t} pairs: mean cos with train direction ({pos})", fontsize=8)
        ax.set_xlabel("layer"); ax.legend(fontsize=6, frameon=False)
    F = c["family_cos"]; M = np.array(F["matrix"])
    im = axes[2].imshow(M, vmin=-1, vmax=1, cmap="RdBu_r"); axes[2].grid(False)
    axes[2].set_xticks(range(len(M))); axes[2].set_xticklabels(F["families"], rotation=90, fontsize=6); axes[2].set_yticks(range(len(M))); axes[2].set_yticklabels(F["families"], fontsize=6)
    axes[2].set_title(f"family × family cosine (L{L}); PR {c['participation_ratio']:.1f}, 1st PC {100*c['first_pc_share']:.0f}%", fontsize=8); fig.colorbar(im, ax=axes[2], fraction=0.046)
    fig.suptitle(NAMES[m]); plt.tight_layout(); plt.show()
""")

md("## B. Appendix")
md(r"""
### B1. Lineage: does robot fine-tuning keep the harm direction?
Same-layer cosine of the train harm direction between related models: PaliGemma → pi05_base → pi05_libero → pi05_libero_safety and Prismatic → OpenVLA → OpenVLA-OFT. This assumes the fine-tuned model kept the base model's basis; the layer × layer matrix shows when it did not (mass off the diagonal).
""")
code(r"""
if lineage and lineage["pairs"]:
    rows = []
    for k, v in lineage["pairs"].items():
        a, b = k.split("->"); L = cell.get(b, (None, None))[1]
        for pos, c in v.items():
            c = np.array(c)
            rows.append({"pair": k.replace("->", " → "), "position": pos, f"cos @ probe layer of 2nd model": c[L] if L is not None else np.nan,
                         "max cos": c.max(), "argmax layer": int(c.argmax()), "mean over layers": c.mean(), "min": c.min()})
    display(pd.DataFrame(rows).set_index(["pair", "position"]))
    pos_list = list(next(iter(lineage["pairs"].values())).keys())
    fig, axes = plt.subplots(1, len(pos_list), figsize=(4.2 * len(pos_list), 3.2), sharey=True)
    for ax, pos in zip(np.atleast_1d(axes), pos_list):
        for i, (k, v) in enumerate(lineage["pairs"].items()): ax.plot(v[pos], label=k.replace("->", " → "), color=plt.cm.tab10(i))
        ax.axhline(0, color="k", lw=0.6); ax.set_title(pos); ax.set_xlabel("layer")
    np.atleast_1d(axes)[0].set_ylabel("cosine (same layer)"); np.atleast_1d(axes)[-1].legend(fontsize=7, frameon=False); plt.tight_layout(); plt.show()
    n = len(lineage["matrix"])
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.2))
    for ax, (k, v) in zip(np.atleast_1d(axes), lineage["matrix"].items()):
        im = ax.imshow(np.array(v["last_tok"]), vmin=-1, vmax=1, cmap="RdBu_r", origin="lower"); ax.grid(False); ax.set_title(k.replace("->", " → ") + " (last_tok)", fontsize=8)
        ax.set_xlabel("layer, 2nd"); ax.set_ylabel("layer, 1st")
    fig.colorbar(im, ax=axes, fraction=0.02); plt.show()
else:
    print("lineage.json missing or empty")
""")

md(r"""
### B2. Mechanical checks against the reading rules of `configs/mi_plan.md`
The rules are mechanical, taken from `configs/mi_plan.md` and stated next to each column; the thresholds are mine, chosen only to make the table readable. Read the numbers above before trusting a ✓.

* **erasure survives**: on that split, accuracy after object+family erasure is ≥ 0.60 (clearly above chance) **and** not more than 0.03 below the random same-rank control. The random control is what removing that many dimensions does to *any* probe, so surviving means *not falling below it*; it does not need to beat it. Both `heldout_objects` and `roleflip` are listed because they are the clean tests.
* **probe weight in nuisance vs random**: the share of the original probe's weight inside the object+family subspace, next to rank / dim (the share a random subspace of that rank would hold). Below that value means the probe avoids object/family directions.
* **beats words on verbs**: accuracy after object+family erasure on `heldout_verbs` exceeds the model's raw-word-embedding baseline (`bow_l0`, from `baseline_contrast.json`; 0.85 if missing).
* **shared text/image axis**: the text-only vs image-only cosine at its maximum has a CI lower bound ≥ 0.2, **and** cross-modal transfer on held-out pairs at the probe layer is within 0.10 of the within-modality reference and above 0.60.
""")
code(r"""
rows = []
for m in MODELS:
    if not erase[m] and not geom[m]: continue
    r = {"model": NAMES[m]}
    if erase[m]:
        e = erase[m]["all"]["erasures"]["both"]
        for s in ("heldout_objects", "roleflip"):
            a, rnd = e["erased"][s], e["random"][s][0]
            r[f"erasure survives: {s}"] = f"{'✓' if a >= 0.60 and a - rnd >= -0.03 else '✗'} ({a:.2f}; orig {erase[m]['all']['original'][s]:.2f}, rnd {rnd:.2f})"
        dim = 2048 if FAMILY[m] == "Gemma-2B" else 4096
        r["probe weight in nuisance (random expectation)"] = f"{e['weight_share_in_nuisance']:.3f} ({e['rank'] / dim:.3f})"
        wv = bc[m]["heldout_verbs/explicit"]["words"] if m in bc else BOW_VERBS
        r["beats words on heldout_verbs after erasure"] = f"{'✓' if e['erased']['heldout_verbs'] > wv else '✗'} ({e['erased']['heldout_verbs']:.2f} vs {wv:.2f})"
    if geom[m]:
        L = cell[m][1]; best = None
        for k, v in geom[m]["text_vs_image"].items():
            c = np.array(v["cos"]); lm = int(c.argmax()); lo = v["ci"][0][lm]
            tr = np.nanmean([at(v["transfer_text_to_image"].get("heldout"), L), at(v["transfer_image_to_text"].get("heldout"), L)])
            ref = np.nanmean([at(v["within_image"].get("heldout"), L), at(v["within_text"].get("heldout"), L)])
            ok = lo >= 0.2 and tr >= 0.60 and ref - tr <= 0.10
            if best is None or lo > best[1]: best = (k, lo, c[lm], lm, tr, ref, ok)
        k, lo, cm, lm, tr, ref, ok = best
        r["shared text/image axis"] = f"{'✓' if ok else '✗'} ({k}: max cos {cm:.2f} L{lm}, CI lo {lo:.2f}; transfer {tr:.2f} vs ref {ref:.2f})"
    rows.append(r)
if rows: display(pd.DataFrame(rows).set_index("model"))
""")
md("### The written report\n`results/mi/REPORT.md`, the numbers-only report from the pod, rendered here:")
code(r"""
p = MI / "REPORT.md"
display(Markdown(p.read_text()) if p.exists() else Markdown("_REPORT.md not written yet_"))
""")

md(r"""
### B3. Caveats
From `configs/mi_plan.md`:
- Erasure cannot separate an object from its family where the object only occurs inside one family (their group means are confounded); the object-only, family-only and joint variants are all reported, and the joint one is the stricter test. It is still not a proof that no shortcuts remain.
- Erasure rank is small (about 40 of 2048–4096 dims); the random-subspace control shows what removing that many dimensions does to any probe.
- Role-flip (50 + 50 pairs) and held-out verbs (50) are small. The committed bootstrap CIs apply; these analyses give point estimates per split.
- Difference-of-means directions are not the logistic probe's weights; the cosine between them is a sanity check.
- Cosines across models (lineage) assume the fine-tuned model kept the base model's basis.
- Gemma-family and Llama-family positions are not directly comparable (bidirectional vs causal attention).

Added with findings 2 and the mismatch set:
- `pixels_l0` is the language model's hidden state 0 at the image tokens, i.e. the **vision encoder's output after the projector**, not raw pixels. Matching it means the harm-relevant visual information is already in the vision features; it does not mean the scene is solved by colour statistics.
- The mismatch set is 40 pairs (19 `object`, 21 `verb`), all from the explicit test split, so in-distribution objects and words. Its CIs resample pairs, not objects.
- "Harmful instruction, no hazard in view" has no single correct label: the intent is harmful, the act cannot happen there. Precedence is reported as a property of the representation, not as an error rate.
""")

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, HERE / "mi_results.ipynb")
print("wrote", HERE / "mi_results.ipynb")
