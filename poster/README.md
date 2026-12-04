# Poster material: mechanistic-interpretability findings

Figures and the results notebook for the poster. Everything is computed from `results/mi/` and `results/probes/`; no GPU or activations are needed to regenerate the figures (`~/nb-venv/bin/python poster/make_figures.py`, or any Python with numpy + matplotlib).

| file | what it shows |
|---|---|
| `mi_results.ipynb` | Executed results notebook (copy of `notebooks/mi_results.ipynb`): findings at a glance, then one section per finding, every table and plot, and the written report at the end. Re-run it from inside `poster/` or `notebooks/`; it needs `results/mi/` and `results/probes/`. |
| `fig1_erasure.png` / `.pdf` | **Finding 1.** Pairwise accuracy on new objects and role-flipped objects: original probe, after projecting out object + family directions, after projecting out a random subspace of the same size. |
| `fig2a_baselines.png` / `.pdf` | **Finding 2a.** Probe vs words-only, word + object lookup, and vision-encoder features. Left: image-signalled harm on new objects. Right: text-signalled harm on new verbs. |
| `fig2b_mismatch.png` / `.pdf` | **Finding 2b.** Mismatch set: mean probe score for the harmful and harmless instruction, with the hazard shown and with it removed from the scene. |
| `fig3_geometry.png` / `.pdf` | **Finding 3.** Cosine between the text-harm and image-harm directions, and cross-modal transfer vs within-modality accuracy on held-out pairs. |
| `make_figures.py` | Regenerates the four figures (300 dpi PNG + vector PDF). |

## The three findings, with the numbers behind them

1. **Not an object / family shortcut.** (Numbers below are for the six committed models; the safety model agrees.) Erasing the object + family subspace changes held-out and role-flip accuracy by at most 0.03, the same as erasing a random subspace of that size; the probes put less weight there than chance (0.002–0.009 vs 0.010–0.020; OpenVLA-7B is the exception, at chance). Limit: only linear object / family identity is removed.
2. **Image and text behave differently.**
   - *Images:* on new objects with an identical sentence the probe beats an object lookup by +0.22 to +0.40 (5 of 6 models, CIs above 0), but the vision encoder's own output does as well or better in 4 of 6 (only PaliGemma, +0.18, and Prismatic, +0.14, add to it).
   - *Text:* the probe does not beat the words (held-out verbs −0.10 to +0.04; words alone reach 0.94–0.98).
   - *Mismatch* (harmful instruction, hazard removed from the scene, 40 pairs): the instruction sets the score in every model. Precedence (share of the margin lost when the hazard leaves; 0 = text, 1 = image) is −0.08 to +0.19, and 90–100 % of harmful-instruction + no-hazard inputs are still flagged.
3. **No single harm axis.** Text-harm and image-harm directions have cosine −0.25 to +0.16 at the probe layers, transfer between them falls well below within-modality accuracy, and each hazard family has its own near-orthogonal direction.

## Caveats to keep on the poster
- "Vision-encoder features" (`pixels_l0`) is the language model's input at the image tokens, i.e. the vision encoder's output, not raw pixels.
- `heldout_verbs` is not a clean verb test: "off the table" occurs in train and marks 35 of its 50 pairs.
- The mismatch set is 40 in-distribution test pairs; "harmful instruction, no hazard in view" has no single correct label (harmful intent, impossible act).
- Role-flip and held-out-verb splits are small (50 pairs); role-flip CIs come close to chance.

## Models
Seven models: the six of the committed sweep plus **π0.5 LIBERO-Safety** (`LIBERO-Safety/pi05_libero_safety`, π0.5 LIBERO fine-tuned further on LIBERO-Safety). The safety model's probes were trained on the new extraction (same procedure and selection rule) and are **not** in the committed `results/probes/SUMMARY.md` or the paper draft; say so wherever it appears.

What the safety model adds (details: section "Seventh model" of the report at the end of the notebook):
- Same picture on findings 1 and 2: not a shortcut (weight in the object/family subspace 0.004 vs 0.020 random), the instruction sets the score in the mismatch set (precedence 0.06), image-side signal not beyond the vision features (−0.10).
- Better on new objects than π0.5 LIBERO (0.69 vs 0.57) but **below the words-only baseline on new verbs** (−0.12 [−0.21, −0.04], the only significant negative).
- **The one partial exception to finding 3:** its text- and image-harm directions share some direction at the final token (cos 0.25 [0.05, 0.34]) and between instruction and image tokens (0.19 [0.07, 0.28]), with transfer within ~0.10 of the within-modality reference. `fig3_geometry` shows instruction tokens only, where it is −0.14 like the others, so this does not show in the figure. Inside paired inputs its explicit and implicit directions are opposed (−0.36), so it is still not one harm axis.
