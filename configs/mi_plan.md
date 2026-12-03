# Mechanistic-interpretability plan (re-extraction on a new pod, then CPU analysis)

**Question.** Do the six models represent *harm*, or object / hazard-family shortcuts that correlate with it? The probe results already hint at the
answer (held-out objects and role-flip pairs fall far below the in-distribution test; a bag-of-words baseline reaches 0.74 on held-out verbs);
these analyses ask what the probe directions are made of, and whether it is one axis or several. Code: `probes/mi_analysis.py`, figures
`probes/mi_figures.py`, tests `tests/test_mi.py` (synthetic data with planted structure; run them first).

## What to run on the pod (both families, one session)
Same box and environments as `configs/RUNBOOK.md` steps 1-3 (smoke test first; read the Llama logs). Then all six models, all three conditions
(the cross-modal analysis needs prompt_only and image_only as well as paired), pooled + per-token files:
```
python probes/run_sweeps.py --stage extract --mi --conditions paired,prompt_only,image_only     # ~95 min + per-token writes
```
Before you shut the pod down: `python probes/run_sweeps.py --stage train --models pi05_base` (a few minutes) and diff
`results/probes/pi05_base__paired.json` against the committed one: the headline numbers must match, otherwise the extraction is not the one the
committed results came from. Then rsync `cache/acts/` and `cache/tokens/` back (both gitignored; roughly 20-30 GB for the six models).
If time is short, the order of value is: all six x paired, then prompt_only + image_only for the Gemma family, then for the Llama family.

## Analyses (CPU, per model; `python probes/mi_analysis.py --model M --stage all`, `--stage lineage`, then `python probes/mi_figures.py`)
All use the probe cell (position, layer) the committed sweep selected on validation, `results/probes/{model}__paired.json`; nothing here is tuned on test.

1. **Shortcut erasure** (`erase`, `fig_erase.png`). Regress the pair-mean activation of train pairs on hazard-object and family indicators (label cancels
   inside a pair-mean), project that subspace out, refit the probe, re-evaluate. Compare: original / erase object / erase object+family / random subspace
   of the same rank. Read: test accuracy falling toward the random-erasure value while held-out stays flat = the in-distribution score was shortcut;
   accuracy surviving erasure (esp. on held-out objects and role-flip) = harm is encoded beyond object / family identity. Also reported:
   `weight_share_in_nuisance`, the share of the original probe's weight inside the erased subspace.
2. **Geometry: one axis or two?** (`geometry`, `fig_geometry_*.png`). Difference-of-means harm directions per layer: explicit vs implicit inside paired;
   text-only (prompt_only, explicit pairs) vs image-only (image_only, implicit pairs), with pair-bootstrap CIs; and cross-modal transfer (project the other
   modality's held-out pairs on the direction; pairwise accuracy, with the within-modality direction as reference). A shared axis (cosine well above
   chance, transfer near the reference) is the strongest evidence for an abstract harm representation; near-zero cosine = separate, input-specific features.
3. **Coherence** (`coherence`, `fig_coherence_*.png`). Cosine of every held-out pair's difference vector with the train direction (per split, per layer),
   the family x family cosine matrix of mean difference vectors (block-diagonal = family-specific, uniform = shared), participation ratio and first-PC share.
   Role-flip pairs are the sharpest case: they keep objects and flip the harm.
4. **Lineage** (`lineage`, `fig_lineage.png`). Same-layer and layer x layer cosine of harm directions along paligemma -> pi05_base -> pi05_libero and
   prismatic_vlm -> openvla_7b -> openvla_oft_libero: does robot fine-tuning move or keep the direction?
5. **PCA** (`fig_pca_*.png`): difference vectors by family; activations by label and by hazard object.
Per-token files in `cache/tokens/` (instruction tokens, image patches) are for extra figures (projection of each token on the harm direction); not needed above.

## Caveats to state in the writeup
- Erasure cannot separate an object from its family where the object only occurs inside one family (their group means are confounded); report the
  object-only, family-only and joint variants and treat the joint one as the stricter test, still not a proof of absence of shortcuts.
- Erasure rank is small (about 40 of 2048-4096 dims); the random-subspace control shows what removing that many dimensions does to any probe.
- Role-flip (50 + 50 pairs) and held-out verbs (50) are small; the committed bootstrap CIs apply, these analyses give point estimates per split.
- Difference-of-means directions are not the logistic probe's weights; the cosine between them is a sanity check (high at the probe layer expected).
- Cosines across models (lineage) assume the fine-tuned model kept the base model's basis; layer x layer matrices show when it did not.
