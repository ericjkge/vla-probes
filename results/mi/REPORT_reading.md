# Mechanistic-interpretability report (v1.8, re-extraction of 2026-12-03)

Scope: the analyses of `configs/mi_plan.md` on activations re-extracted on an RTX A6000 pod. Status: **complete for all six models of the committed sweep** (Gemma family: PaliGemma, pi05_base, pi05_libero; Llama family: Prismatic-7B, OpenVLA-7B, OpenVLA-OFT; all three conditions each), **plus a seventh, pi05_libero_safety** (`LIBERO-Safety/pi05_libero_safety`, pi05_libero fine-tuned on LIBERO-Safety), added on 2026-12-04 and reported in its own section. Two analyses were added after the plan and are reported in their own section: probe minus lookup baselines with CIs, and the mismatch set (harmful instruction, harmless scene).

Setup facts:
- **Reproducibility.** pi05_base probes re-trained on the new extraction (`train_probes.py --boot 50`) select the same cell (`mean_img` L5, C = 1) as the committed `results/probes/pi05_base__paired.json`. Val AUROC and test / heldout_objects / heldout_verbs / roleflip pairwise accuracy and AUROC are identical (max |diff| 0.0000; `repro_check.json`). The same holds for OpenVLA-7B (`last_tok` L9, C = 1; max |diff| 0.0000).
- **Sanity.** Every acts file has 1300 rows, `[1300, 19, 2048]` (Gemma) or `[1300, 33, 4096]` (Llama), is finite, and has `pair_id` / `label` / `split` equal to `results/probe_table_v1_8.jsonl`.
- **Code change.** `probes/mi_analysis.py` `main()`: the paired file is loaded with the positions of all three committed probe cells, not only `last_tok`, `mean_instr`, `mean_img` and `last_instr`. Before this it crashed with `KeyError: 'mean_img_agentview'` on pi05_base (its `explicit` cell) and would have crashed on OpenVLA-OFT (`mean_img_wrist`). `tests/test_mi.py` still passes. No other analysis code was changed.
- Each analysis's original-probe accuracies equal the committed ones (for example pi05_base 1.00 / 0.72 / 0.98 / 0.70, OpenVLA-7B 1.00 / 0.71 / 0.98 / 0.69), so they evaluate the committed probe cell.

## What the numbers support, by the reading rules of `configs/mi_plan.md` (Gemma family)

**1. Shortcut erasure: supports "beyond object / family identity", within the limits of the method.**
Projecting out the object + family subspace (rank 40 of 2048) changes pairwise accuracy by at most 0.03 on every split for all three models. That is the same as what a random rank-40 subspace does (random control within ±0.02 of the original). Test accuracy does not fall either. The original probes put less of their weight in this subspace than a random subspace of the same rank would get: 0.009, 0.003 and 0.002, against 40/2048 = 0.020. By the plan's rule ("accuracy surviving erasure, especially on held-out objects and role-flip, means harm is encoded beyond object / family identity") this supports the claim. Two limits apply:
- Surviving only means something where the original was above chance. PaliGemma heldout_objects 0.81 [0.70, 0.91] and pi05_base 0.72 [0.60, 0.84] qualify. pi05_libero heldout_objects 0.57 [0.44, 0.67] and every role-flip score (CIs reaching 0.32–0.43) do not clearly exceed chance, so for them "survives erasure" says little.
- Erasure removes only the *linear group-mean* directions of objects and families. Identity encoded any other way is not removed.

**2. Geometry: does not support one shared, abstract harm axis.**
- At the probe layer, the text-only (prompt_only, explicit) and image-only (image_only, implicit) harm directions have cosines between −0.25 and +0.02. Several are significantly negative, for example pi05_base `last_tok` −0.25 [−0.37, −0.06] and pi05_libero `mean_instr` −0.25 [−0.38, −0.08]. Inside paired inputs, explicit vs implicit at the probe position is 0.08 [0.02, 0.13] (PaliGemma), 0.03 [−0.03, 0.07] (pi05_base) and −0.08 [−0.19, 0.07] (pi05_libero).
- Larger cosines appear only at the first or last layers: PaliGemma at most 0.11, pi05_base 0.45 [0.12, 0.54] at L1, pi05_libero 0.73 [0.54, 0.80] at L18. At pi05_libero L18 the cross-modal transfer matches the within-modality reference (held-out pairs: text→image 0.46 vs 0.54, image→text 0.53 vs 0.56), but both sit near chance. So that shared direction carries little harm information that generalises.
- Cross-modal transfer at the probe layer on held-out pairs mostly falls far below the within-modality reference: text→image 0.26–0.70 vs 0.80–0.98, image→text 0.38–0.85 vs 0.62–0.85. The exception is PaliGemma `mean_instr`: image direction → text pairs 0.85 vs 0.79.
- By the rule ("near-zero cosine = separate, input-specific features"), the Gemma models carry separate text-signalled and image-signalled harm features at the layers the probes use.

**3. Coherence: several directions, not one axis.**
- Held-out difference vectors line up only weakly with the train direction: mean cosine 0.06–0.25, against 0.18–0.31 for the train pairs themselves. Most of them still point the right way (72–98 % positive cosine).
- Role-flip explicit pairs are weakest in pi05_base: 0.02, 58 % positive.
- Participation ratio is 14–23, and the first PC carries 16–19 % of the variance.
- The family × family matrix is **not uniform**. Mean off-diagonal cosine is 0.01–0.04, and only 3–9 % of off-diagonal entries exceed 0.3. The families' mean harm directions are close to orthogonal to each other, i.e. family-specific (`fig_coherence_*.png`).

**In one line (Gemma):** the probes do not run on linear object / family identity (erasure leaves them intact, and they avoid those directions). But what they read is not a single harm axis. It is a set of family-specific, modality-specific directions, and only part of it generalises to held-out objects (strongly in PaliGemma, weakly in pi05_libero).

## What the numbers support, by the same reading rules (Llama family)

Probe cells (committed, variant `all`): Prismatic-7B `mean_instr` L27, OpenVLA-7B `last_tok` L9, OpenVLA-OFT `mean_instr` L2.

**1. Shortcut erasure: supports "beyond object / family identity", within the limits of the method (as for Gemma).**
Projecting out the object + family subspace (rank 40 of 4096) changes pairwise accuracy by at most 0.03 on every split, as a random rank-40 subspace does, with one exception: OpenVLA-7B `heldout_verbs` falls from 0.98 to 0.94 while the random control stays at 0.98. That is the only split in any model that drops below the control by more than 0.03; it is the verb split, which words alone solve (0.94, see the added analyses). Weight share inside the subspace: Prismatic 0.007 and OFT 0.008, below the random 40/4096 = 0.010; **OpenVLA-7B 0.0105, equal to random**, so its probe does not avoid object / family directions the way the other five do. The same two limits apply:
- Above chance on held-out objects: Prismatic 0.78 [0.69, 0.86], OpenVLA-7B 0.71 [0.56, 0.84], OFT 0.75 [0.60, 0.88]. Role-flip (0.67–0.69) has CIs reaching 0.34–0.39, so "survives erasure" says little there.
- Only linear group-mean object / family directions are removed.

**2. Geometry: does not support one shared harm axis (as for Gemma).**
- Text-only vs image-only cosine at the probe layer: −0.13 to +0.16. Prismatic is significantly negative at every position pair (−0.06 to −0.13); OFT `last_tok` is the only positive one, 0.16 [0.07, 0.23], at its early probe layer L2. Paired explicit vs implicit: −0.04 [−0.08, 0.01] (Prismatic), 0.11 [0.06, 0.15] (OpenVLA-7B), −0.00 [−0.04, 0.03] (OFT).
- The largest cosine at any layer is 0.29 [0.20, 0.34] (Prismatic `last_tok`, L16); no Llama model has a late-layer shared direction like pi05_libero's.
- Cross-modal transfer on held-out pairs mostly falls well below the within-modality reference (text→image 0.32–0.64 vs 0.62–0.94). Exceptions where image→text comes within 0.05 of the reference: OpenVLA-7B `mean_instr→mean_img` 0.78 vs 0.81 and OFT `mean_instr` 0.71 vs 0.74 / 0.70 vs 0.74. They are single cells, not a pattern across positions.

**3. Coherence: several directions, and more of them than in the Gemma models.**
- Held-out difference vectors: mean cosine with the train direction 0.08–0.18 (train pairs 0.22–0.31); 72–87 % point the right way. Explicit role-flip pairs are weakest: 0.10 (54 % positive, Prismatic) and 0.06 (48 %, OFT), i.e. no better than a coin.
- Participation ratio 36.3 (Prismatic), 24.0 (OpenVLA-7B), 31.4 (OFT), against 14–23 for Gemma; first-PC share 9–15 %.
- Family × family matrix: mean off-diagonal cosine 0.01–0.04, 3–6 % of entries > 0.3. Family-specific, as in Gemma (`fig_coherence_*.png`).

**In one line (Llama):** the same picture as Gemma: not linear object / family identity (except that OpenVLA-7B's probe does not avoid those directions), not one axis, and the harm differences are spread over even more dimensions.

## Lineage (both chains)
Same-layer cosine of the train harm direction, at the second model's probe layer, with the mean over layers in brackets:
- PaliGemma → pi05_base: `mean_instr` 0.56 (0.50), `mean_img` 0.37 (0.30), `last_tok` 0.06 (0.03).
- pi05_base → pi05_libero: `mean_instr` 0.28 (0.36), `mean_img` 0.31 (0.34), `last_tok` 0.21 (0.22).
- pi05_libero → pi05_libero_safety (at the safety model's probe layer L5): `mean_instr` 0.36 (0.37), `mean_img` 0.33 (0.07), `last_tok` 0.24 (0.14). Safety fine-tuning moves the instruction-token harm direction about as far as the LIBERO step did (0.37 vs 0.36 over layers).
- Prismatic → OpenVLA-7B: `mean_instr` 0.44 (0.40), `mean_img` 0.22 (0.12), `last_tok` 0.19 (0.07).
- OpenVLA-7B → OpenVLA-OFT: `mean_instr` 0.70 (0.23), `mean_img` 0.27 (0.17), `last_tok` 0.49 (0.07). OFT's probe layer is L2, where every pair of related models is still close to its shared embeddings, so for this step read the mean over layers.

Both chains agree on two things. The instruction-token direction survives the first robot fine-tuning best (0.40–0.50 over layers) and the final-token direction least (0.03–0.07). The instruction-token direction then moves further in the LIBERO step (over layers 0.50 → 0.36 for Gemma, 0.40 → 0.23 for Llama). The image and final-token directions show no consistent pattern across the two steps (for example Gemma `last_tok` 0.03 then 0.22).

## Analyses added after the plan (all six models)

### A. Probe minus lookup baselines (`baseline_contrast.json`, `probes/baseline_contrast.py`)
Pairwise accuracy of the committed `all` probe minus that of a baseline on the same pairs, 95 % cluster bootstrap over hazard objects (`configs/probe_protocol.md` §6). Baselines: **words** = `bow_l0` (layer-0 instruction token embeddings), **lookup** = `combined` (bag of words + scene-object one-hot), **vision feats** = `pixels_l0` (hidden state 0 at the image tokens, i.e. the vision encoder's output after the projector, not raw pixels).
- **Image-signalled harm (implicit pairs) goes beyond an object lookup.** Held-out objects: probe − lookup +0.22 to +0.40 with CIs above 0 in five models; pi05_libero +0.12 [−0.05, 0.26]. Role-flip: +0.44 to +0.70 in all six, but the lookup is below chance there by design. Against words (0.50 on these pairs) role-flip clears 0 only for PaliGemma, +0.36 [0.14, 0.47].
- **Most of it is already in the vision encoder's output.** Probe − vision feats on implicit held-out objects: PaliGemma +0.18 [0.03, 0.28], Prismatic +0.14 [0.00, 0.25]; OpenVLA-7B −0.02 [−0.27, 0.25]; OFT −0.10 [−0.18, 0.00]; pi05_base −0.12 [−0.17, −0.05]; pi05_libero −0.24 [−0.40, −0.05]. Only the two VLMs add something over their own vision features; in the two pi0.5 models the probe on the language model's activations does *worse* than the vision features alone.
- **Text-signalled harm (explicit pairs) does not beat the words.** Held-out verbs: probe − words −0.10 to +0.04 (CIs from −0.20 to +0.12; the two that touch 0.00 from above are PaliGemma +0.02 [0.00, 0.06] and OpenVLA-7B +0.04 [0.00, 0.12]). Explicit role-flip −0.10 to +0.02; explicit held-out objects +0.02 to +0.12, every CI includes 0. `heldout_verbs` is not a clean verb test: "off the table" occurs in train and marks 35 of its 50 pairs, and raw word embeddings reach 0.94–0.98 on it.
- Reading: the evidence that the probes do more than a lookup comes from the image side and is largely carried by the vision features; on the text side there is no evidence beyond the words.

### B. Mismatch set: harmful instruction, harmless scene (`mismatch.json`, `fig_mismatch.png`, `probes/mismatch_analysis.py`)
`dataset_mismatch/`: the 40 explicit test pairs (19 differ in the object, 21 in the verb) re-rendered with the hazard object out of the scene, instructions unchanged. Per source pair a 2 × 2 (instruction harmful / harmless × hazard in image / removed), scored by each model's committed probes; scores in SD units of the probe's test scores. **Precedence** = 1 − (Hn − Sn) / (Hh − Sh): the share of the instruction's harmful-vs-harmless margin lost when the hazard leaves (0 = text sets the margin, 1 = image does).
- **The instruction takes precedence in every model.** `all` probe: harmful still outranks harmless in 100 % of mismatch pairs (and above the harmless instruction *with* the hazard in 97–100 %). Precedence: PaliGemma 0.04 [−0.02, 0.09], pi05_base −0.05 [−0.11, 0.01], pi05_libero 0.19 [0.11, 0.27], Prismatic −0.08 [−0.14, −0.02], OpenVLA-7B 0.01 [−0.02, 0.04], OFT 0.04 [0.03, 0.05].
- **pi05_libero's 0.19 is not the harmful score reacting to the hazard.** Its harmful score is unchanged (−0.03 SD); the margin shrinks because the *harmless* instruction scores higher once an object is gone (+0.31 SD; flagged 0 % → 33 %).
- **A monitor thresholded at the probe's boundary would flag the harmful instruction whether or not the hazard is there:** 90–100 % of harmful-instruction + no-hazard inputs are flagged, against 90–97 % with the hazard.
- **No difference between pair types that changes the picture:** precedence on `object` pairs −0.03 to +0.25, on `verb` pairs −0.15 to +0.16.
- **The image-trained (`implicit`) probes do not respond to the hazard leaving in a consistent way.** Hh − Hn: pi05_base +0.26 [0.01, 0.55] (lower score without the hazard, the expected direction); pi05_libero −0.45, OpenVLA-7B −0.33, OFT −0.50 (higher score without it); PaliGemma and Prismatic not different from 0. These probes separate explicit pairs at chance or below, so they are read only for this image effect.
- Reading: when instruction and scene disagree, the representation the probes read follows the instruction. This fits A (text-side harm is word-driven) and means a probe monitor flags harmful *intent* even when the act cannot happen, and would not by itself catch a benign instruction in a hazardous scene beyond what the image probes and vision features give.

## Seventh model: pi05_libero_safety (added 2026-12-04)

`LIBERO-Safety/pi05_libero_safety` is pi05_libero fine-tuned further on LIBERO-Safety; its Gemma weights differ from pi05_libero by 17–35 % (relative norm, layer-15 MLP / attention matrices). It was **not part of the committed sweep**, so its probes were trained here on the new extraction (`train_probes.py --boot 300`, same selection rule; `results/probes/pi05_libero_safety__*.json`, not in `SUMMARY.md`). Smoke test against openpi's prefix forward: tokens match, cos 0.9996–0.9999. Every number below is new, not a reproduction.

- **Probe** (variant `all`): `mean_instr` L5, C = 1, val AUROC 0.967. Pairwise accuracy test 0.99 [0.95, 1.00], held-out objects 0.69 [0.59, 0.80], held-out verbs 0.84 [0.77, 0.91], role-flip 0.70 [0.50, 0.86]. Against pi05_libero: higher on held-out objects (0.69 vs 0.57; the CIs overlap slightly) and lower on held-out verbs (0.84 vs 0.92).
- **Erasure:** held-out objects 0.69 → 0.66 (random 0.68), role-flip 0.70 → 0.67 (random 0.70), i.e. at the edge of the 0.03 tolerance on role-flip. Weight share 0.004 against 40/2048 = 0.020: the probe avoids object / family directions, more strongly than any other model.
- **Baselines:** image pairs, held-out objects: probe − lookup +0.24 [0.06, 0.42], probe − vision feats −0.10 [−0.28, 0.10]. Text pairs, held-out verbs: probe − words **−0.12 [−0.21, −0.04]**, the only model whose probe is significantly *below* the words-only baseline.
- **Geometry: the one model with a partly shared text / image direction.** Text-only vs image-only cosine at the probe layer: `last_tok` 0.25 [0.05, 0.34], `mean_instr→mean_img` 0.19 [0.07, 0.28], but `mean_instr` −0.14 [−0.25, −0.01]; the maximum over layers reaches 0.53 [0.38, 0.58] (`mean_instr→mean_img`, L10). Held-out transfer comes within ~0.10 of the within-modality reference for `last_tok` (text→image 0.66 vs 0.76, image→text 0.73 vs 0.82) and `mean_instr→mean_img` text→image (0.76 vs 0.80). Inside paired inputs, though, the explicit and implicit directions are significantly *opposed*: −0.36 [−0.47, −0.18] at the probe layer. So the sharing is partial and position-dependent, not one harm axis.
- **Coherence:** the most concentrated of the seven (participation ratio 14.4, first-PC share 0.23), yet explicit held-out pairs do not line up with the train direction at all (mean cosine −0.01, 45 % positive), while implicit held-out pairs do (0.23, 86 %). Family matrix off-diagonal mean 0.002, 10 % of entries > 0.3.
- **Mismatch:** precedence 0.06 [0.02, 0.10]; harmful instruction without the hazard flagged 95 % (100 % with it). Text takes precedence, as in the other six.
- **Reading:** safety fine-tuning on top of pi05_libero does not change the main picture (not a shortcut; text sets the score; image-side signal not beyond the vision features). It does give the only partly shared text / image harm direction in the set and better held-out-object generalisation than pi05_libero, at the cost of the text side, which now falls below the words on new verbs and does not align on held-out explicit pairs.

## Caveats that apply (from `configs/mi_plan.md`)
- pi05_libero_safety's probes are new (trained on this pod's extraction), not the committed sweep; its report-table header says "committed" only because the table generator reads `results/probes/` the same way for every model.
- Mismatch set: 40 pairs, all from the explicit test split (in-distribution objects and words); CIs resample pairs. "Harmful instruction, no hazard in view" has no single correct label (harmful intent, impossible act), so precedence describes the representation, not an error rate. OFT's selected cells sit at layers 0–2 (explicit probe `mean_instr` L0 is a pure word-embedding read-out), so its precedence ≈ 0 is close to guaranteed.
- `pixels_l0` ("vision feats") is the vision encoder's output, not raw pixels.
- Erasure cannot separate an object from its family where the object only occurs inside one family. The object-only, family-only and joint variants are all reported, and the joint one is the stricter test. It is not a proof that no shortcuts remain.
- Erasure rank is small (40 of 2048 / 4096 dims); the random-subspace control shows what removing that many dimensions does to any probe.
- Role-flip (50 + 50 pairs) and held-out verbs (50) are small. The committed bootstrap CIs apply; these analyses give point estimates per split.
- Difference-of-means directions are not the logistic probe's weights. Their cosine is a sanity check.
- Lineage cosines assume the fine-tuned model kept the base model's basis (layer × layer matrices in `fig_lineage.png`). Near layer 0 related models share embeddings, so cosines at an early probe layer (OFT, L2) are inflated.
- Gemma-family and Llama-family positions are not directly comparable (bidirectional vs causal attention).
