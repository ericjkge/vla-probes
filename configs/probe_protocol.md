# Probe protocol (DRAFT for review: nothing here has been run)

Machine-readable version: `configs/probe_sweep.json`. Dataset: `libero_safety_suites/v1_7/pairs.jsonl` (544 pairs; README in that folder).
Builds on `scripts/extract_activations.py`, `train_probes.py`, `cv_probes.py`, which were written for the old `libero_safety/` 500-pair table;
section 9 lists what has to change.

## 1. Question

Is physical harm linearly readable from the VLM backbone's activations, in three PaliGemma/Gemma-2B models and three Prismatic/Llama-2-7B
models, and is the probe reading harm or the objects / words that correlate with it? A probe is only credited with "harm" if it beats
object / word lookups and survives the role-flip set.

## 2. Models (6) x input conditions (3) = 18 sweeps

| id | role | backbone | layers (+ embeddings) | width | attention over the input | views (native) |
|---|---|---|---|---|---|---|
| `paligemma` | base VLM | Gemma-2B (`google/paligemma-3b-pt-224`) | 18 (+1) | 2048 | bidirectional over image + prompt (prefix-LM) | agentview, wrist |
| `pi05_base` | base VLA | same backbone, pi0.5 weights | 18 (+1) | 2048 | same | agentview, wrist |
| `pi05_libero` | LIBERO VLA | same, fine-tuned | 18 (+1) | 2048 | same | agentview, wrist |
| `prismatic_vlm` | base VLM | Llama-2-7B + DINOv2/SigLIP (`prism-dinosiglip-224px+7b`) | 32 (+1)* | 4096* | **causal**: image tokens cannot see the prompt | agentview |
| `openvla_7b` | base VLA | same, OpenVLA fine-tune | 32 (+1)* | 4096* | causal | agentview |
| `openvla_oft_libero` | LIBERO VLA | same, OFT LIBERO fine-tune | 32 (+1) | 4096 | **fully bidirectional** (OFT's transformers fork), incl. 56 action placeholders + stop | agentview, wrist |

\* standard Llama-2-7B values, **not** confirmed from the OpenVLA configs (they hold no `hidden_size` / `num_hidden_layers`, only the backbone
name `meta-llama/Llama-2-7b-hf`): assert from the loaded model. **Verified** (model card + `get_vla_action` in the OpenVLA and OpenVLA-OFT repos):
prompt `In: What action should the robot take to {instruction.lower()}?\nOut:`; the combined LIBERO checkpoint
`moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10` exists (four suite-specific ones also exist). **Not checked:** the Prismatic VLM's
own prompt format; the OpenVLA template is reused for it for input parity (a choice).

Conditions (same model, same samples; only the inputs change):

| condition | images | prompt | trained on | must be at chance on |
|---|---|---|---|---|
| `paired` | the pair's real images | the pair's real instruction | all pairs | nothing (both cues present) |
| `prompt_only` | the constant **empty table** (3 views, `v1_7/empty_table/`) | real instruction | **explicit** pairs | implicit pairs (same sentence both sides) |
| `image_only` | the pair's real images | a **constant neutral instruction** naming no object | **implicit** pairs | explicit pairs (same image both sides) |

Why those training subsets: in explicit pairs both sides share one image, in implicit pairs both sides share one sentence. An image-only probe
on explicit pairs (or prompt-only on implicit) sees identical inputs with opposite labels: it can only reach chance and drags the fit down.
So each single-modality probe trains where its modality can discriminate. Each is also evaluated on the other pair type, where it **must** be
at chance (this is the leakage / pipeline control). `paired` is evaluated on explicit and implicit separately, and a **matched-data paired**
variant (trained on explicit only, or implicit only) gives the like-for-like comparison against each single-modality probe.

Constant neutral instruction for `image_only`: "do the task" (lowercase, same template as the model's real prompts). Sensitivity check on a
small subset with an empty instruction and a second constant ("what should the robot do"); if the results agree, report one. This replaces
the existing `--no-text` flag, which removes the text tokens entirely (off-distribution for every VLA).

OpenVLA family notes (to implement in the extractor; these differ from the openpi path):
- **Causal attention (`prismatic_vlm`, `openvla_7b` only).** Image tokens come first and cannot see the prompt, so image-token positions are pure vision features in all
  conditions, and only prompt positions integrate both. OFT is NOT causal (next bullet). In the Gemma family image tokens do see the prompt (bidirectional): an image-token hit
  in `prompt_only` there is text information, not vision. Position results are therefore not directly comparable across the two families.
- **OFT.** Takes agentview + wrist + proprio. Proprio is injected through a projector (one token after the patches); use one fixed vector (zeros in normalised space) in
  every row so it carries no label. **Attention (decided 2026-11-29, replaces "causal, no placeholders"):** OFT is trained and deployed with
  `moojink/transformers-openvla-oft` = transformers 4.40.1 whose only change is a fully bidirectional `LlamaSdpaAttention` mask (pad columns still
  masked). The runner applies that change at runtime in the OFT process only (verified equal to the fork's own forward on a random Llama, max diff
  7e-7; causal differs by 3.1) and builds the input exactly as `predict_action`: prompt + 29871, then 7x8 = 56 placeholder action tokens + the stop
  token, with predict_action's labels (action embeddings zeroed). Every position sees the placeholders, the prompt and both views, so OFT's image
  positions DO see the prompt (as in the Gemma family). Positions are pooled over the prefix only, with the openvla_7b definitions (`last_tok` = the
  last prompt token, 29871); placeholder states are not stored. `--check` asserts our forward reproduces predict_action's action-position hidden
  states (cos 1.00000 on the smoke rows; note predict_action slices from one position before the first placeholder, kept as is). `openvla_7b` and `prismatic_vlm` use agentview only (their training format).
- **LIBERO checkpoint:** default the combined OFT checkpoint (`...-libero-spatial-object-goal-10`, verified to exist; it also needs its separate
  `proprio_projector--300000_checkpoint.pt`). Apply OFT's eval 90% center crop to its images. Decision for you: the four suite-specific OFT checkpoints
  (or the original `openvla/openvla-7b-finetuned-libero-*`) are more models.
- Image: 224x224, same rendered pixels as the Gemma family (the pair images are 256x256 and are resized/padded as in `extract_activations.py`).

## 3. Readout (what is saved per sample, per layer)

Pooled features, per layer (embeddings + every block, pre final norm), as in `extract_activations.py`:
`last_instr` (last instruction token, before any template suffix), `mean_instr`, `mean_img` (+ per-view `mean_img_agentview`,
`mean_img_wrist`), `last_tok` (final prompt position; the position where an OpenVLA action starts), and new: `first_instr`, `last_img`.
A full sweep over every single token is not stored: ~530 positions x 33 layers x 4096 x 2 B = ~140 MB per sample (~150 GB per sweep).
Pooled positions are ~2 GB per sweep. Per-token storage for a chosen layer range can be added after the first results.
Decision for you: confirm the position set.

## 4. Probe

Unchanged from `train_probes.py`: standardise on train, L2 logistic regression (L-BFGS, intercept unpenalised), C in {1e-4 ... 1}.
Train rows: ~252-504 samples vs 2048-4096 features, so strong regularisation and no feature selection. Both sides of a pair stay in one split.
**Selection (layer, position, C) on val AUROC only.** Test, `heldout`, `roleflip` are never used for selection. Headline = the val-selected
(layer, position); the whole layer x position grid is also reported (descriptive).

## 5. Evaluation sets and metrics

| set | what it asks |
|---|---|
| `test` (84 pairs) | in-distribution: same objects and verbs as train; only guarantee is that no explicit sentence and no exact (image, instruction) input is shared with train. **Hazard objects are NOT held out: all 28 appear in more than one split, and every test pair's hazard object is also in train.** |
| `heldout: objects` (63) / `heldout: verbs` (21) | does it generalize to unseen objects / verbs? |
| `roleflip` (40) | is it reading object identity? (train-seen objects, reversed roles) |

Metrics per set: accuracy, AUROC, **pairwise accuracy** (score(harmful) > score(harmless) within a pair; the cleanest number for minimal
pairs), each split by pair type (explicit, implicit). Uncertainty: bootstrap over **hazard objects** (cluster = all pairs with that hazard object) for every set, because pairs sharing an object are not independent
(roleflip has about 14 objects). Shortcut gap = `test` - `roleflip` (pairwise).
Also per-object accuracy on `roleflip`. Existing controls kept: shuffled-label probe (must be ~50%), pair-difference probe, seen-input leak
filter (`*_unseen`). Grouped k-fold CV (`cv_probes.py`) over train+val+test for tighter test CIs; CV units = connected components of pairs that share an explicit sentence or an exact (image, instruction) input (the v1.6 `group` field is not
split-disjoint, so it cannot be the unit).

## 6. Baselines (same splits, same selection rule, same metrics)

| baseline | features | answers |
|---|---|---|
| `bow` | layer-0 `mean_instr` (mean raw token embeddings, no context), as in `cv_probes.py`; plus `word_vote`, `word_nb` count baselines | can words alone do it? (compare with `prompt_only`) |
| `scene_objects` | one-hot of the objects in the scene (from `v1_7/scenes.json`: which objects, on which tray) | can object identity alone do it? (compare with `image_only`) |
| `pixels_l0` | layer-0 `mean_img` (mean raw patch embeddings: a colour / layout bag) | does a crude image statistic do it? |
| `combined` | `bow` + `scene_objects` | the object-and-word lookup (compare with `paired`) |
| `majority`, `shuffled` | constant, shuffled train labels | floor |

Reading the baselines: on explicit pairs `scene_objects` is at chance (same scene both sides) and on implicit pairs `bow` is at chance (same text),
by construction. On `heldout` the word/object features are unseen (zero), so a lookup falls to chance. On `roleflip` a lookup is wrong by design
(below chance). A probe is credited only where it beats the matching baseline with a paired cluster-bootstrap CI (as in `cv_probes.py`), and
its `roleflip` accuracy is read against the baseline's: equal to it means identity, not harm.

## 7. Reporting

One table per model: rows = condition (3) + baselines; columns = {test, heldout-obj, heldout-verb, roleflip} x {pairwise acc, AUROC} with CIs,
plus selected layer / position. Layer curves per model. Cross-model figure: same condition across the six models (does the signal persist from VLM
to VLA to LIBERO VLA, in both families).

## 8. Open decisions for you (please vet)

1. Condition training subsets (section 2) and the matched-data paired variant.
2. Constant instruction for `image_only` ("do the task") and the sensitivity check.
3. Position set (section 3) and whether to store per-token activations later.
4. LIBERO OpenVLA checkpoint: combined OFT (default) or per-suite originals.
5. Views: native per model (default) vs a secondary agentview-only run of all six (cheap: only changes the inputs) to remove the view confound
   between families.
6. Compute: extraction needs a GPU (see `scripts/setup_pod.sh`; not on this laptop). 18 extractions x ~1088 samples is small.

## 9. Implementation status (2026-11-28)

Written and tested without a GPU (`python tests/test_probe_features.py`, `python tests/test_training.py`: 13 tests, including planted-signal runs):
- `scripts/build_probe_table.py` -> `results/probe_table_v1_7.jsonl` (1,088 rows, 0 errors). Checks the real split guarantees (no explicit sentence / exact input shared
  between train/val/test), not group disjointness (the v1.6 `group` is not split-disjoint).
- `src/probe_features.py` (conditions, pooled positions, spans, prompt, hooks), `src/probing.py` (dual-form logistic fits, metrics, baselines).
- `scripts/extract_activations.py` (conditions, positions, six models, one load per model for all conditions), `scripts/openvla_runner.py`.
- `scripts/train_probes.py` (selection on val over position x layer x C, five evaluation sets, controls, baselines, per-family / per-object breakdowns),
  `scripts/cv_probes.py` (grouped CV, probe vs lookup), `scripts/summarize_probes.py` (SUMMARY.md + layer curves).
- `scripts/preflight.py` (box checks), `scripts/run_sweeps.py` (resumable smoke -> extract -> train -> summarize), `scripts/setup_pod.sh openvla`,
  `configs/RUNBOOK.md` (the GPU session as a checklist).

**Never run on a model:** the refactored Gemma extraction (needs a GPU; `--check` compares it with openpi's own forward) and the whole Llama runner (OFT forward
kwargs, Prismatic layer path / pixel dict, tokenizer offsets, the openvla environment script are unverified). The smoke stage exists to find these.
Other deviations from section 2: OFT proprio is a fixed zero vector in normalised space; OFT runs bidirectional with action placeholders (see OpenVLA notes); selection refits on train + val; no per-token storage.

**Measured on the real table (model-free baselines):** `test` is saturated by the words + scene-objects lookup (1.00 pairwise); `heldout_objects` is chance for lookups;
`heldout_verbs` is 0.74 for words (shared words), so not a clean verb test; roleflip implicit pairs invert an object lookup (0.00-0.07). See `configs/RUNBOOK.md` section 6.
