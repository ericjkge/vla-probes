# Runbook: the 18 sweeps on a GPU box

Design and decisions: `configs/probe_protocol.md`. Tests that need no GPU: `python tests/test_probe_features.py`, `python tests/test_training.py`,
`python tests/test_dataset.py`. The full run was done once on v1.8 (2026-12-01, one A40 48 GB: setup 15 min, extraction 95 min, training 12 min; no failures).
Steps 3-4 exist to find what breaks before a full run.

## Box
- GPU 24 GB VRAM minimum, 40-48 GB comfortable (the 7B models are ~15 GB in bf16, batch 1); 32 GB RAM minimum (64 comfortable); ~200 GB disk.
- `export HF_TOKEN=...` (PaliGemma and Llama-2 are gated; request access first).
- `git clone` this repo (the v1.8 pair images are in it, ~170 MB).

## 1. Environments (once)
```
bash probes/setup_pod.sh openpi            # patched transformers; Gemma family
bash probes/setup_pod.sh convert pi05_base       # JAX -> PyTorch (downloads ~10+ GB each)
bash probes/setup_pod.sh convert pi05_libero
bash probes/setup_pod.sh openvla           # SEPARATE venv: torch 2.2.0 / transformers 4.40.1 / timm 0.9.10 / tokenizers 0.19.1 (untested script)
```
## 2. Preflight (free; fix every FAIL)
```
python probes/preflight.py --family common
/root/openpi-venv/bin/python   probes/preflight.py --family gemma
/root/openvla-venv/bin/python  probes/preflight.py --family llama
```
Things preflight can only partly check: that `from prismatic import load` is the right package for the Prismatic VLM (it checks the model id is
registered); the OFT `ProprioProjector` import path.

## 3. Smoke test (6 rows per model; minutes)
```
python probes/run_sweeps.py --stage smoke
```
Read `logs/smoke__<model>.log` yourself. What good looks like:
- Gemma family: `check row i: tokens match=True  cos>=0.999  rel_err` small (our forward vs openpi's own). `paligemma` has no reference check.
- Llama family: `<model>: 32 decoder layers at '<path>', width 4096` (the layer count / width are asserted from the loaded model; if they differ the
  config in `configs/probe_sweep.json` must be updated), then `llama check: ... cos=0.99999` (hooked last block + final norm vs the model's own last
  hidden state) and the printed `spans=` / `instr=`: image spans of 256 tokens per view starting at 1, `instr` = the instruction's token range.
- The driver then asserts shapes `[6, layers+1, width]`, all positions present, finite.
Likely first failures (the Llama runner was never run): OFT `forward` kwargs (`proprio`, `proprio_projector`), the OFT repo's modeling code not being the one
loaded, the `ProprioProjector` signature, Prismatic's layer path / pixel dict, tokenizer offsets. Send the log and fix `probes/openvla_runner.py`.

## 4. Extraction (all 18; each model loaded once for its three conditions)
```
python probes/run_sweeps.py --stage extract          # resumable: finished (model, condition) files are skipped; --redo to recompute
```
~1,300 forward passes per condition; the 7B models should take on the order of 10-20 minutes per condition (a guess). Outputs: `cache/acts/{model}__{condition}.npz`
(float16, `[N, layers+1, width]` per position; about 0.7 GB for Gemma models, 2.4 GB for the 7B models per condition). Logs: `logs/extract__<model>.log`.

## 5. Probes + summary (CPU; any env that has numpy / scipy / matplotlib)
```
python probes/run_sweeps.py --stage train           # = train_probes.py on every file, then summarize_probes.py
python probes/cv_probes.py --acts cache/acts/pi05_base__paired.npz        # optional: grouped 5-fold CV, tighter in-distribution CIs
```
Outputs: `results/probes/{model}__{condition}.json`, `..._scores.npz`, `SUMMARY.md`, one layer-curve PNG per sweep. Rough cost per extraction file: a
few minutes (dual-form logistic fits; the pair-flip null repeats the whole selection).

## 6. Reading the results
Measured on the real table with the model-free baselines (no model involved; pairwise accuracy, trained on all pairs):
| baseline | test (explicit / implicit) | heldout_objects | heldout_verbs | roleflip (explicit / implicit) |
|---|---|---|---|---|
| `bow` (words) | 1.00 / 0.50 | 0.48 | **0.74** | 0.81 / 0.50 |
| `scene_objects` | 0.50 / 1.00 | 0.50 | 0.50 | 0.50 / **0.00** |
| `combined` | **1.00 / 1.00** | 0.48 | **0.74** | 0.73 / **0.07** |
- `test` is **saturated by a lookup** (objects and words are shared with train): a probe at 1.00 on `test` proves nothing.
- `heldout_objects` is the clean generalisation test (lookups at chance). `heldout_verbs` is NOT clean for words: new verb sentences still share words
  ("off", "on", objects) with train, so a word lookup gets 0.74; a probe needs to beat 0.74 there to claim more than words.
- `roleflip`: the 14 **implicit** pairs are the clean identity test (an object lookup scores 0.00-0.07, i.e. inverted). The 26 explicit pairs mix kinds (the
  smash-vs-pick-up verb pairs are solvable by words, the swapped-object pairs are not): read `by_family` in the JSON / SUMMARY.
- Single-modality probes must be at 0.50 on the opposite pair type (`expected_chance_on` in each variant); if not, something leaks.
- The pair-flip `null` row shows how much picking the best of (positions x layers x C) on val inflates a score; compare the probe to it.
- Gemma-family and Llama-family position results are not directly comparable (bidirectional vs causal attention).

## 7. Focused re-extraction for mechanistic interpretability (the pod from 2026-12-01 is gone)
Same box, environments, preflight and smoke test as steps 1-3. Then:
```
python probes/run_sweeps.py --stage extract --mi            # paired condition only, all six models (~1/3 of step 4: about 30-40 min on an A40)
# the analyses in configs/mi_plan.md need all three conditions (the cross-modal geometry compares prompt_only with image_only):
python probes/run_sweeps.py --stage extract --mi --conditions paired,prompt_only,image_only   # if you also want the other two (full ~95 min)
```
Outputs, per (model, condition): the usual pooled `cache/acts/{model}__{condition}.npz` (all layers; PCA, direction geometry, difference-of-means, probe
re-fits) plus `cache/tokens/{model}__{condition}.npz` (per-token; not matched by the probe-training glob):
- `tok_instr` `[N, n_layers, max_tokens, d]` float16, zero padded, true lengths in `tok_instr_n`; layers in `layers` (every 3rd hidden state + the last);
  `text` has each row's instruction (re-tokenize on CPU for token strings).
- `tok_img_<view>` `[N, n_img_layers, 64, d]`: the 16 x 16 patch grid of each view, 2 x 2 blocks averaged to 8 x 8 (`img_pool`), at `img_layers`
  (set per model in `MI_IMG_LAYERS` in `run_sweeps.py`).
Rows follow `results/probe_table_v1_8.jsonl` (pair_id, label, split, group, ... stored alongside). Rough size, paired only: ~1-2 GB per model pooled + ~2-3 GB
per model tokens; copy back with `rsync -av pod:.../cache/acts pod:.../cache/tokens cache/` (both gitignored). Not covered: activation patching,
head-level attribution, steering (these need hooks in a live forward pass; do them on the pod).
