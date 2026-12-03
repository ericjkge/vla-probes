# Instructions for the Claude instance on the GPU pod

Paste everything below the line into the pod's Claude session. It assumes this repo (with the `--mi` extraction changes and `probes/mi_analysis.py`) is
cloned at the working directory and `HF_TOKEN` is exported (PaliGemma and Llama-2 are gated).

---

You are on a fresh GPU pod (one 40-48 GB GPU, ~200 GB disk). Your job is to re-extract activations for a finished probing project and then run a CPU
analysis on them. Read `configs/RUNBOOK.md` (steps 1-7), `configs/mi_plan.md` and the docstrings of `probes/extract_activations.py` and
`probes/mi_analysis.py` first. The probe results in `results/probes/` are committed and final: never overwrite them except as step 5 says, and do not
change `dataset/` or `results/probe_table_v1_8.jsonl`. Do not modify the analysis code except to fix a crash, and report every such change.

Do these in order. After each step say in one or two lines what happened. If a step fails, stop and report the exact error and what you tried; do not
skip ahead and do not invent results.

1. **Environments (RUNBOOK step 1).** `bash probes/setup_pod.sh openpi`, convert `pi05_base` and `pi05_libero`, then `bash probes/setup_pod.sh openvla`
   (a separate venv; the script is untested for that venv, so expect to fix it). Then run `python probes/preflight.py` for `--family common`, `gemma`
   (openpi venv) and `llama` (openvla venv) and fix every FAIL. Run the no-GPU tests with any env that has numpy: `python tests/test_probe_features.py`,
   `python tests/test_training.py`, `python tests/test_mi.py` (all must print `ok`).

2. **Smoke test (RUNBOOK step 3).** `python probes/run_sweeps.py --stage smoke`. Read `logs/smoke__<model>.log` yourself for all six models, using the
   "what good looks like" list in the runbook (token match, cos >= 0.999, 32 layers / width 4096 for Llama models, image spans of 256 tokens per view).
   The Llama-family runners are the most likely to break (OFT `forward` kwargs, `ProprioProjector` import path, Prismatic's `from prismatic import load`);
   fix `probes/openvla_runner.py` if needed and re-run until all six say SMOKE OK. Smoke files are `cache/acts/smoke__*.npz`; delete them afterwards.

3. **Extraction.** `python probes/run_sweeps.py --stage extract --mi --conditions paired,prompt_only,image_only`, in the background, writing to
   `logs/`. It takes about 95 minutes, is resumable (re-running skips finished files), and saves per model/condition `cache/acts/{model}__{condition}.npz`
   plus `cache/tokens/{model}__{condition}.npz`. Check progress from the logs without polling more often than every few minutes. If the budget is tight,
   the priority order is: all six models x paired; then prompt_only and image_only for the Gemma models; then for the Llama models. Tell me which files
   exist when you stop.

4. **Sanity check the files.** For each acts file: 1300 rows, shapes `[1300, layers+1, width]` (Gemma 19 x 2048, Llama 33 x 4096), all finite,
   `pair_id`/`label`/`split` equal to `results/probe_table_v1_8.jsonl`. Report anything off.

5. **Reproducibility check (important).** Train on one extraction and compare with the committed results, writing to a scratch directory so the committed
   files are untouched: `python probes/train_probes.py --acts cache/acts/pi05_base__paired.npz --out /tmp/repro --boot 50`, then compare headline
   numbers (selected position/layer, val AUROC, test / heldout / roleflip pairwise accuracy of the `all` variant) with
   `results/probes/pi05_base__paired.json`. Do the same for `openvla_7b__paired`. They should agree closely (small differences are expected from
   bootstrap and float16); if the selected cell or accuracies differ by more than a few points, STOP and report: the analyses below would not
   be about the committed results.

6. **Analysis (CPU; any env with numpy, scipy, matplotlib).** For each of the six models whose three conditions exist:
   `python probes/mi_analysis.py --model <model> --stage all`. Then `python probes/mi_analysis.py --stage lineage` (needs the paired files), then
   `python probes/mi_figures.py`. Outputs go to `results/mi/` (`*.json`, `*__pca.npz`, `fig_*.png`). For a model with only the paired condition run
   `--stage erase`, `--stage coherence` and `--stage pca` separately (the geometry stage needs all three). If a stage crashes, read the traceback, fix the
   cause in the smallest way, re-run, and list the change. The analyses load several positions of a 2.4 GB file as float32; if RAM runs out, say so
   rather than changing the analysis design.

7. **Report.** Write `results/mi/REPORT.md` with, per model, the numbers (not interpretation beyond what the plan states):
   - erasure (variant `all`): original vs erase-object vs erase-object+family vs random same-rank, for test / heldout_objects / heldout_verbs /
     roleflip, plus `weight_share_in_nuisance`;
   - geometry: cosine between text-only and image-only directions and between paired explicit and implicit, at the probe layer and the layer of
     maximum cosine (with CI), and cross-modal transfer accuracy against its within-modality reference;
   - coherence: mean cosine of test / heldout / roleflip difference vectors with the train direction at the probe layer; participation ratio and
     first-PC share; whether the family cosine matrix is block-diagonal or uniform (describe, with the figure name);
   - lineage: same-layer cosines per pair of models.
   State plainly which results support "harm is encoded beyond object / family shortcuts" and which do not, using the reading rules in
   `configs/mi_plan.md`, and list the caveats from that file that apply. Do not claim a result the numbers do not show.

8. **Package.** Do not commit large files. Create `mi_bundle.tar.gz` containing `results/mi/`, `cache/tokens/` and `cache/acts/` (the acts are large;
   say the sizes first and, if the total is over ~30 GB, bundle `results/mi/` alone and tell me how to rsync the rest). Print the exact `rsync`
   commands I should run from my laptop to pull everything into the same paths in my local clone. Then stop; I will shut the pod down.
