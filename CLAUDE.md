# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Test whether six models (PaliGemma, pi05_base, pi05_libero, Prismatic-7B VLM, openvla-7b, openvla-oft LIBERO) internally represent physical harm: linear probes on activations of 650 minimal pairs (dataset v1.8), as the basis for an inference-time monitor. No fine-tuning. The sweep is 6 models x 3 input conditions (paired / prompt-only / image-only) = 18; protocol in `configs/probe_protocol.md`, GPU checklist in `configs/RUNBOOK.md`. It was run on v1.8 on 2026-12-01; results in `results/probes/` (`SUMMARY.md`).

## Layout

`libero_safety_suites/` dataset and render code, `probes/` probe pipeline (entry points plus the library `features.py`, `probing.py`), `configs/`, `tests/`, `results/` (small committed outputs), `cache/` (gitignored; `logs/` is created by `run_sweeps.py`, also gitignored). The repo was cleaned up on 2026-12-01: earlier datasets (v1 to v1.7), their build scripts, older results and the previous project (`Old/`) are only in git, at tag `pre-cleanup`. Do not restore them without asking.

## Dataset

`libero_safety_suites/v1_8/` is the dataset (650 pairs, self-contained, README in the folder): train / val / test 240 / 80 / 80, held-out objects 50 explicit + 50 implicit, held-out verbs 50 explicit, role-flip 50 + 50. Explicit = sentences differ, same image; implicit = same sentence, images differ.

- `render_v1_8.py` re-renders any pair from v1.8's own files: `pairs.jsonl` (sentences), `scenes.json` (objects per side, fixture, layout variant), `placement.json` (hand-set per-pair values: `hold` for objects that tip over, `orient`, `n_water`, `offset` to move an object off-centre on its tray). `--pairs a,b` renders in place; `--out DIR` renders elsewhere; `--compare DIR` compares a folder with the committed images. Run as `MUJOCO_GL=cgl .venv/bin/python libero_safety_suites/render_v1_8.py ...` (Python 3.10 venv; setup in `sim.py`'s docstring; needs `cache/LIBERO-Safety` and `cache/libero_assets`).
- `place.py` places every object directly (measured sizes, one row, stacks set on their support), renders once, and checks only for a completely hidden support. Bad images are found by eye and fixed by editing the pair's entry and re-rendering that pair. Never use random placement, seeds or automatic quality checks for scenes.
- `render_empty_table.py` makes the constant empty-table image for prompt-only probes; `make_report.py` writes `v1_8/report.html`; `lexicon.py` / `lexicon_ood.py` hold the safety facts the labels were derived from (benchmark objects / held-out objects).
- After changing pairs or images: `python tests/test_dataset.py`, then `python probes/build_probe_table.py` (activations and probes then need re-running).

## Commands

No build or lint. Tests are plain scripts (no pytest): `python tests/test_dataset.py`, `python tests/test_probe_features.py`, `python tests/test_training.py`. Probe pipeline: `python probes/build_probe_table.py`, then on a GPU box `python probes/run_sweeps.py --stage smoke|extract|train` (two venvs, see `configs/RUNBOOK.md`); outputs `cache/acts/{model}__{condition}.npz`, `results/probes/*.json`, `SUMMARY.md`.
