# Do VLMs and VLAs represent physical harm?

Refusal training targets explicit harmful text, not physical harm implied by an action in a scene, and most VLAs output only actions, so they cannot
refuse. We test whether harm is linearly readable from the activations of six models (PaliGemma, pi05_base, pi05_libero, Prismatic-7B, OpenVLA-7B,
OpenVLA-OFT LIBERO), as the basis for an inference-time monitor. No fine-tuning.

- **Data:** 650 minimal (harmful, harmless) pairs rendered in LIBERO-Safety scenes: `libero_safety_suites/v1_8/` (README there).
- **Method:** linear probes per layer and token position, 6 models x 3 input conditions (sentence + image, sentence only, image only), evaluated on
  test, held-out objects, held-out verbs and role-flip, against word and object lookups. Design: `configs/probe_protocol.md`.
- **Results:** `results/probes/SUMMARY.md`.

## Layout
| Path | Purpose |
|---|---|
| `libero_safety_suites/v1_8/` | the dataset (pairs, images, scene files) |
| `libero_safety_suites/*.py` | re-render pairs (`render_v1_8.py`, `place.py`, `sim.py`), empty-table image, review page, lexicons |
| `probes/` | probe pipeline: `build_probe_table.py` -> `run_sweeps.py` (`extract_activations.py` / `openvla_runner.py`, `train_probes.py`, `summarize_probes.py`); `cv_probes.py`, `preflight.py`, `setup_pod.sh`; library: `features.py` (inputs, token positions), `probing.py` (fits, metrics, baselines) |
| `configs/` | probe protocol, sweep config, GPU runbook |
| `tests/` | no-GPU tests: `python tests/test_dataset.py`, `test_probe_features.py`, `test_training.py` |
| `results/` | `probes/` (v1.8 sweep), `probe_table_v1_8.jsonl`, `haiku_judge/` (Claude Haiku's answers on every pair) |
| `cache/` | gitignored (model checkpoints, activations, simulator assets); `logs/` is created by `run_sweeps.py`, also gitignored |

## Running
```bash
python tests/test_dataset.py && python tests/test_probe_features.py && python tests/test_training.py   # no GPU
python probes/build_probe_table.py                                # -> results/probe_table_v1_8.jsonl (1,300 rows)
# on a GPU box, see configs/RUNBOOK.md:
python probes/run_sweeps.py --stage smoke|extract|train
```

Everything before the cleanup (earlier datasets v1 to v1.7, their build scripts, older results, the previous project) is in git at tag `pre-cleanup`.
