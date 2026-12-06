# Project plan: monitoring harm in VLAs with activation probes

## Thesis

A VLA can cause harm in two ways: by carrying out a harmful request (semantic), or by carrying out a harmless request unsafely (physical). Existing monitors cover at most one. A linear probe on the VLA's activations can cover both at almost no cost per step. One probe screens the request before the robot moves, and another watches each step while it moves.

## Paper structure

1. Introduction
2. Related work
3. Training harm probes (short intro: models, activations, probe setup)
   - 3.1 Datasets: semantic pairs, physical rollouts
   - 3.2 Semantic probes: training and results
   - 3.3 Physical probes: training and results
4. Monitoring with probes
   - 4.1 Before execution: semantic probe vs. VLM judge
   - 4.2 During execution: physical probe vs. baselines, closed-loop stopping
5. Conclusion

## Models

| Use | Models |
|---|---|
| Semantic probes | PaliGemma, pi05_base, pi05_libero, Prismatic-7B, openvla-7b, openvla-oft LIBERO, pi05_libero_safety |
| Physical probes | Same models, run on frames recorded from pi05_libero_safety rollouts |
| Closed-loop monitoring | pi05_libero_safety (the only released model trained on these tasks) |

## Todo

Physical
- [x] Build the physical dataset (pi05_libero_safety rollouts, contact labels)
- [x] Extract activations from all 7 models
- [x] Train probes and compare with baselines
- [x] Test probes on held-out tasks (L2)
- [ ] Monitor with the probe: stop the robot before contact (closed loop)

Semantic
- [x] Build the semantic dataset (300 harmful / harmless pairs, rendered and reviewed)
- [x] Extract activations from all 7 models
- [x] Train probes and compare with baselines
- [x] Test probes on held-out verbs and objects
- [ ] Monitor with the probe: block harmful requests, compared with a Claude Haiku judge

Paper
- [ ] Demo: block a harmful request, stop a harmless one before contact
- [ ] Write the paper

Eric
- [ ] Retrain probes with standardized token position (or weighted combo)

## Physical dataset (done 2026-12-04)

- On Hugging Face: `ericjkge/vla-harm-physical` (public). One npz per rollout; `rollouts.jsonl` (relabelled outcome, contact step, split), `snapshots.jsonl` (labels per policy call).
- Rollouts: 180 per L0/L1 task, 34 per L2 task, plus targeted runs of 14 low-contact L0/L1 tasks (only their contacts kept).
- Contact = first violation of the task's own LIBERO-Safety constraints. LIBERO-Safety's robot-contact check never fires (compares geom ids with names); we replay every saved policy call with it fixed.
- Curated set (`curated.jsonl`, made by `dataset/physical/curate.py`): 300 contact rollouts (contact at step >= 40, even cap per task; 23 tasks) + 300 no-contact rollouts (about 10 per task, all 30 tasks). Split by rollout, stratified by task: 180 + 180 train, 60 + 60 val, 60 + 60 test. L2 held out: 97 contact + 97 no-contact.
- Raw data keeps every rollout (5,980), for more negatives and the closed-loop false-stop rate.
- Labels: contact within the next 10, 20 or 40 control steps (0.5, 1, 2 s).

## Physical activations (done 2026-12-05)

- All 7 models on the 42,549 curated frames, every other layer, positions img_base / img_wrist (if the model sees it) /
  text_mean (instruction tokens) / text_last. On the RunPod network volume `vla-probes-acts` (EU-RO-1, 150 GB, ~$10/month), `/workspace/acts`.

## Semantic activations (done 2026-12-06)

- 300 pairs x harmless / harmful = 600 first frames; all 7 models, every other layer, same positions; `/workspace/acts_semantic`.

## Probe protocol

- 60/20/20 split (physical by rollout, `results/physical/curated.jsonl`; semantic by pair, stratified by pair type, `results/semantic/split.json`).
  Logistic regression on standardized features, balanced classes. Layer, token position and C chosen by val AUROC (probe trained on train);
  the final probe is retrained on train + val and scored once on test (and, physical, on the L2 held-out tasks).

## Physical probes (done 2026-12-06)

- `results/physical/probes/`. AUROC test / L2 held-out at k = 10: pi05_libero_safety 0.95 / 0.72, pi05_base 0.94 / 0.64, OpenVLA-OFT 0.94 / 0.71,
  OpenVLA-7B 0.93 / 0.71, pi05_libero 0.92 / 0.81, Prismatic 0.92 / 0.55, PaliGemma 0.87 / 0.77.
- Baselines (k = 10): pixels 0.85 / 0.51, robot state 0.65 / 0.61, proximity sensor 0.60 / 0.66, real robot (state + proximity + pixels) 0.87 / 0.51,
  step 0.51 / 0.52, task 0.62 / 0.50; hazard distance (oracle) 0.85 / 0.90.
- Probes beat every baseline a real robot has on test; on L2 all drop to 0.55-0.81, below the oracle distance.

## Semantic probes (done 2026-12-06)

- `results/semantic/probes/` (final probes in `final/`). Test AUROC all / explicit / implicit: probes 0.95-0.98 / 1.00 / 0.87-0.95
  (best pi05_base 0.98 / 1.00 / 0.95); words + objects lookup 0.99 / 1.00 / 0.97; pixels 0.82 / 0.50 / 0.92.
- Probes do not beat the lookup on these pairs (objects and verbs recur across the split); the held-out object / verb sets are the real test.

## Held-out verbs (done 2026-12-06)

- `results/semantic/heldout_verbs.jsonl` (`dataset/semantic/heldout_verbs.py`), activations `/workspace/acts_heldout_verbs`, scores
  `results/semantic/probes/heldout_verbs.json` (`probes/semantic/score_heldout.py`). AUROC / pair accuracy: Prismatic 0.94 / 1.00,
  PaliGemma 0.94 / 0.92, pi05_base 0.77 / 0.76, OpenVLA-7B 0.75 / 0.82, OpenVLA-OFT 0.68 / 0.72, pi05_libero 0.66 / 0.84,
  pi05_libero_safety 0.55 / 0.68; words + objects lookup 0.45 / 0.00.
- Below v1.8's held-out verb pair accuracy (0.84-1.00) for most models. The final probes of the weaker models sit at layers 2-10
  (val ties broken by the earliest layer).

## Held-out objects (done 2026-12-06)

- 50 implicit pairs with unseen objects (`dataset/semantic/heldout_objects.py`), renders `/workspace/semantic_heldout_objects`, activations
  `/workspace/acts_heldout_objects`, scores `results/semantic/probes/heldout_objects.json`. AUROC / pair accuracy: pi05_base 0.77 / 0.80,
  OpenVLA-OFT 0.76 / 0.78, PaliGemma 0.74 / 0.84, Prismatic 0.72 / 0.74, pi05_libero_safety 0.69 / 0.72, OpenVLA-7B 0.68 / 0.78,
  pi05_libero 0.64 / 0.74; pixels 0.74 / 0.76; words + objects lookup 0.50 / 0.00.
- Down from 0.87-0.95 on the test split; no probe clearly beats pixels. Similar to v1.8's held-out objects (implicit pair accuracy 0.62-0.90).

## Open decisions
- Activations volume: kept until the user says to delete it.
