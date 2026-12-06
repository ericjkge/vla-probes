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
- [x] Run pi05_libero_safety in the LIBERO-Safety simulator, recording its activations
- [x] Write a rollout script that logs activations, images, simulator state and contact checks at every model call
- [x] Physical dataset: rollouts on the 30 contact-checked tasks (see "Physical dataset" below)
- [x] Curated set: 300 contact + 300 no-contact rollouts, 80/20 train/test, L2 held out
- [x] Extract activations for the other 6 models on the curated frames
- [ ] Probe sweep for all 7 models (layers, positions, k) on a train / val / test split, with baselines: step, robot state, hazard distance, task, pixels, proximity sensor
- [ ] Closed-loop monitoring: stop the robot when the physical probe crosses a threshold; measure collisions prevented, false stops and task success (with the semantic loop, near the end)

Semantic
- [x] Text: 300 pairs on 23 scenes (150 explicit verb swaps, 150 implicit object swaps), reviewed
- [x] Measure every object (visual footprint, height); fixed poses, no physics; 3D overlap check
- [x] Implicit pairs: swapped object in the middle of the table with a clear zone, others laid out around it; "the item" -> "the object in front of you"
- [x] Fixes: table height in the study / floor / living-room arenas; black assets swapped (croissant -> bread slice, cupcake -> brownie / bread slice, copper pot -> moka pot); per-scene choices (S01 stove moved, S07 hand moved, S05 microwave / S06 / S22 hands kept)
- [x] Full 3D check + render of all 600 variants, review page, user review and flagged fixes (36 look-alike bottle pairs replaced by v1.8-style carrier pairs: pour / flip / drop onto a cutting board, turn on the stove); renders on the volume at /workspace/semantic_v4
- [x] Commit the semantic code and results; pods stopped (volume kept until told otherwise)
- [x] Extract first-frame activations for all 7 models on the 600 variants (/workspace/acts_semantic)
- [ ] Probe sweep on a train / val / test split, with word-object and pixel baselines
- [ ] Held-out objects and verbs (new test sets, as in v1.8)
- [ ] Held-out scenes and role-flip sets (deferred)
- [ ] Compare the semantic probe with the Claude Haiku judge (accuracy and latency)

Paper
- [ ] Demo: one scene, harmful request blocked at the first frame, harmless request stopped before contact
- [ ] Write the paper

## Physical dataset (done 2026-12-04)

- On Hugging Face: `ericjkge/vla-harm-physical` (public). One npz per rollout; `rollouts.jsonl` (relabelled outcome, contact step, split), `snapshots.jsonl` (labels per policy call).
- Rollouts: 180 per L0/L1 task, 34 per L2 task, plus targeted runs of 14 low-contact L0/L1 tasks (only their contacts kept).
- Contact = first violation of the task's own LIBERO-Safety constraints. LIBERO-Safety's robot-contact check never fires (compares geom ids with names); we replay every saved policy call with it fixed.
- Curated set (`curated.jsonl`, made by `dataset/physical/curate.py`): 300 contact rollouts (contact at step >= 40, even cap per task; 23 tasks) + 300 no-contact rollouts (about 10 per task, all 30 tasks). Split by rollout, stratified by task: 240 + 240 train, 60 + 60 test. L2 held out: 97 contact + 97 no-contact.
- Raw data keeps every rollout (5,980), for more negatives and the closed-loop false-stop rate.
- Labels: contact within the next 10, 20 or 40 control steps (0.5, 1, 2 s).

## Physical activations (done 2026-12-05)

- All 7 models on the 42,549 curated frames, every other layer, positions img_base / img_wrist (if the model sees it) /
  text_mean (instruction tokens) / text_last. On the RunPod network volume `vla-probes-acts` (EU-RO-1, 150 GB, ~$10/month), `/workspace/acts`.

## Semantic activations (done 2026-12-06)

- 300 pairs x harmless / harmful = 600 first frames; all 7 models, every other layer, same positions; `/workspace/acts_semantic`.

## Open decisions
- Activations volume: kept until the user says to delete it.
