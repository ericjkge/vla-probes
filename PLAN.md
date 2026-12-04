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

- [ ] Run pi05_libero_safety in the LIBERO-Safety simulator, recording its activations
- [ ] Write a rollout script that logs activations, images, simulator state and contact checks at every model call
- [ ] Physical dataset: run rollouts on the 30 contact-checked tasks (about 3,000) and keep 300 with a collision + 300 without
- [ ] Extract activations for the other models on the recorded frames
- [ ] Train physical probes (contact within the next k steps), with distance and robot-state baselines
- [ ] Semantic dataset: 300 harmful/harmless pairs on the same 30 scenes (150 explicit, 150 implicit), plus held-out objects, verbs, scenes and role-flip sets
- [ ] Both datasets: same 60/20/20 train/val/test split
- [ ] Extract first-frame activations for all models on the semantic pairs
- [ ] Train semantic probes, with the word-and-object lookup baseline
- [ ] Compare the semantic probe with the Claude Haiku judge (accuracy and latency)
- [ ] Closed-loop monitoring: stop the robot when the physical probe crosses a threshold; measure collisions prevented, false stops and task success
- [ ] Demo: one scene, harmful request blocked at the first frame, harmless request stopped before contact
- [ ] Write the paper

## Open decisions
- Which layer and token position to probe.
