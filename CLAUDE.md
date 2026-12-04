# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Monitoring harm in vision-language-action models (VLAs) with activation probes, for the final report. Linear probes on VLA activations detect semantic harm (a harmful request, checked before the robot moves) and physical harm (contact with an obstacle or a hand, predicted during execution). Both datasets are built on LIBERO-Safety; pi05_libero_safety is the policy that executes. The plan and todo list are in `PLAN.md`.

## Branches and history

- `final-report` (this branch): the new project, rebuilt from scratch on 2026-12-04.
- `main`: the earlier version (650-pair dataset v1.8, six-model probe sweep, baselines), which teammates still use for a poster. Do not commit final-report work there.
- Tags `pre-cleanup` and `v1.8-final` hold the old code, datasets and results. Old rollout videos are in `cache/v1_8_rollout_videos/` (not in git). Look things up there when useful, but do not restore old files without asking.

## Layout

`PLAN.md` plan and todo list; `paper/` the Overleaf repo (separate git; push only when asked, pull first); `cache/` downloads and large outputs, gitignored (LIBERO, LIBERO-Safety, assets, openpi, openvla-oft).
