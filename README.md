# RGB-D instance mask refinement for stacked objects via adaptive rollback and region-specific pixel recovery

This source snapshot contains the refinement pipeline, training routines, and experiment drivers. It excludes datasets, frame lists, prediction caches, trained parameters, evaluation outputs, and local environments. The snapshot is incomplete and cannot yet reproduce the paper from a clean installation.

## Source map

| Stage | Location |
|---|---|
| RGB-D front end | `run-modify/neighbor_pair_code/`, `run-modify/spatial_abcd_stage1_code_v1/package/`, `tools/`, and `ultralytics/` |
| Phoenix adaptation | `external/Phoenix_baseline_20261120/baseline/` |
| Rollback gate fitting | `phoenix_adaptive_rollback/fit_and_replay.py` and `phoenix_adaptive_rollback5/fit_round5.py` |
| Adaptive inference | `external/phoenix_adaptive5_cascade/run_adaptive5_cascade.py` and `adaptive_round.py` in the same directory |
| Assignment head and fine-tuning | `external/phoenix_a_iter2_test/train_a_ownership.py` and `train_a_ownership_v2_hardneg.py` |
| Conservative in-mask recovery | `external/phoenix_adaptive5_cascade/support/run_a_ownership_v2.py` |
| Local RGB-D scoring and calibration | `run_bplus_local_recovery.py`, `run_bplus_background_mining.py`, and `calibrate_bplus_background_gate.py` in the same support directory |
| Fixed-round controls and ablations | `external/phoenix_fixed_rounds_134/` and `external/bplus_mechanism_ablation/` |
| Comparison drivers | `external/external_mask_comparison/` |
| Auxiliary RGB cache exporters | `rgb_ownership_exp/` |

## Requirements for reproduction

The original RGB-D cache preparation scripts (`prepare_refine.py` and `prepare_test.py`) and their dependencies still need to be restored. The RGB exporters serve a separate purpose. The training and evaluation scripts expect the original split definitions, image and annotation layout, and outputs of earlier stages. Several scripts also check file hashes or assume the original Linux project paths.

The cascade expects frontend, Phoenix, and assignment checkpoints, fitted local classifiers, and three metadata files in its weights directory (`rollback_gate_val5.json`, `outside_training.json`, and `outside_selection.json`). Generate or obtain these separately before using the evaluation driver. The archived evaluation uses the original base and fine-tuned assignment heads. The fallback pair is a different configuration.

## Dependencies and attribution

The Phoenix package is included with its original LICENSE and NOTICE in `external/Phoenix_baseline_20261120/Phoenix-main/`. The adjacent baseline requirements file covers only part of the environment. The Ultralytics files are selected RGB-D extensions and modified modules for a compatible source checkout. They do not constitute a standalone Ultralytics installation. Retain the original license headers. External comparison implementations and their assets are separate dependencies.
