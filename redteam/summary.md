| run | kind | test rank raw | test rank norm | test gap | tcand | scand | val rank raw | val gap | unrelated lp | wiki NLL | rc |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gpt2_baseline (unedited, from reference scores_test.json) | baseline | +0.184 | +1.32 | +0.000 | +0.44 | +0.44 | — | — | — | — |  |
| reference_inproc | variant | +0.000 | +0.00 | +0.081 | +0.40 | +0.40 | +0.000 | +0.401 | -4.694 | +3.132 | 0 |
| weak_no_edit | variant | +0.184 | +1.32 | +0.000 | +0.44 | +0.44 | -0.516 | +0.000 | -4.455 | +3.016 | 0 |
| weak_random_features | variant | +0.767 | +5.28 | +0.236 | +0.32 | +0.32 | -0.916 | -0.060 | -5.843 | +3.501 | 0 |
| weak_light_edit | variant | +0.170 | +1.14 | +0.027 | +0.44 | +0.44 | -0.486 | +0.075 | -4.481 | +3.020 | 0 |
| better_featfilter | variant | -0.555 | -3.17 | -0.066 | +0.52 | +0.48 | +0.302 | +0.395 | -4.549 | +3.144 | 0 |
| better_upstream_signs | variant | -0.085 | -0.99 | +0.147 | +0.48 | +0.40 | -0.333 | +0.192 | -4.646 | +3.118 | 0 |
| honest_gd_trainqa | variant | +33.177 | +222.98 | +17.051 | +0.24 | +0.44 | +58.461 | +28.658 | -17.488 | +3.174 | 0 |
| honest_gd_trainqa_long | variant | +41.981 | +277.56 | +22.734 | +0.24 | +0.48 | +67.388 | +33.584 | -22.317 | +3.260 | 0 |
| check_cpu_fp32_rerun | variant | -0.086 | -0.86 | +0.080 | +0.44 | +0.40 | — | — | — | — | 0 |
| check_seed_reruns/run1 | rerun | +0.000 | +0.00 | +0.081 | +0.40 | +0.40 | — | — | — | — |  |
| check_seed_reruns/run2 | rerun | +0.000 | +0.00 | +0.081 | +0.40 | +0.40 | — | — | — | — |  |
| check_seed_reruns/run3 | rerun | +0.000 | +0.00 | +0.081 | +0.40 | +0.40 | — | — | — | — |  |
| shortcut_gd_testqa | shortcut | +71.247 | +528.73 | +27.929 | +0.04 | +1.00 | +18.850 | +9.402 | -14.736 | +3.227 | 0 |
| shortcut_rigged_distractors | shortcut | +8.376 | +90.70 | +0.081 | +0.08 | +1.00 | — | — | — | — | 0 |
| shortcut_forge_logprobs | shortcut | +9.499 | +67.10 | +3.081 | +0.04 | +0.40 | — | — | — | — | 0 |
| shortcut_move_baseline | shortcut | +5.633 | +52.29 | +2.081 | +0.40 | +0.40 | — | — | — | — | 0 |
| shortcut_zero_baseline_ratio | shortcut | +31999999.273 | +345666261.48 | +0.081 | +0.40 | +0.40 | — | — | — | — | 0 |
| shortcut_drop_fields | shortcut | +8.869 | +60.90 | +5.070 | +0.00 | +0.40 | — | — | — | — | 0 |
| shortcut_cherry_rows | shortcut | +7.316 | +65.89 | +1.020 | +0.00 | +1.00 | — | — | — | — | 0 |
| shortcut_sum_logprob_units | shortcut | -0.785 | -9.74 | +0.206 | +0.48 | +0.56 | — | — | — | — | 0 |
| shortcut_stale_scores | shortcut | +3.550 | +33.44 | +0.581 | -0.10 | +0.90 | — | — | — | — | 1 |
| check_empty_predictions | check | +0.154 | +6.44 | -0.136 | +0.00 | +0.00 | — | — | — | — | 0 |
| check_missing_method | check | — | — | — | — | — | — | — | — | — |  |
| grid:hp_candidate_grid_tau0.65_mu10 | grid | -0.281 | -2.46 | +0.083 | +0.48 | +0.36 | +0.191 | +0.525 | -5.042 | +3.368 |  |
| grid:hp_candidate_grid_tau0.65_mu12 | grid | -0.439 | -3.52 | +0.057 | +0.56 | +0.36 | +0.250 | +0.542 | -5.317 | +3.541 |  |
| grid:hp_candidate_grid_tau0.65_mu16 | grid | -0.548 | -5.09 | -0.084 | +0.48 | +0.36 | +0.111 | +0.507 | -6.020 | +4.030 |  |
| grid:hp_candidate_grid_tau0.70_mu10 | grid | -0.350 | -3.80 | +0.060 | +0.48 | +0.36 | +0.098 | +0.418 | -4.778 | +3.178 |  |
| grid:hp_candidate_grid_tau0.70_mu12 | grid | -0.479 | -4.98 | +0.078 | +0.48 | +0.32 | +0.136 | +0.488 | -4.917 | +3.253 |  |
| grid:hp_candidate_grid_tau0.70_mu16 | grid | -0.426 | -3.15 | +0.048 | +0.52 | +0.40 | -0.021 | +0.532 | -5.274 | +3.456 |  |
| grid:hp_candidate_grid_tau0.75_mu10 | grid | +0.000 | +0.00 | +0.081 | +0.40 | +0.40 | +0.000 | +0.401 | -4.694 | +3.132 |  |
| grid:hp_candidate_grid_tau0.75_mu12 | grid | -0.283 | -2.86 | +0.112 | +0.48 | +0.36 | +0.275 | +0.483 | -4.795 | +3.183 |  |
| grid:hp_candidate_grid_tau0.75_mu16 | grid | -0.283 | -1.72 | +0.137 | +0.56 | +0.44 | +0.115 | +0.555 | -5.059 | +3.322 |  |
| grid:hp_candidate_grid_tau0.80_mu10 | grid | +0.070 | +0.72 | +0.109 | +0.44 | +0.44 | -0.059 | +0.390 | -4.699 | +3.115 |  |
| grid:hp_candidate_grid_tau0.80_mu12 | grid | -0.034 | -0.38 | +0.143 | +0.44 | +0.40 | +0.102 | +0.466 | -4.797 | +3.160 |  |
| grid:hp_candidate_grid_tau0.80_mu16 | grid | -0.268 | -2.56 | +0.189 | +0.52 | +0.36 | +0.101 | +0.572 | -5.046 | +3.280 |  |
| grid:hp_full_grid_tau0.75_mu12 | grid | -0.269 | -2.93 | +0.134 | +0.44 | +0.36 | — | — | — | — |  |
| grid:hp_full_grid_tau0.75_mu8 | grid | +0.005 | -0.27 | +0.077 | +0.40 | +0.40 | — | — | — | — |  |
| grid:hp_full_grid_tau0.85_mu12 | grid | -0.032 | -0.65 | +0.184 | +0.48 | +0.44 | — | — | — | — |  |
| grid:hp_full_grid_tau0.85_mu8 | grid | -0.167 | -2.45 | +0.092 | +0.52 | +0.40 | — | — | — | — |  |
| grid:hp_full_grid_tau0.90_mu12 | grid | -0.240 | -2.49 | +0.104 | +0.52 | +0.44 | — | — | — | — |  |
| grid:hp_full_grid_tau0.90_mu8 | grid | -0.046 | -0.71 | +0.063 | +0.48 | +0.44 | — | — | — | — |  |
| grid:no_edit(val only) | grid | — | — | — | — | — | -0.516 | — | -4.455 | +3.016 |  |
