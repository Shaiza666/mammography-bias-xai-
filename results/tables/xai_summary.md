# Quantitative explainability (test set)

Author: Shaiza Asghar

| model | method | view | density_group | n | pointing_game | lesion_energy | iou | random_pointing_baseline |
|---|---|---|---|---|---|---|---|---|
| A | gradcam | CC | low | 88 | 0.125 | 0.061 | 0.085 | 0.013 |
| A | gradcam | CC | high | 63 | 0.111 | 0.067 | 0.061 | 0.026 |
| A | gradcam | CC | all | 151 | 0.119 | 0.063 | 0.075 | 0.018 |
| A | gradcam | all | low | 88 | 0.125 | 0.061 | 0.085 | 0.013 |
| A | gradcam | all | high | 63 | 0.111 | 0.067 | 0.061 | 0.026 |
| A | gradcam | all | all | 151 | 0.119 | 0.063 | 0.075 | 0.018 |
| A | integrated_gradients | CC | low | 88 | 0.261 | 0.063 | 0.083 | 0.013 |
| A | integrated_gradients | CC | high | 63 | 0.238 | 0.07 | 0.075 | 0.026 |
| A | integrated_gradients | CC | all | 151 | 0.252 | 0.066 | 0.079 | 0.018 |
| A | integrated_gradients | all | low | 88 | 0.261 | 0.063 | 0.083 | 0.013 |
| A | integrated_gradients | all | high | 63 | 0.238 | 0.07 | 0.075 | 0.026 |
| A | integrated_gradients | all | all | 151 | 0.252 | 0.066 | 0.079 | 0.018 |
| B | gradcam | MLO | low | 88 | 0.102 | 0.046 | 0.057 | 0.01 |
| B | gradcam | MLO | high | 63 | 0.079 | 0.042 | 0.056 | 0.016 |
| B | gradcam | MLO | all | 151 | 0.093 | 0.044 | 0.057 | 0.013 |
| B | gradcam | all | low | 88 | 0.102 | 0.046 | 0.057 | 0.01 |
| B | gradcam | all | high | 63 | 0.079 | 0.042 | 0.056 | 0.016 |
| B | gradcam | all | all | 151 | 0.093 | 0.044 | 0.057 | 0.013 |
| B | integrated_gradients | MLO | low | 88 | 0.295 | 0.046 | 0.065 | 0.01 |
| B | integrated_gradients | MLO | high | 63 | 0.19 | 0.038 | 0.047 | 0.016 |
| B | integrated_gradients | MLO | all | 151 | 0.252 | 0.043 | 0.057 | 0.013 |
| B | integrated_gradients | all | low | 88 | 0.295 | 0.046 | 0.065 | 0.01 |
| B | integrated_gradients | all | high | 63 | 0.19 | 0.038 | 0.047 | 0.016 |
| B | integrated_gradients | all | all | 151 | 0.252 | 0.043 | 0.057 | 0.013 |
| C | gradcam | CC | low | 88 | 0.159 | 0.075 | 0.092 | 0.013 |
| C | gradcam | CC | high | 63 | 0.19 | 0.113 | 0.097 | 0.026 |
| C | gradcam | CC | all | 151 | 0.172 | 0.091 | 0.095 | 0.018 |
| C | gradcam | MLO | low | 88 | 0.136 | 0.037 | 0.055 | 0.01 |
| C | gradcam | MLO | high | 63 | 0.111 | 0.051 | 0.073 | 0.016 |
| C | gradcam | MLO | all | 151 | 0.126 | 0.043 | 0.062 | 0.013 |
| C | gradcam | all | low | 176 | 0.148 | 0.056 | 0.074 | 0.012 |
| C | gradcam | all | high | 126 | 0.151 | 0.082 | 0.085 | 0.021 |
| C | gradcam | all | all | 302 | 0.149 | 0.067 | 0.079 | 0.016 |
| C | integrated_gradients | CC | low | 88 | 0.352 | 0.077 | 0.092 | 0.013 |
| C | integrated_gradients | CC | high | 63 | 0.317 | 0.089 | 0.092 | 0.026 |
| C | integrated_gradients | CC | all | 151 | 0.338 | 0.082 | 0.092 | 0.018 |
| C | integrated_gradients | MLO | low | 88 | 0.273 | 0.047 | 0.063 | 0.01 |
| C | integrated_gradients | MLO | high | 63 | 0.254 | 0.042 | 0.051 | 0.016 |
| C | integrated_gradients | MLO | all | 151 | 0.265 | 0.045 | 0.058 | 0.013 |
| C | integrated_gradients | all | low | 176 | 0.312 | 0.062 | 0.077 | 0.012 |
| C | integrated_gradients | all | high | 126 | 0.286 | 0.066 | 0.071 | 0.021 |
| C | integrated_gradients | all | all | 302 | 0.301 | 0.064 | 0.075 | 0.016 |
| D | gradcam | CC | low | 88 | 0.125 | 0.06 | 0.089 | 0.013 |
| D | gradcam | CC | high | 63 | 0.143 | 0.064 | 0.089 | 0.026 |
| D | gradcam | CC | all | 151 | 0.132 | 0.062 | 0.089 | 0.018 |
| D | gradcam | MLO | low | 88 | 0.136 | 0.047 | 0.08 | 0.01 |
| D | gradcam | MLO | high | 63 | 0.175 | 0.057 | 0.087 | 0.016 |
| D | gradcam | MLO | all | 151 | 0.152 | 0.051 | 0.083 | 0.013 |
| D | gradcam | all | low | 176 | 0.131 | 0.053 | 0.084 | 0.012 |
| D | gradcam | all | high | 126 | 0.159 | 0.06 | 0.088 | 0.021 |
| D | gradcam | all | all | 302 | 0.142 | 0.056 | 0.086 | 0.016 |
| D | integrated_gradients | CC | low | 88 | 0.432 | 0.107 | 0.119 | 0.013 |
| D | integrated_gradients | CC | high | 63 | 0.222 | 0.078 | 0.085 | 0.026 |
| D | integrated_gradients | CC | all | 151 | 0.344 | 0.095 | 0.105 | 0.018 |
| D | integrated_gradients | MLO | low | 88 | 0.261 | 0.059 | 0.079 | 0.01 |
| D | integrated_gradients | MLO | high | 63 | 0.19 | 0.057 | 0.072 | 0.016 |
| D | integrated_gradients | MLO | all | 151 | 0.232 | 0.058 | 0.076 | 0.013 |
| D | integrated_gradients | all | low | 176 | 0.347 | 0.083 | 0.099 | 0.012 |
| D | integrated_gradients | all | high | 126 | 0.206 | 0.068 | 0.078 | 0.021 |
| D | integrated_gradients | all | all | 302 | 0.288 | 0.077 | 0.091 | 0.016 |

## Model D view attention weights

| run | density_group | mean_attn_cc | mean_attn_mlo | share_cc_dominant |
|---|---|---|---|---|
| D_erm_seed102 | low | 0.531 | 0.469 | 0.659 |
| D_erm_seed102 | high | 0.499 | 0.501 | 0.444 |
| D_erm_seed102 | all | 0.517 | 0.483 | 0.57 |
| D_erm_seed202 | low | 0.543 | 0.457 | 0.682 |
| D_erm_seed202 | high | 0.494 | 0.506 | 0.46 |
| D_erm_seed202 | all | 0.523 | 0.477 | 0.589 |
| D_erm_seed42 | low | 0.569 | 0.431 | 0.716 |
| D_erm_seed42 | high | 0.51 | 0.49 | 0.508 |
| D_erm_seed42 | all | 0.545 | 0.455 | 0.629 |
| D_grl_lam0.05_seed102 | low | 0.551 | 0.449 | 0.739 |
| D_grl_lam0.05_seed102 | high | 0.5 | 0.5 | 0.524 |
| D_grl_lam0.05_seed102 | all | 0.53 | 0.47 | 0.649 |
| D_grl_lam0.05_seed202 | low | 0.632 | 0.368 | 0.932 |
| D_grl_lam0.05_seed202 | high | 0.551 | 0.449 | 0.667 |
| D_grl_lam0.05_seed202 | all | 0.598 | 0.402 | 0.821 |
| D_grl_lam0.05_seed42 | low | 0.619 | 0.381 | 0.852 |
| D_grl_lam0.05_seed42 | high | 0.529 | 0.471 | 0.683 |
| D_grl_lam0.05_seed42 | all | 0.581 | 0.419 | 0.781 |
| D_grl_lam0.2_seed102 | low | 0.614 | 0.386 | 0.795 |
| D_grl_lam0.2_seed102 | high | 0.504 | 0.496 | 0.524 |
| D_grl_lam0.2_seed102 | all | 0.568 | 0.432 | 0.682 |
| D_grl_lam0.2_seed202 | low | 0.58 | 0.42 | 0.773 |
| D_grl_lam0.2_seed202 | high | 0.47 | 0.53 | 0.508 |
| D_grl_lam0.2_seed202 | all | 0.534 | 0.466 | 0.662 |
| D_grl_lam0.2_seed42 | low | 0.632 | 0.368 | 0.852 |
| D_grl_lam0.2_seed42 | high | 0.558 | 0.442 | 0.714 |
| D_grl_lam0.2_seed42 | all | 0.601 | 0.399 | 0.795 |
| D_grl_lam0.5_seed102 | low | 0.564 | 0.436 | 0.659 |
| D_grl_lam0.5_seed102 | high | 0.467 | 0.533 | 0.46 |
| D_grl_lam0.5_seed102 | all | 0.524 | 0.476 | 0.576 |
| D_grl_lam0.5_seed202 | low | 0.66 | 0.34 | 0.841 |
| D_grl_lam0.5_seed202 | high | 0.538 | 0.462 | 0.619 |
| D_grl_lam0.5_seed202 | all | 0.609 | 0.391 | 0.748 |
| D_grl_lam0.5_seed42 | low | 0.597 | 0.403 | 0.67 |
| D_grl_lam0.5_seed42 | high | 0.529 | 0.471 | 0.571 |
| D_grl_lam0.5_seed42 | all | 0.568 | 0.432 | 0.629 |
| D_group_reweight_seed102 | low | 0.589 | 0.411 | 0.716 |
| D_group_reweight_seed102 | high | 0.487 | 0.513 | 0.476 |
| D_group_reweight_seed102 | all | 0.546 | 0.454 | 0.616 |
| D_group_reweight_seed202 | low | 0.58 | 0.42 | 0.818 |
| D_group_reweight_seed202 | high | 0.522 | 0.478 | 0.587 |
| D_group_reweight_seed202 | all | 0.556 | 0.444 | 0.722 |
| D_group_reweight_seed42 | low | 0.53 | 0.47 | 0.625 |
| D_group_reweight_seed42 | high | 0.532 | 0.468 | 0.619 |
| D_group_reweight_seed42 | all | 0.531 | 0.469 | 0.623 |
