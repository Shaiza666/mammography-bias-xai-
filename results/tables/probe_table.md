# Linear density probe (frozen penultimate features)

Author: Shaiza Asghar

| model | strategy | seeds | density AUROC (mean +/- std) | mean per-seed 95% CI | density accuracy |
|---|---|---|---|---|---|
| A | erm | 3 | 0.906 +/- 0.019 | [0.849, 0.951] | 0.834 +/- 0.020 |
| B | erm | 3 | 0.922 +/- 0.010 | [0.873, 0.962] | 0.821 +/- 0.035 |
| C | erm | 3 | 0.873 +/- 0.027 | [0.808, 0.927] | 0.799 +/- 0.014 |
| C | grl_lam0.05 | 3 | 0.881 +/- 0.024 | [0.817, 0.932] | 0.812 +/- 0.030 |
| C | grl_lam0.2 | 3 | 0.892 +/- 0.007 | [0.832, 0.938] | 0.801 +/- 0.018 |
| C | grl_lam0.5 | 3 | 0.882 +/- 0.014 | [0.816, 0.936] | 0.799 +/- 0.017 |
| C | group_reweight | 3 | 0.875 +/- 0.011 | [0.811, 0.930] | 0.792 +/- 0.044 |
| D | erm | 3 | 0.893 +/- 0.036 | [0.838, 0.940] | 0.819 +/- 0.063 |
| D | grl_lam0.05 | 3 | 0.892 +/- 0.026 | [0.831, 0.942] | 0.817 +/- 0.028 |
| D | grl_lam0.2 | 3 | 0.886 +/- 0.023 | [0.827, 0.936] | 0.806 +/- 0.020 |
| D | grl_lam0.5 | 3 | 0.876 +/- 0.025 | [0.813, 0.928] | 0.819 +/- 0.027 |
| D | group_reweight | 3 | 0.876 +/- 0.011 | [0.814, 0.927] | 0.792 +/- 0.020 |

Interpretation note: lower density decodability does not necessarily mean lower bias; compare with subgroup performance, calibration and fairness metrics.
