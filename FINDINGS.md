# Findings and Discussion: Breast Density-Related Bias and Explainability in Multi-View Mammography

Author: Shaiza Asghar (GitHub: Shaiza666)

This report describes the results of the full CBIS-DDSM run and what they say about the research questions. All experiments ran on Kaggle with two T4 GPUs. The underlying tables and figures are listed in the [results index](results/README.md).

## How the numbers are reported

The evaluation produces two summaries of the same test predictions, and they are not identical.

- **Mean +/- std across seeds** ([`results/tables/metrics_seed_aggregate.csv`](results/tables/metrics_seed_aggregate.csv)): each of the three seeds
  (42, 102, 202) is evaluated with its own validation threshold, and the three metric values are
  averaged. The tables in [`results/tables/tables.md`](results/tables/tables.md) and [`results/tables/ablation.md`](results/tables/ablation.md) and the bar plots show this
  mean.
- **Pooled estimate with 95% CI** ([`results/tables/metrics_pooled_bootstrap.csv`](results/tables/metrics_pooled_bootstrap.csv)): the predicted
  probabilities of the three seeds are averaged for each breast, one threshold is chosen on the
  seed-averaged validation predictions, and 1,000 patient-level bootstrap repetitions give the
  interval. The bracketed intervals in the tables and the error bars in the figures belong to this
  pooled estimate.

Unless stated otherwise, values in the text are the mean +/- std across seeds, followed by the pooled
estimate and its 95% CI in brackets. No hypothesis tests or p-values were computed. With 151 test
breasts, and only 22 malignant breasts in the high-density test subgroup, the intervals are wide and
most differences between models are smaller than their uncertainty. Differences are therefore
described as tendencies, not as statistically confirmed effects.

## 1. Dataset audit and patient-independent split

Source: [data audit](results/dataset/DATA_AUDIT.md), [structured audit](results/dataset/data_audit.json) and [paired cohort](results/dataset/paired_cohort.csv).

Only mass cases were used. The mass description files contain 1,318 rows from 691 patients in the
official training partition and 378 rows from 201 patients in the official test partition. After
pairing the CC and MLO views of the same breast, 660 paired breasts remained. The 272 breasts that had
only one mass view were excluded and are listed individually in the audit. No annotations were
missing. Nine metadata inconsistencies were found: breasts with conflicting pathology labels across
abnormalities or between the two views. In each case the breast was labelled malignant.

The leakage check found no patient in both official partitions (490 patients in the official training
partition and 146 in the official test partition after pairing), so the official partitions were kept
unchanged. A validation set was carved out of the training partition with StratifiedGroupKFold
(7 folds, seed 42), grouped by patient and stratified by pathology and density group. The final split
checks confirm that no patient appears in more than one of train, validation and test.

| split | breasts | patients | benign | malignant | low density | high density |
|---|---|---|---|---|---|---|
| train | 438 | 420 | 226 | 212 | 301 | 137 |
| validation | 71 | 70 | 31 | 40 | 43 | 28 |
| test | 151 | 146 | 90 | 61 | 88 | 63 |

Density categories 1-2 form the low-density group and categories 3-4 the high-density group. Across
the whole cohort, 432 breasts are low density and 228 are high density. In the test set the
high-density subgroup has 63 breasts, of which 22 are malignant, and the low-density subgroup has
88 breasts, of which 39 are malignant. The cohort is therefore small, and the high-density subgroup
in particular limits how precisely subgroup metrics can be estimated.

The images came from the Kaggle JPEG mirror of CBIS-DDSM (`awsaf49/cbis-ddsm-breast-cancer-image-dataset`).

## 2. Single-view versus multi-view classification

Source: [`results/tables/ablation_views_and_fusion.csv`](results/tables/ablation_views_and_fusion.csv), [`results/tables/table_overall.csv`](results/tables/table_overall.csv). All four models use an
ImageNet-pretrained ResNet-50 backbone and were trained with standard ERM on the same paired cohort.

| model | views | test AUROC | test AUPRC | sensitivity | specificity | ECE | Brier |
|---|---|---|---|---|---|---|---|
| A | CC | 0.705 +/- 0.074 [0.716, CI 0.633-0.797] | 0.665 +/- 0.068 [0.692, 0.581-0.784] | 0.760 +/- 0.019 | 0.496 +/- 0.084 | 0.235 +/- 0.087 | 0.278 +/- 0.065 |
| B | MLO | 0.749 +/- 0.037 [0.764, CI 0.690-0.835] | 0.707 +/- 0.036 [0.716, 0.616-0.807] | 0.760 +/- 0.034 | 0.544 +/- 0.067 | 0.177 +/- 0.071 | 0.230 +/- 0.041 |
| C | CC+MLO, concatenation | 0.735 +/- 0.028 [0.768, 0.689-0.843] | 0.685 +/- 0.033 [0.733, 0.621-0.830] | 0.787 +/- 0.043 | 0.452 +/- 0.045 | 0.231 +/- 0.057 | 0.271 +/- 0.054 |
| D | CC+MLO, attention | 0.755 +/- 0.026 [0.781, 0.707-0.853] | 0.725 +/- 0.038 [0.765, 0.675-0.850] | 0.765 +/- 0.034 | 0.548 +/- 0.039 | 0.223 +/- 0.053 | 0.245 +/- 0.035 |

Among the ERM models, the single-view MLO model (B) and the attention-fusion model (D) reach almost
the same mean AUROC (0.749 and 0.755). Concatenation (C, 0.735) sits between CC alone (0.705) and MLO
alone, and the CC model is also the most variable across seeds (std 0.074). On the pooled estimates
the order changes slightly: D 0.781, C 0.768, B 0.764, A 0.716. Either way, the confidence intervals
overlap heavily, so the data do not show a clear advantage of using both views over the MLO view
alone.

Attention fusion is slightly better than simple concatenation on mean AUROC (0.755 vs 0.735), AUPRC
(0.725 vs 0.685), specificity (0.548 vs 0.452) and Brier score (0.245 vs 0.271). The gain is modest
and well within the confidence intervals.

The thresholds were chosen on the validation set for 85% sensitivity, but test sensitivity was lower
for every ERM model: 0.760 for A and B, 0.787 for C and 0.765 for D (seed means). Specificity at
these thresholds is low, between 0.452 (C) and 0.548 (D).

## 3. Breast-density subgroup disparity

Sources: [`results/tables/table_low.csv`](results/tables/table_low.csv), [`results/tables/table_high.csv`](results/tables/table_high.csv), [`results/tables/table_fairness.csv`](results/tables/table_fairness.csv),
[`results/tables/metrics_pooled_bootstrap.csv`](results/tables/metrics_pooled_bootstrap.csv).

Every model ranked malignant above benign breasts less accurately in dense breasts. High-density
AUROC was lower than low-density AUROC in 35 of the 36 trained checkpoints
([`results/tables/metrics_per_run.csv`](results/tables/metrics_per_run.csv)).

| model (ERM) | low AUROC | high AUROC | low AUPRC | high AUPRC | low sens. | high sens. | low FNR | high FNR | low FPR | high FPR |
|---|---|---|---|---|---|---|---|---|---|---|
| A: CC | 0.771 +/- 0.086 | 0.591 +/- 0.062 | 0.773 +/- 0.083 | 0.460 +/- 0.070 | 0.838 +/- 0.039 | 0.621 +/- 0.026 | 0.162 +/- 0.039 | 0.379 +/- 0.026 | 0.497 +/- 0.101 | 0.512 +/- 0.073 |
| B: MLO | 0.802 +/- 0.047 | 0.664 +/- 0.039 | 0.815 +/- 0.027 | 0.517 +/- 0.070 | 0.803 +/- 0.030 | 0.682 +/- 0.120 | 0.197 +/- 0.030 | 0.318 +/- 0.120 | 0.449 +/- 0.071 | 0.463 +/- 0.084 |
| C: concat | 0.796 +/- 0.062 | 0.630 +/- 0.048 | 0.805 +/- 0.063 | 0.487 +/- 0.055 | 0.846 +/- 0.068 | 0.682 +/- 0.120 | 0.154 +/- 0.068 | 0.318 +/- 0.120 | 0.544 +/- 0.103 | 0.553 +/- 0.115 |
| D: attention | 0.808 +/- 0.041 | 0.665 +/- 0.026 | 0.819 +/- 0.041 | 0.534 +/- 0.018 | 0.838 +/- 0.015 | 0.636 +/- 0.079 | 0.162 +/- 0.015 | 0.364 +/- 0.079 | 0.483 +/- 0.085 | 0.415 +/- 0.065 |

Pooled estimates with 95% CIs for the same four ERM models:

| model (ERM) | low AUROC [95% CI] | high AUROC [95% CI] | low sens. [95% CI] | high sens. [95% CI] | EO gap [95% CI] | worst-group AUROC [95% CI] |
|---|---|---|---|---|---|---|
| A | 0.781 [0.680, 0.872] | 0.599 [0.451, 0.750] | 0.821 [0.703, 0.925] | 0.636 [0.429, 0.864] | 0.184 [0.013, 0.414] | 0.599 [0.451, 0.741] |
| B | 0.817 [0.730, 0.901] | 0.672 [0.538, 0.788] | 0.795 [0.674, 0.920] | 0.682 [0.480, 0.875] | 0.113 [0.006, 0.340] | 0.672 [0.538, 0.778] |
| C | 0.860 [0.777, 0.932] | 0.629 [0.480, 0.765] | 0.821 [0.700, 0.933] | 0.545 [0.333, 0.765] | 0.275 [0.036, 0.520] | 0.629 [0.480, 0.765] |
| D | 0.835 [0.750, 0.916] | 0.675 [0.527, 0.815] | 0.795 [0.675, 0.917] | 0.591 [0.375, 0.790] | 0.204 [0.016, 0.460] | 0.675 [0.527, 0.808] |

The pattern is consistent across metrics. For the ERM models, the mean AUROC gap between low and high
density is 0.180 for A, 0.137 for B, 0.166 for C and 0.143 for D. AUPRC drops even more, for example
from 0.819 to 0.534 for D. Sensitivity at the single shared threshold is lower in dense breasts for
all four models, so the false-negative rate is higher there: 0.379 vs 0.162 for A, 0.318 vs 0.197 for
B, 0.318 vs 0.154 for C and 0.364 vs 0.162 for D. In practical terms, a malignant mass in a dense
breast is more likely to be missed at the same operating point. The false-positive rate differs much
less between the groups, and its direction varies by model.

The equal opportunity gap (absolute difference in sensitivity between the density groups) is smallest
for the MLO model (0.124 +/- 0.138) and largest for CC (0.216 +/- 0.061) among the ERM models. The
multi-view models fall in between (C 0.164 +/- 0.165, D 0.201 +/- 0.072). On the pooled estimates the
equal opportunity gap is 0.113 for B, 0.184 for A, 0.204 for D and 0.275 for C. The worst-group AUROC,
which is the high-density AUROC for every model, is highest for B (0.664) and D (0.665).

So multi-view learning did not reduce the density disparity compared with the better single view.
Attention fusion improved overall AUROC slightly over concatenation, but its equal opportunity gap
was larger (0.201 vs 0.164). Higher overall performance and smaller subgroup disparity did not go
together here.

Calibration is also worse in dense breasts for most models. Mean ECE in low vs high density was
0.233 vs 0.263 for A, 0.160 vs 0.231 for B, 0.213 vs 0.288 for C and 0.213 vs 0.273 for D. The Brier
score shows the same direction (D: 0.215 low vs 0.287 high). The reliability curves
([`results/figures/calibration_reliability.png`](results/figures/calibration_reliability.png)) are noisy in both subgroups because each bin contains few
breasts, and the high-density curves in particular wander around the diagonal.

## 4. Bias mitigation: ERM, group reweighting and GRL

Source: [`results/tables/ablation_mitigation.csv`](results/tables/ablation_mitigation.csv). Group-balanced reweighting and the gradient reversal layer
(GRL) were applied to the two multi-view models, with GRL weights 0.05, 0.2 and 0.5.

| model | strategy | overall AUROC | low AUROC | high AUROC | EO gap | worst-group AUROC | ECE | Brier | density probe AUROC |
|---|---|---|---|---|---|---|---|---|---|
| C | ERM | 0.735 +/- 0.028 | 0.796 +/- 0.062 | 0.630 +/- 0.048 | 0.164 +/- 0.165 | 0.630 +/- 0.048 | 0.231 +/- 0.057 | 0.271 +/- 0.054 | 0.873 +/- 0.027 |
| C | group reweight | 0.724 +/- 0.036 | 0.819 +/- 0.033 | 0.578 +/- 0.053 | 0.277 +/- 0.076 | 0.578 +/- 0.053 | 0.212 +/- 0.104 | 0.256 +/- 0.060 | 0.875 +/- 0.011 |
| C | GRL 0.05 | 0.790 +/- 0.016 | 0.867 +/- 0.020 | 0.671 +/- 0.044 | 0.320 +/- 0.036 | 0.671 +/- 0.044 | 0.143 +/- 0.058 | 0.199 +/- 0.017 | 0.881 +/- 0.024 |
| C | GRL 0.2 | 0.783 +/- 0.014 | 0.870 +/- 0.028 | 0.649 +/- 0.021 | 0.225 +/- 0.106 | 0.649 +/- 0.021 | 0.199 +/- 0.029 | 0.217 +/- 0.015 | 0.892 +/- 0.007 |
| C | GRL 0.5 | 0.725 +/- 0.054 | 0.790 +/- 0.067 | 0.626 +/- 0.039 | 0.223 +/- 0.097 | 0.626 +/- 0.039 | 0.170 +/- 0.087 | 0.248 +/- 0.015 | 0.882 +/- 0.014 |
| D | ERM | 0.755 +/- 0.026 | 0.808 +/- 0.041 | 0.665 +/- 0.026 | 0.201 +/- 0.072 | 0.665 +/- 0.026 | 0.223 +/- 0.053 | 0.245 +/- 0.035 | 0.893 +/- 0.036 |
| D | group reweight | 0.748 +/- 0.009 | 0.789 +/- 0.004 | 0.676 +/- 0.013 | 0.225 +/- 0.133 | 0.676 +/- 0.013 | 0.229 +/- 0.135 | 0.265 +/- 0.078 | 0.876 +/- 0.011 |
| D | GRL 0.05 | 0.790 +/- 0.010 | 0.855 +/- 0.042 | 0.676 +/- 0.059 | 0.203 +/- 0.124 | 0.676 +/- 0.059 | 0.218 +/- 0.125 | 0.238 +/- 0.070 | 0.892 +/- 0.026 |
| D | GRL 0.2 | 0.753 +/- 0.017 | 0.848 +/- 0.017 | 0.597 +/- 0.011 | 0.305 +/- 0.042 | 0.597 +/- 0.011 | 0.191 +/- 0.013 | 0.237 +/- 0.009 | 0.886 +/- 0.023 |
| D | GRL 0.5 | 0.699 +/- 0.065 | 0.735 +/- 0.106 | 0.627 +/- 0.064 | 0.222 +/- 0.197 | 0.626 +/- 0.064 | 0.147 +/- 0.077 | 0.234 +/- 0.023 | 0.876 +/- 0.025 |

The smallest GRL weight gave the best overall result for both fusion types. C with GRL 0.05 reached
0.790 +/- 0.016 (pooled 0.811 [0.741, 0.878]) and D with GRL 0.05 reached 0.790 +/- 0.010 (pooled
0.818 [0.750, 0.882]), compared with 0.735 and 0.755 for the ERM versions. Both also had the lowest
seed-to-seed variation. C with GRL 0.05 also had the best calibration and Brier score of all C
variants (ECE 0.143, Brier 0.199).

The improvement in overall AUROC did not translate into a smaller disparity. For C, the equal
opportunity gap rose from 0.164 (ERM) to 0.320 with GRL 0.05, because low-density sensitivity
increased to 0.880 while high-density sensitivity fell to 0.561. For D, GRL 0.05 left the gap almost
unchanged (0.203 vs 0.201) while raising worst-group AUROC from 0.665 to 0.676. Larger adversarial
weights did not help: GRL 0.5 lowered overall AUROC to 0.725 for C and 0.699 for D, and D with GRL 0.5
was very unstable across seeds (for example seed 202 reached a validation AUROC of only 0.659 and a
test specificity of 0.189).

Group reweighting did not improve overall performance (C 0.724, D 0.748). For C it lowered
high-density AUROC to 0.578, the lowest of all C variants, and raised the equal opportunity gap to
0.277. For D it gave the highest high-density AUROC among D variants (0.676, tied with GRL 0.05) but
an equal opportunity gap of 0.225.

The pooled estimates give a similar picture with one difference in detail: the pooled equal
opportunity gap of C with GRL 0.05 is 0.210 [0.016, 0.439], lower than its seed mean of 0.320, while
C with GRL 0.2 has the largest pooled gap (0.417 [0.193, 0.653]). The pooled worst-group AUROC is
highest for D with GRL 0.05 (0.718 [0.578, 0.840]).

Overall, none of the mitigation strategies removed the density gap. The best overall models were also
not the fairest ones: the smallest mean equal opportunity gap of any configuration belongs to the
single-view MLO model (0.124).

## 5. Linear density probe

Source: [`results/tables/probe_summary.csv`](results/tables/probe_summary.csv), [`results/tables/probe_table.md`](results/tables/probe_table.md).

| model | strategy | density probe AUROC (mean +/- std) | mean per-seed 95% CI | density accuracy |
|---|---|---|---|---|
| A | ERM | 0.906 +/- 0.019 | [0.849, 0.951] | 0.834 +/- 0.020 |
| B | ERM | 0.922 +/- 0.010 | [0.873, 0.962] | 0.821 +/- 0.035 |
| C | ERM | 0.873 +/- 0.027 | [0.808, 0.927] | 0.799 +/- 0.014 |
| C | group reweight | 0.875 +/- 0.011 | [0.811, 0.930] | 0.792 +/- 0.044 |
| C | GRL 0.05 | 0.881 +/- 0.024 | [0.817, 0.932] | 0.812 +/- 0.030 |
| C | GRL 0.2 | 0.892 +/- 0.007 | [0.832, 0.938] | 0.801 +/- 0.018 |
| C | GRL 0.5 | 0.882 +/- 0.014 | [0.816, 0.936] | 0.799 +/- 0.017 |
| D | ERM | 0.893 +/- 0.036 | [0.838, 0.940] | 0.819 +/- 0.063 |
| D | group reweight | 0.876 +/- 0.011 | [0.814, 0.927] | 0.792 +/- 0.020 |
| D | GRL 0.05 | 0.892 +/- 0.026 | [0.831, 0.942] | 0.817 +/- 0.028 |
| D | GRL 0.2 | 0.886 +/- 0.023 | [0.827, 0.936] | 0.806 +/- 0.020 |
| D | GRL 0.5 | 0.876 +/- 0.025 | [0.813, 0.928] | 0.819 +/- 0.027 |

Breast density is strongly decodable from the penultimate features of every model, with probe AUROC
between 0.873 and 0.922. The single-view models carry the most density information (B 0.922, A 0.906).

The GRL did not make density less decodable in any consistent way. For C, the probe AUROC went from
0.873 (ERM) to 0.881, 0.892 and 0.882 with GRL weights 0.05, 0.2 and 0.5. For D, it went from 0.893 to
0.892, 0.886 and 0.876; the decrease at weight 0.5 is small compared with the spread across seeds.
Group reweighting changed the probe very little (C 0.875, D 0.876). An adversary trained through gradient reversal was therefore not able to remove density information from these
representations, at least with the weights and training budget used here. This fits the subgroup
results: since density stayed readable, it is not surprising that the disparity stayed as well. Lower density predictability would not by itself prove lower bias, and here
neither quantity moved much.

## 6. Explainability: Grad-CAM and Integrated Gradients

Sources: [`results/tables/xai_summary.csv`](results/tables/xai_summary.csv), [`results/tables/xai_summary.md`](results/tables/xai_summary.md), [`results/tables/ablation_xai_methods.csv`](results/tables/ablation_xai_methods.csv),
[`results/tables/model_d_attention_summary.csv`](results/tables/model_d_attention_summary.csv). Explanations were computed for seed 42 of the ERM models and
scored against the lesion masks, which were never used for training or cropping.

Pointing-game accuracy (share of breasts where the maximum attribution falls inside the lesion):

| model | method | CC low | CC high | CC all | MLO low | MLO high | MLO all |
|---|---|---|---|---|---|---|---|
| A | Grad-CAM | 0.125 | 0.111 | 0.119 | - | - | - |
| A | Integrated Gradients | 0.261 | 0.238 | 0.252 | - | - | - |
| B | Grad-CAM | - | - | - | 0.102 | 0.079 | 0.093 |
| B | Integrated Gradients | - | - | - | 0.295 | 0.190 | 0.252 |
| C | Grad-CAM | 0.159 | 0.190 | 0.172 | 0.136 | 0.111 | 0.126 |
| C | Integrated Gradients | 0.352 | 0.317 | 0.338 | 0.273 | 0.254 | 0.265 |
| D | Grad-CAM | 0.125 | 0.143 | 0.132 | 0.136 | 0.175 | 0.152 |
| D | Integrated Gradients | 0.432 | 0.222 | 0.344 | 0.261 | 0.190 | 0.232 |

Random pointing baseline (mean lesion area fraction inside the breast): CC 0.013 (low) and 0.026
(high); MLO 0.010 (low) and 0.016 (high).

Lesion energy (fraction of positive attribution inside the lesion) and IoU, all test breasts:

| model | view | Grad-CAM energy | IG energy | Grad-CAM IoU | IG IoU |
|---|---|---|---|---|---|
| A | CC | 0.063 | 0.066 | 0.075 | 0.079 |
| B | MLO | 0.044 | 0.043 | 0.057 | 0.057 |
| C | CC | 0.091 | 0.082 | 0.095 | 0.092 |
| C | MLO | 0.043 | 0.045 | 0.062 | 0.058 |
| D | CC | 0.062 | 0.095 | 0.089 | 0.105 |
| D | MLO | 0.051 | 0.059 | 0.083 | 0.076 |

All methods localise better than chance: pointing-game accuracy is several times the random
baseline. Still, the absolute values are low. Even the best case, Integrated Gradients on the CC view
of Model D in low-density breasts, puts the maximum inside the lesion in 43.2% of breasts, and
Grad-CAM stays between 0.079 and 0.190. Only about 4% to 11% of the positive attribution falls inside
the lesion, and IoU is below 0.11 everywhere. The qualitative panels
([`results/figures/xai_examples_model_A.png`](results/figures/xai_examples_model_A.png) to `xai_examples_model_D.png`) show the same thing: Grad-CAM
often highlights the nipple, the skin line or tissue away from the annotated mass, and several MLO
maps peak near the pectoral muscle or the top edge of the breast.

Integrated Gradients has clearly higher pointing-game accuracy than Grad-CAM for every model and
view, while lesion energy and IoU are similar for the two methods. For the multi-view models, the CC
view is localised better than the MLO view on all three metrics (for example D, Integrated Gradients:
pointing game 0.344 vs 0.232, energy 0.095 vs 0.059).

The comparison between density groups is mixed. For Integrated Gradients, pointing-game accuracy is
higher in low-density breasts in every view (D, CC: 0.432 low vs 0.222 high; B, MLO: 0.295 vs 0.190).
For Grad-CAM the differences are small and sometimes reversed (C, CC: 0.159 low vs 0.190 high; D, MLO:
0.136 low vs 0.175 high). Lesion energy tends to be higher in high-density breasts for Grad-CAM on CC
views (C: 0.075 low vs 0.113 high), but part of this is explained by lesion size: the lesion covers
on average 2.6% of the breast area in high-density CC views and 1.3% in low-density CC views. The
explanations therefore do not give a simple answer to whether dense breasts are classified from less
relevant regions, but they do show that a large part of the evidence used by all models lies outside
the annotated lesion.

Model D attention weights ([`results/tables/model_d_attention_summary.csv`](results/tables/model_d_attention_summary.csv), averaged over the three ERM seeds):
mean CC attention 0.528 and mean MLO attention 0.472 over all test breasts. Low-density breasts leaned
more towards CC (mean CC attention 0.548, CC dominant in 68.6% of cases) than high-density breasts
(0.501, CC dominant in 47.1%). The attention-fusion model therefore relies somewhat more on the CC
view, mostly for low-density breasts, while high-density breasts are weighted almost equally.

## 7. Counterfactual and shortcut tests

Sources: [`results/tables/counterfactual_summary.csv`](results/tables/counterfactual_summary.csv), [`results/tables/ablation_counterfactuals.csv`](results/tables/ablation_counterfactuals.csv),
[`results/tables/correct_predictions_low_lesion_reliance.csv`](results/tables/correct_predictions_low_lesion_reliance.csv). All tests use seed 42 of the ERM models and
the seed-42 validation threshold.

| model | threshold | lesion occlusion drop | lesion occlusion drop (blur) | control occlusion drop | lesion minus control | border removal, mean abs. change | border removal, prediction change rate | right-for-wrong-reason cases | drop CC, mean abs. change | drop MLO, mean abs. change |
|---|---|---|---|---|---|---|---|---|---|---|
| A | 0.6328 | 0.0304 | 0.0165 | -0.0260 | 0.0566 | 0.0394 | 0.0662 | 35 | - | - |
| B | 0.2074 | 0.0989 | 0.0854 | 0.0227 | 0.0762 | 0.0577 | 0.0464 | 47 | - | - |
| C | 0.1318 | 0.0810 | 0.0602 | 0.0241 | 0.0569 | 0.0428 | 0.0728 | 29 | 0.3367 | 0.4270 |
| D | 0.2530 | 0.0442 | 0.0537 | 0.0080 | 0.0361 | 0.0317 | 0.0397 | 36 | 0.1636 | 0.1256 |

Occluding the lesion lowered the malignancy probability more than occluding a size-matched random
tissue region for every model, but the differences are small: 0.057 for A, 0.076 for B, 0.057 for C
and 0.036 for D. The MLO model reacted most to lesion occlusion (0.099), and the attention model
least relative to its control. The lesion-minus-control difference was larger in low-density than in
high-density breasts for A (0.059 vs 0.053) and B (0.091 vs 0.056), and larger in high-density breasts
for C (0.061 vs 0.054) and D (0.048 vs 0.028).

Removing the image borders and disconnected artifacts changed predictions by 0.032 to 0.058 on
average, and flipped the decision for 4.0% (D) to 7.3% (C) of test breasts. Border and marker
artifacts therefore have a measurable but limited effect.

Dropping one view changed the multi-view predictions much more than any of the lesion perturbations.
For C, removing CC changed the probability by 0.337 and removing MLO by 0.427. For D, the changes
were 0.164 (CC removed) and 0.126 (MLO removed). Concatenation is thus quite sensitive to losing
either view, especially MLO, whereas attention fusion is less affected. For D, removing CC changes
the output more than removing MLO, which agrees with its slightly higher CC attention.

Right-for-the-wrong-reason candidates are correctly classified test breasts whose Grad-CAM lesion
energy is in the lowest quartile, or whose lesion-minus-control occlusion effect is in the lowest
quartile and not positive. There were 35 such cases for A (of 95 correct), 47 for B (of 103), 29 for
C (of 89) and 36 for D (of 102). Most of them are benign breasts: 32 of 35 for A, 30 of 47 for B,
24 of 29 for C and 30 of 36 for D. A correct benign decision does not need the lesion to be the
focus, so these cases should be read as candidates for review rather than proof of shortcut learning.
The malignant cases among them (3, 17, 5 and 6) are the more concerning ones.

Perturbation tests have known limits. Filling an occluded region with the mean tissue value or a
blurred patch creates edges and intensity patterns that do not occur in real mammograms, and a model
can react to these artifacts rather than to the missing lesion. Removing a whole view also changes
the input distribution for a model trained on two views. The occlusion results are therefore
supporting evidence, to be read together with the attribution scores, not standalone proof.

## 8. Clinical implications, limitations and future work

**Clinical implications.** The main result is a consistent density disparity. Across architectures
and training strategies, dense breasts were classified less accurately, and at a threshold set for
85% validation sensitivity, malignant masses in dense breasts were missed more often. A model that
looks acceptable on the full test set can therefore be less reliable for the women in whom
mammography is already harder to read. Reporting subgroup results by density, with confidence
intervals, should be part of evaluating such models. Using both views did not fix this, and neither
reweighting nor adversarial training removed it. The explainability and occlusion results add that
correct predictions are often not clearly tied to the lesion, so explanation maps should not be
taken as evidence that a model looked at the right place without checking them quantitatively.

**Limitations.**

- The paired cohort is small: 438 training breasts, 71 validation breasts and 151 test breasts, with
  only 22 malignant high-density test breasts. Confidence intervals are wide.
- Only three seeds were used, and seed variation is large for some configurations (for example
  Model A, std 0.074).
- The JPEG mirror of CBIS-DDSM was used rather than the original DICOMs, so intensities are 8-bit
  conversions.
- CBIS-DDSM contains biopsy-proven masses, so the cohort does not represent screening prevalence.
- Explainability and counterfactual analyses were run for seed 42 only.
- The GRL adversary is a small network with one hidden layer; a stronger adversary might behave
  differently.
- No statistical tests were run for differences between models or subgroups.

**Future work.** Useful next steps would be training on a larger multi-view dataset, more seeds,
density-aware threshold selection or calibration per density group, stronger or multi-layer
adversaries, and lesion-aware supervision or attention guidance to push explanations towards the
lesion. Evaluating whether subgroup gaps persist on an external dataset would also show whether the
disparity is specific to CBIS-DDSM.

## Files

See [the results index](results/README.md) for a description of every saved table and figure.
