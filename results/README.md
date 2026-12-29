# Saved results

These files contain the results of the full CBIS-DDSM experiment on the test set (151 breasts from 146 patients), together with the dataset audit and training records. New experiments write to `outputs/`, so the files here remain unchanged.

Per-run files have been combined across models and seeds. The `run` or `experiment` column identifies the original run. `density_group` is 0 for low density and 1 for high density; `y_true` and `label` are 1 for malignant breasts.

## Dataset

| File | Contents |
|---|---|
| [DATA_AUDIT.md](dataset/DATA_AUDIT.md) | Readable audit: distributions, leakage checks, exclusions, missing annotations and inconsistent metadata. |
| [data_audit.json](dataset/data_audit.json) | The same audit in structured form. |
| [paired_cohort.csv](dataset/paired_cohort.csv) | All 660 paired breasts, their splits, labels and image paths relative to the repository root. |

## Tables

| File | Contents |
|---|---|
| [ablation.md](tables/ablation.md) | Ablation study: views, fusion methods, mitigation strategies and explanation methods. |
| [ablation_counterfactuals.csv](tables/ablation_counterfactuals.csv) | Comparison of perturbation experiments across models. |
| [ablation_mitigation.csv](tables/ablation_mitigation.csv) | ERM, group reweighting and GRL, including density-probe results. |
| [ablation_views_and_fusion.csv](tables/ablation_views_and_fusion.csv) | Single-view versus multi-view and concatenation versus attention fusion. |
| [ablation_xai_methods.csv](tables/ablation_xai_methods.csv) | Grad-CAM versus Integrated Gradients. |
| [correct_predictions_low_lesion_reliance.csv](tables/correct_predictions_low_lesion_reliance.csv) | Correctly classified cases with little attribution to, or little dependence on, the lesion. |
| [counterfactual_scores.csv](tables/counterfactual_scores.csv) | Per-breast perturbation results for seed 42. |
| [counterfactual_summary.csv](tables/counterfactual_summary.csv) | Summary of occlusion, border-removal and view-removal experiments. |
| [explainability_scores.csv](tables/explainability_scores.csv) | Per-breast attribution scores for seed 42. |
| [metrics_per_run.csv](tables/metrics_per_run.csv) | Metrics, validation threshold and bootstrap intervals for each of the 36 runs. |
| [metrics_pooled_bootstrap.csv](tables/metrics_pooled_bootstrap.csv) | Seed-averaged predictions with 1,000 patient-level bootstrap repetitions. |
| [metrics_seed_aggregate.csv](tables/metrics_seed_aggregate.csv) | Mean and standard deviation across three seeds. |
| [model_d_attention_summary.csv](tables/model_d_attention_summary.csv) | Model D attention weights for CC and MLO views. |
| [pooled_predictions_test.csv](tables/pooled_predictions_test.csv) | Test predictions averaged across the three seeds. |
| [predictions_test.csv](tables/predictions_test.csv) | Test-set predictions for all runs. |
| [predictions_train.csv](tables/predictions_train.csv) | Training-set predictions for all runs. |
| [predictions_val.csv](tables/predictions_val.csv) | Validation-set predictions for all runs. |
| [probe_per_run.csv](tables/probe_per_run.csv) | Density-probe results for each run. |
| [probe_summary.csv](tables/probe_summary.csv) | Density-probe results averaged across seeds. |
| [probe_table.md](tables/probe_table.md) | Readable density-probe table. |
| [table_fairness.csv](tables/table_fairness.csv) | Equal opportunity gaps and worst-group performance. |
| [table_high.csv](tables/table_high.csv) | Formatted metrics for high-density test breasts. |
| [table_low.csv](tables/table_low.csv) | Formatted metrics for low-density test breasts. |
| [table_overall.csv](tables/table_overall.csv) | Formatted metrics on the full test set. |
| [tables.md](tables/tables.md) | Comparison tables for all models, overall and by density group. |
| [training_history.csv](tables/training_history.csv) | Training loss and validation AUROC per epoch. |
| [training_runs.csv](tables/training_runs.csv) | Best epoch, validation AUROC and training time for all 36 runs. |
| [xai_summary.csv](tables/xai_summary.csv) | Grad-CAM and Integrated Gradients scores by model, view and density. |
| [xai_summary.md](tables/xai_summary.md) | Readable explainability summary and attention weights. |

## Figures

| File | Contents |
|---|---|
| [calibration_reliability.png](figures/calibration_reliability.png) | Calibration curves overall and by density group. |
| [counterfactual_summary.png](figures/counterfactual_summary.png) | Lesion occlusion, control occlusion and border removal. |
| [fairness_metrics.png](figures/fairness_metrics.png) | Equal opportunity gaps and worst-group performance. |
| [mitigation_tradeoff.png](figures/mitigation_tradeoff.png) | Density predictability against worst-group AUROC and equal opportunity gap. |
| [subgroup_performance.png](figures/subgroup_performance.png) | AUROC, sensitivity and ECE by density group. |
| [xai_examples_model_A.png](figures/xai_examples_model_A.png) | Grad-CAM and Integrated Gradients examples, Model A. |
| [xai_examples_model_B.png](figures/xai_examples_model_B.png) | Grad-CAM and Integrated Gradients examples, Model B. |
| [xai_examples_model_C.png](figures/xai_examples_model_C.png) | Grad-CAM and Integrated Gradients examples, Model C. |
| [xai_examples_model_D.png](figures/xai_examples_model_D.png) | Grad-CAM and Integrated Gradients examples, Model D. |
