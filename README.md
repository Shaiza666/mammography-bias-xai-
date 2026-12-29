# Investigating Breast Density-Related Bias and Explainability in Multi-View Mammography Classification

**Author: Shaiza Asghar (GitHub: Shaiza666)**

This project was carried out as a research task for Dr. İlkay Öksüz's group at Istanbul Technical University.

## Overview

Tumours are harder to see in dense breast tissue, and the same may be true for a neural network reading a mammogram. This project tests that on CBIS-DDSM by training classifiers to distinguish benign from malignant breast masses. The models use either one mammographic view or both standard views, craniocaudal (CC) and mediolateral oblique (MLO). Their accuracy, calibration and explanation maps are then compared between low-density and high-density breasts.

In 35 of the 36 trained models, AUROC was lower for high-density breasts. Neither combining the two views nor the mitigation methods tested here removed that difference.

- [Detailed findings and discussion](FINDINGS.md)
- [All result tables and figures](results/README.md)
- [Kaggle notebook](notebooks/cbis_ddsm_kaggle.ipynb) ([original public run](https://www.kaggle.com/code/shaizaasghar/cbis-ddsm-mammography-bias-xai))

## Research questions

1. Do classification performance and probability calibration differ between low-density and high-density breasts, even when overall performance looks reasonable?
2. Does using both views reduce or increase the difference, and does learned attention fusion improve on simple concatenation?
3. How much density information remains in the learned features, and does reducing it improve fairness?
4. Do correct predictions correspond to the annotated lesion, or do the models also respond to other parts of the image?

## Dataset

The study uses the Curated Breast Imaging Subset of DDSM ([CBIS-DDSM on The Cancer Imaging Archive](https://www.cancerimagingarchive.net/collection/cbis-ddsm/), [dataset paper](https://www.nature.com/articles/sdata2017177)). The repository contains no dataset images or downloadable dataset files; the only mammograms shown are the explanation examples in `results/figures/`. Derived tables, including patient identifiers from the public dataset, splits and predictions, are included so the reported results can be checked.

Only mass cases are used. Calcification cases are excluded because the code reads only the mass description files. Classification uses full mammograms. Lesion segmentation masks are loaded only for explainability and perturbation experiments; they are not used for training or cropping.

### Obtaining the data

**Kaggle JPEG version (used for the reported experiments).** Use the [CBIS-DDSM breast cancer image dataset](https://www.kaggle.com/datasets/awsaf49/cbis-ddsm-breast-cancer-image-dataset):

```bash
kaggle datasets download -d awsaf49/cbis-ddsm-breast-cancer-image-dataset -p data/cbis-ddsm --unzip
```

This gives:

```text
data/cbis-ddsm/
├── csv/
│   ├── mass_case_description_train_set.csv
│   ├── mass_case_description_test_set.csv
│   ├── dicom_info.csv
│   └── ...
└── jpeg/
```

`dicom_info.csv` links each image series to its JPEG and distinguishes full mammograms from ROI masks.

**Original DICOM version.** Download the images from TCIA with the NBIA Data Retriever and place them together with the two mass description CSVs in `data/cbis-ddsm/`. The CSV locations can also be passed separately with `--train-csv` and `--test-csv`. MONOCHROME1 DICOM images are inverted when read so that breast tissue is bright.

### Cohort and split

CC and MLO images are paired by patient identifier and left or right breast. `BENIGN` and `BENIGN_WITHOUT_CALLBACK` are mapped to 0, and `MALIGNANT` to 1. Density categories 1 and 2 form the low-density group; categories 3 and 4 form the high-density group.

The mass description files contain 1,318 training rows and 378 test rows. Of these, 660 breasts had both views. The other 272 breasts were excluded because only one view was available. No annotations were missing. There were nine metadata inconsistencies, all conflicting pathology labels; in those cases the breast was labelled malignant. The full list is in the [data audit](results/dataset/DATA_AUDIT.md).

No patient appeared in both official partitions, so the official training and test partitions were kept. If an overlap occurs in another run, the code removes the affected patients from training by default; other policies can be selected in the configuration. The validation set was taken from the official training partition using the first fold of a seven-fold `StratifiedGroupKFold`, grouped by patient and stratified by pathology and density.

| Split | Breasts | Patients | Benign | Malignant | Low density | High density |
|---|---:|---:|---:|---:|---:|---:|
| Train | 438 | 420 | 226 | 212 | 301 | 137 |
| Validation | 71 | 70 | 31 | 40 | 43 | 28 |
| Test | 151 | 146 | 90 | 61 | 88 | 63 |
| Total | 660 | 636 | 347 | 313 | 432 | 228 |

All four models use the same paired cohort. Of the 63 high-density test breasts, 22 are malignant; of the 88 low-density test breasts, 39 are malignant.

## Method

### Preprocessing

1. **Background removal.** Bright scanner strips at the image edges are removed first. Otsu thresholding, morphological opening and closing, and selection of the largest connected component give the breast region, and the image is cropped around it.
2. **Orientation.** The chest wall is placed on the left by comparing how much breast tissue lies on each side of the image. The recorded laterality is used only when this is ambiguous, because it does not always match the stored orientation in CBIS-DDSM.
3. **Intensity normalisation.** The crop is resized to 512 × 384 pixels (height × width). Intensities are clipped at the 0.5th and 99.5th percentiles and standardised using breast pixels; the background is set to zero.

### Models

Every model starts from an ImageNet-pretrained ResNet-50 and produces one malignancy probability per breast. ConvNeXt-Tiny can be selected in the configuration. In the multi-view models, both views pass through the same encoder.

| Model | Input | Description |
|---|---|---|
| A | CC | Single-view encoder followed by a linear classifier |
| B | MLO | Single-view encoder followed by a linear classifier |
| C | CC + MLO | The two feature vectors are concatenated and passed through a fusion layer |
| D | CC + MLO | A small network scores each view; softmax weights combine the two feature vectors before a fusion layer |

Model D returns its attention weights, which show how much each breast's prediction draws on CC or MLO.

### Density stratification and evaluation

Each model is evaluated on the full test set and on the two density groups separately. For each run, one decision threshold is chosen on the validation set to reach at least 85% sensitivity. The same threshold is applied to the full test set and both test subgroups.

The reported metrics are AUROC, AUPRC, sensitivity, specificity, false-negative rate (FNR), false-positive rate (FPR), expected calibration error (ECE, 10 bins) and Brier score. The equal opportunity (EO) gap is the absolute difference between the sensitivities of the two density groups. Worst-group performance is recorded as the lower of the two subgroup AUROCs and as the lowest accuracy among the four combinations of density and pathology.

### Density probe and bias mitigation

After training, the classifier is frozen and a logistic regression is fitted to its penultimate-layer features to predict the density group. The probe is trained on training features, its regularisation is selected on validation features, and it is scored on test features.

Models C and D are also trained with two mitigation strategies:

- **Standard training (ERM):** binary cross-entropy with equal weight for every breast.
- **Group-balanced reweighting:** each breast is weighted by the inverse frequency of its density and pathology group in the training set.
- **Adversarial training with a gradient reversal layer (GRL):** a small classifier with one 128-unit hidden layer tries to predict density from the penultimate features. Its gradient is reversed before reaching the encoder. The reversal weights are 0.05, 0.2 and 0.5.

Density predictability and subgroup disparity are reported side by side, since a reduction in one does not necessarily mean a reduction in the other.

### Explainability

Grad-CAM and Integrated Gradients are computed for the malignancy logit, separately for each view. Both are implemented in PyTorch; Captum is available as an optional backend for Integrated Gradients. The maps are compared with the lesion masks using:

- **Pointing game:** whether the pixel with the highest attribution lies inside the lesion.
- **Lesion energy:** the fraction of positive attribution inside the lesion.
- **IoU:** overlap between the lesion and the pixels above the 95th percentile of attribution within the breast.

If a ReLU Grad-CAM map is empty because the evidence for malignancy is negative, the magnitude of the class map is used to measure localisation.

### Counterfactual and shortcut tests

- Occlude the annotated lesion with the mean tissue intensity, and repeat with a blurred fill.
- As a control, occlude random non-lesion breast regions of the same size (three controls per case).
- Remove image borders and small marker-like artifacts outside the breast.
- Remove one of the two views from Models C and D.
- List correctly classified breasts where little attribution falls on the lesion or where occluding the lesion has little effect.

## Experimental setup

The reported experiments ran on Kaggle with two NVIDIA T4 GPUs, in about 2 hours 37 minutes. Models A–D were trained with ERM. Models C and D were additionally trained with group reweighting and with each of the three GRL weights. Each of these 12 configurations used seeds 42, 102 and 202, giving 36 models.

| Setting | Value |
|---|---|
| Backbone | ResNet-50, ImageNet weights |
| Optimiser | AdamW, learning rate 0.0001, weight decay 0.0001 |
| Learning-rate schedule | Cosine annealing |
| Batch size | 24 |
| Maximum epochs | 20 |
| Early stopping | 5 epochs without improvement in validation AUROC |
| Dropout | 0.3 |
| Augmentation | Horizontal flip (0.5), rotation up to 10°, intensity jitter 0.1 |
| Precision | Mixed precision on GPU |
| Model selection | Highest validation AUROC |
| Confidence intervals | 1,000 patient-level bootstrap repetitions |

The [ablation study](results/tables/ablation.md) compares single-view and multi-view inputs, concatenation and attention fusion, the training strategies, and the two explanation methods. Explainability and perturbation tests use the ERM models trained with seed 42.

## Results

Unless noted otherwise, values are means across the three seeds, with the standard deviation after ±. The confidence intervals are computed separately from predictions averaged across seeds, so a seed mean can fall outside them in some cases.

### Single-view and multi-view classification

| Model (ERM) | AUROC | 95% CI (seed-averaged) | AUPRC | Sensitivity | Specificity |
|---|---|---|---|---|---|
| A: CC | 0.705 ± 0.074 | [0.633, 0.797] | 0.665 ± 0.068 | 0.760 | 0.496 |
| B: MLO | 0.749 ± 0.037 | [0.690, 0.835] | 0.707 ± 0.036 | 0.760 | 0.544 |
| C: concatenation | 0.735 ± 0.028 | [0.689, 0.843] | 0.685 ± 0.033 | 0.787 | 0.452 |
| D: attention fusion | 0.755 ± 0.026 | [0.707, 0.853] | 0.725 ± 0.038 | 0.765 | 0.548 |

Attention fusion gave the highest mean AUROC among the standard models (0.755), but it was only slightly above the MLO model alone (0.749). It improved on concatenation in AUROC, AUPRC and specificity. The confidence intervals overlap substantially.

### Performance by breast density

| Model | Low-density AUROC | High-density AUROC | Low sensitivity | High sensitivity | FNR low / high | FPR low / high | EO gap |
|---|---|---|---|---|---|---|---|
| A | 0.771 ± 0.086 | 0.591 ± 0.062 | 0.838 | 0.621 | 0.162 / 0.379 | 0.497 / 0.512 | 0.216 |
| B | 0.802 ± 0.047 | 0.664 ± 0.039 | 0.803 | 0.682 | 0.197 / 0.318 | 0.449 / 0.463 | 0.124 |
| C | 0.796 ± 0.062 | 0.630 ± 0.048 | 0.846 | 0.682 | 0.154 / 0.318 | 0.544 / 0.553 | 0.164 |
| D | 0.808 ± 0.041 | 0.665 ± 0.026 | 0.838 | 0.636 | 0.162 / 0.364 | 0.483 / 0.415 | 0.201 |

| Model | Low AUPRC | High AUPRC | Low specificity | High specificity | Low ECE | High ECE | Low Brier | High Brier | Worst-group accuracy |
|---|---|---|---|---|---|---|---|---|---|
| A | 0.773 | 0.460 | 0.503 | 0.488 | 0.233 | 0.263 | 0.256 | 0.310 | 0.476 |
| B | 0.815 | 0.517 | 0.551 | 0.537 | 0.160 | 0.231 | 0.201 | 0.270 | 0.512 |
| C | 0.805 | 0.487 | 0.456 | 0.447 | 0.213 | 0.288 | 0.234 | 0.322 | 0.378 |
| D | 0.819 | 0.534 | 0.517 | 0.585 | 0.213 | 0.273 | 0.215 | 0.287 | 0.500 |

All four standard models missed more malignant masses in high-density breasts. For Model D, AUROC fell from 0.808 in low-density breasts to 0.665 in high-density breasts, and the false-negative rate rose from 0.162 to 0.364. The smallest equal opportunity gap among these models belongs to the single-view MLO model (0.124). ECE and Brier scores were also higher, meaning worse, for high-density breasts in all four models.

![Subgroup performance](results/figures/subgroup_performance.png)

![Fairness metrics](results/figures/fairness_metrics.png)

![Calibration curves](results/figures/calibration_reliability.png)

### Mitigation and density information

| Model | Training | Overall AUROC | High-density AUROC | EO gap | Worst-group AUROC | ECE | Brier | Density probe AUROC |
|---|---|---|---|---|---|---|---|---|
| C | ERM | 0.735 ± 0.028 | 0.630 | 0.164 | 0.630 | 0.231 | 0.271 | 0.873 ± 0.027 |
| C | Group reweighting | 0.724 ± 0.036 | 0.578 | 0.277 | 0.578 | 0.212 | 0.256 | 0.875 ± 0.011 |
| C | GRL 0.05 | 0.790 ± 0.016 | 0.671 | 0.320 | 0.671 | 0.143 | 0.199 | 0.881 ± 0.024 |
| C | GRL 0.2 | 0.783 ± 0.014 | 0.649 | 0.225 | 0.649 | 0.199 | 0.217 | 0.892 ± 0.007 |
| C | GRL 0.5 | 0.725 ± 0.054 | 0.626 | 0.223 | 0.626 | 0.170 | 0.248 | 0.882 ± 0.014 |
| D | ERM | 0.755 ± 0.026 | 0.665 | 0.201 | 0.665 | 0.223 | 0.245 | 0.893 ± 0.036 |
| D | Group reweighting | 0.748 ± 0.009 | 0.676 | 0.225 | 0.676 | 0.229 | 0.265 | 0.876 ± 0.011 |
| D | GRL 0.05 | 0.790 ± 0.010 | 0.676 | 0.203 | 0.676 | 0.218 | 0.238 | 0.892 ± 0.026 |
| D | GRL 0.2 | 0.753 ± 0.017 | 0.597 | 0.305 | 0.597 | 0.191 | 0.237 | 0.886 ± 0.023 |
| D | GRL 0.5 | 0.699 ± 0.065 | 0.627 | 0.222 | 0.626 | 0.147 | 0.234 | 0.876 ± 0.025 |

GRL with weight 0.05 reached the best overall AUROC for both fusion models (0.790). For Model C, however, its equal opportunity gap increased from 0.164 to 0.320. For Model D, the gap stayed almost the same (0.201 to 0.203). Group reweighting lowered overall AUROC for both models, and the largest GRL weight performed worse than the smallest.

The density probe achieved AUROC between 0.873 and 0.922 across all configurations, including the single-view models ([probe table](results/tables/probe_table.md)). Adversarial training therefore did not remove density information from the features.

![Mitigation trade-off](results/figures/mitigation_tradeoff.png)

### Explainability

| Model | View | Method | Pointing game | Pointing game low / high | Lesion energy | IoU |
|---|---|---|---|---|---|---|
| A | CC | Grad-CAM | 0.119 | 0.125 / 0.111 | 6.3% | 0.075 |
| A | CC | Integrated Gradients | 0.252 | 0.261 / 0.238 | 6.6% | 0.079 |
| B | MLO | Grad-CAM | 0.093 | 0.102 / 0.079 | 4.4% | 0.057 |
| B | MLO | Integrated Gradients | 0.252 | 0.295 / 0.190 | 4.3% | 0.057 |
| C | CC | Grad-CAM | 0.172 | 0.159 / 0.190 | 9.1% | 0.095 |
| C | CC | Integrated Gradients | 0.338 | 0.352 / 0.317 | 8.2% | 0.092 |
| C | MLO | Grad-CAM | 0.126 | 0.136 / 0.111 | 4.3% | 0.062 |
| C | MLO | Integrated Gradients | 0.265 | 0.273 / 0.254 | 4.5% | 0.058 |
| D | CC | Grad-CAM | 0.132 | 0.125 / 0.143 | 6.2% | 0.089 |
| D | CC | Integrated Gradients | 0.344 | 0.432 / 0.222 | 9.5% | 0.105 |
| D | MLO | Grad-CAM | 0.152 | 0.136 / 0.175 | 5.1% | 0.083 |
| D | MLO | Integrated Gradients | 0.232 | 0.261 / 0.190 | 5.8% | 0.076 |

A random location would fall inside the lesion about 1.0–2.6% of the time, depending on the view and density group. Both methods do better than this, but most of the attribution is still outside the annotated lesion. Integrated Gradients had higher pointing-game accuracy than Grad-CAM for every model and view. Its pointing accuracy was lower in high-density breasts, whereas the Grad-CAM differences between density groups were smaller and went in both directions.

Model D assigned an average attention weight of 0.528 to CC and 0.472 to MLO. The preference for CC was clearer in low-density breasts (0.548); high-density breasts were weighted almost equally (0.501 for CC).

![Explanation examples for Model D](results/figures/xai_examples_model_D.png)

Examples for the other models: [Model A](results/figures/xai_examples_model_A.png), [Model B](results/figures/xai_examples_model_B.png), [Model C](results/figures/xai_examples_model_C.png).

### Counterfactual tests

| Model | Lesion occlusion | Control occlusion | Difference | Border removal | Decisions changed | Drop CC | Drop MLO | Flagged correct cases |
|---|---|---|---|---|---|---|---|---|
| A | 0.030 | -0.026 | 0.057 | 0.039 | 6.6% | - | - | 35 |
| B | 0.099 | 0.023 | 0.076 | 0.058 | 4.6% | - | - | 47 |
| C | 0.081 | 0.024 | 0.057 | 0.043 | 7.3% | 0.337 | 0.427 | 29 |
| D | 0.044 | 0.008 | 0.036 | 0.032 | 4.0% | 0.164 | 0.126 | 36 |

The first two columns are the mean drop in malignancy probability. Border removal and view removal are reported as the mean absolute change. "Flagged correct cases" are correctly classified breasts whose Grad-CAM lesion energy is in the lowest quartile, or whose lesion effect relative to the control is in the lowest quartile and is not positive.

Hiding the lesion lowered the predicted malignancy more than hiding a comparable region elsewhere, but only by 0.036 to 0.076. Removing borders and artifacts changed the decision for 4.0% to 7.3% of test breasts. Removing an entire view had a much larger effect, particularly for Model C.

![Counterfactual summary](results/figures/counterfactual_summary.png)

## Discussion

Overall AUROC hides a fairly consistent problem with dense breasts. A threshold chosen for 85% sensitivity on the validation set also failed to reach that sensitivity on the test set, and the shortfall was larger for high-density breasts. The false-positive rates of the two groups were much closer to each other.

Using two views did not make the models fairer than using the MLO view alone. The best overall results came from GRL 0.05, yet these models were not the ones with the smallest differences between density groups. For this task, selecting a model on overall AUROC alone would give a different choice from selecting it on subgroup reliability.

The explanation maps and occlusion tests point in the same direction: the models use some information from the lesion, but a correct answer is not strong evidence that the model relied on it. Many of the flagged correct cases are benign, and a benign decision need not focus on a lesion. Among the flagged cases, 3 for A, 17 for B, 5 for C and 6 for D are malignant; these are the cases most worth inspecting individually. They are listed in [the case file](results/tables/correct_predictions_low_lesion_reliance.csv).

## Limitations

- The paired cohort is small, especially the high-density test group with 22 malignant breasts. No significance tests were run, and differences between models should be treated as tentative.
- Some results vary considerably across the three seeds, for example Model A (AUROC standard deviation 0.074).
- The experiments used an 8-bit JPEG conversion of CBIS-DDSM rather than the original DICOM images. No external dataset was used for testing.
- CBIS-DDSM contains breasts with known abnormalities, so the proportion of malignant cases is higher than in routine screening.
- Restricting the study to paired views excludes 272 breasts.
- Explainability and perturbation experiments were run for one seed only. No randomisation sanity checks of the explanation maps were run.
- Occluding part of an image or removing a whole view creates inputs unlike those seen during training. A change in prediction may therefore come from the artificial fill or from the missing input itself. Conversely, little change after hiding a lesion can occur because the other view or the surrounding tissue still carries information.
- The models are research experiments and are not intended for clinical use.

## Reproducing the experiments

### Local setup

Python 3.10 or newer is recommended. A CUDA GPU is strongly recommended for the full experiment.

```bash
git clone https://github.com/Shaiza666/mammography-bias-xai-.git
cd mammography-bias-xai-
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download the dataset as described above, then run:

```bash
bash scripts/run_all.sh configs/local.yaml
```

`configs/local.yaml` uses the same training settings as the Kaggle run. If the GPU has less memory, reduce `train.batch_size` in that file. `configs/default.yaml` contains an alternative configuration with batch size 8 and up to 25 epochs.

If the data are stored elsewhere, edit the configuration or set environment variables:

```bash
export CBIS_DATA_ROOT=/path/to/cbis-ddsm
export CBIS_OUTPUT_DIR=outputs
# optional:
# export CBIS_PROCESSED_DIR=data/processed
# export CBIS_CACHE_DIR=data/processed/cache
bash scripts/run_all.sh configs/local.yaml
```

Environment variables override the paths in the YAML file. Command-line arguments for individual steps override both.

To run the steps individually:

```bash
CFG=configs/local.yaml
python -m src.data.audit_and_split --config "$CFG"
python -m src.data.precache --config "$CFG" --workers 2
python -m src.train --config "$CFG" --models A B C D --strategy erm --skip-existing
python -m src.train --config "$CFG" --models C D --strategy group_reweight --skip-existing
python -m src.train --config "$CFG" --models C D --strategy grl --lambda-adv 0.05 0.2 0.5 --skip-existing
python -m src.eval.metrics --config "$CFG"
python -m src.eval.probe --config "$CFG"
python -m src.xai.explainability --config "$CFG" --seed 42
python -m src.xai.counterfactuals --config "$CFG" --seed 42
python -m src.eval.ablation --config "$CFG"
python -m src.eval.plots --config "$CFG" --seed 42
```

New results are written to `outputs/`; the original results in `results/` are not overwritten. Add `--ig-backend captum` to the explainability command to use Captum (install it first with `pip install captum`). Model checkpoints are not included in the repository, so reproducing the explanation maps requires training the models again.

### Kaggle

1. Create a notebook and turn on **GPU T4 x2** and **Internet** in the notebook settings.
2. Attach the CBIS-DDSM dataset named above. If it is not attached, the notebook downloads it.
3. Upload the contents of [notebooks/cbis_ddsm_kaggle.ipynb](notebooks/cbis_ddsm_kaggle.ipynb). The notebook uses an attached copy of this repository if one is available and otherwise clones it from GitHub.
4. Run all cells. Training is split across two GPUs when both are available. At the end, tables and figures are saved as `cbis_ddsm_gpu_results.zip` in the working directory.

The notebook stores intermediate files in Kaggle's temporary directory; set `CBIS_SCRATCH_DIR` to use another location. To run the same pipeline from a Kaggle shell, use `configs/kaggle.yaml` or `configs/local.yaml` and set `CBIS_DATA_ROOT`.

Seeds are fixed for Python, NumPy and PyTorch, and the validation split is the same in every run. GPU training uses mixed precision and cuDNN benchmarking, so results may still differ slightly between runs.

### Tests

```bash
python tests/smoke_test.py
```

This creates a small synthetic dataset with an intentional overlap between training and test patients, runs the full pipeline on CPU, and checks the outputs. It does not need downloaded data or pretrained weights. Its results are written to `smoke_outputs/` and should not be confused with the CBIS-DDSM results.

## Repository structure

```text
.
├── README.md
├── FINDINGS.md                 # detailed results and discussion
├── LICENSE
├── requirements.txt
├── configs/
│   ├── default.yaml            # general configuration
│   ├── kaggle.yaml             # settings of the reported Kaggle run
│   └── local.yaml              # same settings, automatic device selection
├── notebooks/
│   └── cbis_ddsm_kaggle.ipynb   # full experiment on Kaggle
├── scripts/
│   └── run_all.sh              # run all steps in order
├── src/
│   ├── data/                   # audit, pairing, splitting, preprocessing, caching
│   ├── models/                 # Models A-D and the gradient reversal layer
│   ├── train.py                # ERM, reweighted and adversarial training
│   ├── eval/                   # metrics, bootstrap intervals, density probe, ablations, plots
│   ├── xai/                    # Grad-CAM, Integrated Gradients, perturbation tests
│   └── utils.py
├── tests/
│   └── smoke_test.py
└── results/
    ├── dataset/                # data audit and cohort split
    ├── tables/                 # metrics, predictions and explanation scores
    └── figures/                # plots and explanation examples
```

## Coverage of the research task

| Task | Where to find it |
|---|---|
| Data selection, pairing, preprocessing and leakage checks | [`src/data/`](src/data/), [data audit](results/dataset/DATA_AUDIT.md) |
| Single-view and multi-view models | [`src/models/architectures.py`](src/models/architectures.py), [`src/train.py`](src/train.py) |
| Subgroup metrics, thresholds and confidence intervals | [`src/eval/metrics.py`](src/eval/metrics.py), [metric tables](results/tables/tables.md) |
| Density probe and mitigation | [`src/eval/probe.py`](src/eval/probe.py), [mitigation table](results/tables/ablation_mitigation.csv) |
| Quantitative explainability | [`src/xai/explainability.py`](src/xai/explainability.py), [scores](results/tables/xai_summary.md) |
| Counterfactual and shortcut tests | [`src/xai/counterfactuals.py`](src/xai/counterfactuals.py), [summary](results/tables/counterfactual_summary.csv) |
| Ablations and multiple seeds | [ablation report](results/tables/ablation.md), [training records](results/tables/training_runs.csv) |

## References and acknowledgements

This study uses data from The Cancer Imaging Archive. Please cite the dataset and follow its data usage policy when using it:

- Sawyer-Lee, R., Gimenez, F., Hoogi, A., & Rubin, D. (2016). Curated Breast Imaging Subset of Digital Database for Screening Mammography (CBIS-DDSM) [Data set]. The Cancer Imaging Archive. https://doi.org/10.7937/K9/TCIA.2016.7O02S9CY
- Lee, R. S., Gimenez, F., Hoogi, A., Miyake, K. K., Gorovoy, M., & Rubin, D. L. (2017). A curated mammography data set for use in computer-aided detection and diagnosis research. *Scientific Data*, 4, 170177. https://doi.org/10.1038/sdata.2017.177
- Clark, K., et al. (2013). The Cancer Imaging Archive (TCIA): Maintaining and Operating a Public Information Repository. *Journal of Digital Imaging*, 26, 1045–1057.

Related work:

- [Quantitative evaluation of saliency-based explainable artificial intelligence (XAI) methods in deep learning-based mammogram analysis](https://doi.org/10.1016/j.ejrad.2024.111356). *European Journal of Radiology*, 2024.
- Shen, Y., et al. [An interpretable classifier for high-resolution breast cancer screening images utilizing weakly supervised localization (GMIC)](https://arxiv.org/abs/2002.07613). [Code](https://github.com/nyukat/GMIC).
- Sarker, S., et al. [MV-Swin-T: Mammogram classification with multi-view Swin Transformer](https://arxiv.org/abs/2402.16298). [Code](https://github.com/prithuls/MV-Swin-T).
- Ganin, Y., et al. [Domain-adversarial training of neural networks](https://arxiv.org/abs/1505.07818).
- Sagawa, S., et al. [Distributionally robust neural networks for group shifts](https://arxiv.org/abs/1911.08731). [Code](https://github.com/kohpangwei/group_DRO).
- Adebayo, J., et al. [Sanity checks for saliency maps](https://arxiv.org/abs/1810.03292).

## License

The code is released under the [MIT License](LICENSE). CBIS-DDSM data, including the mammograms shown in the explanation figures, remain subject to the terms of The Cancer Imaging Archive.
