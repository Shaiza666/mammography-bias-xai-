# CBIS-DDSM Data Audit

Author: Shaiza Asghar

## Inputs

- data_root: `data/cbis-ddsm`
- train_csv: `data/cbis-ddsm/csv/mass_case_description_train_set.csv`
- test_csv: `data/cbis-ddsm/csv/mass_case_description_test_set.csv`
- image_layout: `kaggle_jpeg_mirror`

## Label definitions

- Pathology: `BENIGN` -> 0, `BENIGN_WITHOUT_CALLBACK` -> 0, `MALIGNANT` -> 1.
- Breast density: categories 1-2 -> low (0); categories 3-4 -> high (1).
- Only mass cases are used; calcification description files are never loaded.
- A breast is the unit of analysis (`patient_id` + left/right side) and must have both CC and MLO views.
- Lesion ROI masks are recorded for evaluation/explainability only; they are never used for training or cropping.

## Row counts

- train: 1318 CSV rows -> 1318 rows after cleaning (691 patients)
- test: 378 CSV rows -> 378 rows after cleaning (201 patients)

## Leakage audit

- Official train patients (paired breasts): 490
- Official test patients (paired breasts): 146
- Patients present in both partitions: 0
- Resolution: no patient overlap detected; official partitions kept

## Validation split

- Method: StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42), first fold as validation
- Stratification: patient-level (pathology, density_group)
- Validation patients: 70
- Patient-independent train/val/test: True

## Final paired cohort

| split | breasts | patients |
|---|---|---|
| train | 438 | 420 |
| val | 71 | 70 |
| test | 151 | 146 |

### Pathology x density distribution (breasts)

| split | density group | benign | malignant |
|---|---|---|---|
| test | high | 41 | 22 |
| test | low | 49 | 39 |
| train | high | 70 | 67 |
| train | low | 156 | 145 |
| val | high | 11 | 17 |
| val | low | 20 | 23 |

### Density category distribution (breasts)

| split | density 1 | density 2 | density 3 | density 4 |
|---|---|---|---|---|
| test | 18 | 70 | 46 | 17 |
| train | 95 | 206 | 106 | 31 |
| val | 15 | 28 | 21 | 7 |

## Exclusions (272)

- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00056_L; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00099_L; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00114_L; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00124_R; partition: test; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00156_R; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00158_R; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00159_R; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00192_R; partition: test; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00209_L; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00340_L; partition: test; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00359_L; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00394_R; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00493_R; partition: test; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00500_R; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00514_L; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00591_R; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00612_R; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00639_L; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00652_L; partition: test; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00656_R; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00718_R; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00788_R; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00813_R; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00924_R; partition: test; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00932_L; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00942_L; partition: test; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00951_L; partition: test; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00966_R; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00986_L; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01044_L; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01068_R; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01090_R; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01101_L; partition: test; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01106_L; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01110_R; partition: test; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01114_R; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01145_L; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01167_L; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01187_L; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01210_R; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01235_R; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01348_L; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01351_L; partition: test; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01365_L; partition: test; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01378_L; partition: test; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01467_R; partition: test; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01477_L; partition: test; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01489_R; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01578_L; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01605_L; partition: test; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01614_L; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01640_L; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01645_R; partition: test; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01677_R; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01778_R; partition: test; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01800_R; partition: test; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01807_R; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01833_R; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01865_L; partition: test; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00004_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00015_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00046_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00054_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00055_L; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00058_R; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00064_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00074_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00107_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00109_L; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00110_R; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00117_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00122_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00128_L; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00169_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00190_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00206_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00208_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00215_R; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00217_L; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00219_R; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00221_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00234_L; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00236_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00248_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00273_L; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00279_L; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00281_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00304_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00317_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00328_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00334_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00335_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00356_L; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00361_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00383_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00389_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00423_R; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00427_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00428_L; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00435_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00440_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00441_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00475_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00475_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00484_R; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00492_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00504_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00506_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00515_R; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00522_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00528_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00532_L; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00535_L; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00545_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00550_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00560_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00564_R; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00573_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00575_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00581_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00584_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00597_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00605_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00616_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00617_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00622_L; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00634_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00637_R; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00651_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00659_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00665_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00673_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00690_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00692_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00716_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00720_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00723_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00730_R; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00734_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00770_R; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00782_R; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00803_L; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00810_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00828_L; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00831_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00845_R; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00847_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00853_R; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00865_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00884_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00894_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00896_L; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00898_L; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00900_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00903_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00911_L; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00917_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00921_R; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00941_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00950_L; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00959_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00961_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00970_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00994_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_00996_R; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01018_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01031_L; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01032_R; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01036_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01039_L; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01054_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01077_L; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01082_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01083_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01086_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01104_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01109_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01133_R; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01146_L; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01153_R; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01165_R; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01175_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01194_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01207_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01209_L; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01222_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01226_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01230_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01237_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01239_R; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01258_L; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01260_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01264_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01267_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01274_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01279_L; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01281_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01283_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01290_R; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01299_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01312_L; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01317_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01325_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01327_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01330_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01340_L; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01349_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01354_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01355_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01357_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01362_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01367_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01386_L; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01391_L; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01402_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01406_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01411_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01417_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01427_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01430_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01431_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01438_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01444_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01452_R; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01453_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01454_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01473_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01484_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01491_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01493_R; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01495_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01498_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01508_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01517_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01531_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01553_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01556_L; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01559_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01567_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01583_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01596_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01606_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01630_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01636_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01637_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01649_L; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01653_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01674_L; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01680_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01689_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01733_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01744_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01745_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01775_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01786_L; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01802_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01804_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01805_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01814_R; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01819_R; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01829_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01832_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01840_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01844_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01860_R; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01864_L; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01883_L; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01886_R; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01888_R; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01890_L; partition: train; available_views: ['MLO']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01908_L; partition: train; available_views: ['CC']
- reason: breast without both CC and MLO mass views (unpaired); breast_id: P_01983_L; partition: train; available_views: ['MLO']

## Missing annotations (0)

- none

## Inconsistent metadata (9)

- issue: conflicting pathology across abnormalities of one breast/view; malignant assigned; breast_id: P_00969_L; view: CC; partition: test
- issue: conflicting pathology across abnormalities of one breast/view; malignant assigned; breast_id: P_00969_L; view: MLO; partition: test
- issue: pathology differs between CC and MLO of the same breast; malignant assigned; breast_id: P_01623_R; partition: test
- issue: conflicting pathology across abnormalities of one breast/view; malignant assigned; breast_id: P_00419_L; view: CC; partition: train
- issue: conflicting pathology across abnormalities of one breast/view; malignant assigned; breast_id: P_00419_L; view: MLO; partition: train
- issue: conflicting pathology across abnormalities of one breast/view; malignant assigned; breast_id: P_00797_L; view: CC; partition: train
- issue: conflicting pathology across abnormalities of one breast/view; malignant assigned; breast_id: P_00797_L; view: MLO; partition: train
- issue: conflicting pathology across abnormalities of one breast/view; malignant assigned; breast_id: P_01103_R; view: CC; partition: train
- issue: conflicting pathology across abnormalities of one breast/view; malignant assigned; breast_id: P_01103_R; view: MLO; partition: train
