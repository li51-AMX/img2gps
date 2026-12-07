# Experiment results (grouped capture-point split)

## Reference predictors (evaluated through the course evaluator code path)

| name | val mean (m) | val median (m) | test mean (m) | test median (m) | external mean (m) |
|---|---|---|---|---|---|
| R0_constant_mean | 86.6 | 80.2 | 85.5 | 79.7 | 80.9 |
| R1_course_baseline_weights | 109.8 | 102.2 | 99.3 | 91.7 | 49.4 |
| C3_convnext_tiny | - | - | 18.1 | 13.9 | 48.2 |
| C4_efficientnet_v2_s | - | - | 18.8 | 15.0 | 61.0 |
| C2_efficientnet_b0 | - | - | 21.3 | 16.0 | 64.5 |
| C1_resnet50 | - | - | 22.8 | 17.4 | 51.6 |
| C5_swin_t | - | - | 19.6 | 16.0 | 54.1 |
| E1_ens_convnext_effv2s | 20.3 | 14.5 | 16.7 | 12.2 | 52.1 |

## Training runs (val = model selection; test only for final comparisons)

| config                   |   seeds | arch              | target     | loss   | aug    | upright   |   epochs | train            | val mean (m)   | val median (m)   | val p90 (m)   | test mean (m)   |   train min |
|:-------------------------|--------:|:------------------|:-----------|:-------|:-------|:----------|---------:|:-----------------|:---------------|:-----------------|:--------------|:----------------|------------:|
| A1_baseline_recipe       |       3 | resnet18          | latlon_std | mse    | none   | False     |        2 | train.csv        | 55.5 ± 4.7     | 51.2 ± 5.1       | 100.8 ± 13.5  | -               |         0.4 |
| A2_upright               |       3 | resnet18          | latlon_std | mse    | none   | True      |        2 | train.csv        | 52.5 ± 3.2     | 47.4 ± 2.6       | 94.1 ± 5.6    | -               |         0.4 |
| A3_recipe                |       3 | resnet18          | latlon_std | mse    | none   | True      |       15 | train.csv        | 36.8 ± 0.8     | 31.8 ± 1.7       | 69.8 ± 3.2    | -               |         2.5 |
| A4_metric_dist           |       3 | resnet18          | metric     | dist   | none   | True      |       15 | train.csv        | 36.2 ± 1.0     | 30.3 ± 1.0       | 70.6 ± 0.7    | -               |         2.6 |
| A5_aug_light             |       3 | resnet18          | metric     | dist   | light  | True      |       15 | train.csv        | 33.9 ± 0.6     | 28.2 ± 1.0       | 65.2 ± 1.5    | -               |         2.7 |
| A6_aug_strong            |       3 | resnet18          | metric     | dist   | strong | True      |       15 | train.csv        | 34.7 ± 1.3     | 29.3 ± 2.7       | 63.9 ± 6.3    | -               |         2.8 |
| L2_random_split          |       1 | resnet18          | metric     | dist   | strong | True      |       15 | train_random.csv | 30.5           | 24.8             | 58.9          | -               |         2.7 |
| C1_resnet50              |       1 | resnet50          | metric     | dist   | strong | True      |       20 | train.csv        | 26.1           | 19.5             | 53.1          | -               |        14   |
| C2_efficientnet_b0       |       1 | efficientnet_b0   | metric     | dist   | strong | True      |       20 | train.csv        | 25.1           | 18.9             | 49.4          | -               |         6.8 |
| C3_convnext_tiny         |       1 | convnext_tiny     | metric     | dist   | strong | True      |       20 | train.csv        | 21.7           | 14.8             | 53.1          | -               |        18.3 |
| C4_efficientnet_v2_s     |       1 | efficientnet_v2_s | metric     | dist   | strong | True      |       20 | train.csv        | 21.2           | 17.1             | 42.6          | -               |        13.1 |
| C5_swin_t                |       1 | swin_t            | metric     | dist   | strong | True      |       20 | train.csv        | 23.8           | 16.7             | 45.8          | -               |        14.9 |
| T1_baseline_recipe       |       3 | resnet18          | latlon_std | mse    | none   | False     |        2 | train.csv        | 55.5 ± 4.7     | 51.2 ± 5.1       | 100.8 ± 13.5  | 53.2 ± 6.2      |         1.3 |
| F1_convnext_tiny_all     |       1 | convnext_tiny     | metric     | dist   | strong | True      |       20 | all.csv          | -              | -                | -             | -               |        27.4 |
| F2_efficientnet_v2_s_all |       1 | efficientnet_v2_s | metric     | dist   | strong | True      |       20 | all.csv          | -              | -                | -             | -               |        17.5 |
