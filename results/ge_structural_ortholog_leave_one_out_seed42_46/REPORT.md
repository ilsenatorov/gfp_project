# Global epistasis with structural features: four-protein leave-one-out transfer

## Question

Can each of cgreGFP, amacGFP, ppluGFP and avGFP be predicted from a model fitted on every non-empty combination of the other three, using no labels from the target protein?

## Design

Reuses the design, source budgets (14,709 training / 4,903 source-validation records per fit, sources weighted equally), target isolation and frozen test records of `results/ortholog_leave_one_out_seed42_46`. The regenerated draws were checked to reproduce that design's published `sample_counts.csv` and `test_records.csv` byte for byte before any fit ran. Five seeds (42-46) vary source subsampling and initialization; lambda is chosen on source-validation R2 at each seed independently.

## Model

A per-mutation-token additive effect (shared across proteins through the alignment column) plus a small network on chemistry and structure (hydropathy, volume, BLOSUM62, chromophore distance, contact count), under one sigmoid per training protein. See `scripts/ge_structural/model.py`.

## Main figures

![Spearman](four_protein_holdout_spearman.png)

![Pearson](four_protein_holdout_pearson.png)

![R2](four_protein_holdout_r2.png)

Each panel names the held-out protein. R2 uses a -1 to 1 display range; exact values are in the table.

## Results

| Target | Sources | Test n | Spearman | Pearson | R2 | RMSE |
|---|---|---:|---:|---:|---:|---:|
| cgreGFP | amacGFP | 4904 | 0.667 ± 0.005 | 0.692 ± 0.003 | 0.400 ± 0.008 | 0.597 ± 0.004 |
| cgreGFP | ppluGFP | 4904 | 0.575 ± 0.052 | 0.591 ± 0.036 | 0.331 ± 0.050 | 0.630 ± 0.024 |
| cgreGFP | avGFP | 4904 | 0.643 ± 0.019 | 0.664 ± 0.018 | -0.719 ± 0.086 | 1.011 ± 0.025 |
| cgreGFP | amacGFP+ppluGFP | 4904 | 0.618 ± 0.021 | 0.642 ± 0.019 | 0.406 ± 0.024 | 0.594 ± 0.012 |
| cgreGFP | amacGFP+avGFP | 4904 | 0.703 ± 0.009 | 0.726 ± 0.005 | 0.121 ± 0.030 | 0.723 ± 0.012 |
| cgreGFP | ppluGFP+avGFP | 4904 | 0.655 ± 0.015 | 0.671 ± 0.011 | 0.205 ± 0.032 | 0.688 ± 0.014 |
| cgreGFP | amacGFP+ppluGFP+avGFP | 4904 | 0.692 ± 0.014 | 0.715 ± 0.007 | 0.317 ± 0.023 | 0.637 ± 0.011 |
| amacGFP | cgreGFP | 6703 | 0.485 ± 0.013 | 0.431 ± 0.033 | -1.374 ± 0.177 | 0.641 ± 0.024 |
| amacGFP | ppluGFP | 6703 | 0.444 ± 0.032 | 0.578 ± 0.039 | -0.053 ± 0.039 | 0.427 ± 0.008 |
| amacGFP | avGFP | 6703 | 0.536 ± 0.033 | 0.636 ± 0.026 | -1.755 ± 0.350 | 0.690 ± 0.043 |
| amacGFP | cgreGFP+ppluGFP | 6703 | 0.517 ± 0.015 | 0.596 ± 0.022 | -0.087 ± 0.047 | 0.434 ± 0.009 |
| amacGFP | cgreGFP+avGFP | 6703 | 0.567 ± 0.031 | 0.646 ± 0.052 | -0.719 ± 0.474 | 0.542 ± 0.071 |
| amacGFP | ppluGFP+avGFP | 6703 | 0.530 ± 0.031 | 0.640 ± 0.031 | -0.200 ± 0.242 | 0.454 ± 0.044 |
| amacGFP | cgreGFP+ppluGFP+avGFP | 6703 | 0.549 ± 0.009 | 0.655 ± 0.024 | -0.122 ± 0.127 | 0.440 ± 0.025 |
| ppluGFP | cgreGFP | 6281 | 0.507 ± 0.025 | 0.480 ± 0.028 | -0.753 ± 0.155 | 0.692 ± 0.031 |
| ppluGFP | amacGFP | 6281 | 0.533 ± 0.024 | 0.585 ± 0.019 | -0.169 ± 0.063 | 0.566 ± 0.015 |
| ppluGFP | avGFP | 6281 | 0.430 ± 0.022 | 0.482 ± 0.023 | -3.070 ± 0.335 | 1.055 ± 0.043 |
| ppluGFP | cgreGFP+amacGFP | 6281 | 0.543 ± 0.022 | 0.562 ± 0.026 | -0.280 ± 0.089 | 0.592 ± 0.021 |
| ppluGFP | cgreGFP+avGFP | 6281 | 0.465 ± 0.016 | 0.521 ± 0.023 | -1.231 ± 0.265 | 0.780 ± 0.047 |
| ppluGFP | amacGFP+avGFP | 6281 | 0.474 ± 0.018 | 0.538 ± 0.012 | -1.451 ± 0.133 | 0.819 ± 0.022 |
| ppluGFP | cgreGFP+amacGFP+avGFP | 6281 | 0.504 ± 0.018 | 0.560 ± 0.022 | -0.974 ± 0.201 | 0.734 ± 0.037 |
| avGFP | cgreGFP | 10343 | 0.718 ± 0.005 | 0.540 ± 0.007 | 0.042 ± 0.012 | 1.037 ± 0.006 |
| avGFP | amacGFP | 10343 | 0.688 ± 0.006 | 0.700 ± 0.012 | 0.046 ± 0.003 | 1.035 ± 0.001 |
| avGFP | ppluGFP | 10343 | 0.544 ± 0.038 | 0.566 ± 0.041 | -0.281 ± 0.095 | 1.199 ± 0.044 |
| avGFP | cgreGFP+amacGFP | 10343 | 0.734 ± 0.014 | 0.728 ± 0.014 | 0.072 ± 0.015 | 1.021 ± 0.008 |
| avGFP | cgreGFP+ppluGFP | 10343 | 0.694 ± 0.008 | 0.689 ± 0.012 | 0.002 ± 0.023 | 1.059 ± 0.012 |
| avGFP | amacGFP+ppluGFP | 10343 | 0.660 ± 0.018 | 0.707 ± 0.024 | -0.229 ± 0.045 | 1.175 ± 0.021 |
| avGFP | cgreGFP+amacGFP+ppluGFP | 10343 | 0.731 ± 0.006 | 0.769 ± 0.007 | -0.036 ± 0.026 | 1.079 ± 0.013 |

Values are mean ± run SD across five seeds. `per_run_scores.csv` has every repeat; `sample_counts.csv` and `test_records.csv` are identical to the parent design and are copied here for convenience. This page reports only this model; the parent `results/ortholog_leave_one_out_seed42_46/summary.csv` holds the other models’ numbers on the same cells.
