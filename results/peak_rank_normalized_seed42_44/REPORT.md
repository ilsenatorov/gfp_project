# Does target scaling explain WT transfer performance?

Status: complete.

Condor DAG 126974: 27 CPU fits, no GPUs.

Single-source MLP rows from expanded RQ1: cgreGFP, avGFP, amacGFP, ppluGFP, four artificial peaks and pooled Minis. **2,508 training + 836 validation sequences; seeds 42–44.** All split manifests, architecture, optimizer, 30-epoch maximum, patience 10, batch size 32 and learning rate 0.001 match the baseline exactly.

Training labels use `(average rank − 1)/(2508 − 1)` within each selected source training set, retaining ties. Validation labels use interpolation through the training-fitted rank knots, clipped at the endpoints. Neither validation nor test labels determine the transformation. Test fluorescence values and all 13 test sets are unchanged. Baseline scores reuse only seeds 42–44; no baseline retraining.

This tests sensitivity to target scale/distribution, not a pure raw-versus-calibrated ablation: rank normalization also changes the MSE learning objective. Raw files are archived unchanged; their manually added `wt_ctrl*` rows are filtered from the calibration audit using both gene and genotype. `brightness` is unscaled; `2018_gates` is rescaled, per collaborator clarification. Existing approved fluorescence labels supply the rank transform, preserving the matched dataset.

[Raw/rescaled rank audit](raw_scaling_audit.csv) · [Protocol](protocol.json) · [Split audit](split_audit.csv)

## Reproduce

Code: [scripts/peak_rank_normalized.py](../../scripts/peak_rank_normalized.py). Reuses the expanded RQ1 frozen records and ordered manifests; it does not repartition the data. The MLP is the baseline positional-OHE network with one 64-unit ReLU hidden layer and a linear output, trained with Adam and MSE. All reported uncertainty is sample SD across three seeds, not a confidence interval.

```bash
# Existing expanded RQ1 artifacts and completed baseline tables are required.
python -m scripts.peak_rank_normalized prepare
condor_submit_dag condor/peak_rank_normalized.dag
# The DAG runs all fits, then automatically generates tables and figures.
# Regenerate the report from completed fits:
python -m scripts.peak_rank_normalized finalize
```

`prepare` refuses to overwrite an existing frozen protocol. Each completed fit can be resumed safely. Checkpoints, original-label test predictions, rank-transform knots and histories are stored under `/data/users/akolchina/gfp_project/peak_rank_normalized_seed42_44/`. Git contains reports, comparison tables, figures, protocol hashes and split audits. Predictions are in rank-target units; only Spearman is compared here, not fluorescence-scale errors.

## Results

![Rank-normalized Spearman](rank_normalized_spearman.png)

![Change](delta_spearman.png)

[Baseline heatmap](baseline_spearman.png) · [Per-seed comparisons](per_seed_comparison.csv) · [Means and SD](summary.csv)

| Test peak | Baseline: WT vs best other artificial peak | Rank targets: WT vs best other artificial peak |
|---|---:|---:|
| cgre132 | 0.708 vs 0.599 (cgre9708) | 0.748 vs 0.682 (cgre9708) |
| cgre1338 | 0.523 vs 0.532 (cgre4111) | 0.537 vs 0.484 (cgre4111) |
| cgre4111 | 0.556 vs 0.483 (cgre1338) | 0.568 vs 0.479 (cgre132) |
| cgre9708 | 0.553 vs 0.513 (cgre132) | 0.623 vs 0.678 (cgre132) |

WT exceeds the best other artificial source on 3/4 peaks with baseline targets and 3/4 after rank normalization. Rank normalization does not eliminate the WT advantage; these results do not support target scaling as its sole explanation. The best alternative is descriptive selection from these test results, not an independently validated winner. Differences are paired by seed; three seeds provide limited precision. Rank normalization changes label spacing and MSE weighting as well as scale.
