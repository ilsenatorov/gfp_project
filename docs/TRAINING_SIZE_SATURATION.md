# Prediction versus training-set size

Both completed saturation experiments are collected here. Each compares MLP and CNN on OHE across five seeds (42–46), using nested training subsets and fixed evaluation sets. Error bands show mean ± SD across seeds.

| Experiment | Training data | Evaluation | Completed fits | Full report |
| --- | --- | --- | --- | --- |
| Natural GFP species | Increasing subsets of each of cgreGFP, amacGFP, ppluGFP and avGFP | The same protein’s frozen test; same-protein validation | 280 | [Species saturation](../results/protein_train_size_saturation_seed42_46/REPORT.md) |
| Artificial peaks → natural cgreGFP | Increasing subsets of each of cgre1338, cgre4111, cgre132 and cgre9708, up to its entire dataset | Natural cgreGFP: 4,903 validation records for checkpoint selection; 4,904 frozen test records for reported performance | 220 | [Artificial-peak saturation](../results/artificial_peak_train_size_saturation_seed42_46/REPORT.md) |

The second experiment measures transfer to natural cgreGFP, **not within-peak saturation**. It uses natural cgreGFP validation, unlike the source-only validation in the separate extended-transfer experiment. Test labels never select checkpoints.

## Natural species: Pearson

[![Within-protein saturation, Pearson](../results/protein_train_size_saturation_seed42_46/performance_vs_train_size_pearson.png)](../results/protein_train_size_saturation_seed42_46/REPORT.md)

## Artificial peaks → natural cgreGFP: Pearson

[![Artificial-peak saturation, Pearson](../results/artificial_peak_train_size_saturation_seed42_46/performance_vs_train_size_pearson.png)](../results/artificial_peak_train_size_saturation_seed42_46/REPORT.md)

Both full reports contain Pearson, Spearman, R², RMSE, MAE, KL divergence and Wasserstein distance, with per-seed tables, summary statistics and frozen protocols. Figures are available as PNG, PDF and SVG.
