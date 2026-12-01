# Prediction of natural cgreGFP from increasing artificial-peak training sets

[Both saturation experiments: species and artificial peaks](../../docs/TRAINING_SIZE_SATURATION.md)

Each panel trains MLP and CNN on OHE on nested subsets from one artificial peak and evaluates prediction on natural cgreGFP. All sequences available for that source peak are eligible for training. The natural cgreGFP validation set is fixed and selects checkpoints; its frozen test set is plotted and never selects models.

Five seeds (42–46) change source-subset order and model initialization. The complete source spaces determine the final points: cgre1338 = 10,241; cgre4111 = 8,214; cgre132 = 4,267; cgre9708 = 4,180.

## Figures

### Spearman ↑

![Spearman ↑](performance_vs_train_size_spearman.png)

### Pearson ↑

![Pearson ↑](performance_vs_train_size_pearson.png)

### R² ↑

![R² ↑](performance_vs_train_size_r2.png)

### RMSE ↓

![RMSE ↓](performance_vs_train_size_rmse.png)

### MAE ↓

![MAE ↓](performance_vs_train_size_mae.png)

### KL divergence (bits) ↓

![KL divergence (bits) ↓](performance_vs_train_size_kl_true_to_pred_bits.png)

### Wasserstein distance ↓

![Wasserstein distance ↓](performance_vs_train_size_wasserstein.png)

## Files

[Summary](summary.csv) · [All seeded metrics](all_seeded_metrics.csv) · [Protocol](protocol.json)
