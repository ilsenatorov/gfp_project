# Artificial-peak prediction from WT or all other peaks

**Status: complete. All predefined fits passed QC; no collapsed CNN seed is displayed.**

Each large artificial peak is predicted from either natural cgreGFP WT or the other three large artificial peaks plus all 11 Minis. The target is absent from training and validation; evaluation uses its original frozen test. Models are Aubin, Linear, MLP and CNN on OHE; seeds are 42–46.

## Designs

**Maximum data:** each source retains 20% for source-only validation and contributes all remaining records to training. Source sizes therefore differ and are printed on the x-axis.

**Matched budget:** every condition uses 14,709 training and 4,277 source-validation records. The diverse mixture uses capped equal water-filling so all eligible large and Mini landscapes contribute. WT → WT is the in-domain reference.

CNN training uses 60 mandatory epochs, up to 120 epochs, with 20-epoch patience counted only after epoch 60. Checkpoints use source-validation MSE only.

## Maximum-data comparison

![Maximum pearson](maximum_pearson.png)

![Maximum spearman](maximum_spearman.png)

![Maximum r2](maximum_r2.png)

## Matched-budget comparison

![Matched pearson](matched_pearson.png)

![Matched spearman](matched_spearman.png)

![Matched r2](matched_r2.png)

▼ marks mean R² below −1; tables retain exact values.

[Per-seed metrics](per_seed_metrics.csv) · [Summary](summary.csv) · [Training QC](training_qc.csv) · [Sample counts](sample_counts.csv) · [Split audit](split_audit.csv) · [Protocols](protocol.json)
