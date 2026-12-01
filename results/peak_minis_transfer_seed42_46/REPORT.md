# Artificial-peak prediction from WT or all other peaks

**Status: submitted benchmark; final figures and metrics are generated only after every predefined fit passes QC.**

For each of the four largest artificial cgreGFP peaks, this experiment compares prediction from:

1. natural cgreGFP WT sequences;
2. the other three large artificial peaks plus all 11 Mini landscapes.

The predicted peak is completely absent from training and validation. Its original frozen 20% test partition is used only for evaluation. Models are **Aubin, Linear, MLP and CNN on OHE**; seeds are 42–46. Linear and Aubin are submitted as a companion CPU DAG that reuses the exact frozen manifests and tests of the MLP/CNN DAG.

## Two complementary comparisons

### Maximum available source data

Every source landscape retains 20% for source-only validation. All other source records enter training, including the former source test records because those landscapes are not evaluation targets in that fit.

| Source condition | Training | Validation |
|---|---:|---:|
| cgreGFP WT | 19,613 | 4,903 |
| Other peaks + Minis; target cgre1338 | 17,109 | 4,277 |
| Other peaks + Minis; target cgre4111 | 18,731 | 4,682 |
| Other peaks + Minis; target cgre132 | 21,888 | 5,472 |
| Other peaks + Minis; target cgre9708 | 21,958 | 5,489 |

This comparison answers which source collection predicts the held-out artificial peak best when all available source data are used. Training sizes are intentionally allowed to differ and are printed on every figure.

### Matched source budget

Both WT and diverse-source conditions use exactly **14,709 training** and **4,277 source-validation** sequences. The diverse set uses capped equal water-filling: all 14 available source landscapes are represented; small Minis are exhausted first, then the remaining budget is shared as evenly as availability allows. This preserves landscape diversity without letting the largest peak dominate.

The matched panel also includes **WT → WT** on the unchanged frozen natural-cgreGFP test. This is the in-domain reference requested for judging the transfer results.

## Training and quality control

The CNN uses at least 60 epochs and at most 120 epochs. Early-stopping patience is 20 epochs and starts counting only after epoch 60. Checkpoint selection uses source-validation MSE; no target record is used for model selection.

Before submission, an automated audit verifies train/validation disjointness, target exclusion, frozen-test disjointness by both record ID and sequence, exact budgets, and representation of every eligible artificial/Mini landscape. The finalizer refuses to publish a collapsed CNN if its prediction standard deviation on source validation is below 5% of the true-label standard deviation. Therefore failed CNN runs cannot silently appear as final bars.

Final outputs will include all four models together in maximum-data and matched-budget Pearson, Spearman and R² panels, per-seed tables, training QC, exact source counts and the frozen protocols.

[Exact sample counts](sample_counts.csv) · [Split audit](split_audit.csv) · [Frozen main protocol](protocol.json) · [Linear/Aubin companion protocol](cpu_models_protocol.json)
