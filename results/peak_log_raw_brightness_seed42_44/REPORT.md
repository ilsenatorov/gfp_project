# Single-source transferability: MLP vs CNN OHE vs CNN ESM

Status: complete — 18 reused MLP fits and 36 new CNN fits.

## Matched design

Each model uses the same 6×6 matrix: cgre WT, cgre132, cgre1338, cgre4111, cgre9708, and pooled Minis as both training sources and frozen test landscapes. **2,508 training and 836 validation sequences per source; seeds 42–44.** Ordered training/validation manifests and test IDs match the existing MLP experiment. Minis remain one pooled group. All test sequences are excluded from training and validation, including across source names.

Peaks and Minis use **log10(raw brightness)** for training/validation; test labels are unchanged. cgre WT retains its existing numerical labels, confirmed as original/raw by the data owner. Manually added WT controls remain excluded. Spearman is the primary comparison because it compares ranking across label scales.

| Model | Input | Training |
|---|---|---|
| MLP | Positional one-hot | Existing fits: up to 30 epochs, patience 10, batch 32, LR 0.001 |
| CNN OHE | 235 × 20 one-hot | Jannis CNN; AdamW, LR 0.0003, weight decay 0.0001, batch 64; 60–120 epochs, patience 20 after epoch 60 |
| CNN ESM | 235 × 640 frozen residue ESM-2 features | Same CNN topology and training as CNN OHE, except input channels |

ESM-2 uses `facebook/esm2_t30_150M_UR50D`, revision `a695f6045e2e32885fa60af20c13cb35398ce30c`, layer 30, no special tokens or mean pooling. Embeddings are frozen, inferred in float32 and stored in float16. Cached features are reused only after checksum, model-revision and exact-sequence checks; missing features are extracted without labels.

Both CNNs standardize targets using the training-only mean/SD and select checkpoints by source-validation MSE. No target test labels select checkpoints or hyperparameters. MLP-versus-CNN differences include the established training recipes; CNN OHE-versus-ESM compares representations under a shared recipe. CNN validation prediction SD below 5% of target SD blocks final publication for review.

## Transferability matrices

Rows are training sources; columns are test landscapes. Cells show mean ± sample SD across three seeds. Diagonals measure within-landscape prediction; off-diagonals measure transfer. Bold marks the best source within each test column, including the diagonal.

![Model comparison](models_comparison_spearman.png)

### MLP

![MLP](models_MLP_spearman.png)

[PDF](models_MLP_spearman.pdf)

### CNN OHE

![CNN_OHE](models_CNN_OHE_spearman.png)

[PDF](models_CNN_OHE_spearman.pdf)

### CNN ESM

![CNN_ESM](models_CNN_ESM_spearman.png)

[PDF](models_CNN_ESM_spearman.pdf)

## Paired changes versus MLP

Differences are paired by source, test landscape and seed; three seeds do not establish statistical significance.

![CNN OHE minus MLP](models_CNN_OHE_minus_MLP.png)

![CNN ESM minus MLP](models_CNN_ESM_minus_MLP.png)

## Transfer-only summary

Unweighted mean across the 30 off-diagonal cells is calculated within each seed, then summarized across seeds. Diagonal performance is excluded.

| Model | Mean transfer Spearman ± SD across seeds |
|---|---:|
| MLP | 0.481 ± 0.011 |
| CNN_OHE | 0.493 ± 0.021 |
| CNN_ESM | 0.469 ± 0.008 |

[Comparison protocol](models_protocol.json) · [Split audit](models_split_audit.csv)

[Original MLP scaling analysis](SCALING_COMPARISON.md) · [Original MLP per-seed results](per_seed_comparison.csv)

[All model per-seed scores](models_per_seed.csv) · [Means and SD](models_summary.csv) · [Paired differences](models_paired_differences.csv) · [CNN training QC](models_training_qc.csv) · [ESM provenance](models_esm_provenance.json)
