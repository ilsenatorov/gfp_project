# Additional single-species controls for MLP matrices

Status: complete.

All five landscape test partitions excluded globally from training and validation. Only original train records used for fitting. Same maximum feasible training and validation budgets across every row within each matrix. Capped equal allocation per source. Five seeds vary sampling and initialization. One fit per row predicts all five tests; target-included rows are in-domain mixtures, target-absent rows measure transfer.

| Matrix | Training per row | Validation per row | Rows |
|---|---:|---:|---:|
| 1+ source landscapes | 2,508 | 836 | 3 |
| 2+ source landscapes | 5,068 | 1,689 | 4 |
| 3+ source landscapes | 9,996 | 3,332 | 4 |

WT controls for matrices 2/3 and avGFP, amacGFP, ppluGFP controls for all matrices. References globally aligned using BLOSUM62 (-10/-0.5); only cgre-aligned residue columns retained so the MLP input remains 235 positions. Gaps are zero encoded, insertions relative to cgre are omitted. avGFP labels lack the shared WT-control calibration; absolute-error metrics need that qualification.

Test sizes: cgreGFP: 4,904, cgre132: 854, cgre1338: 1,787, cgre4111: 1,643, cgre9708: 836.

MLP on positional OHE; seeds 42–46; existing training settings unchanged. Each row is fitted once per seed and evaluated on all five columns. Heatmaps show mean metrics; CSV includes per-seed values and SD. Pearson, Spearman and R² PNG/PDF versions are generated automatically; R² color scale is limited to [−1, 1], annotations retain actual values.

[Protocol](protocol.json) · [Source counts](sample_counts.csv) · [Split audit](split_audit.csv).

## Submission

Condor DAG **125630**: 55 CPU fits, no GPU requested. All split audits passed; reference projection tested to preserve original cgre/peak encodings exactly. All 55 fits are complete; the parent matrix figures include these rows.

[Updated RQ1 matrices](../peak_combination_matrix_seed42_46/REPORT.md) · [Per-seed metrics](per_seed_metrics.csv) · [Mean and SD](summary.csv).
