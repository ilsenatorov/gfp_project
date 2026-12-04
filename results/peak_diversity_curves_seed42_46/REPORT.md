# MLP: training budget versus source diversity

Status: complete.

MLP only. Frozen five-landscape test partitions excluded globally from training/validation. Capped equal allocation per landscape, including each Mini and the black-dot group; exhausted sources redistribute their remaining share. No replacement. Infeasible combinations omitted and explicitly recorded. Fixed 836 source-validation records per fit. Within each seed, average equally across available combinations before averaging across five seeds. These are source-mixture learning curves, not active learning.

## Design

- Training sizes: 1,000 / 2,500 / 5,000 / 7,500 / 9,000. Five seeds (42–46), existing MLP settings.
- Family 1: WT-only reference; all artificial pairs, triples, four peaks; four peaks + Minis; artificial megamix (also cgre black dots).
- Family 2: WT-only; WT + each single/pair/triple/four artificial peaks; WT + four peaks + Minis; WT megamix.
- Each fit predicts all five frozen tests. One panel per test landscape; target-containing and target-absent combinations are both included, as in the matrix experiment. This is not a pure held-out-landscape transfer average.
- Equal allocation is attempted across every source landscape. Small sources are exhausted and their unused share redistributed. Extras are not forcibly included in full at every budget.
- Exact train counts are in sample_counts.csv. Validation is fixed across sizes for a source combination/seed, sampled independently of training.
- Means first average all feasible combinations equally within each seed; shading is SD across five seed means, not uncertainty over independent combinations. Combination-level spread is reported separately.
- Incomplete-combination points are marked with an asterisk and coverage counts; the available combination set can change with budget. A separate complete-combination analysis keeps the same combinations feasible at all five sizes.

## Outputs

Pearson, Spearman, R², RMSE and Wasserstein curves in PNG/PDF; exact per-seed/per-combination metrics, aggregated tables, and per-source counts. R² axis is [−1, 1]; tables retain all values.

[Combination coverage](combination_coverage.csv) · [Unavailable combinations](unavailable_combinations.csv) · [Counts](sample_counts.csv) · [Protocol](protocol.json).

147 distinct source/budget settings × 5 seeds = **735 CPU fits**.

## Submission

Condor DAG **124788**: 735 CPU fits, no GPU requested, maximum 40 concurrent fits. All 735 task/seed split audits passed. Automatic finalizer generates plots and reusable CSV tables.

Heavy artifacts: `/data/users/akolchina/gfp_project/peak_diversity_curves_seed42_46/`.

![without_wt](without_wt_available_combinations_spearman.png)

[Fixed-combination sensitivity plot](without_wt_fixed_combinations_spearman.png)

![with_wt](with_wt_available_combinations_spearman.png)

[Fixed-combination sensitivity plot](with_wt_fixed_combinations_spearman.png)

[Source contributions](SOURCE_COUNTS.md): training/validation counts from each large peak, Minis and black dots; exact Mini counts in CSV.

![without_wt](without_wt_available_combinations_spearman.png)

[Fixed-combination sensitivity plot](without_wt_fixed_combinations_spearman.png)

![with_wt](with_wt_available_combinations_spearman.png)

[Fixed-combination sensitivity plot](with_wt_fixed_combinations_spearman.png)

![without_wt](without_wt_available_combinations_spearman.png)

[Fixed-combination sensitivity plot](without_wt_fixed_combinations_spearman.png)

![with_wt](with_wt_available_combinations_spearman.png)

[Fixed-combination sensitivity plot](with_wt_fixed_combinations_spearman.png)

![without_wt](without_wt_available_combinations_spearman.png)

[Fixed-combination sensitivity plot](without_wt_fixed_combinations_spearman.png)

![with_wt](with_wt_available_combinations_spearman.png)

[Fixed-combination sensitivity plot](with_wt_fixed_combinations_spearman.png)
