# GFP data statistics and presentation figures

[Back to the project overview](../README.md) · [Data provenance and preprocessing](DATA_AND_BASELINES.md)

This page collects the descriptive figures made alongside the latest experiments. Counts include all retained partitions, not just training records. Figures are available as PNG, PDF and SVG in their linked folders.

## Number of sequences

![Sequence counts](../results/dataset_sequence_counts/sequence_counts_slide.png)

| Landscape | Retained unique amino-acid sequences |
|---|---:|
| cgreGFP | 24,516 |
| ppluGFP | 31,402 |
| amacGFP | 33,511 |
| avGFP | 51,715 |
| cgre132 | 4,267 |
| cgre1338 | 8,934 |
| cgre4111 | 8,214 |
| cgre9708 | 4,180 |
| Minis, pooled | 4,725 |

[Slide PDF](../results/dataset_sequence_counts/sequence_counts_slide.pdf) · [Count table and methods](../results/dataset_sequence_counts/README.md)

Natural-protein counts come from frozen `baseline_v1`. Counts for the four
large artificial peaks and pooled Minis come from the selected expanded 240228
AA table. Existing model reports still use their recorded `baseline_v1` input
and have not been silently relabelled.

## Natural-protein fluorescence distributions

![Natural GFP distributions](../results/gfp_natural_distributions/natural_gfp_distributions.png)

This plot uses cleaned `baseline_v1` targets for **avGFP, cgreGFP, ppluGFP and
amacGFP**. Black dots are excluded. Values are log10 fluorescence on each
dataset's recorded scale; no extra cross-dataset alignment is applied.

[Statistics CSV](../results/gfp_natural_distributions/natural_gfp_statistics.csv) · [Plot script](../scripts/plot_natural_gfp_distributions.py)

[Proportion histogram (PDF)](../results/gfp_natural_distributions/natural_gfp_distributions.pdf) · [Count histogram (PDF)](../results/gfp_natural_distributions/natural_gfp_counts.pdf) · [Count histogram (SVG)](../results/gfp_natural_distributions/natural_gfp_counts.svg)

## Black-dot panel

Black dots are excluded from the plots above. The WT-control-rescaled
`data/processed/aa/predictions.csv` panel contains:

| Landscape | n | Minimum `rescaled` | Maximum `rescaled` | Mean |
|---|---:|---:|---:|---:|
| cgre | 96 | 2.771 | 4.508 | 3.862 |
| amac | 60 | 2.678 | 4.178 | 3.233 |
| pplu | 108 | 2.537 | 4.323 | 3.075 |

[Black-dot statistics CSV](../results/gfp_natural_distributions/black_dot_statistics.csv)

## Reference-sequence identity

![Reference identity](../results/sequence_identity_all_gfps/sequence_identity_natural_and_large_peaks.png)

Identity compares WT/reference sequences, not all measured mutants. It uses global BLOSUM62 alignment, gap opening −10 and extension −0.5; identical residues are divided by all alignment columns, including gaps.

[Full matrix with 11 Minis landscapes expanded](../results/sequence_identity_all_gfps/sequence_identity_all_landscapes.png) · [Matrices, CSV values and methods](../results/sequence_identity_all_gfps/README.md)

## Current fluorescence distributions: expanded 240228 AA data

![Expanded-AA proportions](../results/cgre_peak_fluorescence_distributions_240228_aa/cgre_peak_fluorescence_proportions_240228_aa.png)

[Count plot](../results/cgre_peak_fluorescence_distributions_240228_aa/cgre_peak_fluorescence_counts_240228_aa.png) · [Count PDF](../results/cgre_peak_fluorescence_distributions_240228_aa/cgre_peak_fluorescence_counts_240228_aa.pdf) · [Density plot](../results/cgre_peak_fluorescence_distributions_240228_aa/cgre_peak_fluorescence_density_240228_aa.png) · [Exact bin proportions](../results/cgre_peak_fluorescence_distributions_240228_aa/cgre_peak_fluorescence_proportions_240228_aa.csv) · [Sources and method](../results/cgre_peak_fluorescence_distributions_240228_aa/README.md)

Natural cgreGFP contains 24,516 retained amino-acid sequences. The four large
artificial peaks and Minis use `log_brightness` directly from the selected
`data/processed/aa/240228_aadata_new-cgres-err1.csv`: cgre132
4,267; cgre1338 8,934; cgre4111 8,214; cgre9708 4,180; pooled Minis 4,725.
One duplicated cgre83 genotype with an identical target is counted once. Every
row satisfies `log_brightness = log10(brightness)`. No additional aggregation,
logarithm or post-hoc shift is applied.

[Dataset provenance and comparison with the older cleaned-AA files](../data/processed/aa/README.md). The previous cleaned-AA plots remain
[archived here](../results/cgre_peak_fluorescence_distributions_cleaned_aa/README.md).

## Archived nucleotide-derived fluorescence distributions

![Original proportions](../results/cgre_peak_fluorescence_distributions/cgre_peak_fluorescence_proportions.png)

[Proportion PDF](../results/cgre_peak_fluorescence_distributions/cgre_peak_fluorescence_proportions.pdf) · [Exact bin proportions](../results/cgre_peak_fluorescence_distributions/cgre_peak_fluorescence_proportions.csv) · [Original counts](../results/cgre_peak_fluorescence_distributions/cgre_peak_fluorescence_counts.png) · [Normalized density](../results/cgre_peak_fluorescence_distributions/cgre_peak_fluorescence_distributions.png)

Natural cgreGFP uses `log10(replicates_mean_brightness)` from the combined natural-protein amino-acid table. Artificial peaks and Minis in these archived figures use `log10(brightness)` from the `240228__ntdata_*__cgreWTgates.csv` files after pseudocell-count-weighted protein-sequence aggregation. The proportion plot uses 50 common bins on the original, non-WT-aligned scale. Within each landscape, bin counts are divided by its total sequence count, so its bars sum to 100%. The archived count plot retains absolute sequence counts.

The observed minimum for natural cgreGFP is 590 (2.77085 in log10 units), shared by 7,814 records. The original pooled minimum and maximum are approximately 1.69 and 4.60 log10 units. A density curve can extend beyond observed bounds because of smoothing. The different lower limits and control values warrant checking calibration before interpreting differences as biological.

## Exploratory rescaling to the natural cgreGFP WT

![WT-aligned counts](../results/cgre_peak_fluorescence_distributions/cgre_peak_fluorescence_counts_wt_aligned.png)

[WT-aligned count PDF](../results/cgre_peak_fluorescence_distributions/cgre_peak_fluorescence_counts_wt_aligned.pdf) · [WT-aligned density](../results/cgre_peak_fluorescence_distributions/cgre_peak_fluorescence_wt_aligned.png) · [Exact control values and factors](../results/cgre_peak_fluorescence_distributions/wt_alignment_factors.csv)

For each artificial input file, multiply brightness by **natural cgreGFP WT brightness / that file's `wt_ctrl_cgre_wt` brightness**. The natural WT reference is 31,398.87. This produces a file-specific additive shift in log10 space. Natural cgreGFP remains unchanged.

This is an exploratory single-control normalization, not a validated assay recalibration. It cannot resolve background offsets, censoring or nonlinear assay differences. **Existing training datasets and transferability experiments have not been rescaled or rerun.** Results here describe a plotting transformation only.

## Reproduce these figures

From the repository root, after preparing `baseline_v1` and installing the project dependencies:

```bash
python scripts/plot_dataset_sequence_counts.py
python scripts/plot_all_gfp_sequence_identity.py
python scripts/plot_cgre_cleaned_aa_distributions.py  # expanded 240228 AA source
python scripts/plot_cgre_peak_fluorescence_distributions.py
python scripts/plot_natural_gfp_distributions.py
```

The scripts use the versioned raw data and reference FASTA plus the locally generated canonical table. No model training is needed.
