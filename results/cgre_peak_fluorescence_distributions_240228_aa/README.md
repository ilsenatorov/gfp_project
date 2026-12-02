# cgreGFP fluorescence distributions from expanded 240228 AA data

The artificial landscapes use `log_brightness` directly from
`data/processed/additional_proteins/240228_aadata_new-cgres-err1.csv`. After
removing one exact duplicate genotype, the displayed counts are cgre132
4,267, cgre1338 8,934, cgre4111
8,214, cgre9708 4,180, and pooled Minis
4,725. Natural cgreGFP uses the canonical amino-acid-level
`target_log10` records in `data/processed/baseline_v1/sequences.csv`.

No additional aggregation, logarithm or post-hoc WT shift is applied. Every row
was checked to satisfy `log_brightness = log10(brightness)`. This expanded file
is the project source selected for future artificial-peak and Minis analyses.
Existing model reports retain their recorded `baseline_v1` inputs and must be
rerun before their numerical results can be described as using this source.
