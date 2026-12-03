# cgreGFP fluorescence distributions from cleaned AA data

The four large artificial peaks use `log_brightness` directly from
`data/raw/231118_aadata__cgre132-1338-9708-4111_clean.csv`. The pooled Minis use
`log_brightness` directly from `data/raw/231118_aadata__cgre12minis_clean.csv`.
Natural cgreGFP uses the canonical amino-acid-level `target_log10` records in
`data/processed/aa/baseline_v1/sequences.csv`.

No nucleotide-level aggregation, additional logarithm, or post-hoc WT shift is
applied. The cleaned Minis file reports `wt_ctrl_cgre_wt = 4.49691401841976`,
which matches `log10` of natural cgreGFP WT exactly. Thus all displayed values
are already on the common cgreGFP-WT-aligned scale.
