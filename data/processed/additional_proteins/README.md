# Additional and artificial cgreGFP data

## Selected artificial-landscape source

`240228_aadata_new-cgres-err1.csv` is the selected amino-acid-level source for
new analyses of the four large artificial peaks and the 11 Minis landscapes.
It contains 30,321 rows and 30,320 unique `(gene, aa_genotype_native)` records;
the duplicated `cgre83 P4T:E5G` row has an identical brightness target and is
deduplicated by the plotting/preprocessing code.

| Landscape group | Unique genotypes |
|---|---:|
| cgre132 | 4,267 |
| cgre1338 | 8,934 |
| cgre4111 | 8,214 |
| cgre9708 | 4,180 |
| 11 Minis, pooled | 4,725 |

`brightness` is linear fluorescence and `log_brightness` is exactly
`log10(brightness)` for every row. The file SHA-256 is
`5b55a4d0849fbbc7eeaaf92c6a9ac1d9c6a246ff4688a59690b28cb09b1678b2`.

This file is an expanded, reprocessed dataset rather than a concatenation of
the older `231118_*_clean.csv` tables. After excluding WT-control rows from the
older Minis table, 22,157 unique landscape/genotype pairs are shared, 8,163
occur only in this selected file, and 1,529 occur only in the older files.
Shared targets are on the same log10 scale but are not always identical.
Therefore the old and new tables must not be concatenated.

Existing published result folders record `baseline_v1` as their input and have
not silently been relabelled. They remain reproducible historical results. New
artificial-peak/Minis analyses should use this file explicitly; numerical model
results must be rerun before being reported as results from the selected source.

## Designed validation panel

`additional_prots.csv` is a separate 264-construct amac/cgre/pplu validation
panel. Its `fiji_value` is an image-derived assay and is not directly
interchangeable with `log_brightness`. See the
[complete audit](../../../results/additional_proteins_audit/REPORT.md).
