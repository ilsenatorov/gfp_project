# Unscaled and calibrated peak measurements

Original AA tables supplied by the collaborator via Anastasia (December 2026). Files are preserved unchanged.

- **`brightness`: unscaled brightness.**
- **`2018_gates`: rescaled brightness**, according to the collaborator; not an unscaled gate index.
- These values are not already log10-transformed.
- Remove manually added controls before analysis: exclude rows where **either `gene` or `aa_genotype` starts with `wt_ctrl`**. In these copies the identifiers occur in `aa_genotype`. Each file contains 17 such rows.

| File | Landscape | Rows after removing controls |
|---|---|---:|
| [240228__aadata_cgre132_c075-genotypes__err1__cgreWTgates.csv](240228__aadata_cgre132_c075-genotypes__err1__cgreWTgates.csv) | cgre132 | 4,267 |
| [240228B__aadata_cgre1338_c075-genotypes__err1__cgreWTgates.csv](240228B__aadata_cgre1338_c075-genotypes__err1__cgreWTgates.csv) | cgre1338 | 8,934 |
| [240228__aadata_cgre4111_c075-genotypes__err1__cgreWTgates.csv](240228__aadata_cgre4111_c075-genotypes__err1__cgreWTgates.csv) | cgre4111 | 8,214 |
| [240228__aadata_cgre9708_c075-genotypes__err1__cgreWTgates.csv](240228__aadata_cgre9708_c075-genotypes__err1__cgreWTgates.csv) | cgre9708 | 4,180 |
| [240228__aadata_cgre12minis_c075-genotypes__err1__cgreWTgates.csv](240228__aadata_cgre12minis_c075-genotypes__err1__cgreWTgates.csv) | 11 usable Minis | 4,726 |

Counts are rows, before deduplicating genotypes. The approved merged dataset remains [240228_aadata_new-cgres-err1.csv](../../../processed/aa/240228_aadata_new-cgres-err1.csv), using `log_brightness`. Do not silently replace labels in historical experiments.

[Matched rank-normalization experiment and raw/rescaled rank audit](../../../../results/peak_rank_normalized_seed42_44/REPORT.md). The exact calibration code and coefficients remain unconfirmed.
