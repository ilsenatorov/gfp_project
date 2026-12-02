# Audit of the designed-protein panel and calibrated fitness

## What the upload adds

`predictions.csv` contains exactly the same 264 designed constructs, in the same order, as `additional_prots.csv`. It adds `fiji_library_values`, `rescaled`, and `fraction_nonextant`; every pre-existing column is unchanged.

The same 264 sequences also form the black-dot panel in `cgre_black_dots.csv`. Its 0–1 `labels` are a within-protein affine normalization of `fiji_library_values`; rankings are identical. `rescaled` is the final fitness after alignment to cgre WT controls and is the target to use with the WT-aligned landscape datasets.

All 264 panel sequences are unique. 12 already occur exactly in the current natural/peak/Minis tables, so **252 are new sequence measurements** relative to those tables.

| Protein | Sequences | WT-distance design |
|---|---:|---|
| amacGFP | 60 | 12 each at 6, 12, 18, 24 and 30 mutations |
| cgreGFP | 96 | 12 each at 6, 12, 18, 24, 30, 36, 42 and 48 mutations |
| ppluGFP | 108 | 12 each at 6, 12, 18, 30, 36, 42 and 48; 24 at distance 24 |

![Composition and distance](composition_and_wt_distance.png)

## Is `rescaled` on the existing fitness scale?

Yes. It uses the same WT-aligned log10-fluorescence coordinate as the current natural amacGFP, cgreGFP and ppluGFP targets.

| Protein | Rows | Rescaled range | Existing natural range | Below old floor | Above old maximum |
|---|---:|---:|---:|---:|---:|
| amac | 60 | 2.678–4.178 | 2.771–4.236 | 24 | 0 |
| pplu | 108 | 2.537–4.323 | 2.771–4.522 | 65 | 0 |
| cgre | 96 | 2.771–4.508 | 2.771–4.603 | 0 | 0 |

No value exceeds the existing protein-specific maximum. The 24 amac and 65 pplu values below 2.771 are a dark-end processing difference: the old landscape target is clipped at 2.770852, while this file retains lower calibrated values (amac minimum 2.678; pplu minimum 2.537). Joint training needs one documented floor/censoring policy.

Twelve exact cgre sequences are independently measured in the expanded peak/Minis AA table. Across these anchors, `rescaled` versus the AA-table fitness has Pearson r = 0.776, Spearman ρ = 0.522, MAE = 0.090, and RMSE = 0.117 log10 units. This supports a shared scale, with normal cross-assay/batch variation.

![Calibrated fitness distributions](rescaled_fitness_distributions.png)

## Recommended use

Use `rescaled` as experimental fitness. Do not use raw `fiji_value`, the 0–1 black-dot `labels`, or `aubin_fitness`/`katya_fitness` as the target for the WT-aligned models.

First keep this deliberately selected, distant panel as an external challenge set. For an augmented-training dataset, add the 252 non-overlapping sequences to training, reconcile the 12 duplicate cgre measurements with an explicit replicate policy, preserve every frozen test, and retain assay/batch provenance. Do not randomly split this small designed panel across train and test.

## Existing model scores

`aubin_fitness` and `katya_fitness` are old model predictions, not observations. The Aubin score rises with distance from WT while the experimental readout falls, showing extrapolation failure on this panel.

![Aubin score comparison](aubin_vs_measured_distribution.png)

![Distance trends](distance_prediction_and_measurement.png)

## Reproduce

```bash
python scripts/analyze_additional_proteins.py
```
