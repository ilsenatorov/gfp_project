# Audit of `additional_prots.csv`

## What this file is

The file is a **designed experimental panel of 264 sequences**, not a training landscape and not a random sample from sequence space. It contains 60 amacGFP, 96 cgreGFP and 108 ppluGFP variants. `full_seq` and `aa_genotype_native` identify each designed protein; `fiji_value` is the available experimental image-analysis readout.

`aubin_fitness` and `katya_fitness` must not be treated as measured labels. They are two pre-existing model scores. The companion `cgre_black_dots.csv` contains exact 0-1 min-max versions of these columns, while its `labels` field follows `fiji_value` closely. The repository does not contain the script or checkpoint that generated either model score, so their architecture and training provenance cannot be verified from this file alone.

## Panel composition and distance from WT

- **amacGFP:** 60 sequences; 12 each at 6, 12, 18, 24 and 30 substitutions from amacGFP WT.
- **cgreGFP:** 96 sequences; 12 each at 6, 12, 18, 24, 30, 36, 42 and 48 substitutions from cgreGFP WT.
- **ppluGFP:** 108 sequences; 12 each at 6, 12, 18, 30, 36, 42 and 48 substitutions, plus 24 sequences at distance 24. Twelve distance-24 rows have blank `distance`/model-score fields, but direct sequence comparison confirms 24 substitutions.

For all 264 records, the number of substitutions in `aa_genotype_native` equals direct Hamming distance from the corresponding WT sequence. Therefore `distance` means distance from each protein's own WT.

The constructs occupy three 96-well plates: plate 1 has 48 amac + 48 pplu, plate 2 has 12 amac + 24 cgre + 60 pplu, and plate 3 has 72 cgre. 14 cgre constructs exactly match named reference peaks: cgre1338, cgre9708, cgre4111 (three members of the four-large-peak set), plus cgre2880, cgre3224, cgre121, cgre575, cgre626, cgre83, cgre985, cgre13, cgre911, cgre1414, cgre567 from the Mini set. The panel was therefore deliberately assembled across proteins, WT distances and selected peak centers; it is not representative of their natural frequency in a landscape.

![Composition and distance](composition_and_wt_distance.png)

## Are Aubin values within the measured distributions?

Mostly no. Relative to the canonical measured log10-fluorescence distributions:

| Protein | Aubin-scored rows | Aubin range | Measured range | Above measured maximum |
|---|---:|---:|---:|---:|
| amac | 60 | 4.030–4.895 | 2.771–4.236 | 83.3% |
| cgre | 96 | 4.509–6.102 | 2.771–4.603 | 93.8% |
| pplu | 96 | 4.264–4.679 | 2.771–4.522 | 62.5% |

For cgreGFP, 90/96 Aubin scores exceed the natural cgreGFP maximum; 83/96 also exceed the maximum across the current cleaned natural/peak/Minis descriptive data (4.749). These are extrapolated model outputs, not evidence that the proteins truly have fluorescence above the measured landscapes.

![Aubin distribution comparison](aubin_vs_measured_distribution.png)

## Does the experiment support the Aubin predictions?

No. Aubin score rises strongly with mutational distance, whereas `fiji_value` generally declines. The retrospective correlations are:

| Protein | Aubin vs Fiji Spearman | WT distance vs Aubin Spearman | WT distance vs Fiji Spearman |
|---|---:|---:|---:|
| amac | -0.577 | +0.915 | -0.667 |
| cgre | -0.576 | +0.905 | -0.695 |
| pplu | -0.505 | +0.656 | -0.714 |

The directions are consistently wrong for a fitness predictor: the Aubin prediction increases as variants move farther from WT, while the experimental Fiji readout decreases. This is strong evidence of extrapolation failure on this deliberately distant panel.

![Distance trends](distance_prediction_and_measurement.png)

The experimental readout is not calibrated to the canonical log10 fluorescence scale in the files provided. It can rank these assayed constructs, but it should not be overlaid numerically on the standard fluorescence distributions without the missing Fiji-to-fluorescence calibration.

## Reproduce

```bash
python scripts/analyze_additional_proteins.py
```
