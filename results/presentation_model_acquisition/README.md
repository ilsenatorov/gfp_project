# Slide material: model decomposition and acquisition

## Slide 1 — Does splitting dark and bright variants improve prediction?

**Idea:** classify the fluorescence regime, then predict fluorescence within that regime.

- Tested exact-floor hurdles; two-Gaussian low/high gates; non-Gaussian KDE-valley splits.
- Tested shared, jointly trained CNN/MLP heads and separate classifier/regression experts; hard selection and probability-weighted predictions.
- Compared Linear/Ridge, MLP, CNN and XGBoost using OHE, ESM-2 or ProteinBERT where implemented.
- **Mixed success:** cgre gated Linear R² improved **0.596 → 0.776**, but direct CNN remained stronger (**0.910**). CNN floor hurdle improved only **2/5 landscapes**; broader Gaussian gate improved only **1/5**.
- **Failure diagnosis:** separate cgre MLP classifiers collapsed in **2/5 seeds**. In the other three, soft routing gained only **+0.004 R²** and lost **0.002–0.004 Spearman**. The low-fluorescence expert did not resolve fine variation (within-low R² ≈ 0).
- **Conclusion:** useful for some simpler models; no consistent improvement over direct CNN. Bimodal labels alone do not justify adding a classifier.

[Spearman figure](../classification_regression_overview/spearman_delta_overview.png) · [R² figure](../classification_regression_overview/r2_delta_overview.png) · [Full evidence](../classification_regression_overview/REPORT.md)

**Gaussian mixtures:** 1–4 components were fitted to fluorescence distributions; AIC/BIC preferred four among those tested. This was a histogram model, not a sequence-to-fitness predictor, and does not prove four biological states. The two-component mixture was additionally used to define a classifier boundary.

[Mixture-fit figure](../cgre_peak_mixture_analysis/mixture_analysis.png)

## Slide 2 — Does smart acquisition beat random sampling?

**Design:** cgreGFP and amacGFP; CNN with MC dropout and a 10-model MLP ensemble; 3 seeds; 10 rounds × 96 labels; matched initial sets/pools and frozen tests. cgre training grew from 245 to 1,205 records: this is a small-data AL benchmark.

**Eight strategies:** random; uncertainty; distance; predicted high/low fitness; uncertainty + high/low fitness; uncertainty + distance. Combined scores use equal-weight percentile ranks.

- Uncertainty: disagreement across 25 dropout predictions or 10 independently initialized MLPs.
- Distance: nearest labelled sequence in the model's hidden representation, not sequence Hamming distance.
- Fitness: model-predicted fluorescence only; true candidate fitness is used retrospectively.

| Final test Spearman | cgreGFP CNN | cgreGFP MLP | amacGFP CNN | amacGFP MLP |
|---|---:|---:|---:|---:|
| Random | 0.747 | 0.633 | 0.632 | 0.551 |
| Distance | 0.267 | 0.650 | 0.625 | 0.555 |
| Uncertainty | 0.484 | 0.617 | 0.222 | 0.542 |
| Uncertainty + distance | 0.037 | 0.624 | 0.022 | 0.541 |

**Findings:** random had the best mean CNN Spearman on both proteins; distance gave MLP only small gains. High/low fitness selection did not improve mean final Spearman over random. Several CNN strategies were unstable across seeds; uncertainty + distance was nearly uncorrelated with test fitness.

**Diagnostics:** uncertainty–error Spearman averaged across strategies/rounds was 0.113 (cgre CNN), −0.144 (cgre MLP), 0.159 (amac CNN), 0.102 (amac MLP). Uncertainty was therefore not a reliable error proxy. For amac MLP, high-fitness selection enriched the operational bright fraction to 92%, versus 75% for random; distance increased mean within-batch Hamming diversity from 5.80 to 8.09 residues. These composition changes are associations, not proof of the cause of performance differences.

**Decision:** retain random as the benchmark; investigate distance for MLP and uncertainty reliability before relying on uncertainty-based CNN acquisition. Three seeds and CNN training instability limit strong claims about strategy superiority. The amac report also records slight differences in CNN round-0 metrics between independently trained arms.

[Spearman PNG](acquisition_final_spearman.png) · [Spearman PDF](acquisition_final_spearman.pdf) · [R² PNG](acquisition_final_r2.png) · [R² PDF](acquisition_final_r2.pdf)

[cgre learning curves](../cgre_active_learning_seed42_44/figures/learning_curves/spearman.png) · [amac learning curves](../amac_active_learning_seed42_44/figures/learning_curves/spearman.png)

## Scope

These summarize historical completed experiments with their frozen datasets and protocols; they are not reruns using the recently corrected artificial-peak AA dataset. Acquisition benchmarks are within-protein experiments, not the new smarter-source transfer experiment.

[Class/reg evidence table](../classification_regression_overview/metric_evidence.csv) · [cgre AL results](../cgre_active_learning_seed42_44/REPORT.md) · [amac AL results](../amac_active_learning_seed42_44/REPORT.md) · [Figure script](../../scripts/plot_acquisition_slide.py)
