# Classification + regression for GFP fluorescence: complete evidence report

## Executive conclusion

We tested classification–regression repeatedly because the fluorescence distributions contain a dark mode and a bright mode. The idea is scientifically reasonable: first estimate whether a sequence is functional/bright, then predict its fluorescence in the appropriate regime.

The experiments do **not** show that this idea never works. They show something more specific:

> Classification–regression can add useful nonlinearity to a simple linear or tree model, but it does not consistently improve our strongest CNN predictor and introduces an additional classifier/routing failure mode. It is therefore not the default model for the active-learning pipeline.

This conclusion comes from exact-floor and broader low/high definitions; linear, XGBoost, MLP and CNN predictors; ESM-2, ProteinBERT and positional OHE representations; shared and separate architectures; hard and soft routing; five landscapes and frozen test sets.

![Consolidated R2 evidence](r2_delta_overview.png)

Blue cells mean classification–regression improved R² over its matched direct model. Pink cells mean it was worse. Panel B shows the separate KDE-valley MLP experiment seed by seed.

![Consolidated Spearman evidence](spearman_delta_overview.png)

The Spearman panel asks the complementary ranking question: does classification–regression order sequences more correctly, even when its numerical fluorescence errors do not improve? The answer remains model-dependent. In particular, a better distributional split or R² does not guarantee better ranking within a mode.

The main Spearman findings strengthen the decision:

- The exact-floor ESM-2 Ridge hurdle improves Spearman slightly on four landscapes and is unchanged on cgre132, consistent with its R² improvement but with small ranking gains of at most +0.007.
- The OHE CNN hurdle changes Spearman by only +0.001 on cgreGFP and cgre4111 and approximately zero on cgre1338, while decreasing it by 0.029 on cgre132 and 0.044 on cgre9708.
- OHE XGBoost improves R² on all five landscapes, but improves Spearman only on cgre1338 (+0.005). Its R² gains mostly reflect better numerical calibration rather than better sequence ranking.
- The GMM-gated Linear model improves cgre4111 R² by +0.092 while decreasing Spearman by 0.016. Conversely, its largest ranking gain is cgre9708 (+0.030), where R² decreases slightly. The two objectives can therefore move in opposite directions.
- In the three non-collapsed KDE-valley MLP seeds, soft routing still decreases Spearman slightly (−0.002 to −0.004). Seeds 44 and 46 lose approximately 0.29–0.30 because their classifiers collapse.

[Machine-readable R² and Spearman values](metric_evidence.csv) · [R²-only compatibility table](r2_evidence.csv)

## Why we tried it

Natural cgreGFP has a large point mass at the assay floor: 31.5% of its development records have exactly the minimum measured fluorescence. The artificial landscapes differ strongly: the corresponding fractions range from about 1% to 14%. A single MSE regressor must simultaneously model the floor, the transition between modes and continuous fluorescence above it.

The distribution audit nevertheless showed that `dark versus bright` is not literally a clean two-Gaussian biological system. Among one to four fitted Gaussian components, AIC and BIC selected four for every landscape. The assay floor is also a discrete spike, which an ordinary Gaussian only approximates. We therefore treated low/high boundaries as predictive engineering choices and always estimated them from training labels only.

[Distribution and mixture analysis](../cgre_peak_mixture_analysis/REPORT.md)

## The three architectures we tested

### 1. Exact-floor soft hurdle

A classifier predicts `p`, the probability that fluorescence is measurable rather than exactly at the assay floor. A conditional regressor is trained only on measurable records:

`prediction = (1 − p) × floor + p × conditional_prediction`.

We implemented this with ESM-2 Ridge/logistic models, ESM-2 and ProteinBERT MLPs, XGBoost on three representations, and a shared OHE CNN. In the neural version the classifier and regressor share a backbone and train jointly with BCE plus conditional MSE.

### 2. Broader two-expert gate

A training-only two-component GMM defines low and high groups. A classifier predicts `p_high`; separate low and high regression experts produce:

`prediction = (1 − p_high) × low_prediction + p_high × high_prediction`.

We tested a jointly trained shared CNN and a fully linear logistic/Ridge implementation.

### 3. Separate KDE-valley classifier and experts

A non-parametric KDE valley defines the low/high boundary without assuming two Gaussian components. Four independent positional-OHE MLPs are trained: classifier, low expert, high expert and matched direct regressor. We tested both hard routing and probability-weighted soft routing. An oracle diagnostic uses the true class only to determine whether failure comes from routing or regression.

[Detailed separate-MLP report](../valley_mlp_cgre_seed42_46/REPORT.md)

## Results by experiment

### Exact-floor hurdle with ESM-2 Ridge

The soft hurdle improved R² over direct Ridge on all five landscapes. The largest gains were cgreGFP, 0.435 → 0.509, and cgre4111, 0.338 → 0.394. Hard routing was always worse than soft routing.

This establishes that classification–regression can help a relatively simple predictor. It did not establish the best model: even after improvement, these R² values were well below the direct OHE CNN on the same landscapes. The repeated seeds are deterministic Ridge/logistic fits and must not be interpreted as independent training replicates.

[ESM-2 Ridge hurdle report](../hurdle_esm_ridge_seed42_46/REPORT.md)

### Shared neural exact-floor hurdle

The ESM-2 MLP hurdle improved only cgre1338 and cgre4111 and was worse on the other three landscapes. The OHE CNN hurdle showed the same 2/5 pattern:

| Landscape | Direct CNN R² | Floor-hurdle CNN R² | ΔR² |
|---|---:|---:|---:|
| cgreGFP | 0.910 | 0.907 | −0.003 |
| cgre132 | 0.676 | 0.665 | −0.011 |
| cgre1338 | 0.444 | 0.449 | +0.005 |
| cgre4111 | 0.728 | 0.741 | +0.013 |
| cgre9708 | 0.625 | 0.589 | −0.037 |

For cgre132 and cgre9708, fewer than 1% of records are at the floor. Their classifiers therefore have too few floor examples and balanced accuracy is approximately 0.5 despite apparently acceptable ROC-AUC. For cgre1338 and cgre4111, the floor classifiers are also weak. Only natural cgreGFP provides a large, learnable floor class, but its strong direct CNN already captures most available signal.

[Shared neural hurdle report](../hurdle_neural_seed42_46/REPORT.md)

### Representation and XGBoost comparison

The broader predictor study tested the same soft floor hurdle with ESM-2, ProteinBERT and OHE representations:

| Model and representation | Landscapes improved | Main interpretation |
|---|---:|---|
| ESM-2 MLP | 2/5 | Small, inconsistent changes |
| ProteinBERT MLP | 3/5 | Representation-dependent; no consistent advantage |
| ESM-2 XGBoost | 0/5 | Hurdle consistently worse |
| ProteinBERT XGBoost | 2/5 | Small mixed effects |
| OHE XGBoost | 5/5 | Useful nonlinear augmentation; +0.106 R² on cgreGFP and +0.052 on cgre4111 |
| OHE CNN | 2/5 | Strong direct model usually remains preferable |

OHE XGBoost is the clearest positive classification–regression result. Even there, direct CNN remains substantially stronger for cgreGFP (0.910 versus 0.743 hurdle XGBoost) and cgre4111 (0.728 versus 0.486). Hurdle OHE XGBoost is best among these tested models for cgre9708 (R² 0.672), so the approach remains useful as a model-specific option rather than a universal architecture.

[Complete representation/predictor study](../cgre_predictor_study/REPORT.md)

### Broader GMM gate

Increasing the number of low-class examples did not solve the problem generally.

| Landscape | Direct CNN R² | GMM-gated CNN R² | Direct Linear R² | GMM-gated Linear R² |
|---|---:|---:|---:|---:|
| cgreGFP | 0.910 | 0.909 | 0.596 | 0.776 |
| cgre132 | 0.676 | 0.573 | 0.569 | 0.562 |
| cgre1338 | 0.444 | 0.454 | 0.235 | 0.256 |
| cgre4111 | 0.728 | 0.434 | 0.427 | 0.519 |
| cgre9708 | 0.625 | 0.592 | 0.579 | 0.568 |

The GMM gate improved Linear on 3/5 landscapes because it made the complete predictor nonlinear. For CNN it improved only cgre1338 and was highly unstable on cgre4111: two of five cgre4111 gate classifiers had balanced accuracy 0.5. A plausible division of the fluorescence histogram was therefore not reliably learnable from sequence and did not add value to a model already capable of nonlinear sequence learning.

[GMM-gated CNN](../gmm_gated_cnn_seed42_46/REPORT.md) · [GMM-gated Linear](../gmm_gated_linear_seed42_46/REPORT.md)

### Separate KDE-valley MLPs

This experiment most clearly localizes the failure:

- classifier collapsed to “all high” in seeds 44 and 46: **2/5 failures**;
- successful classifiers had ROC-AUC 0.980–0.982 and balanced accuracy around 0.946;
- high expert was stable in 5/5 seeds, with within-high R² 0.584–0.612;
- low expert predicted the low level but not fine ordering: within-low R² approximately zero in 5/5 seeds;
- oracle routing achieved R² 0.966 ± 0.001, proving that the two experts work well when the correct group is supplied;
- among the three non-collapsed seeds, soft routing improved direct MLP by only +0.004 R² on average; hard routing was worse by −0.023.

Thus the catastrophic run-level failure is classification/routing. Regression within the low mode is a separate persistent weakness. Eliminating the collapsed seeds would still leave only a negligible improvement over direct MLP.

## Why classification–regression did not become the default

The evidence supports five connected explanations:

1. **The label histogram is not the sequence decision boundary.** Modes visible in fluorescence may overlap strongly in sequence space.
2. **Exact-floor classes are severely imbalanced in several peaks.** With roughly 1% floor records, a classifier can attain high ordinary accuracy while learning no useful minority-class boundary.
3. **Routing errors are expensive.** Selecting the wrong expert moves a prediction to the wrong fluorescence regime; hard routing is therefore consistently riskier than soft weighting.
4. **Strong nonlinear direct models already learn much of the structure.** Gating helps Linear and OHE XGBoost more often than CNN because it supplies nonlinearity those models otherwise lack.
5. **The decomposition adds optimization failure modes.** Shared multi-task losses can compete, while separate classifiers can collapse across initialization seeds. More components do not guarantee better final fluorescence prediction.

## Final decision

For the main predictor and active-learning pipeline, use direct CNN or direct MLP models and compare acquisition functions independently of a fragile gate. Retain OHE XGBoost hurdle as a useful secondary model, especially for cgre9708, and retain the linear gated models as interpretable baselines.

The class+regression work is a valuable negative/conditional result: it demonstrates that bimodality alone is insufficient justification for a routed predictor. Any future claim that it improves prediction must be made per architecture and per landscape against a matched direct model on the same frozen test, with both numerical-error metrics such as R² and ranking metrics such as Spearman, classifier diagnostics and multiple independent seeds.

## Reproducibility index

- [Distribution evidence](../cgre_peak_mixture_analysis/REPORT.md)
- [ESM-2 Ridge exact-floor hurdle](../hurdle_esm_ridge_seed42_46/REPORT.md)
- [Shared MLP/CNN neural hurdle](../hurdle_neural_seed42_46/REPORT.md)
- [Representation, XGBoost and ProteinBERT study](../cgre_predictor_study/REPORT.md)
- [GMM-gated CNN](../gmm_gated_cnn_seed42_46/REPORT.md)
- [GMM-gated Linear](../gmm_gated_linear_seed42_46/REPORT.md)
- [Separate KDE-valley MLPs and component failure analysis](../valley_mlp_cgre_seed42_46/REPORT.md)
- [Script generating the consolidated evidence figure and CSV](../../scripts/summarize_classification_regression.py)
