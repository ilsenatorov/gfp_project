# cgreGFP: classify low/high, then regress within each group

**Status: complete, all five seeds (42–46).** The experiment used five CPU jobs in Condor DAG `121299` and the standard frozen cgreGFP split: 14,709 training, 4,903 validation and 4,904 test sequences.

## Conclusion

This classifier–regressor is **not recommended as the main predictor**. Its classifier succeeds in three seeds and collapses in two, while ordinary direct MLP regression is stable in all five. In the three successful seeds, soft routing changes R² by only **+0.004 on average** relative to direct regression. Hard routing is consistently worse by **−0.023 R²** even when classification succeeds.

The failure is primarily in **classification/routing**:

- Seeds 44 and 46, **2/5 runs (40%)**, converge to an almost constant `high` prediction. Their validation BCE remains near `ln(2) = 0.693`, test ROC-AUC is approximately 0.50, and all 2,361 low test variants are sent to the high expert.
- In seeds 42, 43 and 45, classification is strong: ROC-AUC 0.980–0.982, balanced accuracy 0.945–0.947, and only 259–269 of 4,904 test records are misrouted.
- The high-fluorescence regressor is stable in **5/5** runs: within-high R² is 0.584–0.612.
- The low-fluorescence regressor is also numerically stable, but it resolves little ordering within the narrow low group: within-low R² is −0.020 to 0.030 and Spearman is 0.155–0.192 in **5/5** runs. This is a persistent limitation, not a seed-specific collapse.
- With the true low/high class supplied only as an oracle diagnostic, combined R² is 0.966 ± 0.001 in every seed. Thus the experts capture the large difference between modes; unreliable learned routing prevents the deployable model from realizing that potential.

## Exact implementation

### Low/high definition

The boundary is computed once from **training fluorescence only**. A Gaussian KDE with Scott bandwidth is fitted to the 14,709 training labels. The minimum between its two highest prominent modes is **3.6607 log10 fluorescence**. This produces:

| Split | Low | High | Total |
|---|---:|---:|---:|
| Training | 6,903 | 7,806 | 14,709 |
| Validation | 2,328 | 2,575 | 4,903 |
| Frozen test | 2,361 | 2,543 | 4,904 |

The threshold is stable from 3.652 to 3.663 when KDE bandwidth is changed from 0.8× to 1.2× Scott bandwidth. It is an operational boundary between observed modes, not a biologically validated functional threshold and not a Gaussian-mixture boundary.

![Training-only KDE threshold](training_threshold.png)

### Networks and fitting

Four **independent** positional-one-hot MLPs are fitted in every seed:

1. classifier for `low` versus `high`;
2. low expert trained only on true-low records;
3. high expert trained only on true-high records;
4. direct regression comparator trained on all records.

Each network receives a flattened positional one-hot representation of the 235-residue sequence: 20 amino-acid channels per position, plus the zero-valued terminal position retained for compatibility with the Aubin implementation. Its architecture is `4,720 inputs → 64 ReLU units → 1 output`. The networks do not share weights or a backbone.

The classifier minimizes binary cross-entropy with logits on all training records. Its checkpoint minimizes validation BCE. Each expert minimizes MSE within its corresponding true validation group. Direct regression minimizes MSE across all records. All use Adam (`lr=0.001`, `eps=1e-7`), batch size 32, at most 30 epochs and patience 10. Original log10 targets are used without target normalization, class weighting, output clipping or test-driven selection.

Let `p = sigmoid(classifier(sequence))`, with expert outputs `f_low` and `f_high`:

- **Hard:** `f_low` if `p < 0.5`, otherwise `f_high`.
- **Soft:** `(1 − p) × f_low + p × f_high`.
- **Oracle diagnostic:** selects an expert using the true test class. It is not a usable predictor.
- **Direct:** the matched single MLP trained on the full training set.

## Results

![Overall comparison](comparison.png)

| Method | Pearson | Spearman | R² | RMSE |
|---|---:|---:|---:|---:|
| Direct MLP | 0.934 ± 0.001 | 0.889 ± 0.001 | 0.872 ± 0.001 | 0.275 ± 0.001 |
| Hard routing | 0.738 ± 0.254 | 0.736 ± 0.189 | 0.342 ± 0.695 | 0.547 ± 0.340 |
| Soft routing | 0.767 ± 0.234 | 0.770 ± 0.160 | 0.594 ± 0.387 | 0.444 ± 0.237 |
| Oracle diagnostic | 0.983 ± 0.000 | 0.894 ± 0.002 | 0.966 ± 0.001 | 0.141 ± 0.001 |

The large hard/soft standard deviations are caused by the two collapsed classifiers, not by unstable direct regression or high-expert fitting.

### Which component fails, and how often?

| Seed | Classifier outcome | ROC-AUC | Balanced accuracy | Misrouted test records | Soft R² | Direct R² |
|---:|---|---:|---:|---:|---:|---:|
| 42 | Successful | 0.980 | 0.945 | 269 / 4,904 | 0.872 | 0.874 |
| 43 | Successful | 0.981 | 0.946 | 261 / 4,904 | 0.879 | 0.871 |
| 44 | **Collapsed: all high** | 0.500 | 0.500 | 2,361 / 4,904 | 0.176 | 0.872 |
| 45 | Successful | 0.982 | 0.947 | 259 / 4,904 | 0.879 | 0.873 |
| 46 | **Collapsed: all high** | 0.500 | 0.500 | 2,361 / 4,904 | 0.164 | 0.872 |

The collapsed classifier checkpoints occur at epochs 1 and 2, whereas the successful classifier checkpoints occur at epochs 16–21. This is an optimization collapse under the present initialization/training recipe; the evidence does not justify attributing it to the biological threshold itself.

The regression experts do not show analogous run-level collapse. In fact, selecting them with the true group label is consistently excellent. However, the low class has a narrow fluorescence range, so a low RMSE around 0.17 coexists with R² near zero: the expert predicts the low level but not fine differences among low variants.

## Difference from previous classification–regression implementations

| Implementation | Boundary | Predictors | Training | Output |
|---|---|---|---|---|
| Measurement-floor hurdle | Exact assay floor versus measurable fluorescence | Classifier + one above-floor regressor, sharing the neural representation in the neural version | Joint BCE + conditional MSE | Floor/conditional-regression probability mixture |
| Two-GMM gate | Intersection of two Gaussians fitted to training labels | Shared CNN with classifier, low expert and high expert; linear version uses logistic/Ridge models | Joint loss for CNN | Probability mixture of two experts |
| **Current KDE-valley MLP** | Non-parametric valley between the two main training-label modes | Four fully separate OHE MLPs: classifier, low expert, high expert, direct control | Independently optimized and checkpointed | Hard and soft two-expert routing |

The current experiment directly tests the proposed idea “first decide dark/bright, then regress within that region” without assuming Gaussian components and without a CNN. It also isolates the components better than the shared models: because experts are stable while the classifier alone collapses, we can identify routing as the run-level failure.

Compared with earlier results, the conclusion is consistent: soft probability weighting is safer than hard routing, but a classification boundary does not reliably improve a strong direct nonlinear predictor. The earlier floor-hurdle CNN was close to its direct CNN, and the GMM-gated CNN was inconsistent across landscapes. Here the direct OHE MLP is again the dependable default.

## Decision

Use the direct MLP or CNN for the main predictor and active-learning pipeline. Keep this experiment as a documented negative result and diagnostic demonstration. A future retry would need explicit anti-collapse safeguards—minimum training duration, monitored balanced accuracy, multiple classifier restarts or a jointly trained shared representation—but the small +0.004 R² gain in successful runs does not currently justify prioritizing that work over acquisition-function development.

[Implementation](../../scripts/hurdle_predictor/valley_mlp.py) · [Frozen protocol](protocol.json) · [All seeded metrics](all_metrics.csv) · [Classifier and expert diagnostics](classifier_and_experts.json)

[Seed 42 diagnostics](diagnostics_seed42.png) · [Seed 43](diagnostics_seed43.png) · [Seed 44](diagnostics_seed44.png) · [Seed 45](diagnostics_seed45.png) · [Seed 46](diagnostics_seed46.png)
