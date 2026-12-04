# Large-budget WT versus mixture

Values are mean ± SD across five seeds. The metric in the main comparison is Spearman correlation. The black-dot run has completed CPU models below; its CNN jobs are still pending.

## Black-dot mixture: 19,613-scale matched budgets

| Target | Aubin: WT vs mixture | Linear: WT vs mixture | MLP: WT vs mixture |
|---|---:|---:|---:|
| cgre132 | 0.687 ± 0.047 vs **0.711 ± 0.084** | **0.795 ± 0.002** vs 0.778 ± 0.005 | 0.850 ± 0.001 vs **0.857 ± 0.004** |
| cgre1338 | **0.641 ± 0.005** vs 0.616 ± 0.001 | **0.597 ± 0.003** vs 0.570 ± 0.001 | **0.642 ± 0.002** vs 0.585 ± 0.027 |
| cgre4111 | 0.594 ± 0.045 vs **0.628 ± 0.003** | **0.639 ± 0.003** vs 0.604 ± 0.001 | **0.674 ± 0.005** vs 0.604 ± 0.051 |
| cgre9708 | 0.099 ± 0.103 vs **0.725 ± 0.002** | **0.667 ± 0.002** vs 0.663 ± 0.003 | 0.736 ± 0.003 vs **0.744 ± 0.008** |

The exact target-specific mixture budgets are 19,613, 17,176, 17,752 and 19,613 training sequences respectively; WT uses the same budget in each comparison.

## No-black-dot mixture: maximum matched budgets

This earlier run includes the other three artificial peaks plus all 11 Minis, but no cgre black dots. It includes the CNN and therefore gives the direct CNN/MLP comparison requested for slides.

| Target | CNN: WT vs mixture | MLP: WT vs mixture |
|---|---:|---:|
| cgre132 | 0.839 ± 0.005 vs **0.853 ± 0.004** | 0.850 ± 0.001 vs **0.850 ± 0.008** |
| cgre1338 | **0.641 ± 0.010** vs 0.560 ± 0.010 | **0.643 ± 0.003** vs 0.611 ± 0.023 |
| cgre4111 | **0.683 ± 0.003** vs 0.660 ± 0.008 | **0.677 ± 0.003** vs 0.657 ± 0.008 |
| cgre9708 | 0.712 ± 0.007 vs **0.744 ± 0.008** | 0.736 ± 0.003 vs **0.743 ± 0.013** |

The no-black mixture budgets are 19,613, 17,109, 17,685 and 19,613. Pearson and R² tables are in the [no-black report](../peak_extended_transfer_seed42_46/RESULT_TABLES.md).
