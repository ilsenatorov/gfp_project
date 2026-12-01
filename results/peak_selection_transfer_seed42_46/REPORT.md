# Can nearby source sequences improve prediction of an artificial peak?

Status: complete — all 720 fits finished. Condor DAG: `121614` (1 December 2026).

Each of cgre1338, cgre4111, cgre132 and cgre9708 is evaluated on its original frozen 20% test. Natural cgreGFP is WT. Other means the remaining three artificial landscapes, with equal per-landscape training quotas.

## Comparison

1. WT, random sampling.
2. WT, sequences nearest to the target reference.
3. Other peaks, random sampling.
4. Other peaks, sequences nearest to the target reference.
5. Other peaks, nearest sequences within low/high fluorescence strata, preserving each source landscape’s original training-pool proportions.
6. Same-peak random training, as an in-domain reference.

Distance is the number of differing amino acids across the 235 positions relative to the known target reference sequence. It does not use target fluorescence or target test sequences. Equal-distance ties are shuffled by seed. Distance selection is applied within the same source-landscape quotas as random sampling.

Low/high strata use source-training labels only: the valley between the two strongest prominent Gaussian-KDE modes, if sufficiently deep; otherwise an Otsu split maximizing between-class variance. No Gaussian mixture is fitted. This is a statistical brightness split, not a validated functional/non-functional threshold. The threshold and original high fraction are saved per source landscape. Rounded class quotas preserve source proportions to within one sequence at each prefix. Source labels are assumed already measured; this is retrospective source selection, not active learning.

## Fair comparison and training

- MLP and CNN on OHE; seeds 42–46; 1,000, 2,000 and 2,508 training sequences. Larger budgets contain the smaller ones.
- Exactly the previous random training subsets and frozen tests. Models share subsets within each condition and seed.
- 836 fixed source-validation records, identical across sampling conditions with the same source landscapes; no target-landscape validation in transfer conditions.
- CNN: maximum 100 epochs, at least 30 before stopping, patience 20; best source-validation MSE checkpoint across all trained epochs. AdamW, learning rate 0.0003, weight decay 0.0001, batch size 64. The minimum does not prohibit selecting an earlier checkpoint if it remains best.
- MLP settings unchanged: maximum 30 epochs, patience 10, batch size 32, learning rate 0.001.
- All six conditions use the same revised CNN rule; original published results are preserved separately.
- Figures show mean ± SD across five seeds. Pearson, Spearman and R² are saved; R² axes are limited to −1 to 1, with full values retained in tables.

## Reproduction and outputs

Code: [selection and experiment runner](../../scripts/peak_selection_transfer.py), [CNN trainer](../../scripts/peak_selection_training.py).

```bash
python -m scripts.peak_selection_transfer prepare
condor_submit_dag condor/peak_selection_transfer.dag
python -m scripts.peak_selection_transfer audit
python -m scripts.peak_selection_transfer finalize
```

Prepare runs only once to freeze the protocol. Completed fits resume without recomputation. The DAG runs 240 trajectories (120 CPU MLP, 120 GPU CNN), each with three training budgets, then generates the figures. At most 20 GPU and 40 CPU trajectories from this DAG run concurrently.

Raw checkpoints, source manifests, predictions and training histories: `/data/users/akolchina/gfp_project/peak_selection_transfer_seed42_46/`. Publication figures and tables appear in this report folder after the finalizer completes. No training data or checkpoints are stored in nethome.

[Protocol](protocol.json) · [Selection diagnostics](selection_diagnostics.csv) · [Original random-transfer experiment](../extended_peak_transfer_seed42_46/REPORT.md)

## Main findings

At the maximum matched budget (2,508 sequences), other artificial peaks outperform WT for **two of four targets with CNN on OHE**: cgre132 (Pearson 0.738 versus 0.692) and cgre9708 (0.706 versus 0.617). In both cases, the best other-peak condition preserves source low/high proportions. WT remains better for cgre1338 and cgre4111. For MLP, WT random is the best cross-landscape source for all four targets.

Selecting only the nearest sequences is therefore not a general improvement. Averaged across the maximum-budget manifests, it reduces mean other-peak distance from 16.32 to 14.95 substitutions, but helps CNN transfer clearly only for cgre4111 relative to random other peaks (0.529 versus 0.384); it still remains below WT random (0.722). Brightness stratification matters more for cgre132 and cgre9708.

Correlation and calibration give different conclusions. Several cross-landscape fits have moderate Pearson/Spearman but negative R² because predictions are shifted or compressed on the target fluorescence scale. The CNN stratified-other conditions for cgre132 and cgre9708 retain positive R² (0.509 and 0.435), making them the strongest evidence that other peaks can provide useful calibrated predictions.

The longer CNN training rule resolves the previous cgre4111 same-peak collapse: all five seeds now reach Pearson 0.794–0.824 (mean 0.814 ± 0.012), with selected checkpoints at epochs 61–96. Some cross-domain nearest conditions remain variable, especially cgre9708, so their means should be read together with the SD bars.

### Maximum-budget Pearson comparison

| Target | Model | WT random | Best other-peaks condition | Best other peaks | Same peak |
|---|---|---:|---|---:|---:|
| cgre1338 | MLP | 0.437 | Random | 0.349 | 0.386 |
| cgre1338 | CNN on OHE | 0.563 | Random | 0.399 | 0.564 |
| cgre4111 | MLP | 0.569 | Random | 0.360 | 0.653 |
| cgre4111 | CNN on OHE | 0.722 | Nearest | 0.529 | 0.814 |
| cgre132 | MLP | 0.692 | Random | 0.585 | 0.748 |
| cgre132 | CNN on OHE | 0.692 | Nearest + source strata | **0.738** | 0.833 |
| cgre9708 | MLP | 0.609 | Random / nearest + source strata | 0.499 | 0.812 |
| cgre9708 | CNN on OHE | 0.617 | Nearest + source strata | **0.706** | 0.831 |

Values are means across five seeds. The complete SDs and all three budgets are in the CSV tables and figures.

## Results

![pearson, n=1000](selection_n1000_pearson.png)

![spearman, n=1000](selection_n1000_spearman.png)

![r2, n=1000](selection_n1000_r2.png)

![pearson, n=2000](selection_n2000_pearson.png)

![spearman, n=2000](selection_n2000_spearman.png)

![r2, n=2000](selection_n2000_r2.png)

![pearson, n=2508](selection_n2508_pearson.png)

![spearman, n=2508](selection_n2508_spearman.png)

![r2, n=2508](selection_n2508_r2.png)

▼ marks a mean R² below −1; exact unclipped values remain in the tables.

[Per-seed metrics](per_seed_metrics.csv) · [Summary](summary.csv)
