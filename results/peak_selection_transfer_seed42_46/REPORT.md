# Can nearby source sequences improve prediction of an artificial peak?

Status: submitted; results pending. Condor DAG: `121614` (1 December 2026).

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
