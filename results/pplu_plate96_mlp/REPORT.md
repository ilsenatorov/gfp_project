# MLP transfer to ppluGFP: 96-sequence plates

Each point is a fresh MLP fit after adding one 96-sequence random plate; ribbons are SD over seeds 42–46. Evaluation uses frozen test sets. The figure includes every completed point; incomplete trajectories are not extrapolated.

![Spearman learning curves](pplu_plate96_spearman.png)

The pplu-only trajectory and the 14,709-cgre reference are complete through 1,920 added sequences. The reduced-source exploratory trajectories are excluded from this final figure.

The table `summary.csv` contains Spearman, Pearson, R², RMSE, MAE and Wasserstein distance for both frozen cgreGFP and ppluGFP tests.
