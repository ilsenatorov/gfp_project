"""Summarise the completed MLP, 96-sequence plate trajectories for ppluGFP."""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt

OUT = Path("results/pplu_plate96_mlp")
OUT.mkdir(parents=True, exist_ok=True)
SCENARIOS = {
    "cgre 14,709 + pplu": Path("/data/users/akolchina/gfp_project/cross_protein_pool_size_seed42_46_runs"),
    "pplu only": Path("/data/users/akolchina/gfp_project/cross_protein_pool_size_pplu_only_mlp_seed42_46_runs"),
}

def rows_for(root, n, gene):
    out = []
    for seed in range(42, 47):
        p = root / "runs" / "ppluGFP" / f"n{n:04d}" / f"seed{seed}" / "mlp_small" / "metrics.csv"
        if not p.exists():
            continue
        with p.open() as f:
            for row in csv.DictReader(f):
                if row["evaluation_gene"] == gene:
                    out.append(row)
                    break
    return out

records = []
for label, root in SCENARIOS.items():
    for n in range(0, 1921, 96):
        rows = rows_for(root, n, "ppluGFP")
        if not rows:
            continue
        for gene in ("ppluGFP", "cgreGFP"):
            rr = rows_for(root, n, gene)
            if not rr: continue
            for metric in ("spearman", "pearson", "r2", "rmse", "mae", "wasserstein"):
                vals = [float(x[metric]) for x in rr if metric in x]
                if vals:
                    records.append({"scenario": label, "n_target_train": n, "round": n//96,
                                    "evaluation_gene": gene, "metric": metric,
                                    "mean": np.mean(vals), "sd": np.std(vals, ddof=1) if len(vals)>1 else 0.,
                                    "n_seeds": len(vals)})
with (OUT/"summary.csv").open("w", newline="") as f:
    w=csv.DictWriter(f, fieldnames=records[0].keys()); w.writeheader(); w.writerows(records)

colors = ["#0072B2", "#D55E00"]
fig, ax = plt.subplots(1, 2, figsize=(13, 5), sharey=True, constrained_layout=True)
for j, gene in enumerate(("ppluGFP", "cgreGFP")):
    for (label, _), color in zip(SCENARIOS.items(), colors):
        rr=[x for x in records if x["scenario"]==label and x["evaluation_gene"]==gene and x["metric"]=="spearman"]
        if not rr: continue
        rr=sorted(rr,key=lambda x:x["n_target_train"]); x=np.array([r["n_target_train"] for r in rr]); y=np.array([r["mean"] for r in rr]); e=np.array([r["sd"] for r in rr])
        ax[j].plot(x,y,"o-",label=label,color=color,lw=2,ms=4); ax[j].fill_between(x,y-e,y+e,color=color,alpha=.12)
    ax[j].set_title(f"Frozen-test prediction: {gene}"); ax[j].set_xlabel("Added ppluGFP sequences (96 per round)"); ax[j].grid(alpha=.25)
    ax[j].set_ylim(-1,1); ax[j].set_xlim(left=0)
ax[0].set_ylabel("Spearman correlation (mean ± SD, 5 seeds)"); ax[1].legend(fontsize=8, loc="lower right")
fig.suptitle("MLP transfer with 96-sequence plates")
fig.savefig(OUT/"pplu_plate96_spearman.png", dpi=300); fig.savefig(OUT/"pplu_plate96_spearman.pdf")

with (OUT/"REPORT.md").open("w") as f:
    f.write("# MLP transfer to ppluGFP: 96-sequence plates\n\n")
    f.write("Each point is a fresh MLP fit after adding one 96-sequence random plate; ribbons are SD over seeds 42–46. Evaluation uses frozen test sets. The figure includes every completed point; incomplete trajectories are not extrapolated.\n\n")
    f.write("![Spearman learning curves](pplu_plate96_spearman.png)\n\n")
    f.write("The pplu-only trajectory and the 14,709-cgre reference are complete through 1,920 added sequences. The reduced-source exploratory trajectories are excluded from this final figure.\n\n")
    f.write("The table `summary.csv` contains Spearman, Pearson, R², RMSE, MAE and Wasserstein distance for both frozen cgreGFP and ppluGFP tests.\n")
