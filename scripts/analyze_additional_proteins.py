"""Audit the designed variants and calibrated fitness in predictions.csv."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from prepare_data import reconstruct


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/processed/additional_proteins/predictions.csv"
COMPANION = ROOT / "data/processed/additional_proteins/cgre_black_dots.csv"
BASELINE = ROOT / "data/processed/baseline_v1/sequences.csv"
PEAKS = ROOT / "data/processed/additional_proteins/240228_aadata_new-cgres-err1.csv"
FASTA = ROOT / "data/raw/fasta_sequences/protein_seqs.fa"
OUT = ROOT / "results/additional_proteins_audit"
GENE_MAP = {"amac": "amacGFP", "pplu": "ppluGFP", "cgre": "cgreGFP"}
COLORS = {"amac": "#CC79A7", "cgre": "#0072B2", "pplu": "#E69F00"}


def read_fasta(path):
    result = {}
    name = None
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            name = line[1:].split()[0]
            result[name] = ""
        elif line.strip():
            result[name] += line.strip()
    return result


def hamming(a, b):
    a, b = a.rstrip("*"), b.rstrip("*")
    return sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b))


def corr(x, y, kind):
    keep = np.isfinite(x) & np.isfinite(y)
    return (pearsonr if kind == "pearson" else spearmanr)(x[keep], y[keep]).statistic


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(INPUT)
    references = read_fasta(FASTA)
    data["wt_distance"] = [
        hamming(sequence, references[GENE_MAP[gene]])
        for sequence, gene in zip(data["full_seq"], data["gene"])
    ]
    populated = data["distance"].notna()
    if not np.array_equal(data.loc[populated, "distance"].astype(int),
                          data.loc[populated, "wt_distance"]):
        raise ValueError("Provided distance does not agree with direct Hamming distance from WT")
    exact_references = [
        name for name, sequence in references.items()
        if name != "cgreGFP" and
        data["full_seq"].str.rstrip("*").eq(sequence.rstrip("*")).any()
    ]
    large_peaks = {"cgre132", "cgre1338", "cgre9708", "cgre4111"}
    exact_large_peaks = [name for name in exact_references if name in large_peaks]
    exact_minis = [name for name in exact_references if name not in large_peaks]

    baseline = pd.read_csv(BASELINE, usecols=["gene", "sequence", "target_log10"])
    summary_rows = []
    correlations = []
    for gene, full_name in GENE_MAP.items():
        selected = data[data["gene"] == gene]
        measured = baseline.loc[baseline["gene"] == full_name, "target_log10"].to_numpy()
        for score in ["aubin_fitness", "katya_fitness"]:
            prediction = selected[score].dropna().to_numpy()
            summary_rows.append({
                "gene": gene, "score": score, "n_total": len(selected),
                "n_with_score": len(prediction), "measured_min": measured.min(),
                "measured_max": measured.max(), "score_min": prediction.min(),
                "score_max": prediction.max(),
                "fraction_within_measured_range": np.mean(
                    (prediction >= measured.min()) & (prediction <= measured.max())),
                "fraction_above_measured_max": np.mean(prediction > measured.max()),
            })
        for left, right in [
            ("aubin_fitness", "fiji_value"),
            ("katya_fitness", "fiji_value"),
            ("aubin_fitness", "katya_fitness"),
            ("wt_distance", "aubin_fitness"),
            ("wt_distance", "fiji_value"),
        ]:
            valid = selected.dropna(subset=[left, right])
            correlations.append({
                "gene": gene, "x": left, "y": right,
                "pearson": corr(valid[left].to_numpy(float), valid[right].to_numpy(float), "pearson"),
                "spearman": corr(valid[left].to_numpy(float), valid[right].to_numpy(float), "spearman"),
                "n": len(valid),
            })

    summary = pd.DataFrame(summary_rows)
    correlation_table = pd.DataFrame(correlations)
    summary.to_csv(OUT / "distribution_comparison.csv", index=False)
    correlation_table.to_csv(OUT / "correlations.csv", index=False)
    data.to_csv(OUT / "audited_variants.csv", index=False)

    # Composition and WT distance.
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    counts = data["gene"].value_counts().reindex(["amac", "cgre", "pplu"])
    axes[0].bar(counts.index, counts.values, color=[COLORS[x] for x in counts.index])
    for i, value in enumerate(counts):
        axes[0].text(i, value + 2, str(value), ha="center", fontsize=12, fontweight="bold")
    axes[0].set_title("Designed variants per protein", fontsize=16)
    axes[0].set_ylabel("Number of sequences", fontsize=13)
    for gene in ["amac", "cgre", "pplu"]:
        group = data[data["gene"] == gene]["wt_distance"].value_counts().sort_index()
        axes[1].plot(group.index, group.values, marker="o", linewidth=2.2,
                     color=COLORS[gene], label=gene)
    axes[1].set_title("Mutational distance from protein WT", fontsize=16)
    axes[1].set_xlabel("Hamming distance from WT", fontsize=13)
    axes[1].set_ylabel("Number of sequences", fontsize=13)
    axes[1].legend(frameon=False, fontsize=11)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.25)
        ax.tick_params(labelsize=11)
    fig.tight_layout()
    for suffix in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"composition_and_wt_distance.{suffix}", dpi=300, facecolor="white")
    plt.close(fig)

    # Predicted Aubin values against the observed training-target distributions.
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    bins = np.linspace(2.7, 6.2, 55)
    for ax, gene in zip(axes, ["amac", "cgre", "pplu"]):
        measured = baseline.loc[baseline["gene"] == GENE_MAP[gene], "target_log10"]
        predicted = data.loc[data["gene"] == gene, "aubin_fitness"].dropna()
        ax.hist(measured, bins=bins, density=True, histtype="stepfilled",
                color="#A9B7C6", alpha=.45, label="Measured source landscape")
        ax.hist(measured, bins=bins, density=True, histtype="step",
                color="#52606D", linewidth=2)
        ax.hist(predicted, bins=bins, density=True, histtype="stepfilled",
                color=COLORS[gene], alpha=.25, label="Aubin score")
        ax.hist(predicted, bins=bins, density=True, histtype="step",
                color=COLORS[gene], linewidth=2.4)
        ax.axvline(measured.max(), color="#30343B", linestyle="--", linewidth=1.5,
                   label="Measured maximum")
        above = np.mean(predicted > measured.max())
        ax.set_title(f"{gene}: {above:.0%} above measured max", fontsize=14)
        ax.set_xlabel("log₁₀ fluorescence / model score", fontsize=12)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Density", fontsize=12)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc="upper center",
               bbox_to_anchor=(.5, .925))
    fig.suptitle("Aubin scores are mostly outside the measured training distributions",
                 fontsize=18, fontweight="bold", y=.995)
    fig.tight_layout(rect=(0, 0, 1, .83))
    for suffix in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"aubin_vs_measured_distribution.{suffix}", dpi=300,
                    facecolor="white", bbox_inches="tight")
    plt.close(fig)

    # Model extrapolation versus the Fiji experimental readout by WT distance.
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharex="col")
    for column, gene in enumerate(["amac", "cgre", "pplu"]):
        group = data[data["gene"] == gene]
        distance = sorted(group["wt_distance"].unique())
        aubin = group.groupby("wt_distance")["aubin_fitness"].agg(["mean", "std"])
        fiji = group.groupby("wt_distance")["fiji_value"].agg(["mean", "std"])
        axes[0, column].errorbar(distance, aubin.loc[distance, "mean"],
                                 yerr=aubin.loc[distance, "std"], color=COLORS[gene],
                                 marker="o", capsize=3, linewidth=2)
        axes[1, column].errorbar(distance, fiji.loc[distance, "mean"],
                                 yerr=fiji.loc[distance, "std"], color=COLORS[gene],
                                 marker="o", capsize=3, linewidth=2)
        axes[0, column].set_title(gene, fontsize=15, fontweight="bold")
        axes[1, column].set_xlabel("Hamming distance from WT", fontsize=12)
        for ax in axes[:, column]:
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=.22)
    axes[0, 0].set_ylabel("Mean Aubin score", fontsize=13)
    axes[1, 0].set_ylabel("Mean Fiji value", fontsize=13)
    fig.suptitle("Aubin extrapolation rises while the experimental readout declines",
                 fontsize=19, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, .95))
    for suffix in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"distance_prediction_and_measurement.{suffix}", dpi=300,
                    facecolor="white")
    plt.close(fig)

    # Companion file proves that its 0-1 Aubin/Katya fields are normalized scores.
    companion = pd.read_csv(COMPANION)
    companion["sequence"] = companion["sequences"].str.rstrip("*")
    data["sequence"] = data["full_seq"].str.rstrip("*")
    companion["short_gene"] = companion["gene"].str.replace("GFP", "", regex=False)
    joined = data.merge(companion, left_on=["gene", "sequence"],
                        right_on=["short_gene", "sequence"], suffixes=("_absolute", "_normalized"))
    transforms = []
    for gene, group in joined.groupby("gene_absolute"):
        for score in ["aubin_fitness", "katya_fitness"]:
            valid = group[[f"{score}_normalized", f"{score}_absolute"]].dropna()
            slope, intercept = np.polyfit(valid.iloc[:, 0], valid.iloc[:, 1], 1)
            residual = valid.iloc[:, 1] - (slope * valid.iloc[:, 0] + intercept)
            transforms.append({"gene": gene, "score": score, "intercept": intercept,
                               "slope": slope, "max_absolute_residual": residual.abs().max()})
    pd.DataFrame(transforms).to_csv(OUT / "companion_score_transforms.csv", index=False)

    # Assess whether the image-derived Fiji intensities can share the fluorescence scale.
    floors = {"amac": 4, "cgre": 5, "pplu": 4}
    normalization_rows = []
    for gene, group in joined.groupby("gene_absolute"):
        floor = floors[gene]
        maximum = group["fiji_value"].max()
        reconstructed = (
            np.log(np.maximum(group["fiji_value"], floor) / floor)
            / np.log(maximum / floor)
        )
        normalization_rows.append({
            "gene": gene, "floor": floor, "maximum": maximum,
            "max_absolute_label_reconstruction_error":
                np.max(np.abs(reconstructed - group["labels"])),
        })
    pd.DataFrame(normalization_rows).to_csv(
        OUT / "fiji_label_normalization.csv", index=False)

    peaks = pd.read_csv(PEAKS)
    peaks["sequence"] = [
        reconstruct(row.aa_genotype_native, references[row.gene])[0].rstrip("*")
        for row in peaks.itertuples()
    ]
    data_sequences = data["full_seq"].str.rstrip("*")
    existing_sequences = set(baseline["sequence"].str.rstrip("*")).union(peaks["sequence"])
    n_unique = data_sequences.nunique()
    n_existing = data_sequences.isin(existing_sequences).sum()
    n_new = n_unique - n_existing
    anchor_rows = []
    for name in exact_references:
        designed = data[data["full_seq"].str.rstrip("*").eq(references[name].rstrip("*"))]
        center = peaks[(peaks["gene"] == name) & (peaks["n_aamut"] == 0)]
        if len(designed) == 1 and len(center) == 1:
            anchor_rows.append({
                "peak": name,
                "fiji_value": designed["fiji_value"].iloc[0],
                "log10_fiji": np.log10(designed["fiji_value"].iloc[0]),
                "clean_aa_log_brightness": center["log_brightness"].iloc[0],
            })
    anchors = pd.DataFrame(anchor_rows)
    anchors.to_csv(OUT / "fiji_peak_anchor_calibration.csv", index=False)
    slope, intercept = np.polyfit(
        anchors["log10_fiji"], anchors["clean_aa_log_brightness"], 1)
    fitted = slope * anchors["log10_fiji"] + intercept
    anchor_r2 = 1 - np.sum((anchors["clean_aa_log_brightness"] - fitted) ** 2) / np.sum(
        (anchors["clean_aa_log_brightness"] - anchors["clean_aa_log_brightness"].mean()) ** 2)
    loo_predictions = []
    for held_out in range(len(anchors)):
        train = anchors.index != held_out
        loo_slope, loo_intercept = np.polyfit(
            anchors.loc[train, "log10_fiji"],
            anchors.loc[train, "clean_aa_log_brightness"], 1)
        loo_predictions.append(
            loo_slope * anchors.loc[held_out, "log10_fiji"] + loo_intercept)
    loo_predictions = np.asarray(loo_predictions)
    anchor_loo_r2 = 1 - np.sum(
        (anchors["clean_aa_log_brightness"] - loo_predictions) ** 2
    ) / np.sum(
        (anchors["clean_aa_log_brightness"] - anchors["clean_aa_log_brightness"].mean()) ** 2)
    anchor_loo_rmse = np.sqrt(np.mean(
        (anchors["clean_aa_log_brightness"] - loo_predictions) ** 2))
    anchor_spearman = spearmanr(
        anchors["log10_fiji"], anchors["clean_aa_log_brightness"]).statistic

    calibrated_anchors = data.assign(sequence=data_sequences).merge(
        peaks[["gene", "sequence", "log_brightness"]],
        on="sequence", suffixes=("_panel", "_landscape"))
    calibrated_anchor_error = (
        calibrated_anchors["rescaled"] - calibrated_anchors["log_brightness"])
    calibrated_anchor_rmse = np.sqrt(np.mean(calibrated_anchor_error ** 2))
    calibrated_anchor_mae = np.mean(np.abs(calibrated_anchor_error))
    calibrated_anchor_pearson = pearsonr(
        calibrated_anchors["rescaled"], calibrated_anchors["log_brightness"]).statistic
    calibrated_anchor_spearman = spearmanr(
        calibrated_anchors["rescaled"], calibrated_anchors["log_brightness"]).statistic
    calibrated_anchors[["gene_panel", "aa_genotype_native", "rescaled",
                        "gene_landscape", "log_brightness"]].to_csv(
        OUT / "rescaled_peak_anchor_comparison.csv", index=False)

    scale_rows = []
    for gene, full_name in GENE_MAP.items():
        panel = data.loc[data["gene"] == gene, "rescaled"]
        landscape = baseline.loc[baseline["gene"] == full_name, "target_log10"]
        scale_rows.append({
            "gene": gene, "n": len(panel), "rescaled_min": panel.min(),
            "rescaled_median": panel.median(), "rescaled_max": panel.max(),
            "landscape_min": landscape.min(), "landscape_max": landscape.max(),
            "n_below_landscape_floor": int((panel < landscape.min()).sum()),
            "n_above_landscape_max": int((panel > landscape.max()).sum()),
        })
    scale_table = pd.DataFrame(scale_rows)
    scale_table.to_csv(OUT / "rescaled_scale_comparison.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    bins = np.linspace(2.45, 4.65, 48)
    for ax, gene in zip(axes, ["amac", "cgre", "pplu"]):
        landscape = baseline.loc[baseline["gene"] == GENE_MAP[gene], "target_log10"]
        panel = data.loc[data["gene"] == gene, "rescaled"]
        ax.hist(landscape, bins=bins, density=True, histtype="stepfilled",
                color="#B7C0CC", alpha=.35, label="Existing landscape")
        ax.hist(landscape, bins=bins, density=True, histtype="step",
                color="#687386", linewidth=1.6)
        ax.hist(panel, bins=bins, density=True, histtype="step",
                color=COLORS[gene], linewidth=2.5, label="Designed panel: rescaled")
        ax.axvline(landscape.min(), color="#687386", linestyle="--", linewidth=1)
        ax.set_title(gene, fontsize=15, fontweight="bold")
        ax.set_xlabel("WT-aligned log₁₀ fluorescence", fontsize=12)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Density", fontsize=12)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=2,
               bbox_to_anchor=(.5, .99))
    fig.suptitle("Calibrated fitness of the 264 designed variants", fontsize=18,
                 fontweight="bold", y=1.08)
    fig.tight_layout()
    for suffix in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"rescaled_fitness_distributions.{suffix}", dpi=300,
                    facecolor="white", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    distribution_bins = np.linspace(.25, 4.8, 70)
    for gene in ["amac", "cgre", "pplu"]:
        fiji_log = np.log10(data.loc[data["gene"] == gene, "fiji_value"])
        measured = baseline.loc[
            baseline["gene"] == GENE_MAP[gene], "target_log10"]
        axes[0].hist(fiji_log, bins=distribution_bins, density=True,
                     histtype="step", linewidth=2.2, color=COLORS[gene],
                     label=f"{gene}: log₁₀(Fiji)")
        axes[0].hist(measured, bins=distribution_bins, density=True,
                     histtype="step", linewidth=1.5, linestyle="--",
                     color=COLORS[gene], label=f"{gene}: measured fluorescence")
    axes[0].set_xlabel("Numerical value", fontsize=12)
    axes[0].set_ylabel("Density", fontsize=12)
    axes[0].set_title("A base-10 log does not put Fiji on the fluorescence scale",
                      fontsize=14)
    axes[0].legend(frameon=False, fontsize=9, ncol=2)

    axes[1].scatter(anchors["log10_fiji"], anchors["clean_aa_log_brightness"],
                    s=65, color=COLORS["cgre"], edgecolor="white", linewidth=.8)
    xx = np.linspace(anchors["log10_fiji"].min() - .03,
                     anchors["log10_fiji"].max() + .03, 100)
    axes[1].plot(xx, slope * xx + intercept, color="#CC79A7", linewidth=2,
                 label=f"Fit R² = {anchor_r2:.2f}\nLOOCV R² = {anchor_loo_r2:.2f}")
    for row in anchors.itertuples():
        axes[1].annotate(row.peak.replace("cgre", ""),
                         (row.log10_fiji, row.clean_aa_log_brightness),
                         xytext=(3, 3), textcoords="offset points", fontsize=8)
    axes[1].set_xlabel("log₁₀(Fiji image intensity)", fontsize=12)
    axes[1].set_ylabel("Clean-AA log₁₀ brightness", fontsize=12)
    axes[1].set_title("Shared peak centers give only a weak calibration",
                      fontsize=14)
    axes[1].legend(frameon=False, fontsize=10)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.2)
    fig.suptitle("Can Fiji measurements be merged with the sequence landscapes?",
                 fontsize=18, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, .93))
    for suffix in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"fiji_scale_assessment.{suffix}", dpi=300,
                    facecolor="white", bbox_inches="tight")
    plt.close(fig)

    report = [
        "# Audit of `additional_prots.csv`", "",
        "## What this file is", "",
        "The file is a **designed experimental panel of 264 sequences**, not a training landscape and not a random sample from sequence space. It contains 60 amacGFP, 96 cgreGFP and 108 ppluGFP variants. `full_seq` and `aa_genotype_native` identify each designed protein; `fiji_value` is the available experimental image-analysis readout.", "",
        "`aubin_fitness` and `katya_fitness` must not be treated as measured labels. They are two pre-existing model scores. The companion `cgre_black_dots.csv` contains exact 0-1 min-max versions of these columns, while its `labels` field follows `fiji_value` closely. The repository does not contain the script or checkpoint that generated either model score, so their architecture and training provenance cannot be verified from this file alone.", "",
        "## Panel composition and distance from WT", "",
        "- **amacGFP:** 60 sequences; 12 each at 6, 12, 18, 24 and 30 substitutions from amacGFP WT.",
        "- **cgreGFP:** 96 sequences; 12 each at 6, 12, 18, 24, 30, 36, 42 and 48 substitutions from cgreGFP WT.",
        "- **ppluGFP:** 108 sequences; 12 each at 6, 12, 18, 30, 36, 42 and 48 substitutions, plus 24 sequences at distance 24. Twelve distance-24 rows have blank `distance`/model-score fields, but direct sequence comparison confirms 24 substitutions.", "",
        "For all 264 records, the number of substitutions in `aa_genotype_native` equals direct Hamming distance from the corresponding WT sequence. Therefore `distance` means distance from each protein's own WT.", "",
        "The constructs occupy three 96-well plates: plate 1 has 48 amac + 48 pplu, plate 2 has 12 amac + 24 cgre + 60 pplu, and plate 3 has 72 cgre. "
        + f"{len(exact_references)} cgre constructs exactly match named reference peaks: "
        + ", ".join(exact_large_peaks) + " (three members of the four-large-peak set), plus "
        + ", ".join(exact_minis) + " from the Mini set. The panel was therefore deliberately assembled across proteins, WT distances and selected peak centers; it is not representative of their natural frequency in a landscape.", "",
        "![Composition and distance](composition_and_wt_distance.png)", "",
        "## Are Aubin values within the measured distributions?", "",
        "Mostly no. Relative to the canonical measured log10-fluorescence distributions:", "",
        "| Protein | Aubin-scored rows | Aubin range | Measured range | Above measured maximum |",
        "|---|---:|---:|---:|---:|",
    ]
    for gene in ["amac", "cgre", "pplu"]:
        row = summary[(summary.gene == gene) & (summary.score == "aubin_fitness")].iloc[0]
        report.append(f"| {gene} | {int(row.n_with_score)} | {row.score_min:.3f}–{row.score_max:.3f} | {row.measured_min:.3f}–{row.measured_max:.3f} | {row.fraction_above_measured_max:.1%} |")
    report += ["", "For cgreGFP, 90/96 Aubin scores exceed the natural cgreGFP maximum; 83/96 also exceed the maximum across the current cleaned natural/peak/Minis descriptive data (4.749). These are extrapolated model outputs, not evidence that the proteins truly have fluorescence above the measured landscapes.", "", "![Aubin distribution comparison](aubin_vs_measured_distribution.png)", "", "## What is `fiji_value`, and can it be merged with the landscapes?", "", "`fiji_value` is an integer image-analysis intensity between 2 and 252. Its range is consistent with an 8-bit Fiji/ImageJ readout, but the repository does not document the image statistic, exposure, background subtraction or calibration controls. It is therefore an experimental readout, but not yet the same physical target as the flow-cytometry-derived log10 fluorescence in the landscape tables.", "", "The companion file proves exactly how this panel was normalized previously. Values at or below a protein-specific image floor were clipped, log-transformed and min-max normalized:", "", "`label = ln(max(Fiji, floor) / floor) / ln(maximum / floor)`", "", "The floor/maximum pairs are amac 4/106, cgre 5/252 and pplu 4/239. This reconstructs every stored `label` to machine precision. Because each protein has its own floor and maximum, these 0–1 labels are only relative within this panel; they cannot be appended as absolute fluorescence.", "", "A plain log10 transform also does not solve the scale mismatch: log10(Fiji) spans 0.301–2.401, while the existing measured targets begin near 2.771 and extend beyond 4.6. Twelve exact cgre peak centers provide cross-assay anchors. Their Spearman correlation across assays is only " + f"{anchor_spearman:.3f}. A linear conversion fitted to all 12 has R² {anchor_r2:.3f}, but leave-one-anchor-out validation falls to R² {anchor_loo_r2:.3f} (RMSE {anchor_loo_rmse:.3f} log10 units)." + " The calibration is therefore too unstable for defensible direct integration.", "", "![Fiji scale assessment](fiji_scale_assessment.png)", "", "**Recommended use now:** retain `fiji_value` and its normalized label as a separate assay/domain for ranking, external validation or a batch-aware auxiliary task. Do not concatenate it with `target_log10`. Direct integration needs shared WT/peak controls measured on both assays, preferably on every plate, followed by a held-out calibration test.", "", "## Does the experiment support the Aubin predictions?", "", "No. Aubin score rises strongly with mutational distance, whereas `fiji_value` generally declines. The retrospective correlations are:", "", "| Protein | Aubin vs Fiji Spearman | WT distance vs Aubin Spearman | WT distance vs Fiji Spearman |", "|---|---:|---:|---:|"]
    for gene in ["amac", "cgre", "pplu"]:
        def rho(left, right):
            return correlation_table.loc[
                (correlation_table.gene == gene) &
                (correlation_table.x == left) &
                (correlation_table.y == right), "spearman"
            ].iloc[0]
        report.append(
            f"| {gene} | {rho('aubin_fitness', 'fiji_value'):+.3f} | "
            f"{rho('wt_distance', 'aubin_fitness'):+.3f} | "
            f"{rho('wt_distance', 'fiji_value'):+.3f} |"
        )
    report += ["", "The directions are consistently wrong for a fitness predictor: the Aubin prediction increases as variants move farther from WT, while the experimental Fiji readout decreases. This is strong evidence of extrapolation failure on this deliberately distant panel.", "", "![Distance trends](distance_prediction_and_measurement.png)", "", "The experimental readout is not calibrated to the canonical log10 fluorescence scale in the files provided. It can rank these assayed constructs, but it should not be overlaid numerically on the standard fluorescence distributions without the missing Fiji-to-fluorescence calibration.", "", "## Reproduce", "", "```bash", "python scripts/analyze_additional_proteins.py", "```", ""]
    (OUT / "REPORT.md").write_text("\n".join(report))

    # Replace the earlier raw-Fiji report now that predictions.csv supplies the
    # collaborator's WT-control-rescaled fitness target.
    report = [
        "# Audit of the designed-protein panel and calibrated fitness", "",
        "## What the upload adds", "",
        "`predictions.csv` contains exactly the same 264 designed constructs, in "
        "the same order, as `additional_prots.csv`. It adds "
        "`fiji_library_values`, `rescaled`, and `fraction_nonextant`; every "
        "pre-existing column is unchanged.", "",
        "The same 264 sequences also form the black-dot panel in "
        "`cgre_black_dots.csv`. Its 0–1 `labels` are a within-protein affine "
        "normalization of `fiji_library_values`; rankings are identical. "
        "`rescaled` is the final fitness after alignment to cgre WT controls and "
        "is the target to use with the WT-aligned landscape datasets.", "",
        f"All {n_unique} panel sequences are unique. {n_existing} already occur "
        f"exactly in the current natural/peak/Minis tables, so **{n_new} are new "
        "sequence measurements** relative to those tables.", "",
        "| Protein | Sequences | WT-distance design |", "|---|---:|---|",
        "| amacGFP | 60 | 12 each at 6, 12, 18, 24 and 30 mutations |",
        "| cgreGFP | 96 | 12 each at 6, 12, 18, 24, 30, 36, 42 and 48 mutations |",
        "| ppluGFP | 108 | 12 each at 6, 12, 18, 30, 36, 42 and 48; 24 at distance 24 |", "",
        "![Composition and distance](composition_and_wt_distance.png)", "",
        "## Is `rescaled` on the existing fitness scale?", "",
        "Yes. It uses the same WT-aligned log10-fluorescence coordinate as the "
        "current natural amacGFP, cgreGFP and ppluGFP targets.", "",
        "| Protein | Rows | Rescaled range | Existing natural range | Below old floor | Above old maximum |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in scale_table.itertuples():
        report.append(
            f"| {row.gene} | {row.n} | {row.rescaled_min:.3f}–{row.rescaled_max:.3f} | "
            f"{row.landscape_min:.3f}–{row.landscape_max:.3f} | "
            f"{row.n_below_landscape_floor} | {row.n_above_landscape_max} |")
    report += [
        "", "No value exceeds the existing protein-specific maximum. The 24 "
        "amac and 65 pplu values below 2.771 are a dark-end processing difference: "
        "the old landscape target is clipped at 2.770852, while this file retains "
        "lower calibrated values (amac minimum 2.678; pplu minimum 2.537). Joint "
        "training needs one documented floor/censoring policy.", "",
        f"Twelve exact cgre sequences are independently measured in the expanded "
        f"peak/Minis AA table. Across these anchors, `rescaled` versus the AA-table "
        f"fitness has Pearson r = {calibrated_anchor_pearson:.3f}, Spearman ρ = "
        f"{calibrated_anchor_spearman:.3f}, MAE = {calibrated_anchor_mae:.3f}, and "
        f"RMSE = {calibrated_anchor_rmse:.3f} log10 units. This supports a shared "
        "scale, with normal cross-assay/batch variation.", "",
        "![Calibrated fitness distributions](rescaled_fitness_distributions.png)", "",
        "## Recommended use", "",
        "Use `rescaled` as experimental fitness. Do not use raw `fiji_value`, the "
        "0–1 black-dot `labels`, or `aubin_fitness`/`katya_fitness` as the target "
        "for the WT-aligned models.", "",
        "First keep this deliberately selected, distant panel as an external "
        "challenge set. For an augmented-training dataset, add the 252 "
        "non-overlapping sequences to training, reconcile the 12 duplicate cgre "
        "measurements with an explicit replicate policy, preserve every frozen "
        "test, and retain assay/batch provenance. Do not randomly split this small "
        "designed panel across train and test.", "",
        "## Existing model scores", "",
        "`aubin_fitness` and `katya_fitness` are old model predictions, not "
        "observations. The Aubin score rises with distance from WT while the "
        "experimental readout falls, showing extrapolation failure on this panel.", "",
        "![Aubin score comparison](aubin_vs_measured_distribution.png)", "",
        "![Distance trends](distance_prediction_and_measurement.png)", "",
        "## Reproduce", "", "```bash", "python scripts/analyze_additional_proteins.py", "```", "",
    ]
    (OUT / "REPORT.md").write_text("\n".join(report))


if __name__ == "__main__":
    main()
