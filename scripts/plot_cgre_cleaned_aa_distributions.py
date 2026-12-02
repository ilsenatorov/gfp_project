"""Plot cgreGFP landscape distributions from amino-acid-level tables.

The expanded 240228 table is the current default. The older two-table cleaned-AA
snapshot remains available with ``--source legacy`` so archived figures remain
reproducible. Values are read from ``log_brightness`` without another logarithm
or post-hoc WT shift.
"""

import argparse
from collections import defaultdict
from pathlib import Path
import csv
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from scipy.stats import gaussian_kde


ROOT = Path(__file__).resolve().parents[1]
NATURAL = ROOT / "data/processed/baseline_v1/sequences.csv"
NATURAL_RAW = ROOT / "data/raw/amacGFP_cgreGFP_ppluGFP2__final_aminoacid_genotypes_to_brightness.csv"
EXPANDED = ROOT / "data/processed/additional_proteins/240228_aadata_new-cgres-err1.csv"
LEGACY_PEAKS = ROOT / "data/raw/231118_aadata__cgre132-1338-9708-4111_clean.csv"
LEGACY_MINIS = ROOT / "data/raw/231118_aadata__cgre12minis_clean.csv"

ORDER = ["cgreGFP", "cgre132", "cgre1338", "cgre4111", "cgre9708", "Minis"]
PEAK_NAMES = {"cgre132", "cgre1338", "cgre4111", "cgre9708"}
MINI_NAMES = {
    "cgre13", "cgre83", "cgre121", "cgre567", "cgre575", "cgre626",
    "cgre985", "cgre1414", "cgre2880", "cgre3224", "cgre900x",
}
COLORS = {
    "cgreGFP": "#0072B2",
    "cgre132": "#E69F00",
    "cgre1338": "#CC79A7",
    "cgre4111": "#6F4C9B",
    "cgre9708": "#D55E00",
    "Minis": "#56B4E9",
}


def load_values(source):
    """Return direct log10 values and verify each source's internal scale."""
    values = defaultdict(list)
    with NATURAL.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["gene"] == "cgreGFP":
                values["cgreGFP"].append(float(row["target_log10"]))

    if source == "expanded":
        seen = set()
        with EXPANDED.open(newline="") as handle:
            for row in csv.DictReader(handle):
                gene = row["gene"]
                key = (gene, row["aa_genotype_native"])
                if key in seen:
                    continue
                seen.add(key)
                value = float(row["log_brightness"])
                brightness = float(row["brightness"])
                if not math.isclose(value, math.log10(brightness), abs_tol=1e-10):
                    raise ValueError(f"brightness/log_brightness mismatch for {key}")
                if gene in PEAK_NAMES and math.isfinite(value):
                    values[gene].append(value)
                elif gene in MINI_NAMES and math.isfinite(value):
                    values["Minis"].append(value)
    else:
        with LEGACY_PEAKS.open(newline="") as handle:
            for row in csv.DictReader(handle):
                gene = row["gene"].removesuffix("_clean")
                if gene in PEAK_NAMES:
                    value = float(row["log_brightness"])
                    if math.isfinite(value):
                        values[gene].append(value)

        clean_control = None
        with LEGACY_MINIS.open(newline="") as handle:
            for row in csv.DictReader(handle):
                gene = row["gene"]
                value = float(row["log_brightness"])
                if gene in MINI_NAMES and math.isfinite(value):
                    values["Minis"].append(value)
                elif gene == "wt_ctrl_cgre_wt":
                    clean_control = value

    with NATURAL_RAW.open(newline="") as handle:
        natural_wt = next(
            float(row["replicates_mean_brightness"])
            for row in csv.DictReader(handle)
            if row["gene"] == "cgreGFP" and row["aa_genotype_native"] == "wt"
        )
    natural_wt_log = math.log10(natural_wt)
    if source == "legacy" and (
        clean_control is None or
        not math.isclose(clean_control, natural_wt_log, abs_tol=1e-10)
    ):
        raise ValueError(f"Legacy cgreWT control ({clean_control}) does not match natural WT")
    if any(not values[name] for name in ORDER):
        raise ValueError("At least one requested landscape has no values")
    return {name: np.asarray(values[name], dtype=float) for name in ORDER}, natural_wt_log


def decorate(ax, *, title, ylabel, xlabel, low, high, wt, legend=True):
    ax.axvline(low, color="#30343B", linewidth=1.6, linestyle="--", alpha=.8, zorder=5)
    ax.axvline(high, color="#30343B", linewidth=1.6, linestyle="--", alpha=.8, zorder=5)
    ax.text(low, -.105, f"Overall min\n{low:.2f}", transform=ax.get_xaxis_transform(),
            va="top", ha="center", fontsize=13, fontweight="bold", clip_on=False)
    ax.text(high, -.105, f"Overall max\n{high:.2f}", transform=ax.get_xaxis_transform(),
            va="top", ha="center", fontsize=13, fontweight="bold", clip_on=False)
    ax.axvline(wt, color="#6B6F76", linewidth=1.8, linestyle=":", alpha=.9, zorder=5)
    ax.text(wt, .97, f"cgreGFP WT\n{wt:.2f}", transform=ax.get_xaxis_transform(),
            va="top", ha="center", fontsize=13, fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", alpha=.82, pad=2))
    ax.set_title(title, fontsize=23, fontweight="bold", pad=25)
    ax.set_xlabel(xlabel, fontsize=21, labelpad=82)
    ax.set_ylabel(ylabel, fontsize=21, labelpad=12)
    ax.tick_params(axis="both", labelsize=16, width=1.2, length=5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#D8D8D8", linewidth=1, alpha=.65)
    ax.set_axisbelow(True)
    ax.set_ylim(bottom=0)
    if legend:
        handles, labels = ax.get_legend_handles_labels()
        ax.figure.legend(handles, labels, frameon=False, fontsize=14, ncol=3,
                         loc="upper center", bbox_to_anchor=(.55, .88),
                         handlelength=2.3, columnspacing=1.5)


def save(fig, output, stem):
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(output / f"{stem}.{suffix}", dpi=300, facecolor="white")
    plt.close(fig)


def main(source="expanded"):
    tag = "240228_aa" if source == "expanded" else "cleaned_aa"
    output = ROOT / f"results/cgre_peak_fluorescence_distributions_{tag}"
    output.mkdir(parents=True, exist_ok=True)
    values, wt = load_values(source)
    pooled = np.concatenate([values[name] for name in ORDER])
    low, high = float(pooled.min()), float(pooled.max())
    bins = np.linspace(low, high, 51)
    pad = .055 * (high - low)

    # Counts, matching the presentation layout requested by the project lead.
    fig, ax = plt.subplots(figsize=(12.2, 8.2))
    for name in ORDER:
        alpha = .25 if name == "cgreGFP" else .12
        ax.hist(values[name], bins=bins, histtype="stepfilled", color=COLORS[name],
                alpha=alpha, linewidth=0)
        ax.hist(values[name], bins=bins, histtype="step", color=COLORS[name],
                linewidth=2.4, label=f"{name}  (n={len(values[name]):,})")
    ax.set_xlim(low-pad, high+pad)
    decorate(ax, title="Fluorescence counts across cgreGFP landscapes",
             ylabel="Number of sequences per bin",
             xlabel="cgreGFP-WT-aligned log₁₀ fluorescence",
             low=low, high=high, wt=wt)
    fig.subplots_adjust(left=.12, right=.98, bottom=.28, top=.73)
    save(fig, output, f"cgre_peak_fluorescence_counts_{tag}")

    # Proportions make landscapes with different sample counts comparable.
    fig, ax = plt.subplots(figsize=(12.2, 8.2))
    rows = []
    for name in ORDER:
        array = values[name]
        weights = np.full(len(array), 1 / len(array))
        alpha = .25 if name == "cgreGFP" else .12
        ax.hist(array, bins=bins, weights=weights, histtype="stepfilled",
                color=COLORS[name], alpha=alpha, linewidth=0)
        ax.hist(array, bins=bins, weights=weights, histtype="step",
                color=COLORS[name], linewidth=2.4,
                label=f"{name}  (n={len(array):,})")
        counts, _ = np.histogram(array, bins=bins)
        rows.extend((name, left, right, count, count / len(array))
                    for left, right, count in zip(bins[:-1], bins[1:], counts))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_xlim(low-pad, high+pad)
    decorate(ax, title="Fluorescence distributions across cgreGFP landscapes",
             ylabel="Sequences per bin (%)",
             xlabel="cgreGFP-WT-aligned log₁₀ fluorescence",
             low=low, high=high, wt=wt)
    fig.subplots_adjust(left=.13, right=.98, bottom=.28, top=.73)
    save(fig, output, f"cgre_peak_fluorescence_proportions_{tag}")
    with (output / f"cgre_peak_fluorescence_proportions_{tag}.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["landscape", "bin_left_log10", "bin_right_log10",
                         "sequence_count", "sequence_proportion"])
        writer.writerows(rows)

    # Smooth density view of the same direct values.
    grid = np.linspace(low-pad, high+pad, 600)
    fig, ax = plt.subplots(figsize=(12.2, 8.2))
    for name in ORDER:
        density = gaussian_kde(values[name], bw_method="scott")(grid)
        alpha = .23 if name == "cgreGFP" else .11
        ax.fill_between(grid, density, color=COLORS[name], alpha=alpha, linewidth=0)
        ax.plot(grid, density, color=COLORS[name], linewidth=2.8,
                label=f"{name}  (n={len(values[name]):,})")
    ax.set_xlim(grid[0], grid[-1])
    decorate(ax, title="Fluorescence densities across cgreGFP landscapes",
             ylabel="Density", xlabel="cgreGFP-WT-aligned log₁₀ fluorescence",
             low=low, high=high, wt=wt)
    fig.subplots_adjust(left=.12, right=.98, bottom=.28, top=.73)
    save(fig, output, f"cgre_peak_fluorescence_density_{tag}")

    counts = {name: len(values[name]) for name in ORDER}
    with (output / "README.md").open("w") as handle:
        if source == "expanded":
            source_text = f"""# cgreGFP fluorescence distributions from expanded 240228 AA data

The artificial landscapes use `log_brightness` directly from
`data/processed/additional_proteins/240228_aadata_new-cgres-err1.csv`. After
removing one exact duplicate genotype, the displayed counts are cgre132
{counts['cgre132']:,}, cgre1338 {counts['cgre1338']:,}, cgre4111
{counts['cgre4111']:,}, cgre9708 {counts['cgre9708']:,}, and pooled Minis
{counts['Minis']:,}. Natural cgreGFP uses the canonical amino-acid-level
`target_log10` records in `data/processed/baseline_v1/sequences.csv`.

No additional aggregation, logarithm or post-hoc WT shift is applied. Every row
was checked to satisfy `log_brightness = log10(brightness)`. This expanded file
is the project source selected for future artificial-peak and Minis analyses.
Existing model reports retain their recorded `baseline_v1` inputs and must be
rerun before their numerical results can be described as using this source.
"""
        else:
            source_text = """# Archived cgreGFP distributions from legacy cleaned AA data

This reproduces the earlier figures from the two `231118_*_clean.csv` files.
The expanded 240228 AA table is now the selected source for new analyses.
"""
        handle.write(source_text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["expanded", "legacy"], default="expanded")
    main(parser.parse_args().source)
