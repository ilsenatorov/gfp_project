"""Plot model-ready sequence counts for natural GFPs and artificial cgreGFP peaks."""
from pathlib import Path
import csv
import sys
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_data import read_fasta, reconstruct, Excluded

DATA = ROOT / "data/processed/baseline_v1/sequences.csv"
EXPANDED = ROOT / "data/processed/additional_proteins/240228_aadata_new-cgres-err1.csv"
FASTA = ROOT / "data/raw/fasta_sequences/protein_seqs.fa"
OUT = ROOT / "results/dataset_sequence_counts"
NATURAL = ["cgreGFP", "ppluGFP", "amacGFP", "avGFP"]
PEAKS = ["cgre132", "cgre1338", "cgre4111", "cgre9708"]
MINI_NAMES = {
    "cgre13", "cgre83", "cgre121", "cgre567", "cgre575", "cgre626",
    "cgre985", "cgre1414", "cgre2880", "cgre3224", "cgre900x",
}

def natural_counts():
    counts = {name: 0 for name in NATURAL}
    with DATA.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["gene"] in counts:
                counts[row["gene"]] += 1
    return counts

def selected_artificial_counts():
    """Count unique sequences in the selected expanded amino-acid table."""
    refs = read_fasta(FASTA)
    sequences = {name: set() for name in PEAKS}
    sequences["Minis"] = set()
    retained_rows = 0
    with EXPANDED.open(newline="") as handle:
        for row in csv.DictReader(handle):
            gene = row["gene"]
            try:
                sequence, _, n_mutations = reconstruct(row["aa_genotype_native"], refs[gene])
                value = float(row["brightness"])
                logged = float(row["log_brightness"])
                if (not np.isfinite(value) or value <= 0 or
                    not np.isclose(np.log10(value), logged, atol=1e-10) or
                    n_mutations != int(row["n_aamut"])):
                    continue
            except (Excluded, ValueError, KeyError):
                continue
            retained_rows += 1
            if gene in PEAKS:
                sequences[gene].add(sequence)
            elif gene in MINI_NAMES:
                sequences["Minis"].add(sequence)
    return {name: len(group) for name, group in sequences.items()}, retained_rows

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    counts = natural_counts()
    artificial, artificial_rows = selected_artificial_counts()
    counts.update(artificial)
    labels = NATURAL + PEAKS + ["Minis"]
    values = [counts[x] for x in labels]
    groups = ["Natural proteins"] * 4 + ["Large artificial peaks"] * 4 + ["Minis"]
    colors = {"Natural proteins": "#4477AA", "Large artificial peaks": "#EE6677", "Minis": "#AA3377"}

    fig, ax = plt.subplots(figsize=(11.2, 5.9))
    x = np.arange(len(labels))
    bars = ax.bar(x, values, color=[colors[g] for g in groups], width=.74, edgecolor="white", linewidth=.8)
    ax.set_title("Number of unique protein sequences by landscape", fontsize=18, pad=14)
    ax.set_ylabel("Unique amino-acid sequences", fontsize=14)
    ax.set_xticks(x, labels, rotation=32, ha="right", fontsize=11)
    ax.tick_params(axis="y", labelsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#D9D9D9", linewidth=.8, alpha=.75)
    ax.set_axisbelow(True)
    ax.bar_label(bars, labels=[f"{v:,}" for v in values], padding=3, fontsize=10, rotation=0)
    handles = [plt.Rectangle((0,0),1,1,color=colors[g]) for g in colors]
    ax.legend(handles, list(colors), frameon=False, ncol=3, loc="upper right", fontsize=10)
    ax.margins(y=.12)
    fig.tight_layout()
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"sequence_counts.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # A spacious 16:9 version intended for presentation slides.
    fig, ax = plt.subplots(figsize=(16, 9))
    bars = ax.bar(x, values, color=[colors[g] for g in groups], width=.72,
                  edgecolor="white", linewidth=1.2)
    ax.set_title("Number of sequences per GFP landscape", fontsize=30,
                 fontweight="bold", pad=24)
    ax.set_ylabel("Unique amino-acid sequences", fontsize=23, labelpad=14)
    ax.set_xticks(x, labels, rotation=25, ha="right", fontsize=20)
    ax.tick_params(axis="y", labelsize=19, width=1.4, length=6)
    ax.tick_params(axis="x", width=1.4, length=6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_linewidth(1.4)
    ax.grid(axis="y", color="#D6D6D6", linewidth=1.1, alpha=.7)
    ax.set_axisbelow(True)
    ax.bar_label(bars, labels=[f"{v:,}" for v in values], padding=7,
                 fontsize=18, fontweight="bold")
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[g]) for g in colors]
    ax.legend(handles, list(colors), frameon=False, ncol=3,
              loc="upper right", fontsize=18, handlelength=1.4,
              columnspacing=1.5)
    ax.margins(y=.15)
    fig.subplots_adjust(left=.13, right=.98, bottom=.20, top=.87)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"sequence_counts_slide.{suffix}", dpi=300,
                    facecolor="white")
    plt.close(fig)
    with (OUT / "sequence_counts.csv").open("w", newline="") as handle:
        writer = csv.writer(handle); writer.writerow(["landscape", "group", "unique_amino_acid_sequences"])
        writer.writerows(zip(labels, groups, values))
    (OUT / "README.md").write_text(
        "# Sequence counts by landscape\n\n"
        "![Sequence counts](sequence_counts.png)\n\n"
        "Natural-protein counts come from frozen `baseline_v1`. Artificial-peak and Minis "
        "counts come from the selected expanded AA table "
        "`data/processed/additional_proteins/240228_aadata_new-cgres-err1.csv`. "
        "The four large artificial peaks are shown separately; `Minis` pools the 11 smaller "
        "landscapes and deduplicates identical protein sequences. "
        f"The selected source contains {artificial_rows:,} valid source rows and "
        f"{sum(artificial.values()):,} unique sequences across the displayed artificial categories.\n\n"
        "Machine-readable counts: [sequence_counts.csv](sequence_counts.csv).\n"
    )
    print(dict(zip(labels, values)))
    print("selected artificial source rows", artificial_rows)

if __name__ == "__main__":
    main()
