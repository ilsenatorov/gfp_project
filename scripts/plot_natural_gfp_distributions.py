"""Create a dependency-free comparison of the four natural GFP landscapes.

The plot uses the frozen cleaned ``baseline_v1`` targets and excludes the
designed black-dot panel.  It writes an SVG and a small CSV with counts/ranges.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/aa/baseline_v1/sequences.csv"
BLACK = ROOT / "data/processed/aa/predictions.csv"
OUT = ROOT / "results/gfp_natural_distributions"
GENES = ["avGFP", "cgreGFP", "ppluGFP", "amacGFP"]
COLORS = {"avGFP": "#6f4c9b", "cgreGFP": "#0072b2", "ppluGFP": "#009e73", "amacGFP": "#e69f00"}


def load_targets():
    out = {g: [] for g in GENES}
    with DATA.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["gene"] in out:
                out[row["gene"]].append(float(row["target_log10"]))
    return out


def hist(values, lo=1.2, hi=4.7, bins=50):
    width = (hi - lo) / bins
    counts = [0] * bins
    for value in values:
        i = min(bins - 1, max(0, int((value - lo) / width)))
        counts[i] += 1
    total = len(values)
    return [(lo + i * width, lo + (i + 1) * width, count / total) for i, count in enumerate(counts)]


def count_hist(values, lo=1.2, hi=4.7, bins=50):
    width = (hi - lo) / bins
    counts = [0] * bins
    for value in values:
        i = min(bins - 1, max(0, int((value - lo) / width)))
        counts[i] += 1
    return [(lo + i * width, lo + (i + 1) * width, count) for i, count in enumerate(counts)]


def svg(data):
    width, height = 1200, 720
    left, top, plot_w, plot_h = 110, 75, 1010, 500
    ymax = max(max(p for _, _, p in hist(v)) for v in data.values()) * 1.12
    def x(v): return left + (v - 1.2) / (4.7 - 1.2) * plot_w
    def y(v): return top + plot_h - v / ymax * plot_h
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<style>text{font-family:Arial,sans-serif;fill:#202124} .grid{stroke:#d9dde5;stroke-width:1} .axis{stroke:#333;stroke-width:1.5}</style>',
             '<text x="600" y="38" text-anchor="middle" font-size="25" font-weight="bold">Natural GFP fluorescence distributions</text>',
             '<text x="600" y="690" text-anchor="middle" font-size="18">log₁₀ fluorescence</text>',
             '<text x="24" y="330" text-anchor="middle" font-size="18" transform="rotate(-90 24 330)">Proportion of sequences</text>']
    for tick in range(0, 6):
        frac = tick / 5
        yy = top + plot_h - frac * plot_h
        parts += [f'<line class="grid" x1="{left}" x2="{left+plot_w}" y1="{yy:.1f}" y2="{yy:.1f}"/>',
                  f'<text x="{left-12}" y="{yy+6:.1f}" text-anchor="end" font-size="14">{frac:.0%}</text>']
    for tick in [1.2, 2.0, 2.8, 3.6, 4.4, 4.7]:
        xx = x(tick)
        parts += [f'<line class="axis" x1="{xx:.1f}" x2="{xx:.1f}" y1="{top+plot_h}" y2="{top+plot_h+8}"/>',
                  f'<text x="{xx:.1f}" y="{top+plot_h+30}" text-anchor="middle" font-size="14">{tick:.1f}</text>']
    parts.append(f'<line class="axis" x1="{left}" x2="{left+plot_w}" y1="{top+plot_h}" y2="{top+plot_h}"/>')
    alpha = {"avGFP": .22, "cgreGFP": .22, "ppluGFP": .22, "amacGFP": .22}
    for gene in GENES:
        for lo, hi, prop in hist(data[gene]):
            xx, ww = x(lo), x(hi) - x(lo) + .3
            yy = y(prop)
            parts.append(f'<rect x="{xx:.1f}" y="{yy:.1f}" width="{ww:.1f}" height="{top+plot_h-yy:.1f}" fill="{COLORS[gene]}" fill-opacity="{alpha[gene]}" stroke="{COLORS[gene]}" stroke-width="1"/>')
    lx, ly = 180, 95
    for i, gene in enumerate(GENES):
        xx = lx + i * 210
        parts += [f'<rect x="{xx}" y="{ly-13}" width="18" height="18" fill="{COLORS[gene]}" fill-opacity=".6"/>',
                  f'<text x="{xx+27}" y="{ly+2}" font-size="15">{gene} (n={len(data[gene]):,})</text>']
    parts.append('</svg>')
    return "\n".join(parts)


def svg_counts(data):
    width, height = 1500, 1080
    left, top, plot_w, plot_h = 190, 275, 1230, 590
    overall_min = min(min(v) for v in data.values())
    overall_max = max(max(v) for v in data.values())
    xlo, xhi = overall_min - .10, overall_max + .10
    ymax = max(max(p for _, _, p in count_hist(v, xlo, xhi)) for v in data.values()) * 1.12
    def x(v): return left + (v - xlo) / (xhi - xlo) * plot_w
    def y(v): return top + plot_h - v / ymax * plot_h
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<style>text{font-family:Arial,sans-serif;fill:#202124} .grid{stroke:#d9dde5;stroke-width:1} .axis{stroke:#333;stroke-width:1.5}</style>',
             '<text x="750" y="70" text-anchor="middle" font-size="38" font-weight="bold">Fluorescence distributions across natural GFP landscapes</text>',
             '<text x="805" y="1040" text-anchor="middle" font-size="30">Original log₁₀ fluorescence</text>',
             '<text x="42" y="590" text-anchor="middle" font-size="30" transform="rotate(-90 42 590)">Number of sequences</text>']
    for tick in range(0, 6):
        frac = tick / 5
        yy = top + plot_h - frac * plot_h
        value = frac * ymax
        parts += [f'<line class="grid" x1="{left}" x2="{left+plot_w}" y1="{yy:.1f}" y2="{yy:.1f}"/>',
                  f'<text x="{left-16}" y="{yy+7:.1f}" text-anchor="end" font-size="22">{value:,.0f}</text>']
    for tick in [round(xlo, 2), 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, round(xhi, 2)]:
        xx = x(tick)
        parts += [f'<line class="axis" x1="{xx:.1f}" x2="{xx:.1f}" y1="{top+plot_h}" y2="{top+plot_h+8}"/>',
                  f'<text x="{xx:.1f}" y="{top+plot_h+38}" text-anchor="middle" font-size="22">{tick:.1f}</text>']
    parts.append(f'<line class="axis" x1="{left}" x2="{left+plot_w}" y1="{top+plot_h}" y2="{top+plot_h}"/>')
    parts += [f'<text x="{left}" y="{top+plot_h+88}" text-anchor="start" font-size="24" font-weight="bold">Overall min</text>',
              f'<text x="{left}" y="{top+plot_h+120}" text-anchor="start" font-size="24" font-weight="bold">{overall_min:.2f}</text>',
              f'<text x="{left+plot_w}" y="{top+plot_h+88}" text-anchor="end" font-size="24" font-weight="bold">Overall max</text>',
              f'<text x="{left+plot_w}" y="{top+plot_h+120}" text-anchor="end" font-size="24" font-weight="bold">{overall_max:.2f}</text>']
    for gene in GENES:
        for lo, hi, count in count_hist(data[gene], xlo, xhi):
            xx, ww = x(lo), x(hi) - x(lo) + .3
            yy = y(count)
            parts.append(f'<rect x="{xx:.1f}" y="{yy:.1f}" width="{ww:.1f}" height="{top+plot_h-yy:.1f}" fill="{COLORS[gene]}" fill-opacity=".24" stroke="{COLORS[gene]}" stroke-width="1"/>')
    lx, ly = 180, 145
    for i, gene in enumerate(GENES):
        row, col = divmod(i, 2)
        xx, yy = lx + col * 520, ly + row * 65
        parts += [f'<rect x="{xx}" y="{yy-18}" width="36" height="30" fill="white" fill-opacity=".2" stroke="{COLORS[gene]}" stroke-width="6"/>',
                  f'<text x="{xx+55}" y="{yy+7}" font-size="25">{gene}  (n={len(data[gene]):,})</text>']
    parts.append('</svg>')
    return "\n".join(parts)


def svg_proportions(data):
    width, height = 1500, 1080
    left, top, plot_w, plot_h = 195, 260, 1275, 495
    overall_min = min(min(v) for v in data.values())
    overall_max = max(max(v) for v in data.values())
    xlo, xhi = overall_min - .06*(overall_max-overall_min), overall_max + .06*(overall_max-overall_min)
    ymax = math.ceil(max(max(p for _, _, p in hist(v, overall_min, overall_max)) for v in data.values()) * 100 / 5) * .05
    def x(v): return left + (v - xlo) / (xhi - xlo) * plot_w
    def y(v): return top + plot_h - v / ymax * plot_h
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<style>text{font-family:DejaVu Sans,sans-serif;fill:#202124} .grid{stroke:#d9dde5;stroke-width:1} .axis{stroke:#333;stroke-width:1.5}</style>',
             '<text x="750" y="70" text-anchor="middle" font-size="40" font-weight="bold">Fluorescence distributions across natural GFP landscapes</text>',
             '<text x="805" y="985" text-anchor="middle" font-size="38">Original log₁₀ fluorescence</text>',
             '<text x="42" y="590" text-anchor="middle" font-size="38" transform="rotate(-90 42 590)">Sequences per bin (%)</text>']
    for tick in range(int(round(ymax / .05)) + 1):
        frac = tick * .05 / ymax
        yy = top + plot_h - frac * plot_h
        value = frac * ymax
        parts += [f'<line class="grid" x1="{left}" x2="{left+plot_w}" y1="{yy:.1f}" y2="{yy:.1f}"/>',
                  f'<text x="{left-16}" y="{yy+7:.1f}" text-anchor="end" font-size="30">{value:.0%}</text>']
    for tick in [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5]:
        xx = x(tick)
        parts += [f'<line class="axis" x1="{xx:.1f}" x2="{xx:.1f}" y1="{top+plot_h}" y2="{top+plot_h+8}"/>',
                  f'<text x="{xx:.1f}" y="{top+plot_h+38}" text-anchor="middle" font-size="30">{tick:.1f}</text>']
    parts.append(f'<line class="axis" x1="{left}" x2="{left+plot_w}" y1="{top+plot_h}" y2="{top+plot_h}"/>')
    parts.append(f'<line class="axis" x1="{left}" x2="{left}" y1="{top}" y2="{top+plot_h}"/>')
    for value, label in [(overall_min, "Overall min"), (overall_max, "Overall max")]:
        xx = x(value)
        parts.append(f'<line x1="{xx}" x2="{xx}" y1="{top}" y2="{top+plot_h}" stroke="#30343b" stroke-width="3" stroke-dasharray="10 6" opacity=".8"/>')
        parts.append(f'<text x="{xx}" y="{top+plot_h+70}" text-anchor="middle" font-size="24" font-weight="bold">{label}<tspan x="{xx}" dy="28">{value:.2f}</tspan></text>')
    for gene in GENES:
        bins = hist(data[gene], overall_min, overall_max)
        assert abs(sum(v for _, _, v in bins) - 1) < 1e-10
        points = [(x(overall_min), y(0))]
        for lo, hi, prop in bins:
            points.extend([(x(lo), y(prop)), (x(hi), y(prop))])
        points.append((x(overall_max), y(0)))
        coords = " ".join(f"{xx:.3f},{yy:.3f}" for xx, yy in points)
        parts.append(f'<polygon points="{coords}" fill="{COLORS[gene]}" fill-opacity=".24" stroke="none"/>')
        parts.append(f'<polyline points="{coords}" fill="none" stroke="{COLORS[gene]}" stroke-width="4"/>')
    lx, ly = 220, 145
    for i, gene in enumerate(GENES):
        row, col = divmod(i, 2)
        xx, yy = lx + col * 520, ly + row * 45
        parts += [f'<rect x="{xx}" y="{yy-18}" width="74" height="20" fill="white" fill-opacity=".2" stroke="{COLORS[gene]}" stroke-width="6"/>',
                  f'<text x="{xx+95}" y="{yy+7}" font-size="29">{gene}  (n={len(data[gene]):,})</text>']
    parts.append('</svg>')
    return "\n".join(parts)


def main():
    data = load_targets()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "natural_gfp_statistics.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["landscape", "n_sequences", "min_log10", "max_log10", "mean_log10"])
        for gene in GENES:
            values = data[gene]
            writer.writerow([gene, len(values), min(values), max(values), sum(values) / len(values)])
    with (OUT / "black_dot_statistics.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["landscape", "n_sequences", "min_rescaled", "max_rescaled", "mean_rescaled"])
        with BLACK.open(newline="") as source:
            rows = list(csv.DictReader(source))
        for gene in ["cgre", "amac", "pplu"]:
            values = [float(r["rescaled"]) for r in rows if r["gene"] == gene]
            writer.writerow([gene, len(values), min(values), max(values), sum(values) / len(values)])
    (OUT / "natural_gfp_distributions.svg").write_text(svg_proportions(data))
    (OUT / "natural_gfp_counts.svg").write_text(svg_counts(data))


if __name__ == "__main__":
    main()
