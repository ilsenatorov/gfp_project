"""Two-panel comparison: protein-to-protein transfer, and the 6x6 peak matrix.

Four models per panel, all on the same frozen protocols, same seeds and same
labels:

``MLP``
    published ``mlp_small``, 302,209 parameters.
``CNN OHE``
    published ``CNN_Jannis_OHE``, 4,698,881 parameters.
``Structure descriptors``
    the 29-column structural set (crystal geometry + Rosetta ddG + chemistry +
    alignment), run through this package's readout.
``Conservation``
    the 16-column sequence-only set -- chemistry, BLOSUM62, alignment
    conservation and extant-MSA PSSM. No PDB, no Rosetta table.

Styling follows ``scripts/structure_model/plot_transfer.py`` and
``scripts/replot_peak_matrices.py`` so the panels drop into the same reports:
the pink-blue diverging map on a fixed -1..1 Spearman scale, test landscape
across the top, training source down the side, column-best in bold.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from scripts.seqfit.common import PUBLISHED
from scripts.seqfit.compare import DIRECTORY, MINI_GENES, PEAK_TARGETS

ROOT = Path(__file__).resolve().parents[2]
PROTEINS = ['cgreGFP', 'amacGFP', 'ppluGFP', 'avGFP']

MODELS = ['mlp', 'cnn', 'structure', 'conservation']
LABELS = {'mlp': 'MLP\n302,209 parameters',
          'cnn': 'CNN on OHE\n4,698,881 parameters',
          'structure': 'Structure descriptors\n31 parameters',
          'conservation': 'Conservation, sequence only\n17 parameters'}
CMAP = LinearSegmentedColormap.from_list('pink_blue',
                                         ['#BD4386', '#FAF8FA', '#2675AE'])


def _mean_sd(pairs: dict) -> tuple[dict, dict]:
    mean = {k: float(np.mean(v)) for k, v in pairs.items()}
    sd = {k: (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)
          for k, v in pairs.items()}
    return mean, sd


def cross_species_matrices() -> dict:
    """``model -> (mean, sd)`` keyed by ``(source, target)`` over single sources."""
    out = {}

    published = list(csv.DictReader(
        (ROOT / 'results/ortholog_leave_one_out_seed42_46/per_run_scores.csv').open()))
    for key, model in (('mlp', 'mlp_small'), ('cnn', 'CNN_Jannis_OHE')):
        groups = defaultdict(list)
        for row in published:
            if row['model'] != model or '+' in row['condition']:
                continue
            if row['spearman'] in ('', 'None'):
                continue
            groups[(row['condition'], row['target'])].append(float(row['spearman']))
        out[key] = _mean_sd(groups)

    mine = list(csv.DictReader((DIRECTORY / 'cross_species.csv').open()))
    for key, arm in (('structure', 'stage29'), ('conservation', 'seq16')):
        groups = defaultdict(list)
        for row in mine:
            if row['arm'] != arm or int(row['n_sources']) != 1:
                continue
            groups[(row['source'], row['target'])].append(float(row['spearman']))
        out[key] = _mean_sd(groups)
    return out


def peak_matrices() -> dict:
    """``model -> (mean, sd)`` keyed by ``(source, test landscape)``."""
    out = {}
    published = list(csv.DictReader(
        (ROOT / 'results/peak_log_raw_brightness_seed42_44/'
                'models_per_seed.csv').open()))
    for key, model in (('mlp', 'MLP'), ('cnn', 'CNN_OHE')):
        groups = defaultdict(list)
        for row in published:
            if row['model'] == model:
                groups[(row['source'], row['test_gene'])].append(float(row['spearman']))
        out[key] = _mean_sd(groups)

    mine = list(csv.DictReader((DIRECTORY / 'peaks.csv').open()))
    for key, arm in (('structure', 'stage29'), ('conservation', 'seq16')):
        groups = defaultdict(list)
        for row in mine:
            if row['arm'] == arm:
                groups[(row['source'], row['target'])].append(float(row['spearman']))
        out[key] = _mean_sd(groups)
    return out


def _draw(ax, labels, mean, sd, title, mask_diagonal=False, fontsize=10,
          show_rows=True):
    n = len(labels)
    values = np.full((n, n), np.nan)
    spreads = np.zeros((n, n))
    for i, source in enumerate(labels):
        for j, target in enumerate(labels):
            if mask_diagonal and source == target:
                continue
            if (source, target) in mean:
                values[i, j] = mean[(source, target)]
                spreads[i, j] = sd[(source, target)]

    shown = np.ma.masked_invalid(values)
    image = ax.imshow(shown, cmap=CMAP, vmin=-1, vmax=1, aspect='equal')
    ax.set_facecolor('#EDF0F4')
    ax.set_xticks(range(n), labels, rotation=40, ha='left', fontsize=9)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position('top')
    # Row labels only on the leftmost panel: repeating them put each panel's
    # tick text on top of its neighbour's cells.
    ax.set_yticks(range(n), labels if show_rows else [''] * n, fontsize=9)
    ax.tick_params(length=0, colors='#344052')
    ax.spines[:].set_visible(False)

    # Only the mean goes in the cell.  Seed SDs are 0.000-0.005 for the
    # descriptor arms and up to 0.46 for a collapsed CNN cell, so printing both
    # made the 6x6 panels unreadable; they live in the CSV instead, and any
    # cell whose SD exceeds 0.05 is flagged with a dot.
    with np.errstate(invalid='ignore'):
        best = np.nanmax(values, axis=0)
    for i in range(n):
        for j in range(n):
            if np.isnan(values[i, j]):
                ax.text(j, i, '–', ha='center', va='center',
                        color='#8A94A6', fontsize=11)
                continue
            strongest = abs(values[i, j] - best[j]) < 1e-12
            mark = '·' if spreads[i, j] > 0.05 else ''
            ax.text(j, i, f'{values[i, j]:.2f}{mark}', ha='center', va='center',
                    color='black', fontsize=fontsize,
                    fontweight='bold' if strongest else 'normal')
    return image


def figure(output: Path) -> None:
    cross = cross_species_matrices()
    peaks = peak_matrices()
    plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42})

    fig = plt.figure(figsize=(17.0, 11.4))
    grid = fig.add_gridspec(2, 4, height_ratios=[4, 6], hspace=0.40,
                            wspace=0.10, left=0.085, right=0.885,
                            top=0.780, bottom=0.030)
    top = [fig.add_subplot(grid[0, c]) for c in range(4)]
    bottom = [fig.add_subplot(grid[1, c]) for c in range(4)]

    for column, (ax, model) in enumerate(zip(top, MODELS)):
        mean, sd = cross[model]
        image = _draw(ax, PROTEINS, mean, sd, '', mask_diagonal=True,
                      fontsize=11, show_rows=column == 0)
        ax.set_anchor('N')
    top[0].set_ylabel('Training source protein', fontsize=10.5, labelpad=8)

    for column, (ax, model) in enumerate(zip(bottom, MODELS)):
        mean, sd = peaks[model]
        image = _draw(ax, list(PEAK_TARGETS), mean, sd, '', fontsize=9.5,
                      show_rows=column == 0)
        ax.set_anchor('N')
    bottom[0].set_ylabel('Training source landscape', fontsize=10.5, labelpad=8)

    bar = fig.colorbar(image, ax=top + bottom, location='right',
                       shrink=0.40, pad=0.02, aspect=26)
    bar.set_label('Spearman ρ', fontsize=10.5)
    bar.outline.set_visible(False)

    fig.text(0.5, 0.972,
             'Transferability: four models on identical frozen protocols',
             ha='center', fontsize=16, fontweight='bold', color='#182535')
    fig.text(0.5, 0.947,
             'Column-best in bold · “·” marks a cell whose spread across seeds '
             'exceeds 0.05 · dash = not evaluated',
             ha='center', fontsize=10.5, color='#5B6878')

    # Every label is placed from the *drawn* axes boxes.  ``aspect='equal'``
    # shrinks each panel inside its grid cell, so ``set_title`` and fixed
    # figure coordinates both drift and collide with the section headers.
    fig.canvas.draw()
    for ax, model in zip(top, MODELS):
        box = ax.get_position()
        fig.text(box.x0 + box.width / 2, box.y1 + 0.055, LABELS[model],
                 ha='center', va='bottom', fontsize=10.5, color='#182535',
                 linespacing=1.45)
    for ax, model in zip(bottom, MODELS):
        box = ax.get_position()
        fig.text(box.x0 + box.width / 2, box.y1 + 0.055, LABELS[model],
                 ha='center', va='bottom', fontsize=10.5, color='#182535',
                 linespacing=1.45)

    for axes, title, subtitle in (
            (top, 'A  Transfer between natural proteins',
             'frozen leave-one-out · single sources · mean over seeds 42–46 · '
             'the target contributes no training labels'),
            (bottom, 'B  Artificial-peak 6×6 matrix',
             'frozen peak protocol · mean over seeds 42–44 · '
             'diagonal cells train and test on the same landscape')):
        box = axes[0].get_position()
        fig.text(0.085, box.y1 + 0.132, title, fontsize=13.5,
                 fontweight='bold', color='#182535')
        fig.text(0.085, box.y1 + 0.112, subtitle, fontsize=10, color='#5B6878')

    for path in (output.with_suffix('.png'), output.with_suffix('.pdf')):
        fig.savefig(path, dpi=200)
        print(f'wrote {path}')
    plt.close(fig)


if __name__ == '__main__':
    PUBLISHED.mkdir(parents=True, exist_ok=True)
    figure(PUBLISHED / 'structure_vs_conservation')
