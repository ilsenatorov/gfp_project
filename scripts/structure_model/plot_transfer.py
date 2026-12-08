"""Figures: cross-species leave-one-out, and the 6x6 artificial-peak matrix.

Styling follows the project's existing figures (scripts/ortholog_holdout/finalize.py
and scripts/replot_peak_matrices.py) so the panels drop into the same reports.
CNN on OHE is replaced by this model in the leave-one-out figure.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[2]
GENES = ['cgreGFP', 'amacGFP', 'ppluGFP', 'avGFP']
SHORT = {'cgreGFP': 'cgre', 'amacGFP': 'amac', 'ppluGFP': 'pplu', 'avGFP': 'av'}

# Published palette, with CNN's slot reused for this model.
COLORS = {'aubin_1_10_1': '#0072B2', 'aubin_linear': '#E69F00',
          'mlp_small': '#CC79A7', 'ours': '#009E73'}
LABELS = {'aubin_1_10_1': 'Aubin', 'aubin_linear': 'Linear',
          'mlp_small': 'MLP', 'ours': 'Structure descriptors (ours)'}
ORDER = ['aubin_1_10_1', 'aubin_linear', 'mlp_small', 'ours']


def style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#AAB2BF')
    ax.yaxis.grid(True, color='#DDE2EA', linestyle=':', linewidth=.9)
    ax.set_axisbelow(True)
    ax.axhline(0, color='#737E8D', linewidth=.8)
    ax.tick_params(colors='#344052', labelsize=10)


def _mean_sd(rows, keyf, metric='spearman'):
    groups = defaultdict(list)
    for row in rows:
        value = row.get(metric)
        if value not in ('', None):
            groups[keyf(row)].append(float(value))
    return {k: (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)
            for k, v in groups.items()}


def plot_cross_species(published_csv, ours_csv, output, metric='spearman',
                       label='Spearman ρ'):
    """Four panels, one per held-out protein; the target never enters fitting."""
    published = list(csv.DictReader(Path(published_csv).open()))
    ours = [r for r in csv.DictReader(Path(ours_csv).open()) if r.get('config', 'additive') == 'additive']
    P = _mean_sd(published, lambda r: (r['target'], r['model'], r['condition']), metric)
    O = _mean_sd(ours, lambda r: (r['target'], 'ours', r['source']), metric)
    P.update(O)

    conditions = {}
    for target in GENES:
        others = [g for g in GENES if g != target]
        found = sorted({k[2] for k in P if k[0] == target},
                       key=lambda c: (len(c.split('+')), [others.index(x) for x in c.split('+')]))
        conditions[target] = found

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.titlesize': 16, 'axes.labelsize': 13})
    fig = plt.figure(figsize=(18, 11.5))
    outer = fig.add_gridspec(2, 2, left=.075, right=.99, top=.87, bottom=.09, hspace=.28, wspace=.13)
    width = .19
    offsets = np.array([-1.5, -.5, .5, 1.5]) * width
    values_all = [v[0] for v in P.values()]
    lower = -1 if metric == 'r2' else max(-1, min(-.1, np.floor((min(values_all) - .08) * 10) / 10))

    for panel, target in enumerate(GENES):
        cell = outer[panel // 2, panel % 2].subgridspec(2, 1, height_ratios=[4.5, 1.25], hspace=.01)
        ax = fig.add_subplot(cell[0])
        matrix = fig.add_subplot(cell[1], sharex=ax)
        names = conditions[target]
        for model, offset in zip(ORDER, offsets):
            means = [P.get((target, model, c), (np.nan, 0.0))[0] for c in names]
            sds = [P.get((target, model, c), (np.nan, 0.0))[1] for c in names]
            x = np.arange(len(names)) + offset
            ax.bar(x, means, width=width * .92, color=COLORS[model], edgecolor='white',
                   linewidth=.5, zorder=3, label=LABELS[model])
            ax.errorbar(x, means, yerr=sds, fmt='none', ecolor='#414B5A', capsize=2,
                        linewidth=.9, zorder=4)
            if metric == 'r2':
                for xpos, value in zip(x, means):
                    if value < -1:
                        ax.scatter(xpos, -.965, marker='v', s=24, color='#253244', zorder=6, clip_on=False)
        ax.set_title(f'Predicted protein: {target}', color='#233044', pad=8)
        ax.tick_params(axis='x', bottom=False, labelbottom=False)
        ax.set_ylim(lower, 1)
        style(ax)
        if panel % 2 == 0:
            ax.set_ylabel('Held-out test ' + label)
        else:
            ax.tick_params(axis='y', labelleft=False)

        sources = [g for g in GENES if g != target]
        for row, gene in enumerate(sources):
            for column, condition in enumerate(names):
                included = gene in condition.split('+')
                matrix.scatter(column, row, s=92,
                               facecolor='#344052' if included else 'white',
                               edgecolor='#344052' if included else '#C4CDD9', linewidth=1.25)
        matrix.set_yticks(range(len(sources)), [SHORT[g] for g in sources], fontsize=10)
        matrix.set_ylim(len(sources) - .5, -.5)
        matrix.set_xlim(-.6, len(names) - .4)
        matrix.set_xticks([])
        matrix.tick_params(axis='y', length=0, pad=7, colors='#344052')
        for spine in matrix.spines.values():
            spine.set_visible(False)
        matrix.set_facecolor('white')

    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[m]) for m in ORDER]
    fig.legend(handles, [LABELS[m] for m in ORDER], loc='upper center', ncol=4,
               frameon=False, bbox_to_anchor=(.5, .93), fontsize=12)
    fig.suptitle('Transferability from combinations of other GFP proteins — target absent from training',
                 fontsize=22, color='#182535', y=.985)
    note = ('Fixed 14,709-train / 4,903-validation source budget; the predicted protein contributes no '
            'training or validation label, and checkpoints are selected on source validation only. '
            'Mean ± SD across seeds 42–46.')
    fig.text(.5, .025, note, ha='center', fontsize=11, color='#4D596A')
    output = Path(output)
    for suffix in ['png', 'pdf', 'svg']:
        fig.savefig(output / f'cross_species_{metric}.{suffix}', dpi=240, facecolor='white')
    plt.close(fig)
    return P


def plot_peak_matrix(results_csv, output, groups, metric='spearman', arms=('ours', 'mlp_small'),
                     arm_labels=None, title_extra=''):
    """6x6 source-by-test matrices, one panel per arm, plus their difference."""
    rows = list(csv.DictReader(Path(results_csv).open()))
    arm_labels = arm_labels or {'ours': 'Structure descriptors (ours)', 'mlp_small': 'MLP'}
    cmap = LinearSegmentedColormap.from_list('pink_blue', ['#BD4386', '#FAF8FA', '#2675AE'])
    plt.rcParams.update({'font.size': 11, 'pdf.fonttype': 42})

    stats = {}
    for arm in arms:
        stats[arm] = _mean_sd([r for r in rows if r['arm'] == arm],
                              lambda r: (r['source'], r['test']), metric)
    params = {arm: next((r['n_params'] for r in rows if r['arm'] == arm), '?') for arm in arms}

    panels = list(arms) + ['difference']
    fig, axes = plt.subplots(1, len(panels), figsize=(7.2 * len(panels), 7.4), layout='constrained')
    for ax, panel in zip(np.atleast_1d(axes), panels):
        if panel == 'difference':
            values = np.array([[stats[arms[0]][(s, t)][0] - stats[arms[1]][(s, t)][0]
                                for t in groups] for s in groups])
            sds = None
            im = ax.imshow(values, cmap=cmap, vmin=-.5, vmax=.5, aspect='auto')
            ax.set_title(f'{arm_labels[arms[0]]} − {arm_labels[arms[1]]}\n'
                         f'positive = ours better ({int((values > 0).sum())} of {values.size} cells)', pad=16)
        else:
            values = np.array([[stats[panel][(s, t)][0] for t in groups] for s in groups])
            sds = np.array([[stats[panel][(s, t)][1] for t in groups] for s in groups])
            im = ax.imshow(values, cmap=cmap, vmin=-1, vmax=1, aspect='auto')
            ax.set_title(f'{arm_labels[panel]} · {params[panel]} parameters', pad=16)
        ax.set_xticks(range(len(groups)), groups, rotation=35, ha='left')
        ax.xaxis.tick_top()
        ax.xaxis.set_label_position('top')
        ax.set_xlabel('Test landscape', labelpad=12)
        ax.set_yticks(range(len(groups)), groups)
        ax.set_ylabel('Training source')
        displayed = np.array([[float(f'{v:.2f}') for v in row] for row in values])
        best = displayed == displayed.max(axis=0)
        for i in range(len(groups)):
            for j in range(len(groups)):
                text = f'{values[i, j]:+.2f}' if sds is None else f'{values[i, j]:.2f}\n±{sds[i, j]:.3f}'
                ax.text(j, i, text, ha='center', va='center', color='black', fontsize=9.5,
                        fontweight='bold' if (sds is not None and best[i, j]) else 'normal')
        fig.colorbar(im, ax=ax, shrink=.55)
    label = {'spearman': 'Spearman ρ', 'r2': 'R²'}.get(metric, metric)
    fig.suptitle(f'Artificial-peak transferability · {label} · mean ± SD across seeds 42–46{title_extra}',
                 fontsize=17, color='#182535')
    output = Path(output)
    for suffix in ['png', 'pdf']:
        fig.savefig(output / f'peak_matrix_{metric}.{suffix}', dpi=220, facecolor='white', bbox_inches='tight')
    plt.close(fig)
    return stats


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--published', default='results/ortholog_leave_one_out_seed42_46/per_run_scores.csv')
    parser.add_argument('--ours')
    parser.add_argument('--peaks')
    parser.add_argument('--output', default='results/structure_model_preliminary')
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if args.ours:
        for metric, label in [('spearman', 'Spearman ρ'), ('r2', 'R²')]:
            plot_cross_species(args.published, args.ours, out, metric, label)
        print('cross-species figures written')
    if args.peaks:
        groups = ['cgreGFP', 'cgre132', 'cgre1338', 'cgre4111', 'cgre9708', 'Minis']
        plot_peak_matrix(args.peaks, out, groups, 'spearman')
        print('peak matrix written')
