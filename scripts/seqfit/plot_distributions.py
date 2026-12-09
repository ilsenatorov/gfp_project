"""True-versus-predicted distributions for the four models, on example cells.

Spearman only reports whether the *ordering* survives transfer. These panels
show the other half: whether the predicted values land on the measured scale at
all. The published one-hot models rank passably on some cells while predicting
a cloud that sits in the wrong place and has the wrong width, which is why
their R-squared reaches -238 where their Spearman is +0.17.

Top row of each figure is the scatter against the identity line; bottom row
overlays the two distributions, with the Wasserstein distance and
Jensen-Shannon divergence that quantify the mismatch.

MLP and CNN predictions are read from the frozen runs' own ``predictions.csv``.
The two descriptor arms are refitted here on the identical manifests.
"""

from __future__ import annotations

import dataclasses
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts.regression_metrics import metrics
from scripts.seqfit import arms as A
from scripts.seqfit import link
from scripts.seqfit.ablation import arm_specs, build_combined
from scripts.seqfit.columns import load_frame
from scripts.seqfit.common import DATA, PUBLISHED, UPSTREAM, read_csv
from scripts.seqfit.compare import PEAK_TASKS, _cgre_frame_encode

SEED = 42
COLOURS = {'true': '#5B6878', 'pred': '#2675AE'}
MODEL_ORDER = ['mlp', 'cnn', 'structure', 'conservation']
TITLES = {'mlp': 'MLP\n302,209 parameters',
          'cnn': 'CNN on OHE\n4,698,881 parameters',
          'structure': 'Structure descriptors\n31 parameters',
          'conservation': 'Conservation, sequence only\n17 parameters'}
ARM_OF = {'structure': 'stage29', 'conservation': 'seq16'}

CASES = [
    dict(key='cgre_from_amac', kind='ortholog', target='cgreGFP',
         condition='amacGFP',
         caption='Natural cgreGFP predicted from amacGFP alone · '
                 'frozen leave-one-out, seed 42'),
    dict(key='pplu_from_cgre', kind='ortholog', target='ppluGFP',
         condition='cgreGFP',
         caption='ppluGFP predicted from cgreGFP alone · 19.8% sequence identity · '
                 'frozen leave-one-out, seed 42'),
    # The peak protocol retained CNN predictions but only aggregate Spearman
    # for the MLP (``mlp_reference.csv``), so MLP cannot appear here without
    # borrowing per-record predictions from a protocol with different labels.
    dict(key='cgre4111_from_cgre', kind='peak', target='cgre4111',
         source='cgreGFP', models=['cnn', 'structure', 'conservation'],
         caption='Artificial peak cgre4111 predicted from natural cgreGFP · '
                 'frozen peak protocol, seed 42 · MLP omitted: that protocol kept '
                 'only aggregate Spearman for it, not per-record predictions'),
]


def _published_ortholog(target, condition, model) -> tuple[np.ndarray, np.ndarray]:
    path = (UPSTREAM['ortholog'] / 'fits' / target / condition / f'seed{SEED}'
            / model / 'predictions.csv')
    rows = [r for r in read_csv(path) if r['partition'] == 'test']
    return (np.array([float(r['y_true']) for r in rows]),
            np.array([float(r['y_pred']) for r in rows]))


def _published_peak(source, target, model) -> tuple[np.ndarray, np.ndarray]:
    task = PEAK_TASKS[source]
    path = UPSTREAM['peak'] / 'fits' / task / model / str(SEED) / 'predictions.csv'
    rows = [r for r in read_csv(path) if r['gene'] == target]
    return (np.array([float(r['y_true']) for r in rows]),
            np.array([float(r['y_pred']) for r in rows]))


def _ours_ortholog(target, condition, arm, tensors, columns):
    directory = UPSTREAM['ortholog']
    frame = load_frame(directory)
    table = {row['record_id']: row for row in read_csv(DATA)}
    parts = {'train': [], 'validation': []}
    for row in read_csv(directory / f'subsets/{target}/{condition}_seed{SEED}.csv'):
        parts[row['split']].append(table[row['record_id']])
    test = [table[r['record_id']]
            for r in read_csv(directory / 'test_records.csv')
            if r['target'] == target]
    bundles = {p: A.encode(v, frame, tensors) for p, v in parts.items()}
    bundles['test'] = A.encode(test, frame, tensors)
    y = {p: A.labels(v) for p, v in parts.items()}
    y['test'] = A.labels(test)
    return _fit_predict(bundles, y, columns[arm])


def _ours_peak(source, target, arm, tensors, columns):
    directory = UPSTREAM['peak']
    frame = load_frame(directory)
    records = {row['record_id']: row for row in read_csv(directory / 'records.csv')}
    parts = {'train': [], 'validation': []}
    for row in read_csv(directory / f'subsets/{PEAK_TASKS[source]}/{SEED}.csv'):
        parts[row['role']].append(records[row['record_id']])
    test = [records[r['record_id']] for r in read_csv(directory / 'test_records.csv')
            if records[r['record_id']]['gene'] == target]
    bundles = {p: _cgre_frame_encode(v, frame, tensors) for p, v in parts.items()}
    bundles['test'] = _cgre_frame_encode(test, frame, tensors)
    y = {p: A.labels(v) for p, v in parts.items()}
    y['test'] = A.labels(test)
    return _fit_predict(bundles, y, columns[arm])


def _fit_predict(bundles, y, columns):
    sliced = {p: dataclasses.replace(b, z=b.z[:, columns]) for p, b in bundles.items()}
    lo, hi = float(np.min(y['train'])), float(np.max(y['train']))
    init = link.warm_start(sliced['train'].summed_z(), y['train'], lo, hi)
    batches = {p: A.Arm.batch(b) for p, b in sliced.items()}
    model, _ = link.fit(lambda: A.Additive(len(columns), init),
                        batches['train'], y['train'],
                        batches['validation'], y['validation'], seed=SEED)
    return y['test'], link.predict(model, batches['test'])


def gather(case, tensors, columns) -> dict:
    out = {}
    wanted = case.get('models', MODEL_ORDER)
    if case['kind'] == 'ortholog':
        if 'mlp' in wanted:
            out['mlp'] = _published_ortholog(case['target'], case['condition'],
                                             'mlp_small')
        if 'cnn' in wanted:
            out['cnn'] = _published_ortholog(case['target'], case['condition'],
                                             'CNN_Jannis_OHE')
        for name, arm in ARM_OF.items():
            if name in wanted:
                out[name] = _ours_ortholog(case['target'], case['condition'], arm,
                                           tensors, columns)
    else:
        if 'mlp' in wanted:
            out['mlp'] = _published_peak(case['source'], case['target'], 'MLP')
        if 'cnn' in wanted:
            out['cnn'] = _published_peak(case['source'], case['target'], 'CNN_OHE')
        for name, arm in ARM_OF.items():
            if name in wanted:
                out[name] = _ours_peak(case['source'], case['target'], arm,
                                       tensors, columns)
    return out


def _style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#AAB2BF')
    ax.tick_params(colors='#344052', labelsize=9)


def draw(case, data, output: Path) -> None:
    plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42})
    models = [m for m in MODEL_ORDER if m in data]
    truth = data[models[0]][0]
    lo = min(float(np.min(truth)), *(float(np.min(p)) for _, p in data.values()))
    hi = max(float(np.max(truth)), *(float(np.max(p)) for _, p in data.values()))
    pad = 0.05 * (hi - lo)
    lo, hi = lo - pad, hi + pad

    fig, axes = plt.subplots(2, len(models), figsize=(4.15 * len(models), 8.2),
                             squeeze=False,
                             gridspec_kw=dict(height_ratios=[1.25, 1]))
    for column, model in enumerate(models):
        y_true, y_pred = data[model]
        score = metrics(y_true, y_pred)

        top = axes[0, column]
        top.plot([lo, hi], [lo, hi], color='#C2CAD6', linewidth=1.1, zorder=1)
        top.scatter(y_true, y_pred, s=5, alpha=0.18, linewidths=0,
                    color=COLOURS['pred'], zorder=2)
        top.set_xlim(lo, hi)
        top.set_ylim(lo, hi)
        top.set_aspect('equal')
        _style(top)
        top.set_title(TITLES[model], fontsize=11, color='#182535', pad=10)
        if column == 0:
            top.set_ylabel('Predicted log₁₀ brightness', fontsize=10)
        top.set_xlabel('Measured', fontsize=10)
        top.text(0.04, 0.96,
                 f"ρ = {score['spearman']:+.3f}\nR² = {score['r2']:+.3f}",
                 transform=top.transAxes, va='top', ha='left', fontsize=10,
                 color='#182535',
                 bbox=dict(boxstyle='round,pad=0.35', facecolor='white',
                           edgecolor='#DDE2EA'))

        low = axes[1, column]
        bins = np.linspace(lo, hi, 60)
        low.hist(y_true, bins=bins, color=COLOURS['true'], alpha=0.55,
                 density=True, label='measured')
        low.hist(y_pred, bins=bins, color=COLOURS['pred'], alpha=0.55,
                 density=True, label='predicted')
        low.set_xlim(lo, hi)
        _style(low)
        low.set_xlabel('log₁₀ brightness', fontsize=10)
        if column == 0:
            low.set_ylabel('Density', fontsize=10)
            low.legend(frameon=False, fontsize=9, loc='upper left')
        # Spread of the predictions matters as much as the two distances: a
        # model can keep a decent Spearman while collapsing onto a near-constant
        # value, and the ratio makes that visible instead of implied.
        ratio = float(np.std(y_pred)) / max(float(np.std(y_true)), 1e-12)
        low.text(0.97, 0.96,
                 f"Wasserstein {score['wasserstein']:.2f}\n"
                 f"JS {score['js_divergence']:.2f}\n"
                 f"SD ratio {ratio:.2f}",
                 transform=low.transAxes, va='top', ha='right', fontsize=9.5,
                 color='#B0452F' if ratio < 0.25 else '#5B6878')

    wrapped = '\n'.join(textwrap.wrap(case['caption'], width=46 * len(models)))
    fig.suptitle(wrapped, fontsize=13, color='#182535', y=0.995,
                 va='top', linespacing=1.4)
    fig.tight_layout(rect=(0, 0, 1, 0.995 - 0.035 * wrapped.count('\n') - 0.045))
    for path in (output.with_suffix('.png'), output.with_suffix('.pdf')):
        fig.savefig(path, dpi=200)
        print(f'wrote {path}')
    plt.close(fig)


if __name__ == '__main__':
    tensors, names = build_combined()
    specs = arm_specs(names)
    index = {name: i for i, name in enumerate(names)}
    columns = {arm: [index[n] for n in specs[arm]] for arm in ARM_OF.values()}
    PUBLISHED.mkdir(parents=True, exist_ok=True)
    for case in CASES:
        data = gather(case, tensors, columns)
        draw(case, data, PUBLISHED / f"true_vs_predicted_{case['key']}")
