"""Validate, summarize and plot the structural-feature global epistasis fits."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts.ortholog_holdout.common import GENES, condition_id, digest, read_csv, sources_for, write_csv
from scripts.regression_metrics import metrics
from .common import DATA, MODEL, PUBLISHED

COLOR = '#0072B2'
SHORT = {'cgreGFP': 'cgre', 'amacGFP': 'amac', 'ppluGFP': 'pplu', 'avGFP': 'av'}
METRICS = [('spearman', 'Spearman ρ'), ('pearson', 'Pearson r'), ('r2', 'R²')]


def collect(directory):
    protocol = json.loads((directory / 'protocol.json').read_text())
    assert digest(DATA) == protocol['dataset_sha256']
    table = {row['record_id']: row for row in read_csv(DATA)}
    tests = read_csv(directory / 'test_records.csv')
    assert digest(directory / 'test_records.csv') == protocol['test_records_sha256']
    per_run, inputs = [], {}
    for target in GENES:
        expected = {row['record_id'] for row in tests if row['target'] == target}
        for condition in protocol['conditions'][target]:
            for seed in protocol['seeds']:
                out = directory / 'fits' / target / condition / f'seed{seed}' / MODEL
                report = json.loads((out / 'metrics.json').read_text())
                assert report['protocol_sha256'] == digest(directory / 'protocol.json')
                assert report['implementation_hashes'] == protocol['implementation_hashes']
                assert digest(out / 'predictions.csv') == report['predictions_sha256']
                predictions = [row for row in read_csv(out / 'predictions.csv') if row['partition'] == 'test']
                assert {row['record_id'] for row in predictions} == expected
                assert all(row['gene'] == target for row in predictions)
                assert all(float(row['y_true']) == float(table[row['record_id']]['target_log10']) for row in predictions)
                score = metrics([float(row['y_true']) for row in predictions], [float(row['y_pred']) for row in predictions])
                for name, _ in METRICS:
                    np.testing.assert_allclose(score[name], report['metrics']['test'][name], rtol=1e-10, atol=1e-12)
                per_run.append(dict(target=target, condition=condition, seed=seed, model=MODEL, lam=report['lam'],
                                    n_train=protocol['n_train'], n_validation=protocol['n_validation'], **score))
                inputs[str((out / 'metrics.json').relative_to(directory))] = digest(out / 'metrics.json')
    grouped = defaultdict(list)
    for row in per_run: grouped[row['target'], row['condition']].append(row)
    summary = []
    for (target, condition), rows in grouped.items():
        item = dict(target=target, condition=condition, n_sources=condition.count('+') + 1, model=MODEL,
                    n_runs=len(rows), n_test=rows[0]['n'], n_train=rows[0]['n_train'], n_validation=rows[0]['n_validation'])
        for metric in ['spearman', 'pearson', 'r2', 'rmse']:
            values = [row[metric] for row in rows]
            item[metric + '_mean'] = float(np.mean(values)); item[metric + '_sd'] = float(np.std(values, ddof=1))
            item[metric + '_runs_json'] = json.dumps(values)
        summary.append(item)
    return protocol, per_run, summary, inputs


def style(ax):
    ax.spines[['top', 'right']].set_visible(False); ax.spines[['left', 'bottom']].set_color('#AAB2BF')
    ax.yaxis.grid(True, color='#DDE2EA', linestyle=':', linewidth=.9); ax.set_axisbelow(True)
    ax.axhline(0, color='#737E8D', linewidth=.8); ax.tick_params(colors='#344052', labelsize=10)


def plot(summary, output, metric, label):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.titlesize': 16, 'axes.labelsize': 13})
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    all_values = [row[metric + '_mean'] for row in summary]
    lower = -1 if metric == 'r2' else max(-1, min(-.1, np.floor((min(all_values) - .08) * 10) / 10))
    for ax, target in zip(axes.flat, GENES):
        conditions = [condition_id(x) for x in sources_for(target)]
        lookup = {row['condition']: row for row in summary if row['target'] == target}
        values = [lookup[c][metric + '_mean'] for c in conditions]; errors = [lookup[c][metric + '_sd'] for c in conditions]
        x = np.arange(len(conditions))
        ax.bar(x, values, color=COLOR, edgecolor='white', linewidth=.5, zorder=3)
        ax.errorbar(x, values, yerr=errors, fmt='none', ecolor='#414B5A', capsize=2, linewidth=.9, zorder=4)
        ax.set_xticks(x, [c.replace('+', '\n+') for c in conditions], fontsize=8)
        ax.set_title(f'Predicted protein: {target}', color='#233044', pad=8)
        ax.set_ylim(lower, 1); style(ax); ax.set_ylabel('Held-out test ' + label)
    note = 'Fixed 14,709-train / 4,903-validation source budget; target protein contributes no training labels.'
    fig.suptitle('Transferability from combinations of other GFP proteins (global epistasis with structural features)',
                 fontsize=15, color='#182535')
    fig.text(.5, -.02, note, ha='center', fontsize=9, color='#4D596A')
    for suffix in ['png', 'pdf', 'svg']: fig.savefig(output / f'four_protein_holdout_{metric}.{suffix}', dpi=240, facecolor='white')
    plt.close(fig)


def report(protocol, summary, output):
    lines = ['# Global epistasis with structural features: four-protein leave-one-out transfer', '',
        '## Question', '',
        'Can each of cgreGFP, amacGFP, ppluGFP and avGFP be predicted from a model fitted on every non-empty '
        'combination of the other three, using no labels from the target protein?', '',
        '## Design', '',
        f'Reuses the design, source budgets ({protocol["n_train"]:,} training / {protocol["n_validation"]:,} '
        'source-validation records per fit, sources weighted equally), target isolation and frozen test records '
        f'of `{protocol["parent"]["results"]}`. The regenerated draws were checked to reproduce that design\'s '
        'published `sample_counts.csv` and `test_records.csv` byte for byte before any fit ran. Five seeds '
        '(42-46) vary source subsampling and initialization; lambda is chosen on source-validation R2 at each '
        'seed independently.', '',
        '## Model', '',
        'A per-mutation-token additive effect (shared across proteins through the alignment column) plus a small '
        'network on chemistry and structure (hydropathy, volume, BLOSUM62, chromophore distance, contact count), '
        'under one sigmoid per training protein. See `scripts/ge_structural/model.py`.', '',
        '## Main figures', '',
        '![Spearman](four_protein_holdout_spearman.png)', '',
        '![Pearson](four_protein_holdout_pearson.png)', '',
        '![R2](four_protein_holdout_r2.png)', '',
        'Each panel names the held-out protein. R2 uses a -1 to 1 display range; exact values are in the table.', '',
        '## Results', '',
        '| Target | Sources | Test n | Spearman | Pearson | R2 | RMSE |',
        '|---|---|---:|---:|---:|---:|---:|']
    for target in GENES:
        for condition in protocol['conditions'][target]:
            row = next(x for x in summary if x['target'] == target and x['condition'] == condition)
            value = lambda m: f'{row[m + "_mean"]:.3f} ± {row[m + "_sd"]:.3f}'
            lines.append(f'| {target} | {condition} | {row["n_test"]} | {value("spearman")} | {value("pearson")} | {value("r2")} | {value("rmse")} |')
    lines += ['', 'Values are mean ± run SD across five seeds. `per_run_scores.csv` has every repeat; '
              '`sample_counts.csv` and `test_records.csv` are identical to the parent design and are copied here '
              'for convenience. This page reports only this model; the parent `results/ortholog_leave_one_out_seed42_46/summary.csv` '
              'holds the other models’ numbers on the same cells.']
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=PUBLISHED); args = parser.parse_args()
    protocol, per_run, summary, inputs = collect(args.directory); args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / 'per_run_scores.csv', per_run); write_csv(args.output / 'summary.csv', summary)
    for metric, label in METRICS: plot(summary, args.output, metric, label)
    report(protocol, summary, args.output)
    for name in ['test_records.csv', 'sample_counts.csv', 'alignment.json', 'protocol.json']:
        (args.output / name).write_bytes((args.directory / name).read_bytes())
    final = dict(status='complete', fits=len(inputs), protocol_sha256=digest(args.directory / 'protocol.json'),
                input_metrics=inputs,
                outputs={p.name: digest(p) for p in args.output.iterdir() if p.is_file() and p.name != 'finalization.json'})
    (args.output / 'finalization.json').write_text(json.dumps(final, indent=2) + '\n')
    print(f'Validated {len(inputs)} fits and wrote {args.output}')


if __name__ == '__main__': main()
