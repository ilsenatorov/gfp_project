"""Add Linear and Aubin fits to the frozen peak-versus-WT benchmark.

This companion deliberately reuses the already frozen manifests, tests and
training settings without changing the protocol used by running MLP/CNN jobs.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts import peak_minis_transfer as benchmark
from scripts.peak_rotation.common import ROOT, digest

MODELS = ['aubin_1_10_1', 'aubin_linear']
RAW = benchmark.RAW
PUB = benchmark.PUB


def prepare(directory):
    parent = json.loads((directory/'protocol.json').read_text())
    benchmark.audit(directory)
    protocol = {
        'parent_protocol_sha256': digest(directory/'protocol.json'),
        'models': MODELS,
        'seeds': parent['seeds'],
        'tasks': list(parent['tasks']),
        'training_settings': parent['mlp_settings'],
        'implementation_sha256': digest(Path(__file__)),
        'policy': 'Exact frozen parent manifests, validation sets and tests; CPU models use the parent non-CNN training settings.'
    }
    path = directory/'cpu_models_protocol.json'
    path.write_text(json.dumps(protocol, indent=2)+'\n')
    PUB.mkdir(parents=True, exist_ok=True)
    (PUB/'cpu_models_protocol.json').write_text(path.read_text())
    lines, nodes = [], []
    for task in parent['tasks']:
        for model in MODELS:
            for seed in parent['seeds']:
                node = f'FIT_{len(nodes):03d}'; nodes.append(node)
                lines += [
                    f'JOB {node} condor/peak_minis_transfer_cpu_models.sub',
                    f'VARS {node} directory="{directory}" task="{task}" model="{model}" seed="{seed}"',
                    f'CATEGORY {node} CPU']
    lines += ['JOB FINAL condor/peak_minis_transfer_cpu_finalize.sub',
              f'VARS FINAL directory="{directory}"',
              'PARENT '+' '.join(nodes)+' CHILD FINAL', 'MAXJOBS CPU 40']
    (ROOT/'condor/peak_minis_transfer_cpu_models.dag').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'jobs': len(nodes), 'models': MODELS, 'tasks': len(parent['tasks'])}, indent=2))


def run(args):
    frozen = json.loads((args.directory/'cpu_models_protocol.json').read_text())
    assert frozen['parent_protocol_sha256'] == digest(args.directory/'protocol.json')
    assert frozen['implementation_sha256'] == digest(Path(__file__))
    benchmark.run(SimpleNamespace(directory=args.directory, task=args.task,
                                  model=args.model, seed=args.seed, device='cpu'))


def finalize(directory):
    frozen = json.loads((directory/'cpu_models_protocol.json').read_text())
    assert frozen['parent_protocol_sha256'] == digest(directory/'protocol.json')
    completed = []
    for task in frozen['tasks']:
        for model in MODELS:
            for seed in frozen['seeds']:
                path = directory/'fits'/task/model/str(seed)/'complete.json'
                record = json.loads(path.read_text())
                assert record['protocol_sha256'] == frozen['parent_protocol_sha256']
                completed.append(str(path.relative_to(directory)))
    marker = {'status': 'complete', 'n_fits': len(completed),
              'parent_protocol_sha256': frozen['parent_protocol_sha256'],
              'fits': completed}
    (directory/'cpu_models_complete.json').write_text(json.dumps(marker, indent=2)+'\n')
    (PUB/'cpu_models_complete.json').write_text(json.dumps(marker, indent=2)+'\n')
    print(f'Validated {len(completed)} Linear/Aubin fits')


def finalize_all(directory):
    """Publish four-model panels after both DAGs have completed."""
    finalize(directory)
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    parent = json.loads((directory/'protocol.json').read_text())
    models = ['aubin_1_10_1', 'aubin_linear', 'mlp_small', 'CNN_Jannis_OHE']
    labels = ['Aubin', 'Linear', 'MLP', 'CNN on OHE']
    colors = ['#0072B2', '#E69F00', '#CC79A7', '#56B4E9']
    rows, qc_rows = [], []
    for task, spec in parent['tasks'].items():
        for model in models:
            for seed in parent['seeds']:
                out = directory/'fits'/task/model/str(seed)
                complete = json.loads((out/'complete.json').read_text())
                assert complete['protocol_sha256'] == digest(directory/'protocol.json')
                assert complete['predictions_sha256'] == digest(out/'predictions.csv')
                qc_rows.append({'task': task, 'model': model, 'seed': seed, **complete['qc']})
                if model == 'CNN_Jannis_OHE' and complete['qc']['prediction_sd_ratio'] < .05:
                    raise RuntimeError(f'Collapsed CNN excluded from publication: {task}, seed {seed}')
                predictions = benchmark.read_csv(out/'predictions.csv')
                for target in spec['targets']:
                    values = [row for row in predictions if row['gene'] == target]
                    if values:
                        score = benchmark.metrics(
                            [float(row['y_true']) for row in values],
                            [float(row['y_pred']) for row in values])
                        rows.append(dict(task=task, target=target, model=model, seed=seed,
                                         n_train=spec['n_train'],
                                         n_validation=spec['n_validation'], **score))
    frame = pd.DataFrame(rows)
    frame.to_csv(PUB/'per_seed_metrics.csv', index=False)
    pd.DataFrame(qc_rows).to_csv(PUB/'training_qc.csv', index=False)
    summary = frame.groupby(['task','target','model','n_train','n_validation'])[
        ['pearson','spearman','r2']].agg(['mean','std'])
    summary.to_csv(PUB/'summary.csv')
    for design in ['maximum', 'matched']:
        for metric, ylabel in [('pearson','Pearson r'),('spearman','Spearman ρ'),('r2','R²')]:
            fig, axes = plt.subplots(2, 2, figsize=(18, 10), sharey=True)
            for ax, target in zip(axes.flat, benchmark.PEAKS):
                tasks = (['max_wt', f'max_diverse__{target}'] if design == 'maximum'
                         else ['matched_wt', f'matched_diverse__{target}', 'matched_wt'])
                targets = ([target, target] if design == 'maximum'
                           else [target, target, 'cgreGFP'])
                ticks = []
                for task, predicted in zip(tasks, targets):
                    n_train = parent['tasks'][task]['n_train']
                    direction = ('WT → '+target if task.endswith('wt') and predicted == target
                                 else 'Other + Minis → '+target if 'diverse' in task
                                 else 'WT → WT')
                    ticks.append(f'{direction}\nn={n_train:,}')
                width = .2
                for index, (model, label, color) in enumerate(zip(models, labels, colors)):
                    stats = [summary.loc[(task, predicted, model,
                              parent['tasks'][task]['n_train'],
                              parent['tasks'][task]['n_validation']), metric]
                             for task, predicted in zip(tasks, targets)]
                    x = np.arange(len(tasks)) + (index - 1.5) * width
                    means = [stat['mean'] for stat in stats]
                    ax.bar(x, means, width, yerr=[stat['std'] for stat in stats],
                           capsize=3, color=color, label=label)
                    if metric == 'r2':
                        for xx, value in zip(x, means):
                            if value < -1:
                                ax.plot(xx, -.97, marker='v', color='#333333', markersize=5)
                ax.set_title(target, fontsize=16)
                ax.set_xticks(range(len(tasks)), ticks, fontsize=10)
                ax.set_ylim(-1, 1)
                ax.set_ylabel(ylabel, fontsize=14)
                ax.axhline(0, color='gray', lw=.6)
                ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True)
            title = ('Maximum available source data' if design == 'maximum' else
                     f'Matched source budget: {benchmark.MATCHED_TRAIN:,} training sequences')
            fig.suptitle(title, fontsize=20)
            fig.legend(*axes.flat[0].get_legend_handles_labels(), loc='upper center',
                       bbox_to_anchor=(.5, .95), ncol=4, frameon=False)
            fig.tight_layout(rect=(0, 0, 1, .91))
            for extension in ['png','pdf','svg']:
                fig.savefig(PUB/f'{design}_{metric}.{extension}', dpi=300,
                            bbox_inches='tight')
            plt.close(fig)
    report = [
        '# Artificial-peak prediction from WT or all other peaks', '',
        '**Status: complete. All predefined fits passed QC; no collapsed CNN seed is displayed.**', '',
        'Each large artificial peak is predicted from either natural cgreGFP WT or the other three large artificial peaks plus all 11 Minis. The target is absent from training and validation; evaluation uses its original frozen test. Models are Aubin, Linear, MLP and CNN on OHE; seeds are 42–46.', '',
        '## Designs', '',
        '**Maximum data:** each source retains 20% for source-only validation and contributes all remaining records to training. Source sizes therefore differ and are printed on the x-axis.', '',
        f'**Matched budget:** every condition uses {benchmark.MATCHED_TRAIN:,} training and {parent["matched_validation"]:,} source-validation records. The diverse mixture uses capped equal water-filling so all eligible large and Mini landscapes contribute. WT → WT is the in-domain reference.', '',
        'CNN training uses 60 mandatory epochs, up to 120 epochs, with 20-epoch patience counted only after epoch 60. Checkpoints use source-validation MSE only.', '',
        '## Maximum-data comparison', '']
    for metric in ['pearson','spearman','r2']:
        report += [f'![Maximum {metric}](maximum_{metric}.png)', '']
    report += ['## Matched-budget comparison', '']
    for metric in ['pearson','spearman','r2']:
        report += [f'![Matched {metric}](matched_{metric}.png)', '']
    report += ['▼ marks mean R² below −1; tables retain exact values.', '',
               '[Per-seed metrics](per_seed_metrics.csv) · [Summary](summary.csv) · [Training QC](training_qc.csv) · [Sample counts](sample_counts.csv) · [Split audit](split_audit.csv) · [Protocols](protocol.json)']
    (PUB/'REPORT.md').write_text('\n'.join(report)+'\n')
    print('Published combined four-model report')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'run', 'finalize', 'finalize-all'])
    parser.add_argument('--directory', type=Path, default=RAW)
    parser.add_argument('--task')
    parser.add_argument('--model', choices=MODELS)
    parser.add_argument('--seed', type=int)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.directory)
    elif args.action == 'run':
        run(args)
    elif args.action == 'finalize':
        finalize(args.directory)
    else:
        finalize_all(args.directory)
