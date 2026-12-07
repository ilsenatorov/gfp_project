"""Matched RQ1 single-source MLP ablation: training-fitted rank targets."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
import random

import numpy as np
import torch
from scipy.stats import rankdata, spearmanr
from scripts import peak_matrix_expanded as parent
from scripts import peak_matrix_black_tests as black
from scripts.peak_rotation.common import ROOT, read_csv, write_csv, digest

RAW = Path('/data/users/akolchina/gfp_project/peak_rank_normalized_seed42_44')
PUB = ROOT / 'results/peak_rank_normalized_seed42_44'
TRAIN = parent.engine.train


def hashes():
    return {**parent.previous.hashes(), str(Path(__file__).relative_to(ROOT)): digest(Path(__file__))}


def configure(d):
    parent.configure(d)
    parent.engine.hashes = hashes
    parent.engine.PUB = PUB


def prepare(d):
    if (d / 'protocol.json').exists():
        raise FileExistsError('Frozen experiment exists')
    d.mkdir(parents=True, exist_ok=True)
    (d / 'condor').mkdir(exist_ok=True)
    old = json.loads((parent.RAW / 'protocol.json').read_text())
    tasks = {k: v for k, v in old['tasks'].items() if v['tier'] == 1 and len(v['source_groups']) == 1}
    assert len(tasks) == 9
    for name in ['records.csv', 'test_records.csv', 'alignment.json']:
        shutil.copy2(parent.RAW / name, d / name)
    manifests = {}
    for task in tasks:
        for seed in [42, 43, 44]:
            path = Path('subsets') / task / f'{seed}.csv'
            (d / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(parent.RAW / path, d / path)
            manifests[str(path)] = digest(d / path)
            assert manifests[str(path)] == old['manifests'][str(path)]
    p = dict(tasks=tasks, seeds=[42, 43, 44], models=['mlp_small'],
        mlp_settings=old['mlp_settings'], cnn_settings=old['cnn_settings'],
        dataset_sha256=digest(d / 'records.csv'), tests_sha256=digest(d / 'test_records.csv'),
        alignment_sha256=digest(d / 'alignment.json'), manifests=manifests, source_hashes=hashes(),
        parent_protocol_sha256=digest(parent.RAW / 'protocol.json'),
        baseline_sha256=digest(black.PUB / 'per_seed_metrics.csv'),
        extra_tests_sha256=digest(black.RAW / 'additional_tests.csv'),
        transform='(average_training_rank - 1)/(n_train - 1); validation interpolated using training-only knots, clipped to endpoint ranks')
    (d / 'protocol.json').write_text(json.dumps(p, indent=2) + '\n')
    configure(d)
    parent.engine.audit(d)
    PUB.mkdir(parents=True, exist_ok=True)
    for name in ['protocol.json', 'split_audit.csv']:
        shutil.copy2(d / name, PUB / name)
    audits = []
    for path in sorted((ROOT / 'data/raw/aa/unscaled').glob('*.csv')):
        rows = read_csv(path)
        kept = [r for r in rows if not any(r.get(k, '').startswith('wt_ctrl') for k in ['gene', 'aa_genotype'])]
        for gene in sorted({r['gene'] for r in kept}):
            a = [r for r in kept if r['gene'] == gene]
            audits.append(dict(file=path.name, sha256=digest(path), gene=gene, rows=len(a),
                controls_in_file=len(rows)-len(kept),
                raw_scaled_spearman=spearmanr([float(r['brightness']) for r in a], [float(r['2018_gates']) for r in a]).statistic))
    write_csv(PUB / 'raw_scaling_audit.csv', audits)
    (PUB / 'REPORT.md').write_text('# Does target scaling explain WT transfer performance?\n\nStatus: prepared.\n\n'
        'Single-source MLP rows from expanded RQ1: cgreGFP, avGFP, amacGFP, ppluGFP, four artificial peaks and pooled Minis. '
        '**2,508 training + 836 validation sequences; seeds 42–44.** All split manifests, architecture, optimizer, '
        '30-epoch maximum, patience 10, batch size 32 and learning rate 0.001 match the baseline exactly.\n\n'
        'Training labels use `(average rank − 1)/(2508 − 1)` within each selected source training set, retaining ties. '
        'Validation labels use interpolation through the training-fitted rank knots, clipped at the endpoints. '
        'Neither validation nor test labels determine the transformation. Test fluorescence values and all 13 test sets are unchanged. '
        'Baseline scores reuse only seeds 42–44; no baseline retraining.\n\n'
        'This tests sensitivity to target scale/distribution, not a pure raw-versus-calibrated ablation: '
        'rank normalization also changes the MSE learning objective. Raw files are archived unchanged; their manually added '
        '`wt_ctrl*` rows are filtered from the calibration audit using both gene and genotype. '
        '`brightness` is unscaled; `2018_gates` is rescaled, per collaborator clarification. '
        'Existing approved fluorescence labels supply the rank transform, preserving the matched dataset.\n\n'
        '[Raw/rescaled rank audit](raw_scaling_audit.csv) · [Protocol](protocol.json) · [Split audit](split_audit.csv)\n')
    lines, nodes = [], []
    for task in tasks:
        for seed in p['seeds']:
            node = f'FIT{len(nodes):02d}'; nodes.append(node)
            lines += [f'JOB {node} condor/peak_rank_normalized.sub', f'VARS {node} task="{task}" seed="{seed}"']
    lines += ['JOB FINAL condor/peak_rank_normalized_finalize.sub', 'PARENT ' + ' '.join(nodes) + ' CHILD FINAL']
    (ROOT / 'condor/peak_rank_normalized.dag').write_text('\n'.join(lines) + '\n')
    print('Prepared 27 matched MLP fits', flush=True)


def run(args):
    d = args.directory
    p = json.loads((d / 'protocol.json').read_text())
    assert digest(d / 'test_records.csv') == p['tests_sha256']
    assert digest(d / 'alignment.json') == p['alignment_sha256']
    table = parent.engine.load_table(d)
    manifest = read_csv(d / 'subsets' / args.task / f'{args.seed}.csv')
    values = np.array([float(table[r['record_id']]['target_log10']) for r in manifest if r['role'] == 'train'])
    ranks = (rankdata(values, method='average') - 1) / (len(values) - 1)
    knots, indices = np.unique(values, return_index=True)
    knot_ranks = ranks[indices]
    out = d / 'fits' / args.task / 'mlp_small' / str(args.seed)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / 'rank_transform.csv', [dict(fluorescence=v, rank_target=q) for v, q in zip(knots, knot_ranks)])
    def rank_train(model, xt, yt, xv, yv, *settings):
        val = np.array([float(table[r['record_id']]['target_log10']) for r in manifest if r['role'] == 'validation'])
        return TRAIN(model, xt, torch.tensor(ranks, dtype=yt.dtype), xv,
            torch.tensor(np.interp(val, knots, knot_ranks), dtype=yv.dtype), *settings)
    parent.engine.train = rank_train
    parent.engine.run(args)


def finalize(d):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    p = json.loads((d / 'protocol.json').read_text())
    assert digest(black.PUB / 'per_seed_metrics.csv') == p['baseline_sha256']
    assert digest(black.RAW / 'additional_tests.csv') == p['extra_tests_sha256']
    baseline = {(r['task'], int(r['seed']), r['test_gene']): float(r['spearman'])
                for r in read_csv(black.PUB / 'per_seed_metrics.csv')}
    extra = read_csv(black.RAW / 'additional_tests.csv')
    x = parent.engine.encode_aligned(extra, None)
    torch.set_num_threads(1)
    results = []
    for task in p['tasks']:
        for seed in p['seeds']:
            folder = d / 'fits' / task / 'mlp_small' / str(seed)
            done = json.loads((folder / 'complete.json').read_text())
            assert done['protocol_sha256'] == digest(d / 'protocol.json')
            assert done['predictions_sha256'] == digest(folder / 'predictions.csv')
            pred = read_csv(folder / 'predictions.csv')
            model = parent.engine.AlignedModel(235, 'mlp_small')
            model.load_state_dict(torch.load(folder / 'model.pt', map_location='cpu', weights_only=False)['state_dict'])
            q = parent.engine.predict_encoded(model, x).numpy()
            additional = [dict(record_id=r['record_id'], gene=r['test_group'], y_true=r['target_log10'], y_pred=float(v)) for r, v in zip(extra, q)]
            write_csv(folder / 'additional_black_predictions.csv', additional)
            groups = defaultdict(list)
            for r in pred + additional:
                groups[parent.group(r['gene'])].append(r)
            groups['All black dots'] = sum([groups[g] for g in ['cgre_black_dots', 'amac_black_dots', 'pplu_black_dots']], [])
            for gene in black.TESTS:
                a = groups[gene]
                score = spearmanr([float(r['y_true']) for r in a], [float(r['y_pred']) for r in a]).statistic
                b = baseline[task, seed, gene]
                results.append(dict(task=task, source=p['tasks'][task]['label'], seed=seed, test_gene=gene,
                    baseline=b, rank_normalized=score, delta=score-b))
    write_csv(PUB / 'per_seed_comparison.csv', results)
    summary = []
    for task in p['tasks']:
        for gene in black.TESTS:
            a = [r for r in results if r['task'] == task and r['test_gene'] == gene]
            entry = dict(task=task, source=p['tasks'][task]['label'], test_gene=gene)
            for metric in ['baseline', 'rank_normalized', 'delta']:
                vals = [r[metric] for r in a]
                entry[metric] = np.mean(vals); entry[metric + '_sd'] = np.std(vals, ddof=1)
            summary.append(entry)
    write_csv(PUB / 'summary.csv', summary)
    cmap = LinearSegmentedColormap.from_list('pink_blue', ['#BD4386', '#FAF8FA', '#2675AE'])
    plt.rcParams.update({'font.size': 11, 'pdf.fonttype': 42})
    tasks = list(p['tasks'])
    for metric in ['baseline', 'rank_normalized', 'delta']:
        a = {(r['task'], r['test_gene']): r for r in summary}
        vals = np.array([[a[t, g][metric] for g in black.TESTS] for t in tasks])
        limit = max(.01, np.max(np.abs(vals))) if metric == 'delta' else 1
        fig, ax = plt.subplots(figsize=(25, 7), layout='constrained')
        im = ax.imshow(vals, vmin=-limit, vmax=limit, cmap=cmap, aspect='auto')
        ax.set_xticks(range(len(black.TESTS)), [black.NAMES.get(g, g) for g in black.TESTS], rotation=30, ha='right')
        ax.set_yticks(range(len(tasks)), [p['tasks'][t]['label'] for t in tasks])
        for i, t in enumerate(tasks):
            for j, g in enumerate(black.TESTS):
                r = a[t, g]
                ax.text(j, i, f"{r[metric]:+.3f}\n± {r[metric+'_sd']:.3f}" if metric == 'delta' else f"{r[metric]:.3f}\n± {r[metric+'_sd']:.3f}", ha='center', va='center', color='black', fontsize=9)
        title = {'baseline': 'Baseline Spearman', 'rank_normalized': 'Rank-normalized training: Spearman', 'delta': 'Spearman change: rank-normalized minus baseline'}[metric]
        ax.set_title(title + '\nMLP · 2,508 training sequences · seeds 42–44')
        ax.set_ylabel('Training source'); ax.set_xlabel('Frozen test set')
        fig.colorbar(im, ax=ax, shrink=.8)
        for ext in ['png', 'pdf']:
            fig.savefig(PUB / f'{metric}_spearman.{ext}', dpi=220, bbox_inches='tight')
        plt.close(fig)
    report = PUB / 'REPORT.md'
    s = report.read_text().split('\n## Results\n')[0].replace('Status: prepared.', 'Status: complete.').replace('Status: submitted.', 'Status: complete.')
    s += '\n## Results\n\n![Rank-normalized Spearman](rank_normalized_spearman.png)\n\n![Change](delta_spearman.png)\n\n[Baseline heatmap](baseline_spearman.png) · [Per-seed comparisons](per_seed_comparison.csv) · [Means and SD](summary.csv)\n\n'
    s += '| Test peak | Baseline: WT vs best other artificial peak | Rank targets: WT vs best other artificial peak |\n|---|---:|---:|\n'
    wins = [0, 0]
    for gene in parent.previous.PEAKS:
        relevant = [r for r in summary if r['test_gene'] == gene]
        wt = next(r for r in relevant if r['source'] == 'cgreGFP')
        others = [r for r in relevant if r['source'] in parent.previous.PEAKS and r['source'] != gene]
        cells = []
        for i, metric in enumerate(['baseline', 'rank_normalized']):
            best = max(others, key=lambda r: r[metric]); wins[i] += wt[metric] > best[metric]
            cells.append(f"{wt[metric]:.3f} vs {best[metric]:.3f} ({best['source']})")
        s += f"| {gene} | {' | '.join(cells)} |\n"
    s += f'\nWT exceeds the best other artificial source on {wins[0]}/4 peaks with baseline targets and {wins[1]}/4 after rank normalization. '
    s += ('The WT advantage persists, so target scaling alone does not explain it.' if wins[1] >= wins[0] else 'The WT advantage is reduced; target-scale sensitivity may contribute, but this does not establish scaling as the sole cause.')
    s += ' The best alternative is descriptive selection from these test results, not an independently validated winner. '
    s += 'Differences are paired by seed; three seeds provide limited precision. Rank normalization changes label spacing and MSE weighting as well as scale.\n'
    report.write_text(s)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'run', 'finalize'])
    parser.add_argument('--directory', type=Path, default=RAW)
    parser.add_argument('--task'); parser.add_argument('--seed', type=int)
    parser.add_argument('--model', default='mlp_small'); parser.add_argument('--device', default='cpu')
    args = parser.parse_args(); configure(args.directory)
    {'prepare': lambda: prepare(args.directory), 'run': lambda: run(args), 'finalize': lambda: finalize(args.directory)}[args.action]()
