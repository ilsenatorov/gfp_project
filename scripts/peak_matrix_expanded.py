"""Expand RQ1 to ten frozen tests and combinations treating Minis as one group.

Run with ``python -m scripts.peak_matrix_expanded prepare|run|finalize``.
Existing checkpoints are reused only when ordered split manifests, data values,
training settings and code hashes match. New fits use the existing MLP pipeline.
"""
import argparse
from collections import Counter, defaultdict
import itertools
import json
from pathlib import Path
import shutil

from scripts import peak_matrix_species_controls as controls
from scripts import peak_combination_matrix as original
from scripts import peak_black_dots_transfer as base
from scripts import peak_minis_transfer_selected_aa as previous
from scripts import peak_minis_transfer as engine
from scripts.peak_rotation.common import ROOT, read_csv, write_csv, digest

RAW = Path('/data/users/akolchina/gfp_project/peak_matrix_expanded_seed42_46')
PUB = ROOT / 'results/peak_matrix_expanded_seed42_46'
GROUPS = ['cgreGFP', *previous.PEAKS, 'Minis']
SPECIES = ['cgreGFP', 'avGFP', 'amacGFP', 'ppluGFP']
TESTS = ['cgreGFP', *previous.PEAKS, 'cgre_black_dots', 'Minis', *SPECIES[1:]]


def hashes():
    return {**previous.hashes(), str(Path(__file__).relative_to(ROOT)): digest(Path(__file__))}


def configure(d):
    controls.configure(d)
    engine.PUB = PUB
    engine.hashes = hashes


def group(gene):
    return 'Minis' if gene in previous.MINIS else gene


def manifest_key(rows):
    return tuple((r['record_id'], r['gene'], r['role']) for r in rows)


def prepare(d):
    if (d / 'protocol.json').exists():
        raise FileExistsError('Frozen protocol already exists')
    d.mkdir(parents=True, exist_ok=True)
    (d / 'condor').mkdir(exist_ok=True)
    rows = read_csv(controls.RAW / 'records.csv')
    tests = [dict(record_id=r['record_id'], gene=r['gene']) for r in rows if r['split'] == 'test']
    test_sequences = {r['sequence'] for r in rows if r['split'] == 'test'}
    excluded = [r for r in rows if r['split'] != 'test' and r['sequence'] in test_sequences]
    rows = [r for r in rows if r not in excluded]
    write_csv(d / 'records.csv', rows)
    write_csv(d / 'test_records.csv', tests)
    write_csv(d / 'excluded_test_overlaps.csv', excluded)
    shutil.copy2(controls.RAW / 'alignment.json', d / 'alignment.json')
    pools = {role: {g: [r for r in rows if group(r['gene']) == g and r['split'] == role]
                    for g in GROUPS + SPECIES[1:] + [base.BLACK_GENE]}
             for role in ['train', 'validation']}
    combinations = [list(c) for size in range(1, 7) for c in itertools.combinations(GROUPS, size)]
    # Both mixtures without black dots already occur among the combinations.
    combinations += [GROUPS + [base.BLACK_GENE], GROUPS[1:] + [base.BLACK_GENE]]
    old_index = {}
    for old in [original.RAW, controls.RAW]:
        op = json.loads((old / 'protocol.json').read_text())
        assert op['mlp_settings'] == previous.MLP_SETTINGS
        for path in op['manifests']:
            old_index[manifest_key(read_csv(old / path))] = dict(directory=str(old),
                task=Path(path).parent.name, seed=int(Path(path).stem))
    tasks, manifests, counts, tiers, reuse = {}, {}, [], {}, {}
    targets = list(dict.fromkeys(r['gene'] for r in tests))
    for tier in [1, 2, 3]:
        selected = [gs for gs in combinations if len([g for g in gs if g != base.BLACK_GENE]) >= tier]
        n = min(sum(len(pools['train'][g]) for g in gs) for gs in selected)
        v = min(sum(len(pools['validation'][g]) for g in gs) for gs in selected)
        selected += [[g] for g in SPECIES if [g] not in selected]
        selected.sort(key=lambda gs: SPECIES.index(gs[0]) if len(gs) == 1 and gs[0] in SPECIES else 4)
        tiers[str(tier)] = dict(n_train=n, n_validation=v, n_rows=len(selected))
        for i, gs in enumerate(selected):
            task = f'tier{tier}__row{i:02d}'
            sources = [g for g in targets if group(g) in gs]
            tasks[task] = dict(kind='combination', sources=sources, source_groups=gs,
                targets=targets, n_train=n, n_validation=v, tier=tier,
                label=' + '.join('Black cgre' if g == base.BLACK_GENE else g for g in gs))
            for seed in previous.SEEDS:
                manifest = []
                for role, budget in [('train', n), ('validation', v)]:
                    subset, _ = engine.allocate_balanced({g: pools[role][g] for g in gs},
                        budget, seed + (10000 if role == 'validation' else 0))
                    manifest += [dict(record_id=r['record_id'], gene=r['gene'], role=role) for r in subset]
                    counts += [dict(task=task, seed=seed, role=role, gene=g, n=c)
                               for g, c in sorted(Counter(r['gene'] for r in subset).items())]
                path = d / 'subsets' / task / f'{seed}.csv'
                write_csv(path, manifest)
                manifests[str(path.relative_to(d))] = digest(path)
                if manifest_key(manifest) in old_index:
                    reuse[f'{task}/{seed}'] = old_index[manifest_key(manifest)]
    write_csv(d / 'sample_counts.csv', counts)
    p = dict(tasks=tasks, tiers=tiers, seeds=previous.SEEDS, models=['mlp_small'],
        mlp_settings=previous.MLP_SETTINGS, cnn_settings=previous.CNN_SETTINGS,
        dataset_sha256=digest(d / 'records.csv'), tests_sha256=digest(d / 'test_records.csv'),
        alignment_sha256=digest(d / 'alignment.json'), manifests=manifests,
        source_hashes=hashes(), reuse=reuse,
        inputs={str(controls.RAW / 'records.csv'): digest(controls.RAW / 'records.csv')})
    (d / 'protocol.json').write_text(json.dumps(p, indent=2) + '\n')
    configure(d)
    engine.audit(d)
    nodes, lines = [], []
    for task in tasks:
        for seed in previous.SEEDS:
            node = f'FIT_{len(nodes):04d}'
            nodes.append(node)
            lines += [f'JOB {node} condor/peak_matrix_expanded.sub',
                      f'VARS {node} directory="{d}" task="{task}" seed="{seed}"', f'CATEGORY {node} CPU']
    lines += ['JOB FINAL condor/peak_matrix_expanded_finalize.sub', f'VARS FINAL directory="{d}"',
              'PARENT ' + ' '.join(nodes) + ' CHILD FINAL', 'MAXJOBS CPU 40']
    (ROOT / 'condor/peak_matrix_expanded.dag').write_text('\n'.join(lines) + '\n')
    PUB.mkdir(parents=True, exist_ok=True)
    for name in ['protocol.json', 'sample_counts.csv', 'split_audit.csv', 'alignment.json', 'excluded_test_overlaps.csv']:
        shutil.copy2(d / name, PUB / name)
    test_counts = Counter(group(r['gene']) for r in tests)
    report = ['# RQ1 expanded: ten test groups and Minis combinations', '', 'Status: prepared.', '',
        'MLP, five seeds (42–46). Rows train one model per seed; columns evaluate the same model on each frozen test.', '',
        '| Matrix | Train per row | Validation per row | Rows |', '|---|---:|---:|---:|']
    for tier, t in tiers.items():
        report.append(f"| {tier} | {t['n_train']:,} | {t['n_validation']:,} | {t['n_rows']} |")
    report += ['', '## Source combinations', '',
        '- All combinations of WT, four artificial peaks and pooled Minis; matrices 1/2/3 start with singles/pairs/triples.',
        '- Minis are one allocation group, with random records sampled from the pooled 11 Minis. Counts per individual Mini are saved.',
        '- Both WT + four peaks + Minis and four peaks + Minis occur among the combinations; each also has a version adding cgre black dots.',
        '- cgreGFP, avGFP, amacGFP and ppluGFP single-species controls appear first in every matrix.',
        '- Capped equal allocation per source group; shortages are redistributed. Black dots are an additional group in the two megamixes.', '',
        '## Held-out evaluation', '',
        'Original test partitions remain frozen. No test sequence may appear in any training or validation set, even under another source name. '
        'One overlapping amac training record was removed. Source-containing columns evaluate independent held-out records from that source; '
        'source-absent columns evaluate transfer. Validation can contain a test landscape only when it is also a training source.', '',
        '| Test column | Sequences |', '|---|---:|']
    report += [f'| {g} | {test_counts[g]:,} |' for g in TESTS]
    report += ['', 'Black dots use only the 17 original held-out cgre records; the 50 train and 17 validation records remain separate. '
        'Their small test size makes correlations less precise. Minis metrics pool all held-out Mini records. '
        'avGFP lacks shared WT-control fluorescence calibration: interpret its absolute-error metrics accordingly.', '',
        'Cross-species encoding uses the existing reference alignment projected onto 235 cgre positions. '
        'Training settings are unchanged. Spearman, Pearson and R² cells show mean ± SD, black text and bold column leaders.', '',
        f'{len(nodes)} task/seed evaluations: {len(reuse)} compatible saved fits can be reused; {len(nodes)-len(reuse)} require training.', '',
        '[Protocol](protocol.json) · [Per-source counts](sample_counts.csv) · [Split audit](split_audit.csv)', '',
        '[Previous five-column matrices](../peak_combination_matrix_seed42_46/REPORT.md)']
    (PUB / 'REPORT.md').write_text('\n'.join(report) + '\n')
    print(json.dumps(dict(tiers=tiers, jobs=len(nodes), reuse=len(reuse), test_counts=test_counts)), flush=True)


def run(args):
    import numpy as np
    import torch
    d = args.directory
    p = json.loads((d / 'protocol.json').read_text())
    assert p['source_hashes'] == hashes()
    assert p['alignment_sha256'] == digest(d / 'alignment.json')
    assert p['dataset_sha256'] == digest(d / 'records.csv')
    assert p['tests_sha256'] == digest(d / 'test_records.csv')
    reuse = p['reuse'].get(f'{args.task}/{args.seed}')
    if not reuse:
        return engine.run(args)
    out = d / 'fits' / args.task / args.model / str(args.seed)
    if (out / 'complete.json').exists():
        assert json.loads((out / 'complete.json').read_text())['protocol_sha256'] == digest(d / 'protocol.json')
        return
    old = Path(reuse['directory'])
    folder = old / 'fits' / reuse['task'] / args.model / str(reuse['seed'])
    op = json.loads((old / 'protocol.json').read_text())
    done = json.loads((folder / 'complete.json').read_text())
    assert done['protocol_sha256'] == digest(old / 'protocol.json')
    assert done['predictions_sha256'] == digest(folder / 'predictions.csv')
    assert op['mlp_settings'] == p['mlp_settings']
    assert all(op['source_hashes'][k] == v for k, v in previous.hashes().items())
    new_path = d / 'subsets' / args.task / f'{args.seed}.csv'
    old_path = old / 'subsets' / reuse['task'] / f"{reuse['seed']}.csv"
    assert digest(new_path) == p['manifests'][str(new_path.relative_to(d))]
    assert digest(old_path) == op['manifests'][str(old_path.relative_to(old))]
    manifest = read_csv(new_path)
    assert manifest_key(manifest) == manifest_key(read_csv(old_path))
    table = engine.load_table(d)
    old_table = {r['record_id']: r for r in read_csv(old / 'records.csv')}
    for r in manifest:
        for field in ['sequence', 'target_log10', 'gene']:
            assert table[r['record_id']][field] == old_table[r['record_id']][field]
    tests = [table[r['record_id']] for r in read_csv(d / 'test_records.csv')]
    torch.set_num_threads(1)
    model = engine.AlignedModel(235, args.model)
    checkpoint = torch.load(folder / 'model.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['state_dict'])
    x = engine.encode_aligned(tests, None)
    pred = engine.predict_encoded(model, x).numpy()
    assert np.isfinite(pred).all()
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / 'predictions.csv', [dict(record_id=r['record_id'], gene=r['gene'],
        y_true=float(r['target_log10']), y_pred=float(q)) for r, q in zip(tests, pred)])
    # Store immutable provenance instead of duplicating the checkpoint.
    (out / 'complete.json').write_text(json.dumps(dict(protocol_sha256=digest(d / 'protocol.json'),
        predictions_sha256=digest(out / 'predictions.csv'), qc=done['qc'],
        reused_checkpoint=str(folder / 'model.pt'), checkpoint_sha256=digest(folder / 'model.pt'))) + '\n')


def finalize(d):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from scripts.regression_metrics import metrics
    p = json.loads((d / 'protocol.json').read_text())
    out = []
    for task, spec in p['tasks'].items():
        for seed in p['seeds']:
            folder = d / 'fits' / task / 'mlp_small' / str(seed)
            done = json.loads((folder / 'complete.json').read_text())
            assert done['protocol_sha256'] == digest(d / 'protocol.json')
            assert done['predictions_sha256'] == digest(folder / 'predictions.csv')
            values = defaultdict(list)
            for r in read_csv(folder / 'predictions.csv'):
                values[group(r['gene'])].append(r)
            for gene in TESTS:
                a = values[gene]
                out.append(dict(task=task, tier=spec['tier'], label=spec['label'], test_gene=gene, seed=seed,
                    **metrics([float(r['y_true']) for r in a], [float(r['y_pred']) for r in a])))
    write_csv(PUB / 'per_seed_metrics.csv', out)
    summary = []
    for task, spec in p['tasks'].items():
        for gene in TESTS:
            for metric in ['spearman', 'pearson', 'r2']:
                vals = [r[metric] for r in out if r['task'] == task and r['test_gene'] == gene]
                assert len(vals) == 5
                summary.append(dict(task=task, tier=spec['tier'], test_gene=gene, metric=metric,
                    mean=np.mean(vals), sd=np.std(vals, ddof=1)))
    write_csv(PUB / 'summary.csv', summary)
    plt.rcParams.update({'font.size': 11, 'pdf.fonttype': 42})
    cmap = LinearSegmentedColormap.from_list('pink_blue', ['#BD4386', '#FAF8FA', '#2675AE'])
    for tier in [1, 2, 3]:
        names = [t for t, s in p['tasks'].items() if s['tier'] == tier]
        for metric in ['spearman', 'pearson', 'r2']:
            lookup = {(r['task'], r['test_gene']): r for r in summary if r['metric'] == metric}
            vals = np.array([[lookup[t, g]['mean'] for g in TESTS] for t in names])
            rounded = np.round(vals, 2)
            best = rounded == np.nanmax(rounded, axis=0)
            fig, ax = plt.subplots(figsize=(27, len(names) * .44 + 2.5), layout='constrained')
            im = ax.imshow(vals, cmap=cmap, vmin=-1, vmax=1, aspect='auto')
            ax.set_xticks(range(len(TESTS)), ['Black cgre' if g == base.BLACK_GENE else g for g in TESTS])
            ax.xaxis.tick_top()
            ax.set_yticks(range(len(names)), [p['tasks'][t]['label'] for t in names])
            ax.set_ylabel('Training sources')
            for i, t in enumerate(names):
                for j, g in enumerate(TESTS):
                    r = lookup[t, g]
                    ax.text(j, i, f"{r['mean']:.2f} ± {r['sd']:.3f}", ha='center', va='center',
                            color='black', fontweight='bold' if best[i, j] else 'normal', fontsize=10)
            ax.set_title(f"MLP · {metric} · {p['tiers'][str(tier)]['n_train']:,} training sequences\nMean ± SD across five seeds", pad=25)
            fig.colorbar(im, ax=ax, shrink=.5)
            for ext in ['png', 'pdf']:
                fig.savefig(PUB / f'matrix_{tier}_{metric}.{ext}', dpi=180, bbox_inches='tight')
            plt.close(fig)
    report = PUB / 'REPORT.md'
    s = report.read_text().split('\n## Matrices\n')[0].replace('Status: prepared.', 'Status: complete.').replace('Status: submitted.', 'Status: complete.')
    s += '\n## Matrices\n'
    for tier in [1, 2, 3]:
        s += f'\n### Matrix {tier}\n\n![Spearman](matrix_{tier}_spearman.png)\n\n[Pearson](matrix_{tier}_pearson.png) · [R²](matrix_{tier}_r2.png) · [PDF](matrix_{tier}_spearman.pdf)\n'
    report.write_text(s)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'run', 'audit', 'finalize'])
    parser.add_argument('--directory', type=Path, default=RAW)
    parser.add_argument('--task')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--model', default='mlp_small')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    configure(args.directory)
    if args.action == 'prepare':
        prepare(args.directory)
    elif args.action == 'run':
        run(args)
    elif args.action == 'audit':
        engine.audit(args.directory)
    else:
        finalize(args.directory)
