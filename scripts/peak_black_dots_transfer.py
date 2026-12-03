"""Matched source-diversity comparisons with cgre black dots; reuse frozen fits pipeline."""
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
import shutil

from scripts import peak_minis_transfer_selected_aa as previous
from scripts import peak_minis_transfer as engine
from scripts.peak_rotation.common import ROOT, read_csv, write_csv, digest
from scripts.prepare_data import split_indices

RAW = Path('/data/users/akolchina/gfp_project/peak_black_dots_transfer_seed42_46')
PUB = ROOT / 'results/peak_black_dots_transfer_seed42_46'
BLACK = ROOT / 'data/processed/aa/predictions.csv'
BLACK_GENE = 'cgre_black_dots'


def hashes():
    return {**previous.hashes(), str(Path(__file__).relative_to(ROOT)): digest(Path(__file__))}


def configure(directory):
    previous.configure_engine()
    engine.DATA = directory / 'records.csv'
    engine.RAW = directory
    engine.PUB = PUB
    engine.MINIS = previous.MINIS + [BLACK_GENE]
    engine.hashes = hashes
    engine.load_table = lambda d: {r['record_id']: r for r in read_csv(d/'records.csv')}


def prepare(directory):
    if (directory/'protocol.json').exists():
        raise FileExistsError('Frozen experiment already exists')
    rows = previous.source_records()
    known = {r['sequence'] for r in rows}
    additions, excluded = [], []
    for r in read_csv(BLACK):
        if r['gene'] != 'cgre':
            continue
        seq = r['full_seq'].rstrip('*')
        if seq in known:
            excluded.append(dict(sequence=seq, reason='existing_sequence'))
            continue
        assert len(seq) == 235 and set(seq) <= set('ACDEFGHIKLMNPQRSTVWY')
        value = float(r['rescaled'])
        assert math.isfinite(value)
        known.add(seq)
        additions.append(dict(record_id=BLACK_GENE+':'+hashlib.sha256(seq.encode()).hexdigest(),
            gene=BLACK_GENE, sequence=seq, genotype=r['aa_genotype_native'],
            n_mutations=r['distance'], target_log10=value, source='predictions.csv:rescaled'))
    assignments = split_indices(len(additions), 42)
    rows += [{**r, 'split': assignments[i]} for i, r in enumerate(additions)]
    directory.mkdir(parents=True, exist_ok=True)
    (directory/'condor').mkdir(exist_ok=True)
    write_csv(directory/'records.csv', rows)
    if excluded:
        write_csv(directory/'excluded_black_dots.csv', excluded)
    tests = [dict(record_id=r['record_id'], gene=r['gene']) for r in rows
             if r['gene'] in previous.PEAKS and r['split'] == 'test']
    write_csv(directory/'test_records.csv', tests)
    tasks, manifests, counts = {}, {}, []
    for target in previous.PEAKS:
        # All non-target source records outside validation may be used, as before.
        # Target self-prediction uses only its training split, preserving its test.
        sources = [g for g in previous.PEAKS if g != target] + previous.MINIS + [BLACK_GENE]
        groups = dict(wt=['cgreGFP'], mixture=sources, peak=[target])
        train_pools, val_pools = {}, {}
        for arm, genes in groups.items():
            train_pools[arm] = {g: [r for r in rows if r['gene'] == g and
                (r['split'] == 'train' if arm == 'peak' else r['split'] != 'validation')] for g in genes}
            val_pools[arm] = {g: [r for r in rows if r['gene'] == g and r['split'] == 'validation'] for g in genes}
        for experiment, arms in [('max_matched', ['wt', 'mixture']),
                                 ('with_peak_matched', ['wt', 'mixture', 'peak'])]:
            n_train = min(sum(map(len, train_pools[a].values())) for a in arms)
            n_val = min(sum(map(len, val_pools[a].values())) for a in arms)
            for arm in arms:
                task = f'{experiment}__{target}__{arm}'
                tasks[task] = dict(kind='diverse' if arm == 'mixture' else arm,
                    experiment=experiment, arm=arm, sources=groups[arm], targets=[target],
                    n_train=n_train, n_validation=n_val)
                for seed in previous.SEEDS:
                    selected = []
                    for role, pools, budget in [('train', train_pools[arm], n_train),
                                                ('validation', val_pools[arm], n_val)]:
                        subset, allocation = engine.allocate_balanced(pools, budget, seed+(10000 if role=='validation' else 0))
                        selected += [dict(record_id=r['record_id'], gene=r['gene'], role=role) for r in subset]
                        counts += [dict(task=task, seed=seed, role=role, gene=g, n=n) for g,n in allocation.items()]
                    path = directory/'subsets'/task/f'{seed}.csv'
                    write_csv(path, selected)
                    manifests[str(path.relative_to(directory))] = digest(path)
    write_csv(directory/'sample_counts.csv', counts)
    protocol = dict(tasks=tasks, seeds=previous.SEEDS, models=previous.MODELS,
        cnn_settings=previous.CNN_SETTINGS, mlp_settings=previous.MLP_SETTINGS,
        dataset_sha256=digest(directory/'records.csv'), source_hashes=hashes(), manifests=manifests,
        inputs={str(p.relative_to(ROOT)): digest(p) for p in [BLACK, previous.BASELINE, previous.SELECTED_AA, previous.FASTA]},
        tests_sha256=digest(directory/'test_records.csv'), black_input_count=96,
        black_retained=len(additions), black_excluded=len(excluded),
        policy='Equal training and validation budgets within each target/comparison. Black dots added only to mixture. Target test unchanged; no target data in WT/mixture training or validation. Peak control uses target train/validation only. No active learning.')
    (directory/'protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')
    configure(directory)
    engine.audit(directory)
    lines, nodes = [], []
    for task in tasks:
        for model in previous.MODELS:
            for seed in previous.SEEDS:
                node = f'FIT_{len(nodes):03d}'
                nodes.append(node)
                gpu = int(model.startswith('CNN'))
                lines += [f'JOB {node} condor/peak_black_dots_transfer.sub',
                    f'VARS {node} directory="{directory}" task="{task}" model="{model}" seed="{seed}" gpu="{gpu}" memory="{10 if gpu else 8}GB" device="{"cuda" if gpu else "cpu"}"',
                    f'CATEGORY {node} {"GPU" if gpu else "CPU"}']
    lines += ['JOB FINAL condor/peak_black_dots_transfer_finalize.sub',
        f'VARS FINAL directory="{directory}"', 'PARENT '+' '.join(nodes)+' CHILD FINAL',
        'MAXJOBS GPU 20', 'MAXJOBS CPU 40']
    (ROOT/'condor/peak_black_dots_transfer.dag').write_text('\n'.join(lines)+'\n')
    PUB.mkdir(parents=True, exist_ok=True)
    for name in ['protocol.json', 'sample_counts.csv', 'split_audit.csv']:
        shutil.copy2(directory/name, PUB/name)
    report = ['# Transfer with cgre black dots', '', 'Status: prepared; submission recorded separately.', '',
        protocol['policy'], '', 'Four models; seeds 42–46. CNN: 120 epochs maximum, minimum 60, patience 20. Other models: unchanged previous settings.', '',
        f'Black dots: {len(additions)} unique added; {len(excluded)} overlaps excluded. Fitness: `rescaled`.', '',
        '| Experiment | Target | Training per arm | Validation per arm | Test |', '|---|---|---:|---:|---:|']
    for task,s in tasks.items():
        if s['arm']=='wt':
            target=s['targets'][0]
            report.append(f"| {s['experiment']} | {target} | {s['n_train']} | {s['n_validation']} | {sum(r['gene']==target for r in tests)} |")
    (PUB/'REPORT.md').write_text('\n'.join(report)+'\n')
    print('\n'.join(report))
    print(f'{len(nodes)} fits: 100 GPU / 300 CPU')


def finalize(directory):
    """Publish all per-fit metrics without omitting low-performing seeds."""
    from scripts.regression_metrics import metrics
    p = json.loads((directory/'protocol.json').read_text())
    output = []
    for task,s in p['tasks'].items():
        for model in p['models']:
            for seed in p['seeds']:
                folder = directory/'fits'/task/model/str(seed)
                done = json.loads((folder/'complete.json').read_text())
                assert done['protocol_sha256'] == digest(directory/'protocol.json')
                assert done['predictions_sha256'] == digest(folder/'predictions.csv')
                pred = read_csv(folder/'predictions.csv')
                output.append(dict(task=task, model=model, seed=seed,
                    **metrics([float(r['y_true']) for r in pred], [float(r['y_pred']) for r in pred]),
                    **done['qc']))
    write_csv(PUB/'metrics.csv', output)
    report=PUB/'REPORT.md'
    report.write_text(report.read_text().replace('Status: prepared; submission recorded separately.', 'Status: complete. All 400 fits available in metrics.csv.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'run', 'audit', 'finalize'])
    parser.add_argument('--directory', type=Path, default=RAW)
    parser.add_argument('--task'); parser.add_argument('--model'); parser.add_argument('--seed', type=int)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    configure(args.directory)
    if args.action == 'prepare': prepare(args.directory)
    elif args.action == 'run': engine.run(args)
    elif args.action == 'audit': engine.audit(args.directory)
    else: finalize(args.directory)
