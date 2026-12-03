"""Corrected WT-versus-diverse transfer benchmark for four artificial peaks.

Natural cgreGFP records retain the published baseline-v1 split.  Artificial
peaks and Minis come exclusively from the collaborator-selected amino-acid
table and receive a deterministic 60/20/20 split.  A target peak is absent
from both fitting and validation.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np

from scripts import peak_minis_transfer as engine
from scripts import peak_minis_transfer_cpu_models as publisher
from scripts.peak_rotation.common import ROOT, digest, read_csv, write_csv
from scripts.prepare_data import read_fasta, reconstruct, split_indices


RAW = Path('/data/users/akolchina/gfp_project/peak_minis_transfer_selected_aa_seed42_46')
PUB = ROOT / 'results/peak_minis_transfer_selected_aa_seed42_46'
RECORDS = RAW / 'records.csv'
BASELINE = ROOT / 'data/processed/baseline_v1/sequences.csv'
SELECTED_AA = ROOT / 'data/processed/additional_proteins/240228_aadata_new-cgres-err1.csv'
NATURAL_RAW = ROOT / 'data/raw/amacGFP_cgreGFP_ppluGFP2__final_aminoacid_genotypes_to_brightness.csv'
FASTA = ROOT / 'data/raw/fasta_sequences/protein_seqs.fa'
PEAKS = ['cgre132', 'cgre1338', 'cgre4111', 'cgre9708']
MINIS = ['cgre13', 'cgre567', 'cgre575', 'cgre3224', 'cgre1414', 'cgre626',
         'cgre2880', 'cgre900x', 'cgre121', 'cgre83', 'cgre985']
MODELS = ['aubin_1_10_1', 'aubin_linear', 'mlp_small', 'CNN_Jannis_OHE']
SEEDS = list(range(42, 47))
MATCHED_TRAIN = 14709
CNN_SETTINGS = dict(epochs=120, min_epochs=60, patience=20,
                    batch_size=64, lr=.0003, weight_decay=.0001)
MLP_SETTINGS = dict(epochs=30, patience=10, batch_size=32, lr=.001)


def hashes():
    paths = [Path(__file__), ROOT/'scripts/peak_minis_transfer.py',
             ROOT/'scripts/peak_minis_transfer_cpu_models.py',
             ROOT/'scripts/peak_selection_training.py', ROOT/'scripts/train_aubin.py',
             ROOT/'scripts/transfer_benchmark/models.py', ROOT/'scripts/aubin_model.py',
             ROOT/'scripts/baseline_models.py', ROOT/'scripts/regression_metrics.py']
    return {str(path.relative_to(ROOT)): digest(path) for path in paths}


def configure_engine():
    """Point the frozen training implementation at this experiment snapshot."""
    engine.DATA = RECORDS
    engine.RAW = RAW
    engine.PUB = PUB
    engine.MINIS = MINIS
    engine.PEAKS = PEAKS
    engine.MODELS = MODELS
    engine.SEEDS = SEEDS
    engine.MATCHED_TRAIN = MATCHED_TRAIN
    engine.CNN_SETTINGS = CNN_SETTINGS
    engine.MLP_SETTINGS = MLP_SETTINGS
    engine.hashes = hashes
    engine.load_table = load_table
    publisher.PUB = PUB
    publisher.RAW = RAW


def selected_aa_records():
    refs = read_fasta(FASTA)
    grouped = {}
    for row in read_csv(SELECTED_AA):
        gene = row['gene']
        if gene not in PEAKS + MINIS:
            continue
        sequence, genotype, n_mutations = reconstruct(row['aa_genotype_native'], refs[gene])
        target = float(row['log_brightness'])
        if not math.isfinite(target):
            raise ValueError(f'Non-finite log_brightness for {gene}: {genotype}')
        key = (gene, sequence)
        if key in grouped:
            if not math.isclose(target, grouped[key]['target_log10'], abs_tol=1e-12):
                raise ValueError(f'Conflicting duplicate target for {gene}: {genotype}')
            continue
        token = hashlib.sha256((gene+'\0'+sequence).encode()).hexdigest()
        grouped[key] = dict(
            record_id=f'{gene}:{token}', gene=gene, sequence=sequence,
            genotype=genotype, n_mutations=n_mutations, target_log10=target,
            source='selected_aa_log_brightness')
    by_gene = defaultdict(list)
    for row in grouped.values():
        by_gene[row['gene']].append(row)
    records = []
    for gene in PEAKS + MINIS:
        rows = by_gene[gene]
        assignments = split_indices(len(rows), 42)
        records.extend({**row, 'split': assignments[index]} for index, row in enumerate(rows))
    assert len(records) == 30320
    return records


def source_records():
    natural = [row for row in read_csv(BASELINE) if row['gene'] == 'cgreGFP']
    assert len(natural) == 24516
    natural = [dict(record_id=row['record_id'], gene=row['gene'], sequence=row['sequence'],
                    genotype=row['genotype'], n_mutations=row['n_mutations'],
                    target_log10=row['target_log10'], split=row['split'],
                    source='natural_raw_replicates_mean_brightness') for row in natural]
    artificial = selected_aa_records()
    rows = natural + artificial
    assert all(len(row['sequence']) == 235 for row in rows)
    assert len({row['record_id'] for row in rows}) == len(rows)
    assert len({row['sequence'] for row in rows}) == len(rows), 'Cross-landscape sequence overlap'
    return rows


def task_specs(matched_validation):
    specs = {
        'max_wt': dict(kind='wt', budget='maximum', sources=['cgreGFP'],
                       targets=PEAKS, n_validation=4903),
        'matched_wt': dict(kind='wt', budget='matched', sources=['cgreGFP'],
                           targets=['cgreGFP', *PEAKS], n_train=MATCHED_TRAIN,
                           n_validation=matched_validation),
    }
    for target in PEAKS:
        sources = [gene for gene in PEAKS if gene != target] + MINIS
        specs[f'max_diverse__{target}'] = dict(
            kind='diverse', budget='maximum', sources=sources, targets=[target])
        specs[f'matched_diverse__{target}'] = dict(
            kind='diverse', budget='matched', sources=sources, targets=[target],
            n_train=MATCHED_TRAIN, n_validation=matched_validation)
    return specs


def load_table(directory):
    return {row['record_id']: row for row in read_csv(RECORDS)}


def prepare(directory):
    if (directory/'protocol.json').exists():
        raise FileExistsError(f'Frozen protocol already exists: {directory}')
    # A previous interrupted preparation may leave only immutable data files;
    # protocol.json is the sole marker of a completed frozen preparation.
    directory.mkdir(parents=True, exist_ok=True)
    (directory/'condor').mkdir(exist_ok=True)
    rows = source_records()
    write_csv(RECORDS, rows)
    pools = {}
    for gene in ['cgreGFP', *PEAKS, *MINIS]:
        gene_rows = [row for row in rows if row['gene'] == gene]
        pools[gene, 'train_max'] = [row for row in gene_rows if row['split'] in ('train', 'test')]
        pools[gene, 'train'] = [row for row in gene_rows if row['split'] == 'train']
        pools[gene, 'validation'] = [row for row in gene_rows if row['split'] == 'validation']
    matched_validation = min(
        len(pools['cgreGFP', 'validation']),
        *(sum(len(pools[gene, 'validation']) for gene in PEAKS + MINIS if gene != target)
          for target in PEAKS))
    specs = task_specs(matched_validation)
    tests = [dict(record_id=row['record_id'], gene=row['gene']) for row in rows
             if row['gene'] in ['cgreGFP', *PEAKS] and row['split'] == 'test']
    write_csv(directory/'test_records.csv', tests)
    manifests, counts = {}, []
    for task, spec in specs.items():
        for seed in SEEDS:
            if spec['kind'] == 'wt':
                training = (pools['cgreGFP', 'train'] if spec['budget'] == 'matched'
                            else pools['cgreGFP', 'train_max'])
                validation_pool = pools['cgreGFP', 'validation']
                if spec['budget'] == 'matched':
                    rng = np.random.default_rng(np.random.SeedSequence([seed, 771]))
                    validation = [validation_pool[i] for i in
                                  rng.permutation(len(validation_pool))[:matched_validation]]
                else:
                    validation = validation_pool
                allocation = {'cgreGFP': len(training)}
            else:
                train_pools = {gene: pools[gene, 'train_max'] for gene in spec['sources']}
                validation_pools = {gene: pools[gene, 'validation'] for gene in spec['sources']}
                if spec['budget'] == 'maximum':
                    training = [row for gene in spec['sources'] for row in train_pools[gene]]
                    validation = [row for gene in spec['sources'] for row in validation_pools[gene]]
                    allocation = {gene: len(train_pools[gene]) for gene in spec['sources']}
                else:
                    training, allocation = engine.allocate_balanced(train_pools, MATCHED_TRAIN, seed)
                    validation, _ = engine.allocate_balanced(
                        validation_pools, matched_validation, seed + 10000)
            manifest = [dict(record_id=row['record_id'], gene=row['gene'], role='train')
                        for row in training]
            manifest += [dict(record_id=row['record_id'], gene=row['gene'], role='validation')
                         for row in validation]
            path = directory/'subsets'/task/f'{seed}.csv'
            write_csv(path, manifest)
            manifests[str(path.relative_to(directory))] = digest(path)
            for gene in spec['sources']:
                counts.append(dict(task=task, seed=seed, role='train', gene=gene,
                                   n=sum(row['gene'] == gene for row in training)))
                counts.append(dict(task=task, seed=seed, role='validation', gene=gene,
                                   n=sum(row['gene'] == gene for row in validation)))
            spec['n_train'], spec['n_validation'] = len(training), len(validation)
    write_csv(directory/'sample_counts.csv', counts)
    protocol = dict(
        schema_version=2, seeds=SEEDS, models=MODELS, tasks=specs,
        matched_train=MATCHED_TRAIN, matched_validation=matched_validation,
        cnn_settings=CNN_SETTINGS, mlp_settings=MLP_SETTINGS,
        dataset_sha256=digest(RECORDS), natural_raw_sha256=digest(NATURAL_RAW),
        selected_aa_sha256=digest(SELECTED_AA), fasta_sha256=digest(FASTA),
        tests_sha256=digest(directory/'test_records.csv'), manifests=manifests,
        source_hashes=hashes(), split_seed=42,
        target_policy='Target landscape absent from training and validation; its fixed 20% test is evaluation only.',
        maximum_policy='All available source records outside the source-only 20% validation split.',
        matched_policy='Equal total budget; capped water-filling across source landscapes and seeded random selection within each source.',
        acquisition_policy='None. This is a source-diversity comparison, not active learning or similarity selection.')
    (directory/'protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')
    configure_engine()
    engine.audit(directory)
    cpu_protocol = dict(
        parent_protocol_sha256=digest(directory/'protocol.json'),
        models=['aubin_1_10_1', 'aubin_linear'], seeds=SEEDS,
        tasks=list(specs), training_settings=MLP_SETTINGS,
        implementation_sha256=digest(ROOT/'scripts/peak_minis_transfer_cpu_models.py'),
        policy='Same frozen manifests, validation sets, and tests as MLP/CNN.')
    (directory/'cpu_models_protocol.json').write_text(json.dumps(cpu_protocol, indent=2)+'\n')
    lines, nodes = [], []
    for task in specs:
        for model in MODELS:
            for seed in SEEDS:
                node = f'FIT_{len(nodes):03d}'; nodes.append(node)
                gpu = int(model == 'CNN_Jannis_OHE')
                lines += [
                    f'JOB {node} condor/peak_minis_transfer_selected_aa.sub',
                    f'VARS {node} directory="{directory}" task="{task}" model="{model}" seed="{seed}" gpu="{gpu}" memory="{10 if gpu else 8}GB" device="{"cuda" if gpu else "cpu"}"',
                    f'CATEGORY {node} {"GPU" if gpu else "CPU"}']
    lines += ['JOB FINAL condor/peak_minis_transfer_selected_aa_finalize.sub',
              f'VARS FINAL directory="{directory}"',
              'PARENT '+' '.join(nodes)+' CHILD FINAL', 'MAXJOBS GPU 20', 'MAXJOBS CPU 40']
    (ROOT/'condor/peak_minis_transfer_selected_aa.dag').write_text('\n'.join(lines)+'\n')
    PUB.mkdir(parents=True, exist_ok=True)
    for name in ['protocol.json', 'sample_counts.csv', 'split_audit.csv']:
        shutil.copy2(directory/name, PUB/name)
    (PUB/'REPORT.md').write_text(
        '# Artificial-peak prediction: natural WT versus diverse landscapes\n\n'
        '**Status: submitted; final figures will appear here after all predefined fits pass QC.**\n\n'
        'This corrected rerun uses the selected amino-acid `log_brightness` values for all four artificial peaks and all 11 Minis. The target peak is absent from training and validation.\n')
    print(json.dumps(dict(jobs=len(nodes), gpu_jobs=50, cpu_jobs=150,
                          matched_validation=matched_validation,
                          task_sizes={task: [spec['n_train'], spec['n_validation']]
                                      for task, spec in specs.items()}), indent=2))


def run(args):
    configure_engine()
    engine.run(args)


def finalize(directory):
    configure_engine()
    publisher.finalize_all(directory)
    report = PUB/'REPORT.md'
    text = report.read_text()
    provenance = (
        '> **Corrected AA-data rerun.** Natural cgreGFP comes from '
        '`amacGFP_cgreGFP_ppluGFP2__final_aminoacid_genotypes_to_brightness.csv`; '
        'the four peaks and 11 Minis come from '
        '`240228_aadata_new-cgres-err1.csv` using its supplied `log_brightness`. '
        'No NT-derived peak target is used.\n\n')
    text = text.replace('\n\n', '\n\n'+provenance, 1)
    text = text.replace('original frozen target test', 'fixed selected-AA target test')
    report.write_text(text)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'audit', 'run', 'finalize'])
    parser.add_argument('--directory', type=Path, default=RAW)
    parser.add_argument('--task')
    parser.add_argument('--model', choices=MODELS)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.directory)
    elif args.action == 'audit':
        configure_engine(); engine.audit(args.directory)
    elif args.action == 'run':
        run(args)
    else:
        finalize(args.directory)
