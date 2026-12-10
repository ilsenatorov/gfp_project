"""Freeze the four-protein leave-one-out draws for the structural-feature model.

The draws are regenerated with the parent design's own rule and must reproduce its published
sample_counts.csv and test_records.csv byte for byte; otherwise nothing is written.
"""
import argparse
import datetime
import json
from pathlib import Path

import numpy as np

from scripts.ortholog_holdout.prepare import N_TRAIN, N_VALIDATION, allocate, star_alignment
from scripts.prepare_data import read_fasta
from .common import (DATA, GENES, LAMBDAS, MODEL, PARENT, ROOT, condition_id, digest,
                     implementation_sources, read_csv, sources_for, write_csv)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(42, 47)))
    args = parser.parse_args(); out = args.output; out.mkdir(parents=True, exist_ok=True)
    if (out / 'protocol.json').exists(): raise FileExistsError('Choose a new output directory')
    rows = [row for row in read_csv(DATA) if row['gene'] in GENES]
    assert len({row['record_id'] for row in rows}) == len(rows)
    owner = {}
    for gene in GENES:  # cross-landscape duplicate sequences belong to the first gene, as in the parent design
        for row in rows:
            if row['gene'] == gene: owner.setdefault(row['sequence'], gene)
    pools = {(gene, split): [row for row in rows if row['gene'] == gene and row['split'] == split
                             and owner[row['sequence']] == gene]
             for gene in GENES for split in ['train', 'validation']}
    references = {gene: sequence.rstrip('*') for gene, sequence in
                  read_fasta(ROOT / 'data/raw/aa/references/protein_seqs.fa').items() if gene in GENES}
    alignment = star_alignment(references)
    (out / 'alignment.json').write_text(json.dumps(alignment, indent=2) + '\n')
    write_csv(out / 'test_records.csv', [dict(target=gene, record_id=row['record_id'], gene=gene)
                                         for gene in GENES for row in rows if row['gene'] == gene and row['split'] == 'test'])
    subset_hashes, counts, jobs = {}, [], []
    for target in GENES:
        target_test = {row['sequence'] for row in rows if row['gene'] == target and row['split'] == 'test'}
        for sources in sources_for(target):
            condition = condition_id(sources)
            for seed in args.seeds:
                selected = []
                for split, total in [('train', N_TRAIN), ('validation', N_VALIDATION)]:
                    for gene, budget in zip(sources, allocate(total, len(sources))):
                        pool = [row for row in pools[gene, split] if row['sequence'] not in target_test]
                        assert budget <= len(pool)
                        rng = np.random.default_rng(np.random.SeedSequence([seed, GENES.index(gene), int(split == 'validation')]))
                        chosen = sorted(rng.permutation(len(pool))[:budget].tolist())
                        selected += [dict(record_id=pool[i]['record_id'], gene=gene, split=split) for i in chosen]
                        counts.append(dict(target=target, condition=condition, seed=seed, split=split,
                                           source=gene, n=budget, available=len(pool)))
                path = out / 'subsets' / target / f'{condition}_seed{seed}.csv'
                write_csv(path, selected); subset_hashes[str(path.relative_to(out))] = digest(path)
                jobs.append(dict(target=target, condition=condition, seed=seed))
    write_csv(out / 'sample_counts.csv', counts); write_csv(out / 'jobs.csv', jobs)
    if args.seeds == list(range(42, 47)):  # the parent's published manifests cover seeds 42-46
        for name in ['sample_counts.csv', 'test_records.csv']:
            if digest(out / name) != digest(PARENT / name):
                raise ValueError(f'{name} differs from the published parent design; the draws do not reproduce')
    (out / 'cpu_jobs.txt').write_text(''.join(f'{j["target"]} {j["condition"]} {j["seed"]}\n' for j in jobs))
    protocol = dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), model=MODEL,
        parent=dict(results=str(PARENT.relative_to(ROOT)), sample_counts_sha256=digest(PARENT / 'sample_counts.csv'),
                    test_records_sha256=digest(PARENT / 'test_records.csv')),
        dataset_sha256=digest(DATA), genes=GENES, seeds=args.seeds, models=[MODEL],
        conditions={target: [condition_id(x) for x in sources_for(target)] for target in GENES},
        n_train=N_TRAIN, n_validation=N_VALIDATION, lambdas=list(LAMBDAS),
        design='Same targets, source combinations, budgets, draws and frozen test records as the parent four-protein leave-one-out design; the target contributes no labels.',
        model_selection='lambda and the stopping round are chosen on source-validation R2 only; target test labels are masked (NaN) during fitting',
        inputs='reference sequences, the 261-column alignment and the residue distance matrices of all four proteins; no target fluorescence labels',
        alignment_sha256=digest(out / 'alignment.json'), test_records_sha256=digest(out / 'test_records.csv'),
        subset_hashes=subset_hashes, implementation_hashes=implementation_sources())
    (out / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    print(json.dumps({'fits': len(jobs), 'conditions_per_target': 7, 'seeds': args.seeds}, indent=2))


if __name__ == '__main__': main()
