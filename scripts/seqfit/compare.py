"""Structure versus sequence across every protein, every source, and the peaks.

The two-cell ablation isolated the feature set; this module scales that same
matched comparison to the whole evaluation surface, so the question "which is
better, and is it faster" can be answered per protein rather than anecdotally.

Three arms, carried through everything.  Each is a named subset of the one
combined ``(L, 20, 45)`` descriptor block from :mod:`scripts.seqfit.ablation`,
so splits, readout, optimiser, decay grid, warm start, seed and metrics are
identical and only the columns differ:

``seq16``
    our 16 sequence-only descriptors -- no PDB, no Rosetta table.
``stage29``
    the structure model's own feature content, defect included.
``seq16+geometry+ddg``
    the union test: does structure still add on top of *working* sequence
    features?

Two surfaces:

**Cross-species** -- the frozen leave-one-out protocol in full: 4 targets x 7
source conditions x 5 seeds.  The model never sees a target label.

**Artificial peaks 6x6** -- the frozen peak protocol: 6 sources x 6 target
landscapes x 3 seeds.  Here every variant is re-expressed against **cgreGFP**
wild type, because a cgre peak has no crystal structure of its own and the
structure model handles peaks exactly this way (see
``scripts/structure_model/peak_data.py``).  Both arms use the same frame, so
the contrast stays matched; the cost is that a peak's defining 6-12
substitutions enter every one of its variants' mutation sets.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import time

import numpy as np

from scripts.regression_metrics import metrics
from scripts.seqfit import arms as A
from scripts.seqfit import link
from scripts.seqfit.ablation import arm_specs, build_combined
from scripts.seqfit.columns import load_frame
from scripts.seqfit.common import (DATA, OUT, PUBLISHED, UPSTREAM, read_csv,
                                   write_csv)

SEED = 42
ARMS = ('seq16', 'stage29', 'seq16+geometry+ddg')
DIRECTORY = OUT / 'compare'

#: The six headline landscapes of the peak matrix.  ``Minis`` is not a gene in
#: the records -- it is the union of the eleven pooled mini landscapes, which
#: is how the frozen protocol counts its 949 test records.
PEAK_TARGETS = ('cgreGFP', 'cgre132', 'cgre1338', 'cgre4111', 'cgre9708', 'Minis')
MINI_GENES = ('cgre13', 'cgre567', 'cgre575', 'cgre3224', 'cgre1414', 'cgre626',
              'cgre2880', 'cgre900x', 'cgre121', 'cgre83', 'cgre985')
PEAK_TASKS = {'cgreGFP': 'tier1__row00', 'cgre132': 'tier1__row04',
              'cgre1338': 'tier1__row05', 'cgre4111': 'tier1__row06',
              'cgre9708': 'tier1__row07', 'Minis': 'tier1__row08'}

_CACHE: dict = {}


def _ortholog_table() -> dict:
    if 'table' not in _CACHE:
        _CACHE['table'] = {row['record_id']: row for row in read_csv(DATA)}
    return _CACHE['table']


def _combined():
    if 'tensors' not in _CACHE:
        _CACHE['tensors'], _CACHE['names'] = build_combined()
        _CACHE['specs'] = arm_specs(_CACHE['names'])
        index = {name: i for i, name in enumerate(_CACHE['names'])}
        _CACHE['columns'] = {arm: [index[n] for n in _CACHE['specs'][arm]]
                             for arm in ARMS}
    return _CACHE['tensors'], _CACHE['columns']


def _fit_and_score(bundles: dict, y: dict, columns: list[int],
                   targets: dict[str, tuple[A.Bundle, np.ndarray]]) -> tuple[dict, float]:
    """Fit on one source partition, then score every target test set."""
    sliced = {part: dataclasses.replace(b, z=b.z[:, columns])
              for part, b in bundles.items()}
    started = time.perf_counter()
    lo, hi = float(np.min(y['train'])), float(np.max(y['train']))
    init = link.warm_start(sliced['train'].summed_z(), y['train'], lo, hi)
    batches = {part: A.Arm.batch(b) for part, b in sliced.items()}
    model, info = link.fit(lambda: A.Additive(len(columns), init),
                           batches['train'], y['train'],
                           batches['validation'], y['validation'], seed=SEED)
    seconds = time.perf_counter() - started

    scored = {}
    for name, (bundle, truth) in targets.items():
        batch = A.Arm.batch(dataclasses.replace(bundle, z=bundle.z[:, columns]))
        prediction = link.predict(model, batch)
        scored[name] = metrics(truth, prediction)
    return scored, seconds, info, model.arm.n_parameters()


# --------------------------------------------------------------------------- #
# Cross-species: 4 targets x 7 conditions x 5 seeds
# --------------------------------------------------------------------------- #

def cross_species() -> list[dict]:
    directory = UPSTREAM['ortholog']
    protocol = json.loads((directory / 'protocol.json').read_text())
    frame = load_frame(directory)
    tensors, columns = _combined()
    table = _ortholog_table()
    tests = collections.defaultdict(list)
    for row in read_csv(directory / 'test_records.csv'):
        tests[row['target']].append(table[row['record_id']])

    rows = []
    for target, conditions in protocol['conditions'].items():
        test_records = tests[target]
        test_bundle = A.encode(test_records, frame, tensors)
        truth = A.labels(test_records)
        for condition in conditions:
            for seed in protocol['seeds']:
                manifest = read_csv(
                    directory / f'subsets/{target}/{condition}_seed{seed}.csv')
                parts = {'train': [], 'validation': []}
                for row in manifest:
                    parts[row['split']].append(table[row['record_id']])
                if any(r['gene'] == target for p in parts for r in parts[p]):
                    raise ValueError(f'{target}/{condition}: target leaked into sources')
                bundles = {p: A.encode(v, frame, tensors) for p, v in parts.items()}
                y = {p: A.labels(v) for p, v in parts.items()}
                for arm in ARMS:
                    scored, seconds, info, n_params = _fit_and_score(
                        bundles, y, columns[arm], {target: (test_bundle, truth)})
                    rows.append(dict(
                        surface='cross_species', arm=arm, target=target,
                        source=condition, seed=seed,
                        n_sources=len(condition.split('+')),
                        n_parameters=n_params, fit_seconds=round(seconds, 4),
                        n_train=len(parts['train']), n_test=len(test_records),
                        **{k: v for k, v in scored[target].items()
                           if k in ('spearman', 'r2', 'rmse', 'pearson')}))
                print(f"  {target:9s} <- {condition:28s} seed{seed} "
                      + '  '.join(f"{a.split('+')[0][:6]}={rows[-len(ARMS) + i]['spearman']:+.3f}"
                                  for i, a in enumerate(ARMS)), flush=True)
    return rows


# --------------------------------------------------------------------------- #
# Artificial peaks 6x6, in the cgreGFP frame
# --------------------------------------------------------------------------- #

def _cgre_frame_encode(records: list[dict], frame, tensors) -> A.Bundle:
    """Encode cgre-family records against *cgreGFP* wild type.

    A cgre peak has no structure of its own, so the structure model expresses
    every cgre-family variant as a mutation set against cgreGFP and shares one
    descriptor tensor.  We do the same for both arms, keeping the comparison
    matched.
    """
    framed = [dict(row, gene='cgreGFP') for row in records]
    return A.encode(framed, frame, tensors)


def peaks() -> list[dict]:
    directory = UPSTREAM['peak']
    protocol = json.loads((directory / 'protocol.json').read_text())
    frame = load_frame(directory)
    tensors, columns = _combined()
    records = {row['record_id']: row for row in read_csv(directory / 'records.csv')}

    by_gene = collections.defaultdict(list)
    for row in read_csv(directory / 'test_records.csv'):
        by_gene[records[row['record_id']]['gene']].append(records[row['record_id']])
    grouped = {name: (list(by_gene[name]) if name != 'Minis'
                      else [r for g in MINI_GENES for r in by_gene[g]])
               for name in PEAK_TARGETS}
    targets = {name: (_cgre_frame_encode(rows, frame, tensors), A.labels(rows))
               for name, rows in grouped.items()}
    for name, rows in grouped.items():
        print(f'  target {name:9s} n_test={len(rows)}', flush=True)

    out = []
    for source, task in PEAK_TASKS.items():
        for seed in protocol['seeds']:
            manifest = read_csv(directory / f'subsets/{task}/{seed}.csv')
            parts = {'train': [], 'validation': []}
            for row in manifest:
                parts[row['role']].append(records[row['record_id']])
            bundles = {p: _cgre_frame_encode(v, frame, tensors)
                       for p, v in parts.items()}
            y = {p: A.labels(v) for p, v in parts.items()}
            for arm in ARMS:
                scored, seconds, info, n_params = _fit_and_score(
                    bundles, y, columns[arm], targets)
                for target, score in scored.items():
                    out.append(dict(
                        surface='peaks_6x6', arm=arm, source=source,
                        target=target, seed=seed, n_parameters=n_params,
                        fit_seconds=round(seconds, 4),
                        n_train=len(parts['train']),
                        n_test=len(grouped[target]),
                        diagonal=(source == target),
                        **{k: v for k, v in score.items()
                           if k in ('spearman', 'r2', 'rmse', 'pearson')}))
            print(f'  source {source:9s} seed{seed} done', flush=True)
    return out


# --------------------------------------------------------------------------- #
# Speed, measured properly
# --------------------------------------------------------------------------- #

def timing(repeats: int = 5) -> list[dict]:
    """Median fit time per arm, after a warm-up fit.

    The first fit in a process pays BLAS and autograd warm-up -- in the
    two-cell ablation it inflated the first arm from ~0.2 s to 5.4 s -- so a
    single timing is not a measurement.
    """
    directory = UPSTREAM['ortholog']
    frame = load_frame(directory)
    tensors, columns = _combined()
    table = _ortholog_table()
    manifest = read_csv(directory / 'subsets/cgreGFP/amacGFP_seed42.csv')
    parts = {'train': [], 'validation': []}
    for row in manifest:
        parts[row['split']].append(table[row['record_id']])
    bundles = {p: A.encode(v, frame, tensors) for p, v in parts.items()}
    y = {p: A.labels(v) for p, v in parts.items()}

    rows = []
    for arm in ARMS:
        samples = []
        for repeat in range(repeats + 1):
            _, seconds, _, n_params = _fit_and_score(
                bundles, y, columns[arm], {})
            if repeat:                      # discard the warm-up
                samples.append(seconds)
        rows.append(dict(arm=arm, n_parameters=n_params,
                         n_features=len(columns[arm]),
                         median_fit_seconds=round(float(np.median(samples)), 4),
                         min_fit_seconds=round(float(np.min(samples)), 4),
                         max_fit_seconds=round(float(np.max(samples)), 4),
                         repeats=repeats))
        print(f"  {arm:22s} median {rows[-1]['median_fit_seconds']:.3f}s", flush=True)
    return rows


def run(what: str = 'all') -> None:
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    if what in ('all', 'timing'):
        print('timing:')
        write_csv(DIRECTORY / 'timing.csv', timing())
    if what in ('all', 'peaks'):
        print('peaks 6x6:')
        write_csv(DIRECTORY / 'peaks.csv', peaks())
    if what in ('all', 'cross'):
        print('cross-species:')
        write_csv(DIRECTORY / 'cross_species.csv', cross_species())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['run', 'finalize'])
    parser.add_argument('--what', default='all',
                        choices=['all', 'cross', 'peaks', 'timing'])
    args = parser.parse_args()
    if args.command == 'run':
        run(args.what)
    else:
        from scripts.seqfit.compare_report import finalize
        finalize()


if __name__ == '__main__':
    main()
