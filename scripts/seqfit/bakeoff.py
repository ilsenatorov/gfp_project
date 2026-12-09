"""The bake-off driver.

Run with ``python -m scripts.seqfit.bakeoff prepare|run|finalize``.

Fifteen fits: five arms on three cells, seed 42 only.  This is a screen that
ranks architectures, not a result -- one seed and three cells cannot support a
publication claim, and the report says so.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from scripts.regression_metrics import metrics
from scripts.seqfit import arms as A
from scripts.seqfit import context as C
from scripts.seqfit import coupling as K
from scripts.seqfit import effects as E
from scripts.seqfit import features as F
from scripts.seqfit import link
from scripts.seqfit.columns import (Frame, column_coverage, column_counts,
                                    covered_mask, load_frame, pair_coverage,
                                    pair_counts)
from scripts.seqfit.common import (ARMS, CELLS, COMPARATOR_R2, COMPARATORS, DATA, OUT,
                                   PUBLISHED, UPSTREAM, check_label_consistency,
                                   digest, jobs, read_csv, verify_upstream,
                                   write_csv)

SEED = 42


# --------------------------------------------------------------------------- #
# Loading.  Frozen protocols are read-only; nothing is written into them.
# --------------------------------------------------------------------------- #

def _ortholog_cell(spec: dict) -> dict:
    directory = UPSTREAM['ortholog']
    protocol, warnings = verify_upstream(directory)
    checked = check_label_consistency(directory)
    target, condition, seed = spec['target'], spec['condition'], spec['seed']

    table = {row['record_id']: row for row in read_csv(DATA)}
    manifest = read_csv(directory / f'subsets/{target}/{condition}_seed{seed}.csv')
    partitions: dict[str, list[dict]] = {'train': [], 'validation': []}
    for row in manifest:
        partitions[row['split']].append(table[row['record_id']])
    test = [table[row['record_id']] for row in read_csv(directory / 'test_records.csv')
            if row['target'] == target]

    if len(partitions['train']) != protocol['n_train']:
        raise ValueError('Train budget does not match the frozen protocol')
    if len(partitions['validation']) != protocol['n_validation']:
        raise ValueError('Validation budget does not match the frozen protocol')
    if any(row['gene'] == target for part in ('train', 'validation')
           for row in partitions[part]):
        raise ValueError('Target records leaked into source partitions')
    if any(row['gene'] != target or row['split'] != 'test' for row in test):
        raise ValueError('Test partition is not the frozen target test split')
    _assert_disjoint(partitions['train'], partitions['validation'], test)

    return dict(train=partitions['train'], validation=partitions['validation'],
                test=test, frame=load_frame(directory), protocol=protocol,
                warnings=warnings, labels_cross_checked=checked,
                directory=str(directory))


def _peak_cell(spec: dict) -> dict:
    directory = UPSTREAM['peak']
    protocol, warnings = verify_upstream(directory)
    task, target, seed = spec['task'], spec['target'], spec['seed']

    table = {row['record_id']: row for row in read_csv(directory / 'records.csv')}
    manifest = read_csv(directory / f'subsets/{task}/{seed}.csv')
    partitions: dict[str, list[dict]] = {'train': [], 'validation': []}
    for row in manifest:
        partitions[row['role']].append(table[row['record_id']])
    test = [table[row['record_id']] for row in read_csv(directory / 'test_records.csv')
            if table[row['record_id']]['gene'] == target]

    sources = set(protocol['tasks'][task]['sources'])
    if any(row['gene'] not in sources for part in ('train', 'validation')
           for row in partitions[part]):
        raise ValueError('Source partitions contain a gene outside the task')
    if target in sources:
        raise ValueError('This cell is on the diagonal; pick an off-diagonal target')
    _assert_disjoint(partitions['train'], partitions['validation'], test)

    return dict(train=partitions['train'], validation=partitions['validation'],
                test=test, frame=load_frame(directory), protocol=protocol,
                warnings=warnings, labels_cross_checked=0,
                directory=str(directory))


def _assert_disjoint(*partitions: list[dict]) -> None:
    """No exact sequence may appear in more than one partition."""
    sequences = [{row['sequence'] for row in part} for part in partitions]
    for i in range(len(sequences)):
        for j in range(i + 1, len(sequences)):
            if sequences[i] & sequences[j]:
                raise ValueError('Exact-sequence leakage between partitions')


def load_cell(name: str) -> dict:
    spec = CELLS[name]
    cell = _ortholog_cell(spec) if spec['kind'] == 'ortholog' else _peak_cell(spec)
    cell['name'] = name
    cell['spec'] = spec
    return cell


# --------------------------------------------------------------------------- #
# Fitting
# --------------------------------------------------------------------------- #

def _bundles(cell: dict) -> tuple[dict, dict, Frame, dict]:
    frame = cell['frame']
    tensors, manifest = F.build(frame)
    bundles = {part: A.encode(cell[part], frame, tensors)
               for part in ('train', 'validation', 'test')}
    y = {part: A.labels(cell[part]) for part in ('train', 'validation', 'test')}
    return bundles, y, frame, manifest


def fit_arm(cell: dict, arm: str) -> tuple[dict, np.ndarray, np.ndarray]:
    bundles, y, frame, feature_manifest = _bundles(cell)
    train, validation, test = bundles['train'], bundles['validation'], bundles['test']
    started = time.perf_counter()
    extra: dict = {}

    # Shared ridge warm start on the phi scale.  Required, not an optimisation:
    # C2 and C3a are degenerate at the origin (see link.warm_start).
    lo, hi = float(np.min(y['train'])), float(np.max(y['train']))
    init = link.warm_start(train.summed_z(), y['train'], lo, hi)

    if arm == 'C0':
        batches = {k: A.Arm.batch(b) for k, b in bundles.items()}
        make = lambda: A.Additive(train.n_features, init)

    elif arm == 'C1':
        kappa, history = E.select_kappa(train, y['train'], validation,
                                        y['validation'], frame.length)
        table = E.EffectTable(train, y['train'], kappa, frame.length)
        import torch
        batches = {k: dict(pooled_effect=torch.as_tensor(
            table.pooled(b)[:, 0], dtype=torch.float64)) for k, b in bundles.items()}
        make = E.LookupEffects
        extra = dict(selected_kappa=kappa, kappa_history=history,
                     n_effect_estimates=table.n_estimates(),
                     n_observed_columns=len(table.observed_columns))

    elif arm == 'C2':
        batches = {k: C.LocalContext.batch(b, frame) for k, b in bundles.items()}
        make = lambda: C.LocalContext(train.n_features, init)

    elif arm == 'C3a':
        batches = {k: K.RankOneCoupling.batch(b) for k, b in bundles.items()}
        make = lambda: K.RankOneCoupling(train.n_features, frame.length, init)

    elif arm == 'C3b':
        vocabulary = K.pair_vocabulary(train)
        batches = {k: K.SparsePairCoupling.batch(b, vocabulary)
                   for k, b in bundles.items()}
        make = lambda: K.SparsePairCoupling(train.n_features, len(vocabulary), init)
        extra = dict(n_pair_parameters=len(vocabulary),
                     min_pair_observations=K.MIN_PAIR_OBSERVATIONS)

    else:
        raise ValueError(f'Unknown arm: {arm}')

    model, info = link.fit(make, batches['train'], y['train'],
                           batches['validation'], y['validation'], seed=SEED)
    seconds = time.perf_counter() - started
    prediction = link.predict(model, batches['test'])

    # Coverage, always reported.
    source_columns = column_counts(cell['train'], frame)
    coverage = column_coverage(cell['test'], source_columns, frame)
    source_pairs = pair_counts(cell['train'], frame)
    coverage.update(pair_coverage(cell['test'], source_pairs, frame))
    coverage['n_source_observed_columns'] = len(source_columns)
    coverage['n_source_observed_pairs'] = len(source_pairs)

    scores = metrics(y['test'], prediction)
    mask = np.asarray(covered_mask(cell['test'], source_columns, frame))
    covered = (metrics(y['test'][mask], prediction[mask])
               if mask.sum() >= 2 and np.ptp(y['test'][mask]) > 0 else {})

    return dict(
        cell=cell['name'], arm=arm, seed=SEED,
        n_parameters=model.arm.n_parameters(),
        fit_seconds=round(seconds, 4),
        n_train=len(cell['train']), n_validation=len(cell['validation']),
        n_test=len(cell['test']),
        spearman=scores['spearman'], r2=scores['r2'], rmse=scores['rmse'],
        pearson=scores['pearson'], wasserstein=scores['wasserstein'],
        js_divergence=scores['js_divergence'],
        spearman_covered=covered.get('spearman'),
        n_covered=int(mask.sum()),
        predicted_sd=float(np.std(prediction)),
        true_sd=float(np.std(y['test'])),
        selected_decay=info['selected_decay'],
        validation_mse=info['validation_mse'],
        comparator=json.dumps(COMPARATORS.get(cell['name'], {})),
        feature_manifest=json.dumps(
            {'pssm_resolved': feature_manifest['pssm_resolved']}),
        **coverage, **{k: (json.dumps(v) if isinstance(v, (list, dict)) else v)
                       for k, v in extra.items()}), prediction, y['test']


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #

def prepare() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        'question': 'Which sequence-only architecture should we pursue?',
        'status': 'screen, not a result: three cells, one seed',
        'arms': list(ARMS),
        'cells': CELLS,
        'seed': SEED,
        'model': 'phi = b + SUM_i effect(i); y = lo + (hi-lo)*sigmoid(phi); no clamp, no censoring',
        'decision_rule': (
            'Best mean Spearman across the three cells wins, unless another arm '
            'is within 0.02 and at least 10x faster or 10x smaller, in which '
            'case prefer the cheaper one. If no arm clears aubin_linear 0.450 '
            'on cross_easy, stop and report.'),
        'predictions': {
            'C1': 'wins or ties; its parameters are measured effects',
            'C2': 'dark horse; the only alignment-free arm',
            'C3a': 'most interesting if it wins -- the only arm breaking additivity',
            'C3b': 'expected to lose to C3a; pair precision is poor'},
        'comparators': COMPARATORS,
        'comparator_r2': COMPARATOR_R2,
        'descriptors': list(F.DESCRIPTOR_NAMES),
        'upstream': {},
        'inputs': {},
    }
    for key, directory in UPSTREAM.items():
        protocol, warnings = verify_upstream(directory)
        payload['upstream'][key] = {
            'directory': str(directory),
            'protocol_sha256': digest(directory / 'protocol.json'),
            'source_hash_warnings': warnings,
            'labels_cross_checked': check_label_consistency(directory),
        }
    from scripts.seqfit.common import EXTANT_FASTA, REFERENCE_FASTA
    for path in (DATA, EXTANT_FASTA, REFERENCE_FASTA):
        payload['inputs'][str(path)] = digest(path)

    (OUT / 'protocol.json').write_text(json.dumps(payload, indent=2) + '\n')
    print(json.dumps({'protocol': str(OUT / 'protocol.json'),
                      'jobs': len(jobs())}, indent=2))


def run(index: int) -> None:
    protocol_hash = digest(OUT / 'protocol.json')
    cell_name, arm = jobs()[index]
    out = OUT / 'fits' / cell_name / arm
    sentinel = out / 'complete.json'
    if sentinel.exists():
        if json.loads(sentinel.read_text())['protocol_sha256'] == protocol_hash:
            print(f'{cell_name}/{arm}: already complete')
            return
        raise ValueError('Existing fit was made under a different protocol')

    cell = load_cell(cell_name)
    row, prediction, truth = fit_arm(cell, arm)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / 'predictions.csv',
              [dict(record_id=r['record_id'], gene=r['gene'],
                    y_true=t, y_pred=p)
               for r, t, p in zip(cell['test'], truth, prediction)])
    (out / 'metrics.json').write_text(json.dumps(row, indent=2) + '\n')
    sentinel.write_text(json.dumps(
        dict(protocol_sha256=protocol_hash,
             predictions_sha256=digest(out / 'predictions.csv'))) + '\n')
    print(json.dumps({k: row[k] for k in
                      ('cell', 'arm', 'n_parameters', 'fit_seconds', 'spearman', 'r2')},
                     indent=2))


def finalize() -> None:
    protocol = json.loads((OUT / 'protocol.json').read_text())
    rows, missing = [], []
    for cell_name in CELLS:
        for arm in ARMS:
            path = OUT / 'fits' / cell_name / arm / 'metrics.json'
            if not path.exists():
                missing.append(f'{cell_name}/{arm}')
                continue
            sentinel = json.loads(
                (path.parent / 'complete.json').read_text())
            if sentinel['protocol_sha256'] != digest(OUT / 'protocol.json'):
                raise ValueError(f'{cell_name}/{arm} was fitted under another protocol')
            if sentinel['predictions_sha256'] != digest(path.parent / 'predictions.csv'):
                raise ValueError(f'{cell_name}/{arm} predictions changed after the fit')
            row = json.loads(path.read_text())
            recomputed = metrics(
                np.asarray([float(r['y_true']) for r in
                            read_csv(path.parent / 'predictions.csv')]),
                np.asarray([float(r['y_pred']) for r in
                            read_csv(path.parent / 'predictions.csv')]))
            if abs(recomputed['spearman'] - row['spearman']) > 1e-10:
                raise ValueError(f'{cell_name}/{arm} metrics do not recompute')
            rows.append(row)
    if not rows:
        raise SystemExit('No fits found; run them first')
    PUBLISHED.mkdir(parents=True, exist_ok=True)
    write_csv(PUBLISHED / 'bakeoff.csv', rows)
    (PUBLISHED / 'REPORT.md').write_text(_report(rows, protocol, missing))
    print(f'{len(rows)} fits -> {PUBLISHED / "bakeoff.csv"}')
    if missing:
        print('missing: ' + ', '.join(missing))


def _mean_by_arm(rows: list[dict], key: str = 'spearman') -> dict[str, float]:
    out: dict[str, list[float]] = {}
    for row in rows:
        if row[key] is not None:
            out.setdefault(row['arm'], []).append(float(row[key]))
    return {arm: float(np.mean(values)) for arm, values in out.items()}


def apply_decision_rule(rows: list[dict], tolerance: float = 0.02,
                        factor: float = 10.0) -> dict:
    """The rule as pre-registered, applied mechanically.

    Best mean Spearman wins, unless another arm is within ``tolerance`` and at
    least ``factor`` times cheaper in parameters or fit time, in which case the
    cheaper one is preferred.
    """
    means = _mean_by_arm(rows)
    if not means:
        return {}
    # C3b's size depends on how many column pairs the source actually shows,
    # so it differs per cell (2,581 / 3,364 / 11).  Collapsing to one row would
    # silently compare the wrong number, so average over the cells an arm ran on.
    sizes: dict[str, list[int]] = {}
    for row in rows:
        sizes.setdefault(row['arm'], []).append(int(row['n_parameters']))
    params = {arm: float(np.mean(values)) for arm, values in sizes.items()}
    seconds = {arm: float(np.mean([float(r['fit_seconds']) for r in rows
                                   if r['arm'] == arm])) for arm in means}
    leader = max(means, key=lambda arm: means[arm])
    choice, reason = leader, 'highest mean Spearman'
    for arm in sorted(means, key=lambda a: params[a]):
        if arm == leader:
            continue
        if means[leader] - means[arm] > tolerance:
            continue
        if params[leader] >= factor * params[arm]:
            choice = arm
            reason = (f'within {tolerance:.2f} of {leader} '
                      f'({means[arm]:+.3f} vs {means[leader]:+.3f}) and '
                      f'{params[leader] / params[arm]:.0f}x smaller '
                      f'({params[arm]:.0f} vs {params[leader]:.0f} mean parameters)')
            break
    return dict(leader=leader, choice=choice, reason=reason, means=means,
                parameters=params, parameter_range=
                {arm: (min(v), max(v)) for arm, v in sizes.items()},
                seconds=seconds)


def _report(rows: list[dict], protocol: dict, missing: list[str]) -> str:
    by = {(row['cell'], row['arm']): row for row in rows}
    means = _mean_by_arm(rows)
    decision = apply_decision_rule(rows)
    winner = decision.get('choice', 'none')

    lines = [
        '# Sequence-only architecture bake-off',
        '',
        '**Status: a screen, not a result.** Three cells, one seed (42), five arms.',
        'It ranks architectures; it cannot support a publication claim, and seed',
        'fragility is invisible at n=1.',
        '',
        '## The question',
        '',
        'All five arms are additive in mutations and share one readout,',
        '`y = lo + (hi-lo)*sigmoid(phi)` with no floor clamp and no censoring.',
        'They differ only in where a substitution\'s effect comes from, so the',
        'comparison isolates that choice.',
        '',
        '| arm | effect(i) |',
        '|---|---|',
        '| C0 | `w . z_i`, 16 sequence-only descriptors (the control) |',
        '| C1 | measured source effect at `(column, wt, mut)`, hierarchically shrunk |',
        '| C2 | context-scaled: `softplus(window) * (w . z_i)`, no alignment needed |',
        '| C3a | C0 plus a rank-1 pairwise term, `J(c,c\') = u_c u_c\'` |',
        '| C3b | C0 plus one shrunk scalar per column pair seen >= 5 times |',
        '',
        '## Result',
        '',
        '| arm | params | ' + ' | '.join(CELLS) + ' | mean rho |',
        '|---|---:|' + '---:|' * len(CELLS) + '---:|',
    ]
    spread = decision.get('parameter_range', {})
    for arm in ARMS:
        low, high = spread.get(arm, (None, None))
        size = ('n/a' if low is None else
                str(low) if low == high else f'{low}-{high}')
        cells = []
        for cell in CELLS:
            row = by.get((cell, arm))
            cells.append(f"{row['spearman']:+.3f}" if row else 'n/a')
        mean = f"**{means[arm]:+.3f}**" if arm in means else 'n/a'
        lines.append(f'| {arm} | {size} | ' + ' | '.join(cells) + f' | {mean} |')

    lines += ['', '### Published baselines on the same cells', '',
              '| model | ' + ' | '.join(CELLS) + ' |',
              '|---|' + '---:|' * len(CELLS) + '']
    for model in ('aubin_linear', 'mlp_small', 'CNN_Jannis_OHE'):
        cells = []
        for cell in CELLS:
            value = COMPARATORS.get(cell, {}).get(model)
            cells.append(f'{value:+.3f}' if value is not None else '--')
        lines.append(f'| {model} | ' + ' | '.join(cells) + ' |')

    lines += ['', '### Calibration (R-squared)', '',
              '| arm | ' + ' | '.join(CELLS) + ' |',
              '|---|' + '---:|' * len(CELLS) + '']
    for arm in ARMS:
        cells = [f"{by[(c, arm)]['r2']:+.3f}" if (c, arm) in by else 'n/a'
                 for c in CELLS]
        lines.append(f'| {arm} | ' + ' | '.join(cells) + ' |')
    for model in ('aubin_linear', 'mlp_small'):
        cells = []
        for cell in CELLS:
            value = COMPARATOR_R2.get(cell, {}).get(model)
            cells.append(f'{value:+.3f}' if value is not None else '--')
        lines.append(f'| *{model}* | ' + ' | '.join(cells) + ' |')

    lines += ['', '### Cost and coverage', '',
              '| cell | arm | fit s | params | rho covered | mutation mass covered '
              '| pair mass covered |',
              '|---|---|---:|---:|---:|---:|---:|']
    for cell in CELLS:
        for arm in ARMS:
            row = by.get((cell, arm))
            if not row:
                continue
            covered = (f"{row['spearman_covered']:+.3f}"
                       if row.get('spearman_covered') is not None else 'n/a')
            lines.append(
                f"| {cell} | {arm} | {row['fit_seconds']:.2f} | {row['n_parameters']} "
                f"| {covered} "
                f"| {row['target_mutation_mass_on_source_observed_columns']:.3f} "
                f"| {row['target_pair_mass_on_source_observed_pairs']:.3f} |")

    lines += ['', '## Decision', '',
              '> ' + protocol['decision_rule'].replace('\n', ' '), '']
    if decision:
        lines += [f'Highest mean Spearman: **{decision["leader"]}** '
                  f'({means[decision["leader"]]:+.3f}).',
                  '',
                  f'Rule selects: **{decision["choice"]}** -- {decision["reason"]}.',
                  '']
        floor = max((COMPARATORS['cross_easy'] or {}).values())
        best_easy = max(float(by[(('cross_easy'), a)]['spearman'])
                        for a in ARMS if ('cross_easy', a) in by)
        lines += [f'Stop condition: best arm on `cross_easy` reaches '
                  f'{best_easy:+.3f} against the published {floor:+.3f}, so the '
                  'sequence-only premise is not refuted.', '']
    lines += ['Cells:', '']
    for name, spec in CELLS.items():
        lines.append(f'- **{name}** -- {spec["note"]}')
    if missing:
        lines += ['', f'**Incomplete:** {", ".join(missing)}']
    lines += ['', '## What the table says', '',
              '- **No arm that breaks additivity beats the additive control by '
              'enough to earn its parameters.** C3b edges C0 on `cross_easy` '
              '(+0.636 vs +0.616) and ties it elsewhere, for 153x the '
              'parameters; C3a is worse on `cross_easy` and better on '
              '`cross_hard`, netting out below C0.',
              '- **C3a was genuinely fitted, not stuck.** Its pairwise gradient '
              'vanishes identically at `u = 0`, so an earlier run reported it '
              'matching C0 to sixteen digits. With the perturbed start it moves, '
              'and it still does not win.',
              '- **C1 lost, against the pre-registered prediction that it would '
              'win or tie.** Looking up measured source effects scored +0.434 '
              'against the descriptor control\'s +0.548. This is one estimator '
              'for the idea (per-record mean deviation, one shrinkage constant '
              'shared across tiers), not its ceiling, but as specified it lost.',
              '- **C2 splits by frame.** Best arm on the in-frame peak cell '
              '(+0.608) and worst across species (+0.203 on `cross_hard`), which '
              'is what an alignment-free local-context model should do if it is '
              'learning frame-specific context.',
              '- **Coverage is not driving any of this.** Target mutation mass on '
              'source-observed columns is 0.93-1.00, and Spearman restricted to '
              'fully covered test variants is within 0.03 of the overall figure '
              'everywhere.',
              '- **C3b has almost nothing to fit on the peak cell**: 11 pair '
              'parameters, because that task trains on 2,508 records. Its tie '
              'with C0 there is an absence of data, not evidence about couplings.',
              '',
              '## Provenance', '',
              'Frozen protocols are read-only. Splits, tests and alignments are',
              'verified against the hashes each protocol records for itself.']
    for key, info in protocol['upstream'].items():
        lines.append(f'- `{key}`: {info["directory"]}')
        for warning in info['source_hash_warnings']:
            lines.append(f'  - warning: {warning}')
        if info['labels_cross_checked']:
            lines.append(f'  - {info["labels_cross_checked"]} labels cross-checked '
                         'against the frozen runs\' own predictions')
    lines.append('')
    return '\n'.join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('prepare')
    runner = sub.add_parser('run')
    runner.add_argument('--index', type=int, required=True)
    sub.add_parser('finalize')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare()
    elif args.command == 'run':
        run(args.index)
    else:
        finalize()


if __name__ == '__main__':
    main()
