"""Matched ablation: structural descriptors versus the sequence-only set.

Comparing our numbers to the published structure-model figures is unfair in
both directions -- those are best-of-seven-sources averaged over five seeds,
ours were one source and one seed -- so this module instead swaps **only the
descriptor tensor** inside one pipeline.  Splits, readout, optimiser, decay
grid, metrics and seed are identical across every arm, so the contrast is the
feature set and nothing else.

Both descriptor tensors are indexed the same way for the four natural
proteins -- by the gene's own position and its own wild-type residue -- which
is what makes the swap legitimate.  ``scripts/structure_model/descriptors.py``
builds ``(L, 20, 21)`` from each protein's own crystal structure and the
Rosetta table, ``extra_features.build_extra`` adds 8 more, and this module
concatenates those 29 with our 16 into one ``(L, 20, 45)`` block per gene.
Each arm is then a named subset of those 45 columns.

Scope: the two cross-species cells only.  The artificial-peak cell is excluded
because a cgre peak has no structure of its own; the structure model handles it
by re-expressing peak variants against *cgreGFP* wild type, which changes the
mutation set, so including it would no longer be a matched comparison.

One honesty note carried deliberately into the table: ``stage29`` reproduces
the structure model's feature content **including** its defect, so its
``pssm_*`` columns are identically zero for amacGFP and avGFP.  That is what
the published numbers were computed with.  Arms prefixed ``seq16`` use our
fixed lookup instead, which is why ``seq16+geom+ddg`` is not the same thing as
``stage29``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time

import numpy as np

from scripts.regression_metrics import metrics
from scripts.seqfit import arms as A
from scripts.seqfit import features as F
from scripts.seqfit import link
from scripts.seqfit.bakeoff import SEED, load_cell
from scripts.seqfit.common import (CELLS, COMPARATORS, OUT, PUBLISHED, digest,
                                   read_csv, write_csv)

#: Cells with a genuine structure and ddG table for both source and target.
ABLATION_CELLS = ('cross_easy', 'cross_hard')

#: Extra columns that arrive unscaled from ``build_extra`` and need z-scoring
#: to sit on the same footing as everything else under weight decay.
SCALE_EXTRAS = ('pos_mean_ddg', 'pos_max_ddg', 'pssm_wt', 'pssm_mut', 'pssm_entropy')


def build_combined() -> tuple[dict[str, np.ndarray], list[str]]:
    """``(L, 20, 45)`` per natural gene: our 16 columns, then the model's 29."""
    from scripts.structure_model import descriptors as SD
    from scripts.structure_model.extra_features import build_extra
    from scripts.seqfit.bakeoff import load_cell as _  # noqa: F401  (import order)
    from scripts.seqfit.columns import load_frame
    from scripts.seqfit.common import UPSTREAM

    frame = load_frame(UPSTREAM['ortholog'])
    mine, _manifest = F.build(frame)
    base, masks, _ = SD.build(standardise=True)
    extra, extra_names = build_extra(include_identity=False)

    names = ([f'seq_{n}' for n in F.DESCRIPTOR_NAMES]
             + [f'st_{n}' for n in SD.DESCRIPTOR_NAMES]
             + [f'st_{n}' for n in extra_names])
    tensors: dict[str, np.ndarray] = {}
    for gene in base:
        tensors[gene] = np.concatenate(
            [mine[gene], base[gene], extra[gene]], axis=2)

    index = {name: i for i, name in enumerate(names)}
    for name in SCALE_EXTRAS:
        column = index[f'st_{name}']
        pooled = np.concatenate([tensors[g][:, :, column].ravel() for g in tensors])
        mean, sd = float(pooled.mean()), float(pooled.std() or 1.0)
        for gene in tensors:
            tensors[gene][:, :, column] = (tensors[gene][:, :, column] - mean) / sd

    for gene, block in tensors.items():
        if not np.isfinite(block).all():
            raise ValueError(f'{gene}: non-finite combined descriptors')
    return tensors, names


def groups(names: list[str]) -> dict[str, list[str]]:
    """Named column groups the arms are composed from."""
    from scripts.structure_model import descriptors as SD
    geometry = [f'st_{n}' for n in SD.GROUPS['structure']] + ['st_wcn']
    ddg = ['st_ddg', 'st_ddg_missing', 'st_pos_mean_ddg', 'st_pos_max_ddg']
    chemistry = [f'st_{n}' for n in SD.GROUPS['chemistry']]
    alignment = ['st_ortholog_conserved', 'st_mut_is_ortholog_residue',
                 'st_pssm_wt', 'st_pssm_mut', 'st_pssm_entropy']
    mine = [f'seq_{n}' for n in F.DESCRIPTOR_NAMES]
    out = dict(seq16=mine, geometry=geometry, ddg=ddg,
               st_chemistry=chemistry, st_alignment=alignment,
               load=['seq_load'])
    for group, columns in out.items():
        missing = [c for c in columns if c not in names]
        if missing:
            raise KeyError(f'{group}: missing columns {missing}')
    return out


def arm_specs(names: list[str]) -> dict[str, list[str]]:
    """Each arm as an ordered, de-duplicated column list."""
    g = groups(names)

    def combine(*keys):
        out: list[str] = []
        for key in keys:
            for column in g[key]:
                if column not in out:
                    out.append(column)
        return out

    return {
        # the sequence-only control, identical to the bake-off's C0
        'seq16': combine('seq16'),
        # each structural group alone, with a load term so counts still register
        'geometry_only': combine('geometry', 'load'),
        'ddg_only': combine('ddg', 'load'),
        # the structure model's own feature content, defect included
        'stage29': combine('st_chemistry', 'ddg', 'geometry', 'st_alignment', 'load'),
        'stage29_minus_geometry': combine('st_chemistry', 'ddg', 'st_alignment', 'load'),
        # does structure add anything on top of our fixed sequence features?
        'seq16+geometry': combine('seq16', 'geometry'),
        'seq16+ddg': combine('seq16', 'ddg'),
        'seq16+geometry+ddg': combine('seq16', 'geometry', 'ddg'),
        'everything': combine('seq16', 'st_chemistry', 'ddg', 'geometry', 'st_alignment'),
    }


def _subset(bundle: A.Bundle, columns: list[int]) -> A.Bundle:
    return dataclasses.replace(bundle, z=bundle.z[:, columns])


def fit(cell_name: str, arm: str, tensors, names) -> tuple[dict, np.ndarray, np.ndarray]:
    cell = load_cell(cell_name)
    spec = arm_specs(names)[arm]
    index = {name: i for i, name in enumerate(names)}
    columns = [index[name] for name in spec]

    full = {part: A.encode(cell[part], cell['frame'], tensors)
            for part in ('train', 'validation', 'test')}
    bundles = {part: _subset(bundle, columns) for part, bundle in full.items()}
    y = {part: A.labels(cell[part]) for part in ('train', 'validation', 'test')}

    started = time.perf_counter()
    lo, hi = float(np.min(y['train'])), float(np.max(y['train']))
    init = link.warm_start(bundles['train'].summed_z(), y['train'], lo, hi)
    batches = {part: A.Arm.batch(bundle) for part, bundle in bundles.items()}
    model, info = link.fit(
        lambda: A.Additive(len(columns), init), batches['train'], y['train'],
        batches['validation'], y['validation'], seed=SEED)
    seconds = time.perf_counter() - started
    prediction = link.predict(model, batches['test'])
    scores = metrics(y['test'], prediction)

    return dict(cell=cell_name, arm=arm, seed=SEED, n_features=len(columns),
                n_parameters=model.arm.n_parameters(),
                fit_seconds=round(seconds, 4),
                spearman=scores['spearman'], r2=scores['r2'],
                rmse=scores['rmse'], pearson=scores['pearson'],
                wasserstein=scores['wasserstein'],
                js_divergence=scores['js_divergence'],
                n_test=len(cell['test']),
                selected_decay=info['selected_decay'],
                validation_mse=info['validation_mse'],
                features=json.dumps(spec)), prediction, y['test']


def jobs(names: list[str]) -> list[tuple[str, str]]:
    return [(cell, arm) for cell in ABLATION_CELLS for arm in arm_specs(names)]


DIRECTORY = OUT / 'ablation'


def run(index: int | None = None) -> None:
    tensors, names = build_combined()
    grid = jobs(names)
    chosen = grid if index is None else [grid[index]]
    for cell_name, arm in chosen:
        out = DIRECTORY / cell_name / arm
        if (out / 'metrics.json').exists():
            print(f'{cell_name}/{arm}: already complete')
            continue
        row, prediction, truth = fit(cell_name, arm, tensors, names)
        out.mkdir(parents=True, exist_ok=True)
        (out / 'metrics.json').write_text(json.dumps(row, indent=2) + '\n')
        print(f"{cell_name:11s} {arm:24s} features={row['n_features']:3d} "
              f"rho={row['spearman']:+.4f} r2={row['r2']:+.4f} "
              f"{row['fit_seconds']:.1f}s")


def finalize() -> None:
    _, names = build_combined()
    specs = arm_specs(names)
    rows = []
    for cell_name in ABLATION_CELLS:
        for arm in specs:
            path = DIRECTORY / cell_name / arm / 'metrics.json'
            if path.exists():
                rows.append(json.loads(path.read_text()))
    if not rows:
        raise SystemExit('No ablation fits found')
    PUBLISHED.mkdir(parents=True, exist_ok=True)
    write_csv(PUBLISHED / 'ablation_structure_vs_sequence.csv', rows)
    (PUBLISHED / 'ABLATION.md').write_text(_report(rows, specs))
    print(f'{len(rows)} fits -> {PUBLISHED / "ablation_structure_vs_sequence.csv"}')


def _report(rows: list[dict], specs: dict[str, list[str]]) -> str:
    by = {(row['cell'], row['arm']): row for row in rows}
    order = list(specs)

    def mean(arm, key='spearman'):
        values = [by[(c, arm)][key] for c in ABLATION_CELLS if (c, arm) in by]
        return float(np.mean(values)) if values else None

    lines = [
        '# Structural descriptors versus sequence-only, matched',
        '',
        'One pipeline, one seed (42), identical splits, readout, optimiser,',
        'decay grid and metrics. **Only the descriptor tensor changes.** This is',
        'the comparison the bake-off could not make, because the published',
        'structure-model figures are best-of-seven-sources averaged over five',
        'seeds while ours were a single source and seed.',
        '',
        '## Arms',
        '',
        '| arm | features | what it asks |',
        '|---|---:|---|',
        '| `seq16` | 16 | the sequence-only control (the bake-off\'s C0) |',
        '| `geometry_only` | 12 | how far do crystal geometry + WCN get alone |',
        '| `ddg_only` | 5 | how far does Rosetta ddG get alone |',
        '| `stage29` | 30 | the structure model\'s own feature content, defect included |',
        '| `stage29_minus_geometry` | 19 | its published structure ablation, re-run here |',
        '| `seq16+geometry` | 27 | **does geometry add on top of sequence?** |',
        '| `seq16+ddg` | 20 | **does Rosetta ddG add on top of sequence?** |',
        '| `seq16+geometry+ddg` | 31 | both |',
        '| `everything` | 45 | the union |',
        '',
        '## Result',
        '',
        '| arm | features | ' + ' | '.join(ABLATION_CELLS) + ' | mean rho |',
        '|---|---:|' + '---:|' * len(ABLATION_CELLS) + '---:|',
    ]
    for arm in order:
        count = next((by[(c, arm)]['n_features'] for c in ABLATION_CELLS
                      if (c, arm) in by), None)
        cells = [f"{by[(c, arm)]['spearman']:+.3f}" if (c, arm) in by else 'n/a'
                 for c in ABLATION_CELLS]
        value = mean(arm)
        lines.append(f'| `{arm}` | {count if count else "n/a"} | '
                     + ' | '.join(cells)
                     + (f' | **{value:+.3f}** |' if value is not None else ' | n/a |'))

    lines += ['', '### Calibration (R-squared)', '',
              '| arm | ' + ' | '.join(ABLATION_CELLS) + ' |',
              '|---|' + '---:|' * len(ABLATION_CELLS)]
    for arm in order:
        cells = [f"{by[(c, arm)]['r2']:+.3f}" if (c, arm) in by else 'n/a'
                 for c in ABLATION_CELLS]
        lines.append(f'| `{arm}` | ' + ' | '.join(cells) + ' |')

    lines += ['', '### Published baselines on the same two cells', '',
              '| model | ' + ' | '.join(ABLATION_CELLS) + ' |',
              '|---|' + '---:|' * len(ABLATION_CELLS)]
    for model in ('aubin_linear', 'mlp_small', 'CNN_Jannis_OHE'):
        cells = [f"{COMPARATORS[c][model]:+.3f}" for c in ABLATION_CELLS]
        lines.append(f'| {model} | ' + ' | '.join(cells) + ' |')

    base, stage = mean('seq16'), mean('stage29')
    deltas = {arm: (mean(arm) - base) for arm in
              ('seq16+geometry', 'seq16+ddg', 'seq16+geometry+ddg', 'everything')
              if mean(arm) is not None and base is not None}
    lines += ['', '## Reading', '']
    if base is not None and stage is not None:
        lines.append(f'- `seq16` {base:+.3f} versus `stage29` {stage:+.3f}: '
                     f'**{base - stage:+.3f}** for the sequence-only set, at 16 '
                     'features against 30.')
    for arm, delta in deltas.items():
        lines.append(f'- adding {arm.replace("seq16+", "")} to `seq16`: '
                     f'**{delta:+.3f}**')
    lines += ['',
              '## Caveats',
              '',
              '- Two cells, one seed. This isolates the feature set cleanly but',
              '  cannot speak to seed or source variability.',
              '- `stage29` carries the published feature content including the',
              '  extant-MSA lookup defect, so its `pssm_*` columns are zero for',
              '  amacGFP and avGFP. Arms prefixed `seq16` use the fixed lookup.',
              '  Part of any `seq16` advantage is therefore that fix, not the',
              '  absence of structure.',
              '- The structure arms use the target protein\'s own crystal',
              '  structure and Rosetta table at prediction time. They are',
              '  zero-shot in labels, not in structure.',
              '- `st_wcn` and `bfactor_z` are standardised per protein upstream,',
              '  so they can act partly as protein-identity labels.',
              '- The artificial-peak cell is excluded; see the module docstring.',
              '']
    return '\n'.join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    runner = sub.add_parser('run')
    runner.add_argument('--index', type=int, default=None)
    sub.add_parser('finalize')
    args = parser.parse_args()
    if args.command == 'run':
        run(args.index)
    else:
        finalize()


if __name__ == '__main__':
    main()
