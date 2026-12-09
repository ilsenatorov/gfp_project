"""Summarise the matched-transfer runs and write the tables and figures."""

from __future__ import annotations

import csv
import shutil
from pathlib import Path

from scripts.peak_characterization import analysis as A
from scripts.peak_characterization import figures as F

RESULTS = Path('results/peak_characterization')


def write(name: str, rows: list[dict]) -> None:
    if not rows:
        print(f'  skipped {name} (no rows)')
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with (RESULTS / name).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, restval='')
        writer.writeheader()
        writer.writerows(rows)
    print(f'  wrote {name} ({len(rows)} rows)')


def matrix(rows, arm, scale, model, metric='spearman'):
    """One row per source, one column per target."""
    values = A.cells(rows, arm, scale, model, metric)
    sources = sorted({k[0] for k in values})
    targets = sorted({k[1] for k in values})
    out = []
    for source in sources:
        record = {'arm': arm, 'scale': scale, 'model': model,
                  'metric': metric, 'source': source}
        for target in targets:
            record[target] = (round(values[(source, target)], 4)
                              if (source, target) in values else '')
        out.append(record)
    return out


def main() -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    shutil.copy(A.RUNS, RESULTS / 'matched_transfer_per_run.csv')
    runs = A.read(A.RUNS)
    print(f'  {len(runs)} fit-by-test rows')

    write('matched_transfer_summary.csv', A.arm_summary('spearman')
          + A.arm_summary('r2'))

    matrices = []
    arms = sorted({r['arm'] for r in runs if r['model'] != 'infeasible'})
    for arm in arms:
        for scale in sorted({r['scale'] for r in runs if r['arm'] == arm}):
            for model in ('ours', 'ours_descr', 'mlp_small'):
                for metric in ('spearman', 'r2'):
                    matrices.extend(matrix(runs, arm, scale, model, metric))
    write('matched_transfer_matrices.csv', matrices)

    correlations = []
    for model in ('ours', 'mlp_small'):
        rows, _ = A.build(arm='random', scale='log_raw', model=model)
        for row in rows:
            correlations.append({'model': model, **row})
    write('property_correlations.csv', correlations)

    contrasts = []
    for model in ('ours', 'mlp_small'):
        contrasts.extend(A.matched_distance_contrasts(model=model))
    write('matched_distance_contrasts.csv', contrasts)

    source_rows = []
    for model in ('ours', 'mlp_small'):
        correlation, advantage = A.source_level(model=model)
        for row in correlation:
            source_rows.append({'model': model, **row})
        for source, value in sorted(advantage.items(), key=lambda x: -x[1]):
            source_rows.append({'model': model, 'property': '(source advantage)',
                                'label': source, 'n_sources': '',
                                'spearman': round(value, 4), 'p': ''})
    write('source_level_analysis.csv', source_rows)

    infeasible = [r for r in runs if r['model'] == 'infeasible']
    if infeasible:
        write('distance_matching_infeasible.csv',
              [{'target': r['target'], 'source': r['source'],
                'common_support': r['budget']} for r in infeasible])

    print('figures')
    F.matched_transfer()
    F.transfer_vs_distance()
    F.property_correlations()
    F.fragility_advantage()
    F.model_by_arm()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
