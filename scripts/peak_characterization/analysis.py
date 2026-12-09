"""Which landscape property predicts how well a source transfers?

Takes the per-fit transfer results and the per-landscape property table and
asks, across source-target cells, what actually explains transfer quality.
Each cell is averaged over seeds first.  Because targets differ enormously in
how hard they are, every correlation is reported twice: raw, and after
removing the target's mean ("within-target"), which is the honest version --
it asks whether a source does better *than other sources on the same target*.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'results/peak_characterization'
RUNS = Path('/data/users/akolchina/gfp_project_peak_characterization'
            '/per_run_matched_transfer.csv')

#: Source properties tested as explanations of transfer quality.
SOURCE_PROPERTIES = [
    ('n_genotypes', 'library size'),
    ('dark_fraction_at_3_mutations', 'fragility (dark fraction at 3 mutations)'),
    ('sd_fitness', 'spread of fitness'),
    ('informative_fraction', 'fraction in the measurable middle'),
    ('additive_cv_r2', 'additive model CV R2'),
    ('roughness_to_slope', 'roughness-to-slope'),
    ('strong_epistasis_fraction', 'fraction with strong epistasis'),
    ('gamma_1', 'gamma at background distance 1'),
    (f'rarefied_richness_at_4000', 'rarefied substitution richness'),
    ('dynamic_range_dex', 'usable dynamic range'),
]

PAIR_PROPERTIES = [
    ('wt_hamming', 'wild-type Hamming distance'),
    ('expected_cloud_hamming', 'expected distance between clouds'),
    ('median_nearest_neighbour', 'median nearest-neighbour distance'),
    ('coverage_global', 'source coverage of the target, cgreGFP frame'),
    ('jaccard_local', 'shared substitutions, own-wild-type frame'),
    ('target_defining_covered', "target's defining mutations seen by the source"),
]


def read(path):
    with Path(path).open() as handle:
        rows = list(csv.DictReader(handle))
    # Pooled Minis has eleven wild types, so a distance-matched design against
    # "its wild type" is meaningless; those rows are dropped wherever they
    # survive in an older run of the transfer script.
    return [r for r in rows
            if not (r.get('arm') == 'distance' and r.get('target') == 'Minis')]


def cells(rows, arm, scale, model, metric='spearman'):
    """Mean metric per (source, target) cell, over seeds."""
    bucket = defaultdict(list)
    for row in rows:
        if row['arm'] != arm or row['scale'] != scale or row['model'] != model:
            continue
        if not row[metric]:
            continue
        bucket[(row['source'], row['target'])].append(float(row[metric]))
    return {k: float(np.mean(v)) for k, v in bucket.items()}


def within_target(values: dict) -> dict:
    """Subtract each target's mean across sources."""
    by_target = defaultdict(list)
    for (source, target), value in values.items():
        by_target[target].append(value)
    means = {t: float(np.mean(v)) for t, v in by_target.items()}
    return {k: v - means[k[1]] for k, v in values.items()}


def correlate(values: dict, feature: dict) -> dict:
    pairs = [(feature[k], v) for k, v in values.items() if k in feature
             and feature[k] == feature[k]]
    if len(pairs) < 5:
        return {'n': len(pairs), 'spearman': float('nan'), 'p': float('nan')}
    x = np.array([p[0] for p in pairs])
    y = np.array([p[1] for p in pairs])
    result = stats.spearmanr(x, y)
    return {'n': len(pairs), 'spearman': float(result.statistic),
            'p': float(result.pvalue)}


def build(arm='random', scale='log_raw', model='ours'):
    runs = read(RUNS)
    properties = {r['landscape']: r for r in read(RESULTS / 'landscape_properties.csv')}
    pairwise = {(r['source'], r['target']): r
                for r in read(RESULTS / 'pairwise_distances.csv')}
    values = {k: v for k, v in cells(runs, arm, scale, model).items() if k[0] != k[1]}
    centred = within_target(values)

    rows = []
    for key, label in SOURCE_PROPERTIES:
        feature = {}
        for (source, target) in values:
            raw = properties.get(source, {}).get(key, '')
            feature[(source, target)] = float(raw) if raw not in ('', 'nan') else float('nan')
        raw_result = correlate(values, feature)
        centred_result = correlate(centred, feature)
        rows.append({'kind': 'source', 'property': key, 'label': label,
                     'spearman_raw': round(raw_result['spearman'], 3),
                     'p_raw': round(raw_result['p'], 4),
                     'spearman_within_target': round(centred_result['spearman'], 3),
                     'p_within_target': round(centred_result['p'], 4),
                     'n_cells': raw_result['n']})
    for key, label in PAIR_PROPERTIES:
        feature = {}
        for cell in values:
            raw = pairwise.get(cell, {}).get(key, '')
            feature[cell] = float(raw) if raw not in ('', 'nan') else float('nan')
        raw_result = correlate(values, feature)
        centred_result = correlate(centred, feature)
        rows.append({'kind': 'pair', 'property': key, 'label': label,
                     'spearman_raw': round(raw_result['spearman'], 3),
                     'p_raw': round(raw_result['p'], 4),
                     'spearman_within_target': round(centred_result['spearman'], 3),
                     'p_within_target': round(centred_result['p'], 4),
                     'n_cells': raw_result['n']})
    return rows, values


def arm_summary(metric='spearman'):
    """Mean transfer per arm, model and source, over all targets and seeds."""
    runs = read(RUNS)
    bucket = defaultdict(list)
    for row in runs:
        if row['model'] == 'infeasible' or not row[metric]:
            continue
        if row['source'] == row['target']:
            continue
        bucket[(row['arm'], row['scale'], row['model'], row['source'])].append(
            float(row[metric]))
    rows = []
    for (arm, scale, model, source), values in sorted(bucket.items()):
        rows.append({'arm': arm, 'scale': scale, 'model': model, 'source': source,
                     'metric': metric, 'mean': round(float(np.mean(values)), 4),
                     'sd': round(float(np.std(values, ddof=1)), 4)
                           if len(values) > 1 else '',
                     'n_cells': len(values)})
    return rows


def source_level(arm='random', scale='log_raw', model='ours'):
    """Per-source transfer advantage, which is the honest unit for a source property.

    The cell-level correlations treat thirty source-target cells as thirty
    observations, but cells sharing a source are not independent -- there are
    only six distinct values of any source property in this dataset.  This
    collapses each source to one number, the mean of its within-target
    residuals, so a correlation against a source property has n = 6.  Six
    points cannot establish much, and the p-values are reported so that is
    visible rather than hidden.
    """
    runs = read(RUNS)
    properties = {r['landscape']: r for r in read(RESULTS / 'landscape_properties.csv')}
    values = {k: v for k, v in cells(runs, arm, scale, model).items() if k[0] != k[1]}
    centred = within_target(values)
    by_source = defaultdict(list)
    for (source, _), value in centred.items():
        by_source[source].append(value)
    advantage = {s: float(np.mean(v)) for s, v in by_source.items()}

    rows = []
    for key, label in SOURCE_PROPERTIES:
        pairs = []
        for source, value in advantage.items():
            raw = properties.get(source, {}).get(key, '')
            if raw in ('', 'nan'):
                continue
            pairs.append((float(raw), value))
        if len(pairs) < 4:
            continue
        result = stats.spearmanr([p[0] for p in pairs], [p[1] for p in pairs])
        rows.append({'property': key, 'label': label, 'n_sources': len(pairs),
                     'spearman': round(float(result.statistic), 3),
                     'p': round(float(result.pvalue), 4)})
    return sorted(rows, key=lambda r: -abs(r['spearman'])), advantage


#: Smallest difference in dark-fraction-at-three that counts as a real
#: difference in fragility between two sources.
FRAGILITY_GAP = 0.20


def matched_distance_contrasts(arm='random', scale='log_raw', model='ours'):
    """Pairs of sources equidistant from the same target, compared directly.

    The cleanest evidence available here, because distance is held exactly
    rather than modelled: for a given target, two sources whose wild types sit
    the same Hamming distance away differ only in their other properties.
    """
    runs = read(RUNS)
    pairwise = {(r['source'], r['target']): r
                for r in read(RESULTS / 'pairwise_distances.csv')}
    properties = {r['landscape']: r for r in read(RESULTS / 'landscape_properties.csv')}
    values = {k: v for k, v in cells(runs, arm, scale, model).items() if k[0] != k[1]}
    groups = defaultdict(list)
    for (source, target), value in values.items():
        distance = pairwise[(source, target)]['wt_hamming']
        if distance in ('', 'nan'):
            continue
        groups[(target, int(float(distance)))].append((source, value))
    rows = []
    for (target, distance), members in sorted(groups.items()):
        if len(members) < 2:
            continue
        for i, (left, left_value) in enumerate(members):
            for right, right_value in members[i + 1:]:
                dark_left = float(properties[left]['dark_fraction_at_3_mutations'])
                dark_right = float(properties[right]['dark_fraction_at_3_mutations'])
                if dark_left >= dark_right:
                    fragile, flat = (left, left_value, dark_left), (right, right_value, dark_right)
                else:
                    fragile, flat = (right, right_value, dark_right), (left, left_value, dark_left)
                gap = fragile[2] - flat[2]
                rows.append({
                    'model': model, 'target': target, 'wt_hamming': distance,
                    'fragile_source': fragile[0], 'fragile_dark_at_3': round(fragile[2], 3),
                    'fragile_spearman': round(fragile[1], 4),
                    'flat_source': flat[0], 'flat_dark_at_3': round(flat[2], 3),
                    'flat_spearman': round(flat[1], 4),
                    'fragility_gap': round(gap, 3),
                    'advantage_of_fragile': round(fragile[1] - flat[1], 4),
                    'comparable': int(gap >= FRAGILITY_GAP)})
    return rows
