"""Compute every peak statistic and write the tables the report and figures use."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from scripts.peak_characterization import geometry as G
from scripts.peak_characterization import shape as S
from scripts.peak_characterization.landscapes import (
    BIG_PEAKS, MAIN, PLATE_FILES, REFERENCE_PLATE, gain_spread, load_all,
    mini_names, plate_gains, read_controls)
from scripts.structure_model import descriptors as D
from scripts.structure_model.frames import load_references

OUT = Path('results/peak_characterization')
RAREFY = 4000
RAREFY_GENOTYPES = 4000


def write(name: str, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(rows[0].keys())
    with (OUT / name).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f'  wrote {name} ({len(rows)} rows)')


def raw_ddg() -> dict[tuple[int, str], float]:
    """Upstream Rosetta ddG predictions for cgreGFP, in kcal/mol.

    Read raw rather than through the descriptor tensor, whose ddG column is
    clipped and log-compressed for the model and so is not in physical units.
    """
    from scripts.structure_model.frames import INPUTS
    out: dict[tuple[int, str], float] = {}
    with (INPUTS / 'ddG_predictions.csv').open() as handle:
        for row in csv.DictReader(handle):
            if row.get('gene', '').strip() != 'cgreGFP':
                continue
            token = row.get('aa_genotype_native', '').strip()
            value = (row.get('ddG_prediction') or '').strip()
            if not token or not value:
                continue
            try:
                out[(int(token[1:-1]), token[-1])] = float(value)
            except ValueError:
                continue
    return out


def defining_sets(landscapes, names):
    """The substitutions that separate each peak's wild type from cgreGFP's."""
    cgre = landscapes['cgreGFP'].wt_sequence
    return {name: {(i, b) for i, (a, b) in
                   enumerate(zip(cgre, landscapes[name].wt_sequence)) if a != b}
            for name in names}


def structural_load(landscapes, tensor, mask, names, descriptor_names):
    """Where each peak's defining mutations sit, and how destabilising they are."""
    cgre = landscapes['cgreGFP'].wt_sequence
    alphabet = 'ACDEFGHIKLMNPQRSTVWY'
    columns = {n: i for i, n in enumerate(descriptor_names)}
    ddg_table = raw_ddg()
    rows = []
    for name in names:
        defining = sorted(defining_sets(landscapes, [name])[name])
        if not defining:
            continue
        ddg = [ddg_table[m] for m in defining if m in ddg_table]
        sasa, chromophore = [], []
        for position, residue in defining:
            column = alphabet.index(residue)
            if not mask[position, column]:
                continue
            sasa.append(float(tensor[position, column, columns['rel_sasa']]))
            chromophore.append(
                float(tensor[position, column, columns['dist_chromophore']]))
        rows.append({
            'landscape': name, 'n_defining': len(defining),
            'n_with_ddg': len(ddg),
            'ddg_sum_kcal': round(float(np.sum(ddg)), 2) if ddg else '',
            'ddg_mean_kcal': round(float(np.mean(ddg)), 2) if ddg else '',
            'ddg_max_kcal': round(float(np.max(ddg)), 2) if ddg else '',
            'mean_rel_sasa_z': round(float(np.mean(sasa)), 3) if sasa else '',
            'mean_dist_chromophore_z':
                round(float(np.mean(chromophore)), 3) if chromophore else '',
            'mutations': ' '.join(
                f'{cgre[i]}{i}{b}' + (f'({ddg_table[(i, b)]:+.1f})'
                                      if (i, b) in ddg_table else '(no ddG)')
                for i, b in defining)})
    return rows


def defining_overlap(landscapes, names):
    """How much of their defining mutation sets the peaks share with each other."""
    sets = defining_sets(landscapes, names)
    rows = []
    for a in names:
        for b in names:
            if not sets[a] or not sets[b]:
                continue
            positions_a = {p for p, _ in sets[a]}
            positions_b = {p for p, _ in sets[b]}
            rows.append({
                'peak_a': a, 'peak_b': b,
                'n_a': len(sets[a]), 'n_b': len(sets[b]),
                'shared_mutations': len(sets[a] & sets[b]),
                'shared_positions': len(positions_a & positions_b),
                'a_subset_of_b': int(sets[a] < sets[b])})
    return rows


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    landscapes = load_all()
    length = len(landscapes['cgreGFP'].wt_sequence)
    names = list(MAIN)
    every = names + [n for n in mini_names(landscapes) if n not in names]

    print('plate calibration')
    controls = read_controls()
    gains, scatter = plate_gains(controls), gain_spread(controls)
    shared = sorted(set.intersection(*(set(v) for v in controls.values())))
    write('plate_calibration.csv', [
        {'plate': plate, 'reference_plate': REFERENCE_PLATE,
         'n_shared_controls': len(shared),
         'log10_gain': round(gains[plate], 4),
         'linear_gain': round(10 ** gains[plate], 3),
         'log10_gain_sd_over_controls': round(scatter[plate], 4),
         'cgreGFP_wt_control_raw': round(controls[plate]['cgre_wt'], 1),
         'table': PLATE_FILES[plate]}
        for plate in PLATE_FILES])

    print('per-landscape properties')
    local_subs = {n: G.substitution_sets(landscapes[n], 'local')[0] for n in every}
    global_subs = {n: G.substitution_sets(landscapes[n], 'global')[0] for n in every}
    rows, profiles, epistasis_rows, gamma_rows = [], [], [], []
    for name in every:
        landscape = landscapes[name]
        y = S.fitness(landscape)
        loads = S.load(landscape)
        floor = float(np.array([r.log_raw for r in landscape.records]).min())
        profile = S.peak_profile(landscape)
        for row in profile:
            profiles.append({'landscape': name, **row})
        epi = S.epistasis(landscape)
        for row in epi.get('by_load', []):
            epistasis_rows.append({'landscape': name, **row})
        gamma = S.gamma_decay(landscape)
        for row in gamma:
            gamma_rows.append({'landscape': name, **row})
        rough = S.roughness_to_slope(landscape)
        spread = S.fitness_diversity(landscape)
        hill = G.hill_numbers(local_subs[name])
        rarefied, rarefied_sd = G.rarefied_richness(local_subs[name], RAREFY)
        by_genotype, by_genotype_sd = G.rarefied_richness_by_genotype(
            landscape, RAREFY_GENOTYPES)
        at_three = next((r['dark_fraction'] for r in profile
                         if r['n_mutations'] == 3), float('nan'))
        rows.append({
            'landscape': name,
            'plate': landscape.plate or '',
            'n_genotypes': landscape.n,
            'wt_control_raw': round(landscape.wt_control_raw, 1)
                              if landscape.wt_control_raw else '',
            'dynamic_range_dex': round(-(floor - (landscape.records[0].log_raw
                                                  - landscape.records[0].rel_wt)), 3),
            'median_fitness': round(float(np.median(y)), 3),
            'sd_fitness': round(float(y.std(ddof=1)), 3),
            'dark_fraction': round(float((y <= S.DARK).mean()), 4),
            'near_floor_fraction': round(float((y <= y.min() + 0.2).mean()), 4),
            'informative_fraction': round(float(((y > S.DARK) & (y < -0.1)).mean()), 4),
            'fitness_iqr': round(spread['fitness_iqr'], 3),
            'fitness_levels_occupied': spread['fitness_levels_occupied'],
            'fitness_hill_q1': round(spread['fitness_hill_q1'], 2),
            'median_n_mutations': int(np.median(loads)),
            'max_n_mutations': int(loads.max()),
            'fragility_n50': round(S.fragility_index(profile), 3),
            'dark_fraction_at_3_mutations': round(at_three, 4),
            'n_substitutions_local': len(local_subs[name]),
            'n_substitutions_global': len(global_subs[name]),
            'n_positions_local': len({p for p, _ in local_subs[name]}),
            'chao1_local': round(G.chao1(local_subs[name]), 1),
            'hill_q1': round(hill['q1'], 1),
            'hill_q2': round(hill['q2'], 1),
            'evenness': round(hill['evenness'], 4),
            f'rarefied_richness_at_{RAREFY}':
                round(rarefied, 1) if rarefied == rarefied else '',
            f'rarefied_richness_sd': round(rarefied_sd, 1)
                if rarefied_sd == rarefied_sd else '',
            f'rarefied_richness_{RAREFY_GENOTYPES}_genotypes':
                round(by_genotype, 1) if by_genotype == by_genotype else '',
            'rarefied_richness_genotypes_sd':
                round(by_genotype_sd, 1) if by_genotype_sd == by_genotype_sd else '',
            'mean_substitutions_per_genotype':
                round(float(np.mean([r.n_local for r in landscape.records])), 3),
            'additive_cv_r2': round(rough['additive_cv_r2'], 4),
            'additive_cv_spearman': round(rough['additive_cv_spearman'], 4),
            'roughness': round(rough['roughness'], 4),
            'slope': round(rough['slope'], 4),
            'roughness_to_slope': round(rough['ratio'], 3),
            'n_singles_measured': epi.get('n_singles_measured', 0),
            'n_epistasis_testable': epi.get('n', 0),
            'mean_epistasis': round(epi.get('mean_epistasis', float('nan')), 4),
            'sd_epistasis': round(epi.get('sd_epistasis', float('nan')), 4),
            'strong_epistasis_fraction': round(epi.get('strong_fraction', float('nan')), 4),
            'negative_epistasis_fraction': round(epi.get('negative_fraction', float('nan')), 4),
            'gamma_1': round(gamma[0]['gamma'], 4) if gamma else '',
        })
    write('landscape_properties.csv', rows)
    write('peak_profiles.csv', profiles)
    write('epistasis_by_load.csv', epistasis_rows)
    write('gamma_decay.csv', gamma_rows)

    print('rarefaction curves')
    curve = []
    for name in names:
        for sample in (250, 500, 1000, 2000, 3000, 4000, 6000, 8000, 12000, 20000):
            mean, sd = G.rarefied_richness(local_subs[name], sample, repeats=60)
            genotype, genotype_sd = G.rarefied_richness_by_genotype(
                landscapes[name], sample, repeats=40)
            if mean != mean and genotype != genotype:
                continue
            curve.append({'landscape': name, 'sample': sample,
                          'richness_by_observation': round(mean, 2)
                              if mean == mean else '',
                          'sd_by_observation': round(sd, 2) if sd == sd else '',
                          'richness_by_genotype': round(genotype, 2)
                              if genotype == genotype else '',
                          'sd_by_genotype': round(genotype_sd, 2)
                              if genotype_sd == genotype_sd else ''})
    write('rarefaction.csv', curve)

    print('pairwise distances and overlap')
    base, masks, manifest = D.build()
    from scripts.structure_model.extra_features import build_extra
    extra, extra_names = build_extra(include_identity=False)
    tensor = np.concatenate([base['cgreGFP'], extra['cgreGFP']], axis=2)
    descriptor_names = list(manifest['descriptor_names']) + list(extra_names)
    write('defining_mutations.csv',
          structural_load(landscapes, tensor, masks['cgreGFP'], names, descriptor_names))
    write('defining_overlap.csv', defining_overlap(landscapes, names))

    cgre = landscapes['cgreGFP'].wt_sequence
    pairwise = []
    for source in names:
        for target in names:
            pooled = 'Minis' in (source, target)
            wt_distance = '' if pooled else sum(
                1 for a, b in zip(landscapes[source].wt_sequence,
                                  landscapes[target].wt_sequence) if a != b)
            to_wt = G.distance_to_sequence(landscapes[source],
                                           landscapes[target].wt_sequence)
            nearest = (G.nearest_neighbour(landscapes[source], landscapes[target], length)
                       if source != target else np.zeros(1))
            defining = [(i, b) for i, (a, b) in
                        enumerate(zip(cgre, landscapes[target].wt_sequence)) if a != b]
            covered = (sum(1 for m in defining if m in global_subs[source]) / len(defining)
                       if defining else float('nan'))
            pairwise.append({
                'source': source, 'target': target,
                'wt_hamming': wt_distance,
                'expected_cloud_hamming':
                    round(G.expected_cloud_distance(landscapes[source], landscapes[target]), 3),
                'median_source_to_target_wt':
                    '' if target == 'Minis' else float(np.median(to_wt)),
                'min_source_to_target_wt':
                    '' if target == 'Minis' else int(to_wt.min()),
                'median_nearest_neighbour': float(np.median(nearest)),
                'jaccard_local': round(G.jaccard(local_subs[source], local_subs[target]), 4),
                'jaccard_global': round(G.jaccard(global_subs[source], global_subs[target]), 4),
                'coverage_local': round(G.coverage(local_subs[source], local_subs[target]), 4),
                'coverage_global': round(G.coverage(global_subs[source], global_subs[target]), 4),
                'target_defining_covered':
                    round(covered, 4) if covered == covered else '',
                'n_target_defining': len(defining),
                'shared_genotypes': len({r.sequence for r in landscapes[source].records}
                                        & {r.sequence for r in landscapes[target].records}),
            })
    write('pairwise_distances.csv', pairwise)

    print('distance histograms to each target wild type')
    histogram = []
    for target in names:
        for source in names:
            d = G.distance_to_sequence(landscapes[source], landscapes[target].wt_sequence)
            counts = np.bincount(d, minlength=1)
            for value, count in enumerate(counts):
                if count:
                    histogram.append({'target': target, 'source': source,
                                      'distance': value, 'count': int(count)})
    write('distance_histograms.csv', histogram)

    summary = {'rarefaction_sample_observations': RAREFY,
               'rarefaction_sample_genotypes': RAREFY_GENOTYPES,
               'dark_threshold_rel_wt': S.DARK,
               'reference_plate': REFERENCE_PLATE,
               'plate_log10_gains': {k: round(v, 4) for k, v in gains.items()},
               'landscapes': len(every),
               'minis': list(mini_names(landscapes))}
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('  wrote summary.json')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
