"""Artificial-peak and natural-cgreGFP records in the cgreGFP mutation frame.

Peak labels come from the unscaled collaborator tables in
``data/raw/aa/unscaled``, using the ``brightness`` column (raw, not log10) as
the project's log-raw-brightness experiments do.  Manually added ``wt_ctrl``
rows are removed, duplicate amino-acid genotypes are collapsed by a
``pseudocell_count``-weighted mean *before* the log10, matching
``scripts/prepare_data.py``.

Every cgre-family variant is re-expressed as a mutation set against **cgreGFP
wild type** by reconstructing its full sequence and diffing, so a peak's
defining 6-48 substitutions and its library's extra substitutions compose
correctly and all landscapes share one structure and one descriptor tensor.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

from scripts.structure_model.frames import ROOT, load_references, parse_genotype

UNSCALED = ROOT / 'data/raw/aa/unscaled'

PEAK_FILES = {
    'cgre132': '240228__aadata_cgre132_c075-genotypes__err1__cgreWTgates.csv',
    'cgre1338': '240228B__aadata_cgre1338_c075-genotypes__err1__cgreWTgates.csv',
    'cgre4111': '240228__aadata_cgre4111_c075-genotypes__err1__cgreWTgates.csv',
    'cgre9708': '240228__aadata_cgre9708_c075-genotypes__err1__cgreWTgates.csv',
    'minis': '240228__aadata_cgre12minis_c075-genotypes__err1__cgreWTgates.csv',
}

#: The four large peaks plus the pooled Minis and natural cgreGFP.
PEAKS = ('cgre132', 'cgre1338', 'cgre4111', 'cgre9708')


def _apply(reference: str, genotype: str) -> str:
    """Apply zero-based substitution tokens to a reference sequence."""
    residues = list(reference)
    for token in genotype.split(':'):
        token = token.strip()
        if not token or token == 'wt':
            continue
        wt, position, mut = parse_genotype(token)
        if not 0 <= position < len(residues):
            raise ValueError(f'Position {position} outside the reference')
        if residues[position] != wt:
            raise ValueError(f'{token}: reference holds {residues[position]}')
        residues[position] = mut
    return ''.join(residues)


def load_peaks() -> dict[str, list[dict]]:
    """Return ``{landscape: [record, ...]}`` for the peaks and the Minis.

    Each record carries ``sequence``, ``mutations`` (against cgreGFP wild type),
    ``target`` (log10 raw brightness) and ``n_source_rows``.
    """
    references = load_references()
    cgre = references['cgreGFP']
    out: dict[str, list[dict]] = {}

    for landscape, filename in PEAK_FILES.items():
        weighted: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0])
        for row in csv.DictReader((UNSCALED / filename).open()):
            gene = row['gene'].strip()
            genotype = row['aa_genotype'].strip()
            if gene.startswith('wt_ctrl') or genotype.startswith('wt_ctrl'):
                continue
            if gene not in references:
                raise KeyError(f'{filename}: unknown gene {gene!r}')
            brightness = float(row['brightness'])
            if brightness <= 0:
                continue
            weight = float(row['pseudocell_count'] or 0.0)
            if weight <= 0:
                weight = 1.0
            sequence = _apply(references[gene], genotype)
            bucket = weighted[sequence]
            bucket[0] += weight * brightness
            bucket[1] += weight
            bucket[2] += 1

        records = []
        for sequence, (numerator, denominator, rows) in weighted.items():
            mean = numerator / denominator
            mutations = [(i, b) for i, (a, b) in enumerate(zip(cgre, sequence)) if a != b]
            records.append({'sequence': sequence, 'mutations': mutations,
                            'target': math.log10(mean), 'n_source_rows': rows,
                            'n_mutations_vs_cgre': len(mutations)})
        name = 'Minis' if landscape == 'minis' else landscape
        out[name] = records
    return out


def load_natural_cgre() -> list[dict]:
    """Natural cgreGFP records from the frozen model-ready table."""
    references = load_references()
    cgre = references['cgreGFP']
    records = []
    path = ROOT / 'data/processed/aa/baseline_v1/sequences.csv'
    for row in csv.DictReader(path.open()):
        if row['gene'] != 'cgreGFP':
            continue
        sequence = row['sequence']
        mutations = [(i, b) for i, (a, b) in enumerate(zip(cgre, sequence)) if a != b]
        records.append({'sequence': sequence, 'mutations': mutations,
                        'target': float(row['target_log10']), 'split': row['split'],
                        'record_id': row['record_id'],
                        'n_mutations_vs_cgre': len(mutations)})
    return records


if __name__ == '__main__':
    import json
    import numpy as np
    peaks = load_peaks()
    natural = load_natural_cgre()
    report = {}
    for name, records in list(peaks.items()) + [('cgreGFP', natural)]:
        t = np.array([r['target'] for r in records])
        n = np.array([r['n_mutations_vs_cgre'] for r in records])
        floor = float((t <= t.min() + 1e-9).mean())
        report[name] = {'records': len(records),
                        'target_min': round(float(t.min()), 4),
                        'target_max': round(float(t.max()), 4),
                        'at_floor_pct': round(100 * floor, 1),
                        'n_mut_vs_cgreGFP': [int(n.min()), int(np.median(n)), int(n.max())]}
    print(json.dumps(report, indent=2))
