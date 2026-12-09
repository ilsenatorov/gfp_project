"""Every cgreGFP-family landscape, in both mutation frames, with plate calibration.

A *landscape* here is one wild-type sequence plus the library of genotypes
measured around it: natural cgreGFP, the four large artificial peaks
(cgre132, cgre1338, cgre4111, cgre9708) and the eleven Minis.

Two mutation frames are kept for every genotype:

``local``
    substitutions against the landscape's own wild type.  This is the frame the
    library was built in, and the only frame in which "fitness versus number of
    mutations" means the same thing for every landscape.
``global``
    substitutions against natural cgreGFP wild type.  This is the frame the
    models work in, because all these genes share the cgreGFP structure and
    coordinate system.

Plate calibration
-----------------
Each of the five collaborator tables carries the same seventeen ``wt_ctrl``
rows: the sixteen peak wild types plus cgreGFP wild type, measured on that
table's own plate.  Those rows show that the raw ``brightness`` column is *not*
comparable between tables -- the cgre4111 plate reads 2.75x brighter than the
cgre132 plate across all seventeen shared controls, with only 6.8 % spread.
The ``2018_gates`` column removes almost all of it.

So this module exposes three scales, and the analysis states which it uses:

``log_raw``
    ``log10(brightness)`` exactly as the frozen experiments use it.
``log_calibrated``
    ``log_raw`` minus the plate's log gain, the gain being the geometric mean
    ratio of that plate's seventeen controls to the reference plate's.
``rel_wt``
    ``log_raw`` minus the log brightness of that landscape's *own* wild-type
    control on the same plate.  Any plate gain cancels exactly, 0 is wild type,
    and this is the scale the published GFP peak-shape figures use.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from scripts.structure_model.frames import ROOT, load_references

UNSCALED = ROOT / 'data/raw/aa/unscaled'
NATURAL_TABLE = ROOT / 'data/processed/aa/baseline_v1/sequences.csv'

#: Collaborator table per plate.  The key is also the plate identifier.
PLATE_FILES = {
    'cgre132': '240228__aadata_cgre132_c075-genotypes__err1__cgreWTgates.csv',
    'cgre1338': '240228B__aadata_cgre1338_c075-genotypes__err1__cgreWTgates.csv',
    'cgre4111': '240228__aadata_cgre4111_c075-genotypes__err1__cgreWTgates.csv',
    'cgre9708': '240228__aadata_cgre9708_c075-genotypes__err1__cgreWTgates.csv',
    'minis': '240228__aadata_cgre12minis_c075-genotypes__err1__cgreWTgates.csv',
}

#: Plate whose scale the calibrated values are expressed on.
REFERENCE_PLATE = 'cgre132'

#: The four large artificial peaks, in the order the project's figures use.
BIG_PEAKS = ('cgre132', 'cgre1338', 'cgre4111', 'cgre9708')

#: The eleven Minis that carry usable measurements, discovered from the table.
MINI_PLATE = 'minis'

#: Landscapes compared head to head in the figures.
MAIN = ('cgreGFP',) + BIG_PEAKS + ('Minis',)


@dataclass
class Record:
    """One amino-acid genotype in one landscape."""

    sequence: str
    log_raw: float
    log_calibrated: float
    rel_wt: float
    local: tuple[tuple[int, str], ...]
    glob: tuple[tuple[int, str], ...]
    weight: float
    rows: int

    @property
    def n_local(self) -> int:
        return len(self.local)

    @property
    def n_global(self) -> int:
        return len(self.glob)


@dataclass
class Landscape:
    """A wild type, its library and the plate it was measured on."""

    name: str
    wt_sequence: str
    plate: str | None
    wt_control_raw: float | None
    records: list[Record] = field(default_factory=list)
    members: tuple[str, ...] = ()

    @property
    def n(self) -> int:
        return len(self.records)


def _parse_token(token: str) -> tuple[str, int, str]:
    token = token.strip()
    return token[0], int(token[1:-1]), token[-1]


def _apply(reference: str, genotype: str) -> str:
    residues = list(reference)
    for token in genotype.split(':'):
        token = token.strip()
        if not token or token == 'wt':
            continue
        wt, position, mut = _parse_token(token)
        if not 0 <= position < len(residues):
            raise ValueError(f'Position {position} outside the reference')
        if residues[position] != wt:
            raise ValueError(f'{token}: reference holds {residues[position]}')
        residues[position] = mut
    return ''.join(residues)


def _diff(a: str, b: str) -> tuple[tuple[int, str], ...]:
    return tuple((i, y) for i, (x, y) in enumerate(zip(a, b)) if x != y)


def read_controls() -> dict[str, dict[str, float]]:
    """``{plate: {gene: raw brightness}}`` from the seventeen ``wt_ctrl`` rows."""
    out: dict[str, dict[str, float]] = {}
    for plate, filename in PLATE_FILES.items():
        values: dict[str, float] = {}
        for row in csv.DictReader((UNSCALED / filename).open()):
            label = row['aa_genotype'].strip()
            if not label.startswith('wt_ctrl'):
                continue
            gene = label[len('wt_ctrl_'):]
            if gene in values:
                raise ValueError(f'{plate}: duplicate control {gene}')
            values[gene] = float(row['brightness'])
        if len(values) != 17:
            raise ValueError(f'{plate}: expected 17 controls, found {len(values)}')
        out[plate] = values
    return out


def plate_gains(controls: dict[str, dict[str, float]]) -> dict[str, float]:
    """Log10 gain of each plate relative to :data:`REFERENCE_PLATE`.

    The gain is the geometric mean, over the seventeen shared controls, of this
    plate's reading divided by the reference plate's.  Reported alongside the
    spread, because the claim that a single scalar describes the difference
    only holds while that spread stays small.
    """
    reference = controls[REFERENCE_PLATE]
    shared = sorted(set.intersection(*(set(v) for v in controls.values())))
    gains = {}
    for plate, values in controls.items():
        ratios = [math.log10(values[g] / reference[g]) for g in shared]
        gains[plate] = sum(ratios) / len(ratios)
    return gains


def gain_spread(controls: dict[str, dict[str, float]]) -> dict[str, float]:
    """Per-plate standard deviation of the seventeen log-ratios, in dex."""
    reference = controls[REFERENCE_PLATE]
    shared = sorted(set.intersection(*(set(v) for v in controls.values())))
    out = {}
    for plate, values in controls.items():
        ratios = [math.log10(values[g] / reference[g]) for g in shared]
        mean = sum(ratios) / len(ratios)
        if len(ratios) < 2:
            out[plate] = 0.0
            continue
        out[plate] = math.sqrt(sum((r - mean) ** 2 for r in ratios) / (len(ratios) - 1))
    return out


def _collapse(rows: list[tuple[str, float, float]]) -> dict[str, tuple[float, int]]:
    """Weighted mean brightness per sequence, collapsed before any log."""
    bucket: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0])
    for sequence, brightness, weight in rows:
        slot = bucket[sequence]
        slot[0] += weight * brightness
        slot[1] += weight
        slot[2] += 1
    return {s: (num / den, int(n)) for s, (num, den, n) in bucket.items()}


def load_plate(plate: str, references: dict[str, str]) -> dict[str, list[tuple[str, float, float, str]]]:
    """``{gene: [(sequence, brightness, weight, genotype)]}`` for one plate."""
    out: dict[str, list[tuple[str, float, float, str]]] = defaultdict(list)
    for row in csv.DictReader((UNSCALED / PLATE_FILES[plate]).open()):
        gene = row['gene'].strip()
        genotype = row['aa_genotype'].strip()
        if gene.startswith('wt_ctrl') or genotype.startswith('wt_ctrl'):
            continue
        if gene not in references:
            raise KeyError(f'{plate}: unknown gene {gene!r}')
        brightness = float(row['brightness'])
        if brightness <= 0:
            continue
        weight = float(row['pseudocell_count'] or 0.0) or 1.0
        out[gene].append((_apply(references[gene], genotype), brightness, weight, genotype))
    return out


def load_all() -> dict[str, Landscape]:
    """Every landscape: natural cgreGFP, the four peaks, each Mini, and Minis pooled."""
    references = load_references()
    cgre = references['cgreGFP']
    controls = read_controls()
    gains = plate_gains(controls)

    landscapes: dict[str, Landscape] = {}

    for plate in PLATE_FILES:
        by_gene = load_plate(plate, references)
        gain = gains[plate]
        for gene, rows in by_gene.items():
            wt_control = controls[plate].get(gene)
            if wt_control is None:
                raise KeyError(f'{plate}: no wild-type control for {gene}')
            anchor = math.log10(wt_control)
            wt = references[gene]
            records = []
            for sequence, (mean, n_rows) in _collapse(
                    [(s, b, w) for s, b, w, _ in rows]).items():
                log_raw = math.log10(mean)
                records.append(Record(sequence=sequence, log_raw=log_raw,
                                      log_calibrated=log_raw - gain,
                                      rel_wt=log_raw - anchor,
                                      local=_diff(wt, sequence),
                                      glob=_diff(cgre, sequence),
                                      weight=1.0, rows=n_rows))
            name = gene
            landscapes[name] = Landscape(name=name, wt_sequence=wt, plate=plate,
                                         wt_control_raw=wt_control, records=records)

    # Pooled Minis, kept because the project's figures use it as one column.
    minis = sorted(k for k in landscapes if landscapes[k].plate == MINI_PLATE)
    pooled: list[Record] = []
    for name in minis:
        pooled.extend(landscapes[name].records)
    landscapes['Minis'] = Landscape(name='Minis', wt_sequence=cgre, plate=MINI_PLATE,
                                    wt_control_raw=controls[MINI_PLATE]['cgre_wt'],
                                    records=pooled, members=tuple(minis))

    # Natural cgreGFP, from the frozen model-ready table.  Different experiment,
    # so it carries no plate and no calibration; rel_wt uses its own wild type.
    natural = []
    for row in csv.DictReader(NATURAL_TABLE.open()):
        if row['gene'] != 'cgreGFP':
            continue
        natural.append((row['sequence'], float(row['target_log10']), row['split']))
    wt_rows = [t for s, t, _ in natural if s == cgre]
    if len(wt_rows) != 1:
        raise ValueError(f'cgreGFP wild type appears {len(wt_rows)} times in the natural table')
    anchor = wt_rows[0]
    records = [Record(sequence=s, log_raw=t, log_calibrated=t, rel_wt=t - anchor,
                      local=_diff(cgre, s), glob=_diff(cgre, s), weight=1.0, rows=1)
               for s, t, _ in natural]
    landscapes['cgreGFP'] = Landscape(name='cgreGFP', wt_sequence=cgre, plate=None,
                                      wt_control_raw=None, records=records)
    return landscapes


def mini_names(landscapes: dict[str, Landscape]) -> tuple[str, ...]:
    """The individual Minis, largest library first."""
    names = [k for k, v in landscapes.items()
             if v.plate == MINI_PLATE and k != 'Minis']
    return tuple(sorted(names, key=lambda k: -landscapes[k].n))
