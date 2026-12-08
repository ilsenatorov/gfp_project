"""Per-residue structural descriptors from the upstream experimental structures.

One structure per natural protein, chain A only.  Every feature is indexed by
zero-based sequence index into that protein's project reference, which equals
``PDB residue number - 1`` for all four structures (asserted, not assumed).

The chromophore is a single modified residue in every structure (``GYS`` in
cgreGFP/amacGFP/avGFP, ``CR2`` in ppluGFP2) that chemically spans three
sequence positions.  Its atoms are split back onto those three positions by the
``1``/``2``/``3`` suffix convention in the atom names, so the highest-effect
positions in the protein keep real geometry instead of being masked out.

B-factors are standardised *within* each protein.  Raw B-factors differ by a
factor of five between these crystals (median 39.2 for ppluGFP2 against 8.1 for
avGFP), so a raw B-factor descriptor acts as a protein-identity label and
destroys cross-species transfer.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.structure_model.frames import INPUTS, load_references

warnings.simplefilter('ignore')

PDB_FILES = {
    'cgreGFP': 'cgreGFP__2hpw.pdb',
    'amacGFP': 'amacGFP__7lg4.pdb',
    'avGFP': 'avGFP__2wur.pdb',
    'ppluGFP': 'ppluGFP2__2g3o_monomer.pdb',
}

#: Modified chromophore residues and the residues they replace, in order.
CHROMOPHORE = {'GYS': 'SYG', 'CR2': 'GYG'}

#: Atoms of the chromophore's central tyrosine ring.
RING_ATOMS = ('CG2', 'CD1', 'CD2', 'CE1', 'CE2', 'CZ')

#: Crystal-vs-reference differences that are real: the crystallised construct
#: genuinely carries a different side chain at this position.  The geometry is
#: still informative, so it is kept.  Keyed by gene, entries are
#: (sequence index, reference residue, crystal residue).
EXPECTED_SUBSTITUTIONS = {
    'avGFP': {(79, 'Q', 'R'), (166, 'I', 'T')},     # 2WUR carries Q80R and I167T
    'amacGFP': set(),
    'cgreGFP': set(),
    'ppluGFP': set(),
}

#: Positions where the crystal holds an expression-tag residue rather than the
#: reference residue.  No geometry is recorded; the position stays masked.
TAG_POSITIONS = {'amacGFP': {0}, 'avGFP': set(), 'cgreGFP': set(), 'ppluGFP': set()}

#: Tien et al. (2013) theoretical maximum solvent accessibility, A^2.
MAX_ACC = {'A': 129.0, 'R': 274.0, 'N': 195.0, 'D': 193.0, 'C': 167.0,
           'Q': 225.0, 'E': 223.0, 'G': 104.0, 'H': 224.0, 'I': 197.0,
           'L': 201.0, 'K': 236.0, 'M': 224.0, 'F': 240.0, 'P': 159.0,
           'S': 155.0, 'T': 172.0, 'W': 285.0, 'Y': 263.0, 'V': 174.0}

#: Descriptor columns produced here, in order.
FEATURE_NAMES = ('rel_sasa', 'n_contacts_8', 'n_contacts_10', 'dist_chromophore',
                 'dist_centroid', 'bfactor_z', 'ss_helix', 'ss_strand', 'ss_coil',
                 'is_chromophore')


def _sub_position(atom_name: str) -> int:
    """Which of the chromophore's three sequence positions an atom belongs to."""
    if atom_name in RING_ATOMS or atom_name in ('CB2', 'OH'):
        return 1
    for suffix, offset in (('1', 0), ('2', 1), ('3', 2)):
        if atom_name.endswith(suffix):
            return offset
    return 1


@dataclass
class Structure:
    """Per-residue geometry for one protein, indexed by sequence index."""

    gene: str
    source: str
    length: int
    valid: np.ndarray            # (L,) bool  — geometry available
    is_chromophore: np.ndarray   # (L,) bool
    representative: np.ndarray   # (L, 3) float — CB (or CA) coordinate
    atoms: list                  # per index: (n_atoms, 3) array
    bfactor: np.ndarray          # (L,) float — raw mean B-factor
    sasa: np.ndarray             # (L,) float — absolute, A^2


def parse_structure(gene: str) -> Structure:
    """Parse one upstream PDB into per-sequence-index geometry."""
    from Bio.PDB import PDBParser
    from Bio.PDB.SASA import ShrakeRupley
    from Bio.PDB.Polypeptide import is_aa
    from Bio.Data.IUPACData import protein_letters_3to1

    three_to_one = {k.upper(): v for k, v in protein_letters_3to1.items()}
    reference = load_references()[gene]
    path = INPUTS / 'PDB_structures' / PDB_FILES[gene]
    chain = PDBParser(QUIET=True).get_structure(gene, path)[0]['A']

    # Keep only the polymer: standard amino acids plus the chromophore.
    keep = []
    for residue in chain:
        name = residue.get_resname().strip()
        if name in CHROMOPHORE or is_aa(residue, standard=True):
            keep.append(residue)
    for residue in list(chain):
        if residue not in keep:
            chain.detach_child(residue.id)

    ShrakeRupley().compute(chain, level='A')

    length = len(reference)
    valid = np.zeros(length, dtype=bool)
    chromo = np.zeros(length, dtype=bool)
    representative = np.full((length, 3), np.nan, dtype=np.float64)
    atoms: list = [None] * length
    bfactor = np.full(length, np.nan)
    sasa = np.full(length, np.nan)
    ring: list = []
    problems: list = []

    chromophore_start = None
    for residue in keep:
        name = residue.get_resname().strip()
        number = residue.id[1]
        if name in CHROMOPHORE:
            letters = CHROMOPHORE[name]
            groups: dict[int, list] = {0: [], 1: [], 2: []}
            for atom in residue:
                groups[_sub_position(atom.get_name().strip())].append(atom)
            ring += [a.coord for a in residue if a.get_name().strip() in RING_ATOMS]
            # The PDB numbers the fused chromophore at its first residue in some
            # structures and at its central tyrosine in others, so locate it by
            # matching the triad against the reference instead of assuming.
            candidates = [start for start in range(number - 3, number + 1)
                          if 0 <= start and start + 3 <= length
                          and reference[start:start + 3] == letters]
            if len(candidates) != 1:
                raise ValueError(f'{gene}: chromophore {name}{number} matches the reference '
                                 f'at {candidates} start positions, expected exactly one')
            start = candidates[0]
            chromophore_start = start
        else:
            letters = three_to_one[name]
            groups = {0: list(residue)}
            start = number - 1

        for offset, letter in enumerate(letters):
            index = start + offset
            if index in TAG_POSITIONS[gene]:
                continue
            if not 0 <= index < length:
                continue
            if reference[index] != letter:
                record = (index, reference[index], letter)
                problems.append(record)
                if record not in EXPECTED_SUBSTITUTIONS[gene]:
                    continue
                # A genuine crystal substitution: the backbone and environment
                # are still this protein's, so the geometry is kept and flagged.
            group = groups.get(offset)
            if not group:
                group = list(residue)
            coords = np.array([a.coord for a in group], dtype=np.float64)
            if not len(coords):
                continue
            valid[index] = True
            chromo[index] = name in CHROMOPHORE
            atoms[index] = coords
            named = {a.get_name().strip(): a for a in group}
            anchor = named.get('CB')
            if anchor is None:
                anchor = named.get('CA')
            representative[index] = anchor.coord if anchor is not None else coords.mean(0)
            bfactor[index] = float(np.mean([a.get_bfactor() for a in group]))
            sasa[index] = float(np.sum([a.sasa for a in group]))

    unexpected = {p for p in problems} - EXPECTED_SUBSTITUTIONS[gene]
    if unexpected:
        raise ValueError(f'{gene}: unexpected crystal/reference differences {sorted(unexpected)}')
    if not ring:
        raise ValueError(f'{gene}: no chromophore ring atoms found in {path.name}')

    structure = Structure(gene=gene, source=path.name, length=length, valid=valid,
                          is_chromophore=chromo, representative=representative,
                          atoms=atoms, bfactor=bfactor, sasa=sasa)
    structure.ring_centroid = np.mean(np.array(ring, dtype=np.float64), axis=0)  # type: ignore[attr-defined]
    structure.expected_substitutions = sorted(set(problems))                      # type: ignore[attr-defined]
    structure.chromophore_start = chromophore_start                               # type: ignore[attr-defined]
    return structure


def _secondary_structure(representative: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Three-state secondary structure from CA/CB trace geometry (P-SEA style).

    DSSP is unavailable in this environment, so the assignment uses the
    i -> i+3 and i -> i+4 trace distances, which separate helix from strand
    robustly without needing backbone N and C atoms.
    """
    length = len(valid)
    out = np.zeros((length, 3), dtype=np.float64)
    for i in range(length):
        if not valid[i]:
            continue
        d3 = d4 = np.nan
        if i + 3 < length and valid[i + 3]:
            d3 = float(np.linalg.norm(representative[i] - representative[i + 3]))
        if i + 4 < length and valid[i + 4]:
            d4 = float(np.linalg.norm(representative[i] - representative[i + 4]))
        helix = np.isfinite(d3) and 4.6 <= d3 <= 6.6 and (not np.isfinite(d4) or 5.2 <= d4 <= 7.8)
        strand = np.isfinite(d3) and d3 >= 9.2 and (not np.isfinite(d4) or d4 >= 11.8)
        if helix:
            out[i, 0] = 1.0        # helix
        elif strand:
            out[i, 1] = 1.0        # strand
        else:
            out[i, 2] = 1.0        # coil
    return out


def residue_features(gene: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return ``(features, valid, info)`` for one protein.

    ``features`` is ``(L, len(FEATURE_NAMES))``; rows where ``valid`` is False
    are zero and must be consumed together with the mask.
    """
    reference = load_references()[gene]
    s = parse_structure(gene)
    length = s.length
    features = np.zeros((length, len(FEATURE_NAMES)), dtype=np.float64)

    present = np.flatnonzero(s.valid)
    coords = s.representative[present]
    distances = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    np.fill_diagonal(distances, np.inf)
    contacts8 = (distances <= 8.0).sum(1)
    contacts10 = (distances <= 10.0).sum(1)
    centroid = coords.mean(0)

    rel = np.array([s.sasa[i] / MAX_ACC[reference[i]] for i in present])
    bf = s.bfactor[present]
    bf_z = (bf - np.median(bf)) / (bf.std() or 1.0)
    chromo_distance = np.linalg.norm(coords - s.ring_centroid, axis=1)  # type: ignore[attr-defined]
    centroid_distance = np.linalg.norm(coords - centroid, axis=1)
    ss = _secondary_structure(s.representative, s.valid)[present]

    stack = np.column_stack([rel, contacts8, contacts10, chromo_distance,
                             centroid_distance, bf_z, ss,
                             s.is_chromophore[present].astype(float)])
    features[present] = stack

    info = {
        'gene': gene,
        'source': s.source,
        'length': length,
        'covered': int(s.valid.sum()),
        'missing_indices': np.flatnonzero(~s.valid).tolist(),
        'chromophore_indices': np.flatnonzero(s.is_chromophore).tolist(),
        'expected_substitutions': [[int(i), a, b] for i, a, b in s.expected_substitutions],  # type: ignore[attr-defined]
        'raw_bfactor_median': float(np.median(bf)),
        'rel_sasa_range': [float(rel.min()), float(rel.max())],
        'secondary_structure_counts': {
            'helix': int(ss[:, 0].sum()), 'strand': int(ss[:, 1].sum()), 'coil': int(ss[:, 2].sum())},
        'feature_names': list(FEATURE_NAMES),
    }
    return features, s.valid, info


def audit() -> dict:
    """Build features for all four proteins and report the diagnostics."""
    report = {}
    for gene in PDB_FILES:
        features, valid, info = residue_features(gene)
        if not np.isfinite(features).all():
            raise ValueError(f'{gene}: non-finite structural features')
        lo, hi = info['rel_sasa_range']
        if not (0.0 <= lo and hi <= 1.5):
            raise ValueError(f'{gene}: relative SASA outside [0, 1.5]: {lo:.3f}..{hi:.3f}')
        report[gene] = info
    reference = load_references()['cgreGFP']
    triad = ''.join(reference[i] for i in report['cgreGFP']['chromophore_indices'])
    if triad != 'SYG':
        raise ValueError(f'cgreGFP chromophore triad is {triad!r}, expected SYG')
    report['cgreGFP_chromophore_triad'] = triad
    return report


if __name__ == '__main__':
    print(json.dumps(audit(), indent=2))
