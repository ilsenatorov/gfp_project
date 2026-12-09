"""Sequence-only per-mutation descriptors.

Sixteen columns, every one derivable from sequence alone.  No PDB geometry, no
Rosetta ddG, no ProteinMPNN -- this module deliberately does not import
``scripts.structure_model.structure_features`` or ``descriptors.load_ddg``, and
the physical constant tables are duplicated here rather than imported so that
nothing can pull a structure dependency in transitively.

Two choices worth calling out:

* ``ortholog_conserved`` / ``mut_is_ortholog_residue`` are read from the frozen
  alignment's own ``aligned_wildtypes``, not from the unpinned four-protein
  T-Coffee file.  That makes them available for all twenty genes in the peak
  frame, not just the four naturals, and ties them to a hashed artefact.
* The PSSM columns use a **fixed** lookup into the 71-sequence extant-FP
  alignment.  ``scripts/structure_model/extra_features.py:62`` locates proteins
  by exact ungapped string equality, which silently fails for amacGFP (present
  as ``GFPxm``, Hamming 3) and avGFP (present as wild type; our reference is the
  F64L variant), leaving those three columns identically zero for two of the
  four natural proteins.  Here we match by equal length and small Hamming
  distance, fall back to a global pairwise alignment, and expose an explicit
  ``pssm_missing`` indicator so a failure can never masquerade as a zero.
"""

from __future__ import annotations

import numpy as np

from scripts.seqfit.columns import Frame
from scripts.seqfit.common import ALPHABET, EXTANT_FASTA, NATURAL, read_fasta

#: Kyte-Doolittle hydropathy.
HYDROPATHY = {'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5, 'Q': -3.5,
              'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5, 'L': 3.8, 'K': -3.9,
              'M': 1.9, 'F': 2.8, 'P': -1.6, 'S': -0.8, 'T': -0.7, 'W': -0.9,
              'Y': -1.3, 'V': 4.2}

#: Zamyatnin residue volumes, A^3.
VOLUME = {'A': 88.6, 'R': 173.4, 'N': 114.1, 'D': 111.1, 'C': 108.5, 'Q': 143.8,
          'E': 138.4, 'G': 60.1, 'H': 153.2, 'I': 166.7, 'L': 166.7, 'K': 168.6,
          'M': 162.9, 'F': 189.9, 'P': 112.7, 'S': 89.0, 'T': 116.1, 'W': 227.8,
          'Y': 193.6, 'V': 140.0}

CHARGE = {aa: 0.0 for aa in ALPHABET}
CHARGE.update({'D': -1.0, 'E': -1.0, 'K': 1.0, 'R': 1.0, 'H': 0.5})

#: Vihinen residue flexibility.
FLEXIBILITY = {'A': 0.36, 'R': 0.53, 'N': 0.46, 'D': 0.51, 'C': 0.35, 'Q': 0.49,
               'E': 0.50, 'G': 0.54, 'H': 0.32, 'I': 0.46, 'L': 0.37, 'K': 0.47,
               'M': 0.30, 'F': 0.31, 'P': 0.51, 'S': 0.51, 'T': 0.44, 'W': 0.31,
               'Y': 0.42, 'V': 0.39}

AROMATIC = set('FWYH')

DESCRIPTOR_NAMES = (
    # substitution biochemistry
    'blosum62', 'd_hydropathy', 'd_volume', 'd_charge', 'd_flexibility',
    'mut_proline', 'mut_glycine', 'wt_glycine', 'd_aromatic',
    # alignment-derived, from the frozen frame
    'ortholog_conserved', 'mut_is_ortholog_residue',
    # alignment-derived, from the 71-sequence extant-FP MSA
    'pssm_wt', 'pssm_mut', 'pssm_entropy', 'pssm_missing',
    # a constant, so ``w`` absorbs the mutational-load term for free
    'load',
)

#: Columns standardised globally (pooled over genes), never per protein -- a
#: per-protein statistic would let the descriptor encode protein identity.
STANDARDISED = ('blosum62', 'd_hydropathy', 'd_volume', 'd_charge',
                'd_flexibility', 'pssm_wt', 'pssm_mut', 'pssm_entropy')

HAMMING_TOLERANCE = 5


def _extant_profile() -> tuple[np.ndarray, np.ndarray, dict[str, str]]:
    """Position-specific log-odds and entropy over the extant-FP alignment."""
    alignment = read_fasta(EXTANT_FASTA)
    rows = list(alignment.values())
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError('Extant alignment rows are ragged')
    counts = np.zeros((width, 20))
    for row in rows:
        for column, residue in enumerate(row):
            if residue in ALPHABET:
                counts[column, ALPHABET.index(residue)] += 1.0
    background = counts.sum(0) / max(counts.sum(), 1.0)
    background = np.where(background > 0, background, 1e-6)
    frequency = (counts + 0.5) / (counts + 0.5).sum(1, keepdims=True)
    return np.log(frequency / background), -(frequency * np.log(frequency)).sum(1), alignment


def _ungapped_columns(row: str) -> list[int]:
    """Alignment columns of a row's residues, in order."""
    return [column for column, residue in enumerate(row) if residue != '-']


def extant_position_map(reference: str, alignment: dict[str, str]) -> tuple[dict[int, int], str]:
    """Map each reference position to its extant-alignment column.

    Three tiers, most reliable first.  Returns ``({}, '')`` only if even the
    pairwise alignment finds nothing usable, which is then surfaced through
    ``pssm_missing`` rather than silently zeroed.
    """
    candidates = {name: row.replace('-', '') for name, row in alignment.items()}

    for name, ungapped in candidates.items():          # tier 1: exact
        if ungapped == reference:
            return dict(enumerate(_ungapped_columns(alignment[name]))), name

    best = None
    for name, ungapped in candidates.items():          # tier 2: equal length
        if len(ungapped) == len(reference):
            distance = sum(a != b for a, b in zip(reference, ungapped))
            if best is None or distance < best[0]:
                best = (distance, name)
    if best is not None and best[0] <= HAMMING_TOLERANCE:
        name = best[1]
        return dict(enumerate(_ungapped_columns(alignment[name]))), name

    from Bio.Align import PairwiseAligner, substitution_matrices  # tier 3
    aligner = PairwiseAligner(mode='global', open_gap_score=-10.0,
                              extend_gap_score=-0.5)
    aligner.substitution_matrix = substitution_matrices.load('BLOSUM62')
    scored = sorted(((aligner.score(reference, ungapped), name)
                     for name, ungapped in candidates.items()), reverse=True)
    if not scored:
        return {}, ''
    name = scored[0][1]
    columns = _ungapped_columns(alignment[name])
    result = aligner.align(reference, candidates[name])[0]
    mapping: dict[int, int] = {}
    for (start_a, stop_a), (start_b, stop_b) in zip(*result.aligned):
        for offset in range(stop_a - start_a):
            mapping[start_a + offset] = columns[start_b + offset]
    return mapping, name


def build(frame: Frame) -> tuple[dict[str, np.ndarray], dict]:
    """Return ``(tensors, manifest)`` with ``tensors[gene]`` of shape ``(L, 20, 16)``."""
    from Bio.Align import substitution_matrices
    blosum = substitution_matrices.load('BLOSUM62')
    log_odds, entropy, alignment = _extant_profile()
    index = {name: i for i, name in enumerate(DESCRIPTOR_NAMES)}

    genes = [gene for gene in frame.mapping]
    aligned = {gene: frame.mapping[gene] for gene in genes}

    # Wild-type residue carried by each natural protein at each column.
    natural_residue: dict[int, list[str]] = {}
    for gene in NATURAL:
        if gene not in frame.mapping:
            continue
        reference = frame.reference(gene)
        for position, residue in enumerate(reference):
            natural_residue.setdefault(frame.column(gene, position), []).append(residue)

    position_maps: dict[str, tuple[dict[int, int], str]] = {}
    tensors: dict[str, np.ndarray] = {}
    for gene in genes:
        reference = frame.reference(gene)
        position_maps[gene] = extant_position_map(reference, alignment)
        extant, _ = position_maps[gene]
        length = len(reference)
        block = np.zeros((length, 20, len(DESCRIPTOR_NAMES)), dtype=np.float64)
        for position, wt in enumerate(reference):
            column = aligned[gene][position]
            residues = natural_residue.get(column, [])
            conserved = (sum(residue == wt for residue in residues) / len(residues)
                         if residues else 0.0)
            ortholog_set = {residue for residue in residues
                            if residue in ALPHABET and residue != wt}
            extant_column = extant.get(position)
            missing = extant_column is None
            for j, mut in enumerate(ALPHABET):
                block[position, j] = (
                    float(blosum[wt, mut]),
                    HYDROPATHY[mut] - HYDROPATHY[wt],
                    VOLUME[mut] - VOLUME[wt],
                    CHARGE[mut] - CHARGE[wt],
                    FLEXIBILITY[mut] - FLEXIBILITY[wt],
                    float(mut == 'P'), float(mut == 'G'), float(wt == 'G'),
                    float(mut in AROMATIC) - float(wt in AROMATIC),
                    conserved,
                    float(mut in ortholog_set),
                    0.0 if missing else float(log_odds[extant_column, ALPHABET.index(wt)]),
                    0.0 if missing else float(log_odds[extant_column, j]),
                    0.0 if missing else float(entropy[extant_column]),
                    float(missing),
                    1.0,
                )
        tensors[gene] = block

    scaling = _standardise(tensors, frame, index)

    for gene, block in tensors.items():
        if not np.isfinite(block).all():
            raise ValueError(f'{gene}: non-finite descriptors')

    manifest = {
        'descriptor_names': list(DESCRIPTOR_NAMES),
        'standardised': list(STANDARDISED),
        'scaling': scaling,
        'hamming_tolerance': HAMMING_TOLERANCE,
        'extant_rows': len(alignment),
        'extant_match': {gene: name for gene, (_, name) in position_maps.items()},
        'pssm_resolved': {gene: bool(mapping) for gene, (mapping, _) in position_maps.items()},
    }
    return tensors, manifest


def _standardise(tensors: dict[str, np.ndarray], frame: Frame,
                 index: dict[str, int]) -> dict[str, list[float]]:
    """Centre and scale the continuous columns using pooled, cross-gene stats."""
    scaling: dict[str, list[float]] = {}
    pool_genes = [gene for gene in tensors if gene in frame.references]
    for name in STANDARDISED:
        column = index[name]
        pooled = np.concatenate([tensors[gene][:, :, column].ravel() for gene in pool_genes])
        mean, sd = float(pooled.mean()), float(pooled.std() or 1.0)
        scaling[name] = [mean, sd]
        for gene in tensors:
            tensors[gene][:, :, column] = (tensors[gene][:, :, column] - mean) / sd
    return scaling


def gather(tensors: dict[str, np.ndarray], gene: str, mutations) -> np.ndarray:
    """Descriptor rows for a record's substitutions, shape ``(n_mutations, 16)``."""
    block = tensors[gene]
    if not mutations:
        return np.zeros((0, block.shape[2]), dtype=np.float64)
    rows = [block[m.position, ALPHABET.index(m.mut)] for m in mutations]
    return np.asarray(rows, dtype=np.float64)
