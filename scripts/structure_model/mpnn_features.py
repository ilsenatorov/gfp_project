"""Optional ProteinMPNN descriptors, one structure per natural protein.

ProteinMPNN conditional probabilities are a per-``(position, residue)``
structural prior: given the backbone and the rest of the sequence, how
compatible is each residue at this site.  That is exactly the shape the
descriptor model consumes.

This block is **optional** by design.  It is the only descriptor that needs a
neural-network run, so the model is reported both with and without it; see
:func:`scripts.structure_model.mpnn_features.available`.

ProteinMPNN parses only standard residues from the experimental PDBs, so it
skips the fused chromophore and the disordered termini and returns a shorter
sequence.  The mapping back onto the reference is therefore derived by global
alignment of the parsed sequence to the reference, never by a guessed offset.
"""

from __future__ import annotations

import numpy as np

from scripts.structure_model.frames import NATURAL, load_references
from scripts.structure_model.descriptors import ALPHABET

CACHE = __import__('pathlib').Path('/data/users/akolchina/gfp_project_structure_model/mpnn')
MPNN_ALPHABET = 'ACDEFGHIKLMNPQRSTVWYX'

STEMS = {
    'cgreGFP': 'cgreGFP__2hpw',
    'amacGFP': 'amacGFP__7lg4',
    'avGFP': 'avGFP__2wur',
    'ppluGFP': 'ppluGFP2__2g3o_monomer',
}

MPNN_NAMES = ('mpnn_logp_mut', 'mpnn_logp_wt', 'mpnn_delta', 'mpnn_entropy')


def _path(gene: str):
    stem = STEMS[gene]
    return CACHE / stem / 'conditional_probs_only' / f'{stem}.npz'


def available() -> bool:
    """True when every natural protein has a ProteinMPNN run on disk."""
    return all(_path(gene).exists() for gene in NATURAL)


def _map_to_reference(parsed: str, reference: str) -> dict[int, int]:
    """Global alignment of the parsed structure sequence onto the reference.

    Returns ``{parsed index: reference index}`` for aligned, matching columns.
    Mismatched columns (the chromophore, crystal substitutions) are dropped so
    no probability is attributed to the wrong residue.
    """
    from Bio import Align
    aligner = Align.PairwiseAligner()
    aligner.mode = 'global'
    aligner.open_gap_score = -10.0
    aligner.extend_gap_score = -0.5
    aligner.substitution_matrix = Align.substitution_matrices.load('BLOSUM62')
    alignment = aligner.align(reference, parsed)[0]
    mapping: dict[int, int] = {}
    for (ref_start, ref_end), (par_start, par_end) in zip(*alignment.aligned):
        for offset in range(ref_end - ref_start):
            r, p = ref_start + offset, par_start + offset
            if reference[r] == parsed[p]:
                mapping[p] = r
    return mapping


def build(gene: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return ``(features, valid, info)`` for one protein.

    ``features`` is ``(L, 20, 4)``; ``valid`` is ``(L,)``.
    """
    reference = load_references()[gene]
    length = len(reference)
    raw = np.load(_path(gene))
    log_p = raw['log_p']
    if log_p.ndim != 3 or log_p.shape[2] != 21:
        raise ValueError(f'{gene}: unexpected ProteinMPNN shape {log_p.shape}')
    mean = log_p.mean(axis=0)                      # (L_parsed, 21)
    parsed = ''.join(MPNN_ALPHABET[i] for i in raw['S'])
    mapping = _map_to_reference(parsed, reference)

    order = [MPNN_ALPHABET.index(a) for a in ALPHABET]
    features = np.zeros((length, 20, len(MPNN_NAMES)))
    valid = np.zeros(length, dtype=bool)
    for parsed_index, reference_index in mapping.items():
        row = mean[parsed_index, order]
        probability = np.exp(row)
        probability = probability / max(probability.sum(), 1e-9)
        entropy = float(-(probability * np.log(np.clip(probability, 1e-12, None))).sum())
        wt_value = float(row[ALPHABET.index(reference[reference_index])])
        features[reference_index, :, 0] = row
        features[reference_index, :, 1] = wt_value
        features[reference_index, :, 2] = row - wt_value
        features[reference_index, :, 3] = entropy
        valid[reference_index] = True

    info = {'gene': gene, 'source': _path(gene).name, 'parsed_length': len(parsed),
            'mapped': int(valid.sum()), 'length': length,
            'unmapped_indices': np.flatnonzero(~valid).tolist()}
    return features, valid, info


def build_all() -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict]:
    tensors, valids, info = {}, {}, {}
    for gene in NATURAL:
        tensors[gene], valids[gene], info[gene] = build(gene)
    return tensors, valids, info


if __name__ == '__main__':
    import json
    _, _, info = build_all()
    print(json.dumps(info, indent=2))
