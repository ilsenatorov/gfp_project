"""Additional protein-agnostic descriptors that need no new GPU work.

Added here rather than in :mod:`descriptors` so the original 21-column set
stays reproducible as its own ablation row.

* ``wcn`` -- weighted contact number, a smooth burial measure that usually
  separates buried from exposed better than a hard-radius count.
* ``pos_mean_ddg`` / ``pos_max_ddg`` -- how destabilising substitution at this
  position is *on average*, i.e. positional constraint, aggregated from the
  Rosetta table over the 19 non-wild-type residues.
* ``ortholog_conserved`` -- the fraction of the four natural GFPs that carry
  this position's wild-type residue in the T-Coffee alignment, and whether the
  mutant residue is the one another ortholog already carries there.  Both use
  sequences only, never fitness labels.
* ``pssm_wt`` / ``pssm_mut`` / ``pssm_entropy`` -- log-odds and entropy from the
  71-sequence extant fluorescent-protein alignment.
* ``wt_*`` / ``mut_*`` -- residue identity one-hots, which let the readout learn
  its own substitution preferences instead of inheriting BLOSUM62's.
"""

from __future__ import annotations

import numpy as np

from scripts.structure_model.frames import (INPUTS, NATURAL, build_frames,
                                            load_references, read_fasta)
from scripts.structure_model.descriptors import ALPHABET, load_ddg
from scripts.structure_model import structure_features as sf

EXTRA_NAMES = ('wcn', 'pos_mean_ddg', 'pos_max_ddg', 'ortholog_conserved',
               'mut_is_ortholog_residue', 'pssm_wt', 'pssm_mut', 'pssm_entropy')
IDENTITY_NAMES = tuple(f'wt_{a}' for a in ALPHABET) + tuple(f'mut_{a}' for a in ALPHABET)

EXTANT = INPUTS / 'alignments/extant_fluorescent_proteins_TCoffee_aligned.fasta'
FOUR = INPUTS / 'alignments/avGFP_amacGFP_cgreGFP_ppluGFP2__protein_sequences_TCoffee_aligned.fasta'
ALIGNED_ROW = {'cgreGFP': 'cgreGFP', 'amacGFP': 'amacGFP', 'avGFP': 'avGFP', 'ppluGFP': 'ppluGFP2'}


def _extant_profile() -> tuple[np.ndarray, np.ndarray, dict[str, str]]:
    """Position-specific log-odds and entropy over the extant-FP alignment."""
    alignment = read_fasta(EXTANT)
    rows = list(alignment.values())
    width = len(rows[0])
    counts = np.zeros((width, 20))
    for row in rows:
        for column, residue in enumerate(row):
            if residue in ALPHABET:
                counts[column, ALPHABET.index(residue)] += 1.0
    background = counts.sum(0) / max(counts.sum(), 1.0)
    background = np.where(background > 0, background, 1e-6)
    pseudo = counts + 0.5
    frequency = pseudo / pseudo.sum(1, keepdims=True)
    log_odds = np.log(frequency / background)
    entropy = -(frequency * np.log(frequency)).sum(1)
    return log_odds, entropy, alignment


def _extant_column_map(alignment: dict[str, str]) -> dict[str, dict[int, int]]:
    """Map each natural protein's sequence index to its extant-alignment column.

    The extant alignment uses its own record names and a 402-column frame, so
    each protein is located by exact ungapped-sequence match where possible.
    """
    references = load_references()
    out: dict[str, dict[int, int]] = {}
    for gene in NATURAL:
        target = references[gene]
        match = None
        for name, row in alignment.items():
            if row.replace('-', '') == target:
                match = row
                break
        if match is None:
            continue
        mapping, index = {}, 0
        for column, residue in enumerate(match):
            if residue != '-':
                mapping[index] = column
                index += 1
        out[gene] = mapping
    return out


def build_extra(include_identity: bool = True):
    """Return ``(tensors, names)`` with the additional descriptor columns."""
    references = load_references()
    frames = build_frames()
    ddg, _ = load_ddg()
    log_odds, entropy, extant = _extant_profile()
    extant_columns = _extant_column_map(extant)
    four = read_fasta(FOUR)

    names = list(EXTRA_NAMES) + (list(IDENTITY_NAMES) if include_identity else [])
    tensors: dict[str, np.ndarray] = {}

    for gene in NATURAL:
        reference = references[gene]
        length = len(reference)
        frame = frames[gene]
        block = np.zeros((length, 20, len(names)))

        # Weighted contact number from the structure's representative atoms.
        _, valid, _ = sf.residue_features(gene)
        structure = sf.parse_structure(gene)
        present = np.flatnonzero(structure.valid)
        coords = structure.representative[present]
        distance = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
        np.fill_diagonal(distance, np.inf)
        wcn_present = (1.0 / np.clip(distance, 1e-6, None) ** 2).sum(1)
        wcn = np.zeros(length)
        wcn[present] = (wcn_present - wcn_present.mean()) / (wcn_present.std() or 1.0)

        for position, wt in enumerate(reference):
            values = [ddg.get((gene, position, m)) for m in ALPHABET if m != wt]
            observed = [v for v in values if v is not None]
            mean_ddg = float(np.mean(observed)) if observed else 0.0
            max_ddg = float(np.max(observed)) if observed else 0.0
            column = frame.column(position)
            residues = [four[row][column] for row in ALIGNED_ROW.values()]
            conserved = sum(1 for r in residues if r == wt) / len(residues)
            ortholog_set = {r for r in residues if r in ALPHABET and r != wt}
            extant_column = extant_columns.get(gene, {}).get(position)
            for j, mut in enumerate(ALPHABET):
                row = [
                    wcn[position],
                    np.sign(mean_ddg) * np.log1p(abs(min(mean_ddg, 30.0))),
                    np.sign(max_ddg) * np.log1p(abs(min(max_ddg, 30.0))),
                    conserved,
                    float(mut in ortholog_set),
                    log_odds[extant_column, ALPHABET.index(wt)] if extant_column is not None else 0.0,
                    log_odds[extant_column, j] if extant_column is not None else 0.0,
                    entropy[extant_column] if extant_column is not None else 0.0,
                ]
                if include_identity:
                    identity = [0.0] * 40
                    identity[ALPHABET.index(wt)] = 1.0
                    identity[20 + j] = 1.0
                    row = row + identity
                block[position, j] = row
        tensors[gene] = block
    return tensors, names


if __name__ == '__main__':
    tensors, names = build_extra()
    print(f'{len(names)} extra columns: {names[:8]} + {len(names)-8} more')
    for gene, block in tensors.items():
        print(f'  {gene:9s} {block.shape}  finite={np.isfinite(block).all()}')
