"""Protein-agnostic mutation descriptors.

A descriptor depends only on ``(protein, position, wild-type residue, mutant
residue)``, never on an absolute alignment column, so one fitted parameter
vector applies to every ortholog and every artificial peak.  The whole feature
set is therefore a single ``(L, 20, d)`` tensor per protein -- about 1 MB --
and a variant is a gather of a handful of rows.

Two scaling rules matter and are enforced here:

* B-factor is standardised *within* each protein, because its scale is a
  property of the crystal (median 39.2 for ppluGFP2 against 8.1 for avGFP) and
  a raw B-factor descriptor would act as a protein-identity label.
* Geometry (SASA, contact counts, distances) is standardised *globally* with
  constants recorded in the manifest, because those quantities are physically
  comparable between proteins and must stay so.

ESM-2 650M zero-shot log-odds are deliberately absent.  Measured on the 1,169
natural cgreGFP single mutants they reach Spearman -0.014, and the cache was
verified correct against an independent recomputation (maximum difference
0.0000, correct tokenisation), with the wild-type residue recovered as the
masked argmax at only 9.8% of positions.  The feature carries no signal for
this protein family; it is kept available only as an ablation column.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from scripts.structure_model.frames import (INPUTS, NATURAL, load_references,
                                            parse_genotype, structure_gene)
from scripts.structure_model import structure_features as sf

ALPHABET = 'ACDEFGHIKLMNPQRSTVWY'
CACHE = Path('/data/users/akolchina/gfp_project_structure_model/descriptors')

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

#: Descriptor columns, in order.  ``d = len(DESCRIPTOR_NAMES)``.
DESCRIPTOR_NAMES = (
    # --- position-only, from the structure ---
    'rel_sasa', 'n_contacts_8', 'n_contacts_10', 'dist_chromophore',
    'dist_centroid', 'bfactor_z', 'ss_helix', 'ss_strand', 'ss_coil',
    'is_chromophore',
    # --- substitution stability ---
    'ddg', 'ddg_missing',
    # --- substitution biochemistry ---
    'blosum62', 'd_hydropathy', 'd_volume', 'd_charge', 'd_flexibility',
    'mut_proline', 'mut_glycine', 'wt_glycine', 'd_aromatic',
)

#: Feature groups, for the ablation table.
GROUPS = {
    'structure': ('rel_sasa', 'n_contacts_8', 'n_contacts_10', 'dist_chromophore',
                  'dist_centroid', 'bfactor_z', 'ss_helix', 'ss_strand', 'ss_coil',
                  'is_chromophore'),
    'stability': ('ddg', 'ddg_missing'),
    'chemistry': ('blosum62', 'd_hydropathy', 'd_volume', 'd_charge', 'd_flexibility',
                  'mut_proline', 'mut_glycine', 'wt_glycine', 'd_aromatic'),
}

#: Position-only columns are standardised globally; see the module docstring.
GLOBAL_SCALED = ('rel_sasa', 'n_contacts_8', 'n_contacts_10',
                 'dist_chromophore', 'dist_centroid')

DDG_CLIP = (-5.0, 30.0)


def load_ddg() -> tuple[dict[tuple[str, int, str], float], dict]:
    """Rosetta ddG keyed by ``(gene, sequence index, mutant residue)``.

    ``amacV14LGFP`` is a different background and is excluded.  Rows whose
    wild-type residue contradicts the reference are quarantined, as are empty
    predictions.
    """
    references = load_references()
    table: dict[tuple[str, int, str], float] = {}
    quarantined: list[dict] = []
    empty = 0
    for row in csv.DictReader((INPUTS / 'ddG_predictions.csv').open()):
        gene = row['gene']
        if gene not in references or gene not in NATURAL:
            continue
        value = row['ddG_prediction'].strip()
        if not value:
            empty += 1
            continue
        try:
            wt, index, mut = parse_genotype(row['aa_genotype_native'])
        except ValueError:
            quarantined.append(dict(row, reason='unparseable native genotype'))
            continue
        reference = references[gene]
        if not (0 <= index < len(reference) and reference[index] == wt):
            quarantined.append(dict(row, reason='wild-type residue contradicts the reference'))
            continue
        table[(gene, index, mut)] = float(value)
    info = {'entries': len(table), 'empty_predictions': empty,
            'quarantined': [{'gene': r['gene'], 'native': r['aa_genotype_native'],
                             'reason': r['reason']} for r in quarantined]}
    return table, info


def _substitution_block(reference: str) -> np.ndarray:
    """Biochemical descriptors for every ``(position, mutant)`` pair."""
    from Bio.Align import substitution_matrices
    blosum = substitution_matrices.load('BLOSUM62')
    length = len(reference)
    names = ('blosum62', 'd_hydropathy', 'd_volume', 'd_charge', 'd_flexibility',
             'mut_proline', 'mut_glycine', 'wt_glycine', 'd_aromatic')
    block = np.zeros((length, 20, len(names)), dtype=np.float64)
    for position, wt in enumerate(reference):
        for j, mut in enumerate(ALPHABET):
            block[position, j] = (
                float(blosum[wt, mut]),
                HYDROPATHY[mut] - HYDROPATHY[wt],
                VOLUME[mut] - VOLUME[wt],
                CHARGE[mut] - CHARGE[wt],
                FLEXIBILITY[mut] - FLEXIBILITY[wt],
                float(mut == 'P'), float(mut == 'G'), float(wt == 'G'),
                float(mut in AROMATIC) - float(wt in AROMATIC),
            )
    return block


def build(standardise: bool = True) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict]:
    """Build ``(tensors, masks, manifest)`` for the four natural proteins.

    ``tensors[gene]`` has shape ``(L, 20, d)``; ``masks[gene]`` has shape
    ``(L, 20)`` and is False wherever the structure provides no geometry or the
    mutant equals the wild type.
    """
    references = load_references()
    ddg, ddg_info = load_ddg()
    index = {name: i for i, name in enumerate(DESCRIPTOR_NAMES)}

    tensors: dict[str, np.ndarray] = {}
    masks: dict[str, np.ndarray] = {}
    structure_info: dict[str, dict] = {}

    for gene in NATURAL:
        reference = references[gene]
        length = len(reference)
        residue, valid, info = sf.residue_features(gene)
        structure_info[gene] = info

        tensor = np.zeros((length, 20, len(DESCRIPTOR_NAMES)), dtype=np.float64)
        # Position-only columns are broadcast across the 20 mutant residues.
        for name in sf.FEATURE_NAMES:
            tensor[:, :, index[name]] = residue[:, sf.FEATURE_NAMES.index(name)][:, None]
        tensor[:, :, [index[n] for n in
                      ('blosum62', 'd_hydropathy', 'd_volume', 'd_charge',
                       'd_flexibility', 'mut_proline', 'mut_glycine', 'wt_glycine',
                       'd_aromatic')]] = _substitution_block(reference)

        # Stability, with an explicit missingness indicator.
        lo, hi = DDG_CLIP
        for position in range(length):
            for j, mut in enumerate(ALPHABET):
                value = ddg.get((gene, position, mut))
                if value is None:
                    tensor[position, j, index['ddg_missing']] = 1.0
                else:
                    clipped = min(max(value, lo), hi)
                    tensor[position, j, index['ddg']] = np.sign(clipped) * np.log1p(abs(clipped))

        mask = np.repeat(valid[:, None], 20, axis=1)
        for position, wt in enumerate(reference):
            mask[position, ALPHABET.index(wt)] = False
        tensors[gene], masks[gene] = tensor, mask

    scaling: dict[str, list[float]] = {}
    if standardise:
        for name in GLOBAL_SCALED:
            column = index[name]
            pooled = np.concatenate([tensors[g][:, :, column][masks[g]] for g in NATURAL])
            mean, sd = float(pooled.mean()), float(pooled.std() or 1.0)
            scaling[name] = [mean, sd]
            for gene in NATURAL:
                tensors[gene][:, :, column] = (tensors[gene][:, :, column] - mean) / sd
        column = index['ddg']
        pooled = np.concatenate([tensors[g][:, :, column][masks[g]] for g in NATURAL])
        observed = pooled[pooled != 0.0]
        mean, sd = float(observed.mean()), float(observed.std() or 1.0)
        scaling['ddg'] = [mean, sd]
        for gene in NATURAL:
            block = tensors[gene][:, :, column]
            present = block != 0.0
            block[present] = (block[present] - mean) / sd
        for name in ('d_hydropathy', 'd_volume', 'd_charge', 'd_flexibility', 'blosum62'):
            column = index[name]
            pooled = np.concatenate([tensors[g][:, :, column][masks[g]] for g in NATURAL])
            mean, sd = float(pooled.mean()), float(pooled.std() or 1.0)
            scaling[name] = [mean, sd]
            for gene in NATURAL:
                tensors[gene][:, :, column] = (tensors[gene][:, :, column] - mean) / sd

    for gene in NATURAL:
        tensors[gene] = tensors[gene] * masks[gene][:, :, None]
        if not np.isfinite(tensors[gene]).all():
            raise ValueError(f'{gene}: non-finite descriptors')

    manifest = {
        'descriptor_names': list(DESCRIPTOR_NAMES),
        'groups': {k: list(v) for k, v in GROUPS.items()},
        'dimension': len(DESCRIPTOR_NAMES),
        'global_scaling': scaling,
        'ddg_clip': list(DDG_CLIP),
        'ddg': ddg_info,
        'structures': structure_info,
        'shapes': {gene: list(tensors[gene].shape) for gene in NATURAL},
        'mask_true': {gene: int(masks[gene].sum()) for gene in NATURAL},
        'excluded_features': {
            'esm2_650M_zero_shot': 'Spearman -0.014 on 1,169 cgreGFP single mutants; '
                                   'cache verified against an independent recomputation'},
    }
    return tensors, masks, manifest


def descriptors_for(gene: str, tensors, masks):
    """Descriptor tensor and mask for any gene, via its structural reference."""
    reference_gene = structure_gene(gene)
    return tensors[reference_gene], masks[reference_gene]


def save(directory: Path = CACHE) -> dict:
    """Build and cache the descriptor tensors."""
    tensors, masks, manifest = build()
    directory.mkdir(parents=True, exist_ok=True)
    for gene in NATURAL:
        np.savez_compressed(directory / f'{gene}.npz',
                            descriptors=tensors[gene].astype(np.float32),
                            mask=masks[gene])
    (directory / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


if __name__ == '__main__':
    m = save()
    print(json.dumps({k: v for k, v in m.items() if k != 'structures'}, indent=2))
