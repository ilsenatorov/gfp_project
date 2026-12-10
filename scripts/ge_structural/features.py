"""Chemistry and structure descriptors for mutation tokens (numpy only).

A token is (wild-type aa, alignment column, mutant aa). It is described by 46 numbers: one-hot wild-type
and mutant residue, hydropathy change, volume change, BLOSUM62, distance to the chromophore, contact
count and relative column. The last six are z-scored. Structure comes from the per-protein minimal
heavy-atom residue distance matrices in data/protein_structure/residue_distance_matrices/.
"""
import csv
from pathlib import Path

import numpy as np
from Bio.Align import substitution_matrices

ROOT = Path(__file__).resolve().parents[2]
MATRICES = ROOT / 'data/protein_structure/residue_distance_matrices'
FILE = dict(cgreGFP='cgreGFP', amacGFP='amacGFP', ppluGFP='ppluGFP2', avGFP='avGFP')
AAS = 'ACDEFGHIKLMNPQRSTVWY'
CONTACT = 4.5  # Angstrom
KD = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4, H=-3.2, I=4.5, L=3.8, K=-3.9, M=1.9, F=2.8,
          P=-1.6, S=-0.8, T=-0.7, W=-0.9, Y=-1.3, V=4.2)  # Kyte-Doolittle hydropathy
VOL = dict(A=88.6, R=173.4, N=114.1, D=111.1, C=108.5, Q=143.8, E=138.4, G=60.1, H=153.2, I=166.7, L=166.7, K=168.6,
           M=162.9, F=189.9, P=112.7, S=89.0, T=116.1, W=227.8, Y=193.6, V=140.0)  # Zamyatnin volumes, A^3
BLOSUM62 = substitution_matrices.load('BLOSUM62')
_cache = {}


def structure(gene):
    """(chromophore distance, contact count) per residue index of one protein.

    The matrix is labelled by residue index; the chromophore is a single row labelled with its first
    residue, and the next two indices are absent from the crystal, so its row is copied onto them.
    Residues missing from the crystal stay NaN."""
    if gene in _cache: return _cache[gene]
    with (MATRICES / f'{FILE[gene]}__minimal_distances_between_aa.csv').open() as stream:
        rows = list(csv.reader(stream))
    labels = np.array([int(x) for x in rows[0][1:]])
    assert [int(r[0]) for r in rows[1:]] == labels.tolist(), f'{gene}: row and column labels differ'
    values = np.array([[float(v) if v else np.nan for v in r[1:]] for r in rows[1:]])
    gaps = [i for i in range(labels.min(), labels.max()) if i not in set(labels)]
    chromophore = gaps[0] - 1
    assert gaps[:2] == [chromophore + 1, chromophore + 2], (gene, gaps)
    size = labels.max() + 40
    matrix = np.full((size, size), np.nan); matrix[np.ix_(labels, labels)] = values
    for k in (chromophore + 1, chromophore + 2): matrix[k, :] = matrix[chromophore, :]; matrix[:, k] = matrix[:, chromophore]
    index = np.arange(size)
    contacts = np.where(np.abs(index[:, None] - index[None, :]) <= 1, False, matrix < CONTACT).sum(1)
    _cache[gene] = (matrix[chromophore], contacts)
    return _cache[gene]


def token_features(tokens, owner, columns):
    """46 columns per token. owner[token] = (gene, residue index of the protein that carries it);
    columns = alignment length. Statistics for the z-scoring are taken over `tokens` (labelled or not)."""
    rows = []
    for token in tokens:
        wild, column, mutant = token[0], int(token[1:-1]), token[-1]
        gene, residue = owner[token]
        chromophore, contacts = structure(gene)
        distance = chromophore[residue] if residue < len(chromophore) and np.isfinite(chromophore[residue]) \
            else np.nanmax(chromophore)
        count = contacts[residue] if residue < len(contacts) else 0
        rows.append([float(wild == a) for a in AAS] + [float(mutant == a) for a in AAS] +
                    [KD[mutant] - KD[wild], VOL[mutant] - VOL[wild], float(BLOSUM62[wild, mutant]),
                     distance, float(count), (column % columns) / columns])
    features = np.array(rows, dtype=np.float64)
    features[:, 40:] = (features[:, 40:] - features[:, 40:].mean(0)) / (features[:, 40:].std(0) + 1e-9)
    return features
