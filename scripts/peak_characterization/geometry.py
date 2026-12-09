"""Distances between landscapes that go beyond "how far apart are the wild types".

The project has so far measured the separation of two peaks by one number: the
Hamming distance between their wild-type sequences.  That number says nothing
about where the measured genotypes actually sit, how much of each other's
mutation space the two libraries sampled, or how far apart they are along the
axes a model cares about.  This module computes the alternatives.

All Hamming distances are exact.  For clouds of genotypes they are computed
from the *global* mutation sets (substitutions against natural cgreGFP wild
type) with the identity

    H(a, b) = |S_a| + |S_b| - |P_a and P_b| - |S_a and S_b|

where ``S`` is the set of ``(position, residue)`` substitutions and ``P`` the
set of substituted positions.  Both intersections are sparse matrix products,
so a 24,516 x 8,934 all-pairs block costs a second rather than an hour.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
from scipy import sparse

from scripts.peak_characterization.landscapes import Landscape

ALPHABET = 'ACDEFGHIKLMNPQRSTVWY'


def _indices(landscape: Landscape, length: int):
    """Sparse substitution and position incidence matrices for one landscape."""
    sub_rows, sub_cols, pos_rows, pos_cols = [], [], [], []
    for i, record in enumerate(landscape.records):
        for position, residue in record.glob:
            sub_rows.append(i)
            sub_cols.append(position * len(ALPHABET) + ALPHABET.index(residue))
            pos_rows.append(i)
            pos_cols.append(position)
    n = len(landscape.records)
    subs = sparse.csr_matrix((np.ones(len(sub_rows), np.float32), (sub_rows, sub_cols)),
                             shape=(n, length * len(ALPHABET)))
    positions = sparse.csr_matrix((np.ones(len(pos_rows), np.float32), (pos_rows, pos_cols)),
                                  shape=(n, length))
    counts = np.array([len(r.glob) for r in landscape.records], np.float32)
    return subs, positions, counts


def cloud_distance_matrix(a: Landscape, b: Landscape, length: int,
                          block: int = 2048) -> np.ndarray:
    """Exact all-pairs Hamming distance between two landscapes' genotypes."""
    sa, pa, na = _indices(a, length)
    sb, pb, nb = _indices(b, length)
    out = np.empty((len(na), len(nb)), np.int16)
    for start in range(0, len(na), block):
        stop = min(start + block, len(na))
        shared_sub = np.asarray((sa[start:stop] @ sb.T).todense())
        shared_pos = np.asarray((pa[start:stop] @ pb.T).todense())
        out[start:stop] = (na[start:stop, None] + nb[None, :]
                           - shared_pos - shared_sub).astype(np.int16)
    return out


def distance_to_sequence(landscape: Landscape, sequence: str) -> np.ndarray:
    """Hamming distance from every genotype of ``landscape`` to one sequence."""
    return np.array([sum(1 for x, y in zip(record.sequence, sequence) if x != y)
                     for record in landscape.records], np.int16)


def expected_cloud_distance(a: Landscape, b: Landscape) -> float:
    """E[H(x, y)] for independent draws, computed exactly from site frequencies.

    Cheap enough to run on every pair, and it needs no all-pairs matrix.
    """
    length = len(a.wt_sequence)
    total = 0.0
    for position in range(length):
        fa = Counter(r.sequence[position] for r in a.records)
        fb = Counter(r.sequence[position] for r in b.records)
        na, nb = len(a.records), len(b.records)
        same = sum(fa[res] * fb[res] for res in set(fa) & set(fb))
        total += 1.0 - same / (na * nb)
    return total


def nearest_neighbour(a: Landscape, b: Landscape, length: int,
                      block: int = 2048) -> np.ndarray:
    """For every genotype of ``b``, its Hamming distance to the nearest in ``a``."""
    sa, pa, na = _indices(a, length)
    sb, pb, nb = _indices(b, length)
    best = np.full(len(nb), np.iinfo(np.int16).max, np.int16)
    for start in range(0, len(nb), block):
        stop = min(start + block, len(nb))
        shared_sub = np.asarray((sb[start:stop] @ sa.T).todense())
        shared_pos = np.asarray((pb[start:stop] @ pa.T).todense())
        d = (nb[start:stop, None] + na[None, :] - shared_pos - shared_sub)
        best[start:stop] = d.min(axis=1).astype(np.int16)
    return best


def substitution_sets(landscape: Landscape, frame: str = 'local'):
    """``(substitutions, positions)`` observed in a landscape's library.

    ``frame='local'`` counts substitutions against the landscape's own wild
    type -- what the library actually explored.  ``frame='global'`` counts them
    against cgreGFP, which additionally includes the peak-defining mutations
    carried by every one of its genotypes.
    """
    subs: Counter = Counter()
    for record in landscape.records:
        for position, residue in (record.local if frame == 'local' else record.glob):
            subs[(position, residue)] += 1
    positions = Counter()
    for (position, _), count in subs.items():
        positions[position] += count
    return subs, positions


def jaccard(left: Counter, right: Counter) -> float:
    """Jaccard index of two observed sets, ignoring their multiplicities."""
    a, b = set(left), set(right)
    return len(a & b) / len(a | b) if a | b else float('nan')


def coverage(source: Counter, target: Counter) -> float:
    """Fraction of the target's substitution *observations* seen in the source.

    Weighted by how often each substitution occurs in the target, so it answers
    the question a position-indexed model faces: when I predict a target
    genotype, what share of the substitutions it carries did I ever train on?
    """
    total = sum(target.values())
    if not total:
        return float('nan')
    return sum(count for key, count in target.items() if key in source) / total


def rarefied_richness(subs: Counter, sample: int, repeats: int = 200,
                      seed: int = 42) -> tuple[float, float]:
    """Expected number of distinct substitutions in ``sample`` observations.

    Richness grows with sample size, and these libraries differ six-fold in
    size, so comparing raw counts would mostly compare sequencing depth.  This
    is the standard ecological correction: subsample to a common depth.
    """
    keys = np.array(list(subs.keys()), dtype=object)
    weights = np.array(list(subs.values()), float)
    pool = np.repeat(np.arange(len(keys)), weights.astype(int))
    if sample > len(pool):
        return float('nan'), float('nan')
    rng = np.random.default_rng(seed)
    counts = []
    for _ in range(repeats):
        counts.append(len(np.unique(rng.choice(pool, size=sample, replace=False))))
    return float(np.mean(counts)), float(np.std(counts, ddof=1))


def hill_numbers(subs: Counter) -> dict[str, float]:
    """Hill diversity at q = 0, 1, 2 over the substitution frequency spectrum.

    q=0 is richness, q=1 the exponential of Shannon entropy ("effective number
    of equally common substitutions"), q=2 the inverse Simpson index.  Unlike
    raw entropy these are all in units of "number of substitutions", so they
    can be compared directly.
    """
    counts = np.array(list(subs.values()), float)
    p = counts / counts.sum()
    shannon = -float((p * np.log(p)).sum())
    return {'q0': float(len(counts)),
            'q1': float(math.exp(shannon)),
            'q2': float(1.0 / (p ** 2).sum()),
            'shannon': shannon,
            'evenness': shannon / math.log(len(counts)) if len(counts) > 1 else float('nan')}


def chao1(subs: Counter) -> float:
    """Chao1 lower bound on the number of substitutions the library could show.

    Built from how many substitutions were seen exactly once and exactly twice,
    so it estimates how much of its own mutation space each library missed.
    """
    observed = len(subs)
    f1 = sum(1 for c in subs.values() if c == 1)
    f2 = sum(1 for c in subs.values() if c == 2)
    if f2 == 0:
        return observed + f1 * (f1 - 1) / 2.0
    return observed + f1 ** 2 / (2.0 * f2)


def rarefied_richness_by_genotype(landscape: Landscape, sample: int,
                                  repeats: int = 60, seed: int = 42,
                                  frame: str = 'local') -> tuple[float, float]:
    """Distinct substitutions found in ``sample`` randomly chosen genotypes.

    The companion to :func:`rarefied_richness`, which equalises substitution
    *observations* instead.  The two differ because the libraries carry
    different numbers of substitutions per genotype (2.1 to 4.9), so both are
    reported: one asks "same sequencing effort", the other "same amount of
    mutation".
    """
    records = landscape.records
    if sample > len(records):
        return float('nan'), float('nan')
    rng = np.random.default_rng(seed)
    counts = []
    for _ in range(repeats):
        index = rng.choice(len(records), size=sample, replace=False)
        counts.append(len({m for i in index for m in
                           (records[i].local if frame == 'local' else records[i].glob)}))
    return float(np.mean(counts)), float(np.std(counts, ddof=1))
