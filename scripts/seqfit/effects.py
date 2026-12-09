"""C1 -- hierarchical empirical-Bayes transfer of *measured* mutational effects.

The other arms predict a substitution's effect from features.  This one looks
it up: it takes the effects actually measured in the source protein(s) and
shrinks them along a chain of increasingly specific keys, backing off to a
descriptor prediction where the source data says nothing.

    descriptor ridge  ->  (column)  ->  (column, mut)  ->  (column, wt, mut)

Each level is shrunk toward the level above by its observation count, so a key
seen once barely moves off its parent while a key seen two hundred times is
essentially its own empirical mean.  A column the source never mutated gets
*exactly* the descriptor prediction -- that is asserted in the tests, because
any deviation would mean target information had leaked in.

Per-substitution effects are estimated as the record's mean label deviation,
``d_j = (y_j - mean(y_train)) / n_mutations_j``.  Measured cross-protein
Spearman of this quantity aggregated per column is 0.36-0.55 over the four
natural proteins, and 0.23-0.49 after partialling out every MSA prior we have,
which is why the arm is worth running at all.
"""

from __future__ import annotations

import collections

import numpy as np
import torch

from scripts.seqfit.arms import Arm, Bundle
from scripts.seqfit.link import fit_ridge

KAPPAS = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
ROOT_ALPHA = 1.0


def _per_mutation_deviation(bundle: Bundle, y: np.ndarray) -> np.ndarray:
    """``(y_j - mean(y)) / n_mutations_j`` broadcast to each substitution."""
    centred = y - float(y.mean())
    counts = np.maximum(bundle.n_mutations, 1)
    return (centred / counts)[bundle.index]


class EffectTable:
    """The fitted lookup.  Carries no free parameters of its own."""

    def __init__(self, bundle: Bundle, y: np.ndarray, kappa: float,
                 n_columns: int):
        self.kappa = float(kappa)
        self.n_columns = n_columns
        d = _per_mutation_deviation(bundle, y)

        # Root prior: a descriptor ridge on the same per-substitution target.
        self.root_weight, self.root_bias = fit_ridge(bundle.z, d, ROOT_ALPHA)
        root = bundle.z @ self.root_weight + self.root_bias

        # Level 1: alignment column.
        self.column = {}
        sums = collections.defaultdict(float)
        counts = collections.Counter()
        parents = collections.defaultdict(float)
        for column, value, prior in zip(bundle.columns, d, root):
            sums[column] += value
            counts[column] += 1
            parents[column] += prior
        for column, count in counts.items():
            parent = parents[column] / count
            self.column[int(column)] = (sums[column] + kappa * parent) / (count + kappa)

        # Level 2: (column, mutant residue).
        self.column_mut = {}
        keys = list(zip(bundle.columns.tolist(), bundle.mutants))
        sums, counts = collections.defaultdict(float), collections.Counter()
        for key, value in zip(keys, d):
            sums[key] += value
            counts[key] += 1
        for key, count in counts.items():
            parent = self.column.get(int(key[0]), 0.0)
            self.column_mut[key] = (sums[key] + kappa * parent) / (count + kappa)

        # Level 3: (column, wild type, mutant).
        self.column_wt_mut = {}
        triples = list(zip(bundle.columns.tolist(), bundle.wilds, bundle.mutants))
        sums, counts = collections.defaultdict(float), collections.Counter()
        for key, value in zip(triples, d):
            sums[key] += value
            counts[key] += 1
        for key, count in counts.items():
            parent = self.column_mut.get((key[0], key[2]), self.column.get(int(key[0]), 0.0))
            self.column_wt_mut[key] = (sums[key] + kappa * parent) / (count + kappa)

        self.observed_columns = set(self.column)

    def lookup(self, bundle: Bundle) -> np.ndarray:
        """Per-substitution effect, backing off along the chain."""
        root = bundle.z @ self.root_weight + self.root_bias
        out = np.empty(len(bundle.index))
        wilds, mutants = bundle.wilds, bundle.mutants
        for m, column in enumerate(bundle.columns.tolist()):
            triple = (column, wilds[m], mutants[m])
            if triple in self.column_wt_mut:
                out[m] = self.column_wt_mut[triple]
            elif (column, mutants[m]) in self.column_mut:
                out[m] = self.column_mut[(column, mutants[m])]
            elif column in self.column:
                out[m] = self.column[column]
            else:
                out[m] = root[m]
        return out

    def pooled(self, bundle: Bundle) -> np.ndarray:
        """Summed looked-up effect per record, shape ``(n_records, 1)``."""
        effects = self.lookup(bundle)
        out = np.zeros(bundle.n_records)
        np.add.at(out, bundle.index, effects)
        return out[:, None]

    def n_estimates(self) -> int:
        return len(self.column) + len(self.column_mut) + len(self.column_wt_mut)


def select_kappa(train: Bundle, y_train: np.ndarray,
                 validation: Bundle, y_validation: np.ndarray,
                 n_columns: int) -> tuple[float, list[dict]]:
    """Pick the shrinkage strength on source validation MSE only."""
    history, best = [], None
    for kappa in KAPPAS:
        table = EffectTable(train, y_train, kappa, n_columns)
        x = table.pooled(train)
        weight, bias = fit_ridge(x, y_train, 1e-8)
        prediction = table.pooled(validation) @ weight + bias
        score = float(np.mean((prediction - y_validation) ** 2))
        history.append(dict(kappa=kappa, validation_mse=score))
        if best is None or score < best[0]:
            best = (score, kappa)
    return best[1], history


class LookupEffects(Arm):
    """C1 -- ``phi = b + s * SUM_i table(i)``."""

    name = 'C1'

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones((), dtype=torch.float64))
        self.bias = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))

    def decayed_parameters(self):
        return []

    def forward(self, batch: dict) -> torch.Tensor:
        return self.scale * batch['pooled_effect'] + self.bias
