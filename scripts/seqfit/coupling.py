"""C3 -- the arms that break strict additivity.

Measured before building, on the frozen 261-column frame with cgreGFP as source
and ppluGFP test as target: 23,986 distinct co-mutated column pairs in the
source, 10,673 pairs needed by the target, **78.0%** of them observed at least
once but only **21.8%** observed five times or more.  So pair *support* is good
and pair *precision* is not, and a full ``J(c,a; c',b)`` would need 13.6M
parameters against 18,659 source multi-mutants.  Two arms follow from that.

``C3a`` takes the coupling matrix rank-1, ``J(c,c') = u_c * u_c'``, giving one
interaction-propensity scalar per column.  The pairwise sum then telescopes::

    SUM_{i<j} u_ci u_cj  =  0.5 * [ (SUM_i u_ci)^2 - SUM_i u_ci^2 ]

so the whole quadratic costs one running total per variant and the arm has 261
coupling parameters rather than thousands.  Reading: piling mutations onto
interaction-prone sites is worse than additive.

``C3b`` keeps a free scalar per column pair, restricted to pairs with at least
five source observations and ridge-shrunk.  It can only ever explain the 21.8%
of target pairs that clear the threshold -- that ceiling is reported, not
discovered.

Neither is DCA.  Both are supervised pairwise-interaction models written in the
Potts parameterisation; real Potts is generative over a homologue alignment and
we have 71 homologues.
"""

from __future__ import annotations

import collections
import itertools

import numpy as np
import torch

from scripts.seqfit.arms import Arm, Bundle, _initial

MIN_PAIR_OBSERVATIONS = 5


class RankOneCoupling(Arm):
    """C3a -- additive effects plus a rank-1 pairwise term."""

    name = 'C3a'

    #: The pairwise gradient is ``S * count_c - u_c * count_c``, which is
    #: identically zero when every ``u`` is zero -- a saddle L-BFGS cannot
    #: leave.  ``u`` must therefore start perturbed, or the arm silently
    #: reduces to C0 and reports that couplings do not help.
    JITTER = 0.01

    def __init__(self, n_features: int, n_columns: int, init=None):
        super().__init__()
        weight, bias = _initial(n_features, init)
        self.weight = torch.nn.Parameter(weight)
        self.u = torch.nn.Parameter(
            torch.randn(n_columns, dtype=torch.float64) * self.JITTER)
        self.bias = torch.nn.Parameter(bias)

    def decayed_parameters(self):
        return [self.weight, self.u]

    def forward(self, batch: dict) -> torch.Tensor:
        additive = batch['summed_z'] @ self.weight
        picked = self.u[batch['columns']]
        total = torch.zeros(batch['n_records'], dtype=torch.float64)
        total = total.index_add(0, batch['index'], picked)
        squares = torch.zeros(batch['n_records'], dtype=torch.float64)
        squares = squares.index_add(0, batch['index'], picked ** 2)
        pairwise = 0.5 * (total ** 2 - squares)
        return additive + pairwise + self.bias

    @staticmethod
    def batch(bundle: Bundle) -> dict:
        return dict(
            n_records=bundle.n_records,
            index=torch.as_tensor(bundle.index, dtype=torch.int64),
            columns=torch.as_tensor(bundle.columns, dtype=torch.int64),
            summed_z=torch.as_tensor(bundle.summed_z(), dtype=torch.float64))


def pair_vocabulary(bundle: Bundle,
                    minimum: int = MIN_PAIR_OBSERVATIONS) -> dict[tuple[int, int], int]:
    """Column pairs observed at least ``minimum`` times, mapped to dense ids."""
    counts: collections.Counter = collections.Counter()
    order = collections.defaultdict(list)
    for m, record in enumerate(bundle.index.tolist()):
        order[record].append(int(bundle.columns[m]))
    for columns in order.values():
        for pair in itertools.combinations(sorted(columns), 2):
            counts[pair] += 1
    # Filter *before* enumerating: ids must be dense in [0, len(vocabulary)),
    # because they index a coupling vector of exactly that length.
    kept = sorted(pair for pair, count in counts.items() if count >= minimum)
    return {pair: i for i, pair in enumerate(kept)}


def pair_design(bundle: Bundle, vocabulary: dict[tuple[int, int], int]) -> tuple[np.ndarray, np.ndarray]:
    """COO indices ``(record, pair_id)`` for pairs present in the vocabulary."""
    records, pairs = [], []
    order = collections.defaultdict(list)
    for m, record in enumerate(bundle.index.tolist()):
        order[record].append(int(bundle.columns[m]))
    for record, columns in order.items():
        for pair in itertools.combinations(sorted(columns), 2):
            pid = vocabulary.get(pair)
            if pid is not None:
                records.append(record)
                pairs.append(pid)
    return (np.asarray(records, dtype=np.int64), np.asarray(pairs, dtype=np.int64))


class SparsePairCoupling(Arm):
    """C3b -- additive effects plus one shrunk scalar per observed column pair."""

    name = 'C3b'

    def __init__(self, n_features: int, n_pairs: int, init=None):
        super().__init__()
        weight, bias = _initial(n_features, init)
        self.weight = torch.nn.Parameter(weight)
        # Linear in ``coupling``, so d phi / d J_p = count_p != 0: zero is a
        # legitimate start here, unlike C3a's quadratic.
        self.coupling = torch.nn.Parameter(torch.zeros(max(n_pairs, 1), dtype=torch.float64))
        self.bias = torch.nn.Parameter(bias)
        self.n_pairs = n_pairs

    def decayed_parameters(self):
        return [self.weight, self.coupling]

    def forward(self, batch: dict) -> torch.Tensor:
        additive = batch['summed_z'] @ self.weight
        pairwise = torch.zeros(batch['n_records'], dtype=torch.float64)
        if batch['pair_records'].numel():
            pairwise = pairwise.index_add(
                0, batch['pair_records'], self.coupling[batch['pair_ids']])
        return additive + pairwise + self.bias

    @staticmethod
    def batch(bundle: Bundle, vocabulary: dict[tuple[int, int], int]) -> dict:
        records, pairs = pair_design(bundle, vocabulary)
        return dict(
            n_records=bundle.n_records,
            summed_z=torch.as_tensor(bundle.summed_z(), dtype=torch.float64),
            pair_records=torch.as_tensor(records, dtype=torch.int64),
            pair_ids=torch.as_tensor(pairs, dtype=torch.int64))
