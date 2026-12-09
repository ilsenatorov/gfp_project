"""C2 -- a local-context model that needs no alignment at all.

Each substitution's severity is scaled by a site factor predicted from the
+/-7-residue window of wild-type sequence around it::

    effect(i) = softplus( a0 + SUM_o a[o, residue(pos_i + o)] ) * (w . z_i)

The window is read from the gene's own wild type, so nothing here refers to an
alignment column, a reference protein or a structure.  That is the point: C2 is
the only arm that would extend unchanged to the sixteen cgre orthologs, the
Minis and the black dots, none of which sit in a four-protein alignment.

Local windows carry real burial and secondary-structure signal -- pre-PLM
predictors reached roughly 70% three-state accuracy from windows this size --
so the arm is in effect asked to learn a structure surrogate from sequence.
"""

from __future__ import annotations

import numpy as np
import torch

from scripts.seqfit.arms import Arm, Bundle, _initial
from scripts.seqfit.columns import Frame
from scripts.seqfit.common import ALPHABET

RADIUS = 7
WIDTH = 2 * RADIUS + 1
PAD = len(ALPHABET)          # index 20: off the end of the chain


def windows(bundle: Bundle, frame: Frame) -> np.ndarray:
    """``(M, 15)`` residue indices of the wild-type context of each substitution."""
    out = np.full((len(bundle.index), WIDTH), PAD, dtype=np.int64)
    cache: dict[str, str] = {}
    for m, (gene, position) in enumerate(zip(bundle.genes, bundle.positions.tolist())):
        reference = cache.setdefault(gene, frame.reference(gene))
        for slot, offset in enumerate(range(-RADIUS, RADIUS + 1)):
            j = position + offset
            if 0 <= j < len(reference) and reference[j] in ALPHABET:
                out[m, slot] = ALPHABET.index(reference[j])
    return out


class LocalContext(Arm):
    """C2 -- context-scaled additive effects."""

    name = 'C2'

    #: ``site`` multiplies ``w . z``, so a zero ``weight`` leaves the window
    #: parameters with exactly zero gradient.  Warm start ``weight`` and give
    #: the window a small perturbation, or the arm never leaves its origin.
    JITTER = 0.01

    def __init__(self, n_features: int, init=None):
        super().__init__()
        weight, bias = _initial(n_features, init)
        self.weight = torch.nn.Parameter(weight)
        self.window = torch.nn.Parameter(
            torch.randn((WIDTH, PAD + 1), dtype=torch.float64) * self.JITTER)
        self.gate = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))
        self.bias = torch.nn.Parameter(bias)

    def decayed_parameters(self):
        return [self.weight, self.window]

    def forward(self, batch: dict) -> torch.Tensor:
        severity = batch['z'] @ self.weight                      # (M,)
        picked = self.window.gather(1, batch['windows'].T).sum(0)  # (M,)
        site = torch.nn.functional.softplus(self.gate + picked)
        pooled = torch.zeros(batch['n_records'], dtype=torch.float64)
        pooled = pooled.index_add(0, batch['index'], site * severity)
        return pooled + self.bias

    @staticmethod
    def batch(bundle: Bundle, frame: Frame) -> dict:
        return dict(
            n_records=bundle.n_records,
            index=torch.as_tensor(bundle.index, dtype=torch.int64),
            z=torch.as_tensor(bundle.z, dtype=torch.float64),
            windows=torch.as_tensor(windows(bundle, frame), dtype=torch.int64))
