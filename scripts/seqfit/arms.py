"""Arm interface, the per-partition encoding, and C0 (the additive control).

C0 is not a separate re-implementation of the control: every other arm *is* C0
plus one extra term, sharing this module's encoding, descriptors, intercept and
readout.  The structure-model report had to withdraw a claim because its control
was fitted by a different path, so the control here is the degenerate case by
construction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from scripts.seqfit import features as F
from scripts.seqfit.columns import Frame


@dataclass(frozen=True)
class Bundle:
    """A partition flattened over substitutions.

    ``index[m]`` is the record that substitution ``m`` belongs to, so any
    per-mutation quantity is pooled to records with a single ``index_add``.
    Records with no substitutions (a wild type) simply contribute nothing,
    which is the correct additive behaviour.
    """

    n_records: int
    index: np.ndarray          # (M,) int64 record index
    z: np.ndarray              # (M, 16) descriptors
    columns: np.ndarray        # (M,) int64 alignment columns
    positions: np.ndarray      # (M,) int64 position in the gene's own reference
    genes: list[str]           # (M,) gene per substitution
    wilds: list[str]           # (M,) wild-type residue per substitution
    mutants: list[str]         # (M,) mutant residue per substitution
    n_mutations: np.ndarray    # (n_records,) int64

    @property
    def n_features(self) -> int:
        return self.z.shape[1]

    def summed_z(self) -> np.ndarray:
        out = np.zeros((self.n_records, self.n_features))
        np.add.at(out, self.index, self.z)
        return out


def encode(records: list[dict], frame: Frame,
           tensors: dict[str, np.ndarray]) -> Bundle:
    """Flatten records into a :class:`Bundle`."""
    index, rows, columns, positions, genes = [], [], [], [], []
    wilds, mutants = [], []
    counts = np.zeros(len(records), dtype=np.int64)
    for i, record in enumerate(records):
        mutations = frame.extract(record['gene'], record['sequence'])
        counts[i] = len(mutations)
        if not mutations:
            continue
        block = F.gather(tensors, record['gene'], mutations)
        for offset, mutation in enumerate(mutations):
            index.append(i)
            rows.append(block[offset])
            columns.append(mutation.column)
            positions.append(mutation.position)
            genes.append(record['gene'])
            wilds.append(mutation.wt)
            mutants.append(mutation.mut)
    return Bundle(
        n_records=len(records),
        index=np.asarray(index, dtype=np.int64),
        z=np.asarray(rows, dtype=np.float64) if rows
          else np.zeros((0, len(F.DESCRIPTOR_NAMES))),
        columns=np.asarray(columns, dtype=np.int64),
        positions=np.asarray(positions, dtype=np.int64),
        genes=genes,
        wilds=wilds,
        mutants=mutants,
        n_mutations=counts)


def labels(records: list[dict], lookup: dict[str, float] | None = None) -> np.ndarray:
    if lookup is None:
        return np.asarray([float(r['target_log10']) for r in records])
    return np.asarray([lookup[r['record_id']] for r in records])


class Arm(torch.nn.Module):
    """Produces ``phi`` for a batch.  Subclasses add terms to C0's."""

    name = 'arm'

    def decayed_parameters(self):
        """Parameters the weight-decay grid applies to."""
        return [p for p in self.parameters() if p.requires_grad]

    def n_parameters(self) -> int:
        return sum(int(p.numel()) for p in self.parameters() if p.requires_grad)

    @staticmethod
    def batch(bundle: Bundle) -> dict:
        """Arm-specific tensors for a partition.  Overridden as needed."""
        return dict(
            summed_z=torch.as_tensor(bundle.summed_z(), dtype=torch.float64),
            n_mutations=torch.as_tensor(bundle.n_mutations, dtype=torch.float64))


def _initial(n_features: int,
             init: tuple[np.ndarray, float] | None) -> tuple[torch.Tensor, torch.Tensor]:
    """Warm-start tensors for an arm's additive block."""
    if init is None:
        return (torch.zeros(n_features, dtype=torch.float64),
                torch.zeros((), dtype=torch.float64))
    weight, bias = init
    return (torch.as_tensor(np.asarray(weight), dtype=torch.float64).clone(),
            torch.as_tensor(float(bias), dtype=torch.float64).clone())


class Additive(Arm):
    """C0 -- ``phi = b + w . SUM_i z_i``.

    The ``load`` descriptor is a constant 1.0 per substitution, so ``w``
    contains a mutational-load term without a separate feature.
    """

    name = 'C0'

    def __init__(self, n_features: int, init: tuple[np.ndarray, float] | None = None):
        super().__init__()
        weight, bias = _initial(n_features, init)
        self.weight = torch.nn.Parameter(weight)
        self.bias = torch.nn.Parameter(bias)

    def decayed_parameters(self):
        return [self.weight]

    def forward(self, batch: dict) -> torch.Tensor:
        return batch['summed_z'] @ self.weight + self.bias
