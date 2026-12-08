"""Jointly trained mutation-set model: bag of mutations, saturating link.

A variant is a *bag* of mutation descriptors.  The score pools them and passes
through a saturating link:

    phi(x) = b + sum_i f(z_i)
    yhat   = lo + (hi - lo) * sigmoid(phi(x))

``f`` is either linear (``hidden=0``) or a narrow shared MLP.  ``lo``, ``hi``
and the parameters of ``f`` are fitted *together*, which matters: a monotone
map fitted after the fact cannot change Spearman at all, whereas training
through the link lets the weights adapt to the saturation and so changes the
ranking as well as the calibration.

Brightness saturates at both ends -- a measurement floor and a bright ceiling --
so a scaled sigmoid is the right shape, and it also stops the score running away
on far-from-wild-type variants, which is how the additive models fail on the
designed panel.

Bags are stored flat with segment indices and pooled by ``index_add``, so the
cost scales with the number of mutations (mean 2-4 per variant), not with
sequence length.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


def build_bags(variants, tensor, mask, columns):
    """Flatten variant mutation sets into ``(values, segments, counts)``.

    ``values`` is ``(total_mutations, d)``, ``segments`` assigns each row to its
    variant, and ``counts`` is the per-variant mutation count.  Mutations at
    positions the structure does not cover are dropped from ``values`` but still
    counted, so missing geometry degrades gracefully.
    """
    columns = np.asarray(columns, dtype=int)
    rows, segments = [], []
    counts = np.zeros(len(variants), dtype=np.float32)
    from scripts.structure_model.descriptors import ALPHABET
    for i, mutations in enumerate(variants):
        for position, mut in mutations:
            counts[i] += 1.0
            j = ALPHABET.index(mut)
            if mask[position, j]:
                rows.append(tensor[position, j, columns])
                segments.append(i)
    values = (np.asarray(rows, dtype=np.float32) if rows
              else np.zeros((0, len(columns)), dtype=np.float32))
    return (torch.from_numpy(values),
            torch.tensor(segments, dtype=torch.long),
            torch.from_numpy(counts))


class MutationSetModel(nn.Module):
    """Bag-of-mutations score with a jointly fitted saturating link."""

    def __init__(self, dimension: int, hidden: int = 0, link: bool = True):
        super().__init__()
        self.use_link = link
        if hidden:
            self.f = nn.Sequential(nn.Linear(dimension, hidden), nn.GELU(), nn.Linear(hidden, 1))
        else:
            self.f = nn.Linear(dimension, 1)
        self.load = nn.Parameter(torch.zeros(1))     # per-mutation offset: mutational load
        self.bias = nn.Parameter(torch.zeros(1))
        self.lo = nn.Parameter(torch.tensor(0.0))
        self.span = nn.Parameter(torch.tensor(1.0))

    def latent(self, values, segments, counts):
        n = counts.shape[0]
        phi = torch.zeros(n, dtype=values.dtype, device=values.device)
        if values.shape[0]:
            phi = phi.index_add(0, segments, self.f(values).squeeze(-1))
        return phi + self.load * counts + self.bias

    def forward(self, values, segments, counts):
        phi = self.latent(values, segments, counts)
        if not self.use_link:
            return phi
        return self.lo + self.span * torch.sigmoid(phi)

    @property
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def fit(model, train, y_train, validation, y_validation, *, weight_decay=1e-3,
        steps=400, seed=0, verbose=False):
    """Full-batch L-BFGS with source-only validation selection.

    The model has of order ten to a few hundred parameters, so full-batch
    quasi-Newton converges in seconds and removes batch-order noise.
    """
    torch.manual_seed(seed)
    # Initialise the link to span the observed source range.
    with torch.no_grad():
        model.lo.fill_(float(y_train.min()))
        model.span.fill_(float(y_train.max() - y_train.min()) or 1.0)
    optimiser = torch.optim.LBFGS(model.parameters(), max_iter=steps, history_size=20,
                                  line_search_fn='strong_wolfe', tolerance_grad=1e-9,
                                  tolerance_change=1e-12)
    decayed = [p for name, p in model.named_parameters() if name.startswith('f.')]

    def closure():
        optimiser.zero_grad()
        prediction = model(*train)
        loss = nn.functional.mse_loss(prediction, y_train)
        loss = loss + weight_decay * sum((p ** 2).sum() for p in decayed)
        loss.backward()
        return loss

    optimiser.step(closure)
    with torch.no_grad():
        mse = float(nn.functional.mse_loss(model(*validation), y_validation))
    if verbose:
        print(f'    validation mse {mse:.5f}')
    return mse


def fit_selected(dimension, train, y_train, validation, y_validation, *,
                 hidden=0, link=True, decays=(1e-4, 1e-3, 1e-2, 1e-1), seed=0):
    """Fit one model per weight decay; keep the best by source validation MSE."""
    best = None
    for decay in decays:
        model = MutationSetModel(dimension, hidden=hidden, link=link).double()
        mse = fit(model, train, y_train, validation, y_validation,
                  weight_decay=decay, seed=seed)
        if best is None or mse < best[0]:
            best = (mse, decay, model)
    return best[2], best[1], best[0]
