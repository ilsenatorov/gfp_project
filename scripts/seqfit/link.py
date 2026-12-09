"""The shared readout: a plain sigmoid, and the fitting machinery around it.

Every arm is additive in mutations and differs only in where ``effect(i)``
comes from::

    phi(x) = b + SUM_i effect(i)
    y_hat  = lo + (hi - lo) * sigmoid(phi)

``lo`` and ``hi`` come from the training labels' range.  There is deliberately
**no floor clamp and no censoring**: all bake-off cells are transfer cells, and
a censoring rule keyed on source data would have mis-fired on the hard
cross-species cell, imposing cgreGFP's 31.9% floor pile-up on a ppluGFP target
whose floor mass is 0.9%.  Within-landscape work will want the clamp back; none
of these cells do.

Optimiser settings mirror ``scripts/structure_model/model.py:116`` so results
are comparable to the structure model's: float64, L-BFGS with strong Wolfe line
search, and a small weight-decay grid selected on source validation MSE only.
"""

from __future__ import annotations

import numpy as np
import torch

DECAYS = (1e-6, 1e-5, 1e-4)
LBFGS = dict(max_iter=300, history_size=20, line_search_fn='strong_wolfe')


def fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    """Closed-form ridge with an unpenalised intercept."""
    centre = x.mean(0)
    offset = float(y.mean())
    xc, yc = x - centre, y - offset
    gram = xc.T @ xc + alpha * np.eye(x.shape[1])
    weights = np.linalg.solve(gram, xc.T @ yc)
    return weights, offset - float(centre @ weights)


def inverse_link(y: np.ndarray, lo: float, hi: float,
                 margin: float = 1e-6) -> np.ndarray:
    """Map labels back onto the ``phi`` scale, for warm starting."""
    fraction = np.clip((y - lo) / (hi - lo), margin, 1.0 - margin)
    return np.log(fraction / (1.0 - fraction))


def warm_start(summed_z: np.ndarray, y: np.ndarray, lo: float, hi: float,
               alpha: float = 1.0) -> tuple[np.ndarray, float]:
    """Closed-form ridge on the ``phi`` scale.

    Every arm needs this.  Several arms are *degenerate at the origin*: C3a's
    pairwise term has gradient ``S * count - u_c * count``, which vanishes
    identically when all ``u`` are zero, and C2's window parameters are
    multiplied by ``w . z``, whose gradient vanishes when ``w`` is zero.  Left
    at zero they sit on a saddle and L-BFGS never moves them, which would
    silently report "the extra term does not help" when in truth it was never
    fitted.  Warm starting ``w`` from the ridge solution and perturbing the
    multiplicative blocks removes both saddles.
    """
    return fit_ridge(summed_z, inverse_link(y, lo, hi), alpha)


class Readout(torch.nn.Module):
    """Wraps an arm's ``phi`` in the shared sigmoid."""

    def __init__(self, arm: torch.nn.Module, lo: float, hi: float):
        super().__init__()
        self.arm = arm
        self.register_buffer('lo', torch.tensor(float(lo), dtype=torch.float64))
        self.register_buffer('span', torch.tensor(float(hi - lo), dtype=torch.float64))

    def forward(self, batch: dict) -> torch.Tensor:
        return self.lo + self.span * torch.sigmoid(self.arm(batch))


def fit(make_arm, train: dict, y_train: np.ndarray,
        validation: dict, y_validation: np.ndarray,
        decays: tuple[float, ...] = DECAYS, seed: int = 42) -> tuple[Readout, dict]:
    """Fit through the sigmoid, selecting weight decay on source validation MSE.

    ``make_arm`` is called once per decay so each candidate starts from the same
    deterministic initialisation.
    """
    yt = torch.as_tensor(y_train, dtype=torch.float64)
    yv = torch.as_tensor(y_validation, dtype=torch.float64)
    lo, hi = float(np.min(y_train)), float(np.max(y_train))
    if hi <= lo:
        raise ValueError('Training labels are constant; the link is undefined')

    best: tuple[float, Readout, float] | None = None
    history = []
    for decay in decays:
        torch.manual_seed(seed)
        model = Readout(make_arm(), lo, hi).double()
        decayed = list(model.arm.decayed_parameters())
        optimiser = torch.optim.LBFGS(
            [p for p in model.parameters() if p.requires_grad], **LBFGS)

        def closure():
            optimiser.zero_grad()
            loss = torch.nn.functional.mse_loss(model(train), yt)
            if decayed:
                loss = loss + decay * sum((p ** 2).sum() for p in decayed)
            loss.backward()
            return loss

        optimiser.step(closure)
        with torch.no_grad():
            score = float(torch.nn.functional.mse_loss(model(validation), yv))
        history.append(dict(decay=decay, validation_mse=score))
        if not np.isfinite(score):
            continue
        if best is None or score < best[0]:
            best = (score, model, decay)

    if best is None:
        raise RuntimeError('Every decay produced a non-finite validation MSE')
    score, model, decay = best
    return model, dict(selected_decay=decay, validation_mse=score, history=history)


@torch.no_grad()
def predict(model: Readout, batch: dict) -> np.ndarray:
    return model(batch).detach().numpy()
