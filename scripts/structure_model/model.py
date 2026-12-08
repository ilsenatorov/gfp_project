"""The STAGE rungs: a near-linear readout of summed mutation descriptors.

A variant is a set of substitutions against its landscape's own reference.  Its
feature vector is the *sum* of its mutations' descriptors plus the mutation
count, so the score is extensive in mutational load and the same parameters
serve a 2-mutation library variant and a 48-mutation designed construct.

    rung 1   phi(x) = b + w . sum_i z_i                    ~d+2 parameters
    rung 2   yhat   = g(phi(x)),  g monotone               + a fitted isotonic map

Rung 1 is linear in the summed descriptor, so it is a ridge regression with a
closed-form solution: one fit is milliseconds on CPU.  Rung 2 composes a
monotone map on top, which cannot change Spearman but repairs calibration.
"""

from __future__ import annotations

import numpy as np

from scripts.structure_model.descriptors import ALPHABET, DESCRIPTOR_NAMES, GROUPS


def feature_names(groups=None) -> list[str]:
    """Descriptor columns kept for a given set of feature groups, plus load."""
    if groups is None:
        kept = list(DESCRIPTOR_NAMES)
    else:
        allowed = set()
        for group in groups:
            allowed |= set(GROUPS[group])
        kept = [n for n in DESCRIPTOR_NAMES if n in allowed]
    return kept + ['n_mutations']


def encode(mutations, tensor, mask, columns) -> np.ndarray:
    """Summed descriptor vector for one variant.

    ``mutations`` is an iterable of ``(position, mutant residue)``.  Mutations
    at positions the structure does not cover contribute nothing but are still
    counted in ``n_mutations``, so missing geometry degrades gracefully.
    """
    out = np.zeros(len(columns) + 1, dtype=np.float64)
    for position, mut in mutations:
        out[-1] += 1.0
        j = ALPHABET.index(mut)
        if mask[position, j]:
            out[:-1] += tensor[position, j, columns]
    return out


def design_matrix(variants, tensor, mask, columns) -> np.ndarray:
    """Stack :func:`encode` over many variants."""
    out = np.zeros((len(variants), len(columns) + 1), dtype=np.float64)
    for i, mutations in enumerate(variants):
        out[i] = encode(mutations, tensor, mask, columns)
    return out


def fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    """Closed-form ridge with an unpenalised intercept."""
    x_mean, y_mean = x.mean(0), float(y.mean())
    xc, yc = x - x_mean, y - y_mean
    gram = xc.T @ xc + alpha * np.eye(x.shape[1])
    weights = np.linalg.solve(gram, xc.T @ yc)
    return weights, y_mean - float(x_mean @ weights)


class Rung:
    """Rungs 1 and 2 of the ladder.

    Parameters
    ----------
    alphas:
        Ridge penalties to choose between using *source* validation MSE only.
    link:
        ``True`` fits a monotone (isotonic) map from latent score to target on
        the source training data -- rung 2.  It cannot change Spearman.
    """

    def __init__(self, columns, alphas=(1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4), link: bool = False):
        self.columns = np.asarray(columns, dtype=int)
        self.alphas = tuple(alphas)
        self.link = link
        self.weights: np.ndarray | None = None
        self.intercept = 0.0
        self.alpha_: float | None = None
        self._iso = None

    @property
    def n_parameters(self) -> int:
        """Trained parameter count, excluding the fitted monotone map."""
        return 0 if self.weights is None else self.weights.size + 1

    def fit(self, x_train, y_train, x_validation, y_validation):
        best = None
        for alpha in self.alphas:
            weights, intercept = fit_ridge(x_train, y_train, alpha)
            mse = float(np.mean((x_validation @ weights + intercept - y_validation) ** 2))
            if best is None or mse < best[0]:
                best = (mse, alpha, weights, intercept)
        _, self.alpha_, self.weights, self.intercept = best
        if self.link:
            from sklearn.isotonic import IsotonicRegression
            latent = x_train @ self.weights + self.intercept
            self._iso = IsotonicRegression(increasing=True, out_of_bounds='clip').fit(latent, y_train)
        return self

    def latent(self, x) -> np.ndarray:
        return x @ self.weights + self.intercept

    def predict(self, x) -> np.ndarray:
        latent = self.latent(x)
        return self._iso.predict(latent) if self._iso is not None else latent


class SaturatingRung:
    """Additive mutation score through a jointly fitted saturating link.

    ``yhat = lo + (hi - lo) * sigmoid(w . x + b)``

    Fitting ``w`` *through* the link is what matters.  A monotone map fitted
    afterwards cannot change Spearman at all -- it only repairs calibration --
    whereas training through the link lets the weights adapt to the saturation
    and so changes the ranking too.  On natural cgreGFP this is the difference
    between Spearman 0.859 / R2 0.597 (additive), 0.859 / 0.840 (additive plus a
    post-hoc monotone map) and 0.892 / 0.922 (jointly fitted).

    Brightness saturates at both ends: a measurement floor -- 31.9% of natural
    cgreGFP records sit on it -- and a bright ceiling.  The link also stops the
    score running away on far-from-wild-type variants, which is how the additive
    models fail on the designed panel.

    The ridge solution warm-starts the linear part, so L-BFGS converges in a few
    seconds even with per-position columns included.
    """

    def __init__(self, decays=(1e-6, 1e-5, 1e-4), max_iter: int = 300, seed: int = 42,
                 censor: bool = False, floor_margin: float = 2.0):
        """
        censor:
            Clamp the prediction at the assay floor, which the fit takes from
            the training labels' minimum.  The assay cannot report below its
            floor, so this is physically correct and costs no parameters.  It is
            the only way to reproduce an *atom* of probability at the floor --
            33% of natural cgreGFP test labels sit on exactly one value, and a
            smooth link approaches it but never lands on it.  Measured on that
            landscape it moves Jensen-Shannon divergence from 0.354 to 0.043 and
            Spearman from 0.892 to 0.925.
        floor_margin:
            How far below the floor the link's lower asymptote may sit, so that
            censoring has room to act.
        """
        self.decays = tuple(decays)
        self.max_iter = max_iter
        self.seed = seed
        self.censor = censor
        self.floor_margin = floor_margin
        self.floor_: float | None = None
        self.model = None
        self.decay_: float | None = None

    @property
    def n_parameters(self) -> int:
        return 0 if self.model is None else sum(p.numel() for p in self.model.parameters())

    def _make(self, dimension, lo, hi, warm):
        import torch
        from torch import nn

        censor, floor = self.censor, self.floor_

        class _Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = nn.Linear(dimension, 1)
                self.lo = nn.Parameter(torch.tensor(float(lo)))
                self.span = nn.Parameter(torch.tensor(float(hi - lo)))

            def forward(self, x):
                value = self.lo + self.span * torch.sigmoid(self.lin(x).squeeze(-1))
                return torch.clamp(value, min=floor) if censor else value

        torch.manual_seed(self.seed)
        net = _Net().double()
        with torch.no_grad():
            nn.init.zeros_(net.lin.weight)
            nn.init.zeros_(net.lin.bias)
            if warm is not None:
                scale = 4.0 / max(hi - lo, 1e-9)
                net.lin.weight.copy_(torch.from_numpy(warm).double().unsqueeze(0) * scale)
        return net

    def fit(self, x_train, y_train, x_validation, y_validation, warm_alpha=10.0):
        import torch
        from torch import nn

        warm, _ = fit_ridge(x_train, y_train, warm_alpha)
        self.floor_ = float(y_train.min())
        hi = float(y_train.max())
        lo = self.floor_ - (self.floor_margin if self.censor else 0.0)
        xt = torch.from_numpy(np.asarray(x_train)).double()
        yt = torch.from_numpy(np.asarray(y_train)).double()
        xv = torch.from_numpy(np.asarray(x_validation)).double()
        yv = torch.from_numpy(np.asarray(y_validation)).double()

        best = None
        for decay in self.decays:
            net = self._make(x_train.shape[1], lo, hi, warm)
            optimiser = torch.optim.LBFGS(net.parameters(), max_iter=self.max_iter,
                                          history_size=20, line_search_fn='strong_wolfe')

            def closure():
                optimiser.zero_grad()
                loss = nn.functional.mse_loss(net(xt), yt) + decay * (net.lin.weight ** 2).sum()
                loss.backward()
                return loss

            optimiser.step(closure)
            with torch.no_grad():
                mse = float(nn.functional.mse_loss(net(xv), yv))
            if best is None or mse < best[0]:
                best = (mse, decay, net)
        _, self.decay_, self.model = best
        return self

    def predict(self, x):
        import torch
        with torch.no_grad():
            return self.model(torch.from_numpy(np.asarray(x)).double()).numpy()


def position_columns(variants, length, alphabet=ALPHABET):
    """Per-(position, residue) indicator matrix in ONE landscape's frame.

    This block only exists inside a single coordinate frame, so it must be
    dropped whenever training and test landscapes use different references --
    it is precisely the capacity that makes the one-hot models fail at
    cross-species transfer.  Columns with no training support carry no
    information and should be removed by the caller.
    """
    out = np.zeros((len(variants), length * len(alphabet)), dtype=np.float32)
    for i, mutations in enumerate(variants):
        for position, mut in mutations:
            out[i, position * len(alphabet) + alphabet.index(mut)] = 1.0
    return out
