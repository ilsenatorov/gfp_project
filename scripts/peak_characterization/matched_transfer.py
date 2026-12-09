"""Transfer between landscapes under matched training sets.

The published peak matrices give every source the same *number* of training
records.  That is not enough to compare sources fairly, because the sources
also differ in how far they sit from the target, in how many library mutations
their genotypes carry, and in how much of their fitness range is measurable.
Any of those could be the reason natural cgreGFP transfers better than the
artificial peaks.  This module equalises them one at a time.

Four arms, each giving every source an identical training budget:

``random``
    Equal size, sampled at random.  Reproduces the published design and acts
    as the baseline the other arms are read against.
``load``
    Equal size *and* an identical histogram of the number of substitutions
    from the source's own wild type, so no source can win by offering more
    heavily mutated genotypes.
``fitness``
    Equal size and an identical histogram of fitness, so no source can win by
    offering a more informative mixture of bright and dark labels.
``distance``
    Equal size and an identical histogram of Hamming distance to the target's
    wild type.  Only feasible pairwise: across all five sources at once the
    common support is empty, because each library occupies a disjoint shell
    around its own wild type.  Pairs whose common support is too thin are
    recorded as infeasible rather than run on a few dozen records.

Labels are run on two scales.  ``log_raw`` is what the frozen experiments use.
``rel_wt`` subtracts each landscape's own wild-type control, which cancels the
plate gain that differs by up to 2.74x between the five collaborator tables;
comparing the two separates a model's ranking ability from the calibration
penalty that gain imposes.
"""

from __future__ import annotations

import collections
import contextlib
import io

import numpy as np
import torch

from scripts.aubin_model import encode_sequences
from scripts.baseline_models import MLPModel
from scripts.peak_characterization import geometry as G
from scripts.peak_characterization.landscapes import Landscape
from scripts.regression_metrics import metrics
from scripts.structure_model.model import Rung, encode, position_columns
from scripts.train_aubin import train, predict_encoded

#: Minimum common support below which a matched design is not worth running.
MIN_BUDGET = 500

MLP_SETTINGS = dict(epochs=30, patience=10, batch_size=32, lr=1e-3)


def holdout(landscape: Landscape, fraction: float = 0.2, seed: int = 42):
    """A fixed test partition and the training pool that remains."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(landscape.n)
    cut = int(round(fraction * landscape.n))
    return order[:cut], order[cut:]


def match(keys: dict[str, np.ndarray], pools: dict[str, np.ndarray],
          seed: int, budget: int | None = None) -> dict[str, np.ndarray]:
    """Sample each source so that every source shows the same key histogram.

    ``keys[source]`` holds one integer key per record of that source.  Each
    bin is filled to the smallest count any source can supply, so the returned
    sets have identical size and identical key distribution.  ``budget`` scales
    every bin down proportionally if the common support exceeds it.
    """
    histograms = {}
    for source, pool in pools.items():
        histograms[source] = collections.Counter(keys[source][pool].tolist())
    bins = sorted(set().union(*(set(h) for h in histograms.values())))
    quota = {b: min(h.get(b, 0) for h in histograms.values()) for b in bins}
    total = sum(quota.values())
    if total == 0:
        return {}
    if budget is not None and total > budget:
        scale = budget / total
        quota = {b: int(np.floor(q * scale)) for b, q in quota.items()}
    out = {}
    for source, pool in pools.items():
        rng = np.random.default_rng(seed + hash(source) % 10_000)
        picked = []
        for b, need in quota.items():
            if need <= 0:
                continue
            candidates = pool[keys[source][pool] == b]
            picked.append(rng.choice(candidates, size=need, replace=False))
        chosen = np.concatenate(picked) if picked else np.array([], int)
        rng.shuffle(chosen)
        out[source] = chosen
    return out


def split_train_validation(indices: np.ndarray, seed: int, validation: float = 0.25):
    """Source-only validation, carved out of the matched training set."""
    rng = np.random.default_rng(1000 + seed)
    order = indices.copy()
    rng.shuffle(order)
    cut = int(round(len(order) * (1 - validation)))
    return order[:cut], order[cut:]


class Features:
    """Descriptor, one-hot and per-position encodings for every landscape."""

    def __init__(self, landscapes: dict[str, Landscape], names, tensor, mask,
                 length: int):
        self.names = list(names)
        columns = np.arange(tensor.shape[2])
        self.descriptors, self.one_hot, self.positions = {}, {}, {}
        for name in self.names:
            records = landscapes[name].records
            self.descriptors[name] = np.array(
                [encode(list(r.glob), tensor, mask, columns) for r in records])
            self.one_hot[name] = encode_sequences([r.sequence for r in records], length)
            self.positions[name] = position_columns([list(r.glob) for r in records], length)


def fit_ours(features: Features, source: str, train_idx, validation_idx,
             labels: dict[str, np.ndarray], use_positions: bool):
    """The structure-descriptor model, optionally with per-position offsets.

    Per-position offsets are legitimate here because every landscape in this
    family shares the cgreGFP coordinate frame.  Only positions the training
    set actually varies are given a column.
    """
    seen = (np.flatnonzero(features.positions[source][train_idx].sum(0) > 0)
            if use_positions else None)

    def design(name, idx):
        base = features.descriptors[name][idx]
        if seen is None:
            return base
        return np.hstack([base, features.positions[name][np.ix_(idx, seen)]])

    model = Rung(range(design(source, train_idx).shape[1]),
                 alphas=(1.0, 10.0, 1e2, 1e3, 1e4, 1e5))
    model.fit(design(source, train_idx), labels[source][train_idx],
              design(source, validation_idx), labels[source][validation_idx])
    return model, design


def fit_mlp(features: Features, source: str, train_idx, validation_idx,
            labels: dict[str, np.ndarray], length: int, seed: int):
    """The project's exact ``mlp_small`` recipe, unchanged."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = MLPModel(length, 'mlp_small')
    x_train = features.one_hot[source][train_idx]
    y_train = torch.tensor(labels[source][train_idx], dtype=torch.float32)
    x_validation = features.one_hot[source][validation_idx]
    y_validation = torch.tensor(labels[source][validation_idx], dtype=torch.float32)
    with contextlib.redirect_stdout(io.StringIO()):
        train(net, x_train, y_train, x_validation, y_validation, seed=seed,
              epochs=MLP_SETTINGS['epochs'], patience=MLP_SETTINGS['patience'],
              batch_size=MLP_SETTINGS['batch_size'],
              learning_rate=MLP_SETTINGS['lr'])
    return net


def evaluate(truth: np.ndarray, prediction: np.ndarray) -> dict:
    scores = metrics(truth, prediction)
    return {'spearman': scores['spearman'], 'r2': scores['r2'],
            'pearson': scores.get('pearson')}


def distance_keys(landscapes: dict[str, Landscape], names, target: str):
    """Hamming distance from every genotype of every source to the target's wild type."""
    wt = landscapes[target].wt_sequence
    return {name: G.distance_to_sequence(landscapes[name], wt).astype(int)
            for name in names}


def load_keys(landscapes: dict[str, Landscape], names):
    return {name: np.array([r.n_local for r in landscapes[name].records])
            for name in names}


def fitness_keys(landscapes: dict[str, Landscape], names, width: float = 0.25):
    return {name: np.floor(np.array([r.rel_wt for r in landscapes[name].records])
                           / width).astype(int) for name in names}


def predict_mlp(net, features: Features, name: str, idx) -> np.ndarray:
    return predict_encoded(net, features.one_hot[name][idx]).numpy()
