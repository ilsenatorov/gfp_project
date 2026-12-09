"""Peak shape, fragility and ruggedness, one landscape at a time.

Definitions follow Gonzalez Somermeyer et al. 2022 (eLife 75842) where that
paper defines something, so the numbers here can be read next to its figures,
and name their source where they come from the wider fitness-landscape
literature.

Fitness is always ``rel_wt``: log10 brightness minus the log10 brightness of
that landscape's own wild-type control on the same plate.  Wild type is 0 and
any plate gain cancels, which matters because the five collaborator plates
differ by up to 2.74x (see :mod:`scripts.peak_characterization.landscapes`).

``DARK`` is the threshold under which a genotype counts as non-functional: a
ten-fold loss of brightness relative to its own wild type.  It is a fixed
relative threshold rather than each plate's own detection floor, because the
usable dynamic range differs between plates (1.31 to 1.93 dex) while the
background floor does not move, so a floor-based definition would call the
same biology dark on one plate and dim on another.
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from scipy import stats

from scripts.peak_characterization.landscapes import Landscape

DARK = -1.0

#: Strong epistasis in eLife 75842: a ten-fold departure from the additive
#: expectation, i.e. one log10 unit.
STRONG_EPISTASIS = 1.0


def fitness(landscape: Landscape) -> np.ndarray:
    return np.array([r.rel_wt for r in landscape.records])


def load(landscape: Landscape) -> np.ndarray:
    """Number of substitutions from the landscape's own wild type."""
    return np.array([r.n_local for r in landscape.records])


def peak_profile(landscape: Landscape, max_load: int = 10) -> list[dict]:
    """Median fitness and dark fraction at each mutational load.

    This is the "fitness peak shape" curve: eLife 75842 Figure 3a plots the
    median, and its Figure 3 panels the dark fraction, against the number of
    mutations from wild type.
    """
    y, n = fitness(landscape), load(landscape)
    rows = []
    for k in range(0, max_load + 1):
        sel = n == k
        if not sel.any():
            continue
        values = y[sel]
        rows.append({'n_mutations': k, 'n_genotypes': int(sel.sum()),
                     'median': float(np.median(values)),
                     'mean': float(values.mean()),
                     'q25': float(np.quantile(values, 0.25)),
                     'q75': float(np.quantile(values, 0.75)),
                     'dark_fraction': float((values <= DARK).mean()),
                     'sem': float(values.std(ddof=1) / math.sqrt(len(values)))
                             if len(values) > 1 else float('nan')})
    return rows


def fragility_index(profile: list[dict]) -> float:
    """Mutational load at which half the genotypes have gone dark.

    Linear interpolation between the two bracketing loads.  This is the single
    number behind "sharp" versus "flat" peaks in eLife 75842, which reports it
    as the number of mutations a protein tolerates: 3-4 for the sharp avGFP and
    cgreGFP peaks, about twice that for amacGFP and ppluGFP2.
    """
    points = [(row['n_mutations'], row['dark_fraction']) for row in profile
              if row['n_genotypes'] >= 10]
    for (n0, d0), (n1, d1) in zip(points, points[1:]):
        if d0 < 0.5 <= d1:
            if d1 == d0:
                return float(n1)
            return float(n0 + (0.5 - d0) / (d1 - d0) * (n1 - n0))
    if points and points[0][1] >= 0.5:
        return float(points[0][0])
    return float('nan')


def single_effects(landscape: Landscape) -> dict[tuple[int, str], float]:
    """Measured effect of each single substitution, relative to wild type."""
    out: dict[tuple[int, str], list[float]] = defaultdict(list)
    for record in landscape.records:
        if len(record.local) == 1:
            out[record.local[0]].append(record.rel_wt)
    return {k: float(np.mean(v)) for k, v in out.items()}


def epistasis(landscape: Landscape) -> dict:
    """Departure from additivity, with the eLife 75842 capping rule.

    ``fraction_without_epistasis`` -- observed functional genotypes divided by
    the number additivity predicts -- is reported only where at least fifty
    are predicted functional.  Below that the ratio is dominated by its
    denominator and can exceed one, which would read as "more functional than
    possible" rather than as the small count it is.

    For every genotype whose constituent single mutants were all measured, the
    expected fitness is the sum of their individual effects, then clipped to
    the range of values the landscape actually contains -- the paper's rule,
    there to stop a prediction far below the detection floor being counted as
    epistasis when no measurement could ever have fallen that low.
    """
    effects = single_effects(landscape)
    y = fitness(landscape)
    lo, hi = float(y.min()), float(y.max())
    observed, expected, loads = [], [], []
    for record in landscape.records:
        if len(record.local) < 2:
            continue
        if any(m not in effects for m in record.local):
            continue
        predicted = sum(effects[m] for m in record.local)
        observed.append(record.rel_wt)
        expected.append(min(max(predicted, lo), hi))
        loads.append(len(record.local))
    observed = np.array(observed)
    expected = np.array(expected)
    loads = np.array(loads)
    if not len(observed):
        return {'n': 0}
    eps = observed - expected
    by_load = []
    for k in range(2, int(loads.max()) + 1):
        sel = loads == k
        if sel.sum() < 10:
            continue
        functional_observed = (observed[sel] > DARK).sum()
        functional_expected = (expected[sel] > DARK).sum()
        by_load.append({
            'n_mutations': k, 'n': int(sel.sum()),
            'n_functional_observed': int(functional_observed),
            'n_functional_expected': int(functional_expected),
            'mean_epistasis': float(eps[sel].mean()),
            'sd_epistasis': float(eps[sel].std(ddof=1)) if sel.sum() > 1 else float('nan'),
            'strong_fraction': float((np.abs(eps[sel]) > STRONG_EPISTASIS).mean()),
            'negative_fraction': float((eps[sel] < -STRONG_EPISTASIS).mean()),
            'fraction_without_epistasis':
                float(functional_observed / functional_expected)
                if functional_expected >= 50 else float('nan')})
    return {'n': int(len(observed)),
            'n_singles_measured': len(effects),
            'mean_epistasis': float(eps.mean()),
            'sd_epistasis': float(eps.std(ddof=1)),
            'strong_fraction': float((np.abs(eps) > STRONG_EPISTASIS).mean()),
            'negative_fraction': float((eps < -STRONG_EPISTASIS).mean()),
            'additive_spearman': float(stats.spearmanr(observed, expected).statistic),
            'additive_r2': float(1 - ((observed - expected) ** 2).sum()
                                 / ((observed - observed.mean()) ** 2).sum()),
            'by_load': by_load}


def roughness_to_slope(landscape: Landscape, folds: int = 5, seed: int = 42,
                       alphas=(1e-2, 1e-1, 1.0, 10.0, 100.0)) -> dict:
    """Roughness-to-slope ratio of the landscape, plus the additive model's fit.

    The additive model is a ridge regression on the landscape's own observed
    substitutions, fitted and scored by cross-validation so that the roughness
    is out-of-sample rather than a residual the model has already absorbed.
    ``roughness`` is the residual standard deviation and ``slope`` the mean
    absolute fitted effect; their ratio is the standard scalar measure of
    ruggedness (Aita et al. 2001; Szendro et al. 2013, PNAS 110:571).  A larger
    ratio means more of the landscape is unreachable by any additive model.
    """
    keys = sorted({m for r in landscape.records for m in r.local})
    if len(keys) < 5 or landscape.n < 50:
        return {'n': landscape.n, 'roughness': float('nan'), 'slope': float('nan'),
                'ratio': float('nan'), 'additive_cv_r2': float('nan'),
                'additive_cv_spearman': float('nan'), 'n_features': len(keys)}
    index = {k: i for i, k in enumerate(keys)}
    x = np.zeros((landscape.n, len(keys)), np.float32)
    for i, record in enumerate(landscape.records):
        for mutation in record.local:
            x[i, index[mutation]] = 1.0
    y = fitness(landscape)
    rng = np.random.default_rng(seed)
    order = rng.permutation(landscape.n)
    assignment = np.empty(landscape.n, int)
    assignment[order] = np.arange(landscape.n) % folds

    def fit(xt, yt, alpha):
        mean_x, mean_y = xt.mean(0), float(yt.mean())
        centred = xt - mean_x
        gram = centred.T @ centred + alpha * np.eye(xt.shape[1], dtype=np.float32)
        weights = np.linalg.solve(gram, centred.T @ (yt - mean_y))
        return weights, mean_y - float(mean_x @ weights)

    best, best_score = None, -np.inf
    for alpha in alphas:
        scores = []
        for fold in range(folds):
            train, test = assignment != fold, assignment == fold
            w, b = fit(x[train], y[train], alpha)
            scores.append(-float(((y[test] - (x[test] @ w + b)) ** 2).mean()))
        if np.mean(scores) > best_score:
            best, best_score = alpha, float(np.mean(scores))

    predictions = np.empty(landscape.n)
    for fold in range(folds):
        train, test = assignment != fold, assignment == fold
        w, b = fit(x[train], y[train], best)
        predictions[test] = x[test] @ w + b
    weights, _ = fit(x, y, best)
    residual = y - predictions
    observed_mask = x.sum(0) > 0
    return {'n': landscape.n, 'n_features': len(keys), 'alpha': best,
            'roughness': float(residual.std(ddof=1)),
            'slope': float(np.abs(weights[observed_mask]).mean()),
            'ratio': float(residual.std(ddof=1) / np.abs(weights[observed_mask]).mean()),
            'additive_cv_r2': float(1 - (residual ** 2).sum()
                                    / ((y - y.mean()) ** 2).sum()),
            'additive_cv_spearman': float(stats.spearmanr(y, predictions).statistic)}


def gamma_decay(landscape: Landscape, max_distance: int = 4,
                min_pairs: int = 30) -> list[dict]:
    """How fast a mutation's effect decorrelates as its background changes.

    For every substitution, its effect is measured in wild type and again in
    each background that differs from wild type by ``d`` other substitutions.
    The correlation between the two, as a function of ``d``, is the gamma
    statistic of Ferretti et al. 2016 (J Theor Biol 396:132).  gamma(1) near 1
    means a mutation does the same thing wherever it lands; a fast decay means
    the landscape's additive description is local only.
    """
    effects = single_effects(landscape)
    by_genotype = {r.local: r.rel_wt for r in landscape.records}
    rows = []
    for distance in range(1, max_distance + 1):
        in_wt, in_background = [], []
        for record in landscape.records:
            if len(record.local) != distance + 1:
                continue
            for mutation in record.local:
                background = tuple(m for m in record.local if m != mutation)
                if background not in by_genotype or mutation not in effects:
                    continue
                in_wt.append(effects[mutation])
                in_background.append(record.rel_wt - by_genotype[background])
        if len(in_wt) < min_pairs:
            continue
        rows.append({'background_distance': distance, 'n_pairs': len(in_wt),
                     'gamma': float(np.corrcoef(in_wt, in_background)[0, 1]),
                     'spearman': float(stats.spearmanr(in_wt, in_background).statistic),
                     'mean_effect_wt': float(np.mean(in_wt)),
                     'mean_effect_background': float(np.mean(in_background))})
    return rows


def fitness_diversity(landscape: Landscape, width: float = 0.1) -> dict:
    """How spread out a landscape's fitness values are, in units of "levels".

    The Hill-number treatment applied to fitness rather than to substitutions:
    bin ``rel_wt`` at ``width`` dex and report the exponential of the Shannon
    entropy, i.e. the effective number of equally occupied brightness levels.
    A landscape whose genotypes are all either wild type or dark scores near 2
    however wide its nominal range.
    """
    y = fitness(landscape)
    bins = np.floor(y / width).astype(int)
    counts = np.bincount(bins - bins.min()).astype(float)
    counts = counts[counts > 0]
    p = counts / counts.sum()
    shannon = -float((p * np.log(p)).sum())
    return {'fitness_levels_occupied': int(len(counts)),
            'fitness_hill_q1': float(np.exp(shannon)),
            'fitness_shannon': shannon,
            'fitness_iqr': float(np.quantile(y, 0.75) - np.quantile(y, 0.25))}
