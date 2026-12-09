"""Run every matched-transfer arm and write one row per fit and test landscape."""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

from scripts.peak_characterization import matched_transfer as MT
from scripts.peak_characterization.landscapes import load_all, MAIN
from scripts.structure_model import descriptors as D
from scripts.structure_model.extra_features import build_extra
from scripts.structure_model.frames import load_references

SEEDS = (42, 43, 44, 45, 46)
TARGETS = MAIN
SCALES = ('log_raw', 'rel_wt')
OUT = Path('/data/users/akolchina/gfp_project_peak_characterization')


def build_features(landscapes):
    base, masks, _ = D.build()
    extra, _ = build_extra(include_identity=False)
    tensor = np.concatenate([base['cgreGFP'], extra['cgreGFP']], axis=2)
    tensor = tensor * masks['cgreGFP'][:, :, None]
    length = len(load_references()['cgreGFP'])
    return MT.Features(landscapes, MAIN, tensor, masks['cgreGFP'], length), length


def main():
    torch.set_num_threads(4)
    start = time.time()
    landscapes = load_all()
    features, length = build_features(landscapes)
    labels = {scale: {name: np.array([getattr(r, scale)
                                      for r in landscapes[name].records])
                      for name in MAIN} for scale in SCALES}
    test, pool = {}, {}
    for name in MAIN:
        test[name], pool[name] = MT.holdout(landscapes[name])
    print(f'features built in {time.time() - start:.0f}s', flush=True)

    rows = []

    def run_fit(arm, scale, target, source, seed, train_idx, validation_idx, budget):
        y = labels[scale]
        common = dict(arm=arm, scale=scale, target=target, source=source, seed=seed,
                      n_train=len(train_idx), budget=budget)
        for model_name, use_positions in (('ours', True), ('ours_descr', False)):
            model, design = MT.fit_ours(features, source, train_idx, validation_idx,
                                        y, use_positions)
            prediction = model.predict(design(target, test[target]))
            rows.append({**common, 'model': model_name,
                         'n_params': model.n_parameters,
                         **MT.evaluate(y[target][test[target]], prediction)})
        net = MT.fit_mlp(features, source, train_idx, validation_idx, y, length, seed)
        prediction = MT.predict_mlp(net, features, target, test[target])
        rows.append({**common, 'model': 'mlp_small',
                     'n_params': sum(p.numel() for p in net.parameters()),
                     **MT.evaluate(y[target][test[target]], prediction)})

    # --- arm: random, equal size only.  One fit per source serves every target.
    for scale in SCALES:
        for source in MAIN:
            for seed in SEEDS:
                rng = np.random.default_rng(1000 + seed)
                p = pool[source].copy()
                rng.shuffle(p)
                need = 2508 + 836
                if len(p) < need:
                    cut = int(len(p) * 2508 / need)
                    train_idx, validation_idx = p[:cut], p[cut:]
                else:
                    train_idx, validation_idx = p[:2508], p[2508:need]
                for target in TARGETS:
                    run_fit('random', scale, target, source, seed,
                            train_idx, validation_idx, 2508)
            print(f'  random {scale} {source} ({time.time() - start:.0f}s)', flush=True)

    # --- arms: load- and fitness-matched across all sources at once.
    for arm, key_builder, scales in (
            ('load', lambda t: MT.load_keys(landscapes, MAIN), SCALES),
            ('fitness', lambda t: MT.fitness_keys(landscapes, MAIN), ('log_raw',))):
        for target in TARGETS:
            sources = [s for s in MAIN if s != target]
            keys = key_builder(target)
            for seed in SEEDS:
                matched = MT.match(keys, {s: pool[s] for s in sources}, seed=seed)
                if not matched:
                    continue
                budget = len(next(iter(matched.values())))
                for scale in scales:
                    for source in sources:
                        train_idx, validation_idx = MT.split_train_validation(
                            matched[source], seed)
                        run_fit(arm, scale, target, source, seed,
                                train_idx, validation_idx, budget)
            print(f'  {arm} target={target} ({time.time() - start:.0f}s)', flush=True)

    # --- arm: distance-matched, pairwise against natural cgreGFP.
    # Pooled Minis is excluded as a target: it has eleven wild types, so
    # "distance to the target's wild type" is not defined for it.
    for target in TARGETS:
        if target in ('cgreGFP', 'Minis'):
            continue
        keys = MT.distance_keys(landscapes, MAIN, target)
        for other in [s for s in MAIN if s not in (target, 'cgreGFP')]:
            pair = {'cgreGFP': pool['cgreGFP'], other: pool[other]}
            probe = MT.match(keys, pair, seed=42, budget=2508)
            if not probe or len(next(iter(probe.values()))) < MT.MIN_BUDGET:
                size = len(next(iter(probe.values()))) if probe else 0
                rows.append({'arm': 'distance', 'scale': 'log_raw', 'target': target,
                             'source': other, 'seed': -1, 'model': 'infeasible',
                             'n_train': size, 'budget': size, 'n_params': 0,
                             'spearman': '', 'r2': '', 'pearson': ''})
                continue
            for seed in SEEDS:
                matched = MT.match(keys, pair, seed=seed, budget=2508)
                budget = len(next(iter(matched.values())))
                for source in pair:
                    train_idx, validation_idx = MT.split_train_validation(
                        matched[source], seed)
                    run_fit('distance', 'log_raw', target, source, seed,
                            train_idx, validation_idx, budget)
        print(f'  distance target={target} ({time.time() - start:.0f}s)', flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'per_run_matched_transfer.csv'
    fields = ['arm', 'scale', 'target', 'source', 'seed', 'model', 'n_train',
              'budget', 'n_params', 'spearman', 'r2', 'pearson']
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, '') for k in fields})
    print(f'wrote {len(rows)} rows to {path} in {time.time() - start:.0f}s')


if __name__ == '__main__':
    sys.exit(main())
