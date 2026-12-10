"""Fit one (target, source combination, seed) of the structural-feature global epistasis model."""
import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import platform
import random
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from scripts.ortholog_holdout.run import load_partitions
from scripts.regression_metrics import metrics
from . import model as M
from .common import GENES, MODEL, DATA, digest, implementation_sources, write_csv
from .features import token_features


def fit_job(partitions, alignment, sources, seed, lambdas, steps=3000):
    """Fit every lambda, keep the best on source validation, predict validation and test rows."""
    rows, ids = [], {}
    for name, records in partitions.items():
        ids[name] = np.arange(len(rows), len(rows) + len(records)); rows.extend(records)
    aligned, _ = M.tokenise(rows, alignment['mapping'])
    # a substitution carried by several proteins is described with the first one's structure, by gene name
    # (deterministic and independent of row order, so re-running on a shuffled partition picks the same owner)
    _, owner = M.tokenise(sorted(rows, key=lambda row: row['gene']), alignment['mapping'])
    design, tokens = M.design(aligned)
    features = token_features(tokens, owner, alignment['length'])
    site, n_site = M.site_index(tokens)
    y = np.array([float(row['target_log10']) for row in rows])
    y[ids['test']] = np.nan  # any use of a target label in fitting now fails loudly
    gi = np.array([sources.index(row['gene']) if row['gene'] in sources else 0 for row in rows])
    mask = {name: np.isin(np.arange(len(rows)), index) for name, index in ids.items()}
    fits, history = [], []
    for lam in lambdas:
        fitted, _, info = M.fit(design, y, gi, mask['train'], mask['validation'], len(sources), features, lam=lam,
                                balance=0.0, seed=seed, site=site, n_site=n_site, steps=steps)
        fits.append((info['val_mean_r2'], lam, fitted))
        history.append(dict(lam=lam, val_mean_r2=info['val_mean_r2'], best_round=info['best_round']))
    _, lam, fitted = max(fits, key=lambda fit: fit[0])
    for row in history: row['chosen'] = int(row['lam'] == lam)
    # validation rows use their own source's head, test rows the mean of the heads (the target has none)
    with torch.no_grad():
        own = fitted(M.to_torch_sparse(design[ids['validation']]), torch.tensor(gi[ids['validation']])).numpy()
    predictions = dict(validation=own, test=M.predict(fitted, design[ids['test']]))
    return fitted, predictions, history, lam, rows, ids


def run(args):
    started = time.perf_counter(); directory = args.directory
    out = directory / 'fits' / args.target / args.condition / f'seed{args.seed}' / MODEL
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'run.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = json.loads((directory / 'protocol.json').read_text()); sources = implementation_sources()
        if sources != protocol['implementation_hashes'] or digest(DATA) != protocol['dataset_sha256']:
            raise ValueError('Implementation or dataset changed after freeze')
        if args.condition not in protocol['conditions'][args.target] or args.seed not in protocol['seeds']:
            raise ValueError('Unplanned experiment')
        protocol_hash = digest(directory / 'protocol.json')
        if (out / 'metrics.json').exists():
            assert json.loads((out / 'metrics.json').read_text())['protocol_sha256'] == protocol_hash; return
        random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
        torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
        partitions = load_partitions(directory, args.target, args.condition, args.seed, protocol)
        if digest(directory / 'alignment.json') != protocol['alignment_sha256']: raise ValueError('Changed alignment')
        alignment = json.loads((directory / 'alignment.json').read_text())
        fit_started = time.perf_counter()
        with threadpool_limits(limits=1):
            fitted, predictions, history, lam, rows, ids = fit_job(
                partitions, alignment, args.condition.split('+'), args.seed, protocol['lambdas'])
        fit_seconds = time.perf_counter() - fit_started
        y = {name: np.array([float(rows[i]['target_log10']) for i in ids[name]]) for name in predictions}
        write_csv(out / 'history.csv', history)
        write_csv(out / 'predictions.csv', [dict(record_id=rows[i]['record_id'], gene=rows[i]['gene'], partition=part,
            y_true=float(y[part][k]), y_pred=float(pred)) for part, values in predictions.items()
            for k, (i, pred) in enumerate(zip(ids[part], values))])
        torch.save(dict(model=MODEL, state_dict={k: v.detach().cpu() for k, v in fitted.state_dict().items()},
                        lam=lam, target=args.target, condition=args.condition, seed=args.seed,
                        protocol_sha256=protocol_hash), out / 'model.pt')
        report = dict(target=args.target, condition=args.condition, model=MODEL, seed=args.seed, lam=lam,
            metrics={name: metrics(y[name], values) for name, values in predictions.items()},
            counts={name: dict(Counter(row['gene'] for row in records)) for name, records in partitions.items()},
            fit_seconds=fit_seconds, elapsed_seconds=time.perf_counter() - started, host=platform.node(),
            protocol_sha256=protocol_hash, implementation_hashes=sources,
            predictions_sha256=digest(out / 'predictions.csv'), model_sha256=digest(out / 'model.pt'))
        temp = out / 'metrics.json.tmp'; temp.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        temp.replace(out / 'metrics.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--target', choices=GENES, required=True); parser.add_argument('--condition', required=True)
    parser.add_argument('--seed', type=int, required=True); run(parser.parse_args())


if __name__ == '__main__': main()
