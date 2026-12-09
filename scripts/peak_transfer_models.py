"""Matched 6x6 transfer matrices: saved MLP versus CNN OHE and frozen-ESM CNN."""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import random
import shutil

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from scripts import peak_log_raw_brightness as original
from scripts.peak_rotation.common import ROOT, digest, read_csv, write_csv
from scripts import peak_selection_training as training
from scripts.peak_rotation.run import predict_cnn
from scripts.esm_benchmark.models import CNN_Jannis
from scripts.transfer_benchmark.models import AlignedOHECNN
from scripts.aubin_model import encode_sequences
from scripts.regression_metrics import metrics

RAW = Path('/data/users/akolchina/gfp_project/peak_transfer_models_seed42_44')
PUB = original.PUB
GROUPS = ['cgreGFP', 'cgre132', 'cgre1338', 'cgre4111', 'cgre9708', 'Minis']
MODELS = ['MLP', 'CNN_OHE', 'CNN_ESM']
ESM_MODEL = 'facebook/esm2_t30_150M_UR50D'
REVISION = 'a695f6045e2e32885fa60af20c13cb35398ce30c'
parent = original.rank.parent


def hashes():
    paths = ['scripts/peak_transfer_models.py', 'scripts/peak_selection_training.py',
             'scripts/peak_rotation/run.py', 'scripts/transfer_benchmark/models.py',
             'scripts/esm_benchmark/models.py', 'scripts/aubin_model.py', 'scripts/regression_metrics.py']
    return {f: digest(ROOT / f) for f in paths}


def protocol(d):
    p = json.loads((d / 'protocol.json').read_text())
    assert p['source_hashes'] == hashes()
    for name in ['records.csv', 'test_records.csv', 'mlp_reference.csv']:
        assert digest(d / name) == p['files'][name]
    return p


def prepare(d):
    if (d / 'protocol.json').exists():
        raise FileExistsError('Frozen protocol already exists')
    d.mkdir(parents=True, exist_ok=True)
    raw = json.loads((original.RAW / 'protocol.json').read_text())
    old = json.loads((parent.RAW / 'protocol.json').read_text())
    tasks = {t: s for t, s in old['tasks'].items()
             if s['tier'] == 1 and len(s['source_groups']) == 1 and s['source_groups'][0] in GROUPS}
    assert len(tasks) == 6
    tasks = dict(sorted(tasks.items(), key=lambda item: GROUPS.index(item[1]['source_groups'][0])))
    shutil.copy2(original.RAW / 'records.csv', d / 'records.csv')
    shutil.copy2(original.RAW / 'alignment.json', d / 'alignment.json')
    records = read_csv(d / 'records.csv')
    tests = [r for r in read_csv(original.RAW / 'test_records.csv') if parent.group(r['gene']) in GROUPS]
    write_csv(d / 'test_records.csv', tests)
    targets = list(dict.fromkeys(r['gene'] for r in tests))
    manifests = {}
    for task, spec in tasks.items():
        spec['targets'] = targets
        assert (spec['n_train'], spec['n_validation']) == (2508, 836)
        for seed in raw['seeds']:
            rel = Path('subsets') / task / f'{seed}.csv'
            source = original.RAW if task in raw['tasks'] else parent.RAW
            (d / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / rel, d / rel)
            manifests[str(rel)] = digest(d / rel)
            assert manifests[str(rel)] == (raw if source == original.RAW else old)['manifests'][str(rel)]
    shutil.copy2(PUB / 'per_seed_comparison.csv', d / 'mlp_reference.csv')
    reference = read_csv(d / 'mlp_reference.csv')
    assert len(reference) == 108
    expected = {(g, t, str(s)) for g in GROUPS for t in GROUPS for s in raw['seeds']}
    assert {(r['source'], r['test_gene'], r['seed']) for r in reference} == expected
    counts = Counter(parent.group(r['gene']) for r in tests)
    assert all(int(r['n_test']) == counts[r['test_gene']] for r in reference)
    p = dict(tasks=tasks, seeds=raw['seeds'], models=MODELS, cnn_settings=raw['cnn_settings'],
        mlp_settings=raw['mlp_settings'], manifests=manifests, source_hashes=hashes(),
        files={n: digest(d / n) for n in ['records.csv', 'test_records.csv', 'mlp_reference.csv']},
        original_raw_protocol_sha256=digest(original.RAW / 'protocol.json'),
        original_parent_protocol_sha256=digest(parent.RAW / 'protocol.json'),
        esm=dict(model=ESM_MODEL, revision=REVISION, layer=30, channels=640,
                 frozen=True, special_tokens='excluded', storage='float16', inference='float32'),
        test_counts=dict(counts),
        policy='Identical ordered train/validation manifests and frozen tests for all models. '
               'Peak/Minis training and validation use log10(raw brightness); WT and test labels unchanged. '
               'CNN targets standardized using training-only mean/SD, then predictions restored. '
               'CNN OHE and ESM share training settings and CNN topology except input channels. '
               'MLP retains its original recipe; architecture comparisons include training-recipe differences.')
    (d / 'protocol.json').write_text(json.dumps(p, indent=2) + '\n')
    audit(d)
    needed = {r['record_id'] for r in tests}
    for rel in manifests:
        needed.update(r['record_id'] for r in read_csv(d / rel))
    feature_rows = [dict(record_id=r['record_id'], gene=r['gene'], sequence=r['sequence'])
                    for r in records if r['record_id'] in needed]
    assert len(feature_rows) == len(needed) and all(len(r['sequence']) == 235 for r in feature_rows)
    write_csv(d / 'feature_records.csv', feature_rows)
    write_csv(d / 'jobs.csv', [dict(task=t, seed=s) for t in tasks for s in p['seeds']])
    for name in ['protocol.json', 'split_audit.csv', 'jobs.csv']:
        shutil.copy2(d / name, PUB / ('models_' + name))
    archive = PUB / 'SCALING_COMPARISON.md'
    if not archive.exists():
        shutil.copy2(PUB / 'REPORT.md', archive)
    write_report(p, complete=False)
    print(json.dumps(dict(cnn_fits=36, reused_mlp_fits=18, feature_sequences=len(feature_rows),
                          test_counts=counts)), flush=True)


def audit(d):
    p = protocol(d)
    parent.configure(d)
    parent.engine.audit(d)
    table = {r['record_id']: r for r in read_csv(d / 'records.csv')}
    for task in p['tasks']:
        for seed in p['seeds']:
            rows = read_csv(d / 'subsets' / task / f'{seed}.csv')
            seq = {role: {table[r['record_id']]['sequence'] for r in rows if r['role'] == role}
                   for role in ['train', 'validation']}
            assert len(seq['train']) == 2508 and len(seq['validation']) == 836
            assert seq['train'].isdisjoint(seq['validation'])
            assert all(table[r['record_id']]['split'] == r['role'] for r in rows)


def embed(d):
    from transformers import AutoModel, AutoTokenizer
    protocol(d)
    out = d / 'features'
    out.mkdir(exist_ok=True)
    if (out / 'complete.json').exists():
        verify_features(d)
        return
    rows = read_csv(d / 'feature_records.csv')
    needed = {r['record_id'] for r in read_csv(d / 'test_records.csv')}
    for rel in json.loads((d / 'protocol.json').read_text())['manifests']:
        needed.update(r['record_id'] for r in read_csv(d / rel))
    table = {r['record_id']: r for r in read_csv(d / 'records.csv')}
    assert len(rows) == len(needed) and {r['record_id'] for r in rows} == needed
    assert all(r['sequence'] == table[r['record_id']]['sequence'] for r in rows)
    x = np.lib.format.open_memmap(out / 'residue_embeddings.npy', mode='w+', dtype='float16', shape=(len(rows), 235, 640))
    remaining = set(range(len(rows)))
    cache_sources = []
    for gene in GROUPS[:-1]:
        cache = ROOT / 'esm_embeddings' / (gene + '_t30')
        meta = json.loads((cache / 'manifest.json').read_text())
        assert meta['model'] == ESM_MODEL and meta['revision'] == REVISION and meta['layer'] == 30
        assert meta['special_tokens'] == 'excluded' and meta['inference_dtype'] == 'float32'
        for name in ['records.csv', 'residue_embeddings.npy']:
            assert digest(cache / name) == meta['files'][name]
        old = read_csv(cache / 'records.csv')
        by_sequence = {r['sequence']: i for i, r in enumerate(old)}
        arr = np.load(cache / 'residue_embeddings.npy', mmap_mode='r')
        assert arr.shape == (len(old), 235, 640) and arr.dtype == np.float16
        copied = []
        for i in sorted(remaining):
            if rows[i]['sequence'] in by_sequence:
                x[i] = arr[by_sequence[rows[i]['sequence']]]
                copied.append(i)
        remaining.difference_update(copied)
        cache_sources.append(dict(directory=str(cache), manifest_sha256=digest(cache / 'manifest.json'), reused=len(copied)))
        print(f'{gene}: reused {len(copied)} features; {len(remaining)} missing', flush=True)
    if remaining:
        torch.set_num_threads(2)
        torch.manual_seed(42)
        torch.backends.cuda.matmul.allow_tf32 = False
        model = AutoModel.from_pretrained(ESM_MODEL, revision=REVISION, local_files_only=True,
                                         add_pooling_layer=False).eval().cuda()
        tokenizer = AutoTokenizer.from_pretrained(ESM_MODEL, revision=REVISION, local_files_only=True)
        assert model.config.num_hidden_layers == 30 and model.config.hidden_size == 640
        indices = sorted(remaining)
        with torch.inference_mode():
            for start in range(0, len(indices), 16):
                ix = indices[start:start + 16]
                tokens = tokenizer([rows[i]['sequence'] for i in ix], return_tensors='pt', padding=True,
                                   return_special_tokens_mask=True)
                valid = tokens['attention_mask'].bool() & ~tokens.pop('special_tokens_mask').bool()
                assert (valid.sum(1) == 235).all()
                result = model(**{k: v.cuda() for k, v in tokens.items()}).last_hidden_state.cpu()
                x[ix] = result[valid].reshape(len(ix), 235, 640).numpy().astype(np.float16)
                if start % 400 == 0:
                    print(f'New ESM features: {start}/{len(indices)}', flush=True)
    x.flush()
    for start in range(0, len(rows), 64):
        assert np.isfinite(x[start:start + 64]).all()
    meta = dict(protocol_sha256=digest(d / 'protocol.json'), records_sha256=digest(d / 'feature_records.csv'),
                feature_sha256=digest(out / 'residue_embeddings.npy'), shape=list(x.shape),
                newly_embedded=len(remaining), caches=cache_sources, model=ESM_MODEL, revision=REVISION)
    (out / 'complete.json').write_text(json.dumps(meta, indent=2) + '\n')


def verify_features(d):
    meta = json.loads((d / 'features/complete.json').read_text())
    assert meta['protocol_sha256'] == digest(d / 'protocol.json')
    assert meta['records_sha256'] == digest(d / 'feature_records.csv')
    assert meta['feature_sha256'] == digest(d / 'features/residue_embeddings.npy')
    return meta


class ESMRows:
    """Materialize just the requested batch, preserving manifest row order."""
    def __init__(self, d, rows):
        self.features = np.load(d / 'features/residue_embeddings.npy', mmap_mode='r')
        index = {r['record_id']: i for i, r in enumerate(read_csv(d / 'feature_records.csv'))}
        self.indices = np.asarray([index[r['record_id']] for r in rows])

    def __getitem__(self, indices):
        return torch.from_numpy(np.asarray(self.features[self.indices[indices]], dtype=np.float32))


def run(d, index, model_name):
    p = protocol(d)
    job = read_csv(d / 'jobs.csv')[index]
    task, seed = job['task'], int(job['seed'])
    folder = d / 'fits' / task / model_name / str(seed)
    if (folder / 'complete.json').exists():
        done = json.loads((folder / 'complete.json').read_text())
        assert done['protocol_sha256'] == digest(d / 'protocol.json')
        assert done['predictions_sha256'] == digest(folder / 'predictions.csv')
        return
    folder.mkdir(parents=True, exist_ok=True)
    table = {r['record_id']: r for r in read_csv(d / 'records.csv')}
    rel = f'subsets/{task}/{seed}.csv'
    assert digest(d / rel) == p['manifests'][rel]
    manifest = read_csv(d / rel)
    train = [table[r['record_id']] for r in manifest if r['role'] == 'train']
    val = [table[r['record_id']] for r in manifest if r['role'] == 'validation']
    tests = [table[r['record_id']] for r in read_csv(d / 'test_records.csv')]
    rows = train + val + tests
    ids = dict(train=np.arange(len(train)), validation=np.arange(len(train), len(train)+len(val)),
               test=np.arange(len(train)+len(val), len(rows)))
    y = np.asarray([float(r['target_log10']) for r in rows])
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    feature_meta = None
    if model_name == 'CNN_OHE':
        x = encode_sequences([r['sequence'] for r in rows], 235)
        model = AlignedOHECNN(235).cuda()
    else:
        feature_meta = verify_features(d)
        x = ESMRows(d, rows)
        model = CNN_Jannis(640).cuda()
    # Inference batch size affects memory only, not checkpoint selection policy.
    training.predict_cnn = lambda model, x, ix, device, center, scale: predict_cnn(
        model, x, ix, device, center, scale, batch_size=64)
    history, best, center, scale = training.train_cnn(model, x, y, ids, seed, 'cuda', p['cnn_settings'])
    pred = predict_cnn(model, x, ids['test'], 'cuda', center, scale, batch_size=64)
    validation = predict_cnn(model, x, ids['validation'], 'cuda', center, scale, batch_size=64)
    assert np.isfinite(pred).all() and np.isfinite(validation).all()
    ratio = float(np.std(validation) / max(np.std(y[ids['validation']]), 1e-12))
    write_csv(folder / 'predictions.csv', [dict(record_id=r['record_id'], gene=r['gene'],
              y_true=r['target_log10'], y_pred=float(q)) for r, q in zip(tests, pred)])
    write_csv(folder / 'history.csv', history)
    torch.save(dict(state_dict=model.cpu().state_dict(), center=center, scale=scale, best_epoch=best), folder / 'model.pt')
    done = dict(protocol_sha256=digest(d / 'protocol.json'), predictions_sha256=digest(folder / 'predictions.csv'),
                model_sha256=digest(folder / 'model.pt'), feature_manifest=feature_meta,
                qc=dict(best_epoch=best, epochs_run=len(history), validation_prediction_sd_ratio=ratio,
                        collapsed=ratio < .05), slurm_job_id=os.environ.get('SLURM_JOB_ID'))
    (folder / 'complete.json').write_text(json.dumps(done, indent=2) + '\n')


def write_report(p, complete, transfer_summary=None):
    lines = ['# Single-source transferability: MLP vs CNN OHE vs CNN ESM', '',
        'Status: complete — 18 reused MLP fits and 36 new CNN fits.' if complete else
        'Status: CNN experiments prepared for Slurm; MLP results are complete. CNN results remain pending.', '',
        '## Matched design', '',
        'Each model uses the same 6×6 matrix: cgre WT, cgre132, cgre1338, cgre4111, cgre9708, and pooled Minis as both training sources and frozen test landscapes. '
        '**2,508 training and 836 validation sequences per source; seeds 42–44.** Ordered training/validation manifests and test IDs match the existing MLP experiment. '
        'Minis remain one pooled group. All test sequences are excluded from training and validation, including across source names.', '',
        'Peaks and Minis use **log10(raw brightness)** for training/validation; test labels are unchanged. '
        'cgre WT retains its existing numerical labels, confirmed as original/raw by the data owner. '
        'Manually added WT controls remain excluded. Spearman is the primary comparison because it compares ranking across label scales.', '',
        '| Model | Input | Training |', '|---|---|---|',
        '| MLP | Positional one-hot | Existing fits: up to 30 epochs, patience 10, batch 32, LR 0.001 |',
        '| CNN OHE | 235 × 20 one-hot | Jannis CNN; AdamW, LR 0.0003, weight decay 0.0001, batch 64; 60–120 epochs, patience 20 after epoch 60 |',
        '| CNN ESM | 235 × 640 frozen residue ESM-2 features | Same CNN topology and training as CNN OHE, except input channels |', '',
        'ESM-2 uses `facebook/esm2_t30_150M_UR50D`, revision `'+REVISION+'`, layer 30, no special tokens or mean pooling. '
        'Embeddings are frozen, inferred in float32 and stored in float16. Cached features are reused only after checksum, model-revision and exact-sequence checks; missing features are extracted without labels.', '',
        'Both CNNs standardize targets using the training-only mean/SD and select checkpoints by source-validation MSE. '
        'No target test labels select checkpoints or hyperparameters. MLP-versus-CNN differences include the established training recipes; '
        'CNN OHE-versus-ESM compares representations under a shared recipe. CNN validation prediction SD below 5% of target SD blocks final publication for review.', '',
        '## Transferability matrices', '',
        'Rows are training sources; columns are test landscapes. Cells show mean ± sample SD across three seeds. '
        'Diagonals measure within-landscape prediction; off-diagonals measure transfer. Bold marks the best source within each test column, including the diagonal.', '']
    if complete:
        lines += ['![Model comparison](models_comparison_spearman.png)', '']
        for model in MODELS:
            lines += [f'### {model.replace("_", " ")}', '', f'![{model}](models_{model}_spearman.png)', '',
                      f'[PDF](models_{model}_spearman.pdf)', '']
        lines += ['## Paired changes versus MLP', '',
                  'Differences are paired by source, test landscape and seed; three seeds do not establish statistical significance.', '',
                  '![CNN OHE minus MLP](models_CNN_OHE_minus_MLP.png)', '',
                  '![CNN ESM minus MLP](models_CNN_ESM_minus_MLP.png)', '',
                  '## Transfer-only summary', '',
                  'Unweighted mean across the 30 off-diagonal cells is calculated within each seed, then summarized across seeds. Diagonal performance is excluded.', '',
                  '| Model | Mean transfer Spearman ± SD across seeds |', '|---|---:|']
        lines += [f"| {r['model']} | {r['mean']:.3f} ± {r['sd']:.3f} |" for r in transfer_summary]
    else:
        lines += ['### MLP — available', '', '![MLP Spearman](raw_spearman_column_best.png)', '',
                  '### CNN OHE and CNN ESM — pending', '', 'The three-model matrices and paired differences will be generated after all CNN jobs pass completion and validation checks.']
    lines += ['', '[Comparison protocol](models_protocol.json) · [Split audit](models_split_audit.csv)', '',
              '[Original MLP scaling analysis](SCALING_COMPARISON.md) · [Original MLP per-seed results](per_seed_comparison.csv)']
    if complete:
        lines += ['', '[All model per-seed scores](models_per_seed.csv) · [Means and SD](models_summary.csv) · '
                  '[Paired differences](models_paired_differences.csv) · [CNN training QC](models_training_qc.csv) · '
                  '[ESM provenance](models_esm_provenance.json)']
    (PUB / 'REPORT.md').write_text('\n'.join(lines) + '\n')


def finalize(d):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p = protocol(d)
    audit(d)
    feature_meta = verify_features(d)
    scores = [dict(model='MLP', source=r['source'], test_gene=r['test_gene'], seed=int(r['seed']),
                   n_test=int(r['n_test']), spearman=float(r['raw'])) for r in read_csv(d / 'mlp_reference.csv')]
    qc = []
    tests = read_csv(d / 'test_records.csv')
    table = {r['record_id']: r for r in read_csv(d / 'records.csv')}
    for task, spec in p['tasks'].items():
        for model in MODELS[1:]:
            for seed in p['seeds']:
                folder = d / 'fits' / task / model / str(seed)
                done = json.loads((folder / 'complete.json').read_text())
                assert done['protocol_sha256'] == digest(d / 'protocol.json')
                assert done['predictions_sha256'] == digest(folder / 'predictions.csv')
                assert not done['qc']['collapsed'], f'Collapsed CNN: {task}/{model}/{seed}'
                qc.append(dict(task=task, model=model, seed=seed, **done['qc']))
                pred = read_csv(folder / 'predictions.csv')
                assert Counter(r['record_id'] for r in pred) == Counter(r['record_id'] for r in tests)
                assert all(float(r['y_true']) == float(table[r['record_id']]['target_log10']) for r in pred)
                for gene in GROUPS:
                    a = [r for r in pred if parent.group(r['gene']) == gene]
                    score = metrics([float(r['y_true']) for r in a], [float(r['y_pred']) for r in a])['spearman']
                    assert np.isfinite(score)
                    scores.append(dict(model=model, source=spec['source_groups'][0], test_gene=gene,
                                       seed=seed, n_test=len(a), spearman=score))
    assert len(scores) == 324
    summary, paired = [], []
    for model in MODELS:
        for source in GROUPS:
            for target in GROUPS:
                vals = [r['spearman'] for r in scores if (r['model'], r['source'], r['test_gene']) == (model, source, target)]
                assert len(vals) == 3
                summary.append(dict(model=model, source=source, test_gene=target, mean=np.mean(vals), sd=np.std(vals, ddof=1)))
    lookup = {(r['model'], r['source'], r['test_gene'], r['seed']): r['spearman'] for r in scores}
    for model in MODELS[1:]:
        for source in GROUPS:
            for target in GROUPS:
                for seed in p['seeds']:
                    paired.append(dict(model=model, source=source, test_gene=target, seed=seed,
                        delta=lookup[model, source, target, seed] - lookup['MLP', source, target, seed]))
    write_csv(PUB / 'models_per_seed.csv', scores)
    write_csv(PUB / 'models_summary.csv', summary)
    write_csv(PUB / 'models_paired_differences.csv', paired)
    write_csv(PUB / 'models_training_qc.csv', qc)
    (PUB / 'models_esm_provenance.json').write_text(json.dumps(feature_meta, indent=2) + '\n')
    def panel(ax, values, title, limit=1, delta=False):
        vals = np.array([[values[s, t][0] for t in GROUPS] for s in GROUPS])
        im = ax.imshow(vals, cmap='PuOr', vmin=-limit, vmax=limit)
        ax.set_xticks(range(6), GROUPS, rotation=35, ha='right')
        ax.set_yticks(range(6), GROUPS)
        ax.set(xlabel='Frozen test landscape', ylabel='Training source', title=title)
        for i, source in enumerate(GROUPS):
            for j, target in enumerate(GROUPS):
                mean, sd = values[source, target]
                label = (f'{mean:+.3f}' if delta else f'{mean:.3f}') + f'\n± {sd:.3f}'
                ax.text(j, i, label, ha='center', va='center', color='black', fontsize=9,
                        fontweight='bold' if np.isclose(mean, vals[:, j].max(), atol=1e-12, rtol=0) else 'normal')
        return im
    fig, axes = plt.subplots(1, 3, figsize=(24, 8), layout='constrained')
    for model, ax in zip(MODELS, axes):
        values = {(r['source'], r['test_gene']): (r['mean'], r['sd']) for r in summary if r['model'] == model}
        im = panel(ax, values, model.replace('_', ' '))
        single, single_ax = plt.subplots(figsize=(10, 8), layout='constrained')
        single_im = panel(single_ax, values, model.replace('_', ' ') + ' · Spearman · seeds 42–44')
        single.colorbar(single_im, ax=single_ax)
        for ext in ['png', 'pdf']:
            single.savefig(PUB / f'models_{model}_spearman.{ext}', dpi=200)
        plt.close(single)
    fig.colorbar(im, ax=axes, shrink=.7)
    for ext in ['png', 'pdf']:
        fig.savefig(PUB / f'models_comparison_spearman.{ext}', dpi=200)
    plt.close(fig)
    for model in MODELS[1:]:
        values = {}
        for source in GROUPS:
            for target in GROUPS:
                vals = [r['delta'] for r in paired if (r['model'], r['source'], r['test_gene']) == (model, source, target)]
                values[source, target] = np.mean(vals), np.std(vals, ddof=1)
        fig, ax = plt.subplots(figsize=(10, 8), layout='constrained')
        im = panel(ax, values, model.replace('_', ' ') + ' − MLP · paired Spearman difference',
                   limit=max(.05, max(abs(v[0]) for v in values.values())), delta=True)
        fig.colorbar(im, ax=ax)
        for ext in ['png', 'pdf']:
            fig.savefig(PUB / f'models_{model}_minus_MLP.{ext}', dpi=200)
        plt.close(fig)
    transfer = []
    for model in MODELS:
        vals = [np.mean([r['spearman'] for r in scores if r['model'] == model and r['seed'] == seed
                        and r['source'] != r['test_gene']]) for seed in p['seeds']]
        transfer.append(dict(model=model, mean=np.mean(vals), sd=np.std(vals, ddof=1)))
    write_csv(PUB / 'models_transfer_summary.csv', transfer)
    write_report(p, complete=True, transfer_summary=transfer)
    print('Completed all 324 model/source/test/seed evaluations', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=['prepare', 'audit', 'embed', 'run', 'finalize'])
    ap.add_argument('--directory', type=Path, default=RAW)
    ap.add_argument('--index', type=int)
    ap.add_argument('--model', choices=MODELS[1:])
    args = ap.parse_args()
    if args.action == 'run':
        run(args.directory, args.index, args.model)
    else:
        globals()[args.action](args.directory)
