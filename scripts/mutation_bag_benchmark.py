"""Matched descriptor-bag versus positional OHE on the frozen six-landscape split.

No fluorescence is used to construct features. Neural arms share a training
recipe and output link; the set CNN explicitly changes topology to respect
permutation invariance. This is not a claim that the original CNN is unordered.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.linear_model import Ridge
from scripts import peak_transfer_models as base
from scripts.peak_rotation.common import read_csv, write_csv, digest, ROOT
from scripts.structure_model.descriptors import CACHE, ALPHABET
from scripts.structure_model.frames import load_references
from scripts.peak_selection_training import train_cnn
from scripts.peak_rotation.run import predict_cnn
from scripts.transfer_benchmark.models import AlignedOHECNN
from scripts.regression_metrics import metrics

RAW = Path('/data/users/akolchina/gfp_project/mutation_bag_benchmark')
PUB = ROOT / 'results/mutation_bag_benchmark'
ARMS = ['Linear_OHE', 'Linear_bag', 'MLP_OHE', 'MLP_bag', 'CNN_OHE', 'CNN_bag']


class Dense(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class BagCNN(nn.Module):
    """Pointwise convolutions, masked sum, then a nonlinear regression head."""
    def __init__(self, width):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(width, 64, 1), nn.ReLU(), nn.Conv1d(64, 64, 1), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(65, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        mask = x[:, :, -1:]
        h = self.conv(x[:, :, :-1].transpose(1, 2)).transpose(1, 2)
        pooled = (h * mask).sum(1)
        return self.head(torch.cat([pooled, mask.sum(1)], 1)).squeeze(-1)


def prepare():
    RAW.mkdir(parents=True, exist_ok=True)
    PUB.mkdir(parents=True, exist_ok=True)
    p = json.loads((base.RAW / 'protocol.json').read_text())
    files = [base.RAW / 'records.csv', base.RAW / 'test_records.csv', base.RAW / 'jobs.csv',
             CACHE / 'cgreGFP.npz', CACHE / 'manifest.json']
    files += [base.RAW / rel for rel in p['manifests']]
    files += [Path(__file__), ROOT / 'scripts/peak_selection_training.py', ROOT / 'scripts/structure_model/frames.py']
    protocol = dict(parent_protocol=digest(base.RAW / 'protocol.json'),
                    files={str(f): digest(f) for f in files}, settings=p['cnn_settings'], arms=ARMS,
                    seeds=[42, 43, 44], train=2508, validation=836,
                    policy='Frozen parent labels and splits; training-only scaling; source-only validation. '
                    'All mutations relative to cgre WT including peak-defining substitutions. '
                    'All neural arms use the parent CNN recipe and unrestricted linear output. '
                    'Ridge alpha=1 for both linear arms. No saturating link added.')
    path = RAW / 'protocol.json'
    if path.exists():
        assert json.loads(path.read_text()) == protocol, 'Frozen protocol changed'
    else:
        path.write_text(json.dumps(protocol, indent=2))
    (PUB / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    (PUB / 'REPORT.md').write_text('# Mutation descriptors versus one-hot encoding\n\nStatus: prepared.\n\n'
        'Six training landscapes × six frozen test landscapes; seeds 42–44. '
        '2,508 training and 836 source-validation records per fit. Same labels and IDs as '
        '[the CNN/MLP transfer benchmark](../peak_log_raw_brightness_seed42_44/REPORT.md).\n\n'
        'Linear and MLP compare positional OHE against summed structural/chemical mutation descriptors '
        'plus mutation count. The bag CNN applies shared 1×1 convolutions to mutations and sums masked '
        'outputs; it has no arbitrary mutation ordering. Its topology differs from the sequence CNN. '
        'All neural arms are retrained using the same CNN training recipe to separate encoding from '
        'training-duration effects. No saturating link is added.\n\n'
        'Descriptor scaling uses training mutations only. Missing structure features are zero-filled; '
        'all mutations remain represented by the mutation-count feature. WT has an empty bag.\n')
    print('Prepared 18 jobs, each comparing all six arms.')


def run(index, device):
    p = json.loads((RAW / 'protocol.json').read_text())
    assert all(digest(Path(f)) == h for f, h in p['files'].items())
    assert digest(base.RAW / 'protocol.json') == p['parent_protocol']
    job = read_csv(base.RAW / 'jobs.csv')[index]
    task, seed = job['task'], int(job['seed'])
    table = {r['record_id']: r for r in read_csv(base.RAW / 'records.csv')}
    manifest = read_csv(base.RAW / 'subsets' / task / f'{seed}.csv')
    train = [table[r['record_id']] for r in manifest if r['role'] == 'train']
    val = [table[r['record_id']] for r in manifest if r['role'] == 'validation']
    test = [table[r['record_id']] for r in read_csv(base.RAW / 'test_records.csv')]
    rows = train + val + test
    assert not ({r['sequence'] for r in train + val} & {r['sequence'] for r in test})
    ids = dict(train=np.arange(len(train)), validation=np.arange(len(train), len(train)+len(val)),
               test=np.arange(len(train)+len(val), len(rows)))
    y = np.array([float(r['target_log10']) for r in rows])
    ref = load_references()['cgreGFP']
    data = np.load(CACHE / 'cgreGFP.npz')
    tensor, valid = data['descriptors'], data['mask']
    encoded = np.array([[ALPHABET.index(a) for a in r['sequence']] for r in rows])
    assert encoded.shape[1] == len(ref) == 235
    changed = encoded != np.array([ALPHABET.index(a) for a in ref])[None, :]
    features = tensor[np.arange(235)[None, :], encoded].copy()
    covered = changed & valid[np.arange(235)[None, :], encoded]
    samples = features[ids['train']][covered[ids['train']]]
    center, scale = samples.mean(0), np.maximum(samples.std(0), 1e-6)
    features = ((features-center)/scale)*covered[:, :, None]
    max_mutations = int(changed.sum(1).max())
    bags = np.zeros((len(rows), max_mutations, features.shape[-1]+1), dtype=np.float32)
    for i in range(len(rows)):
        n = int(changed[i].sum())
        bags[i, :n, :-1] = features[i, changed[i]]
        bags[i, :n, -1] = 1
    pooled = bags.sum(1)
    ohe = np.eye(20, dtype=np.float32)[encoded].reshape(len(rows), -1)
    torch.set_num_threads(1)
    for arm in ARMS:
        folder = RAW / 'fits' / task / str(seed) / arm
        if (folder / 'complete.json').exists():
            done = json.loads((folder / 'complete.json').read_text())
            assert done['protocol'] == digest(RAW / 'protocol.json')
            assert done['predictions'] == digest(folder / 'predictions.csv')
            continue
        folder.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(seed); np.random.seed(seed)
        x = pooled if arm.endswith('bag') else ohe
        if arm.startswith('Linear'):
            xc, xs = x[ids['train']].mean(0), np.maximum(x[ids['train']].std(0), 1e-6)
            x = (x-xc)/xs
            model = Ridge(alpha=1, solver='lsqr').fit(x[ids['train']], y[ids['train']])
            pred = model.predict(x[ids['test']])
            import pickle
            with (folder / 'model.pkl').open('wb') as f:
                pickle.dump(dict(model=model, center=xc, scale=xs), f)
        else:
            if arm == 'CNN_bag':
                model, x = BagCNN(features.shape[-1]), bags
            elif arm == 'CNN_OHE':
                model, x = AlignedOHECNN(235), encoded
            else:
                model = Dense(x.shape[1])
            x = torch.from_numpy(x)
            model.to(device)
            history, best, yc, ys = train_cnn(model, x, y, ids, seed, device, p['settings'])
            pred = predict_cnn(model, x, ids['test'], device, yc, ys)
            write_csv(folder / 'history.csv', history)
            torch.save(dict(state=model.cpu().state_dict(), center=yc, scale=ys, best_epoch=best), folder / 'model.pt')
        assert np.isfinite(pred).all()
        np.savez(folder / 'descriptor_scaling.npz', center=center, scale=scale)
        write_csv(folder / 'predictions.csv', [dict(record_id=r['record_id'], gene=r['gene'],
                  y_true=float(r['target_log10']), y_pred=float(v)) for r, v in zip(test, pred)])
        (folder / 'complete.json').write_text(json.dumps(dict(protocol=digest(RAW / 'protocol.json'),
                  predictions=digest(folder / 'predictions.csv'))))


def finalize():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output = []
    for job in read_csv(base.RAW / 'jobs.csv'):
        task, seed = job['task'], int(job['seed'])
        parent = json.loads((base.RAW / 'protocol.json').read_text())
        source = parent['tasks'][task]['source_groups'][0]
        for arm in ARMS:
            folder = RAW / 'fits' / task / str(seed) / arm
            done = json.loads((folder / 'complete.json').read_text())
            assert done['protocol'] == digest(RAW / 'protocol.json')
            assert done['predictions'] == digest(folder / 'predictions.csv')
            rows = read_csv(folder / 'predictions.csv')
            for target in base.GROUPS:
                rr = [r for r in rows if base.parent.group(r['gene']) == target]
                output.append(dict(source=source, target=target, model=arm, seed=seed,
                                   **metrics([float(r['y_true']) for r in rr], [float(r['y_pred']) for r in rr])))
    write_csv(PUB / 'per_seed_metrics.csv', output)
    text = (PUB / 'REPORT.md').read_text().replace('Status: prepared.', 'Status: complete — 108 fits (18 matched splits × six arms).')
    text += '\n## Matched Spearman comparison\n\nCells are mean ± SD; best training source per test column is bold.\n'
    for arm in ARMS:
        a = np.array([[[r['spearman'] for r in output if r['model']==arm and r['source']==s and r['target']==t]
                       for t in base.GROUPS] for s in base.GROUPS])
        means, sd = a.mean(2), a.std(2, ddof=1)
        fig, ax = plt.subplots(figsize=(9,7), layout='constrained')
        im=ax.imshow(means, cmap='PuOr', vmin=-1, vmax=1)
        for i in range(6):
            for j in range(6):
                ax.text(j,i,f'{means[i,j]:.3f}\n±{sd[i,j]:.3f}',ha='center',va='center',color='black',
                        weight='bold' if means[i,j]==means[:,j].max() else 'normal')
        ax.set(xticks=range(6), xticklabels=base.GROUPS, yticks=range(6), yticklabels=base.GROUPS,
               title=arm+' · Spearman · 2,508 training · 3 seeds', xlabel='Test', ylabel='Train')
        fig.colorbar(im,ax=ax)
        for ext in ['png','pdf']: fig.savefig(PUB / f'{arm}.{ext}', dpi=220)
        plt.close(fig)
        text += f'\n### {arm}\n\n![{arm}]({arm}.png)\n'
    text += '\n[Per-seed metrics](per_seed_metrics.csv) · [Protocol](protocol.json)\n'
    (PUB / 'REPORT.md').write_text(text)


if __name__ == '__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('action',choices=['prepare','run','finalize'])
    ap.add_argument('--index',type=int); ap.add_argument('--device',default='cuda'); args=ap.parse_args()
    if args.action=='prepare': prepare()
    elif args.action=='run': run(args.index,args.device)
    else: finalize()
