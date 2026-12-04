"""Evaluate the expanded RQ1 checkpoints on held-out black dots of three species.

No fitting: retains the 17 frozen cgre black-dot tests and adds the 60 amac
and 108 pplu records, after excluding any overlap with the original dataset.
Condor PRE deferral waits for the parent experiment's finalizer.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

from scripts import peak_matrix_expanded as parent
from scripts.peak_rotation.common import read_csv, write_csv, digest, ROOT

RAW = parent.RAW / 'black_dot_all_species'
PUB = parent.PUB / 'black_dot_all_species'
NEW = ['amac_black_dots', 'pplu_black_dots', 'All black dots']
TESTS = ['cgreGFP', *parent.previous.PEAKS, 'cgre_black_dots', *NEW,
         'Minis', 'avGFP', 'amacGFP', 'ppluGFP']
NAMES = {'cgre_black_dots': 'Black cgre', 'amac_black_dots': 'Black amac', 'pplu_black_dots': 'Black pplu'}


def prepare():
    if (RAW / 'protocol.json').exists():
        raise FileExistsError('Frozen evaluation already prepared')
    old = read_csv(parent.RAW / 'records.csv')
    known = {r['sequence'] for r in old}
    inputs = read_csv(parent.base.BLACK)
    additions = []
    for r in inputs:
        if r['gene'] not in ['amac', 'pplu']:
            continue
        seq = r['full_seq'].rstrip('*')
        if seq in known:
            raise ValueError(f"Black-dot sequence overlaps parent records: {r['gene']}")
        known.add(seq)
        additions.append(dict(record_id=r['gene'] + '_black_dots:' + hashlib.sha256(seq.encode()).hexdigest(),
            gene={'amac': 'amacGFP', 'pplu': 'ppluGFP'}[r['gene']],
            test_group=r['gene'] + '_black_dots', sequence=seq, target_log10=float(r['rescaled'])))
    assert Counter(r['test_group'] for r in additions) == {'amac_black_dots': 60, 'pplu_black_dots': 108}
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / 'condor').mkdir(exist_ok=True)
    write_csv(RAW / 'additional_tests.csv', additions)
    protocol = dict(parent_protocol_sha256=digest(parent.RAW / 'protocol.json'),
        black_data_sha256=digest(parent.base.BLACK), tests_sha256=digest(RAW / 'additional_tests.csv'),
        code_sha256=digest(Path(__file__)), tests=TESTS,
        counts={'cgre_black_dots': 17, 'amac_black_dots': 60, 'pplu_black_dots': 108, 'All black dots': 185})
    (RAW / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    PUB.mkdir(parents=True, exist_ok=True)
    (PUB / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    (PUB / 'REPORT.md').write_text(
        '# RQ1: black-dot tests across three species\n\nStatus: prepared.\n\n'
        'Same MLP checkpoints, five seeds, training mixtures and budgets as the '
        '[expanded RQ1 experiment](../REPORT.md). No additional training.\n\n'
        '| Test | Held-out sequences |\n|---|---:|\n| Black cgre | 17 |\n'
        '| Black amac | 60 |\n| Black pplu | 108 |\n| All black dots (pooled) | 185 |\n\n'
        'The amac/pplu black dots are absent from every parent dataset record. Fitness is the '
        '`rescaled` experimental column. The cgre test retains its original 17 held-out records; '
        'training/validation cgre black dots are excluded from evaluation.\n\n'
        'The pooled score is calculated over all 185 predictions, not the mean of three species scores. '
        'It is affected by differences between species and their unequal counts; separate species columns '
        'are provided alongside it. Every training row uses the same tests.\n\n'
        'PNG/PDF matrices retain all existing test columns, with three new columns: Black amac, '
        'Black pplu and All black dots. Cells show mean ± SD, with black text and bold column leaders.\n')


def ready():
    report = parent.PUB / 'REPORT.md'
    if not report.exists() or 'Status: complete.' not in report.read_text():
        return False
    return (parent.PUB / 'per_seed_metrics.csv').exists()


def evaluate():
    import numpy as np
    import torch
    from scripts.regression_metrics import metrics
    p = json.loads((RAW / 'protocol.json').read_text())
    assert p['parent_protocol_sha256'] == digest(parent.RAW / 'protocol.json')
    assert p['tests_sha256'] == digest(RAW / 'additional_tests.csv')
    assert p['code_sha256'] == digest(Path(__file__))
    assert ready(), 'Parent finalizer must finish first'
    parent.configure(parent.RAW)
    pp = json.loads((parent.RAW / 'protocol.json').read_text())
    tests = read_csv(RAW / 'additional_tests.csv')
    x = parent.engine.encode_aligned(tests, None)
    torch.set_num_threads(1)
    rows = read_csv(parent.PUB / 'per_seed_metrics.csv')
    provenance = []
    for task, spec in pp['tasks'].items():
        for seed in pp['seeds']:
            folder = parent.RAW / 'fits' / task / 'mlp_small' / str(seed)
            done = json.loads((folder / 'complete.json').read_text())
            assert done['protocol_sha256'] == digest(parent.RAW / 'protocol.json')
            checkpoint = Path(done.get('reused_checkpoint', str(folder / 'model.pt')))
            chash = digest(checkpoint)
            if 'checkpoint_sha256' in done:
                assert chash == done['checkpoint_sha256']
            out = RAW / 'predictions' / task / f'{seed}.csv'
            meta = out.with_suffix('.json')
            if out.exists() and meta.exists():
                m = json.loads(meta.read_text())
                assert m['checkpoint_sha256'] == chash and m['protocol_sha256'] == digest(RAW / 'protocol.json')
                assert m['predictions_sha256'] == digest(out)
                preds = read_csv(out)
            else:
                model = parent.engine.AlignedModel(235, 'mlp_small')
                model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=False)['state_dict'])
                y = parent.engine.predict_encoded(model, x).numpy()
                assert np.isfinite(y).all()
                preds = [dict(record_id=r['record_id'], gene=r['test_group'],
                         y_true=r['target_log10'], y_pred=float(q)) for r, q in zip(tests, y)]
                assert done['predictions_sha256'] == digest(folder / 'predictions.csv')
                preds += [r for r in read_csv(folder / 'predictions.csv') if r['gene'] == 'cgre_black_dots']
                assert Counter(r['gene'] for r in preds) == {'cgre_black_dots': 17, 'amac_black_dots': 60, 'pplu_black_dots': 108}
                write_csv(out, preds)
                meta.write_text(json.dumps(dict(checkpoint_sha256=chash,
                    protocol_sha256=digest(RAW / 'protocol.json'), predictions_sha256=digest(out))) + '\n')
            provenance.append(dict(task=task, seed=seed, checkpoint=str(checkpoint), checkpoint_sha256=chash))
            for gene in NEW:
                a = preds if gene == 'All black dots' else [r for r in preds if r['gene'] == gene]
                rows.append(dict(task=task, tier=spec['tier'], label=spec['label'], seed=seed, test_gene=gene,
                    **metrics([float(r['y_true']) for r in a], [float(r['y_pred']) for r in a])))
        print(task, 'evaluated', flush=True)
    write_csv(PUB / 'per_seed_metrics.csv', rows)
    write_csv(PUB / 'checkpoint_provenance.csv', provenance)
    summary = []
    indexed = defaultdict(list)
    for r in rows:
        indexed[r['task'], r['test_gene']].append(r)
    for task, spec in pp['tasks'].items():
        for gene in TESTS:
            for metric in ['spearman', 'pearson', 'r2']:
                vals = [float(r[metric]) for r in indexed[task, gene]]
                assert len(vals) == 5
                summary.append(dict(task=task, tier=spec['tier'], test_gene=gene, metric=metric,
                                    mean=np.mean(vals), sd=np.std(vals, ddof=1)))
    write_csv(PUB / 'summary.csv', summary)
    plot(pp, summary)
    report = PUB / 'REPORT.md'
    s = report.read_text().split('\n## Matrices\n')[0].replace('Status: prepared.', 'Status: complete.').replace('Status: submitted.', 'Status: complete.')
    s += '\n[Per-seed metrics](per_seed_metrics.csv) · [Mean and SD](summary.csv)\n\n## Matrices\n'
    for tier in [1, 2, 3]:
        s += f'\n### Matrix {tier}\n\n![Spearman](matrix_{tier}_spearman.png)\n\n[Pearson](matrix_{tier}_pearson.png) · [R²](matrix_{tier}_r2.png) · [PDF](matrix_{tier}_spearman.pdf)\n'
    report.write_text(s)


def plot(p, summary):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    plt.rcParams.update({'font.size': 11, 'pdf.fonttype': 42})
    cmap = LinearSegmentedColormap.from_list('pink_blue', ['#BD4386', '#FAF8FA', '#2675AE'])
    for tier in [1, 2, 3]:
        names = [t for t, s in p['tasks'].items() if s['tier'] == tier]
        for metric in ['spearman', 'pearson', 'r2']:
            lookup = {(r['task'], r['test_gene']): r for r in summary if r['metric'] == metric}
            vals = np.array([[lookup[t, g]['mean'] for g in TESTS] for t in names])
            rounded = np.round(vals, 2)
            best = rounded == np.nanmax(rounded, axis=0)
            fig, ax = plt.subplots(figsize=(33, len(names) * .44 + 2.5), layout='constrained')
            im = ax.imshow(vals, cmap=cmap, vmin=-1, vmax=1, aspect='auto')
            ax.set_xticks(range(len(TESTS)), [NAMES.get(g, g) for g in TESTS])
            ax.xaxis.tick_top()
            ax.set_yticks(range(len(names)), [p['tasks'][t]['label'] for t in names])
            ax.set_ylabel('Training sources')
            for i, t in enumerate(names):
                for j, g in enumerate(TESTS):
                    r = lookup[t, g]
                    ax.text(j, i, f"{r['mean']:.2f} ± {r['sd']:.3f}", ha='center', va='center',
                            color='black', fontweight='bold' if best[i, j] else 'normal', fontsize=10)
            ax.set_title(f"MLP · {metric} · {p['tiers'][str(tier)]['n_train']:,} training sequences\nMean ± SD across five seeds", pad=25)
            fig.colorbar(im, ax=ax, shrink=.5)
            for ext in ['png', 'pdf']:
                fig.savefig(PUB / f'matrix_{tier}_{metric}.{ext}', dpi=180, bbox_inches='tight')
            plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'ready', 'evaluate'])
    a = parser.parse_args()
    if a.action == 'prepare':
        prepare()
    elif a.action == 'ready':
        sys.exit(0 if ready() else 75)
    else:
        evaluate()
