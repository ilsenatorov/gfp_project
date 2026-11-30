"""Source-selection transfer study: prepare, run, audit and finalize.

Reuses extended-transfer fitting and frozen partitions. No target labels enter
selection. Distance means positional amino-acid Hamming distance to a reference.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import gaussian_kde
from scipy.signal import find_peaks
from scripts import extended_peak_transfer as base
from scripts.peak_rotation.common import ROOT, DATA, PEAKS, digest, read_csv, write_csv
from scripts.prepare_data import read_fasta
from scripts.peak_selection_training import train_cnn

RAW = Path('/data/users/akolchina/gfp_project/peak_selection_transfer_seed42_46')
OLD = Path('/data/users/akolchina/gfp_project/extended_peak_transfer_seed42_46')
PUB = ROOT / 'results/peak_selection_transfer_seed42_46'
REFS = ROOT / 'data/raw/fasta_sequences/protein_seqs.fa'
CONDITIONS = ['wt_random', 'wt_nearest', 'other_random', 'other_nearest', 'other_stratified', 'self_random']
LABELS = ['WT: random', 'WT: nearest', 'Other: random', 'Other: nearest', 'Other: nearest + strata', 'Same peak: random']
original_hashes = base.hashes


def hashes():
    return {**original_hashes(), **{s: digest(ROOT/'scripts'/s) for s in
        ['peak_selection_transfer.py', 'peak_selection_training.py', 'prepare_data.py']}}


def source_map():
    return {f'{p}__{c}': (['cgreGFP'] if c.startswith('wt') else
            [p] if c.startswith('self') else [g for g in PEAKS if g != p])
            for p in PEAKS for c in CONDITIONS}


def threshold(values):
    """Source-training KDE valley; Otsu variance split if no clear valley exists.

These are statistical low/high strata, not a biological functionality threshold.
    """
    y = np.asarray(values, float)
    grid = np.linspace(y.min(), y.max(), 1024)
    density = gaussian_kde(y)(grid)
    modes, _ = find_peaks(density, prominence=.05*density.max())
    if len(modes) >= 2:
        a, b = sorted(sorted(modes, key=lambda i: density[i], reverse=True)[:2])
        k = a + np.argmin(density[a:b+1])
        if density[k] < .8*min(density[a], density[b]):
            return float(grid[k]), 'KDE valley'
    bins, edges = np.histogram(y, bins=256)
    mids = (edges[:-1]+edges[1:])/2
    w = np.cumsum(bins); sums = np.cumsum(bins*mids)
    valid = (w[:-1] > 0) & (w[:-1] < w[-1])
    score = np.full(255, -np.inf)
    score[valid] = (sums[-1]*w[:-1][valid]-sums[:-1][valid]*w[-1])**2 / (w[:-1][valid]*(w[-1]-w[:-1][valid]))
    return float(edges[np.argmax(score)+1]), 'Otsu source-training split'


def ordered_nearest(pool, reference, seed, stratify=False):
    """Randomize equal-distance ties; optionally interleave nearest class lists.

Interleaving keeps every prefix within one record of the source low/high ratio.
    """
    rng = np.random.default_rng(seed)
    ranked = [pool[i] for i in rng.permutation(len(pool))]
    ranked.sort(key=lambda r: sum(a != b for a,b in zip(r['sequence'], reference)))
    if not stratify:
        return ranked, None
    t, method = threshold([float(r['target_log10']) for r in pool])
    groups = [[r for r in ranked if (float(r['target_log10']) > t) == high] for high in [False, True]]
    fraction = len(groups[1])/len(pool)
    result, count = [], [0, 0]
    for k in range(1, len(pool)+1):
        high = int(round(k*fraction) > count[1])
        result.append(groups[high][count[high]]); count[high] += 1
    return result, dict(threshold=t, method=method, high_fraction=fraction)


def prepare(directory):
    if (directory/'protocol.json').exists(): raise FileExistsError('Frozen protocol exists')
    old = json.loads((OLD/'protocol.json').read_text())
    assert old['dataset_sha256'] == digest(DATA)
    table = {r['record_id']: r for r in read_csv(DATA)}
    refs = {g:s.rstrip('*') for g,s in read_fasta(REFS).items()}
    assert all(len(refs[g]) == 235 for g in PEAKS)
    directory.mkdir(parents=True, exist_ok=True); (directory/'condor').mkdir(exist_ok=True)
    manifests, diagnostics = {}, []
    for source, genes in source_map().items():
        peak, condition = source.split('__')
        legacy = 'wt' if condition.startswith('wt') else peak if condition.startswith('self') else 'other_'+peak
        for seed in old['seeds']:
            orders, strata = {}, {}
            for g in genes:
                pool = [r for r in table.values() if r['gene']==g and r['split']=='train']
                assert all(len(r['sequence']) == 235 for r in pool)
                orders[g], strata[g] = ordered_nearest(pool, refs[peak], seed*100+base.GENES.index(g), condition.endswith('stratified'))
            for n in old['sizes']:
                legacy_path = OLD/'subsets'/legacy/f'{seed}_{n}.csv'
                assert digest(legacy_path) == old['manifests'][str(legacy_path.relative_to(OLD))]
                previous = read_csv(legacy_path)
                selected = previous if condition.endswith('random') else [r for r in previous if r['split']=='validation'] + [dict(record_id=r['record_id'], gene=g, split='train') for g,b in zip(genes,base.allocation(n,len(genes))) for r in orders[g][:b]]
                path = directory/'subsets'/source/f'{seed}_{n}.csv'; write_csv(path, selected)
                manifests[str(path.relative_to(directory))] = digest(path)
                for g in genes:
                    train = [table[r['record_id']] for r in selected if r['split']=='train' and r['gene']==g]
                    diagnostics.append(dict(source=source, gene=g, seed=seed, n_train=n, count=len(train), mean_distance=np.mean([sum(a!=b for a,b in zip(r['sequence'],refs[peak])) for r in train]), strata=json.dumps(strata[g])))
    write_csv(directory/'test_records.csv',read_csv(OLD/'test_records.csv'))
    p = {**old, 'sources':source_map(), 'source_hashes':hashes(), 'manifests':manifests,
         'reference_sha256':digest(REFS), 'reference_sequences':{g:refs[g] for g in PEAKS},
         'cnn_settings':dict(epochs=100,min_epochs=30,patience=20,batch_size=64,lr=.0003,weight_decay=.0001),
         'selection':'Hamming distance to target reference only; per-source-peak quotas; source-training low/high proportions; seeded ties; no target labels.'}
    (directory/'protocol.json').write_text(json.dumps(p,indent=2)+'\n')
    write_csv(directory/'selection_diagnostics.csv',diagnostics)
    audit(directory)
    nodes, lines = [], []
    for source in p['sources']:
        for model in base.MODELS:
            for seed in p['seeds']:
                node=f'FIT_{len(nodes):03d}'; nodes.append(node); gpu=int(model.startswith('CNN'))
                lines += [f'JOB {node} condor/peak_selection_transfer.sub',f'VARS {node} directory="{directory}" source="{source}" model="{model}" seed="{seed}" gpu="{gpu}" memory="{10 if gpu else 6}GB" device="{"cuda" if gpu else "cpu"}"',f'CATEGORY {node} {"GPU" if gpu else "CPU"}']
    lines += ['JOB FINAL condor/peak_selection_finalize.sub',f'VARS FINAL directory="{directory}"','PARENT '+' '.join(nodes)+' CHILD FINAL','MAXJOBS GPU 20','MAXJOBS CPU 40']
    (ROOT/'condor/peak_selection_transfer.dag').write_text('\n'.join(lines)+'\n')
    PUB.mkdir(parents=True,exist_ok=True)
    (PUB/'protocol.json').write_text(json.dumps(p,indent=2)+'\n')
    write_csv(PUB/'selection_diagnostics.csv',diagnostics)
    print(f'Prepared {len(nodes)} jobs, {len(nodes)*len(p["sizes"])} fits',flush=True)


def audit(directory):
    p=json.loads((directory/'protocol.json').read_text()); table={r['record_id']:r for r in read_csv(DATA)}
    tests={r['record_id'] for r in read_csv(directory/'test_records.csv')}
    assert digest(directory/'test_records.csv') == p['tests_sha256']
    for source,genes in p['sources'].items():
        for seed in p['seeds']:
            prior=set(); valid=None
            for n in p['sizes']:
                path=directory/'subsets'/source/f'{seed}_{n}.csv'; assert digest(path)==p['manifests'][str(path.relative_to(directory))]
                rows=read_csv(path); tr={r['record_id'] for r in rows if r['split']=='train'}; va={r['record_id'] for r in rows if r['split']=='validation'}
                assert len(tr)==n and len(va)==p['n_validation'] and prior<=tr
                assert not (tr & va or (tr|va)&tests)
                assert all(table[r['record_id']]['split']==r['split'] and table[r['record_id']]['gene'] in genes for r in rows)
                assert valid is None or va==valid
                prior,valid=tr,va
    print('Audit passed: nested training, fixed source validation, frozen disjoint tests',flush=True)


def finalize(directory):
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p=json.loads((directory/'protocol.json').read_text()); rows=[]
    for source in p['sources']:
        peak,condition=source.split('__')
        for model in base.MODELS:
            for seed in p['seeds']:
                for n in p['sizes']:
                    out=directory/'fits'/source/model/str(seed)/str(n)
                    c=json.loads((out/'complete.json').read_text())
                    assert c['protocol_sha256']==digest(directory/'protocol.json') and c['prediction_sha256']==digest(out/'predictions.csv')
                    predictions=read_csv(out/'predictions.csv')
                    assert {r['record_id'] for r in predictions}=={r['record_id'] for r in read_csv(directory/'test_records.csv')}
                    data=[r for r in predictions if r['gene']==peak]
                    rows.append(dict(peak=peak,condition=condition,model=model,seed=seed,n_train=n,**base.metrics([float(r['y_true']) for r in data],[float(r['y_pred']) for r in data])))
    df=pd.DataFrame(rows); df.to_csv(PUB/'per_seed_metrics.csv',index=False)
    summary=df.groupby(['peak','condition','model','n_train'])[['pearson','spearman','r2']].agg(['mean','std'])
    summary.to_csv(PUB/'summary.csv')
    for n in p['sizes']:
        for metric in ['pearson','spearman','r2']:
            fig,axes=plt.subplots(2,2,figsize=(17,10),sharey=True)
            for ax,peak in zip(axes.flat,PEAKS):
                for j,model in enumerate(base.MODELS):
                    stats=[summary.loc[(peak,c,model,n),metric] for c in CONDITIONS]
                    ax.bar(np.arange(6)+(j-.5)*.36,[s['mean'] for s in stats],.36,yerr=[s['std'] for s in stats],capsize=3,color=['#CC79A7','#56B4E9'][j],label=['MLP','CNN on OHE'][j])
                ax.set_title(peak,fontsize=16); ax.set_xticks(range(6),LABELS,rotation=25,ha='right',fontsize=11)
                ax.set_ylim(-1,1); ax.set_ylabel({'pearson':'Pearson r','spearman':'Spearman ρ','r2':'R²'}[metric],fontsize=14)
                ax.axhline(0,color='gray',lw=.6); ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
            fig.suptitle(f'Source selection for artificial-peak prediction · {n:,} training sequences',fontsize=19)
            fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.95),ncol=2,frameon=False)
            fig.tight_layout(rect=(0,0,1,.91))
            for ext in ['png','pdf','svg']: fig.savefig(PUB/f'selection_n{n}_{metric}.{ext}',dpi=300,bbox_inches='tight')
            plt.close(fig)
    report=PUB/'REPORT.md'
    text=report.read_text().replace('Status: submitted; results pending.','Status: complete — all 720 fits finished.')
    text+='\n## Results\n\n'+''.join(f'![{metric}, n={n}](selection_n{n}_{metric}.png)\n\n' for n in p['sizes'] for metric in ['pearson','spearman','r2'])
    report.write_text(text)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','audit','run','finalize']); parser.add_argument('--directory',type=Path,default=RAW)
    parser.add_argument('--source'); parser.add_argument('--model',choices=base.MODELS); parser.add_argument('--seed',type=int); parser.add_argument('--device',default='cpu')
    args=parser.parse_args()
    if args.action=='run':
        base.hashes=hashes; base.train_cnn=train_cnn; base.run(args)
    else: globals()[args.action](args.directory)
