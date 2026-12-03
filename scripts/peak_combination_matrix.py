"""Equal-budget MLP combination matrices with globally frozen landscape tests."""
import argparse
import itertools
import json
import shutil
from pathlib import Path
from collections import Counter
from scripts import peak_black_dots_transfer as base
from scripts import peak_minis_transfer_selected_aa as previous
from scripts import peak_minis_transfer as engine
from scripts.peak_rotation.common import ROOT,read_csv,write_csv,digest
RAW=Path('/data/users/akolchina/gfp_project/peak_combination_matrix_seed42_46')
PUB=ROOT/'results/peak_combination_matrix_seed42_46'
GENES=['cgreGFP',*previous.PEAKS]

def hashes():
    return {**previous.hashes(),str(Path(__file__).relative_to(ROOT)):digest(Path(__file__))}

def configure(d):
    base.configure(d);engine.PUB=PUB;engine.hashes=hashes

def prepare(d):
    if (d/'protocol.json').exists():raise FileExistsError('Frozen protocol exists')
    d.mkdir(parents=True,exist_ok=True);(d/'condor').mkdir(exist_ok=True)
    shutil.copy2(base.RAW/'records.csv',d/'records.csv');rows=read_csv(d/'records.csv')
    tests=[dict(record_id=r['record_id'],gene=r['gene']) for r in rows if r['gene'] in GENES and r['split']=='test']
    write_csv(d/'test_records.csv',tests)
    groups=[list(c) for size in range(1,6) for c in itertools.combinations(GENES,size)]
    groups += [GENES+previous.MINIS,GENES+previous.MINIS+[base.BLACK_GENE]]
    pools={role:{g:[r for r in rows if r['gene']==g and r['split']==role] for g in GENES+previous.MINIS+[base.BLACK_GENE]} for role in ['train','validation']}
    tasks={};manifests={};counts=[];tiers={}
    for minimum in [1,2,3]:
        selected=[g for g in groups if len(g)>=minimum]
        n=min(sum(len(pools['train'][g]) for g in group) for group in selected)
        v=min(sum(len(pools['validation'][g]) for g in group) for group in selected)
        tiers[str(minimum)]=dict(n_train=n,n_validation=v,n_rows=len(selected))
        for index,genes in enumerate(selected):
            task=f'tier{minimum}__row{index:02d}'
            label=' + '.join(genes) if len(genes)<=5 else ('Megamix' if base.BLACK_GENE in genes else 'WT + 4 peaks + Minis')
            tasks[task]=dict(kind='combination',sources=genes,targets=GENES,n_train=n,n_validation=v,tier=minimum,label=label)
            for seed in previous.SEEDS:
                manifest=[]
                for role,budget in [('train',n),('validation',v)]:
                    subset,alloc=engine.allocate_balanced({g:pools[role][g] for g in genes},budget,seed+(10000 if role=='validation' else 0))
                    manifest += [dict(record_id=r['record_id'],gene=r['gene'],role=role) for r in subset]
                    counts += [dict(task=task,seed=seed,role=role,gene=g,n=value) for g,value in alloc.items()]
                path=d/'subsets'/task/f'{seed}.csv';write_csv(path,manifest);manifests[str(path.relative_to(d))]=digest(path)
    write_csv(d/'sample_counts.csv',counts)
    protocol=dict(tasks=tasks,tiers=tiers,seeds=previous.SEEDS,models=['mlp_small'],cnn_settings=previous.CNN_SETTINGS,mlp_settings=previous.MLP_SETTINGS,dataset_sha256=digest(d/'records.csv'),source_hashes=hashes(),manifests=manifests,tests_sha256=digest(d/'test_records.csv'),inputs={str(base.RAW/'records.csv'):digest(base.RAW/'records.csv')},policy='All five landscape test partitions excluded globally from training and validation. Only original train records used for fitting. Same maximum feasible training and validation budgets across every row within each matrix. Capped equal allocation per source. Five seeds vary sampling and initialization. One fit per row predicts all five tests; target-included rows are in-domain mixtures, target-absent rows measure transfer.')
    (d/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');configure(d);engine.audit(d)
    lines=[];nodes=[]
    for task in tasks:
        for seed in previous.SEEDS:
            node=f'FIT_{len(nodes):03d}';nodes.append(node)
            lines += [f'JOB {node} condor/peak_combination_matrix.sub',f'VARS {node} directory="{d}" task="{task}" model="mlp_small" seed="{seed}" gpu="0" memory="8GB" device="cpu"',f'CATEGORY {node} CPU']
    lines += ['JOB FINAL condor/peak_combination_matrix_finalize.sub',f'VARS FINAL directory="{d}"','PARENT '+' '.join(nodes)+' CHILD FINAL','MAXJOBS CPU 40']
    (ROOT/'condor/peak_combination_matrix.dag').write_text('\n'.join(lines)+'\n')
    PUB.mkdir(parents=True,exist_ok=True)
    for name in ['protocol.json','sample_counts.csv','split_audit.csv']:shutil.copy2(d/name,PUB/name)
    report=['# Equal-budget MLP landscape matrices','','Status: prepared.','',protocol['policy'],'','| Matrix | Training per row | Validation per row | Rows |','|---|---:|---:|---:|']
    for k,t in tiers.items():report.append(f"| {k}+ source landscapes | {t['n_train']:,} | {t['n_validation']:,} | {t['n_rows']} |")
    report += ['','All combinations through five landscapes are included, plus WT + four peaks + 11 Minis and Megamix (also cgre black dots). Target-containing cells do not use test records; their source validation may contain independent records from that landscape.','','Test sizes: '+', '.join(f'{g}: {sum(r["gene"]==g for r in tests):,}' for g in GENES)+'.','','MLP on positional OHE; seeds 42–46; existing training settings unchanged. Each row is fitted once per seed and evaluated on all five columns. Heatmaps show mean metrics; CSV includes per-seed values and SD. Pearson, Spearman and R² PNG/PDF versions are generated automatically; R² color scale is limited to [−1, 1], annotations retain actual values.','','[Protocol](protocol.json) · [Source counts](sample_counts.csv) · [Split audit](split_audit.csv).']
    (PUB/'REPORT.md').write_text('\n'.join(report)+'\n');print(tiers,len(nodes),'CPU fits',flush=True)

def finalize(d):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from scripts.regression_metrics import metrics
    p=json.loads((d/'protocol.json').read_text());out=[]
    for task,s in p['tasks'].items():
        for seed in p['seeds']:
            folder=d/'fits'/task/'mlp_small'/str(seed);done=json.loads((folder/'complete.json').read_text())
            assert done['protocol_sha256']==digest(d/'protocol.json') and done['predictions_sha256']==digest(folder/'predictions.csv')
            pred=read_csv(folder/'predictions.csv')
            for gene in GENES:
                a=[r for r in pred if r['gene']==gene]
                out.append(dict(task=task,tier=s['tier'],label=s['label'],test_gene=gene,seed=seed,**metrics([float(r['y_true']) for r in a],[float(r['y_pred']) for r in a])))
    write_csv(PUB/'per_seed_metrics.csv',out);summary=[]
    plt.rcParams.update({'font.size':12,'pdf.fonttype':42})
    cmap=LinearSegmentedColormap.from_list('pink_blue',['#BD4386','#FAF8FA','#2675AE'])
    for tier in [1,2,3]:
        names=[t for t,s in p['tasks'].items() if s['tier']==tier]
        for metric in ['pearson','spearman','r2']:
            values=np.zeros((len(names),5))
            for i,task in enumerate(names):
                for j,g in enumerate(GENES):
                    v=[float(r[metric]) for r in out if r['task']==task and r['test_gene']==g]
                    values[i,j]=np.mean(v);summary.append(dict(tier=tier,task=task,test_gene=g,metric=metric,mean=np.mean(v),sd=np.std(v,ddof=1)))
            fig,ax=plt.subplots(figsize=(13,max(7,len(names)*.43+2)),layout='constrained')
            im=ax.imshow(values,cmap=cmap,vmin=-1,vmax=1,aspect='auto')
            ax.set_xticks(range(5),GENES);ax.xaxis.tick_top();ax.xaxis.set_label_position('top');ax.set_xlabel('Test landscape',labelpad=12)
            ax.set_yticks(range(len(names)),[p['tasks'][t]['label'] for t in names]);ax.set_ylabel('Training sources')
            for i in range(len(names)):
                for j in range(5):ax.text(j,i,f'{values[i,j]:.2f}',ha='center',va='center',color='white' if abs(values[i,j])>.65 else '#222222')
            ax.set_title(f'MLP · {metric} · {p["tiers"][str(tier)]["n_train"]:,} training sequences\n{tier}+ sources · mean across five seeds',pad=18)
            fig.colorbar(im,ax=ax,shrink=.6)
            for ext in ['png','pdf']:fig.savefig(PUB/f'matrix_{tier}_{metric}.{ext}',dpi=220,bbox_inches='tight')
            plt.close(fig)
    write_csv(PUB/'summary.csv',summary)
    report=PUB/'REPORT.md';s=report.read_text().replace('Status: prepared.','Status: complete.')
    for tier in [1,2,3]:
        s+=f'\n## Matrix {tier}\n\n![Spearman](matrix_{tier}_spearman.png)\n\n[Pearson](matrix_{tier}_pearson.png) · [R²](matrix_{tier}_r2.png) · [PDF](matrix_{tier}_spearman.pdf)\n'
    report.write_text(s)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','run','audit','finalize']);p.add_argument('--directory',type=Path,default=RAW);p.add_argument('--task');p.add_argument('--model');p.add_argument('--seed',type=int);p.add_argument('--device',default='cpu');a=p.parse_args();configure(a.directory)
    if a.action=='prepare':prepare(a.directory)
    elif a.action=='run':engine.run(a)
    elif a.action=='audit':engine.audit(a.directory)
    else:finalize(a.directory)
