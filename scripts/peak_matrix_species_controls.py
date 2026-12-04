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
RAW=Path('/data/users/akolchina/gfp_project/peak_matrix_species_controls_seed42_46')
PUB=ROOT/'results/peak_matrix_species_controls_seed42_46'
GENES=['cgreGFP',*previous.PEAKS]
EXTRA=['avGFP','amacGFP','ppluGFP']
from scripts.ortholog_holdout.prepare import star_alignment
from scripts.prepare_data import read_fasta
from scripts.transfer_benchmark.models import encode_aligned as original_encode

def hashes():
    return {**previous.hashes(),str(Path(__file__).relative_to(ROOT)):digest(Path(__file__))}

def configure(d):
    base.configure(d);engine.PUB=PUB;engine.hashes=hashes
    if (d/'alignment.json').exists():
        a=json.loads((d/'alignment.json').read_text())
        engine.encode_aligned=lambda rows,unused: original_encode(rows,a)[:,a['mapping']['cgreGFP']]

def prepare(d):
    if (d/'protocol.json').exists():raise FileExistsError('Frozen protocol exists')
    d.mkdir(parents=True,exist_ok=True);(d/'condor').mkdir(exist_ok=True)
    rows=read_csv(base.RAW/'records.csv')
    fields=list(rows[0])
    rows += [{k:r.get(k,'') for k in fields} for r in read_csv(previous.BASELINE) if r['gene'] in EXTRA]
    write_csv(d/'records.csv',rows)
    refs=read_fasta(previous.FASTA)
    a=star_alignment({g:refs[g].rstrip('*') for g in ['cgreGFP',*EXTRA]})
    for g in previous.PEAKS+previous.MINIS+[base.BLACK_GENE]:a['mapping'][g]=a['mapping']['cgreGFP']
    (d/'alignment.json').write_text(json.dumps(a,indent=2)+'\n')
    tests=[dict(record_id=r['record_id'],gene=r['gene']) for r in rows if r['gene'] in GENES and r['split']=='test']
    write_csv(d/'test_records.csv',tests)
    pools={role:{g:[r for r in rows if r['gene']==g and r['split']==role] for g in ['cgreGFP',*EXTRA]} for role in ['train','validation']}
    tasks={};manifests={};counts=[];tiers={}
    for minimum in [1,2,3]:
        selected=[[g] for g in EXTRA]+([['cgreGFP']] if minimum>1 else [])
        n,v={1:(2508,836),2:(5068,1689),3:(9996,3332)}[minimum]
        tiers[str(minimum)]=dict(n_train=n,n_validation=v,n_rows=len(selected))
        for index,genes in enumerate(selected):
            task=f'tier{minimum}__control__{genes[0]}'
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
    protocol=dict(tasks=tasks,tiers=tiers,seeds=previous.SEEDS,models=['mlp_small'],cnn_settings=previous.CNN_SETTINGS,mlp_settings=previous.MLP_SETTINGS,dataset_sha256=digest(d/'records.csv'),source_hashes=hashes(),manifests=manifests,tests_sha256=digest(d/'test_records.csv'),alignment_sha256=digest(d/'alignment.json'),inputs={str(base.RAW/'records.csv'):digest(base.RAW/'records.csv')},policy='All five landscape test partitions excluded globally from training and validation. Only original train records used for fitting. Same maximum feasible training and validation budgets across every row within each matrix. Capped equal allocation per source. Five seeds vary sampling and initialization. One fit per row predicts all five tests; target-included rows are in-domain mixtures, target-absent rows measure transfer.')
    (d/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');configure(d);engine.audit(d)
    lines=[];nodes=[]
    for task in tasks:
        for seed in previous.SEEDS:
            node=f'FIT_{len(nodes):03d}';nodes.append(node)
            lines += [f'JOB {node} condor/peak_matrix_species_controls.sub',f'VARS {node} directory="{d}" task="{task}" model="mlp_small" seed="{seed}" gpu="0" memory="8GB" device="cpu"',f'CATEGORY {node} CPU']
    lines += ['JOB FINAL condor/peak_matrix_species_controls_finalize.sub',f'VARS FINAL directory="{d}"','PARENT '+' '.join(nodes)+' CHILD FINAL','MAXJOBS CPU 40']
    (ROOT/'condor/peak_matrix_species_controls.dag').write_text('\n'.join(lines)+'\n')
    PUB.mkdir(parents=True,exist_ok=True)
    for name in ['protocol.json','sample_counts.csv','split_audit.csv','alignment.json']:shutil.copy2(d/name,PUB/name)
    report=['# Additional single-species controls for MLP matrices','','Status: prepared.','',protocol['policy'],'','| Matrix | Training per row | Validation per row | Rows |','|---|---:|---:|---:|']
    for k,t in tiers.items():report.append(f"| {k}+ source landscapes | {t['n_train']:,} | {t['n_validation']:,} | {t['n_rows']} |")
    report += ['','WT controls for matrices 2/3 and avGFP, amacGFP, ppluGFP controls for all matrices. References globally aligned using BLOSUM62 (-10/-0.5); only cgre-aligned residue columns retained so the MLP input remains 235 positions. Gaps are zero encoded, insertions relative to cgre are omitted. avGFP labels lack the shared WT-control calibration; absolute-error metrics need that qualification.','','Test sizes: '+', '.join(f'{g}: {sum(r["gene"]==g for r in tests):,}' for g in GENES)+'.','','MLP on positional OHE; seeds 42–46; existing training settings unchanged. Each row is fitted once per seed and evaluated on all five columns. Heatmaps show mean metrics; CSV includes per-seed values and SD. Pearson, Spearman and R² PNG/PDF versions are generated automatically; R² color scale is limited to [−1, 1], annotations retain actual values.','','[Protocol](protocol.json) · [Source counts](sample_counts.csv) · [Split audit](split_audit.csv).']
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
    for task,spec in p['tasks'].items():
        for gene in GENES:
            for metric in ['pearson','spearman','r2']:
                vals=[float(r[metric]) for r in out if r['task']==task and r['test_gene']==gene]
                summary.append(dict(tier=spec['tier'],task=task,test_gene=gene,metric=metric,mean=np.mean(vals),sd=np.std(vals,ddof=1)))
    write_csv(PUB/'summary.csv',summary)
    report=PUB/'REPORT.md';report.write_text(report.read_text().replace('Status: prepared.','Status: complete.'))
    import runpy
    runpy.run_path(str(ROOT/'scripts/replot_peak_matrices.py'),run_name='__main__')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','run','audit','finalize']);p.add_argument('--directory',type=Path,default=RAW);p.add_argument('--task');p.add_argument('--model');p.add_argument('--seed',type=int);p.add_argument('--device',default='cpu');a=p.parse_args();configure(a.directory)
    if a.action=='prepare':prepare(a.directory)
    elif a.action=='run':
        assert digest(a.directory/'alignment.json')==json.loads((a.directory/'protocol.json').read_text())['alignment_sha256']
        engine.run(a)
    elif a.action=='audit':engine.audit(a.directory)
    else:finalize(a.directory)
