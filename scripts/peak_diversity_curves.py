"""MLP data-budget curves for source diversity, with globally frozen tests."""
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
RAW=Path('/data/users/akolchina/gfp_project/peak_diversity_curves_seed42_46')
PUB=ROOT/'results/peak_diversity_curves_seed42_46'
GENES=['cgreGFP',*previous.PEAKS]
BUDGETS=[1000,2500,5000,7500,9000]

def hashes():
    return {**previous.hashes(),str(Path(__file__).relative_to(ROOT)):digest(Path(__file__))}

def configure(d):
    base.configure(d);engine.PUB=PUB;engine.hashes=hashes

def definitions():
    """Plot families and individual combinations; WT fits are shared."""
    result=[]
    for family in ['without_wt','with_wt']:
        result.append((family,'WT only',['cgreGFP']))
        for k in (range(2,5) if family=='without_wt' else range(1,5)):
            for combo in itertools.combinations(previous.PEAKS,k):
                major=(['cgreGFP'] if family=='with_wt' else [])+list(combo)
                label=(f'WT + {k} peak'+('s' if k!=1 else '')) if family=='with_wt' else f'{k} peaks'
                result.append((family,label,major))
        major=(['cgreGFP'] if family=='with_wt' else [])+previous.PEAKS
        prefix='WT + ' if family=='with_wt' else ''
        result.append((family,prefix+'4 peaks + Minis',major+previous.MINIS))
        result.append((family,prefix+'Megamix',major+previous.MINIS+[base.BLACK_GENE]))
    return result

def prepare(d):
    if (d/'protocol.json').exists():raise FileExistsError('Frozen protocol exists')
    d.mkdir(parents=True,exist_ok=True);(d/'condor').mkdir(exist_ok=True)
    shutil.copy2(base.RAW/'records.csv',d/'records.csv');rows=read_csv(d/'records.csv')
    tests=[dict(record_id=r['record_id'],gene=r['gene']) for r in rows if r['gene'] in GENES and r['split']=='test']
    write_csv(d/'test_records.csv',tests)
    pools={role:{g:[r for r in rows if r['gene']==g and r['split']==role] for g in GENES+previous.MINIS+[base.BLACK_GENE]} for role in ['train','validation']}
    # Fixed validation budget in every fit, independent of training budget.
    validation_budget=836
    tasks={};memberships=[];manifests={};counts=[];unavailable=[]
    for family,label,genes in definitions():
        capacity=sum(len(pools['train'][g]) for g in genes)
        for n in BUDGETS:
            task=f'n{n}__'+ '__'.join(genes)
            if capacity<n:
                unavailable.append(dict(family=family,line=label,n_train=n,sources=';'.join(genes),available_train=capacity,reason='insufficient_unique_training_records'))
                continue
            memberships.append(dict(family=family,line=label,n_train=n,task=task,sources=';'.join(genes)))
            if task in tasks:continue
            tasks[task]=dict(kind='combination',sources=genes,targets=GENES,n_train=n,n_validation=validation_budget)
            for seed in previous.SEEDS:
                manifest=[]
                for role,budget in [('train',n),('validation',validation_budget)]:
                    subset,alloc=engine.allocate_balanced({g:pools[role][g] for g in genes},budget,seed+(10000 if role=='validation' else 0))
                    manifest += [dict(record_id=r['record_id'],gene=r['gene'],role=role) for r in subset]
                    counts += [dict(task=task,seed=seed,role=role,gene=g,n=value) for g,value in alloc.items()]
                path=d/'subsets'/task/f'{seed}.csv';write_csv(path,manifest);manifests[str(path.relative_to(d))]=digest(path)
    write_csv(d/'sample_counts.csv',counts);write_csv(d/'curve_membership.csv',memberships);write_csv(d/'unavailable_combinations.csv',unavailable)
    protocol=dict(tasks=tasks,seeds=previous.SEEDS,models=['mlp_small'],cnn_settings=previous.CNN_SETTINGS,mlp_settings=previous.MLP_SETTINGS,dataset_sha256=digest(d/'records.csv'),source_hashes=hashes(),manifests=manifests,tests_sha256=digest(d/'test_records.csv'),inputs={str(base.RAW/'records.csv'):digest(base.RAW/'records.csv')},memberships=memberships,unavailable=unavailable,policy='MLP only. Frozen five-landscape test partitions excluded globally from training/validation. Capped equal allocation per landscape, including each Mini and the black-dot group; exhausted sources redistribute their remaining share. No replacement. Infeasible combinations omitted and explicitly recorded. Fixed 836 source-validation records per fit. Within each seed, average equally across available combinations before averaging across five seeds. These are source-mixture learning curves, not active learning.')
    (d/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');configure(d);engine.audit(d)
    lines=[];nodes=[]
    for task in tasks:
        for seed in previous.SEEDS:
            node=f'FIT_{len(nodes):03d}';nodes.append(node)
            lines += [f'JOB {node} condor/peak_diversity_curves.sub',f'VARS {node} directory="{d}" task="{task}" model="mlp_small" seed="{seed}" gpu="0" memory="8GB" device="cpu"',f'CATEGORY {node} CPU']
    lines += ['JOB FINAL condor/peak_diversity_curves_finalize.sub',f'VARS FINAL directory="{d}"','PARENT '+' '.join(nodes)+' CHILD FINAL','MAXJOBS CPU 40']
    (ROOT/'condor/peak_diversity_curves.dag').write_text('\n'.join(lines)+'\n')
    PUB.mkdir(parents=True,exist_ok=True)
    for name in ['protocol.json','sample_counts.csv','curve_membership.csv','unavailable_combinations.csv','split_audit.csv']:shutil.copy2(d/name,PUB/name)
    coverage=[]
    for family,label,_ in definitions():
        for n in BUDGETS:
            key=(family,label,n)
            if any((r['family'],r['line'],r['n_train'])==key for r in coverage):continue
            available=sum((m['family'],m['line'],m['n_train'])==key for m in memberships)
            missing=sum((m['family'],m['line'],m['n_train'])==key for m in unavailable)
            coverage.append(dict(family=family,line=label,n_train=n,n_combinations=available,n_requested=available+missing))
    write_csv(PUB/'combination_coverage.csv',coverage)
    report=['# MLP: training budget versus source diversity','','Status: prepared.','',protocol['policy'],'','## Design','','- Training sizes: 1,000 / 2,500 / 5,000 / 7,500 / 9,000. Five seeds (42–46), existing MLP settings.','- Family 1: WT-only reference; all artificial pairs, triples, four peaks; four peaks + Minis; artificial megamix (also cgre black dots).','- Family 2: WT-only; WT + each single/pair/triple/four artificial peaks; WT + four peaks + Minis; WT megamix.','- Each fit predicts all five frozen tests. One panel per test landscape; target-containing and target-absent combinations are both included, as in the matrix experiment. This is not a pure held-out-landscape transfer average.','- Equal allocation is attempted across every source landscape. Small sources are exhausted and their unused share redistributed. Extras are not forcibly included in full at every budget.','- Exact train counts are in sample_counts.csv. Validation is fixed across sizes for a source combination/seed, sampled independently of training.','- Means first average all feasible combinations equally within each seed; shading is SD across five seed means, not uncertainty over independent combinations. Combination-level spread is reported separately.','- Incomplete-combination points are marked with an asterisk and coverage counts; the available combination set can change with budget. A separate complete-combination analysis keeps the same combinations feasible at all five sizes.','','## Outputs','','Pearson, Spearman, R², RMSE and Wasserstein curves in PNG/PDF; exact per-seed/per-combination metrics, aggregated tables, and per-source counts. R² axis is [−1, 1]; tables retain all values.','','[Combination coverage](combination_coverage.csv) · [Unavailable combinations](unavailable_combinations.csv) · [Counts](sample_counts.csv) · [Protocol](protocol.json).', '',f'{len(tasks)} distinct source/budget settings × 5 seeds = **{len(nodes)} CPU fits**.']
    (PUB/'REPORT.md').write_text('\n'.join(report)+'\n');print(len(nodes),'CPU fits; unavailable:',len(unavailable),flush=True)

def finalize(d):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scripts.regression_metrics import metrics
    p=json.loads((d/'protocol.json').read_text());out=[]
    for task,s in p['tasks'].items():
        for seed in p['seeds']:
            folder=d/'fits'/task/'mlp_small'/str(seed);done=json.loads((folder/'complete.json').read_text())
            assert done['protocol_sha256']==digest(d/'protocol.json') and done['predictions_sha256']==digest(folder/'predictions.csv')
            pred=read_csv(folder/'predictions.csv')
            for gene in GENES:
                a=[r for r in pred if r['gene']==gene]
                out.append(dict(task=task,n_train=s['n_train'],test_gene=gene,target_in_training=gene in s['sources'],seed=seed,**metrics([float(r['y_true']) for r in a],[float(r['y_pred']) for r in a])))
    write_csv(PUB/'per_seed_combination_metrics.csv',out)
    lookup={(r['task'],r['test_gene'],r['seed']):r for r in out}
    metrics_list=['pearson','spearman','r2','rmse','wasserstein'];aggregated=[];seed_means=[]
    coverage=read_csv(PUB/'combination_coverage.csv')
    for mode in ['available_combinations','fixed_combinations']:
        for c in coverage:
            family,label,n=c['family'],c['line'],int(c['n_train'])
            members=[m for m in p['memberships'] if m['family']==family and m['line']==label and m['n_train']==n]
            if mode=='fixed_combinations':
                members=[m for m in members if sum(x['family']==family and x['line']==label and x['sources']==m['sources'] for x in p['memberships'])==len(BUDGETS)]
            if not members:continue
            for gene in GENES:
                for metric in metrics_list:
                    per_seed=[];per_combo=[]
                    for seed in p['seeds']:
                        v=[float(lookup[m['task'],gene,seed][metric]) for m in members];per_seed.append(np.mean(v))
                        seed_means.append(dict(mode=mode,family=family,line=label,n_train=n,test_gene=gene,metric=metric,seed=seed,mean=np.mean(v),n_combinations=len(members)))
                    for m in members:per_combo.append(np.mean([float(lookup[m['task'],gene,seed][metric]) for seed in p['seeds']]))
                    aggregated.append(dict(mode=mode,family=family,line=label,n_train=n,test_gene=gene,metric=metric,mean=np.mean(per_seed),seed_sd=np.std(per_seed,ddof=1),combination_sd=np.std(per_combo,ddof=1) if len(per_combo)>1 else 0,n_combinations=len(members),n_requested=int(c['n_requested'])))
    write_csv(PUB/'curve_summary.csv',aggregated);write_csv(PUB/'per_seed_curve_means.csv',seed_means)
    plt.rcParams.update({'font.size':13,'pdf.fonttype':42})
    colors=['#555555','#0072B2','#CC79A7','#E69F00','#564A9C','#56B4E9','#A44970']
    for mode in ['available_combinations','fixed_combinations']:
        for family in ['without_wt','with_wt']:
            labels=list(dict.fromkeys(x[1] for x in definitions() if x[0]==family))
            for metric in metrics_list:
                fig,axs=plt.subplots(2,3,figsize=(17,9),layout='constrained');axs=axs.ravel()
                for j,gene in enumerate(GENES):
                    ax=axs[j]
                    for color,label in zip(colors,labels):
                        v=sorted([r for r in aggregated if r['mode']==mode and r['family']==family and r['line']==label and r['metric']==metric and r['test_gene']==gene],key=lambda r:r['n_train'])
                        if not v:continue
                        x=np.array([r['n_train'] for r in v]);y=np.array([r['mean'] for r in v]);sd=np.array([r['seed_sd'] for r in v])
                        ax.plot(x,y,'o-',color=color,label=label,lw=2);ax.fill_between(x,y-sd,y+sd,color=color,alpha=.12)
                        if mode=='available_combinations':
                            for r in v:
                                if r['n_combinations']<r['n_requested']:ax.annotate(f"*{r['n_combinations']}/{r['n_requested']}",(r['n_train'],r['mean']),xytext=(0,8),textcoords='offset points',ha='center',fontsize=8,color=color)
                    ax.set_title('Test: '+gene);ax.set_xlabel('Training sequences');ax.set_ylabel({'r2':'R²','spearman':'Spearman','pearson':'Pearson','rmse':'RMSE','wasserstein':'Wasserstein distance'}[metric]);ax.set_xticks(BUDGETS);ax.tick_params(axis='x',labelrotation=30);ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
                    # Keep bounded correlations comparable while using the available
                    # vertical space for the non-bounded distribution metrics.
                    if metric=='r2': ax.set_ylim(-1,1)
                    elif metric in ['spearman','pearson']: ax.set_ylim(0.2,1.0)
                    elif metric=='rmse': ax.set_ylim(0.25,2.2)
                    elif metric=='wasserstein': ax.set_ylim(0.1,2.1)
                axs[5].axis('off');h,l=axs[0].get_legend_handles_labels();axs[5].legend(h,l,loc='center',frameon=False)
                fig.suptitle('MLP: training budget and source diversity\n'+('Natural WT included in mixtures' if family=='with_wt' else 'Artificial mixtures versus WT-only')+' · '+('all available combinations' if mode=='available_combinations' else 'same combinations at every size'),fontsize=20)
                for ext in ['png','pdf']:fig.savefig(PUB/f'{family}_{mode}_{metric}.{ext}',dpi=220,bbox_inches='tight')
                plt.close(fig)
    report=PUB/'REPORT.md';s=report.read_text().replace('Status: prepared.','Status: complete.')
    for family in ['without_wt','with_wt']:s+=f'\n![{family}]({family}_available_combinations_spearman.png)\n\n[Fixed-combination sensitivity plot]({family}_fixed_combinations_spearman.png)\n'
    report.write_text(s)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','run','audit','finalize']);p.add_argument('--directory',type=Path,default=RAW);p.add_argument('--task');p.add_argument('--model');p.add_argument('--seed',type=int);p.add_argument('--device',default='cpu');a=p.parse_args();configure(a.directory)
    if a.action=='prepare':prepare(a.directory)
    elif a.action=='run':engine.run(a)
    elif a.action=='audit':engine.audit(a.directory)
    else:finalize(a.directory)
