"""Publish complete CPU-model subsets without altering running experiments."""
import csv,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.regression_metrics import metrics
from scripts.peak_rotation.common import read_csv,write_csv,digest
ROOT=Path(__file__).resolve().parents[1]
MODELS=['aubin_1_10_1','aubin_linear','mlp_small'];LABELS=['Aubin','Linear','MLP']
TARGETS=['cgre132','cgre1338','cgre4111','cgre9708']
plt.rcParams.update({'font.size':13,'pdf.fonttype':42})
for name in ['peak_black_dots_transfer','peak_smart_sampling']:
 raw=Path('/data/users/akolchina/gfp_project')/(name+'_seed42_46');pub=ROOT/'results'/(name+'_seed42_46')/'preliminary_cpu';pub.mkdir(exist_ok=True)
 p=json.loads((raw/'protocol.json').read_text());ph=digest(raw/'protocol.json')
 jobs=[(task,model,seed) for task in p['tasks'] for model in MODELS for seed in p['seeds']]
 def extract(job):
  task,model,seed=job;folder=raw/'fits'/task/model/str(seed)
  done=json.loads((folder/'complete.json').read_text());assert done['protocol_sha256']==ph
  assert done['predictions_sha256']==digest(folder/'predictions.csv')
  pred=read_csv(folder/'predictions.csv');s=p['tasks'][task]
  return dict(task=task,target=s['targets'][0],model=model,seed=seed,n_train=s['n_train'],**metrics([float(r['y_true']) for r in pred],[float(r['y_pred']) for r in pred]))
 with ThreadPoolExecutor(max_workers=8) as pool:out=list(pool.map(extract,jobs))
 write_csv(pub/'per_seed_metrics.csv',out);groups=defaultdict(list)
 for r in out:groups[r['task'],r['model']].append(r)
 summary=[]
 for (task,model),rs in groups.items():
  assert len(rs)==5
  for metric in ['spearman','pearson','r2']:
   v=[float(r[metric]) for r in rs];summary.append(dict(task=task,target=rs[0]['target'],model=model,n_train=rs[0]['n_train'],metric=metric,mean=np.mean(v),sd=np.std(v,ddof=1)))
 write_csv(pub/'summary.csv',summary)
 report=['# Preliminary results: completed non-CNN models','','**Aubin, Linear and MLP: all five seeds complete. CNN excluded because its full grid is still running.**','',f'{len(out)} verified fits. All five seeds are retained. Figures show mean ± SD.','','[Per-seed metrics](per_seed_metrics.csv) · [Summary](summary.csv) · [Source counts](../SOURCE_COUNTS.md).']
 if name=='peak_smart_sampling':
  styles=[('wt','WT only','#555555'),('centre__no_wt','Closest to target WT; no natural WT','#0072B2'),('nearest__no_wt','Closest to target sequences; no natural WT','#CC79A7'),('centre__with_wt','Closest to target WT; natural WT allowed','#E69F00'),('nearest__with_wt','Closest to target sequences; natural WT allowed','#6554A4')]
  deltas=[]
  for r in summary:
   spec=p['tasks'][r['task']]
   if spec['method']=='wt':continue
   baseline=next(x for x in summary if x['model']==r['model'] and x['target']==r['target'] and x['n_train']==r['n_train'] and x['metric']==r['metric'] and p['tasks'][x['task']]['method']=='wt')
   deltas.append({**r,'wt_mean':baseline['mean'],'delta_vs_wt':r['mean']-baseline['mean']})
  write_csv(pub/'deltas_vs_wt.csv',deltas)
  report += ['','Nearest-target selection uses target sequences, including test covariates, but never target fluorescence. It is a sequence-aware/transductive setting. WT-reference selection uses only the target reference.','', '[Matched differences versus WT](deltas_vs_wt.csv).']
  for model,label in zip(MODELS,LABELS):
   for metric in ['spearman','pearson','r2']:
    fig,axs=plt.subplots(2,2,figsize=(14,9),layout='constrained')
    for ax,target in zip(axs.ravel(),TARGETS):
     for suffix,legend,color in styles:
      rs=sorted([r for r in summary if r['model']==model and r['target']==target and r['metric']==metric and r['task'].split('__',2)[2]==suffix],key=lambda r:r['n_train'])
      x=np.array([r['n_train'] for r in rs]);y=np.array([r['mean'] for r in rs]);sd=np.array([r['sd'] for r in rs]);ax.plot(x,y,'o-',label=legend,color=color);ax.fill_between(x,y-sd,y+sd,color=color,alpha=.12)
     ax.set_title(target);ax.set_xlabel('Training sequences');ax.set_ylabel(metric);ax.set_ylim(-1,1);ax.grid(alpha=.2)
    handles,leg=axs[0,0].get_legend_handles_labels();fig.legend(handles,leg,loc='outside lower center',ncol=2,fontsize=11)
    fig.suptitle(f'{label}: smarter source sampling · mean ± SD, five seeds\nPreliminary: CNN pending',fontsize=19)
    fname=f'{model}_{metric}'
    for ext in ['png','pdf']:fig.savefig(pub/f'{fname}.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    if metric=='spearman':report += ['',f'## {label}', '',f'![{label}]({fname}.png)', '',f'[Pearson]({model}_pearson.png) · [R²]({model}_r2.png) · [PDF]({fname}.pdf)']
 else:
  for experiment in ['max_matched','with_peak_matched']:
   arms=['wt','mixture']+(['peak'] if experiment=='with_peak_matched' else [])
   for metric in ['spearman','pearson','r2']:
    fig,axs=plt.subplots(2,2,figsize=(13,9),layout='constrained');width=.24
    for ax,target in zip(axs.ravel(),TARGETS):
     for k,arm in enumerate(arms):
      rs=[next(r for r in summary if r['task']==f'{experiment}__{target}__{arm}' and r['model']==m and r['metric']==metric) for m in MODELS]
      ax.bar(np.arange(3)+(k-(len(arms)-1)/2)*width,[r['mean'] for r in rs],width,yerr=[r['sd'] for r in rs],capsize=3,label={'wt':'Natural WT','mixture':'Other peaks + Minis + black dots','peak':'Target peak itself'}[arm],color=['#0072B2','#CC79A7','#E69F00'][k])
     ax.set_xticks(range(3),LABELS);ax.set_title(target+f" · n={rs[0]['n_train']:,}");ax.set_ylim(-1,1);ax.set_ylabel(metric);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    h,l=axs[0,0].get_legend_handles_labels();fig.legend(h,l,loc='outside lower center',ncol=len(arms));fig.suptitle('Transfer with cgre black dots · mean ± SD, five seeds\nPreliminary: CNN pending',fontsize=19)
    fname=f'{experiment}_{metric}'
    for ext in ['png','pdf']:fig.savefig(pub/f'{fname}.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    if metric=='spearman':report += ['',f'## {experiment}', '',f'![{experiment}]({fname}.png)', '',f'[Pearson]({experiment}_pearson.png) · [R²]({experiment}_r2.png) · [PDF]({fname}.pdf)']
 (pub/'REPORT.md').write_text('\n'.join(report)+'\n')
 parent=pub.parent/'REPORT.md';s=parent.read_text()
 if '[Preliminary non-CNN results]' not in s:parent.write_text(s+'\n**[Preliminary non-CNN results](preliminary_cpu/REPORT.md)** — complete five-seed Aubin, Linear and MLP comparisons; CNN pending.\n')
 print(name,len(out),'published',flush=True)
