"""Frozen RQ1 rerun with log10 unscaled peak/Minis brightness."""
import argparse
import json
import math
import shutil
from pathlib import Path
from collections import defaultdict
import numpy as np
from scripts import peak_matrix_expanded as parent
from scripts.peak_raw_brightness import raw_map
from scripts.peak_rotation.common import ROOT,read_csv,write_csv,digest
RAW=Path('/data/users/akolchina/gfp_project/peak_matrix_raw_seed42_46')
PUB=ROOT/'results/peak_matrix_raw_seed42_46'
CHANGED=set(parent.previous.PEAKS+parent.previous.MINIS)

def hashes():
 return {**parent.hashes(),str(Path(__file__).relative_to(ROOT)):digest(Path(__file__))}

def configure(d):
 parent.configure(d);parent.engine.hashes=hashes;parent.engine.PUB=PUB

def prepare(d):
 if (d/'protocol.json').exists():raise FileExistsError('Frozen protocol already exists')
 d.mkdir(parents=True,exist_ok=True);(d/'condor').mkdir(exist_ok=True)
 old=json.loads((parent.RAW/'protocol.json').read_text());p=dict(old)
 records=read_csv(parent.RAW/'records.csv');mapping=raw_map();changed=[]
 for r in records:
  if r['gene'] in CHANGED:
   v=mapping[(r['gene'],r['genotype'])];assert math.isfinite(v) and v>0
   before=r['target_log10'];r['target_log10']=str(math.log10(v))
   changed.append(dict(record_id=r['record_id'],gene=r['gene'],split=r['split'],baseline=before,raw_log10=r['target_log10']))
 write_csv(d/'records.csv',records);write_csv(d/'changed_labels.csv',changed)
 for name in ['test_records.csv','alignment.json','sample_counts.csv']:
  shutil.copy2(parent.RAW/name,d/name)
 for rel,h in old['manifests'].items():
  path=d/rel;path.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(parent.RAW/rel,path);assert digest(path)==h
 p.update(dataset_sha256=digest(d/'records.csv'),source_hashes=hashes(),reuse={},
  parent_protocol_sha256=digest(parent.RAW/'protocol.json'),baseline_metrics_sha256=digest(parent.PUB/'per_seed_metrics.csv'),
  raw_inputs={str(f.relative_to(ROOT)):digest(f) for f in (ROOT/'data/raw/aa/unscaled').glob('*.csv')},
  transform='log10(brightness) for peaks and Minis in train, validation and test; other labels unchanged; identical record IDs and manifests',
  unaffected_tasks=[t for t,s in old['tasks'].items() if not CHANGED.intersection(s['sources'])])
 (d/'protocol.json').write_text(json.dumps(p,indent=2)+'\n');configure(d);parent.engine.audit(d)
 PUB.mkdir(exist_ok=True,parents=True)
 for name in ['protocol.json','sample_counts.csv','split_audit.csv']:shutil.copy2(d/name,PUB/name)
 report=(parent.PUB/'REPORT.md').read_text().split('## Matrices')[0]
 report='# RQ1: raw-brightness copy\n\nStatus: submitted.\n\n'+p['transform']+'.\n\nOriginal report: [scaled RQ1](../peak_matrix_expanded_seed42_46/REPORT.md).\n\nMLP, seeds 42–46. No new architecture or hyperparameter search. Existing source-only fits with unchanged training/validation labels are reused; their test metrics are recalculated. All other rows are retrained.\n\n'+report[report.index('| Matrix |'):]
 (PUB/'REPORT.md').write_text(report)
 lines=[];nodes=[]
 for task in p['tasks']:
  for seed in p['seeds']:
   node=f'F{len(nodes):04d}';nodes.append(node)
   lines += [f'JOB {node} condor/peak_matrix_raw.sub',f'VARS {node} task="{task}" seed="{seed}"',f'CATEGORY {node} CPU']
 lines += ['JOB FINAL condor/peak_matrix_raw_finalize.sub','PARENT '+' '.join(nodes)+' CHILD FINAL','MAXJOBS CPU 40']
 (ROOT/'condor/peak_matrix_raw.dag').write_text('\n'.join(lines)+'\n')
 print(json.dumps(dict(total=len(nodes),reused=len(p['unaffected_tasks'])*5,new_fits=(len(p['tasks'])-len(p['unaffected_tasks']))*5,tiers=p['tiers'])))

def run(a):
 d=a.directory;p=json.loads((d/'protocol.json').read_text());configure(d)
 assert p['source_hashes']==hashes()
 if a.task not in p['unaffected_tasks']:return parent.engine.run(a)
 folder=parent.RAW/'fits'/a.task/'mlp_small'/str(a.seed);out=d/'fits'/a.task/'mlp_small'/str(a.seed)
 done=json.loads((folder/'complete.json').read_text());assert done['predictions_sha256']==digest(folder/'predictions.csv')
 assert done['protocol_sha256']==p['parent_protocol_sha256']
 assert digest(d/'subsets'/a.task/f'{a.seed}.csv')==digest(parent.RAW/'subsets'/a.task/f'{a.seed}.csv')
 table={r['record_id']:r for r in read_csv(d/'records.csv')};pred=read_csv(folder/'predictions.csv')
 for r in pred:r['y_true']=table[r['record_id']]['target_log10']
 write_csv(out/'predictions.csv',pred)
 done.update(protocol_sha256=digest(d/'protocol.json'),predictions_sha256=digest(out/'predictions.csv'),reused_from=str(folder))
 (out/'complete.json').write_text(json.dumps(done)+'\n')

def finalize(d):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 p=json.loads((d/'protocol.json').read_text())
 assert digest(parent.PUB/'per_seed_metrics.csv')==p['baseline_metrics_sha256']
 base=read_csv(parent.PUB/'per_seed_metrics.csv')
 oldpub=parent.PUB;parent.PUB=PUB;parent.finalize(d);parent.PUB=oldpub
 lookup={(r['task'],int(r['seed']),r['test_gene']):r for r in base}
 results=read_csv(PUB/'per_seed_metrics.csv');paired=[]
 for r in results:
  b=lookup[r['task'],int(r['seed']),r['test_gene']]
  for metric in ['spearman','pearson','r2']:
   paired.append(dict(task=r['task'],tier=r['tier'],seed=r['seed'],test_gene=r['test_gene'],metric=metric,baseline=float(b[metric]),raw=float(r[metric]),delta=float(r[metric])-float(b[metric])))
 write_csv(PUB/'paired_differences.csv',paired)
 grouped=defaultdict(list)
 for r in paired:grouped[(r['task'],r['test_gene'],r['metric'])].append(r['delta'])
 summary=[dict(task=t,test_gene=g,metric=m,mean=np.mean(v),sd=np.std(v,ddof=1)) for (t,g,m),v in grouped.items()]
 write_csv(PUB/'difference_summary.csv',summary)
 report=(PUB/'REPORT.md').read_text()+'\n## Raw minus scaled: rows containing peaks or Minis\n\nTest IDs are identical. Peak/Minis test labels also change; Pearson and R² differences therefore combine training and evaluation-scale effects. No claim of statistical significance is made from the heatmaps.\n'
 for tier in [1,2,3]:
  tasks=[t for t,s in p['tasks'].items() if s['tier']==tier and t not in p['unaffected_tasks']]
  for metric in ['spearman','pearson','r2']:
   vals=np.array([[np.mean(grouped[t,g,metric]) for g in parent.TESTS] for t in tasks]);lim=max(.01,float(abs(vals).max()))
   fig,ax=plt.subplots(figsize=(25,len(tasks)*.44+2.5),layout='constrained');im=ax.imshow(vals,cmap='PuOr',vmin=-lim,vmax=lim,aspect='auto')
   ax.set_xticks(range(len(parent.TESTS)),parent.TESTS);ax.xaxis.tick_top();ax.set_yticks(range(len(tasks)),[p['tasks'][t]['label'] for t in tasks])
   for i,t in enumerate(tasks):
    for j,g in enumerate(parent.TESTS):ax.text(j,i,f'{vals[i,j]:+.2f} ± {np.std(grouped[t,g,metric],ddof=1):.3f}',ha='center',va='center',color='black',fontsize=9)
   ax.set_title(f"Raw − scaled {metric} · {p['tiers'][str(tier)]['n_train']:,} train · five paired seeds",pad=25);fig.colorbar(im,ax=ax,shrink=.5)
   for ext in ['png','pdf']:fig.savefig(PUB/f'delta_{tier}_{metric}.{ext}',dpi=180)
   plt.close(fig)
  report+=f'\n### Matrix {tier}: differences\n\n![Spearman change](delta_{tier}_spearman.png)\n\n[Pearson](delta_{tier}_pearson.png) · [R²](delta_{tier}_r2.png)\n'
 (PUB/'REPORT.md').write_text(report)

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('action',choices=['prepare','run','finalize']);ap.add_argument('--directory',type=Path,default=RAW);ap.add_argument('--task');ap.add_argument('--seed',type=int);ap.add_argument('--model',default='mlp_small');ap.add_argument('--device',default='cpu');a=ap.parse_args()
 {'prepare':lambda:prepare(a.directory),'run':lambda:run(a),'finalize':lambda:finalize(a.directory)}[a.action]()
