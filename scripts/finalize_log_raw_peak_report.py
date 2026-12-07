"""Compare saved raw-brightness predictions with matched baseline Spearman."""
import json
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.peak_rotation.common import read_csv, write_csv, digest
from scripts import peak_log_raw_brightness as raw
from scripts import peak_matrix_black_tests as baseline

def main():
 p=json.loads((raw.RAW/'protocol.json').read_text()); out=raw.PUB
 assert digest(baseline.PUB/'per_seed_metrics.csv')==p['baseline_sha256']
 base=read_csv(baseline.PUB/'per_seed_metrics.csv')
 lookup={(r['task'],int(r['seed']),r['test_gene']):float(r['spearman']) for r in base}
 tests=['cgreGFP','cgre132','cgre1338','cgre4111','cgre9708','Minis']; rows=[]
 parent=json.loads((baseline.parent.RAW/'protocol.json').read_text())
 wt_task=next(t for t,s in parent['tasks'].items() if s['tier']==1 and s['source_groups']==['cgreGFP'])
 for gene in tests:
  for seed in p['seeds']:
   b=lookup[wt_task,seed,gene]
   ref=next(r for r in base if r['task']==wt_task and int(r['seed'])==seed and r['test_gene']==gene)
   rows.append(dict(source='cgreGFP',test_gene=gene,seed=seed,n_test=int(ref['n']),baseline=b,raw=b,delta=0.))
 for task,spec in p['tasks'].items():
  for seed in p['seeds']:
   folder=raw.RAW/'fits'/task/'mlp_small'/str(seed)
   done=json.loads((folder/'complete.json').read_text())
   assert done['protocol_sha256']==digest(raw.RAW/'protocol.json')
   assert done['predictions_sha256']==digest(folder/'predictions.csv')
   pred=read_csv(folder/'predictions.csv')
   for gene in tests:
    a=[r for r in pred if baseline.parent.group(r['gene'])==gene]
    score=float(spearmanr([float(r['y_true']) for r in a],[float(r['y_pred']) for r in a]).statistic)
    b=lookup[task,seed,gene]
    rows.append(dict(source=spec['label'],test_gene=gene,seed=seed,n_test=len(a),baseline=b,raw=score,delta=score-b))
 write_csv(out/'per_seed_comparison.csv',rows)
 summary=[]
 for source in ['cgreGFP']+[v['label'] for v in p['tasks'].values()]:
  for gene in tests:
   rr=[r for r in rows if r['source']==source and r['test_gene']==gene]
   r=dict(source=source,test_gene=gene)
   for metric in ['baseline','raw','delta']:
    vals=[x[metric] for x in rr];r[metric]=np.mean(vals);r[metric+'_sd']=np.std(vals,ddof=1)
   summary.append(r)
 write_csv(out/'summary.csv',summary)
 sources=list(dict.fromkeys(r['source'] for r in summary))
 for metric,title in [('baseline','Baseline fluorescence'),('raw','log10(raw brightness)'),('delta','Raw minus baseline')]:
  vals=np.array([[next(r[metric] for r in summary if r['source']==s and r['test_gene']==g) for g in tests] for s in sources])
  fig,ax=plt.subplots(figsize=(11,7),layout='constrained'); lim=max(.05,float(abs(vals).max())) if metric=='delta' else 1
  im=ax.imshow(vals,cmap='PuOr',vmin=-lim,vmax=lim,aspect='auto')
  ax.set_xticks(range(len(tests)),tests);ax.set_yticks(range(len(sources)),sources)
  for i,s in enumerate(sources):
   for j,g in enumerate(tests):
    r=next(r for r in summary if r['source']==s and r['test_gene']==g)
    ax.text(j,i,f"{r[metric]:.3f}\n± {r[metric+'_sd']:.3f}",ha='center',va='center',color='black',fontweight='bold' if np.isclose(r[metric], vals[i,:].max(), rtol=0, atol=1e-12) else 'normal')
  ax.set(title=title+' · test Spearman\nMLP · 2,508 train · 836 validation · seeds 42–44',xlabel='Frozen test landscape',ylabel='Training source');fig.colorbar(im,ax=ax)
  for ext in ['png','pdf']:fig.savefig(out/f'{metric}_spearman.{ext}',dpi=220)
  plt.close(fig)
 # WT is already on its original scale; reuse its matched fits.
 parent=json.loads((baseline.parent.RAW/'protocol.json').read_text())
 wt_task=next(t for t,s in parent['tasks'].items() if s['tier']==1 and s['source_groups']==['cgreGFP'])
 text=['# Does fluorescence scaling affect transfer?','','Status: complete — 15/15 MLP fits, seeds 42–44.','','## Design','','2,508 training and 836 validation sequences per source. Same frozen splits and MLP settings as the baseline. For artificial peaks and Minis, training/validation use the uploaded **log10(raw brightness), with no rank normalization**. Test labels stay unchanged; Spearman evaluates ranking, so it does not require matching numerical units. Manually added WT controls are excluded.','','**cgre WT is already on its original (raw) scale, as confirmed by the data owner.** Its matched existing fits are reused. The four artificial peaks and pooled Minis were refitted using log10(raw brightness). Rows and columns both contain cgre WT, four peaks and pooled Minis (6×6). The cgre WT difference is zero because its training labels are unchanged. Existing WT targets retain their original numerical representation; no additional transform is applied.','','Bold cells mark the highest mean in each test column (including within-landscape fits); in the difference heatmap, bold marks the largest increase. Table bold marks the highest mean in each row.','','![Raw Spearman](raw_spearman.png)','','![Paired difference](delta_spearman.png)','','## WT versus transfer from other artificial peaks','','Target peak itself and Minis are excluded when selecting the best other artificial peak. Best-source selection is descriptive, not independent validation.','','| Test | WT baseline | Best other peak: baseline | Best other peak: raw |','|---|---:|---:|---:|']
 wins=[0,0]
 for g in tests[1:5]:
  wt=np.mean([lookup[wt_task,s,g] for s in p['seeds']]); rr=[r for r in summary if r['test_gene']==g and r['source'] in tests[1:5] and r['source']!=g]
  b=max(rr,key=lambda r:r['baseline']);a=max(rr,key=lambda r:r['raw']);wins[0]+=wt>b['baseline'];wins[1]+=wt>a['raw']
  best=max(wt,b['baseline'],a['raw'])
  def fmt(v):
   return f"**{v:.3f}**" if np.isclose(v,best,rtol=0,atol=1e-12) else f"{v:.3f}"
  text.append(f"| {g} | {fmt(wt)} | {fmt(b['baseline'])} ({b['source']}) | {fmt(a['raw'])} ({a['source']}) |")
 transfer=[r for r in summary if r['source']!=r['test_gene'] and r['source']!='cgreGFP']
 text+=['','## Interpretation','','**Corrected comparison: peaks and Minis are trained on log10(raw brightness). The earlier direct-brightness results are superseded. The paired differences below quantify the effect under the fixed training protocol; they do not establish that scaling alone explains transferability.**','',f"Across {len(transfer)} off-diagonal source/test comparisons (including Minis), mean raw-minus-baseline Spearman is {np.mean([r['delta'] for r in transfer]):+.3f}; range {min(r['delta'] for r in transfer):+.3f} to {max(r['delta'] for r in transfer):+.3f}.", '',f"WT beats the best other artificial source on {wins[0]}/4 peaks with baseline labels and {wins[1]}/4 with raw training labels. This is a fixed-training-protocol sensitivity experiment: changing target scale also changes MSE gradients and optimization. Three seeds do not establish a general causal explanation or statistical significance.",'','[Per-seed results](per_seed_comparison.csv) · [Means and SD](summary.csv) · [Baseline heatmap](baseline_spearman.png) · [Protocol](protocol.json)']
 (out/'REPORT.md').write_text('\n'.join(text)+'\n')
 print('\n'.join(text[-14:]))
if __name__=='__main__':main()
