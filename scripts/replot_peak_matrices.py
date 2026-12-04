"""Replot published matrix summaries; bold column leaders at displayed precision."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
ROOT=Path(__file__).resolve().parents[1]
PUB=ROOT/'results/peak_combination_matrix_seed42_46'
p=json.loads((PUB/'protocol.json').read_text())
rows=list(csv.DictReader((PUB/'summary.csv').open()))
controls=ROOT/'results/peak_matrix_species_controls_seed42_46'
if (controls/'summary.csv').exists():
 extra=json.loads((controls/'protocol.json').read_text())
 p['tasks'].update(extra['tasks'])
 rows.extend(csv.DictReader((controls/'summary.csv').open()))
genes=['cgreGFP','cgre132','cgre1338','cgre4111','cgre9708']
plt.rcParams.update({'font.size':12,'pdf.fonttype':42})
cmap=LinearSegmentedColormap.from_list('pink_blue',['#BD4386','#FAF8FA','#2675AE'])
for tier in [1,2,3]:
 names=[t for t,s in p['tasks'].items() if s['tier']==tier]
 species_order={name:i for i,name in enumerate(['cgreGFP','avGFP','amacGFP','ppluGFP'])}
 names.sort(key=lambda t: species_order.get(p['tasks'][t]['label'],len(species_order)))
 for metric in ['pearson','spearman','r2']:
  lookup={(r['task'],r['test_gene']):float(r['mean']) for r in rows if r['metric']==metric}
  sd_lookup={(r['task'],r['test_gene']):float(r['sd']) for r in rows if r['metric']==metric}
  sds=np.array([[sd_lookup[t,g] for g in genes] for t in names])
  values=np.array([[lookup[t,g] for g in genes] for t in names])
  displayed=np.array([[float(f'{v:.2f}') for v in row] for row in values])
  best=displayed==displayed.max(axis=0)
  fig,ax=plt.subplots(figsize=(17,max(7,len(names)*.43+2)),layout='constrained')
  im=ax.imshow(values,cmap=cmap,vmin=-1,vmax=1,aspect='auto')
  ax.set_xticks(range(5),genes);ax.xaxis.tick_top();ax.xaxis.set_label_position('top');ax.set_xlabel('Test landscape',labelpad=12)
  ax.set_yticks(range(len(names)),[p['tasks'][t]['label'] for t in names]);ax.set_ylabel('Training sources')
  for i in range(len(names)):
   for j in range(5):
    ax.text(j,i,f'{values[i,j]:.2f} ± {sds[i,j]:.3f}',ha='center',va='center',color='black',fontweight='bold' if best[i,j] else 'normal')
  label={'spearman':'Spearman','pearson':'Pearson','r2':'R²'}[metric]
  ax.set_title(f'MLP · {label} · {p["tiers"][str(tier)]["n_train"]:,} training sequences\n{tier}+ sources · mean ± SD across five seeds',pad=18)
  fig.colorbar(im,ax=ax,shrink=.6)
  for ext in ['png','pdf']:fig.savefig(PUB/f'matrix_{tier}_{metric}_mean_sd.{ext}',dpi=220,bbox_inches='tight')
  plt.close(fig)
