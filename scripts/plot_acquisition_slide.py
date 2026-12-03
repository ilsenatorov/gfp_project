"""Compact slide figures from frozen acquisition benchmark results; no refitting."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/presentation_model_acquisition'
strategies=['random','distance','uncertainty','fitness_high','fitness_low','uncertainty_fitness_high','uncertainty_fitness_low','uncertainty_distance']
labels=['Random','Distance','Uncertainty','High fitness','Low fitness','Uncertainty + high fitness','Uncertainty + low fitness','Uncertainty + distance']
colors=['#626262','#0072B2','#CC79A7','#E69F00','#56B4E9','#AD668D','#9378AF','#5D5592']
plt.rcParams.update({'font.size':16,'axes.titlesize':21,'axes.labelsize':17,'pdf.fonttype':42,'ps.fonttype':42})
OUT.mkdir(exist_ok=True)
for metric,title in [('spearman','Test Spearman correlation'),('r2','Test R²')]:
 fig,axs=plt.subplots(2,2,figsize=(17,10),sharex=True,layout='constrained')
 for col,gene in enumerate(['cgre','amac']):
  rows=list(csv.DictReader((ROOT/f'results/{gene}_active_learning_seed42_44/all_seeded_metrics.csv').open()))
  for row,model in enumerate(['CNN_Jannis_OHE','mlp_small']):
   ax=axs[row,col]; means=[];errors=[]
   for s in strategies:
    values=[float(r[metric]) for r in rows if r['round']=='10' and r['model']==model and r['strategy']==s]
    assert len(values)==3
    means.append(np.mean(values));errors.append(np.std(values,ddof=1))
   ax.barh(np.arange(8),means,xerr=errors,color=colors,capsize=3,error_kw={'elinewidth':1.2})
   ax.set_yticks(range(8),labels if col==0 else ['']*8);ax.invert_yaxis()
   ax.set_title(f'{gene}GFP · '+('CNN' if row==0 else 'MLP ensemble'))
   ax.axvline(means[0],color='#626262',ls='--',lw=1,alpha=.6)
   ax.set_xlim(-.3,1.02);ax.axvline(0,color='#cccccc',lw=.8)
   ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
   if row==1:ax.set_xlabel(title)
 fig.suptitle('Acquisition strategy comparison\nFinal round · mean ± SD across 3 seeds',fontsize=24)
 for ext in ['png','pdf']:fig.savefig(OUT/f'acquisition_final_{metric}.{ext}',dpi=220,bbox_inches='tight')
 plt.close(fig)
