"""Assemble matched direct-versus-classification/regression evidence."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/classification_regression_overview'
GENES = ['cgreGFP', 'cgre132', 'cgre1338', 'cgre4111', 'cgre9708']
METRICS = {'r2': ('R²', 'R²'), 'spearman': ('Spearman ρ', 'Spearman')}


def read(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def paired_long(path, direct_name, classreg_name, metric):
    values = {}
    for row in read(path):
        if row['metric'] == metric and row['model'] in (direct_name, classreg_name):
            values[row['gene'], row['model']] = float(row['mean'])
    return {gene: (values[gene, direct_name], values[gene, classreg_name]) for gene in GENES}


def paired_wide(path, direct_name, classreg_name, metric):
    values = {}
    for row in read(path):
        if row['model'] in (direct_name, classreg_name):
            values[row['gene'], row['model']] = float(row[f'{metric}_mean'])
    return {gene: (values[gene, direct_name], values[gene, classreg_name]) for gene in GENES}


def predictor_pairs(metric):
    rows = read(ROOT/'results/cgre_predictor_study/summary.csv')
    result = {}
    for encoding, model, label in [
        ('ESM-2','MLP','Floor hurdle · ESM-2 MLP'),
        ('OHE','CNN','Floor hurdle · OHE CNN'),
        ('ESM-2','XGBoost','Floor hurdle · ESM-2 XGBoost'),
        ('OHE','XGBoost','Floor hurdle · OHE XGBoost'),
        ('ProteinBERT','MLP','Floor hurdle · ProteinBERT MLP'),
        ('ProteinBERT','XGBoost','Floor hurdle · ProteinBERT XGBoost')]:
        subset = [row for row in rows if row['encoding']==encoding and row['model']==model]
        values = {(row['gene'], row['prediction']):float(row[f'{metric}_mean']) for row in subset}
        result[label] = {gene:(values[gene,'direct'],values[gene,'hurdle']) for gene in GENES}
    return result


def experiments(metric):
    return {
        'Floor hurdle · ESM-2 Ridge': paired_long(
            ROOT/'results/hurdle_esm_ridge_seed42_46/summary.csv','direct','hurdle_soft',metric),
        **predictor_pairs(metric),
        'Two-GMM gate · OHE Linear': paired_wide(
            ROOT/'results/gmm_gated_linear_seed42_46/summary.csv','direct','gmm_gate',metric),
        'Two-GMM gate · OHE CNN': paired_wide(
            ROOT/'results/gmm_gated_cnn_seed42_46/summary.csv','direct','gmm_gate',metric)}


def plot(metric, values, valley_delta):
    symbol, title_word = METRICS[metric]
    labels=list(values); matrix=np.array([[values[label][gene][1]-values[label][gene][0]
                                           for gene in GENES] for label in labels])
    cmap=LinearSegmentedColormap.from_list('delta',['#C51B7D','#F7F7F7','#2166AC'])
    bound=max(abs(matrix.min()),abs(matrix.max()))
    fig=plt.figure(figsize=(16,10));grid=fig.add_gridspec(1,2,width_ratios=[2.5,1],wspace=.32)
    ax=fig.add_subplot(grid[0,0]);image=ax.imshow(matrix,aspect='auto',cmap=cmap,
        norm=TwoSlopeNorm(vmin=-bound,vcenter=0,vmax=bound))
    ax.set_xticks(range(len(GENES)),GENES,rotation=30,ha='right',fontsize=12)
    ax.set_yticks(range(len(labels)),labels,fontsize=11)
    ax.set_title(f'A  Change in {symbol}: classification–regression minus matched direct model',fontsize=15,pad=14)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value=matrix[i,j]; ax.text(j,i,f'{value:+.3f}',ha='center',va='center',
                color='white' if abs(value)>.55*bound else '#20242A',fontsize=10,fontweight='bold')
    colorbar=fig.colorbar(image,ax=ax,fraction=.035,pad=.03)
    colorbar.set_label(f'Δ{symbol} (higher is better)',fontsize=12)
    ax2=fig.add_subplot(grid[0,1]);colors=['#2166AC' if value>=0 else '#C51B7D' for value in valley_delta]
    bars=ax2.bar([str(seed) for seed in range(42,47)],valley_delta,color=colors)
    ax2.axhline(0,color='#333333',lw=.8)
    padding=max(.01,.08*(max(valley_delta)-min(valley_delta)))
    ax2.set_ylim(min(valley_delta)-padding,max(max(valley_delta)+padding,padding))
    ax2.set(xlabel='Seed',ylabel=f'Δ{symbol}',title='B  Separate KDE-valley MLPs')
    for bar,value in zip(bars,valley_delta):
        offset=.025*(ax2.get_ylim()[1]-ax2.get_ylim()[0])
        ax2.text(bar.get_x()+bar.get_width()/2,value-offset if value<0 else value+offset,
                 f'{value:+.3f}',ha='center',va='top' if value<0 else 'bottom',fontsize=10)
    if metric == 'r2':
        ax2.text(.5,.96,'Classifier collapsed\nin seeds 44 and 46',transform=ax2.transAxes,
                 ha='center',va='top',color='#8A1553',fontsize=11,fontweight='bold')
    fig.suptitle(f'Classification–regression: matched {title_word} comparison',fontsize=20,y=.99)
    fig.subplots_adjust(top=.91,bottom=.18,left=.27,right=.96)
    for extension in ['png','pdf','svg']:
        fig.savefig(OUT/f'{metric}_delta_overview.{extension}',dpi=300,bbox_inches='tight')
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    valley = read(ROOT/'results/valley_mlp_cgre_seed42_46/all_metrics.csv')
    evidence=[]
    for metric in METRICS:
        current=experiments(metric)
        for experiment, by_gene in current.items():
            for gene, (direct, classreg) in by_gene.items():
                evidence.append(dict(metric=metric,experiment=experiment,unit='landscape',
                    gene=gene,seed='',direct=direct,classreg=classreg,delta=classreg-direct))
        valley_values={(int(row['seed']),row['method']):float(row[metric]) for row in valley}
        valley_delta=[]
        for seed in range(42,47):
            direct=valley_values[seed,'direct'];classreg=valley_values[seed,'soft']
            valley_delta.append(classreg-direct)
            evidence.append(dict(metric=metric,experiment='KDE-valley · separate OHE MLPs',
                unit='seed',gene='cgreGFP',seed=seed,direct=direct,classreg=classreg,
                delta=classreg-direct))
        plot(metric,current,valley_delta)
    with (OUT/'metric_evidence.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(evidence[0]));writer.writeheader();writer.writerows(evidence)
    # Keep the original R²-only table as a stable link for earlier readers.
    r2=[row for row in evidence if row['metric']=='r2']
    with (OUT/'r2_evidence.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(r2[0]));writer.writeheader();writer.writerows(r2)


if __name__ == '__main__':
    main()
