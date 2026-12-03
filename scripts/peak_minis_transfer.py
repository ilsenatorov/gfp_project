"""Transfer from WT or all other artificial landscapes to one large peak.

Two comparisons are frozen together:
1. maximum available source data, allowing source sizes to differ;
2. a matched 14,709-record training budget plus an in-domain cgreGFP reference.

The target landscape never contributes to training or validation. Minis are
aggregated to unique protein sequences before deterministic 80/20 splitting.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from scripts import extended_peak_transfer as base
from scripts.peak_rotation.common import ROOT, DATA, PEAKS, digest, read_csv, write_csv
from scripts.prepare_data import Excluded, read_fasta, reconstruct
from scripts.peak_selection_training import train_cnn
from scripts.train_aubin import train, predict_encoded
from scripts.transfer_benchmark.models import AlignedModel, AlignedOHECNN, encode_aligned
from scripts.peak_rotation.run import predict_cnn
from scripts.regression_metrics import metrics

RAW = Path('/data/users/akolchina/gfp_project/peak_minis_transfer_seed42_46')
PUB = ROOT / 'results/peak_minis_transfer_seed42_46'
MINI_RAW = ROOT / 'data/raw/nt/240228__ntdata_cgre12minis_c075-genotypes__err1__cgreWTgates.csv'
FASTA = ROOT / 'data/raw/aa/references/protein_seqs.fa'
MINIS = ['cgre13', 'cgre567', 'cgre575', 'cgre3224', 'cgre1414', 'cgre626',
         'cgre2880', 'cgre900x', 'cgre121', 'cgre83', 'cgre985']
MODELS = ['mlp_small', 'CNN_Jannis_OHE']
SEEDS = list(range(42, 47))
MATCHED_TRAIN = 14709
CNN_SETTINGS = dict(epochs=120, min_epochs=60, patience=20,
                    batch_size=64, lr=.0003, weight_decay=.0001)
MLP_SETTINGS = dict(epochs=30, patience=10, batch_size=32, lr=.001)


def hashes():
    paths = ['peak_minis_transfer.py', 'peak_selection_training.py',
             'extended_peak_transfer.py', 'peak_rotation/run.py', 'train_aubin.py',
             'transfer_benchmark/models.py', 'aubin_model.py', 'baseline_models.py',
             'esm_benchmark/models.py', 'regression_metrics.py', 'prepare_data.py']
    return {p: digest(ROOT/'scripts'/p) for p in paths}


def mini_records():
    refs = read_fasta(FASTA)
    grouped = defaultdict(lambda: [[], []])
    with MINI_RAW.open(newline='') as handle:
        import csv
        for row in csv.DictReader(handle):
            try:
                sequence, _, _ = reconstruct(row['aa_genotype'], refs[row['gene']])
                value, weight = float(row['brightness']), float(row['pseudocell_count'])
                if not math.isfinite(value) or value <= 1 or not math.isfinite(weight) or weight <= 0:
                    continue
            except (Excluded, ValueError, KeyError):
                continue
            grouped[row['gene'], sequence][0].append(value)
            grouped[row['gene'], sequence][1].append(weight)
    records = []
    for (gene, sequence), (values, weights) in grouped.items():
        mean = math.fsum(v*w for v,w in zip(values,weights))/math.fsum(weights)
        token = hashlib.sha256((gene+'\0'+sequence).encode()).hexdigest()[:20]
        records.append(dict(record_id='mini_'+token, gene=gene, sequence=sequence,
                            target_log10=math.log10(mean), source='minis'))
    by_gene = defaultdict(list)
    for row in records: by_gene[row['gene']].append(row)
    result = []
    for gene in MINIS:
        ordered = sorted(by_gene[gene], key=lambda r: hashlib.sha256((r['record_id']+'|split-v1').encode()).hexdigest())
        n_validation = max(1, int(round(.2*len(ordered))))
        for i,row in enumerate(ordered):
            result.append({**row, 'split': 'validation' if i < n_validation else 'train'})
    assert len(result) == 4725 and {r['gene'] for r in result} == set(MINIS)
    return result


def allocate_balanced(pools, total, seed):
    """Water-fill landscape quotas, then take seeded records within each source."""
    names = sorted(pools)
    if total > sum(map(len, pools.values())): raise ValueError('Insufficient source records')
    allocation = {name: 0 for name in names}
    remaining = total
    while remaining:
        active = [g for g in names if allocation[g] < len(pools[g])]
        level = min(allocation[g] for g in active)
        candidates = [g for g in active if allocation[g] == level]
        for gene in candidates:
            if not remaining: break
            allocation[gene] += 1; remaining -= 1
    selected = []
    for index,gene in enumerate(names):
        rng = np.random.default_rng(np.random.SeedSequence([seed, index, 9187]))
        order = rng.permutation(len(pools[gene]))
        selected.extend(pools[gene][i] for i in order[:allocation[gene]])
    assert len(selected) == total and all(allocation[g] >= 1 for g in names)
    return selected, allocation


def task_specs(matched_validation):
    specs = {
        'max_wt': dict(kind='wt', budget='maximum', sources=['cgreGFP'],
                       targets=list(PEAKS), n_validation=4903),
        'matched_wt': dict(kind='wt', budget='matched', sources=['cgreGFP'],
                           targets=['cgreGFP', *PEAKS], n_train=MATCHED_TRAIN,
                           n_validation=matched_validation),
    }
    for target in PEAKS:
        sources = [g for g in PEAKS if g != target] + MINIS
        specs[f'max_diverse__{target}'] = dict(kind='diverse', budget='maximum',
            sources=sources, targets=[target])
        specs[f'matched_diverse__{target}'] = dict(kind='diverse', budget='matched',
            sources=sources, targets=[target], n_train=MATCHED_TRAIN,
            n_validation=matched_validation)
    return specs


def audit(directory):
    """Fail before submission if a split leaks or violates its frozen budget."""
    protocol = json.loads((directory/'protocol.json').read_text())
    table = load_table(directory)
    tests = read_csv(directory/'test_records.csv')
    test_by_gene = defaultdict(set)
    test_sequences_by_gene = defaultdict(set)
    for row in tests:
        test_by_gene[row['gene']].add(row['record_id'])
        test_sequences_by_gene[row['gene']].add(table[row['record_id']]['sequence'])
    audit_rows = []
    for task, spec in protocol['tasks'].items():
        for seed in protocol['seeds']:
            path = directory/'subsets'/task/f'{seed}.csv'
            assert digest(path) == protocol['manifests'][str(path.relative_to(directory))]
            manifest = read_csv(path)
            train = [row for row in manifest if row['role'] == 'train']
            validation = [row for row in manifest if row['role'] == 'validation']
            train_ids = {row['record_id'] for row in train}
            validation_ids = {row['record_id'] for row in validation}
            assert len(train_ids) == len(train) == spec['n_train']
            assert len(validation_ids) == len(validation) == spec['n_validation']
            assert train_ids.isdisjoint(validation_ids)
            assert {row['gene'] for row in train + validation} <= set(spec['sources'])
            if spec['kind'] == 'diverse':
                assert {row['gene'] for row in train} == set(spec['sources'])
                assert {row['gene'] for row in validation} == set(spec['sources'])
            source_ids = train_ids | validation_ids
            source_sequences = {table[record_id]['sequence'] for record_id in source_ids}
            for target in spec['targets']:
                assert source_ids.isdisjoint(test_by_gene[target])
                assert source_sequences.isdisjoint(test_sequences_by_gene[target])
                if spec['kind'] == 'diverse':
                    assert target not in {row['gene'] for row in train + validation}
            audit_rows.append(dict(task=task, seed=seed, n_train=len(train),
                                   n_validation=len(validation), status='pass'))
    write_csv(directory/'split_audit.csv', audit_rows)
    print(f'Audit passed for {len(audit_rows)} task/seed splits')


def prepare(directory):
    if (directory/'protocol.json').exists(): raise FileExistsError('Frozen protocol exists')
    canonical = [r for r in read_csv(DATA) if r['gene'] in ['cgreGFP', *PEAKS]]
    minis = mini_records(); all_rows = canonical + minis
    assert len({r['record_id'] for r in all_rows}) == len(all_rows)
    assert all(len(r['sequence']) == 235 for r in all_rows)
    assert len({r['sequence'] for r in all_rows}) == len(all_rows), 'Sequence overlap would leak across landscapes'
    table = {r['record_id']: r for r in all_rows}
    pools = {}
    for gene in ['cgreGFP', *PEAKS, *MINIS]:
        rows = [r for r in all_rows if r['gene'] == gene]
        pools[gene, 'train_max'] = [r for r in rows if r['split'] in ('train','test')]
        pools[gene, 'validation'] = [r for r in rows if r['split'] == 'validation']
    # Match validation size to the smallest target-specific diverse source pool.
    diverse_validation = []
    for target in PEAKS:
        genes = [g for g in PEAKS if g != target] + MINIS
        diverse_validation.append(sum(len(pools[g,'validation']) for g in genes))
    matched_validation = min(4903, min(diverse_validation))
    specs = task_specs(matched_validation)
    directory.mkdir(parents=True); (directory/'condor').mkdir()
    write_csv(directory/'mini_records.csv', minis)
    tests = [dict(record_id=r['record_id'], gene=r['gene']) for r in canonical
             if r['gene'] in ['cgreGFP', *PEAKS] and r['split'] == 'test']
    write_csv(directory/'test_records.csv', tests)
    manifests, counts = {}, []
    for task,spec in specs.items():
        for seed in SEEDS:
            if spec['kind'] == 'wt':
                train_pool = ([r for r in canonical if r['gene']=='cgreGFP' and r['split']=='train']
                              if spec['budget']=='matched' else pools['cgreGFP','train_max'])
                val_pool = pools['cgreGFP','validation']
                if spec['budget'] == 'matched':
                    rng=np.random.default_rng(np.random.SeedSequence([seed,771]))
                    validation=[val_pool[i] for i in rng.permutation(len(val_pool))[:matched_validation]]
                else: validation=val_pool
                training=train_pool; allocation={'cgreGFP':len(training)}
            else:
                train_pools={g:pools[g,'train_max'] for g in spec['sources']}
                val_pools={g:pools[g,'validation'] for g in spec['sources']}
                if spec['budget']=='maximum':
                    training=[r for g in spec['sources'] for r in train_pools[g]]
                    validation=[r for g in spec['sources'] for r in val_pools[g]]
                    allocation={g:len(train_pools[g]) for g in spec['sources']}
                else:
                    training,allocation=allocate_balanced(train_pools,MATCHED_TRAIN,seed)
                    validation,val_allocation=allocate_balanced(val_pools,matched_validation,seed+10000)
            manifest=[dict(record_id=r['record_id'],gene=r['gene'],role='train') for r in training]
            manifest += [dict(record_id=r['record_id'],gene=r['gene'],role='validation') for r in validation]
            path=directory/'subsets'/task/f'{seed}.csv'; write_csv(path,manifest)
            manifests[str(path.relative_to(directory))]=digest(path)
            for gene,n in allocation.items():
                counts.append(dict(task=task,seed=seed,role='train',gene=gene,n=n))
            for gene in spec['sources']:
                counts.append(dict(task=task,seed=seed,role='validation',gene=gene,
                                   n=sum(r['gene']==gene for r in validation)))
            specs[task]['n_train']=len(training); specs[task]['n_validation']=len(validation)
    write_csv(directory/'sample_counts.csv',counts)
    protocol=dict(seeds=SEEDS,models=MODELS,tasks=specs,matched_train=MATCHED_TRAIN,
        matched_validation=matched_validation,cnn_settings=CNN_SETTINGS,
        mlp_settings=MLP_SETTINGS,dataset_sha256=digest(DATA),mini_raw_sha256=digest(MINI_RAW),
        fasta_sha256=digest(FASTA),mini_records_sha256=digest(directory/'mini_records.csv'),
        tests_sha256=digest(directory/'test_records.csv'),manifests=manifests,
        source_hashes=hashes(),target_policy='Target absent from train and validation; original target test frozen.',
        maximum_policy='Source train uses original train+test; original source validation remains validation.',
        matched_policy='Capped equal water-filling across every source landscape; seeded sampling within landscape.')
    (directory/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    audit(directory)
    lines=[]; nodes=[]
    for task in specs:
        for model in MODELS:
            for seed in SEEDS:
                node=f'FIT_{len(nodes):03d}';nodes.append(node);gpu=int(model.startswith('CNN'))
                lines += [f'JOB {node} condor/peak_minis_transfer.sub',
                    f'VARS {node} directory="{directory}" task="{task}" model="{model}" seed="{seed}" gpu="{gpu}" memory="{10 if gpu else 8}GB" device="{"cuda" if gpu else "cpu"}"',
                    f'CATEGORY {node} {"GPU" if gpu else "CPU"}']
    lines += ['JOB FINAL condor/peak_minis_transfer_finalize.sub',f'VARS FINAL directory="{directory}"',
              'PARENT '+' '.join(nodes)+' CHILD FINAL','MAXJOBS GPU 20','MAXJOBS CPU 40']
    (ROOT/'condor/peak_minis_transfer.dag').write_text('\n'.join(lines)+'\n')
    PUB.mkdir(parents=True,exist_ok=True)
    for name in ['protocol.json','sample_counts.csv','split_audit.csv']:
        shutil.copy2(directory/name,PUB/name)
    print(json.dumps(dict(jobs=len(nodes),matched_validation=matched_validation,
          task_sizes={k:(v['n_train'],v['n_validation']) for k,v in specs.items()}),indent=2))


def load_table(directory):
    return {r['record_id']:r for r in read_csv(DATA)+read_csv(directory/'mini_records.csv')}


def run(args):
    directory=args.directory; p=json.loads((directory/'protocol.json').read_text())
    assert p['source_hashes']==hashes() and p['dataset_sha256']==digest(DATA)
    assert args.task in p['tasks'] and args.seed in p['seeds']
    out=directory/'fits'/args.task/args.model/str(args.seed);out.mkdir(parents=True,exist_ok=True)
    complete=out/'complete.json'
    if complete.exists():
        assert json.loads(complete.read_text())['protocol_sha256']==digest(directory/'protocol.json');return
    table=load_table(directory); path=directory/'subsets'/args.task/f'{args.seed}.csv'
    assert digest(path)==p['manifests'][str(path.relative_to(directory))]
    manifest=read_csv(path); training=[table[r['record_id']] for r in manifest if r['role']=='train']
    validation=[table[r['record_id']] for r in manifest if r['role']=='validation']
    spec=p['tasks'][args.task]; assert all(r['gene'] in spec['sources'] for r in training+validation)
    tests_table={r['record_id']:r for r in read_csv(DATA)}
    tests=[tests_table[r['record_id']] for r in read_csv(directory/'test_records.csv') if r['gene'] in spec['targets']]
    assert all(r['gene'] not in spec['sources'] for r in tests if args.task.startswith(('max_diverse','matched_diverse')))
    rows=training+validation+tests;n=len(training);v=len(validation)
    ids=dict(train=np.arange(n),validation=np.arange(n,n+v),test=np.arange(n+v,len(rows)))
    x=encode_aligned(rows,dict(length=235,mapping={g:list(range(235)) for g in ['cgreGFP',*PEAKS,*MINIS]}))
    y=np.asarray([float(r['target_log10']) for r in rows])
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        if args.model.startswith('CNN'):
            if args.device!='cuda':raise ValueError('CNN requires CUDA')
            model=AlignedOHECNN(235).to(args.device)
            history,best,center,scale=train_cnn(model,x,y,ids,args.seed,args.device,p['cnn_settings'])
            predictions=predict_cnn(model,x,ids['test'],args.device,center,scale)
            val_predictions=predict_cnn(model,x,ids['validation'],args.device,center,scale)
        else:
            model=AlignedModel(235,args.model);s=p['mlp_settings']
            history,best=train(model,x[ids['train']],torch.tensor(y[ids['train']],dtype=torch.float32),
                x[ids['validation']],torch.tensor(y[ids['validation']],dtype=torch.float32),
                args.seed,s['epochs'],s['patience'],s['batch_size'],s['lr'])
            center,scale=0.,1.;predictions=predict_encoded(model,x[ids['test']]).numpy()
            val_predictions=predict_encoded(model,x[ids['validation']]).numpy()
    val_sd=float(np.std(y[ids['validation']]));pred_sd=float(np.std(val_predictions))
    qc=dict(validation_true_sd=val_sd,validation_prediction_sd=pred_sd,
            prediction_sd_ratio=pred_sd/max(val_sd,1e-12),best_epoch=best,
            best_validation_mse=float(min(r['validation_mse'] for r in history)))
    write_csv(out/'predictions.csv',[dict(record_id=r['record_id'],gene=r['gene'],
        y_true=float(r['target_log10']),y_pred=float(q)) for r,q in zip(tests,predictions)])
    write_csv(out/'history.csv',history);torch.save(dict(state_dict=model.cpu().state_dict(),
        center=center,scale=scale,best_epoch=best),out/'model.pt')
    complete.write_text(json.dumps(dict(protocol_sha256=digest(directory/'protocol.json'),
        predictions_sha256=digest(out/'predictions.csv'),qc=qc))+'\n')


def finalize(directory):
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p=json.loads((directory/'protocol.json').read_text()); rows=[];qc_rows=[]
    for task,spec in p['tasks'].items():
        for model in MODELS:
            for seed in SEEDS:
                out=directory/'fits'/task/model/str(seed);c=json.loads((out/'complete.json').read_text())
                assert c['protocol_sha256']==digest(directory/'protocol.json') and c['predictions_sha256']==digest(out/'predictions.csv')
                qc_rows.append(dict(task=task,model=model,seed=seed,**c['qc']))
                if model.startswith('CNN') and c['qc']['prediction_sd_ratio'] < .05:
                    raise RuntimeError(f'Collapsed CNN excluded from publication: {task}, seed {seed}')
                pred=read_csv(out/'predictions.csv')
                for target in spec['targets']:
                    values=[r for r in pred if r['gene']==target]
                    if not values:continue
                    score=metrics([float(r['y_true']) for r in values],[float(r['y_pred']) for r in values])
                    rows.append(dict(task=task,target=target,model=model,seed=seed,
                        n_train=spec['n_train'],n_validation=spec['n_validation'],**score))
    df=pd.DataFrame(rows);df.to_csv(PUB/'per_seed_metrics.csv',index=False)
    pd.DataFrame(qc_rows).to_csv(PUB/'training_qc.csv',index=False)
    summary=df.groupby(['task','target','model','n_train','n_validation'])[['pearson','spearman','r2']].agg(['mean','std'])
    summary.to_csv(PUB/'summary.csv')
    colors=['#CC79A7','#56B4E9'];labels=['MLP','CNN on OHE']
    for design in ['maximum','matched']:
      for metric,label in [('pearson','Pearson r'),('spearman','Spearman ρ'),('r2','R²')]:
        fig,axes=plt.subplots(2,2,figsize=(17,10),sharey=True)
        for ax,target in zip(axes.flat,PEAKS):
            tasks=(['max_wt',f'max_diverse__{target}'] if design=='maximum'
                   else ['matched_wt',f'matched_diverse__{target}','matched_wt'])
            targets=([target,target] if design=='maximum' else [target,target,'cgreGFP'])
            tick=[]
            for task,tgt in zip(tasks,targets):
                n=p['tasks'][task]['n_train'];tick.append(('WT → '+target if task.endswith('wt') and tgt==target else
                    'Other + Minis → '+target if 'diverse' in task else 'WT → WT')+f'\nn={n:,}')
            for j,model in enumerate(MODELS):
                stats=[summary.loc[(task,tgt,model,p['tasks'][task]['n_train'],p['tasks'][task]['n_validation']),metric] for task,tgt in zip(tasks,targets)]
                x=np.arange(len(tasks))+(j-.5)*.36;means=[s['mean'] for s in stats]
                ax.bar(x,means,.36,yerr=[s['std'] for s in stats],capsize=3,color=colors[j],label=labels[j])
                if metric=='r2':
                    for xx,value in zip(x,means):
                        if value < -1:ax.plot(xx,-.97,marker='v',color='#333333',markersize=5)
            ax.set_title(target,fontsize=16);ax.set_xticks(range(len(tasks)),tick,fontsize=10)
            ax.set_ylim(-1,1);ax.set_ylabel(label,fontsize=14);ax.axhline(0,color='gray',lw=.6)
            ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        title=('Maximum available source data' if design=='maximum' else
               f'Matched source budget: {MATCHED_TRAIN:,} training sequences')
        fig.suptitle(title,fontsize=20);fig.legend(*axes.flat[0].get_legend_handles_labels(),
            loc='upper center',bbox_to_anchor=(.5,.95),ncol=2,frameon=False)
        fig.tight_layout(rect=(0,0,1,.91))
        for ext in ['png','pdf','svg']:fig.savefig(PUB/f'{design}_{metric}.{ext}',dpi=300,bbox_inches='tight')
        plt.close(fig)
    report=['# Transfer to artificial peaks from WT or all other artificial landscapes','',
      'Status: complete. All predefined CNN fits passed the source-validation variance QC; no collapsed seed is displayed.','',
      'Each large artificial peak is predicted from either natural cgreGFP WT data or the other three large artificial peaks plus all 11 Minis. Target records are absent from training and validation; evaluation uses the original frozen target test. Five seeds (42–46), MLP and CNN on OHE.','',
      '## Designs','',
      '**Maximum data:** each source keeps 20% for source-only validation and contributes all remaining records to training. Therefore source training sizes differ and are printed on the x-axis. This asks what works best when all available source data are used.','',
      f'**Matched budget:** every source condition uses {MATCHED_TRAIN:,} training and {p["matched_validation"]:,} source-validation records. The diverse mixture uses capped equal water-filling: every available large or Mini landscape contributes, small landscapes are exhausted first, and the remaining budget is distributed evenly among larger landscapes. WT → WT is the in-domain reference.','',
      'CNN training uses 60 mandatory epochs, up to 120 epochs, and 20-epoch patience counted only after epoch 60. Checkpoints use source-validation MSE only. A CNN is classified as collapsed before publication if its source-validation prediction SD is below 5% of the true source-validation SD; the finalizer refuses to publish in that case.','',
      '## Maximum-data comparison','']
    for metric in ['pearson','spearman','r2']:report += [f'![Maximum {metric}](maximum_{metric}.png)','']
    report += ['## Matched-budget comparison','']
    for metric in ['pearson','spearman','r2']:report += [f'![Matched {metric}](matched_{metric}.png)','']
    report += ['▼ marks mean R² below −1; tables retain exact values.','',
      '[Per-seed metrics](per_seed_metrics.csv) · [Summary](summary.csv) · [Training QC](training_qc.csv) · [Sample counts](sample_counts.csv) · [Split audit](split_audit.csv) · [Protocol](protocol.json)']
    (PUB/'REPORT.md').write_text('\n'.join(report)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','audit','run','finalize']);parser.add_argument('--directory',type=Path,default=RAW)
    parser.add_argument('--task');parser.add_argument('--model',choices=MODELS);parser.add_argument('--seed',type=int);parser.add_argument('--device',default='cpu')
    args=parser.parse_args()
    if args.action=='prepare':prepare(args.directory)
    elif args.action=='audit':audit(args.directory)
    elif args.action=='run':run(args)
    else:finalize(args.directory)
