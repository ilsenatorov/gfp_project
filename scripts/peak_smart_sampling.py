"""Frozen nearest-sequence selection; no target fluorescence enters sampling."""
import argparse
import json
import shutil
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.sparse import csr_matrix
from scripts import peak_black_dots_transfer as base
from scripts import peak_minis_transfer_selected_aa as previous
from scripts import peak_minis_transfer as engine
from scripts.peak_rotation.common import ROOT, read_csv, write_csv, digest
from scripts.prepare_data import read_fasta

RAW = Path('/data/users/akolchina/gfp_project/peak_smart_sampling_seed42_46')
PUB = ROOT/'results/peak_smart_sampling_seed42_46'
INPUT = base.RAW/'records.csv'

def hashes():
    return {**previous.hashes(), str(Path(__file__).relative_to(ROOT)): digest(Path(__file__))}

def configure(directory):
    base.configure(directory)
    engine.PUB = PUB
    engine.hashes = hashes


def encode(sequences):
    return np.array([list(s.encode('ascii')) for s in sequences], dtype=np.int16)


def nearest_hamming(candidates, targets, reference, block=256):
    """Exact Hamming minimum using sparse mutation overlaps, bounded block memory.

    d(a,b)=n(a)+n(b)-shared_mutated_positions-identical_mutated_residues.
    Integer products avoid floating-point ranking ambiguity. Labels are not inputs.
    """
    def sparse(x):
        i,j=np.where(x != reference)
        pos=csr_matrix((np.ones(len(i),dtype=np.int16),(i,j)),shape=x.shape)
        aa=csr_matrix((np.ones(len(i),dtype=np.int16),(i,j*128+x[i,j])),shape=(len(x),x.shape[1]*128))
        return pos, aa, np.asarray(pos.sum(axis=1)).ravel()
    p,a,n=sparse(candidates); q,b,m=sparse(targets)
    out=np.empty(len(candidates),dtype=np.int16)
    for start in range(0,len(candidates),block):
        end=min(start+block,len(candidates))
        dist=n[start:end,None]+m[None,:]-(p[start:end]@q.T).toarray()-(a[start:end]@b.T).toarray()
        out[start:end]=dist.min(axis=1)
    return out


def prepare(directory):
    if (directory/'protocol.json').exists(): raise FileExistsError('Frozen protocol exists')
    directory.mkdir(parents=True,exist_ok=True); (directory/'condor').mkdir(exist_ok=True)
    rows=read_csv(INPUT); shutil.copy2(INPUT,directory/'records.csv')
    refs=read_fasta(previous.FASTA)
    tests=[dict(record_id=r['record_id'],gene=r['gene']) for r in rows if r['gene'] in previous.PEAKS and r['split']=='test']
    write_csv(directory/'test_records.csv',tests)
    tasks={}; manifests={}; counts=[]; budget_rows=[]
    wttrain=[r for r in rows if r['gene']=='cgreGFP' and r['split']!='validation']
    wtval=[r for r in rows if r['gene']=='cgreGFP' and r['split']=='validation']
    wt=encode([refs['cgreGFP'].rstrip('*')])[0]
    for target in previous.PEAKS:
        sources=[g for g in previous.PEAKS if g!=target]+previous.MINIS+[base.BLACK_GENE]
        allpool=[r for r in rows if r['gene'] in sources+['cgreGFP'] and r['split']!='validation']
        x=encode([r['sequence'] for r in allpool])
        centre=encode([refs[target].rstrip('*')])[0]
        distances={'centre':np.count_nonzero(x!=centre,axis=1),
                   'nearest':nearest_hamming(x,encode([r['sequence'] for r in rows if r['gene']==target]),wt)}
        write_csv(directory/'distances'/f'{target}.csv',[dict(record_id=r['record_id'],gene=r['gene'],distance_centre=int(distances['centre'][i]),distance_nearest=int(distances['nearest'][i])) for i,r in enumerate(allpool)])
        print('Distances complete:',target,flush=True)
        # Same validation budget in every arm for this target. Source validation is
        # sampled independently of distance and held fixed across training budgets.
        nval=min(len(wtval),sum(r['gene'] in sources and r['split']=='validation' for r in rows))
        for include in [False,True]:
            genes=sources+(['cgreGFP'] if include else [])
            inds=np.array([i for i,r in enumerate(allpool) if r['gene'] in genes])
            maximum=min(len(wttrain),len(inds))
            vp={g:[r for r in rows if r['gene']==g and r['split']=='validation'] for g in genes}
            for budget in [5000,10000,15000,maximum]:
                assert budget<=maximum
                budget_rows.append(dict(target=target,allow_natural=include,n_train=budget,n_validation=nval,maximum=maximum))
                for method in ['wt','centre','nearest']:
                    # WT baseline is shared between both inclusion settings/methods.
                    task=f'{target}__{budget}__'+('wt' if method=='wt' else f'{method}__{"with_wt" if include else "no_wt"}')
                    if task in tasks: continue
                    tasks[task]=dict(kind='wt' if method=='wt' else 'similarity',sources=['cgreGFP'] if method=='wt' else genes,targets=[target],n_train=budget,n_validation=nval,method=method,allow_natural=include if method!='wt' else None)
                    for seed in previous.SEEDS:
                        if method=='wt':
                            rng=np.random.default_rng(seed)
                            train=[wttrain[i] for i in rng.permutation(len(wttrain))[:budget]]
                            val,_=engine.allocate_balanced({'cgreGFP':wtval},nval,seed+10000)
                        else:
                            # Seeded tie-breaking; nested prefixes across budgets.
                            tie=np.random.default_rng(seed).random(len(allpool))
                            order=inds[np.lexsort((tie[inds],distances[method][inds]))]
                            train=[allpool[i] for i in order[:budget]]
                            val,_=engine.allocate_balanced(vp,nval,seed+10000)
                        assert all(r['gene']!=target for r in train+val)
                        manifest=[dict(record_id=r['record_id'],gene=r['gene'],role=role) for role,part in [('train',train),('validation',val)] for r in part]
                        path=directory/'subsets'/task/f'{seed}.csv'; write_csv(path,manifest)
                        manifests[str(path.relative_to(directory))]=digest(path)
                        for role,part in [('train',train),('validation',val)]:
                            counts.extend(dict(task=task,seed=seed,role=role,gene=g,n=n) for g,n in Counter(r['gene'] for r in part).items())
    write_csv(directory/'sample_counts.csv',counts); write_csv(directory/'budgets.csv',budget_rows)
    protocol=dict(tasks=tasks,seeds=previous.SEEDS,models=previous.MODELS,cnn_settings=previous.CNN_SETTINGS,mlp_settings=previous.MLP_SETTINGS,dataset_sha256=digest(directory/'records.csv'),source_hashes=hashes(),manifests=manifests,tests_sha256=digest(directory/'test_records.csv'),inputs={str(INPUT):digest(INPUT),str(previous.FASTA):digest(previous.FASTA)},distance_hashes={p.name:digest(p) for p in (directory/'distances').glob('*.csv')},policy='Target labels never used for selection. Centre uses target reference only. Nearest uses all target sequences including test covariates: transductive sequence-aware evaluation, not blind generalization. Target records excluded from train and validation. Natural cgre source records outside its validation partition are eligible; only artificial peak tests are evaluated.')
    (directory/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    configure(directory); engine.audit(directory)
    lines=[]; nodes=[]
    for task in tasks:
        for model in previous.MODELS:
            for seed in previous.SEEDS:
                node=f'FIT_{len(nodes):04d}';nodes.append(node);gpu=int(model.startswith('CNN'))
                lines += [f'JOB {node} condor/peak_smart_sampling.sub',f'VARS {node} directory="{directory}" task="{task}" model="{model}" seed="{seed}" gpu="{gpu}" memory="{10 if gpu else 8}GB" device="{"cuda" if gpu else "cpu"}"',f'CATEGORY {node} {"GPU" if gpu else "CPU"}']
    lines += ['JOB FINAL condor/peak_smart_sampling_finalize.sub',f'VARS FINAL directory="{directory}"','PARENT '+' '.join(nodes)+' CHILD FINAL','MAXJOBS GPU 20','MAXJOBS CPU 40']
    (ROOT/'condor/peak_smart_sampling.dag').write_text('\n'.join(lines)+'\n')
    PUB.mkdir(parents=True,exist_ok=True)
    for name in ['protocol.json','sample_counts.csv','budgets.csv','split_audit.csv']: shutil.copy2(directory/name,PUB/name)
    (PUB/'REPORT.md').write_text('# Smarter source sampling for artificial peaks\n\nStatus: prepared.\n\n- Models: Aubin, Linear, MLP, CNN on OHE; seeds 42–46. Existing training settings unchanged.\n- Sources: other three artificial peaks + 11 Minis + cgre black dots, optionally natural cgreGFP. Target peak always excluded.\n- Selection: smallest Hamming distance to target WT, or smallest distance to any target sequence. Seed breaks ties; smaller budgets are nested. No enforced source balance in distance-selected training.\n- Nearest-target selection knows test sequences but never their labels (**transductive**); WT-reference selection does not consult target sequence distributions.\n- Validation is source-only, sampled independently of distance, fixed across budgets; equally sized across arms. Frozen target tests unchanged.\n- Budgets: 5,000 / 10,000 / 15,000 / maximum matched to WT availability. WT-only baseline sampled randomly and reused across arms.\n- Maximum without natural cgre: 19,613 / 17,176 / 17,752 / 19,613 for cgre132 / cgre1338 / cgre4111 / cgre9708. With natural cgre: 19,613 for all.\n- At maximum, a limiting mixture is fully selected: distance cannot change its membership. Smaller budgets test the sampling advantage.\n- Exact nearest-neighbour computation uses sparse mutation overlaps, bounded-memory blocks; no approximation.\n\n'+f'{len(nodes)} fits; {len(nodes)//4} GPU fits.\n\n'+'[Budgets](budgets.csv) · [Source counts](sample_counts.csv) · [Audit](split_audit.csv) · [Protocol](protocol.json).\n')
    print(len(nodes),'fits prepared',flush=True)


def finalize(directory):
    base.PUB=PUB
    base.finalize(directory)
    p=PUB/'REPORT.md';p.write_text(p.read_text().replace('Status: prepared.','Status: complete. See metrics.csv.'))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','run','audit','finalize']);p.add_argument('--directory',type=Path,default=RAW);p.add_argument('--task');p.add_argument('--model');p.add_argument('--seed',type=int);p.add_argument('--device',default='cpu');a=p.parse_args();configure(a.directory)
    if a.action=='prepare':prepare(a.directory)
    elif a.action=='run':engine.run(a)
    elif a.action=='audit':engine.audit(a.directory)
    else:finalize(a.directory)
