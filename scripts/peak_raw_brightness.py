"""Matched single-source MLP ablation using unscaled brightness targets."""
import argparse, csv, json, shutil
from pathlib import Path
import numpy as np
from scripts import peak_rank_normalized as rank
from scripts.peak_rotation.common import read_csv, write_csv, digest, ROOT

RAW = Path('/data/users/akolchina/gfp_project/peak_raw_brightness_seed42_44')
PUB = ROOT / 'results/peak_raw_brightness_seed42_44'
SEEDS = [42, 43, 44]
AVAILABLE = {'cgre132','cgre1338','cgre4111','cgre9708','Minis'}

def configure(d):
    rank.parent.configure(d)
    rank.parent.engine.hashes = rank.hashes
    rank.parent.engine.PUB = PUB

def raw_map():
    out = {}
    for path in (ROOT/'data/raw/aa/unscaled').glob('*.csv'):
        for r in read_csv(path):
            if any(r.get(k, '').startswith('wt_ctrl') for k in ('gene','aa_genotype')):
                continue
            out[(r['gene'], r['aa_genotype'])] = float(r['brightness'])
    return out

def prepare(d):
    if (d/'protocol.json').exists(): raise FileExistsError('Frozen protocol exists')
    d.mkdir(parents=True, exist_ok=True); (d/'subsets').mkdir(exist_ok=True)
    old = json.loads((rank.parent.RAW/'protocol.json').read_text())
    tasks = {k:v for k,v in old['tasks'].items() if v['tier']==1 and len(v['source_groups'])==1 and v['source_groups'][0] in AVAILABLE}
    assert len(tasks)==5
    records = read_csv(rank.parent.RAW/'records.csv'); mapping = raw_map(); changed=[]; missing=[]
    for r in records:
        if r['gene'] in AVAILABLE or (r['gene'] in rank.parent.previous.MINIS):
            key=(r['gene'],r['genotype'])
            if key not in mapping: missing.append(key)
            elif r['split'] != 'test':
                r['target_log10'] = str(mapping[key]); changed.append(r['record_id'])
    assert not missing, f'missing raw labels: {missing[:3]}'
    write_csv(d/'records.csv', records); shutil.copy2(rank.parent.RAW/'test_records.csv', d/'test_records.csv'); shutil.copy2(rank.parent.RAW/'alignment.json', d/'alignment.json')
    manifests={}
    for task in tasks:
        for seed in SEEDS:
            rel=Path('subsets')/task/f'{seed}.csv'; (d/rel).parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(rank.parent.RAW/rel,d/rel); manifests[str(rel)]=digest(d/rel)
    p=dict(tasks=tasks,seeds=SEEDS,models=['mlp_small'],mlp_settings=old['mlp_settings'],cnn_settings=old['cnn_settings'],
        dataset_sha256=digest(d/'records.csv'),tests_sha256=digest(d/'test_records.csv'),alignment_sha256=digest(d/'alignment.json'),manifests=manifests,source_hashes=rank.hashes(),parent_protocol_sha256=digest(rank.parent.RAW/'protocol.json'),baseline_sha256=digest(rank.black.PUB/'per_seed_metrics.csv'),extra_tests_sha256=digest(rank.black.RAW/'additional_tests.csv'),transform='unscaled brightness for training and validation rows; frozen test labels unchanged',changed_records=len(changed))
    (d/'protocol.json').write_text(json.dumps(p,indent=2)+'\n'); configure(d); rank.parent.engine.audit(d)
    PUB.mkdir(parents=True,exist_ok=True)
    for n in ('protocol.json','split_audit.csv'): shutil.copy2(d/n,PUB/n)
    write_csv(PUB/'raw_label_audit.csv',[dict(gene=k[0],genotype=k[1],brightness=v) for k,v in sorted(mapping.items())])
    (PUB/'REPORT.md').write_text('# Unscaled brightness versus matched fluorescence targets\n\nStatus: submitted.\n\nSame frozen tier-1 single-source manifests, MLP, test sets and seeds 42–44 as the rank-normalized ablation. The five available raw landscapes are cgre132, cgre1338, cgre4111, cgre9708 and pooled Minis. Training and validation labels use unscaled `brightness`; all test labels remain unchanged. Manually added `wt_ctrl*` rows are excluded by either `gene` or `aa_genotype`.\n\n')
    lines=[]; nodes=[]
    for task in tasks:
        for seed in SEEDS:
            node=f'FIT{len(nodes):02d}'; nodes.append(node); lines += [f'JOB {node} condor/peak_raw_brightness.sub',f'VARS {node} task="{task}" seed="{seed}"']
    lines += ['JOB FINAL condor/peak_raw_brightness_finalize.sub','PARENT '+' '.join(nodes)+' CHILD FINAL']
    (ROOT/'condor/peak_raw_brightness.dag').write_text('\n'.join(lines)+'\n')
    print('Prepared 15 matched raw-brightness fits')

def run(args):
    rank.PUB=PUB; configure(args.directory); rank.parent.engine.run(args)

def finalize(d):
    rank.PUB=PUB; rank.finalize(d)
    for ext in ('png','pdf'):
        for old,new in [('rank_normalized_spearman','raw_brightness_spearman'),('delta_spearman','raw_brightness_minus_baseline')]:
            src=PUB/f'{old}.{ext}'
            if src.exists(): src.rename(PUB/f'{new}.{ext}')
    report=PUB/'REPORT.md'; s=report.read_text().replace('Does target scaling explain WT transfer performance?','Unscaled brightness versus matched fluorescence targets').replace('Rank-normalized Spearman','Raw-brightness Spearman').replace('rank_normalized','raw_brightness').replace('rank-normalized','raw-brightness').replace('rank targets','raw brightness').replace('rank normalization','raw brightness').replace('delta_spearman','raw_brightness_minus_baseline').replace('2,508 training sequences','2,508 training sequences')
    report.write_text(s)

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('action',choices=['prepare','run','finalize']); ap.add_argument('--directory',type=Path,default=RAW); ap.add_argument('--task'); ap.add_argument('--seed',type=int); ap.add_argument('--model',default='mlp_small'); ap.add_argument('--device',default='cpu'); a=ap.parse_args()
    {'prepare':lambda:prepare(a.directory),'run':lambda:run(a),'finalize':lambda:finalize(a.directory)}[a.action]()
