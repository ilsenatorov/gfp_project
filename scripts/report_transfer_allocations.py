"""Readable source allocations and completed transfer summaries from saved tables."""
import csv
import statistics as st
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
NAMES=['peak_minis_transfer_selected_aa','peak_black_dots_transfer','peak_self_transfer','peak_extended_transfer','peak_smart_sampling','peak_combination_matrix','peak_diversity_curves']
major=['cgreGFP','cgre132','cgre1338','cgre4111','cgre9708']
for name in NAMES:
 d=ROOT/'results'/(name+'_seed42_46');f=d/'sample_counts.csv'
 if not f.exists():continue
 rows=list(csv.DictReader(f.open())); groups=defaultdict(list)
 for r in rows:groups[r['task'],r['role']].append(r)
 lines=['# Source contributions','','Numbers are selected records, not proportions. A range means the count varies across seeds. Counts include zero when a source is not selected. Training and validation are shown separately.','','[Exact counts per source and seed](sample_counts.csv) — includes every Mini separately.','','| Setting | Split | WT | cgre132 | cgre1338 | cgre4111 | cgre9708 | Minis total | Black cgre | Total |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for (task,role),part in groups.items():
  perseed=defaultdict(lambda:defaultdict(int))
  for r in part:
   g=r['gene'];key=g if g in major else ('Black cgre' if g=='cgre_black_dots' else 'Minis total');perseed[r['seed']][key]+=int(r['n'])
  vals=[]
  for key in major+['Minis total','Black cgre','Total']:
   v=[sum(x.values()) if key=='Total' else x[key] for x in perseed.values()];lo,hi=min(v),max(v);vals.append(str(lo) if lo==hi else f'{lo}–{hi}')
  lines.append('| '+' | '.join([task,role,*vals])+' |')
 (d/'SOURCE_COUNTS.md').write_text('\n'.join(lines)+'\n')
 report=d/'REPORT.md'
 if report.exists() and '[Source contributions]' not in report.read_text():report.write_text(report.read_text()+'\n[Source contributions](SOURCE_COUNTS.md): training/validation counts from each large peak, Minis and black dots; exact Mini counts in CSV.\n')
 if not (d/'metrics.csv').exists():continue
 data=list(csv.DictReader((d/'metrics.csv').open()));g=defaultdict(list)
 for r in data:g[r['task'],r['model']].append(r)
 lines=['# Completed results','','Mean ± sample SD across five seeds. No low-performing seeds removed.','','| Setting | Model | Pearson | Spearman | R² |','|---|---|---:|---:|---:|']
 for (task,model),part in g.items():
  assert len(part)==5
  cells=[]
  for metric in ['pearson','spearman','r2']:
   v=[float(r[metric]) for r in part];cells.append(f'{st.mean(v):.3f} ± {st.stdev(v):.3f}')
  lines.append('| '+' | '.join([task,model,*cells])+' |')
 (d/'RESULT_TABLES.md').write_text('\n'.join(lines)+'\n')
 if '[Completed result tables]' not in report.read_text():report.write_text(report.read_text()+'\n[Completed result tables](RESULT_TABLES.md): Pearson, Spearman and R² by source, target and model.\n')
