"""What does a pilot buy a lab that already has a good training recipe?

Requires Python 3.10+ with pandas and pyarrow. Run without arguments to fetch
the pinned, public DataDecide results (~139 MB) into memory, or pass a local
copy of macro_avg-00000-of-00001.parquet. Nothing is trained or written.

Source: https://huggingface.co/datasets/allenai/DataDecide-eval-results
Study: https://proceedings.mlr.press/v267/magnusson25a.html

A cap is expressed in units of the compute required to finish one 300M run.
Each policy uses the latest available 1B checkpoint at or below the residual
budget. No interpolation or reallocation of unused FLOPs. Reported scores
are the equally weighted average of the ten benchmarks' primary metrics on a
0-100 scale, with both ARC tasks withheld together from selection. We charge
for every 90M candidate, including a fresh test of the incumbent when k>0.
The k=0 challenger column is a uniformly random 1B recipe. For k>0 it reports
the outcome of picking among k random candidates, none guaranteed to be
the incumbent. The incumbent column gives the team a fixed recipe (default DCLM-Baseline),
plus k-1 random alternatives if it pilots. Choices are based only on the
pilot results on the other task families.
Use --recipe 'C4' or any other corpus label to change the starting point,
and --cap 6, 8, 10, 12 or 14 for the five budgets in the interactive tool.
For example, python datadecide_budget.py --recipe C4 --cap 8
"""
import argparse
import json
from math import comb
from statistics import mean
from urllib.request import urlopen
import pyarrow as pa
import pyarrow.parquet as pq
import pandas as pd

URL = ("https://huggingface.co/datasets/allenai/DataDecide-eval-results/"
       "resolve/9919b5a0e61e57a85021263918fa82d6ceaee038/data/"
       "macro_avg-00000-of-00001.parquet")
TASKS = ['arc_challenge','arc_easy','boolq','csqa','hellaswag','mmlu',
         'openbookqa','piqa','socialiqa','winogrande']
FOLDS = [TASKS[:2]] + [[t] for t in TASKS[2:]]
INC = 'DCLM-Baseline'
N = 25

def fetch(path):
    if path is None:
        with urlopen(URL, timeout=180) as resp:
            path = pa.BufferReader(resp.read())
    return pq.read_table(path,columns=['params','data','seed','task','compute','metrics'],
        filters=[('params','in',['90M','300M','1B']),('task','in',TASKS)]).to_pandas()

def snapshot(rows, size, cap=float('inf')):
    r = rows[(rows.params==size) & (rows.compute<=cap)].copy()
    cost = r.compute.max()
    r = r[r.compute==cost].copy()
    r['score'] = [100*json.loads(m)['primary_metric'] for m in r.metrics]
    tables = {}
    for seed, f in r.groupby('seed',observed=True):
        t = f.pivot(index='data',columns='task',values='score')[TASKS]
        if t.shape != (N,len(TASKS)) or t.isna().any().any():
            raise ValueError(f'Incomplete {size} outcome matrix at {cost} for {seed}')
        tables[seed] = t
    if len(tables)!=3:
        raise ValueError(f'Expected three seeds at {size} checkpoint {cost}')
    return cost, tables

def selection_weights(ranking, k, incumbent, default=INC):
    # Exact probability of being the top-ranked eligible draw in a uniform
    # menu without replacement. Ties do not occur in this particular replay.
    if k==0:
        return pd.Series([float(i==default) if incumbent else 1/N for i in ranking.index],
                         index=ranking.index)
    if not ranking.is_unique:
        raise ValueError('Tie detected. Specify a tie-breaking rule.')
    if incumbent:
        j = ranking.index.get_loc(default)
        # The incumbent wins if all k-1 alternatives rank below it.
        values = [comb(N-2-i,k-2) if i<j else comb(N-1-j,k-1) if i==j else 0
                  for i in range(N)]
        den = comb(N-1,k-1)
    else:
        values = [comb(N-1-i,k-1) for i in range(N)]
        den = comb(N,k)
    assert sum(values)==den
    return pd.Series(values,index=ranking.index)/den

def evaluate(pilots,finals,k,incumbent,recipe=INC):
    scores=[]
    for p in pilots.values():
        choices = {}
        for held in FOLDS:
            ranking=p.drop(columns=held).mean(axis=1).sort_values(ascending=False)
            w = selection_weights(ranking,k,incumbent,recipe)
            choices.update({task:w for task in held})
        for f in finals.values():
            scores.append(mean(choices[t].dot(f[t]) for t in TASKS))
    return scores

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parquet',nargs='?')
    parser.add_argument('--cap',type=float,default=10,help='Budget in complete 300M run equivalents')
    parser.add_argument('--recipe', default=INC, help='Starting corpus name')
    args=parser.parse_args()
    r=fetch(args.parquet)
    unit, _=snapshot(r,'300M')
    trial, pilots=snapshot(r,'90M')
    if args.recipe not in pilots['default'].index:
        parser.error('Choose one of '+', '.join(pilots['default'].index))
    print(f'Starting recipe {args.recipe}')
    print(f'Cap {args.cap} x {unit:.6g} FLOPs. One pilot costs {trial/unit:.4f} units.')
    print('k   spend  1B cost  random menu   incumbent menu    min/max over seed pairs   same-checkpoint incumbent')
    for k in [0,2,4,6,8,10,12,16,20,25]:
        cost, finals=snapshot(r,'1B',args.cap*unit-k*trial)
        random=evaluate(pilots,finals,k,False)
        with_inc=evaluate(pilots,finals,k,True,args.recipe)
        fixed=mean(t.loc[args.recipe].mean() for t in finals.values())
        print(f'{k:2}  {(k*trial+cost)/unit:5.2f}   {cost/unit:6.2f}      {mean(random):6.3f}          {mean(with_inc):6.3f}'
              f'           {min(with_inc):6.3f} / {max(with_inc):6.3f}                 {fixed:6.3f}')
    print('Three pilot seeds crossed with three final seeds. The range describes these nine pairings.')
    print('Only training FLOPs are charged. Evaluation, labor and recipe design are excluded.')

if __name__=='__main__':
    main()
