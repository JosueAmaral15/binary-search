"""Deterministic paired benchmarks for online WCS-A versus equal-budget A*.

The exact brute-force oracle is called only AFTER all compared searches return.
Use this script for local CPU-only experiments; no GitHub automation required.
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from math import isfinite
from pathlib import Path
from statistics import mean
from time import perf_counter

from adapter_legacy import prepare_index
from benchmark import generate_case
from online_wcs import OnlineWCSConfig, run_equal_budget_astar, run_online_wcs
from src.experiment import exact_reference


def benchmark(*, per_group: int = 8, seed_bases=(20261211, 20361211),
              budgets=(20, 40, 80), slice_expansions: int = 2,
              outdir: Path | None = None, use_bgt_state_index=True):
    if per_group < 1 or not budgets or any(b < 1 for b in budgets):
        raise ValueError('Invalid benchmark configuration')
    records: list[dict] = []
    for base_seed in seed_bases:
        for n in (5, 6, 7, 8):
            for sparse in (False, True):
                for k in range(per_group):
                    seed = int(base_seed) + 10000*n + 1000*int(sparse) + k
                    adj = generate_case(n, seed, sparse)
                    t0=perf_counter()
                    index=prepare_index(adj, use_bgt_state_index=use_bgt_state_index)
                    build_ms=(perf_counter()-t0)*1000
                    data=[]
                    for cap in budgets:
                        cfg=OnlineWCSConfig(total_expansions=cap,
                                            slice_expansions=slice_expansions,
                                            geometric_steps=3,
                                            update_backend='python')
                        wcs=run_online_wcs(index,cfg)
                        neutral=run_equal_budget_astar(index,cap)
                        neutral_consumed=run_equal_budget_astar(index,max(1,wcs['expansions']))
                        shuffled=run_online_wcs(index,cfg,randomize_masks=True)
                        data.append((cap,cfg,wcs,neutral,neutral_consumed,shuffled))
                    # No oracle is passed to the search algorithms.
                    oracle=exact_reference(index.decoded_roads,'A',max_cities=8)['cost']
                    if not isfinite(oracle):
                        raise AssertionError('Synthetic case unexpectedly infeasible')
                    for cap,cfg,wcs,neutral,neutral_consumed,shuffled in data:
                        row=dict(case=f'{base_seed}_n{n}_{"sparse" if sparse else "full"}_{k}',
                                 seed=seed,cohort=base_seed,n=n,sparse=int(sparse),
                                 cap=cap,oracle=oracle,edges=sum(map(len,adj.values())),
                                 wcs_cost=wcs['cost'],astar_cost=neutral['cost'],
                                 astar_used_cost=neutral_consumed['cost'],
                                 shuffled_cost=shuffled['cost'],
                                 wcs_exp=wcs['expansions'],astar_exp=neutral['expansions'],
                                 astar_used_exp=neutral_consumed['expansions'],
                                 shuffled_exp=shuffled['expansions'],
                                 wcs_gen=wcs['generated'],astar_gen=neutral['generated'],
                                 wcs_peak_frontier=wcs['peak_frontier'],astar_peak_frontier=neutral['peak_frontier'],
                                 wcs_certified=int(wcs['certified']),astar_certified=int(neutral['certified']),
                                 wcs_initial_mask=wcs['initial_mask'],
                                 wcs_accepted_updates=sum(c['accepted'] for c in wcs['cycles'][1:]),
                                 wcs_segments=len(wcs['trace']),
                                 wcs_priority_evaluations=wcs['priority_evaluations'],
                                 astar_priority_evaluations=neutral['priority_evaluations'],
                                 wcs_ms=round(wcs['elapsed_ms'],4),
                                 astar_ms=round(neutral['elapsed_ms'],4),
                                 astar_used_ms=round(neutral_consumed['elapsed_ms'],4),
                                 shuffled_ms=round(shuffled['elapsed_ms'],4),
                                 bgt_build_ms=round(build_ms,4),
                                 state_vertices=index.state_vertices)
                        for label in ('wcs','astar','astar_used','shuffled'):
                            cost=row[label+'_cost']
                            row[label+'_optimal']=int(cost is not None and abs(cost-oracle)<1e-7)
                        records.append(row)
    def quality(rows, label):
        found=[r for r in rows if r[label+'_cost'] is not None]
        return dict(found=len(found), optimal=sum(r[label+'_optimal'] for r in rows),
                    gap_pct_found=round(mean(100*(r[label+'_cost']-r['oracle'])/r['oracle'] for r in found),4) if found else None,
                    avg_exp=round(mean(r[label+'_exp'] for r in rows),2),
                    avg_ms=round(mean(r[label+'_ms'] for r in rows),4))
    def group_summary(rows):
        return dict(total=len(rows),wcs=quality(rows,'wcs'),astar=quality(rows,'astar'),
                    shuffled=quality(rows,'shuffled'),astar_used=quality(rows,'astar_used'),
                    paired_wcs_better=sum(r['wcs_cost'] is not None and
                                           (r['astar_cost'] is None or r['wcs_cost']<r['astar_cost']-1e-7) for r in rows),
                    paired_astar_better=sum(r['astar_cost'] is not None and
                                           (r['wcs_cost'] is None or r['astar_cost']<r['wcs_cost']-1e-7) for r in rows),
                    paired_equal=sum((r['wcs_cost'] is None and r['astar_cost'] is None) or
                                     (r['wcs_cost'] is not None and r['astar_cost'] is not None and
                                      abs(r['wcs_cost']-r['astar_cost'])<1e-7) for r in rows),
                    wcs_first_mask_zero=sum(r['wcs_initial_mask']=='000' for r in rows),
                    wcs_accepted_updates=sum(r['wcs_accepted_updates'] for r in rows),
                    wcs_certified=sum(r['wcs_certified'] for r in rows),
                    astar_certified=sum(r['astar_certified'] for r in rows),
                    wcs_avg_priority_evaluations=round(mean(r['wcs_priority_evaluations'] for r in rows),2),
                    astar_avg_priority_evaluations=round(mean(r['astar_priority_evaluations'] for r in rows),2),
                    avg_bgt_build_ms=round(mean(r['bgt_build_ms'] for r in rows),4))
    summary=dict(config=dict(per_group=per_group,seed_bases=list(seed_bases),budgets=list(budgets),
                             slice_expansions=slice_expansions,use_bgt_state_index=use_bgt_state_index,
                             cities=[5,6,7,8],sparse_rate=0.17,
                             graph_seed_formula='base_seed + 10000*n + 1000*int(sparse) + k',
                             true_oracle_limit=8),
                 by_budget={str(b):group_summary([r for r in records if r['cap']==b]) for b in budgets},
                 total_rows=len(records),
                 notes=['Both methods use the same persistent search engine, identical expansion caps, and original physical costs.',
                        'A* at WCS actual expansions is a second, stricter budget control.',
                        'Oracle used ONLY after solutions are obtained. No exact optimality is fed back into WCS.',
                        'A first WCS truth-table slot with zero expansions is a logged evaluation, not a completed independent search.',
                        'The shuffled mask order still begins with zero mask and is subject to stateful, order-dependent evaluation.',
                        'BGT construction is measured separately; timings are local and noisy.'])
    if outdir:
        outdir.mkdir(parents=True,exist_ok=True)
        with (outdir/'online_comparison.csv').open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n');writer.writeheader();writer.writerows(records)
        (outdir/'online_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    return summary,records


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--per-group',type=int,default=8)
    p.add_argument('--budgets',type=int,nargs='+',default=[20,40,80])
    p.add_argument('--slice',type=int,default=2)
    p.add_argument('--seed-bases',type=int,nargs='+',default=[20261211,20361211])
    p.add_argument('--roads-only',action='store_true')
    p.add_argument('--outdir',type=Path,default=Path('experiments/wcs_tsp/results/online_20261211'))
    args=p.parse_args()
    summ,_=benchmark(per_group=args.per_group,seed_bases=args.seed_bases,
                     budgets=args.budgets,slice_expansions=args.slice,
                     outdir=args.outdir,use_bgt_state_index=not args.roads_only)
    print(json.dumps(summ,ensure_ascii=False,indent=2))
