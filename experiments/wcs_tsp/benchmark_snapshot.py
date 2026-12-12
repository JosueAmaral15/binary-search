"""Reproducible matched-snapshot WCS-A mask ablation; NO optimizer oracle.

The exhaustive TSP reference is evaluated after every candidate experiment,
solely to measure route quality. Candidate selection never sees the oracle.

Run (from experiments/wcs_tsp):
  PYTHONPATH=../..:. python benchmark_snapshot.py --per-group 4 --outdir results/snapshot_20261212
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import mean
from time import perf_counter

from benchmark import generate_case
from online_wcs import prepare_online_index
from snapshot_ablation import MASKS, SnapshotConfig, assess_snapshot, shuffle_masks
from src.experiment import exact_reference


def _quality(cost, target, eps=1e-7):
    return cost is not None and abs(cost-target) < eps


def run(*, per_group=4, seed_bases=(20261212, 20361212),
        prefixes=(0, 4), budgets=(6, 12), phases=('initial','multiply','zero_locked'),
        outdir: Path | None = None):
    if per_group < 1 or not prefixes or not budgets or not phases:
        raise ValueError('At least one case/prefix/budget/phase is required')
    if any(x<0 for x in prefixes) or any(b<1 for b in budgets):
        raise ValueError('Invalid snapshot experiment budget')
    cases=[]; trial_rows=[]; start=perf_counter(); orders_verified=0
    for cohort, seed_base in enumerate(seed_bases):
        for n in (5,6,7,8):
            for sparse in (False,True):
                for instance in range(per_group):
                    seed=seed_base+10000*n+1000*int(sparse)+instance
                    adj=generate_case(n,seed,sparse)
                    index=prepare_online_index(adj,max_cities=8)
                    oracle=exact_reference(index.decoded_roads,'A',max_cities=8)
                    target=oracle['cost']
                    if not isfinite(target):
                        raise AssertionError('Generated graph must contain a Hamiltonian tour')
                    case_id=f'co{cohort}_n{n}_{"sparse" if sparse else "full"}_{instance}'
                    for prefix in prefixes:
                        for budget in budgets:
                            for phase in phases:
                                cfg=SnapshotConfig(prefix_expansions=prefix,trial_expansions=budget,phase=phase)
                                x=assess_snapshot(index,cfg)
                                # Every case is counterbalanced for order (000 stays first).
                                reversed_order=[MASKS[0], *reversed(MASKS[1:])]
                                y=assess_snapshot(index,cfg,mask_order=reversed_order)
                                if x['candidates']!=y['candidates'] or x['best_mask']!=y['best_mask']:
                                    raise AssertionError('Mask evaluation order changed a cloned-snapshot outcome')
                                orders_verified+=1
                                # Also check randomized permutation for one configuration per case.
                                if prefix==prefixes[0] and budget==budgets[0] and phase==phases[0]:
                                    z=assess_snapshot(index,cfg,mask_order=shuffle_masks(seed))
                                    if x['candidates']!=z['candidates']:
                                        raise AssertionError('Seeded order changed snapshot results')
                                unique_weights=len({tuple(v['weights']) for v in x['candidates'].values()})
                                entry=dict(case_id=case_id,cohort=cohort,n=n,sparse=int(sparse),seed=seed,
                                           origin='A',edges=sum(len(v) for v in adj.values()),oracle=target,
                                           phase=phase,wpn=(1. if phase=='initial' else 2.),
                                           prefix_expansions=prefix,prefix_actual=x['snapshot_expansions'],
                                           trial_cap=budget,
                                           trial_total_expansions=x['trial_expansions'],
                                           total_work_expansions=x['total_work_expansions'],
                                           unique_weight_vectors=unique_weights,
                                           best_mask=x['best_mask'],
                                           best_cost=x['best']['cost'],
                                           best_expansions=x['best']['expansions'],
                                           best_optimal=int(_quality(x['best']['cost'],target)),
                                           best_valid=int(x['best']['route'] is not None),
                                           astar_single_cost=x['astar_single']['cost'],
                                           astar_single_exp=x['astar_single']['expansions'],
                                           astar_single_optimal=int(_quality(x['astar_single']['cost'],target)),
                                           astar_single_valid=int(x['astar_single']['route'] is not None),
                                           astar_total_cost=x['astar_total']['cost'],
                                           astar_total_exp=x['astar_total']['expansions'],
                                           astar_total_optimal=int(_quality(x['astar_total']['cost'],target)),
                                           astar_total_valid=int(x['astar_total']['route'] is not None),
                                           neutral_cost=x['neutral']['cost'],
                                           neutral_exp=x['neutral']['expansions'],
                                           neutral_valid=int(x['neutral']['route'] is not None),
                                           best_beats_astar_single=int(x['best']['route'] is not None and
                                               (x['astar_single']['route'] is None or
                                                x['best']['cost'] < x['astar_single']['cost']-1e-7)),
                                           best_beats_astar_total=int(x['best']['route'] is not None and
                                               (x['astar_total']['route'] is None or
                                                x['best']['cost'] < x['astar_total']['cost']-1e-7)),
                                           astar_total_beats_best=int(x['astar_total']['route'] is not None and
                                               (x['best']['route'] is None or
                                                x['astar_total']['cost'] < x['best']['cost']-1e-7)))
                                cases.append(entry)
                                for mask, v in x['candidates'].items():
                                    trial_rows.append(dict(case_id=case_id,n=n,sparse=int(sparse),
                                                           phase=phase,prefix=prefix,budget=budget,
                                                           mask=mask,weights=' '.join(map(str,v['weights'])),
                                                           cost=v['cost'],valid=int(v['route'] is not None),
                                                           optimal=int(_quality(v['cost'],target)),
                                                           expansions=v['expansions'],generated=v['generated'],
                                                           priority_evaluations=v['priority_evaluations'],
                                                           certified=int(v['certified']),deepest=v['deepest']))
    summary=dict(status='evaluated',cases=len(cases),distinct_graphs=len(set(x['case_id'] for x in cases)),
                 config=dict(per_group=per_group,seed_bases=list(seed_bases),prefixes=list(prefixes),
                             budgets=list(budgets),phases=list(phases)),
                 order_invariance_checks=orders_verified,
                 wall_seconds=round(perf_counter()-start,3),
                 wcs_best_valid=sum(x['best_valid'] for x in cases),
                 wcs_best_optimal=sum(x['best_optimal'] for x in cases),
                 astar_single_valid=sum(x['astar_single_valid'] for x in cases),
                 astar_single_optimal=sum(x['astar_single_optimal'] for x in cases),
                 astar_total_valid=sum(x['astar_total_valid'] for x in cases),
                 astar_total_optimal=sum(x['astar_total_optimal'] for x in cases),
                 best_beats_single=sum(x['best_beats_astar_single'] for x in cases),
                 best_beats_total=sum(x['best_beats_astar_total'] for x in cases),
                 astar_total_beats_best=sum(x['astar_total_beats_best'] for x in cases),
                 mean_actual_candidate_expansions=round(mean(x['trial_total_expansions'] for x in cases),2),
                 best_mask_histogram=dict(Counter(x['best_mask'] for x in cases)),
                 by_phase_budget={})
    for phase in phases:
        for budget in budgets:
            sub=[x for x in cases if x['phase']==phase and x['trial_cap']==budget]
            summary['by_phase_budget'][f'{phase}_cap{budget}']=dict(
                count=len(sub),best_valid=sum(x['best_valid'] for x in sub),
                best_optimal=sum(x['best_optimal'] for x in sub),
                astar_single_valid=sum(x['astar_single_valid'] for x in sub),
                astar_single_optimal=sum(x['astar_single_optimal'] for x in sub),
                astar_total_valid=sum(x['astar_total_valid'] for x in sub),
                astar_total_optimal=sum(x['astar_total_optimal'] for x in sub),
                best_beats_single=sum(x['best_beats_astar_single'] for x in sub),
                best_beats_total=sum(x['best_beats_astar_total'] for x in sub),
                astar_total_beats_best=sum(x['astar_total_beats_best'] for x in sub))
    if outdir is not None:
        outdir.mkdir(parents=True,exist_ok=True)
        for fname,records in [('snapshot_cases.csv',cases),('snapshot_masks.csv',trial_rows)]:
            with (outdir/fname).open('w',encoding='utf-8',newline='') as f:
                wr=csv.DictWriter(f,fieldnames=list(records[0]));wr.writeheader();wr.writerows(records)
        (outdir/'snapshot_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    return summary,cases,trial_rows


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--per-group',type=int,default=4)
    p.add_argument('--outdir',type=Path,default=Path('results/snapshot_20261212'))
    a=p.parse_args()
    print(json.dumps(run(per_group=a.per_group,outdir=a.outdir)[0],indent=2))
