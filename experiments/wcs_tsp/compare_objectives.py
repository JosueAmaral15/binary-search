"""Comparação pareada de prioridades de decisão no mesmo WCS-A/BGT/TSP.

A busca nunca recebe o custo ótimo; oracle avalia resultados após a execução.
"""
import argparse,csv,json
from dataclasses import replace
from statistics import mean
from pathlib import Path
from progressive_tsp import ProgressiveTSPConfig, prepare_index, run_progressive
from benchmark import generate_case
from src.experiment import exact_reference


def run(per_group=8, probe_budget=13, max_probes=70, output='results/priority_a',seed_base=20261210):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    base=ProgressiveTSPConfig(max_expansions_per_probe=probe_budget,
                               max_candidate_probes=max_probes,geometric_steps=3,
                               update_backend='python')
    results=[];records=[]
    for n in (5,6,7,8):
        for sparse in (False, True):
            for i in range(per_group):
                seed=seed_base+n*10000+int(sparse)*1000+i
                adj=generate_case(n,seed,sparse)
                index=prepare_index(adj)
                oracle=exact_reference(adj,'A',max_cities=8)
                old=run_progressive(index,replace(base,quality_policy='strict_cost'))
                new=run_progressive(index,replace(base,quality_policy='cost_then_effort'))
                def optimal(r):return r['cost'] is not None and abs(r['cost']-oracle['cost'])<1e-8
                row=dict(case_id=f'{n}_{int(sparse)}_{i}',cities=n,sparse=sparse,
                    oracle=oracle['cost'],old_cost=old['cost'],new_cost=new['cost'],
                    old_optimal=optimal(old),new_optimal=optimal(new),
                    old_exp=old['expansions'],new_exp=new['expansions'],
                    old_probes=old['probes'],new_probes=new['probes'],
                    old_mask=old['initial_mask'],new_mask=new['initial_mask'],
                    old_initial_cost=old['initial_cost'],new_initial_cost=new['initial_cost'],
                    new_equal_cost_updates=new['accepted_equal_cost_effort_updates'])
                results.append(row)
                if old['cost']!=new['cost'] or old['initial_mask']!=new['initial_mask']:
                    records.append(dict(case_id=row['case_id'],old=old['cycles'],new=new['cycles']))
    def summary(prefix):
        found=[r for r in results if r[f'{prefix}_cost'] is not None]
        return dict(found=len(found),optimal=sum(r[f'{prefix}_optimal'] for r in results),
                    mean_total_expansions=round(mean(r[f'{prefix}_exp'] for r in results),2),
                    mean_probes=round(mean(r[f'{prefix}_probes'] for r in results),2),
                    zero_initial_masks=sum(r[f'{prefix}_mask']=='000' for r in results),
                    mean_gap_pct=round(mean(100*(r[f'{prefix}_cost']-r['oracle'])/r['oracle'] for r in found),3))
    summary_dict=dict(cases=len(results),parameters=dict(per_group=per_group,probe_budget=probe_budget,max_probes=max_probes,seed_base=seed_base),
             previous=summary('old'),priority_a=summary('new'),
             cost_improved=sum(r['old_cost'] is None and r['new_cost'] is not None or
                    r['new_cost'] is not None and r['old_cost'] is not None and r['new_cost']<r['old_cost']-1e-8 for r in results),
             cost_worsened=sum(r['new_cost'] is None and r['old_cost'] is not None or
                    r['new_cost'] is not None and r['old_cost'] is not None and r['new_cost']>r['old_cost']+1e-8 for r in results),
             equal_cost_training_updates=sum(r['new_equal_cost_updates'] for r in results),
             note='Esforço secundário considera o número de expansões na sondagem; despesas totais do treinamento são registradas separadamente.')
    with (out/'paired.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,results[0].keys());w.writeheader();w.writerows(results)
    (out/'summary.json').write_text(json.dumps(summary_dict,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'changed_cases.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    return summary_dict

if __name__=='__main__':
    pa=argparse.ArgumentParser()
    pa.add_argument('--per-group',type=int,default=8)
    pa.add_argument('--probe-budget',type=int,default=13)
    pa.add_argument('--max-probes',type=int,default=70)
    pa.add_argument('--output',default='results/priority_a')
    pa.add_argument('--seed-base',type=int,default=20261210)
    args=pa.parse_args()
    print(json.dumps(run(args.per_group,args.probe_budget,args.max_probes,args.output,args.seed_base),ensure_ascii=False,indent=2))
