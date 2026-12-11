"""Avaliação pareada de WCS-A progressivo, q embaralhado e A*.

Força bruta serve SOMENTE para pontuar os resultados depois da busca.
Sementes e grafos determinísticos; BGT é decodificado antes de toda pesquisa.
"""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
from random import Random
from statistics import mean,median
from time import perf_counter
from math import isfinite
from progressive_tsp import ProgressiveTSPConfig, prepare_index, benchmark_one
from src.experiment import exact_reference


def generate_case(n:int,seed:int,sparse:bool)->dict:
    rng=Random(seed)
    cities=[chr(ord('A')+i) for i in range(n)]
    graph={u:{} for u in cities}
    # Guaranteed directed Hamiltonian circuit in every case.
    order=[cities[0]]+rng.sample(cities[1:],len(cities)-1)
    for a,b in zip(order,order[1:]+order[:1]):
        graph[a][b]=float(rng.randint(1,80))
    for u in cities:
        for v in cities:
            if u!=v and v not in graph[u] and (not sparse or rng.random()<0.17):
                graph[u][v]=float(rng.randint(1,80))
    return graph


def evaluate(n_per_group=7,probe_budget=13,max_probes=70,
             geometric_steps=3,midpoint_steps=0,seed=20261210,backend='python',
             outdir:Path|None=None,tie_break='prefer_zero'):
    cfg=ProgressiveTSPConfig(max_expansions_per_probe=probe_budget,
             max_candidate_probes=max_probes,geometric_steps=geometric_steps,
             midpoint_steps=midpoint_steps,update_backend=backend,tie_break=tie_break)
    rows=[]; detailed=[]; build_ms=[];state_sizes=[]
    for n in (5,6,7,8):
        for sparse in (False,True):
            for instance in range(n_per_group):
                case_seed=seed+n*10000+int(sparse)*1000+instance
                adj=generate_case(n,case_seed,sparse)
                t0=perf_counter();index=prepare_index(adj,cfg.origin,cfg.max_cities,cfg.use_bgt_state_index)
                build_time=(perf_counter()-t0)*1000
                ret=benchmark_one(index,cfg)
                oracle=exact_reference(index.decoded_roads,cfg.origin,max_cities=8)
                # Oracle may NEVER be passed into benchmark_one / run_progressive.
                assert isfinite(oracle['cost'])
                o=oracle['cost']
                pg=ret['progressive']; rnd=ret['randomized'];local=ret['astar_small'];eq=ret['astar_same_expansions']
                costs=[pg['cost'],rnd['cost'],local.physical_cost if local.route else None,
                       eq.physical_cost if eq.route else None]
                record=dict(case_id=f'n{n}_{"sparse" if sparse else "full"}_{instance}',
                  seed=case_seed,n=n,sparse=sparse,edges=sum(map(len,adj.values())),
                  oracle=o,progressive=costs[0],random_q=costs[1],astar_local=costs[2],astar_equal_exp=costs[3],
                  pg_optimal=(costs[0] is not None and abs(costs[0]-o)<1e-7),
                  rnd_optimal=(costs[1] is not None and abs(costs[1]-o)<1e-7),
                  local_optimal=(costs[2] is not None and abs(costs[2]-o)<1e-7),
                  equal_optimal=(costs[3] is not None and abs(costs[3]-o)<1e-7),
                  pg_probes=pg['probes'],pg_expansions=pg['expansions'],
                  rnd_probes=rnd['probes'],rnd_expansions=rnd['expansions'],
                  local_expansions=local.expanded,equal_expansions=eq.expanded,
                  pg_ms=round(pg['elapsed_ms'],3),rnd_ms=round(rnd['elapsed_ms'],3),
                  local_ms=round(local.elapsed_ms,3),equal_ms=round(eq.elapsed_ms,3),
                  build_bgt_ms=round(build_time,3),
                  roads_bgt_bytes=len(index.encoded_roads),states_bgt_bytes=len(index.encoded_states),
                  state_vertices=index.state_vertices,state_edges=index.state_edges,
                  pg_initial_mask=pg['initial_mask'],pg_initial_cost=pg['initial_cost'],
                  pg_weight_0=pg['weights'][0],pg_weight_1=pg['weights'][1],pg_weight_2=pg['weights'][2],
                  pg_accepted_updates=sum(c['accepted'] for c in pg['cycles'][1:]))
                rows.append(record); build_ms.append(build_time)
                state_sizes.append(index.state_vertices)
                detailed.append({'case_id':record['case_id'],'adjacency':adj,'oracle':oracle,
                                 'progressive':pg,'random_q':rnd})
    def summary_for(prefix):
        found=[r for r in rows if r[prefix] is not None]
        names={'progressive':'pg_optimal','random_q':'rnd_optimal','astar_local':'local_optimal','astar_equal_exp':'equal_optimal'}
        optimal=sum(r[names[prefix]] for r in rows)
        return dict(found=len(found),optimal=optimal,total=len(rows),
                    gap_mean_pct=round(mean(100*(r[prefix]-r['oracle'])/r['oracle'] for r in found),4) if found else None,
                    mean_elapsed_ms=round(mean(r[{'progressive':'pg_ms','random_q':'rnd_ms','astar_local':'local_ms','astar_equal_exp':'equal_ms'}[prefix]] for r in rows),3))
    summary={'cases':len(rows),'config':cfg.__dict__,
             'progressive':summary_for('progressive'),'random_q':summary_for('random_q'),
             'astar_local':summary_for('astar_local'),'astar_equal_exp':summary_for('astar_equal_exp'),
             'progressive_improvements_over_first':sum(r['progressive'] is not None and (r['pg_initial_cost'] is None or r['progressive']<r['pg_initial_cost']-1e-7) for r in rows),
             'progressive_geometric_commits':sum(r['pg_accepted_updates'] for r in rows),
             'pair_progressive_vs_random':dict(better=sum(r['progressive'] is not None and (r['random_q'] is None or r['progressive']<r['random_q']-1e-7) for r in rows),
                 worse=sum(r['random_q'] is not None and (r['progressive'] is None or r['random_q']<r['progressive']-1e-7) for r in rows)),
             'mean_build_bgt_ms':round(mean(build_ms),3),'mean_state_vertices':round(mean(state_sizes),1),
             'notes':['A* equal-exp uses a single search with same total expanded nodes as progressive, not same CPU time.',
                      'Random-q permutes geometric WPN schedule with same per-probe and total-probe caps.',
                      'Oracle used for evaluation only; all costs are physical route distances.',
                      'Progressive initial zero mask is row 1; first factor = 1.']}
    if outdir:
        outdir.mkdir(parents=True,exist_ok=True)
        with (outdir/'benchmark.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        (outdir/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
        (outdir/'trace_cases.json').write_text(json.dumps(detailed,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    return summary,rows,detailed


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--per-group',type=int,default=7)
    parser.add_argument('--budget',type=int,default=13)
    parser.add_argument('--max-probes',type=int,default=70)
    parser.add_argument('--midpoints',type=int,default=0)
    parser.add_argument('--tie-break',choices=['prefer_zero','prefer_active'],default='prefer_zero')
    parser.add_argument('--backend',choices=['auto','python','module'],default='python')
    parser.add_argument('--outdir',type=Path,default=Path('results'))
    args=parser.parse_args()
    summary,_,_=evaluate(args.per_group,args.budget,args.max_probes,
                       midpoint_steps=args.midpoints,backend=args.backend,outdir=args.outdir,tie_break=args.tie_break)
    print(json.dumps(summary,ensure_ascii=False,indent=2))
