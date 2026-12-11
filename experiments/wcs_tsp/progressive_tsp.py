"""Reexecução do TSP com WCS-A progressivo corrigido.

O WCS-A ajusta pesos de CARACTERÍSTICAS de uma busca ordenada por A*.
As distâncias físicas não são modificadas. Cada sondagem usa apenas dados BGT
reconstruídos. A primeira linha da tabela-verdade é sempre a máscara 000.

Ao contrário de uma soma linear, o custo discreto do TSP não é monótono no WPN;
portanto: exploração geométrica, sem qualquer bisseção de optimalidade.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from itertools import product
from math import inf, isfinite, sqrt
from time import perf_counter
from random import Random
from typing import Any

from objective_policy import objective_key, is_improvement
from adapter_legacy import (
    AdapterConfig, prepare_index, bounded_astar, WCSUpdateAdapter, masks_for,
    BGTStateIndex, SearchResult,
)


def valid_result(r:SearchResult, index:BGTStateIndex) -> bool:
    if r.route is None:
        return not isfinite(r.physical_cost)
    cities=index.cities
    if len(r.route)!=len(cities)+1 or r.route[0]!=index.origin or r.route[-1]!=index.origin:
        return False
    if set(r.route[:-1])!=set(cities) or len(set(r.route[:-1]))!=len(cities):
        return False
    expected=0.0
    for a,b in zip(r.route,r.route[1:]):
        if b not in index.decoded_roads[a]:return False
        expected+=index.decoded_roads[a][b]
    return abs(expected-r.physical_cost)<1e-7


@dataclass(frozen=True)
class ProgressiveTSPConfig:
    origin:str='A'
    max_expansions_per_probe:int=13
    max_candidate_probes:int=90
    geometric_steps:int=3
    midpoint_steps:int=0  # experimental; no proof of bisection
    allow_negative_wpn:bool=False
    late_initialization:bool=False
    late_initialization_base:float=1.0
    tie_break:str='prefer_zero'  # or prefer_active (experimental)
    quality_policy:str='cost_then_effort'  # strict_cost preserva política histórica
    random_seed:int=20261210
    max_cities:int=8
    update_backend:str='auto'
    use_bgt_state_index:bool=True
    use_state_dominance:bool=True
    tolerance:float=1e-9

    def __post_init__(self):
        if self.max_expansions_per_probe<1 or self.max_candidate_probes<8:
            raise ValueError('Orcamento insuficiente para avaliar a primeira tabela verdade')
        if self.geometric_steps<0 or self.geometric_steps>10:
            raise ValueError('Numero de etapas geometricas invalido')
        if self.midpoint_steps<0 or self.midpoint_steps>20:
            raise ValueError('Etapas de refinamento invalidas')
        if self.tie_break not in ('prefer_zero','prefer_active'):
            raise ValueError('Criterio de empate invalido')
        if self.quality_policy not in ('strict_cost','cost_then_effort'):
            raise ValueError('Politica de qualidade invalida')
        if self.update_backend not in ('auto','module','python'):
            raise ValueError('Backend invalido')
        if self.max_cities<2 or self.max_cities>10:
            raise ValueError('Numero de cidades invalido')

    def adapter_config(self):
        return AdapterConfig(
            origin=self.origin, max_cities=self.max_cities,
            max_expansions_per_probe=self.max_expansions_per_probe,
            max_candidate_probes=self.max_candidate_probes,
            allow_negative_wpn=self.allow_negative_wpn,
            late_initialization=self.late_initialization,
            late_initialization_base=self.late_initialization_base,
            update_backend=self.update_backend,
            use_bgt_state_index=self.use_bgt_state_index,
            use_state_dominance=self.use_state_dominance,
        )


def factor_schedule(cfg:ProgressiveTSPConfig) -> list[tuple[str,float]]:
    """Explora geometricamente o WPN, sem salto analítico para q ótimo.

    Cada q corresponde a uma tabela completa sobre os pesos do início do ciclo.
    Primeiro cresce q=2,4,...; só depois decai q=1/2,1/4,... .
    Opcionalmente sonda pontos médios em escala logarítmica, que NÃO são uma
    bisseção correta para a função descontinua do TSP.
    """
    g=[2.**k for k in range(1,cfg.geometric_steps+1)]
    d=[2.**-k for k in range(1,cfg.geometric_steps+1)]
    schedule=[('growth',q) for q in g]+[('decay',q) for q in d]
    if cfg.allow_negative_wpn:
        schedule += [('negative_growth',-2.**k) for k in range(cfg.geometric_steps)]
        schedule += [('negative_decay',-2.**-k) for k in range(1,cfg.geometric_steps+1)]
    # Each adjacent pair of SAME SIGN is optionally refined; purely exploratory.
    if cfg.midpoint_steps:
        for category,values in [('growth',g),('decay',d)]:
            vals=[1.] + values
            for a,b in zip(vals,vals[1:]):
                la,lb=a,b
                for _ in range(cfg.midpoint_steps):
                    mid=sqrt(la*lb)
                    schedule.append(('exploratory_midpoint_'+category,mid))
                    lb=mid
    return schedule


def _ranking(r:SearchResult,mask:tuple[int,...],cfg:ProgressiveTSPConfig)->tuple:
    return objective_key(r,mask,tie_break=cfg.tie_break,policy=cfg.quality_policy)


def improves(candidate:SearchResult,incumbent:SearchResult,eps=1e-9,
             policy='strict_cost')->bool:
    """Compatível com testes anteriores (política histórica por padrão)."""
    return is_improvement(candidate,incumbent,tolerance=eps,policy=policy)


def run_progressive(index:BGTStateIndex,cfg:ProgressiveTSPConfig,
                    *,random_schedule=False)->dict[str,Any]:
    t0=perf_counter()
    rng=Random(cfg.random_seed)
    updater=WCSUpdateAdapter(cfg.adapter_config())
    evaluated=[];cycles=[];expansions=generated=0
    best=None;best_mask=();weights=(0.,0.,0.)
    accepted_equal_cost_updates=0

    def probe(w,mask,q,cycle,phase):
        nonlocal expansions,generated
        r=bounded_astar(index,w,cfg.max_expansions_per_probe,
                        cfg.tolerance,use_dominance=cfg.use_state_dominance)
        if not valid_result(r,index):raise AssertionError('Caminho invalido ou custo alterado')
        expansions+=r.expanded;generated+=r.generated
        evaluated.append(dict(probe=len(evaluated)+1,cycle=cycle,phase=phase,
                              q=q,mask=''.join('1' if i in mask else '0' for i in range(3)),
                              weights=list(w),cost=r.physical_cost if r.route else None,
                              route=list(r.route) if r.route else None,expansions=r.expanded,
                              generated=r.generated,deepest=r.deepest,certified=r.optimal_certified))
        return r

    # Primeira linha é SEMPRE 000, WPN=1, pesos [0,0,0].
    for bits in product((0,1),repeat=3):
        mask=tuple(i for i,b in enumerate(bits) if b)
        w=updater.initial(mask)
        r=probe(w,mask,1.,1,'initial_truth_table')
        candidate=(r,w,mask)
        if best is None or _ranking(r,mask,cfg)<_ranking(best[0],best[2],cfg):best=candidate
    init_r,weights,init_mask=best
    best_r=init_r
    cycles.append(dict(cycle=1,phase='initial_truth_table',q=1.,
                       accepted=True,mask=''.join('1' if i in init_mask else '0' for i in range(3)),
                       cost=best_r.physical_cost if best_r.route else None,weights=list(weights),
                       probes=8))
    schedule=factor_schedule(cfg)
    if random_schedule:rng.shuffle(schedule)
    for idx,(phase,q) in enumerate(schedule,start=2):
        if len(evaluated)>=cfg.max_candidate_probes:break
        masks=masks_for(weights,cfg.late_initialization)
        if not masks:break
        incumbent_weights=weights
        newbest=None;begin=len(evaluated)
        for mask in masks:
            if len(evaluated)>=cfg.max_candidate_probes:break
            cw=updater.update(incumbent_weights,mask,q)
            cr=probe(cw,mask,q,idx,phase)
            if improves(cr,best_r,cfg.tolerance,cfg.quality_policy):
                if newbest is None or _ranking(cr,mask,cfg)<_ranking(newbest[0],newbest[2],cfg):
                    newbest=(cr,cw,mask)
        if newbest is not None:
            if best_r.route is not None and newbest[0].route is not None and abs(best_r.physical_cost-newbest[0].physical_cost)<=cfg.tolerance:
                accepted_equal_cost_updates+=1
            best_r,weights,chosen_mask=newbest
            init_mask=chosen_mask
            accepted=True
        else:chosen_mask=();accepted=False
        cycles.append(dict(cycle=idx,phase=phase,q=q,accepted=accepted,
                           mask=''.join('1' if i in chosen_mask else '0' for i in range(3)),
                           cost=best_r.physical_cost if best_r.route else None,
                           weights=list(weights),probes=len(evaluated)-begin))
    # All data reported here is for search ONLY: oracle is never consulted.
    return dict(route=list(best_r.route) if best_r.route else None,
                cost=best_r.physical_cost if best_r.route else None,
                weights=list(weights),initial_cost=init_r.physical_cost if init_r.route else None,
                initial_mask=''.join('1' if i in best[2] else '0' for i in range(3)),
                probes=len(evaluated),expansions=expansions,generated=generated,
                elapsed_ms=(perf_counter()-t0)*1000,cycles=cycles,trace=evaluated,
                update_backend=updater.mode,certified=best_r.optimal_certified,
                accepted_equal_cost_effort_updates=accepted_equal_cost_updates,
                quality_policy=cfg.quality_policy)


def benchmark_one(index:BGTStateIndex,cfg:ProgressiveTSPConfig)->dict:
    progressive=run_progressive(index,cfg)
    randomized=run_progressive(index,cfg,random_schedule=True)
    baseline=bounded_astar(index,(0.,0.,0.),cfg.max_expansions_per_probe,
                           use_dominance=cfg.use_state_dominance)
    equivalent=bounded_astar(index,(0.,0.,0.),max(1,progressive['expansions']),
                             use_dominance=cfg.use_state_dominance)
    return dict(progressive=progressive,randomized=randomized,
                astar_small=baseline,astar_same_expansions=equivalent)
