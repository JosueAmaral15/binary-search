"""WCS-A/BGT para experimentos de TSP pequeno e restrito.

A busca é uma heurística de feixe com pesos de preferência WCS-A;
a função objetivo real permanece a distância física e é verificada.
Nenhuma etapa emprega A*, Held-Karp ou um oráculo exato na busca.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from itertools import combinations, permutations
from math import isfinite, inf, factorial
from typing import Mapping
import json
from .bgt2 import Graph

Adj = dict[str, dict[str, float]]


@dataclass(frozen=True)
class ExperimentConfig:
    """Parâmetros experimentais; os valores são propostas, não ótimos comprovados."""
    origin: str = 'A'
    max_cities: int = 7
    max_cycles: int = 6
    beam_width: int = 2
    max_expansions_per_probe: int = 3000
    max_masks_per_cycle: int = 48
    mask_strategy: str = 'singles_pairs'  # também: exhaustive
    max_exhaustive_edges: int = 12
    wpn_factors: tuple[float, ...] = (0.5, 2.0, 0.25, 4.0)
    wpn_strategy: str = 'geometric_refinement'  # também: fixed_grid
    max_factor_abs: float = 256.0
    initial_wpn: float = 1.0
    initialization_policy: str = 'all_edges'  # também: first_feasible_tour
    late_initialization: bool = False
    late_initialization_base: float = 1.0
    allow_negative_wpn: bool = False
    tolerance: float = 1e-9
    max_trace_rows: int = 30000

    def __post_init__(self):
        if self.initial_wpn != 1.0:
            raise ValueError('Neste experimento o primeiro WPN deve ser 1')
        if self.max_cities < 2 or self.max_cycles < 0 or self.beam_width < 1:
            raise ValueError('Limites de cidades/ciclos/feixe inválidos')
        if self.max_expansions_per_probe < 1 or self.max_masks_per_cycle < 1:
            raise ValueError('Orçamentos devem ser positivos')
        if self.mask_strategy not in ('singles_pairs','exhaustive'):
            raise ValueError('mask_strategy inválida')
        if self.wpn_strategy not in ('geometric_refinement','fixed_grid'):
            raise ValueError('wpn_strategy inválida')
        if self.initialization_policy not in ('all_edges','first_feasible_tour'):
            raise ValueError('initialization_policy inválida')
        if self.max_exhaustive_edges < 1 or self.max_factor_abs <= 1:
            raise ValueError('limites de máscara/fator inválidos')
        if self.tolerance < 0 or not isfinite(self.tolerance):
            raise ValueError('tolerance inválida')
        if not isfinite(self.late_initialization_base) or self.late_initialization_base <= 0:
            raise ValueError('late_initialization_base inválida')
        if not self.wpn_factors or any(not isfinite(q) or q == 0 or abs(q)>self.max_factor_abs for q in self.wpn_factors):
            raise ValueError('wpn_factors inválidos')
        if not self.allow_negative_wpn and any(q<0 for q in self.wpn_factors):
            raise ValueError('WPN negativo exige allow_negative_wpn=True')
        if self.max_trace_rows < 1:
            raise ValueError('max_trace_rows inválido')


def validate_adj(adj: Mapping, origin: str, max_cities: int) -> Adj:
    if not isinstance(adj, Mapping) or not adj:
        raise ValueError('Grafo vazio/inválido')
    cities = list(dict.fromkeys([*adj, *(v for ns in adj.values() for v in ns)]))
    if any(not isinstance(v,str) or not v for v in cities) or len(cities) < 2 or len(cities) > max_cities:
        raise ValueError('Cidade inválida ou limite experimental excedido')
    if origin not in cities:
        raise ValueError('Origem ausente')
    out:Adj={u:{} for u in cities}
    for u,neighbors in adj.items():
        if not isinstance(neighbors,Mapping): raise ValueError('Adjacência inválida')
        for v,c in neighbors.items():
            if u == v: raise ValueError('Laços não são estradas TSP nesta implementação')
            if isinstance(c,bool) or not isinstance(c,(float,int)) or not isfinite(c) or c<0:
                raise ValueError('Custos físicos devem ser reais finitos não negativos')
            out[u][v] = float(c)
    return out


def road_keys(adj:Adj) -> list[tuple[str,str]]:
    return [(u,v) for u in adj for v in adj[u]]


def to_bgt(adj:Adj, origin='A') -> bytes:
    adj = validate_adj(adj,origin,max_cities=10_000)
    graph=Graph(scope='tsp_roads',root=origin,meta={'kind':'roads','costs_are_physical':True})
    for city in adj: graph.add_vertex(city,{'city':city})
    k=0
    for u,ns in adj.items():
        for v,cost in ns.items():
            graph.add_edge(f'road:{k}',u,v,kind='road',data={'cost':cost}); k+=1
    return graph.dumps()


def from_bgt(blob:bytes) -> Adj:
    graph=Graph.loads(blob)
    if not graph.vertices: raise ValueError('BGT vazio')
    out={u:{} for u in graph.vertices}
    for e in graph.edges:
        if e.kind!='road' or e.dst in out[e.src]: raise ValueError('Aresta BGT inválida/repetida')
        cost=e.data.get('cost')
        if isinstance(cost,bool) or not isinstance(cost,(int,float)) or not isfinite(cost) or cost<0:
            raise ValueError('Custo BGT inválido')
        out[e.src][e.dst]=float(cost)
    return out


def route_cost(adj:Adj,route:tuple[str,...]|list[str])->float:
    return sum(adj.get(u,{}).get(v,inf) for u,v in zip(route,route[1:]))


@dataclass
class Tour:
    route: tuple[str,...]
    physical_cost: float
    heuristic_score: float
    expanded: int
    completed: int


def beam_tour(adj:Adj,origin:str,weights:dict[tuple[str,str],float],
              *, beam_width:int, max_expansions:int, block_zero:bool=False, stats:dict|None=None)->Tour|None:
    """Busca em feixe; não é exata e NÃO usa A*.
    Mantém somente beam_width caminhos parciais por profundidade.
    Se o orçamento esgotar, resultado None não prova inviabilidade do grafo.
    """
    n=len(adj)
    frontier=[((origin,), 0., 0.)]
    expanded=0
    def finish(result):
        if stats is not None:stats['expanded']=expanded
        return result
    for _depth in range(n-1):
        candidates=[]
        for path,heur,phys in frontier:
            src=path[-1]
            for dest,cost in adj[src].items():
                if dest in path or (block_zero and weights[(src,dest)]==0):continue
                expanded+=1
                if expanded>max_expansions: break
                w=weights[(src,dest)]
                candidates.append((path+(dest,),heur+cost*w,phys+cost))
            if expanded>max_expansions:break
        if not candidates: return finish(None)
        candidates.sort(key=lambda item:(item[1],item[2],item[0]))
        frontier=candidates[:beam_width]
        if expanded>max_expansions:return finish(None)
    complete=[]
    for path,heur,phys in frontier:
        src=path[-1]
        if origin in adj[src] and (not block_zero or weights[(src,origin)]!=0):
            expanded+=1
            if expanded>max_expansions: break
            c=adj[src][origin]
            complete.append(Tour(path+(origin,),phys+c,heur+c*weights[(src,origin)],expanded,len(complete)+1))
    if not complete:return finish(None)
    complete.sort(key=lambda t:(t.heuristic_score,t.physical_cost,t.route))
    chosen=complete[0]; chosen.completed=len(complete)
    return finish(chosen)


def exact_reference(adj:Adj,origin:str,*,max_cities=8)->dict:
    """Força bruta **somente** para avaliação independente, não usado no WCS."""
    if len(adj)>max_cities:raise ValueError('Oráculo exato desabilitado para este tamanho')
    others=[u for u in adj if u!=origin]
    best=None;count=0
    for perm in permutations(others):
        path=(origin,)+perm+(origin,)
        c=route_cost(adj,path)
        if isfinite(c):
            count+=1
            if best is None or (c,path)<(best[0],best[1]):best=(c,path)
    return {'route':None if best is None else list(best[1]),'cost':inf if best is None else best[0],
            'feasible_tours':count,'permutations':factorial(len(others))}


def _initial_weights(adj:Adj,config:ExperimentConfig):
    roads=road_keys(adj)
    weights={road:0.0 for road in roads}
    if config.initialization_policy=='all_edges':
        mask=set(roads)
    else:
        # Primeira rota viável, na ordem determinística da tabela restrita.
        mask=None
        for p in permutations([u for u in adj if u!=config.origin]):
            route=(config.origin,)+p+(config.origin,)
            if isfinite(route_cost(adj,route)):
                mask=set(zip(route,route[1:]));break
        if mask is None:return weights,0
    for road in mask:
        weights[road]=config.initial_wpn
    return weights,len(mask)


def _masks(roads:list[tuple[str,str]],incumbent:Tour|None,weights:dict,
           config:ExperimentConfig):
    active=[e for e in roads if weights[e]!=0 or config.late_initialization]
    if not active:return []
    if config.mask_strategy=='exhaustive':
        if len(active)>config.max_exhaustive_edges:
            raise ValueError('Busca exaustiva excede max_exhaustive_edges')
        source=(combo for k in range(1,len(active)+1) for combo in combinations(active,k))
    else:
        chosen=set(zip(incumbent.route,incumbent.route[1:])) if incumbent else set()
        ordered=[e for e in active if e in chosen]+[e for e in active if e not in chosen]
        source=(combo for size in (1,2) for combo in combinations(ordered,size))
    masks=[]
    for mask in source:
        masks.append(mask)
        if len(masks)>=config.max_masks_per_cycle:break
    return masks


def _factors(cfg:ExperimentConfig,iteration:int)->tuple[float,...]:
    q_values=list(cfg.wpn_factors)
    if cfg.allow_negative_wpn:q_values.extend([-1.,-0.5,-2.])
    if cfg.wpn_strategy=='geometric_refinement' and iteration>1:
        for q in cfg.wpn_factors:
            if q>0:
                q_values.extend([q**(1/iteration),q**iteration])
    return tuple(dict.fromkeys(q for q in q_values
                               if isfinite(q) and q!=0 and abs(q)<=cfg.max_factor_abs))


def _candidate_weights(weights:dict,mask:tuple,q:float,cfg:ExperimentConfig):
    """Mesmo contrato de WCS-A._candidate_weights do módulo anterior.
    Bit 0 preserva; bit 1 multiplica. Zero absorvente salvo opt-in.
    """
    updated=weights.copy()
    for edge in mask:
        old=weights[edge]
        if old!=0:updated[edge]=old*q
        elif cfg.late_initialization:updated[edge]=cfg.late_initialization_base*q
    return updated


@dataclass
class RunResult:
    initial_route:tuple[str,...]|None
    initial_cost:float
    best_route:tuple[str,...]|None
    best_cost:float
    weights:dict
    cycles:list[dict]
    trace:list[dict]
    probes:int
    total_expansions:int
    initialized_edges:int
    termination:str
    def as_dict(self):
        d=asdict(self)
        d['weights']={u+'->'+v:w for (u,v),w in self.weights.items()}
        return d


def solve_wcs_tsp(blob:bytes,config:ExperimentConfig=ExperimentConfig())->RunResult:
    adj=validate_adj(from_bgt(blob),config.origin,config.max_cities)
    roads=road_keys(adj)
    weights,active_count=_initial_weights(adj,config)
    forbid_zero=(config.initialization_policy=='first_feasible_tour')
    stat={}
    baseline=beam_tour(adj,config.origin,weights,beam_width=config.beam_width,
                       max_expansions=config.max_expansions_per_probe,block_zero=forbid_zero,stats=stat)
    best=baseline;probes=1;expanded=stat['expanded']
    initial_cost=baseline.physical_cost if baseline else inf
    trace=[];cycles=[]
    if baseline is None:return RunResult(None,inf,None,inf,weights,cycles,trace,1,expanded,active_count,'no_tour_found_under_budget')
    for cycle_no in range(1,config.max_cycles+1):
        masks=_masks(roads,best,weights,config)
        factors=_factors(config,cycle_no)
        winner=None
        examined=0;improving=0
        for mask in masks:
            for q in factors:
                candidate_weights=_candidate_weights(weights,mask,q,config)
                stat={}
                tour=beam_tour(adj,config.origin,candidate_weights,beam_width=config.beam_width,
                               max_expansions=config.max_expansions_per_probe,block_zero=forbid_zero,stats=stat)
                probes+=1
                expanded+=stat['expanded']
                examined+=1
                if tour and tour.physical_cost < best.physical_cost-config.tolerance:
                    improving+=1
                    k=(tour.physical_cost,len(mask),abs(q-1.),tour.route)
                    if winner is None or k < winner[0]:winner=(k,q,mask,candidate_weights,tour)
                if len(trace)<config.max_trace_rows:
                    trace.append({'cycle':cycle_no,'wpn':q,
                                  'mask':';'.join(f'{a}->{b}' for a,b in mask),
                                  'route':'' if tour is None else '->'.join(tour.route),
                                  'physical_cost':None if tour is None else tour.physical_cost,
                                  'search_score':None if tour is None else tour.heuristic_score,
                                  'improves_incumbent':bool(tour and tour.physical_cost < best.physical_cost-config.tolerance),
                                  'expanded':stat['expanded']})
        if winner is not None:
            _,q,mask,weights,best=winner
            cycles.append({'cycle':cycle_no,'accepted':True,'wpn':q,
                           'mask':[f'{u}->{v}' for u,v in mask],
                           'cost':best.physical_cost,'route':list(best.route),
                           'probes':examined,'improving_probes':improving})
        else:
            cycles.append({'cycle':cycle_no,'accepted':False,'wpn':None,
                           'mask':[],'cost':best.physical_cost,'route':list(best.route),
                           'probes':examined,'improving_probes':0})
    return RunResult(baseline.route,initial_cost,best.route,best.physical_cost,weights,
                     cycles,trace,probes,expanded,active_count,'completed_cycle_budget')


def load_config_json(path:str)->ExperimentConfig:
    with open(path,encoding='utf-8') as f: opts=json.load(f)
    if 'wpn_factors' in opts:opts['wpn_factors']=tuple(opts['wpn_factors'])
    return ExperimentConfig(**opts)


def json_safe(obj):
    """Converte infinitos de instâncias sem rota em null JSON padronizado."""
    if isinstance(obj,float) and not isfinite(obj):return None
    if isinstance(obj,dict):return {str(k):json_safe(v) for k,v in obj.items()}
    if isinstance(obj,(tuple,list)):return [json_safe(v) for v in obj]
    return obj
