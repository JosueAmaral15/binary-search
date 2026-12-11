"""Adaptador experimental: WCS-A otimiza PESOS DE CARACTERÍSTICAS da busca,
não distâncias físicas das arestas. Dados e transições são decodificados de BGT2.

Python >= 3.10; biblioteca padrão apenas. Pesquisa: Josué Amaral (WCS/BGT).
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from collections import defaultdict
from heapq import heappush, heappop
from itertools import product
from math import isfinite, inf, sqrt
from random import Random
from statistics import median
from time import perf_counter
from typing import Any, Mapping

from src.experiment import validate_adj, to_bgt, from_bgt, exact_reference, beam_tour
from src.state_dag import build_state_dag
from src.bgt2 import Graph

Features = tuple[float, float, float]
Weights = tuple[float, float, float]
DEFAULT_FEATURES = ('restante_lb', 'passo_recente', 'escassez')


@dataclass(frozen=True)
class AdapterConfig:
    origin: str = 'A'
    max_cities: int = 8
    max_cycles: int = 2
    max_expansions_per_probe: int = 20
    max_candidate_probes: int = 100
    initial_wpn: float = 1.0
    wpn_factors: tuple[float, ...] = (0.5, 2.0, 0.25, 4.0)
    allow_negative_wpn: bool = False
    late_initialization: bool = False
    late_initialization_base: float = 1.0
    use_bgt_state_index: bool = True
    use_state_dominance: bool = True
    update_backend: str = 'auto'  # auto, module, python
    tolerance: float = 1e-9
    random_seed: int = 901

    def __post_init__(self):
        if self.initial_wpn != 1.0:
            raise ValueError('Primeira iteracao deve usar WPN=1')
        if self.max_cities < 2 or self.max_cities > 10 or self.max_cycles < 0:
            raise ValueError('Limites experimentais invalidos')
        if self.max_expansions_per_probe < 1 or self.max_candidate_probes < 7:
            raise ValueError('Orcamentos invalidos')
        if not self.wpn_factors or any(not isfinite(x) or x == 0 for x in self.wpn_factors):
            raise ValueError('Fatores invalidos')
        if not self.allow_negative_wpn and any(x < 0 for x in self.wpn_factors):
            raise ValueError('WPN negativo exige opt-in')
        if not isfinite(self.late_initialization_base) or self.late_initialization_base <= 0:
            raise ValueError('Base tardia invalida')
        if self.update_backend not in ('auto','module','python'):
            raise ValueError('Backend WCS invalido')
        if self.tolerance < 0 or not isfinite(self.tolerance):
            raise ValueError('Tolerancia invalida')


@dataclass
class SearchResult:
    route: tuple[str, ...] | None
    physical_cost: float
    expanded: int
    generated: int
    deepest: int
    optimal_certified: bool
    elapsed_ms: float
    status: str


class BGTStateIndex:
    """Indice das transicoes obtidas da SERIALIZACAO E DECODIFICACAO do BGT.

    A busca consulta somente as arestas decodificadas para expandir estados.
    A representacao não é uma inferencia do algoritmo de otimizacao.
    """
    def __init__(self, adj: dict, origin: str, use_state_bgt: bool = True):
        self.adj = adj
        self.origin = origin
        self.cities = tuple(adj)
        self.bit = {city: 1 << i for i, city in enumerate(self.cities)}
        self.full = (1 << len(self.cities)) - 1
        self.encoded_roads = to_bgt(adj, origin)
        self.decoded_roads = from_bgt(self.encoded_roads)
        if self.decoded_roads != adj:
            raise ValueError('Nao preservou custos/arestas no BGT de ruas')
        self.encoded_states = b''
        self.state_vertices = 0
        self.state_edges = 0
        self.transition = {}
        self.use_state_bgt = use_state_bgt
        if use_state_bgt:
            g = build_state_dag(self.decoded_roads, origin, max_cities=len(adj))
            self.encoded_states = g.dumps()
            rebuilt = Graph.loads(self.encoded_states)
            self.state_vertices = len(rebuilt.vertices)
            self.state_edges = len(rebuilt.edges)
            outgoing = defaultdict(list)
            for e in rebuilt.edges:
                if e.kind not in ('advance', 'return'):
                    raise ValueError('Aresta de estado nao reconhecida')
                v = rebuilt.vertices[e.dst].value
                cost = float(e.data['cost'])
                outgoing[e.src].append((str(v['current']), cost, e.kind))
            self.transition = dict(outgoing)

    def successors(self, mask: int, current: str):
        if not self.use_state_bgt:
            if mask == self.full:
                if self.origin in self.decoded_roads[current]:
                    return [(self.origin,self.decoded_roads[current][self.origin],'return')]
                return []
            return [(v,c,'advance') for v,c in self.decoded_roads[current].items()
                    if v != self.origin and not mask & self.bit[v]]
        state_id = f's:{mask}:{self.cities.index(current)}'
        return self.transition.get(state_id, [])


def lower_bound(index: BGTStateIndex, mask: int, cur: str) -> float:
    """Limite inferior admissivel (custos nao negativos):
    uma saida obrigatoria de cada vertice ainda nao fixado no circuito.
    Nunca conta mais arestas do que um complemento Hamiltoniano real.
    """
    adj = index.decoded_roads
    remaining = [v for v in index.cities if not (mask & index.bit[v])]
    if not remaining:
        return adj[cur].get(index.origin, inf)
    lb = min((adj[cur].get(v, inf) for v in remaining), default=inf)
    if not isfinite(lb):
        return inf
    for u in remaining:
        candidates = [v for v in remaining if v != u] + [index.origin]
        mn = min((adj[u].get(v, inf) for v in candidates), default=inf)
        if not isfinite(mn):
            return inf
        lb += mn
    return lb


def state_features(index: BGTStateIndex, mask: int, cur: str, last_leg: float) -> Features:
    lb = lower_bound(index,mask,cur)
    if not isfinite(lb):
        return (inf, last_leg, inf)
    remaining = [v for v in index.cities if not (mask & index.bit[v])]
    if not remaining:
        return (lb, last_leg, 0.0)
    # Escassez de opcoes das cidades restantes; heuristica, NAO limite inferior.
    scarcity = 0.0
    for u in remaining:
        possible = sum(v in index.decoded_roads[u]
                       for v in remaining + [index.origin] if v != u)
        if possible == 0:
            return (inf,last_leg,inf)
        scarcity += 1.0 / possible
    return lb, last_leg, scarcity * index.scale


def prepare_index(adj_or_blob: Mapping | bytes, origin='A', max_cities=8, use_bgt_state_index=True):
    if isinstance(adj_or_blob, bytes):
        adj=from_bgt(adj_or_blob)
    else:
        adj=validate_adj(adj_or_blob,origin,max_cities)
    if len(adj)>max_cities:
        raise ValueError('Limite de cidades excedido')
    index=BGTStateIndex(adj,origin,use_bgt_state_index)
    all_costs=[cost for neighbors in adj.values() for cost in neighbors.values()]
    index.scale = median(all_costs) if all_costs else 1.0
    return index


def bounded_astar(index:BGTStateIndex, weights:Weights=(0.,0.,0.),
                  max_expansions:int=50_000, tolerance:float=1e-9,
                  use_dominance:bool=True)->SearchResult:
    """Busca best-first com g+h_admissivel e termos WCS PARA ORDENACAO.

    A busca pode ser exata somente se a fila for esgotada/provada por LB;
    o limite de expansoes anula qualquer garantia de optimalidade.
    """
    t0=perf_counter()
    if any(not isfinite(w) for w in weights) or max_expansions<1:
        raise ValueError('Pesos/orcamento invalidos')
    orig=index.origin; start_mask=index.bit[orig]
    lb0=lower_bound(index,start_mask,orig)
    if not isfinite(lb0):
        return SearchResult(None,inf,0,0,1,True,(perf_counter()-t0)*1000,'inviavel_por_limite')
    # prioridade, contador, g, caminho, mascara, ultima_aresta
    heap=[]; seq=0
    heappush(heap,(lb0 + weights[0]*lb0,seq,0.0,(orig,),start_mask,0.0))
    expanded=0;generated=1;deepest=1;best=inf;best_route=None
    # Arestas estrangeiras do BGT convergem para estados (mascara, cidade).
    # Uma chegada fisicamente mais cara ao MESMO estado pode ser descartada,
    # pois nenhuma conclusao futura depende da ordem anterior das visitas.
    state_min_cost={(start_mask,orig):0.0}
    while heap and expanded < max_expansions:
        priority,_,g,path,mask,lastleg=heappop(heap)
        current=path[-1]
        if use_dominance and g > state_min_cost.get((mask,current),inf)+tolerance:
            continue
        h=lower_bound(index,mask,current)
        if not isfinite(h) or g+h>=best-tolerance:
            continue
        expanded += 1
        deepest=max(deepest,len(path))
        for nxt,cost,kind in index.successors(mask,current):
            if kind == 'return':
                if mask != index.full or nxt!=orig:
                    raise ValueError('Transicao BGT retorno invalida')
                total=g+cost
                generated+=1
                if total<best-tolerance:
                    best=total;best_route=path+(orig,)
            else:
                if mask & index.bit[nxt] or nxt == orig:
                    raise ValueError('Transicao de estado BGT invalida')
                m2=mask|index.bit[nxt]
                g2=g+cost
                fvec=state_features(index,m2,nxt,cost)
                if not isfinite(fvec[0]) or g2+fvec[0]>=best-tolerance:
                    continue
                if use_dominance and g2 >= state_min_cost.get((m2,nxt),inf)-tolerance:
                    continue
                if use_dominance:
                    state_min_cost[(m2,nxt)] = g2
                priority=g2+fvec[0]+sum(w*f for w,f in zip(weights,fvec))
                seq+=1;generated+=1
                heappush(heap,(priority,seq,g2,path+(nxt,),m2,cost))
    certified=not bool(heap)
    if best_route is None:
        status='sem_circuito_provado' if certified else 'nenhum_circuito_dentro_do_orcamento'
    else:
        status='otimo_certificado' if certified else 'circuito_encontrado_sem_prova'
    return SearchResult(best_route,best,expanded,generated,deepest,certified,(perf_counter()-t0)*1000,status)


def wcs_update(weights:Weights,mask:tuple[int,...],q:float,
               *,late_initialization=False,late_base=1.)->Weights:
    if not isfinite(q) or q==0:
        raise ValueError('WPN invalido')
    out=list(weights)
    for i in mask:
        if out[i] != 0:
            out[i] *= q
        elif late_initialization:
            out[i]=late_base*q
    return tuple(out)



class WCSUpdateAdapter:
    """Conecta o adaptador ao `_candidate_weights` do WCS-A CORRIGIDO.

    Nao usa `find_optimal_weights`, porque este metodo otimiza uma SOMA LINEAR
    com alvo, ao contrario do objetivo descontinuo TSP. Se NumPy nao existir,
    a atualizacao pura em Python usa a mesma regra e passa testes de paridade.
    A API privada esta fixada a versao incluida no pacote experimental.
    """
    def __init__(self,cfg:AdapterConfig):
        self.cfg=cfg
        self.mode='python'
        self.core=None
        self.np=None
        if cfg.update_backend in ('auto','module'):
            try:
                import numpy as np
                from math_toolkit.binary_search.combinatorial import WeightCombinationSearch
                self.np=np
                self.core=WeightCombinationSearch(
                    weight_mode='A',initial_wpn=1.,
                    allow_negative_wpn=cfg.allow_negative_wpn,
                    late_initialization=cfg.late_initialization,
                    late_initialization_base=cfg.late_initialization_base,
                    parallel=False,use_numba=False,adaptive_sampling=False,index_filtering=False)
                self.mode='module'
            except ImportError:
                if cfg.update_backend=='module':raise

    def initial(self,mask:tuple[int,...])->Weights:
        if self.core is not None:
            combos=self.np.asarray([int(i in mask) for i in range(3)],dtype=bool)
            w=self.core._candidate_weights(self.np.zeros(3),combos,1.,None,initializing=True)
            return tuple(float(x) for x in w)
        return tuple(1. if i in mask else 0. for i in range(3))

    def update(self,weights:Weights,mask:tuple[int,...],q:float)->Weights:
        if q<0 and not self.cfg.allow_negative_wpn:
            raise ValueError('WPN negativo sem permissao')
        if self.core is not None:
            combo=self.np.asarray([int(i in mask) for i in range(3)],dtype=bool)
            w=self.core._candidate_weights(self.np.asarray(weights,dtype=float),combo,q,None)
            return tuple(float(x) for x in w)
        return wcs_update(weights,mask,q,
                          late_initialization=self.cfg.late_initialization,
                          late_base=self.cfg.late_initialization_base)

def masks_for(weights:Weights,late_initialization=False):
    active=tuple(i for i,w in enumerate(weights) if w!=0 or late_initialization)
    return [tuple(active[j] for j,bit in enumerate(bits) if bit)
            for bits in product((0,1),repeat=len(active)) if any(bits)]


def better(candidate:SearchResult,best:SearchResult|None,tol=1e-9):
    if best is None:
        return True
    if candidate.route is not None and best.route is None:
        return True
    if candidate.route is None and best.route is not None:
        return False
    if candidate.route is not None:
        return candidate.physical_cost < best.physical_cost-tol
    # Se ainda nao encontrou um circuito, maximizar profundidade da exploracao
    return candidate.deepest>best.deepest


@dataclass
class AdapterResult:
    route: tuple[str,...] | None
    cost: float
    initial_route:tuple[str,...] | None
    initial_cost:float
    best_weights:Weights
    initial_mask:tuple[int,...]
    cycles:list[dict]
    trace:list[dict]
    probes:int
    total_expansions:int
    total_generated:int
    state_vertices:int
    state_edges:int
    optimal_certified:bool
    runtime_ms:float
    name:str='WCS-A features + busca local'
    update_backend:str='python'
    def as_dict(self):return asdict(self)


def _run_optimizer(index:BGTStateIndex,cfg:AdapterConfig,*,policy:str, seed=901)->AdapterResult:
    start=perf_counter()
    rng=Random(seed)
    updater=WCSUpdateAdapter(cfg)
    total_exp=total_gen=0;probes=0;trace=[];cycles=[]
    best_result=None
    best_weights=(0.,0.,0.)
    initial_mask=()
    initial_result=None

    def probe(w:Weights,cycle:int,mask:tuple[int,...],q:float)->SearchResult:
        nonlocal probes,total_exp,total_gen
        r=bounded_astar(index,w,cfg.max_expansions_per_probe,cfg.tolerance,
                        use_dominance=cfg.use_state_dominance)
        probes+=1;total_exp+=r.expanded;total_gen+=r.generated
        trace.append({'cycle':cycle,'mask':''.join('1' if i in mask else '0' for i in range(3)),
                      'wpn':q,'weights':list(w),'cost':r.physical_cost if isfinite(r.physical_cost) else None,
                      'route':list(r.route) if r.route else None,'expanded':r.expanded,
                      'generated':r.generated,'deepest':r.deepest,'certified':r.optimal_certified})
        return r

    # PRIMEIRA ITERACAO: W = [0,0,0]; verdade binaria: 7 linhas (nao 000).
    init_candidates=[]
    for bits in product((0,1),repeat=3):
        if not any(bits):continue
        mask=tuple(i for i,b in enumerate(bits) if b)
        w=updater.initial(mask)
        r=probe(w,1,mask,1.)
        init_candidates.append((mask,w,r))
        if better(r,best_result,cfg.tolerance):
            best_result,best_weights,initial_mask=r,w,mask
    # Baseline aleatorio parte do MESMO vencedor inicial: isola a regra de refinamento.
    if not initial_mask:
        raise AssertionError('Nenhuma mascara inicial')
    initial_result=best_result
    cycles.append({'cycle':1,'wpn':1.,'mask':list(initial_mask),
                   'accepted':True,'cost':None if initial_result.route is None else initial_result.physical_cost,
                   'weights':list(best_weights),'probes':7})
    for cycle in range(2,cfg.max_cycles+2):
        masks=masks_for(best_weights,cfg.late_initialization)
        q_list=list(cfg.wpn_factors)
        if cfg.allow_negative_wpn:
            q_list += [-1.,-0.5,-2.]
        # Exploracao geometrica: valores escolhidos sem assumir monotonicidade do custo.
        if cycle > 2:
            q_list += [sqrt(q) for q in cfg.wpn_factors if q>0]
        if policy=='random':
            proposals=[(rng.choice(masks),rng.choice(q_list)) for _ in range(len(masks)*len(q_list))]
        else:
            proposals=[(mask,q) for mask in masks for q in q_list]
        incumbent_r=best_result;incumbent_w=best_weights
        win=None
        evaluated=0
        for mask,q in proposals:
            if probes>=cfg.max_candidate_probes:break
            cand_w=updater.update(incumbent_w,mask,q)
            r=probe(cand_w,cycle,mask,q);evaluated+=1
            if better(r,incumbent_r,cfg.tolerance):
                if policy=='random':
                    # politica aleatoria avalia as propostas mas nao seleciona a melhor delas:
                    # considera a primeira melhoria, mesmo que as proximas sejam melhores.
                    if win is None:win=(mask,q,cand_w,r)
                elif win is None or better(r,win[3],cfg.tolerance):
                    win=(mask,q,cand_w,r)
        if win is not None:
            mask,q,best_weights,best_result=win
            cycles.append({'cycle':cycle,'wpn':q,'mask':list(mask),'accepted':True,
                           'cost':None if best_result.route is None else best_result.physical_cost,
                           'weights':list(best_weights),'probes':evaluated})
        else:
            cycles.append({'cycle':cycle,'wpn':None,'mask':[],'accepted':False,
                           'cost':None if best_result.route is None else best_result.physical_cost,
                           'weights':list(best_weights),'probes':evaluated})
        if probes>=cfg.max_candidate_probes:break
    return AdapterResult(best_result.route,best_result.physical_cost,
                         initial_result.route,initial_result.physical_cost,
                         best_weights,initial_mask,cycles,trace,probes,total_exp,total_gen,
                         index.state_vertices,index.state_edges,
                         best_result.optimal_certified,(perf_counter()-start)*1000,
                         'WCS-A feature weights' if policy=='wcs' else 'Random weight updates',
                         updater.mode)


def solve(index:BGTStateIndex,cfg:AdapterConfig=AdapterConfig(),policy='wcs')->AdapterResult:
    if policy not in ('wcs','random'):
        raise ValueError('policy invalida')
    if len(index.cities)>cfg.max_cities or index.origin!=cfg.origin:
        raise ValueError('Indices e configuracao nao coincidem')
    return _run_optimizer(index,cfg,policy=policy,seed=cfg.random_seed)


def compare_methods(index:BGTStateIndex,cfg:AdapterConfig)->dict:
    wcs=solve(index,cfg,'wcs')
    random=solve(index,cfg,'random')
    astar_local=bounded_astar(index,(0,0,0),cfg.max_expansions_per_probe,
                               use_dominance=cfg.use_state_dominance)
    astar_total=bounded_astar(index,(0,0,0),max(1,wcs.total_expansions),
                               use_dominance=cfg.use_state_dominance)
    beam=beam_tour(index.decoded_roads,cfg.origin,{(u,v):1. for u in index.decoded_roads for v in index.decoded_roads[u]},
                   beam_width=2,max_expansions=max(1,wcs.total_expansions))
    return {'wcs':wcs,'random':random,'astar_local':astar_local,
            'astar_total_budget':astar_total,'beam':beam,
            'oracle':exact_reference(index.decoded_roads,cfg.origin,max_cities=min(8,cfg.max_cities))}
