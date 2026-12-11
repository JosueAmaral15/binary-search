"""Tabela-verdade com restrições Hamiltonianas, independente do WPN.

Para grafos pequenos apenas: enumera 2**E máscaras de arestas dirigidas
para verificar grau de entrada/saída e conectividade do circuito.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import inf
from .experiment import validate_adj,road_keys


@dataclass(frozen=True)
class HamiltonianTruthTable:
    num_edges: int
    combinations: int
    feasible: int
    best_cost: float
    best_route: tuple[str,...]|None
    feasible_rows: tuple[dict,...]


def check_tour_mask(adj, edges, mask:int, origin:str):
    """Retorna rota e custo ou None; máscaras usam bits de arestas, não pesos WPN."""
    cities=set(adj)
    n=len(cities)
    if mask < 0 or mask >= (1<<len(edges)) or mask.bit_count()!=n:
        return None
    incoming={v:0 for v in cities}
    outgoing={v:None for v in cities}
    total=0.
    for i,(u,v) in enumerate(edges):
        if mask>>i&1:
            incoming[v]+=1
            if outgoing[u] is not None:return None
            outgoing[u]=v;total+=adj[u][v]
    if any(incoming[u]!=1 or outgoing[u] is None for u in cities):return None
    route=[origin];seen={origin}
    cur=origin
    for step in range(n):
        cur=outgoing[cur]
        route.append(cur)
        if step<n-1:
            if cur in seen:return None
            seen.add(cur)
    if cur!=origin or len(seen)!=n:return None
    return tuple(route),total


def constrained_truth_table(adj,origin='A',max_edges=15)->HamiltonianTruthTable:
    data=validate_adj(adj,origin,max_cities=8)
    edges=road_keys(data)
    if len(edges)>max_edges:
        raise ValueError('2**E excederia o limite experimental de máscaras')
    feasible=[]
    for mask in range(1<<len(edges)):
        checked=check_tour_mask(data,edges,mask,origin)
        if checked is not None:
            route,cost=checked
            feasible.append({'mask':mask,'bitstring':format(mask,f'0{len(edges)}b'),
                             'route':route,'physical_cost':cost})
    best=min(feasible,key=lambda row:(row['physical_cost'],row['route'])) if feasible else None
    return HamiltonianTruthTable(len(edges),1<<len(edges),len(feasible),
            inf if best is None else best['physical_cost'],
            None if best is None else best['route'],tuple(feasible))
