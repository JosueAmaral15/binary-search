"""Grafo BGT de ESTADOS de busca, para observar convergências.

Demonstra a segunda camada proposta: (visitados, cidade_atual), com
chaves primárias/estrangeiras geradas pelo BGT2. Apenas grafos pequenos.
Não substitui um resolvedor exato de TSP.
"""
from __future__ import annotations
from collections import deque
from math import isfinite
from .bgt2 import Graph


def build_state_dag(adj: dict, origin, *, max_cities=8) -> Graph:
    nodes=list(dict.fromkeys([*adj,*(v for ns in adj.values() for v in ns)]))
    if origin not in nodes: raise ValueError('origem inválida')
    n=len(nodes)
    if n>max_cities:raise ValueError('limite de estados atingido')
    bit={node:1<<i for i,node in enumerate(nodes)}
    full=(1<<n)-1
    def sid(mask, cur):
        return f's:{mask}:{nodes.index(cur)}'
    root=(bit[origin],origin)
    g=Graph(scope='tsp_search_states')
    g.add_vertex(sid(*root),{'type':'state','mask':root[0],'current':str(origin)})
    g.root=sid(*root)
    done={root}; q=deque([root]); count=0; final='tour_complete'
    while q:
        mask,city=q.popleft()
        if mask==full:
            closing=adj.get(city,{}).get(origin,float('inf'))
            if isfinite(closing):
                if final not in g.vertices:
                    g.add_vertex(final,{'type':'terminal','mask':full,'current':str(origin)})
                g.add_edge(f't:{count}',sid(mask,city),final,kind='return',data={'cost':closing})
                count+=1
            continue
        for neighbour,cost in adj.get(city,{}).items():
            if neighbour==origin or mask & bit[neighbour]:continue
            if not isfinite(cost) or cost<0:raise ValueError('peso inválido')
            child=(mask|bit[neighbour],neighbour)
            if child not in done:
                g.add_vertex(sid(*child),{'type':'state','mask':child[0],'current':str(neighbour)})
                done.add(child);q.append(child)
            g.add_edge(f't:{count}',sid(mask,city),sid(*child),kind='advance',data={'cost':cost})
            count+=1
    return g
