"""Demonstração didática, com a primeira linha 000 e progressão cronológica."""
from benchmark import generate_case
from progressive_tsp import ProgressiveTSPConfig,prepare_index,run_progressive

seed=20261210+7*10000+5
idx=prepare_index(generate_case(7,seed,False))
cfg=ProgressiveTSPConfig(max_expansions_per_probe=13,
        max_candidate_probes=70,update_backend='python')
r=run_progressive(idx,cfg)
print('Grafo: 7 cidades, BGT estados:',idx.state_vertices,'vertices,',idx.state_edges,'arestas')
print('Primeira linha da PRIMEIRA tabela-verdade:',r['trace'][0])
print('CICLO | FASE | WPN | ACEITO | MASCARA | CUSTO | PESOS')
for row in r['cycles']:
    print(row['cycle'],'|',row['phase'],'|',row['q'],'|',row['accepted'],
          '|',row['mask'],'|',row['cost'],'|',row['weights'])
print('Rota:',r['route'],'Custo:',r['cost'],'Expansoes:',r['expansions'])
