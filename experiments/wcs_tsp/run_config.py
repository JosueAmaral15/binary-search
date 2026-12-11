"""Executa uma instância usando config.example.json; gera histórico completo."""
import argparse,json
from pathlib import Path
from progressive_tsp import ProgressiveTSPConfig,prepare_index,run_progressive
from benchmark import generate_case

p=argparse.ArgumentParser()
p.add_argument('config',nargs='?',default='config.example.json')
p.add_argument('--out',default='results/example_from_config.json')
a=p.parse_args()
config=json.loads(Path(a.config).read_text(encoding='utf-8'))
g=config['graph'];cfg=ProgressiveTSPConfig(**config['wcs'])
index=prepare_index(generate_case(g['cities'],g['seed'],g['sparse']),cfg.origin,cfg.max_cities)
r=run_progressive(index,cfg)
out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
out.write_text(json.dumps({'config':config,'result':r},indent=2,ensure_ascii=False),encoding='utf-8')
print('Arquivo gerado:',out,'rota:',r['route'],'custo:',r['cost'])
