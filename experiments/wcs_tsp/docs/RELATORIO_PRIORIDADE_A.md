# Investigação WCS-A + BGT + TSP — prioridade A

**Data:** 10 de dezembro de 2026
**Prioridade definida pelo pesquisador:** (1) circuito Hamiltoniano válido; (2) menor custo físico; (3) menor esforço computacional.

## 1. Regras preservadas

- Primeira linha da tabela-verdade: `000`, com pesos `[0,0,0]` e WPN `1`.
- Primeira tabela-verdade: todas as oito máscaras de três bits.
- Refinamento multiplicativo WCS-A: se o bit é zero, o peso anterior é preservado; se é um, o peso anterior é multiplicado pelo WPN.
- Zero permanece bloqueado por padrão; reativação tardia e WPN negativo permanecem opções explícitas, desativadas por padrão.
- Agenda geométrica: `2,4,8,0.5,0.25,0.125` por padrão; pontos intermediários são experimentais, não garantem bisseção válida sobre o custo discreto do TSP.
- As distâncias das arestas não são alteradas. Grafo de cidades e grafo de estados são reconstruídos pelo núcleo BGT disponível no projeto.

## 2. Política lexicográfica

Entre sondagens, o adaptador classifica os candidatos pelo par válido/ausente, depois pela distância física calculada **de uma rota válida**, depois pelas expansões e estados gerados da sondagem; só depois usa a preferência de máscara para desempate. Não usa o custo ótimo verdadeiro durante a busca.

Em caso de empate no custo físico, uma atualização multiplicativa pode ser aceita se a sondagem expandiu menos estados. Nenhuma rota de custo maior substitui uma rota de custo menor **dentro da mesma execução do otimizador**. A ausência de circuito dentro de um orçamento NÃO prova inviabilidade do grafo; nesse caso, maior profundidade alcançada é apenas um critério heurístico provisório.

**Limitação:** comparar o esforço de uma sondagem não minimiza o custo agregado de treinar o WCS ao longo de várias sondagens. Por isso, as expansões totais e a quantidade de sondagens são reportadas separadamente.

A política histórica (`strict_cost`) continua disponível para comparação; sua ordem anterior favorecia a máscara zero antes do esforço de busca.

## 3. Experimento pareado e reproduzível

128 grafos dirigidos determinísticos (5–8 cidades, metade completa e metade esparsa), divididos em duas baterias independentes de 64. Todos foram construídos contendo ao menos um circuito Hamiltoniano. A busca usa orçamento de até 13 expansões por sondagem e 70 sondagens por instância. As duas políticas recebem exatamente o mesmo grafo e parâmetros, alterando-se apenas `quality_policy`.

As rotas ótimas foram calculadas por força bruta **após** as buscas, somente para avaliação.

| Bateria (64 grafos) | Política histórica: rotas / ótimos | Prioridade A: rotas / ótimos | Expansões médias antigas / novas |
|---|---:|---:|---:|
| Semente 20261210 | 57 / 56 | 62 / 56 | 97,02 / 119,59 |
| Semente 7721 | 59 / 53 | 63 / 51 | 103,86 / 132,83 |
| **Total (128)** | **116 / 109** | **125 / 107** | **100,44 / 126,21** |

Outros indicadores agregados: máscara inicial `000` em 98/128 na política histórica e 73/128 na nova; desvio percentual médio entre rotas encontradas e ótimo (sem penalizar ausência de rota): 0,929% anterior, 2,162% nova.

### Interpretação

A prioridade lexicográfica está implementada corretamente **como regra de comparação local**, mas a melhora na cobertura vem acompanhada de maior custo agregado e, nestas duas baterias, menor número de circuitos ótimos. Não se deve interpretar a mudança como aprimoramento estabelecido do algoritmo para minimização de custo.

A preferência secundária por menos expansões pode alterar a inicialização da máscara e, por causa do bloqueio permanente dos zeros, restringir quais parâmetros o WCS poderá otimizar no restante da execução. Este é um fenômeno estrutural a estudar, não uma falha do avaliador lexicográfico.

## 4. Testes

- `python -m unittest discover -s tests -v`: **18 aprovados** (12 anteriores e 6 novos).
- `python -m unittest discover -s tests_wpn -v`: **68 aprovados** (núcleo WPN progressivo).
- Testes novos verificam prioridade de viabilidade, custo menor acima do esforço, esforço secundário no empate, estado inicial `000`, opção de compatibilidade e bloqueio de retrocesso em custo dentro de uma execução.

## 5. Próximas hipóteses e critérios de aceitação

1. **Reinicialização multi-início, sem alterar o padrão do WCS-A**: comparar várias primeiras tabelas independentes, sem reativar zeros dentro de uma execução, sob orçamento TOTAL fixo.
2. **Expansão com preservação de viabilidade**: estimar quais caminhos podem completar o circuito; separar o custo desse pré-processamento do custo WCS.
3. **A* garantido como via de referência**: comparar um A* com limite inferior admissível, sem que os pesos WCS alterem a definição de custo físico nem a prova de otimalidade.
4. **Orçamento total pareado**: igualar tempo de CPU e expansões totais, não apenas a quantidade de sondagens.
5. **Fourier experimental**: só acrescentar características espectrais em uma ablação separada depois que o adaptador de custo estiver estabilizado.

### Recomendação

Conservar `quality_policy='cost_then_effort'` como **configuração experimental da prioridade A**, preservando `strict_cost` para controle. Não publicá-la como uma melhoria de otimização enquanto houver queda na taxa de ótimos nos experimentos independentes.

## 6. Reprodução

```bash
python -m unittest discover -s tests -v
python -m unittest discover -s tests_wpn -v
python compare_objectives.py --seed-base 20261210 --output results/priority_a
python compare_objectives.py --seed-base 7721 --output results/priority_a_holdout
```

Python >= 3.10. Os testes do núcleo WPN usam NumPy. Arquivos `paired.csv`, `summary.json` e `changed_cases.json` foram incluídos nas duas pastas de resultados.
