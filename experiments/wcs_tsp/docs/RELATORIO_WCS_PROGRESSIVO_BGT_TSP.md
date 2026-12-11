# Relatório de investigação: WCS-A progressivo + BGT + TSP

**Data da reprodução:** 10 de dezembro de 2026.
**Contexto:** pesquisa de Josué Amaral sobre Weight Combination Search (WCS-A) e Binary Graph Tree (BGT).
**Status:** protótipo exploratório, não demonstra superioridade ou optimalidade geral.

## 1. Objetivo e distinção arquitetural

Esta etapa integra o **núcleo de atualização multiplicativa do módulo WCS-A corrigido em 06/11/2026** a uma função de ordenação de estados de busca do TSP, mantendo o grafo de cidades e estados codificado/decodificado em BGT. O novo `progressive_tsp.py` substitui **a política de propostas de WPN do adaptador anterior**, sem alterar as distâncias físicas das estradas. O módulo `math_toolkit/.../combinatorial.py` do pacote é a versão progressiva anterior, copiada sem alterar suas funções matemáticas.

É importante notar que **o controlador escalar `find_optimal_weights()` não é diretamente utilizado para otimizar o TSP**: ele resolve aproximação a um alvo de uma soma linear. O TSP produz um custo não linear e descontínuo em função dos pesos. O adaptador novo utiliza a mesma função `_candidate_weights()` (ou alternativa pura com a mesma regra) e implementa uma política de sondagem geométrica apropriada a um objetivo combinatório. **Isso não constitui uma nova prova de correção do controlador escalar.**

A avaliação de cada estado usa $F_w(s)=g(s)+h(s)+w_1h(s)+w_2c_{última}(s)+w_3r(s)$, com `g` como custo físico acumulado, `h` um limite inferior admissível de custo restante, `c_última` o último custo de aresta e `r` uma medida de escassez de opções. O limite `g+h` permanece separado para a poda segura. Os termos com pesos WCS servem para **ordenação** da fronteira; sua presença pode impedir as garantias de ordem de expansão do A* tradicional. Certificação de ótimo só é informada quando uma sondagem encerra sua exploração sem limitar a fronteira.

## 2. Invariantes implementados

1. A primeira linha de toda execução é a máscara `000`, `W=[0,0,0]` e `WPN=1`.
2. A primeira **tabela-verdade completa** contém as oito máscaras `000..111`, nessa ordem.
3. A primeira combinação vencedora inicializa pesos como `0` ou `1`.
4. Nos ciclos seguintes, bit `0` preserva peso; bit `1` multiplica peso anterior por WPN.
5. Pesos `0` continuam `0` por padrão; `late_initialization=true` é opcional.
6. Para positivos, fatores explorados são **2, 4, 8, depois 1/2, 1/4, 1/8** por padrão. Cada fator corresponde a uma tabela-verdade, sem salto algébrico.
7. Fatores negativos e refinamento por pontos médios logarítmicos são experimentais, desativados por padrão.
8. Um refinamento é **aceito** apenas quando encontra circuito de custo físico estritamente inferior, ou, antes de haver circuito, alcança uma profundidade de busca maior. Um empate de custo não conta como melhoria WPN.
9. O desempate inicial favorece a máscara com menos pesos ativos (`prefer_zero`). Uma alternativa experimental (`prefer_active`) permite estudar maior capacidade de refinamento sem mudar a primeira linha.
10. A solução retornada é verificada contra as arestas **decodificadas do BGT**, e o custo físico é recalculado independentemente.

### Observação sobre busca binária

Em uma soma linear para máscara fixa, `R(q)` é afim e permite bisseção de uma raiz. O custo de uma rota devolvida por busca limitada pode saltar discretamente quando `q` muda. **Não há monotonicidade global comprovada**, logo esta versão não usa bisseção com alegação de ótimo. A opção `midpoint_steps` testa fatores geométricos intermediários como sondagens, sem garantia de convergência.

## 3. Método experimental

- Gerador determinístico: sementes `20261210 + 10000*n + 1000*is_sparse + case_index`.
- 64 grafos dirigidos: 8 completos e 8 esparsos para cada tamanho **5, 6, 7 e 8**.
- Cada esparso inclui explicitamente pelo menos um circuito Hamiltoniano; mais 17% das demais arestas dirigidas são sorteadas.
- Custos físicos inteiros pseudoaleatórios de 1 a 80, armazenados como `float`.
- Em cada sondagem, máximo de 13 expansões; máximo global de 70 sondagens WCS.
- Referências comparadas: **A* com 13 expansões** e **A* com igual total de expansões consumidas pela versão WCS**.
- Controle adicional: mesma agenda geométrica de fatores, mas ordem embaralhada e semente fixa (`random_q`).
- Referência exata: permutação exaustiva, utilizada **depois** de cada busca somente para aferir o ótimo.
- Mesma representação BGT das cidades/estados para todos os algoritmos em cada instância.
- Medidas: circuitos, ótimos, erro médio relativo nos casos resolvidos, expansões, sondagens, tempo das buscas, custo da preparação BGT.

**Limites:** quantidade pequena de grafos, casos sintéticos, custo de tempo influenciado pelo ambiente Python, orçamentos de expansão não equivalem exatamente a tempos ou leituras de memória, não há separação treino/teste porque não há política aprendida global neste experimento.

## 4. Resultados reproduzidos

| Política | Circuitos encontrados | Ótimos | Erro médio relativo entre circuitos encontrados |
|---|---:|---:|---:|
| WCS-A progressivo, desempate **padrão** `prefer_zero` | 57/64 | 56/64 | 0,2433% |
| WCS-A progressivo, desempate opcional `prefer_active` | 64/64 | 58/64 | 1,6513% |
| A* somente com 13 expansões | 45/64 | 45/64 | 0% |
| A* com total de expansões do WCS padrão | 64/64 | 64/64 | 0% |

Na configuração padrão, apenas **3/64 instâncias** tiveram melhoria da solução inicial com os refinamentos geométricos. A agenda embaralhada retornou os mesmos custos finais para esta amostra, portanto **não demonstramos vantagem da ordem progressiva em qualidade final neste orçamento** (ela permanece necessária para respeitar as regras de operação WCS-A).

A opção `prefer_active` causou mais sondagens e mais melhorias iniciais, mas não superou o A* com orçamento agregado. Um teste adicional com pontos médios logarítmicos e `prefer_active` encontrou **64/64 circuitos, 59/64 ótimos**, com tempo de busca maior. Trata-se de uma ablação pequena, não de superioridade estatística.

A versão anterior do adaptador (grade fixa de fatores, sem `000` na primeira tabela) encontrou **57 circuitos, 55 ótimos**, com **média de 188,69 expansões**; a nova progressiva padrão encontrou 57 circuitos e 56 ótimos com **média de 97,02 expansões**. **Não concluir que ela é duas vezes mais eficiente:** as políticas, máscaras, condições de desempate e orçamentos reais são diferentes. A comparação está incluída apenas como referência histórica.

### Overhead BGT (média dos 64 grafos)

- Preparação do BGT de estados, codificação/decodificação e indexação: **28,14 ms** por instância (incluindo overhead Python nesta medição).
- Vértices de estados BGT: **103,9 em média**; nas instâncias de 8 cidades, **239,7 em média**.
- A* puro com 13 expansões: cerca de **0,27 ms** por instância, sem o custo da preparação BGT que ambos os métodos compartilham.
- Na configuração padrão, busca WCS: cerca de **3,21 ms** por instância, também sem os ~28 ms da preparação BGT.

O custo de construir o grafo de estados chega a dominar a busca em instâncias pequenas. É necessário comparar construção sob demanda com pré-computação, um controle de adjacência equivalente e instâncias maiores antes de defender eficiência prática do BGT para TSP.

## 5. Exemplo auditável em 7 cidades

Instância `n7_full_5`, semente `20261210 + 70000 + 5`:

- Primeira linha testada: `000`, pesos `[0,0,0]`, WPN 1; esta sondagem não encontrou rota em 13 expansões.
- Melhor linha da primeira tabela: `110`, pesos `[1,1,0]`, custo 199.
- Ciclo com `q=2`: nenhum refinamento foi aceito; o vetor permanece `[1,1,0]`.
- Ciclo seguinte `q=4`: máscara `010` venceu, resultando em pesos `[1,4,0]` e rota física de custo **172**.
- Depois foram sondados `q=8`, `0,5`, `0,25` e `0,125`, todos sem nova melhoria.
- Rota encontrada: `A → F → D → E → B → G → C → A`, custo **172**.
- A* puro com 13 expansões não encontrou circuito; com orçamento de 338 expansões encontrou o ótimo 172 em **20 expansões**.

Isso mostra o funcionamento da progressão WPN, mas também mostra que usar várias buscas limitadas pode ser mais caro do que uma busca A* ininterrupta.

## 6. Testes e integridade

- **68 testes** do núcleo WCS-A progressivo de 06/11 (cópia integral da suíte).
- **12 testes** adicionais do adaptador desta etapa.
- Paridade Python/NumPy do núcleo de multiplicação validada em casos de regressão.
- Sem alteração do arquivo original de algoritmo do WCS-A progressivo; o novo adaptador altera apenas sua aplicação ao TSP.
- Dois grafos BGT utilizados efetivamente; arestas e custos físicos reconstruídos de `Graph.dumps()` e `Graph.loads()`.

Execução:

```bash
python -m unittest discover -s tests_wpn -v
python -m unittest discover -s tests -v
python demo.py
python benchmark.py --per-group 8 --budget 13 --max-probes 70 --outdir results
python benchmark.py --per-group 8 --budget 13 --max-probes 70 --tie-break prefer_active --outdir results/ablation_active
python legacy_comparison.py
python run_config.py config.example.json
```

`numpy` é opcional para o adaptador; necessário para executar os 68 testes do WCS-A e habilitar `update_backend=module`.

## 7. Recomendações prioritárias

1. **Testar a aceitação de pesos como política aprendida**, usando treino separado de teste e orçamentos de expansões idênticos. Os resultados atuais já mostram que aprender uma melhor ordem de expansão será difícil quando A* tem um limite inferior forte.
2. **Evitar o bloqueio prematuro de todas as características** quando a máscara inicial é `000` e a função objetivo do adaptador pode ser melhorada. Manter `prefer_zero` como referência, e comparar `prefer_active` como opção de pesquisa. Não ativar zeros tardiamente por padrão.
3. **Considerar controlar expansão seletiva em vez da prioridade apenas** (por exemplo, propostas de subproblemas, limites admissíveis, restarts ou alocação de orçamento de estados), preservando a avaliação física da rota.
4. **Separar o custo do BGT do custo da busca**, e medir memória máxima com grafos de tamanho maior e decodificação incremental.
5. **Somente após controlar os efeitos anteriores**, testar Fourier sobre permutações ou máscaras, com ablação de características e sem informação do conjunto de teste durante treinamento.

**Conclusão:** a lógica progressiva do WPN está reproduzida no adaptador e foi auditada. A eficiência do WCS-A como otimizador TSP continua hipótese; o A* com orçamento total equivalente foi superior nesta bateria. O experimento está pronto para replicação e refinamento.
