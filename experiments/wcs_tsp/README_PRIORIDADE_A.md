# WCS-A / BGT / TSP — Prioridade A

Versão experimental derivada do laboratório de 10/12/2026. Escolha do pesquisador: **circuito válido → menor custo físico → esforço computacional**, nesta ordem.

## Novidades

- `objective_policy.py`: comparação lexicográfica reproduzível, sem consultar o ótimo conhecido.
- `ProgressiveTSPConfig.quality_policy`: `cost_then_effort` (novo experimento) ou `strict_cost` (histórico).
- `compare_objectives.py`: comparação pareada entre as políticas, incluindo dois conjuntos independentes de 64 grafos.
- Testes dedicados à prioridade A.
- `docs/RELATORIO_PRIORIDADE_A.md`: dados, limitações e roteiro da investigação.

## Começar

```bash
python -m unittest discover -s tests -v
python compare_objectives.py
```

Não modifica o núcleo WPN, não altera distâncias reais, mantém bloqueio de zeros e WPN inicial 1, e não substitui A* por uma solução supostamente mais ótima. Use os resultados como pesquisa exploratória.
