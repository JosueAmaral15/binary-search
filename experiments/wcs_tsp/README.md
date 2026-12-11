# BGT2 + WCS-A progressive + TSP — reproducible research

This experiment (2026-12-10) uses the repository's **single**
`math_toolkit.binary_search.combinatorial.WeightCombinationSearch` implementation.
Do **not** copy a second package into this directory. BGT2 and routing code here
remain research prototypes, not a stable public API.

## Primary objective A

1. Find a feasible Hamiltonian tour.
2. Minimize its **unmodified physical road cost**.
3. Minimize expansions only as a tie-breaker on equal physical cost.

Run from the repository root:

```bash
python -m pip install -e .
PYTHONPATH=.:experiments/wcs_tsp python -m pytest -q experiments/wcs_tsp/tests
cd experiments/wcs_tsp
PYTHONPATH=../.. python demo.py
PYTHONPATH=../.. python compare_objectives.py
```

The first WCS truth-table probe is always the zero mask with WPN=1.
Growth/decay probes follow geometric order. The optional midpoint phase does
not imply valid monotonic bisection of tour costs.

**Limits:** Intended for tiny graphs (5–8 cities in the reported experiments);
search budgets can prevent completion or optimality. Compare equal *aggregate*
expansions, not per-probe budgets. The included BGT2 graph encodes topology;
it does not guarantee improved asymptotic search complexity.

Reports: [priority A](docs/RELATORIO_PRIORIDADE_A.md) and
[progressive experiment](docs/RELATORIO_WCS_PROGRESSIVO_BGT_TSP.md).
