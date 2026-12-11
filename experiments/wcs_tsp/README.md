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

## Shared-frontier online WCS-A extension (2026-12-11)

The new `online_wcs.py` adds a **persistent search frontier**: WCS changes
expansion priorities without re-exploring the starting state for every mask.
The `000`/WPN=1 initial probe and multiplicative weight locks are preserved,
but the *online mask table is path-dependent* and is **not** an independent
truth-table evaluation of the original scalar WCS optimizer. The physical cost
of every candidate tour and the admissible `g+h` proof remain unchanged.

Run locally (no GitHub Actions or Pages):

```bash
PYTHONPATH=.:experiments/wcs_tsp python -m pytest -q experiments/wcs_tsp/tests/test_online_wcs.py
PYTHONPATH=.:experiments/wcs_tsp python experiments/wcs_tsp/benchmark_online.py \
    --per-group 8 --seed-bases 20261211 20361211 --budgets 20 40 80 --slice 2
```

`prepare_online_index(graph)` defaults to BGT2 road encoding with **lazy**
state expansion; `precompute_state_dag=True` retains the fully serialized BGT
state graph for controlled comparisons. On the research graph set, the two
modes had identical search outcomes but the lazy mode reduced build time.

- [Investigation design and proofs](../../docs/research/WCS_TSP_SHARED_FRONTIER_METHOD_2026_12_11.md)
- [Experimental results and counterexamples](../../docs/research/WCS_TSP_SHARED_FRONTIER_RESULTS_2026_12_11.md)
- [Research decision log](../../docs/research/WCS_TSP_RESEARCH_LOG.md)
- [Raw paired benchmark table](results/online_20261211/online_comparison.csv)
- [Machine-readable summary](results/online_20261211/online_summary.json)
