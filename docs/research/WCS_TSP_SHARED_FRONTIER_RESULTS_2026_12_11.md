# WCS-A/TSP shared-frontier experiment — measured results

**Run date:** 2026-12-11
**Status:** reproducible exploratory results, not a claim of optimality advantage
**Research decision:** valid Hamiltonian circuit → minimal physical cost → compute effort (priority A).

## Experimental setup

We used **128 unique directed graphs**: 5, 6, 7, or 8 cities; 8 complete and 8 sparse instances per city count **in each of two separate seed cohorts** (`20261211`, `20361211`). The sparse generator seeds at least one Hamiltonian circuit and adds each other permitted directed edge with probability 0.17. Road costs are integers 1–80. The seeds are deterministic and disjoint; there are 16 complete and 16 sparse cases per city count across both cohorts.

For each graph, we ran online WCS-A, a neutral A* baseline using the **same single-frontier implementation**, another A* restricted to online WCS's **actual** expansion count, and a shuffled-mask WCS ablation. All were run at total expansion caps of **20, 40 and 80** with WCS slices of 2 expansions per mask. Total: 384 `(graph, cap)` pairs, with results from all compared policies. An exhaustive reference enumerator computed the real optimum **only after** searches finished.

Both methods used the same BGT-decoded physical roads and the same admissible `g+h` pruning. Build time was measured separately from search time. No GitHub Actions or Pages were required or executed for this research.

## Primary results (128 graphs per expansion cap)

| Total expansion cap | Online WCS tours found | Online WCS exact optima | Neutral A* tours found | Neutral A* exact optima | WCS mean gap among found | A* mean gap among found |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **20** | **122/128** | **118/128** | 110/128 | 110/128 | 0.3508% | 0% |
| **40** | **126/128** | **125/128** | 124/128 | 124/128 | 0.1246% | 0% |
| **80** | 128/128 | 127/128 | **128/128** | **128/128** | 0.0355% | 0% |

**Interpretation:** Under tight expansion caps, shared-frontier WCS more often encountered a **valid** circuit. This is relevant to priority A, but it does not mean those circuits had the minimum cost. With a generous 80-expansion cap, A* found all the exact optima, while online WCS retained one suboptimal route. The improvement is therefore a finite-budget feasibility/coverage trade-off, **not a universal win**.

### Paired comparison on exactly the same graphs

| Cap | WCS strictly better cost or only solution | A* strictly better cost or only solution | Equal outcome |
| ---: | ---: | ---: | ---: |
| 20 | 13 | 3 | 112 |
| 40 | 2 | 1 | 125 |
| 80 | 0 | 1 | 127 |

A* restricted to **the number of states WCS actually expanded in each graph** found 106, 116 and 118 tours at the respective budgets. This second control reinforces that the two strategies sometimes prioritize promising completions differently, but it does not equalize elapsed time or the number of priority recalculations.

### Mask-order ablation

| Cap | Shuffled-mask WCS tours found | Shuffled-mask WCS exact optima | Ordered-mask WCS exact optima |
| ---: | ---: | ---: | ---: |
| 20 | 121/128 | 116/128 | **118/128** |
| 40 | **128/128** | **126/128** | 125/128 |
| 80 | 128/128 | **128/128** | 127/128 |

The shuffled run still evaluates `000` first and retains geometric WPN order, but permutes the other mask probes. **It can outperform the ordered policy**. That sensitivity is evidence against attributing measured gains solely to the specific WCS geometric factor progression; an online shared frontier is path-dependent. These results do not isolate a unique benefit of the WPN rules.

### Search effort and CPU time

| Cap | WCS average expansions | A* average expansions | WCS average search time | A* average search time |
| ---: | ---: | ---: | ---: | ---: |
| 20 | 10.87 | **10.42** | 0.47 ms | **0.24 ms** |
| 40 | 12.59 | **11.61** | 0.43 ms | **0.26 ms** |
| 80 | 13.48 | **12.13** | 0.45 ms | **0.28 ms** |

WCS also evaluated approximately **85, 103 and 109 queue priorities per case**, compared with **28, 31 and 32** for neutral A* across the same caps. Search times are short and machine-dependent: do not use these values as precise speedup ratios. They do show that shared-frontier WCS incurs meaningful reprioritization overhead even though the *state-expansion cap* is equal.

## BGT state-construction ablation (128 paired graphs)

The original BGT index materialized a state DAG before search. The new **lazy-state** option still round-trips the road topology and costs through BGT2 serialization but derives successor states on demand.

| Representation | Mean BGT index construction time | Number of prebuilt BGT state vertices |
| --- | ---: | --- |
| Full BGT2 state DAG | **22.66 ms** | nonzero (mean **104.22** across cases) |
| BGT2 roads + lazy states | **1.19 ms** | 0 |

For all **384** `(graph, cap)` comparisons, the two representations returned **identical** WCS/A* physical costs, expansion counts and certification flags, including the same initial WCS winning masks. These measured differences motivate lazy state construction for larger future experiments. They do not imply that the algorithms no longer use BGT: the source road graph is still serialized to and decoded from BGT2, with exact road-cost preservation checked.

## Counterexamples and study limits

- The graph `20261211_n8_full_2` at cap **80** is a concrete WCS counterexample: WCS returns physical cost **161**, whereas A* and the exact oracle return **154**. Thus the WCS policy can defer a cheaper completion past the allotted budget.
- At cap **40**, `20261211_n7_full_4` gives WCS cost **199** versus A* and the exact oracle **172**. Even when both find circuits, WCS may prefer a worse one.
- In the tight cap-20 experiment, some WCS routes are suboptimal, whereas all A* routes *that were found* were optimal. This reflects their differing expansion order, not a general optimality guarantee for budgeted A*.
- The initial WCS winner was **not** `000` in these benchmark runs. That does **not** eliminate the known absorbing-zero case in other datasets. The first row itself was nonetheless `000` at WPN 1 in every run.
- All 128 graphs were explicitly constructed with at least one Hamiltonian circuit; separate negative tests check proven infeasibility. Generalization to arbitrary, much larger, asymmetric, real-world, or unweighted graphs remains untested.
- State expansion is not wall time. The benchmarks use Python and millisecond-scale operations, so timing noise can be substantial. Memory footprints were not comprehensively measured; queue high-water marks and prebuilt DAG vertex counts are available as proxy metrics.
- This is a **single configuration** (2 expansions per slice, mask tie-break `prefer_active`, positive WPN by default). Reproductions with different slice lengths, budgets, and graph distributions are required before making broader recommendations.

## Next controlled investigations

1. **Decouple policy selection from frontier age.** Initial-mask slices operate on the evolving frontier; use cloned snapshots or interleaved/rotated scheduling to evaluate identical starting conditions before claiming which mask is truly better.
2. **Reduce extra priority evaluations.** Compare lazy heap rekeying, incremental heaps or stable multi-queue architectures, while retaining `g+h` for proof and physical costs as the only route objective.
3. **Compare routes under CPU-time as well as state-budget caps.** WCS currently spends more time per node; its feasibility advantage under expansion budgets may disappear under wall-time parity.
4. **Investigate zero-mask commitment.** Explore multiple genuinely independent restarts with zero initialization, without ever reactivating a frozen zero within an individual WCS-A run.
5. **Scale graph complexity.** Larger directed/sparse instances, negative controls with no Hamiltonian cycle, different road-cost distributions, and real-world benchmark datasets; use an exact oracle when feasible and independent lower/upper bounds otherwise.
6. **Improve BGT memory complexity.** Profile lazy state derivation at 9+ cities and compare it with a state DAG cache or compact hash-state representation; do not claim that lazy encoding alone solves exponential state growth.

## Reproducing the numbers locally

See [the exact method](WCS_TSP_SHARED_FRONTIER_METHOD_2026_12_11.md). From repository root:

```bash
python -m pip install -e .
PYTHONPATH=.:experiments/wcs_tsp python experiments/wcs_tsp/benchmark_online.py \
  --per-group 8 --seed-bases 20261211 20361211 \
  --budgets 20 40 80 --slice 2 \
  --outdir experiments/wcs_tsp/results/online_20261211
```

Add `--roads-only` to reproduce the lazy BGT index ablation in a different output directory.

**Data and scripts:** `experiments/wcs_tsp/benchmark_online.py`, `experiments/wcs_tsp/results/online_20261211/online_comparison.csv`, and `online_summary.json`. The raw CSV contains per-instance costs, oracle values, state counts, expansion counts, timings, mask outcomes and certification flags.
