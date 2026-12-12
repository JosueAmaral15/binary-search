# WCS-A/TSP: controlled same-frontier mask ablation (2026-12-12)

**Research task:** [WCS-TSP-SNAPSHOT-01](https://github.com/JosueAmaral15/binary-search/issues/5) · **Owner:** ChatGPT session `chatgpt-wcs-snapshot-6d9f362f`  
**Status:** Completed experiment, pending independent integration review.  
**Question:** Does changing WCS-A masks improve *physical tour cost or feasibility* when candidates begin from an identical search state, rather than profiting from the advances made by preceding masks?

## 1. Why this experiment is necessary

The [previous shared-frontier experiment](WCS_TSP_SHARED_FRONTIER_RESULTS_2026_12_11.md) applied mask evaluations **sequentially**. Each mask inherited the frontier, incumbent and discovered states from earlier masks. Its score was therefore confounded by time/order. A later mask can find a circuit merely because earlier masks expanded several nodes; it does not follow that its WPN weights caused that discovery.

We performed a paired *counterfactual* evaluation: create one frontier snapshot per graph, fork that state independently for every mask, run each mask at the same cap, then compare with A* starting at that *same* snapshot.

The target is the researcher's **Priority A**: first find a valid Hamiltonian circuit, then minimize its **original physical route cost**, then consider computational effort. WCS weights never modify road costs or the admissible `g+h` bound. This experiment does **not** claim WCS-A optimality in general.

## 2. Formal method and invariants

Let `S` be the frozen search state after a common zero-weight prefix, containing open queue `Q`, state-dominance map `G`, current best tour/cost, and expansion counters. Let `m ∈ {0,1}^3` be one of eight masks and let `K` be the maximum expansions of one trial. Define

\[
Y_m(S,K) := \operatorname{run}(\operatorname{fork}(S), w(m), K),
\]

where `fork` separately copies the mutable queue and dominance map; all forks share only an immutable BGT road index. Each run returns a valid route or `None`, a **physical** cost, expansions, generated states, deepest state and certification status. `Y_m` does not mutate `S`. The mask order always starts at `000` in the protocol; reversing or randomizing the **other seven** mask evaluations should not change any `Y_m`.

We test three explicitly separated parameter states:

| Phase | Baseline weights | WPN `q` | Candidate weights |
| --- | --- | --- | --- |
| `initial` | `(0,0,0)` | `1` | `w'_i = 1` if bit set, otherwise `0` |
| `multiply` | `(1,1,1)` | `2` | selected nonzero weights multiplied by 2; others unchanged |
| `zero_locked` | `(1,0,1)` | `2` | selected weights multiply by 2, **zero stays zero** |

The two multiplication baselines are **constructed counterfactual conditions**, not claims of observed WCS cycle histories. There is no analytical jump in WPN; `q=2` is the first geometric step being isolated.

### 2.1 Honest cost accounting

Eight lookahead trials cost

\[
E_{\mathrm{all}}(S,K) = \sum_{m\in\{0,1\}^3} e_m(S,K),
\]

where `e_m ≤ K` is the *actual* number of expansions spent by trial `m` (a trial can certify early). The retrospective `best` mask minimizes the lexicographic tuple `(feasible first, physical cost, expansions, generated, mask)`; if all masks are infeasible within budget, the deepest explored state is reported only as a **provisional** tie-breaker. This `best-of-eight` selection sees the outcomes of all eight trials: it is **not** a deployable free WCS policy and must be treated as an optimistic lookahead/oracle-of-trials bound.

Two paired comparators use the identical starting `S`:

1. `A*_single`: zero weights with only `K` expansions (one candidate's cap).
2. `A*_total`: zero weights with an upper budget of `E_all` expansions (the sum spent on all masks). **Actual A* expansions can be smaller** if it certifies early. Its proof uses the physical admissible bound, not weighted priority.

An independent brute-force TSP oracle computes the exact optimum **after** each experiment to score its results; it is never passed to the search or mask selector.

### 2.2 Deterministic implementation checks

- The first row is `000` and WPN starts at `1` for initialization. No negative WPN or late zero reactivation is used.
- The frontier snapshot signature is unchanged after each mask and both A* comparators; mutable structures are distinct after forking.
- Same physical edge costs and BGT decoded topology for every candidate; a completed route is validated as a Hamiltonian tour.
- All eight mask outcomes are identical when the seven nonzero masks are evaluated in reversed order, and under a seeded shuffle for a subset of cases.
- A zero-locked baseline has **four distinct weight vectors, not eight**, because toggling the zero position changes nothing. Counting duplicate trials as work is intentional.

## 3. Reproducible experiment

The public implementation is [snapshot_ablation.py](../../experiments/wcs_tsp/snapshot_ablation.py); its driver is [benchmark_snapshot.py](../../experiments/wcs_tsp/benchmark_snapshot.py). See [task plan](../plans/WCS_TSP_SNAPSHOT_TASK_2026_12_12.md).

- **Graph population:** 128 independent synthetic directed TSP graphs, 5–8 cities, complete or sparse, 8 graphs per size/sparsity combination in each of two seed cohorts (bases `20261212`, `20361212`). Sparse instances contain a planted feasible tour; the distance is still minimized independently.
- **Within-graph repeated settings:** prefixes `0` and `4` expansions, trial caps `6` and `12` expansions, all three phase conditions. That produces **1,536 paired configurations on only 128 distinct graphs** (not 1,536 independent graph samples).
- **Candidate runs:** 8 trial masks per configuration = 12,288 counterfactual outcomes. The order-invariance condition was checked in every configuration.
- **Hardware-specific elapsed time:** about 6.3 seconds for the benchmark in the execution environment; not a robust performance claim or cross-platform comparison.

Run from the repository root:

```bash
PYTHONPATH=.:experiments/wcs_tsp python -m pytest -q \
  experiments/wcs_tsp/tests/test_snapshot_ablation.py
cd experiments/wcs_tsp
PYTHONPATH=../..:. python benchmark_snapshot.py --per-group 8 \
  --outdir results/snapshot_20261212
```

Committed raw outputs: [per-configuration results](../../experiments/wcs_tsp/results/snapshot_20261212/snapshot_cases.csv), [all mask outcomes](../../experiments/wcs_tsp/results/snapshot_20261212/snapshot_masks.csv), [summary JSON](../../experiments/wcs_tsp/results/snapshot_20261212/snapshot_summary.json). CSV `None`/empty cost indicates that no tour was found under that cap; it does not mean infeasibility of the graph.

## 4. Findings

### 4.1 Aggregate observed results (repeated configurations)

| Metric across 1,536 configurations | Retrospective best WCS mask | A* at `K` | A* at sum of eight trials' expansions |
| --- | ---: | ---: | ---: |
| A valid circuit found | **1,186** | 939 | **1,530** |
| Exact optimal circuit found | 1,069 | 939 | **1,530** |
| Configurations where `best WCS` strictly beats this A* | — | 247 | **0** |

A* at a **single** trial's cap finds an exact optimum whenever it finds a tour in this population; WCS weights can make some feasible circuits appear earlier, but they can also yield suboptimal incumbents within the same cap.

A* at the total eight-mask budget strictly beat the retrospective WCS best-of-eight result on **461/1,536** repeated configurations. The best-of-eight WCS **never** obtained a physically shorter route than this work-accounted A* comparator. The full-budget A* needed only approximately **20.36% as many actual expansions as the sum across eight WCS trials**, because it frequently certified before exhausting its allowance. This is an *observed cost*, not a universal inequality.

The mean number of actual expansions spent on all eight mask trials was **49.09 per configuration** (the individual caps were 6 or 12). Therefore a raw claim that the winner used 6–12 expansions would **hide most of the selection cost**.

### 4.2 Results by mask-initialization phase and cap

Each row below aggregates both prefix settings over the same 128 graph population; each denominator is 256 repeated configurations.

| Phase / cap | Best WCS valid / exact | A* single valid / exact | A* total valid / exact |
| --- | ---: | ---: | ---: |
| `initial` / 6 | 156 / 145 | 126 / 126 | **254 / 254** |
| `initial` / 12 | 238 / 221 | 187 / 187 | **256 / 256** |
| `multiply` / 6 | 156 / 140 | 126 / 126 | **254 / 254** |
| `multiply` / 12 | 243 / 218 | 187 / 187 | **256 / 256** |
| `zero_locked` / 6 | 158 / 137 | 126 / 126 | **254 / 254** |
| `zero_locked` / 12 | 235 / 208 | 187 / 187 | **256 / 256** |

In `initial` conditions the `000` mask *is precisely zero-weight A* at the single-trial cap*. The retrospective best improved upon this neutral result in 81/512 repeated initial-phase configurations, at the cost of evaluating **all eight candidates**. In `multiply` and `zero_locked`, the `000` mask retains baseline weights and is **not** zero-weight A*; compare it with the separately recorded A* control.

### 4.3 Concrete counterexamples

- **`co0_n5_full_3`**, seed `20311215`, initial phase, zero prefix, trial cap `6`: A* at 6 expansions finds no route; WCS mask `110` finds the optimal physical tour cost **130** within 6 expansions. But evaluating all eight masks consumed **48 expansions**. A* allowed up to 48 expansions found the *same* optimum in only **10 actual expansions**. This is an example of a short-budget discovery advantage without an efficient selection advantage.
- **`co0_n5_full_5`**, seed `20311217`, same settings: WCS mask `100` finds a physical tour cost **116**, while A* at cap 6 finds no tour. The true optimum is **105**; with the 48-expansion allowance, A* finds that optimum in **8 expansions**. Thus even a discovered WCS circuit may be less economical than the best available route.

Neither example proves WCS never helps; both disprove the assertion that a winning mask's 6 expansions describe the total work needed to identify that mask retrospectively.

## 5. Interpretation and limitations

1. **Temporal order confounding was removed for this ablation:** every mask is evaluated from identical state. Reordering evaluations changes no outcome in all 1,536 checks. This does not mean a sequential online policy is order independent; the previous experiment showed otherwise.
2. **The mask matters at fixed budget:** some masks expose feasible tours earlier than neutral zero weights. However, these effects do not establish *which mask to choose cheaply before doing the work*. A retrospective minimum over eight outcomes is selection with lookahead.
3. **Recurrent zero constraints create duplicate work:** in `zero_locked`, eight nominal masks reduce to four unique weight vectors. A future selector should avoid evaluating redundant priorities while preserving the mandated truth-table representation when that is part of the contract.
4. **Offline constructed phases:** the weight baselines `(1,1,1)` and `(1,0,1)` are fixed control conditions; they do not model an entire WCS-A learning trajectory, cumulative WPN cycle acceptance, or convergence.
5. **Small graph regime:** n=5–8; the exponential TSP complexity and practical scaling remain open. Random graph draws and repeat settings are correlated; infer no statistical confidence from treating 1,536 as independent.
6. **Effort measurements:** expansion counts are the chosen primary computational proxy; they do not cover every priority recomputation, fork copy, memory allocation or wall-clock overhead. If anything, charging only expansions favors the lookahead strategy; publish time and peak-memory comparisons before concluding deployment efficiency.
7. **No runtime CI or Pages:** all results and Markdown are generated locally and committed via the GitHub API; GitHub Actions and Pages are intentionally unused due to researcher cost constraints.

## 6. Scientific conclusion and next hypothesis

**Observed:** Conditional on an identical initial frontier and a fixed small per-mask expansion cap, WCS-A weight vectors change which Hamiltonian paths are found. However, when we pay for evaluating all eight candidate masks, the retrospective best-of-eight strategy is not competitive with a single A* search permitted the same total expansion budget on the tested population. Therefore the prior online results **cannot be attributed to a proven computational advantage of WCS weight selection**.

**Next falsifiable question:** Can a mask be chosen with **low-cost features from the current frontier**, without trial search rollouts, and still produce better valid-tour coverage or physical cost than A* under the **same total expansion and time budget**? A future study should pre-register a feature-based mask policy, measure feature computation and queue reprioritization, avoid lookahead leakage, test held-out graph seeds, and maintain separate physical optimality certificates.

The original WCS-A mathematical semantics remain unchanged. This report documents an experimental control, not an argument to abandon the WCS research program.
