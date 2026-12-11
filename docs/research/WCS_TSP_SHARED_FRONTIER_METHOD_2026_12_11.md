# WCS-A + BGT2 + TSP: persistent-frontier search experiment

**Research date:** 2026-12-11
**Status:** experimental — not a replacement for A* or a proof of new complexity bounds
**Research priority chosen by the project author:** (A) valid Hamiltonian circuit → minimum **physical** tour cost → computational effort as a secondary consideration.

## 1. Research question

The previous `experiments/wcs_tsp/progressive_tsp.py` implementation restarted a bounded A*-style search for **every** initial WCS truth-table mask and subsequent WPN combination. Even when a probe explored useful partial tours, that search state was discarded before the next probe. The baseline A* search therefore frequently found the optimum with substantially fewer aggregate state expansions.

**Hypothesis:** reusing a single search frontier and incumbent across WCS policy probes could improve the number and quality of tours discovered under a strict *total* expansion budget. This is a hypothesis about finite-budget search, **not** about WCS solving the TSP exactly or reducing worst-case complexity.

## 2. What is new, and what is intentionally unchanged

The new implementation is `experiments/wcs_tsp/online_wcs.py`. It:

1. Builds or reads the **BGT2-encoded road graph** and verifies the original physical costs survive decoding.
2. Maintains **one persistent open frontier**, one `best_g[(visited_mask, current_city)]` dominance map, and one best-so-far complete route (incumbent).
3. Reprioritizes all still-viable frontier states when probing a WCS mask or WPN candidate; it **does not reset** the explored paths.
4. Runs an **online** mask policy table: its first row is always `000`, at WPN `1`, weights `[0,0,0]`; the seven other masks are examined in binary order by default.
5. Preserves the WCS-A *multiplicative* rule for **committed** updates, including the default absorbing zero and explicit opt-ins for late initialization and negative WPN.
6. Uses the geometric WPN order `2, 4, 8, ...`, then `1/2, 1/4, 1/8, ...` before optional exploratory midpoints; it **never** applies TSP-specific bisection under an unsupported monotonicity assumption.
7. Evaluates candidate policies using newly discovered valid tour costs first, provisional search-depth progress second, and effort to break ties; it never changes the physical road distances.

The original scalar `WeightCombinationSearch`, its WPN controller and the independent-restart TSP experiment remain available **unchanged**. `online_wcs.py` is a *separate experimental search policy*, not a silent replacement of the mathematical WCS-A definition.

### Essential distinction: an online mask table is not a controlled truth table

In the original WCS-A optimization, a row evaluates its own candidate against the **same initial state**. In this online extension, each row receives a short expansion slice of the **already evolved common frontier**. Consequently, later rows inherit work performed by earlier rows. A row's apparent success depends on its position in the schedule as well as on its weights. The first row is executed with `000` but may use zero state expansions if a bound has already proved infeasibility; remaining rows can likewise be recorded without expansion after optimality has been certified.

This path dependence **prevents treating per-row score differences as unbiased evidence that one mask is intrinsically superior**. Randomizing the order of masks (keeping `000` first) is an important ablation, not a proof of causality. When the initial winner is `000`, the committed vector remains zero by default; the shared frontier may still finish using the zero policy without illegally reactivating a WCS weight.

## 3. Mathematics and invariants

For a partial path ending at city `v`, let `M` be the visited-city set, `g` the **actual sum of physical road costs**, and `h(M,v)` the existing admissible lower bound (`lower_bound` in `adapter_legacy.py`). The WCS priority is

\[
P_w(s) = g(s) + h(s) + w_0 h(s) + w_1\,\mathrm{last\_leg}(s) + w_2\,\mathrm{scarcity}(s).
\]

Only `P_w` determines *which state is expanded next*. It is **not** the route objective and is **not** used to certify a tour. The route cost remains

\[
C(A,v_1,\ldots,v_{n-1},A)
= \sum_{i=0}^{n-1} c(v_i,v_{i+1}),\qquad v_0=v_n=A.
\]

The shared frontier prunes a state only when it is dominated by a lower-cost arrival to the **same** `(M,v)` or when the admissible physical lower bound satisfies

\[
g(s)+h(s)\ge C_{\mathrm{incumbent}}-\varepsilon.
\]

For finite, nonnegative physical edge costs, the existing `h` is admissible: it sums a required outgoing edge from the current city and a required outgoing edge from each unvisited city, considering only destinations still available in the Hamiltonian completion (and the return to the origin). Thus it never exceeds the cost of any valid completion. A lower-`g` path at the same `(M,v)` dominates a higher-`g` path because their legal suffixes are identical.

**Sound optimality certification** therefore requires that there are no viable frontier states whose *unweighted* lower bound can beat the incumbent. The weighted priority may be nonmonotonic; it is not a certificate. The bounded search does not claim optimum unless this condition holds. If no route was found and no viable frontier remains, it reports proven infeasibility; otherwise it reports that the expansion budget was exhausted.

Floating-point tolerance, graph encoding correctness, and dominance assumptions must remain explicit in any future formal proof.

### WPN update contract

Initial table, WPN `1`:

```python
initial_weights[i] = 1.0 if bit[i] else 0.0
```

After accepting a proposal with factor `q`:

```python
next_weights[i] = weights[i] * q if bit[i] else weights[i]
```

A zero remains zero in Mode A unless explicit `late_initialization=True`. Negative factors require explicit opt-in. A candidate **probe** does not commit the weights. `WCSUpdateAdapter` uses the same `math_toolkit.binary_search.combinatorial.WeightCombinationSearch._candidate_weights` implementation when the `module` backend is selected; the pure Python fallback is regression-tested for parity.

## 4. Equal-budget comparison protocol

- **Online WCS-A:** one frontier, changing state priorities, one global cap on expanded states.
- **Neutral A*:** the **same `SharedFrontier` engine**, with all three additional weights zero and the **same total expansion cap**. This isolates priority policy rather than comparing unrelated search implementations.
- **A* at WCS's actually consumed expansions:** second control to reduce distortions when one strategy certifies optimality early and therefore uses less than the cap.
- **Shuffled-mask WCS:** same WPN schedule, same expansion cap; first mask `000` still first; the other mask orders are randomized deterministically.
- **Offline exact oracle:** brute-force permutations of 5–8 city graphs, used **only after all searches have returned**, solely to score whether a result was optimal. Oracle never informs scheduling or pruning.
- **Two BGT representations:** a fully serialized BGT state DAG versus **lazy states over BGT-encoded/decoded roads**. The latter avoids constructing all reachable state vertices in advance, but does not claim to serialize every state transition in advance.

The metric order follows priority A: **number of valid tours found**, then **physical costs / number of exact optima**, then expansions, score evaluations and CPU time. Report costs only among discovered circuits and report the number of missing solutions separately. A physical-cost gap averaged over *found* cases does not measure the missing ones.

**Limitations:** one expanded state is not equal CPU time; WCS reweights the queue and computes many extra priority scores. Randomized mask orders are path-dependent, not independent trials of identical frontier states. The benchmark graphs are tiny, synthetic and constructed to be feasible; they do not establish general performance on arbitrary or real-world TSP instances.

## 5. Reproducibility

Run **locally**, without GitHub Actions or Pages:

```bash
python -m pip install -e .
PYTHONPATH=.:experiments/wcs_tsp python -m pytest -q experiments/wcs_tsp/tests/test_online_wcs.py
PYTHONPATH=.:experiments/wcs_tsp python experiments/wcs_tsp/benchmark_online.py \
    --per-group 8 --seed-bases 20261211 20361211 \
    --budgets 20 40 80 --slice 2 \
    --outdir experiments/wcs_tsp/results/online_20261211
```

To reproduce the alternate BGT encoding protocol, add `--roads-only`. The quick-use API defaults to **lazy BGT states**:

```python
from online_wcs import OnlineWCSConfig, prepare_online_index, run_online_wcs

index = prepare_online_index(graph, origin='A', max_cities=8)
result = run_online_wcs(index, OnlineWCSConfig(total_expansions=40))
print(result['route'], result['cost'], result['certified'])
```

**Never** interpret a finite-budget tour without `certified=True` as a proven optimum. See [the measured results](WCS_TSP_SHARED_FRONTIER_RESULTS_2026_12_11.md) and the committed CSV/JSON files under `experiments/wcs_tsp/results/online_20261211/`.
