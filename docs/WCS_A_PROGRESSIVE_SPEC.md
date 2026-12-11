# WCS-A progressive — behavioral contract (2026-12-10)

**Status:** experimental reference specification. This supersedes the algorithmic
rules in `WPN_COMPLETE_BEHAVIOR.md` (historical documentation retained).

## State and truth table

For coefficients `a` and numeric weights `w`, the actual result is
`R = sum(a[i] * w[i])`. At the very beginning of a search, all weights are zero.
The **first row** of the **first** truth table must be mask `00...0`, with
WPN=1, weights still zero and result=0. If the target is zero, this is an
exact solution. For nonzero targets, initialization must examine nonempty masks
so the search does not become irreversibly stuck at zero. Masks activating
only coefficients equal to zero are not eligible to win initialization.

The initialization of Mode A sets selected positions to one, unselected to
zero. During subsequent cycles, a selected bit multiplies its *accumulated*
weight by WPN; an unselected bit keeps its accumulated weight unchanged:

```
if initial_cycle:
    w_next[i] = float(bit[i])  # initial WPN == 1
else:
    w_next[i] = w[i] * (q if bit[i] else 1.0)
```

Zero is absorbing by default. `late_initialization=True` explicitly opts in
to reactivation; negative WPN is **off** by default. Index filtering freezes
excluded coefficients at the weights they already hold (never resets to 1).

## WPN exploration

Explore a geometric sequence (growth `1,2,4,8...`, shrinkage
`1,1/2,1/4,...`) *before* proposing interval refinements. Record attempted
factors distinctly from committed updates; never mutate the baseline weights
while evaluating a truth table. For a **fixed** mask of a linear sum,
`R(q) = R0 + (q-1) * C_mask`, so a bracketed root may be refined with
bisection. This monotonic reasoning does **not** apply to a discontinuous
TSP route-cost function. Geometric/midpoint TSP probing is heuristic only.

The final candidate must satisfy `R == a @ w` within numeric tolerance;
record one committed update per cycle and preserve the best known result.

## TSP adapter — primary objective A

1. Feasible Hamiltonian cycle first (start/end same city, all cities visited once).
2. Minimize original, physical road length; never multiply physical road costs
   by WCS weights.
3. Use computational effort only to break ties in physical cost.

The adapter weights change an A*-informed **search priority**, not road
lengths. A* without restricted budget is a baseline; WCS does not acquire
optimality guarantees merely by including an A*-derived feature.

## Reproduce the maintained tests

```bash
python -m pip install -e .
python -m pip install pytest pytest-cov numpy pandas
PYTHONPATH=.:experiments/wcs_tsp python -m pytest -q \
  tests/wcs tests/test_combinatorial.py experiments/wcs_tsp/tests
```

The repository also retains historical scripts that execute work at import
time; they are not included in the maintained CI selection pending refactoring.

## Research extension: shared-frontier online TSP policy (2026-12-11)

The WCS-A scalar/truth-table rules above remain authoritative for the
mathematical optimizer. The experiment
[`online_wcs.py`](../experiments/wcs_tsp/online_wcs.py) evaluates initial
mask candidates sequentially on a *shared evolving* BGT/TSP search frontier.
Because different rows do not see the same initial frontier, that online
sequence must **not** be interpreted as an independent scalar WCS-A truth table.
It retains the initial zero mask, q=1, multiplicative committed updates and
absorbing-zero default, while reweighting only expansion order. See the
[methodology and limits](research/WCS_TSP_SHARED_FRONTIER_METHOD_2026_12_11.md)
and [results](research/WCS_TSP_SHARED_FRONTIER_RESULTS_2026_12_11.md).
