# Math Toolkit — consolidated research handoff: binary search, WCS, WPN, BGT and TSP

**Date:** 2026-12-11  
**Status:** research specification, mathematical derivations, historical findings and implementation recommendations; not a declaration of completed implementation.  
**Audience:** the researcher and the coding agent implementing the repository.  
**Scope:** Phase I–IX findings available in the research history, pre-Phase-X review, Phase X mathematical specification, and WCS-A/BGT/TSP research through 2026-12-11.

## 1. How to use this handoff

This document is additive. Do not overwrite the existing implementation, historical research, or the progressive WCS-A behavioral contract merely to conform to a proposal here. Distinguish:

- **Required behavior:** researcher-approved constraints and the current progressive specification.
- **Derived result:** a mathematical consequence under explicitly stated assumptions.
- **Historical observation:** a reported experiment, not a new run or a universal guarantee.
- **Proposal:** an implementation or experiment still requiring validation.

The repository's current research branch contains the newer WCS and TSP modules. Read [WCS_A_PROGRESSIVE_SPEC.md](WCS_A_PROGRESSIVE_SPEC.md), [WPN_COMPLETE_BEHAVIOR.md](WPN_COMPLETE_BEHAVIOR.md) (historical), [the WPN controller](../math_toolkit/binary_search/wpn_controller.py), [WCS implementation](../math_toolkit/binary_search/combinatorial.py), and [Priority A report](../experiments/wcs_tsp/docs/RELATORIO_PRIORIDADE_A.md). The progressive specification supersedes contradictory historical WPN rules. Preserve backwards compatibility deliberately, not by silently mixing semantics.

This handoff was written while another agent was implementing code. It does not replace that agent's tests, code review or merge process. The historical external archives and Phase IX artifacts were not re-executed for this document; figures from them are identified as historical.

## 2. Researcher requirements

1. Binary search must be an actual algorithmic engine, not merely terminology applied to an analytical formula.
2. Maintain two implementation families: mathematical-expression reference (arithmetic selectors and recurrences instead of explicit relational/conditional operators wherever feasible), and computationally optimized implementation (ordinary programming operators when justified by measurements).
3. Keep these two implementation families independent of the choice of search controller: strict numerical bisection versus analytical-assisted search. Do not hide a closed-form root inside a supposedly strict binary search.
4. Prefer multiplication by a reciprocal where useful (e.g. midpoint = 0.5*(L+U) in exact arithmetic); avoid native bitwise operations in the mathematical reference. Optimize only after checking equivalence and numerical safety. Recursion is a desirable reference form, but an iterative production version may avoid Python stack overhead.
5. Consider real-valued coefficients and weights; negative WPN is explicitly opt-in. Finite representable domains and budgets must be stated. Do not promise a finite exhaustive search over all real numbers.
6. WCS-A starts at the all-zero vector, with first truth-table row all zero and WPN=1. An exact zero target must be recognized before nonzero initialization. The first committed nonempty initialization uses WPN=1. Subsequent updates multiply accumulated selected weights; unselected weights and filtered-out indices are frozen.
7. Zero is absorbing after initialization by default; late reactivation is an explicit option. WCS-B is a distinct replacement mode, not an alternative interpretation of WCS-A.
8. WPN exploration must genuinely probe geometric factors before refinement (growth 1,2,4,8,... or shrinkage 1,1/2,1/4,...). Do not jump from 1 directly to an analytical value and call it progressive exploration. Distinguish attempted probes from committed factors.
9. TSP Priority A: first find a valid Hamiltonian circuit, then minimize its original physical cost, then consider computational effort. WCS weights guide search priorities, never redefine physical edge costs.
10. Correctness precedes performance or claims of optimality. Maintain deterministic traces, independent verification and reproducible benchmarks.

## 3. Historical research findings and audit trail

These are earlier reported results, not fresh test executions on the current GitHub branch. Preserve the original archives/reports and reproduce against identified commits before publication.

| Investigation | Previously reported observation | Interpretation |
|---|---|---|
| WCS score/commit invariant | 299 tests passed, 3 skipped; later 20,000 random invariant checks and 250 Python/Numba comparisons passed | Internal consistency is necessary, not global convergence |
| Reachable targets | 90/250 exact, 177/250 error <= 1, max error 74.5; initial WPN=2 yielded 98/250 exact, 205/250 error <= 1 | Reachability does not imply success of a greedy controller; initial WPN=2 is historical, not the new initialization contract |
| Phase VIII | a=(15,47,-12), w=(1,0,0), mask=(0,0,1), q=2: historical evaluated score -24 versus committed-vector score -9 | Legacy scoring and commit semantics diverged; under current WCS-A with absorbing zero the correct result for this baseline is 15 |
| Phase IX | Extremal directions reduced from 2^n-1 to two for unconstrained linear extrema; 100-coefficient tests reported passing | Not a general solution to arbitrary target subset selection |
| Binary-search division | 102,000 checks, zero discrepancies between mathematical and computational families | Historical evidence for trajectory equivalence |
| Pre-Phase-X external review | 17 original package files unchanged in the newer upload; Phase IX had nine extra modules, 14 shared files unchanged and three changed | External packages were not yet integrated into that archived toolkit |
| External package suites | 22 + 16 + 21 + 45 + 25 + 29 = 158 passing tests, with overlapping/inherited cases | Not 158 unique independent tests |
| Archived combinatorial suite | Updated upload: 16 passed, 16 failed, 3 skipped; Phase IX: 32 passed, 0 failed, 3 skipped | Preserve Phase IX regression behavior; do not infer current branch status |
| Viability pruning | Historical report: valid routes 21/75 to 75/75; optimal 54/75 to 71/75 | The two pre-pruning counts are inconsistent if they refer to the same denominator and definition; recover raw data before citing |
| Priority A paired experiment | 128 graphs, historical policy 116 valid / 109 optimal; Priority A 125 valid / 107 optimal; mean expansions 100.44 vs 126.21 | Improved coverage but not demonstrated improvement in optimality or aggregate effort |
| Shared frontier (reported separately) | Cap 20: WCS 122/128 tours vs A* 110/128; cap 80: A* 128/128 exact optima vs WCS 127/128; shuffled masks sometimes won | Promising low-budget coverage; intrinsic WCS mask advantage remains unproven |
| Lazy BGT (reported separately) | Index construction approximately 22.66 ms to 1.19 ms with unchanged search outputs in the tested cases | Reproduce with memory and end-to-end timing |

The pre-Phase-X review identified three changed shared files: math_toolkit/binary_search/algorithms.py, combinatorial.py and __init__.py. Six external suites covered revised WPN mathematics, WCS-A/B, optional zero reactivation, adaptive WPN, BGT/constrained TSP, and an updated BGT/TSP prototype. The duplicate WCS adaptive archive was reported byte-identical. Preserve the revised external WPN specification as historical provenance; use the current progressive contract for active implementation.

A simple regression for cumulative WCS-A: a=(4,7), w=(1,2), mask=(0,1), q=2 gives w'=(1,4) and R'=32, not 14. In every mode the evaluated score must equal the score of the returned weight vector.

## 4. Mathematical model of WCS

Let a_i be a fixed score coefficient, w_i the baseline accumulated weight, b_i in {0,1} the truth-table bit, m_i in {0,1} the active filter indicator, q the WPN, and T the target. Define d_i=m_i b_i and R0=sum_i a_i w_i. A candidate evaluation must be pure: no mutation of the baseline until one winner is committed.

### 4.1 WCS-A: initialization and progressive multiplication

Initialization is a separate state transition. At the very start w=0, q=1, first row b=0 and R=0. If T=0 return this exact state. Otherwise enumerate or sample eligible nonempty masks according to the declared truth-table policy; a mask selecting only zero coefficients cannot improve initialization. For the initial row candidates, w'_i=d_i. For later cycles let lambda in {0,1} enable late initialization, z_i=1 if w_i=0 else 0, and ell be the late initialization base (default 1).

$$
w'_i=w_i+d_i[q(w_i+\lambda\ell z_i)-w_i].
$$

This preserves unselected and excluded positions. For lambda=0, selected nonzero weights are multiplied by q, selected zeros remain zero. For lambda=1, selected zeros become q*ell. Never reset excluded positions to 1. The first all-zero row is distinct from a later neutral mask.

Define

$$
C_w=\sum_i a_i d_i w_i,\qquad C_z=\sum_i a_i d_i z_i.
$$

Then

$$
R_A(q)=R_0+(q-1)C_w+q\lambda\ell C_z
      = (R_0-C_w)+q(C_w+\lambda\ell C_z).
$$

**Derivation:** substitute the update into the dot product and distribute the sum. Therefore the fixed-state, fixed-mask score is affine, with intercept B_A=R0-C_w and slope S_A=C_w+lambda*ell*C_z. If S_A is nonzero:

$$
q_A^*=\frac{T-R_0+C_w}{C_w+\lambda\ell C_z}.
$$

For lambda=0 this reduces to q*=1+(T-R0)/C_w. If S_A=0, every permitted q has the same score B_A; either all are roots or none are. A nonzero baseline shift can coexist with zero slope. Never divide by zero or discard a constant exact solution.

Example: a=(4,7), w=(1,0), d=(1,1), ell=1, lambda=1. R0=4, C_w=4, C_z=7, so R_A(q)=11q; T=22 gives q=2 and w'=(2,2). With lambda=0 the score is 4q and the same target requires q=5.5. This is why reactivation changes the analytical formula.

### 4.2 WCS-B: replacement

For the replacement semantics:

$$
w'_i=(1-m_i)w_i+m_i b_i q.
$$

Within the filter, bit 1 becomes q and bit 0 becomes zero. Outside it, preserve the baseline. Define

$$
R_{\rm out}=\sum_{i:m_i=0}a_iw_i,\qquad C_b=\sum_i a_i m_i b_i.
$$

Then R_B(q)=R_out+q C_b, and q_B*=(T-R_out)/C_b for C_b != 0. Otherwise handle the constant objective explicitly. This mode may reactivate previously zero weights by definition; do not apply WCS-A's absorbing-zero invariant to it. Keep initialization, filter, sign and q-domain rules explicit in its own contract.

### 4.3 Zero WPN and signed domains

The current controller excludes q=0 and uses finite magnitude bounds, with negative WPN off by default. That is a defensible policy because q=0 can permanently erase selected WCS-A weights. Earlier Phase X designs considered zero as an explicit search endpoint; reconcile this by separating **mathematical domain** from **permitted commit domain**. Do not silently enable q=0. If a zero probe is allowed only for analysis, label it as such and never commit it without an explicit policy. If zero is excluded, a root at zero is not attainable under that configuration.

Represent permitted q as a union of closed finite intervals, e.g. [q_min,q_max] with q_min>0, optionally also [-q_max,-q_min]. Keep any zero singleton separate. For each interval, a nonconstant affine score attains exactly the interval between its endpoint scores. A constant score attains a singleton. This gives an exact fixed-mask reachability criterion and a best-residual boundary candidate if the target is outside the interval. This does not prove reachability over all masks or future cycles.

Bound accumulated weights independently of WPN bounds. Repeated multiplication can overflow or underflow even when every individual q is valid. Reject nonfinite candidate values; log saturation or rejection rather than silently changing the mathematical model. If clipping is enabled it creates a different, piecewise-affine objective.

## 5. WPN controller design: two independent axes

| Controller | Mathematical-expression reference | Computationally optimized |
|---|---|---|
| Strict numerical bisection | Arithmetic selectors and fixed recurrence | Conditional updates, cached evaluations, early exit |
| Analytical-assisted | Same recurrence plus separately declared analytical candidate | Direct affine root, validation, optional bisection/correction |

The current WPNController is **analytical-assisted**, not strict: proposals_for_mask calculates root=1+(target-r0)/slope, then _bisect_factor derives a dyadic interval using log2(abs(desired)), and can return an analytical projection/correction. This is visible in the source inspected on the research branch. It is useful as a reference comparator but does not demonstrate sequential geometric discovery. Its geometric strategy produces a grid, not by itself a complete strict bracket/refinement controller.

### 5.1 Strict progressive controller

- Freeze coefficients, filter, mask and baseline weights for the entire factor search.
- Evaluate q=1 if permitted. Recognize exact target and retain the trace.
- Probe permitted powers of two and reciprocals in a deterministic order; choose growth/shrinkage from the residual trend only if justified by the fixed-mask monotonicity contract. Include configured interval boundaries, even when not powers of two. For signed mode search each permitted interval independently; do not bisect across a forbidden zero gap.
- Cache every actual objective evaluation. Find adjacent points whose residuals have opposite signs, or an exact endpoint. Never compute the analytical root to choose the strict bracket.
- Refine the bracket with bisection. Stop on residual tolerance, interval tolerance, iteration budget, or representational stagnation. Report the reason separately. A width tolerance alone is not an exact score match.
- For a known continuous affine objective, no bracket across both endpoints of a permitted interval proves no root in that interval. A budget exhausted before the endpoints were examined does not prove this.
- Return the best admissible candidate and residual, but distinguish root_found, no_root_in_domain, constant_exact, constant_unreachable, budget_exhausted, invalid_input and numerical_stagnation (suggested status names).
- Commit at most one winning WPN per cycle, after evaluating the ordinary truth table at that factor and checking the resulting vector. Keep all probes and commits separately traceable.

For exact arithmetic, bracket width after k steps is (U0-L0)*2^-k. For absolute q tolerance epsilon>0, k >= ceil(log2((U0-L0)/epsilon)) suffices for interval width. For affine slope S, midpoint residual is at most |S|*(U0-L0)*2^(-k-1). Floating-point rounding can invalidate ideal bounds; use explicit safeguards.

### 5.2 Mathematical-expression bisection

Define the real-arithmetic step function H(x)=floor((|x+1|-|x|+1)/2), equal to 1 for x>=0 and 0 otherwise. For a validated bracket and f(q)=R(q)-T:

$$
M=\tfrac12(L+U),\quad s=H(-f(L)f(M)),
$$
$$
L'=sL+(1-s)M,\qquad U'=sM+(1-s)U.
$$
$$
f(L')=s f(L)+(1-s)f(M),\qquad
f(U')=s f(M)+(1-s)f(U).
$$

Use fixed iteration count in the pure recurrence. Handle exact roots at endpoints/midpoints by retaining the best candidate or an explicit absorbing root state; do not lose an exact root through a later interval update. For finite arithmetic, the H expression can suffer cancellation at large magnitude and the product can overflow/underflow. The reference is a real-arithmetic derivation, not a guarantee of robust IEEE-754 evaluation. A sign comparison or normalized sign selector is preferable in optimized code. Avoid multiplying zero by infinity. Use a robust midpoint implementation for extreme signed endpoints.

A finite deterministic geometric probe list can also be represented by arithmetic selectors that choose the first sign-changing adjacent pair. Input validation, allocation and termination remain host-language responsibilities unless separately formalized. Compare recursive and iterative trajectories, not just final roots.

### 5.3 Analytical-assisted comparator

Use the affine intercept and slope from Section 4. Compute the analytical root only in this explicitly labeled controller, project to each permitted interval when needed, and validate against the actual candidate dot product. Report analytical computation, projection, bisection and correction separately. For an affine objective the direct root is the natural reference; bisection adds no theoretical accuracy in exact arithmetic. The research question is where a genuine numerical search remains useful, especially with nonlinear objectives or expensive evaluations.

### 5.4 Code review observations (2026-12-11)

- The inspected controller already adjusts its effective base for late initialization. The explanatory comment in choose contains an inconsistent intermediate expression; the following equivalent expression and effective_base implementation match R0+(q-1)S+baseline_shift. Correct the comment, not the working algebra without tests.
- The controller's choose method skips masks when slope and baseline_shift are both zero. Confirm that the surrounding search recognizes constant exact solutions before this skip.
- Validate lengths of coefficients, weights and masks before zip; silent truncation can violate score/commit consistency. Validate finite targets, late_base and factor bounds.
- _bisect_factor uses a residual product for the bracket test; replace or guard against floating-point overflow/underflow in the optimized version.
- Current probe counters count selected operations, not necessarily every score evaluation. Instrument the true objective-call count, including endpoints and correction.
- The active controller excludes q=0; preserve this unless the researcher approves a new policy.
- Verify the geometric sequence in actual traces, not merely a list of generated factors. Compare proposal order, evaluation order and commit order.

## 6. Binary-search division and mathematical/computational equivalence

Earlier research investigated quotient construction through binary search and normalized digit recurrence. Preserve the invariant d L_j <= T < d U_j for positive divisor d and an integer quotient bracket. Midpoint comparisons can use multiplication instead of division; use an explicit domain and a separate sign convention for negative operands.

The historical normalized recurrence was Q'=2Q+h and r'=2(r-hC), where h is the selected binary digit and C the fixed normalized threshold. Under 0<=r<2C and h=1 when r>=C, otherwise 0, the next remainder remains in [0,2C). This is a digit recurrence, not a claim that arbitrary floating-point division is exact. Specify normalization, integer/fractional digit extraction, rounding, overflow and zero divisor separately. Test identical digit trajectories between mathematical and optimized families. Keep the previously reported 102,000 checks as historical evidence, not a new test result.

## 7. Linear extrema, subset selection and search complexity

### 7.1 Extremal-direction theorem

For independent binary choices b_i and real increments c_i, the sum S(b)=sum_i b_i c_i has extrema

$$
S_{\min}=\sum_i\min(0,c_i),\qquad S_{\max}=\sum_i\max(0,c_i).
$$

Proof: each term independently attains its minimum and maximum at one of b_i=0 or 1. Selecting all negative increments minimizes, selecting all positive increments maximizes. This reduces finding the two extremal directions to O(n) time, rather than enumerating 2^n masks. If an all-zero mask is forbidden, handle the degenerate case separately (choose the least costly permitted nonempty direction). Constraints coupling bits invalidate the independent-choice proof.

For WCS-A at fixed q, c_i=m_i a_i[q(w_i+lambda*ell*z_i)-w_i]. Then attainable scores are a finite subset of [R0+S_min,R0+S_max]. For WCS-B use R_out and c_i=m_i a_i q. If T lies outside the interval, an extremal mask minimizes absolute error. If T lies inside, the interval alone does not prove that an exact mask exists. For example c=(2,4) cannot attain 3.

### 7.2 Exact fixed-WPN subset selection

At fixed q, minimize |sum_i b_i c_i - (T-B)|, with B=R0 for A or R_out for B. The unrestricted integer exact-target special case includes subset sum, which is NP-complete in its standard binary-encoded decision form. No universal polynomial-time exact solution follows from the extrema theorem.

Proposed exact comparator: meet-in-the-middle. Split n active increments into two halves; enumerate subset sums and masks, sort one half, and for each sum of the other half binary-search the nearest complementary sum. Check both neighboring sorted entries, with deterministic ties and mask reconstruction. Complexity O(n*2^(n/2)) time including sorting/search, O(2^(n/2)) space for balanced halves. For small integer sums, compare pseudo-polynomial DP; for large n, compare beam search, branch-and-bound, sampling and adaptive filters. Report exactness only for exhaustive or certified methods.

### 7.3 New research hypothesis: reachable-score interval union

For a finite mask family M and finite q intervals I, each fixed mask produces an affine image interval. Their union is the exact set of scores reachable in one cycle under those masks and q-domain, assuming no additional constraints or clipping. It can be computed by sorting and merging interval endpoints for small instances. This supplies an oracle for checking controller failures and identifying unreachable gaps. Enumerating all masks remains exponential; investigate interval bounds over groups of masks and branch-and-bound before claiming scalability.

### 7.4 New research hypothesis: support locking

With default WCS-A, no late initialization, and nonzero q, the support of w is invariant after initialization in exact arithmetic. Proof: multiplying a nonzero value by nonzero q remains nonzero, and zero remains zero. Thus the initial mask selects the coordinates available for all future cycles. A greedy initialization can exclude useful coordinates permanently. Underflow is a numerical exception, not intended behavior.

Compare independent multi-start initializations under the same TOTAL budget; preserve default zero locking within each run. Compare optional late initialization as a separate ablation. Consider diversity-preserving beams, backtracking and cycle detection; never claim global convergence from a single greedy run.

## 8. BGT and graph representation

Keep BGT (the project's graph representation) logically separate from the optimization policy. The city graph contains original directed edges and physical costs. The search-state graph represents partial Hamiltonian paths using (visited set, current city), with fixed origin and a distinct terminal return transition. Preserve stable logical state identifiers independently of insertion order, graph storage and physical path cost. Distinguish city vertices from state vertices, and logical addresses from storage locations.

The inspected state_dag.py builds a small eager state graph with a max_cities guard. It uses native bit masks; this is acceptable for the optimized representation but not a substitute for the mathematical-expression reference. Lazy generation should preserve identical legal transitions, costs, identity and terminal semantics while avoiding unnecessary materialization. A representation benchmark must separate construction/indexing time, search time, total time and peak memory.

### 8.1 State dominance theorem (conditional)

For a fixed origin, additive physical edge costs, and no additional path-dependent constraints, two partial paths reaching the same (visited set, current city) have the same legal future completions. If g1<=g2, then the first path dominates the second for minimum physical cost. Proof: append the same legal completion to both; the remaining costs are identical. Retain the lower g and sufficient predecessor information for reconstruction. Reopen a state when a better g arrives if the search policy requires it.

If feasibility or future cost depends on time windows, resource consumption, previous edges, or other history, include the relevant information in the state key; otherwise dominance is unsound. WCS priority itself must not change physical dominance. Tie-breaking for effort is not a proof of optimality.

The state count is exponential: with fixed origin and n cities, at most 1+(n-1)*2^(n-2) nonterminal (visited,current) states for n>=2, plus a terminal. This is a representation bound, not a polynomial-time TSP algorithm.

### 8.2 Viability pruning

Separate necessary feasibility tests from heuristics. For a partial path, the remaining graph must permit completion from current through unvisited cities back to origin. Necessary conditions include existence of allowed outgoing/incoming edges for required vertices and suitable reachability in the residual directed graph. A necessary condition can reject an impossible state but passing it does not establish a Hamiltonian completion. Validate pruning against exhaustive enumeration on small directed sparse graphs; no valid completion may be removed. Count preprocessing and per-state overhead.

## 9. TSP Priority A and shared-frontier research

### 9.1 Objective

A candidate is a valid Hamiltonian circuit only if it begins/ends at the origin, visits every other city exactly once, uses existing directed edges, and its independently recomputed physical cost is finite. Among valid circuits, minimize original physical cost. Effort is a secondary tie-break; for no-tour results, depth is only a provisional heuristic. Budget exhaustion is not infeasibility.

Use a lexicographic key such as (invalid_flag, physical_cost, expansions, generated_states, deterministic_tie) for valid candidates, with a separately specified key for invalid candidates. Never compare physical cost of invalid routes as if they were valid. The current objective_policy.py treats costs within tolerance as ties; decide whether this tolerance is a numerical equivalence convention or a strict no-regression rule. If exact no-increase is required, do not accept a numerically larger physical cost solely for effort. Verify that mask preference counts active indices or active bits consistently with the caller; len(mask) is only the active count when the mask is represented as a list of selected indices.

### 9.2 Why WPN bisection does not establish TSP optimality

The map q -> chosen route -> physical cost is generally discrete, discontinuous and potentially nonmonotonic. A sign change in route-cost residual is not an intermediate-value theorem guarantee. Geometric/midpoint WPN probes may be useful heuristics for changing search priorities; do not call them a certified root search on route cost. Preserve physical edge costs unchanged.

### 9.3 Proposed shared-frontier invariant and certificate

Maintain one logical frontier of live search states and a best valid incumbent cost U. Let g(s) be accumulated physical cost, h(s) an admissible lower bound on remaining physical cost, and L(s)=g(s)+h(s). WCS may rank or select which live state to expand using a separate priority P_w(s). The certification/pruning queue must use L, not P_w.

Under complete legal successor generation, sound dominance, sound pruning, admissible h, correct reopening and no loss of live states, every not-yet-eliminated better tour has a live prefix whose L is no greater than its total cost. Therefore if a valid incumbent exists and min_live L >= U, no strictly cheaper tour remains. If the frontier is empty, either the incumbent is optimal or no tour exists, provided the search was exhaustive and not budget-truncated. This is a conditional proof sketch; implementation must verify each assumption.

Prune when L>=U if only one minimum-cost tour is required; use a strict comparison or explicit tie policy if all equally optimal tours or secondary objectives must be explored. Use a conservative numerical comparison for floating-point costs. Track an admissible global lower bound and report certified gap only when its assumptions hold. With a valid incumbent, lower bound on optimum can be min(U,min_live L); if no valid incumbent, report feasibility unknown and no finite upper bound. A* or branch-and-bound baselines must use the same physical costs and a comparable admissible bound.

### 9.4 Shared frontier versus independent repeated searches

Hypothesis: sharing state expansion across WCS policies can improve low-budget coverage by avoiding repeated expansions. However, a shared frontier introduces scheduling effects. Compare:

- single-policy A* with admissible bound;
- WCS-A priority scheduling on the same shared frontier;
- shuffled/random mask schedule with identical frontier, seed and budget;
- fixed priority and no-WCS control;
- independent multi-start WCS under the same aggregate budget;
- optional late reactivation, beam diversity and learned schedules as separate ablations.

Record unique expansions, repeated expansions, reopenings, queue operations, state generation, preprocessing, mask selection and all factor-probe work. Distinguish time to first valid tour from time to best tour and time to certificate. Report whether WCS changes the frontier's coverage or only its ordering. Train learned priority policies on separate graphs and evaluate on held-out seeds; do not use the true optimum during search.

### 9.5 Current evidence and limitations

The repository Priority A report describes two independent batches of 64 directed graphs (5–8 cities, complete and sparse, constructed with at least one tour), budget 13 expansions per probe and 70 probes per instance. Priority A found more tours but fewer optima and consumed more expansions than the historical policy. Mean relative gap among found tours increased from 0.929% to 2.162%. This is a conditional coverage improvement, not established superior optimization. The separately reported shared-frontier cap-20 and cap-80 experiments likewise motivate further work, not an optimality claim. The current code's local effort tie-break does not minimize the aggregate cost of all probes.

## 10. Implementation and testing plan

Keep production APIs stable; add experimental components behind explicit strategy flags or modules. Suggested names are not mandatory; adapt to the actual repository layout. Do not create a second competing WCS implementation if the current module can expose the distinct contracts cleanly.

| Milestone | Acceptance criterion |
|---|---|
| M0: baseline | Pin branch/commit, run maintained CI selection, preserve historical tests and record exclusions |
| M1: WCS-A correctness | Zero first row, nonzero initialization, frozen filter, cumulative multiplication, no implicit reactivation, score=dot product |
| M2: strict WPN | Real geometric probes, endpoint handling, bisection without analytical root, trace and explicit statuses |
| M3: comparator | Analytical-assisted root and mathematical-expression recurrence, matched trajectories/tolerances |
| M4: modes/domains | WCS-B separate, late-base tests, signed intervals, zero policy, weight bounds |
| M5: mask selection | Extrema proof tests, exact small oracle, meet-in-the-middle, compare sampling and filters |
| M6: BGT | Stable identities, lazy/eager parity, sound viability and dominance |
| M7: TSP | Priority A, shared frontier, admissible pruning and independent route validation |
| M8: evaluation | Paired budgets, holdouts, uncertainty, reproducible reports; no unsupported superiority claims |

### 10.1 Required regression cases

- Initial all-zero vector, target zero: exact immediately, first row q=1; no unnecessary truth-table work.
- Initial target nonzero: nonempty eligible mask; all coefficients zero: unreachable, not false success.
- WCS-A cumulative example (4,7), (1,2), (0,1), q=2 -> (1,4), score 32.
- WCS-A selected zero stays zero by default; late reactivation uses q*ell; excluded index never changes.
- WCS-B bit 0 resets only inside filter; bit 1 replaces rather than multiplies.
- Positive/negative/mixed coefficients, cancellation, zero slope with nonzero shift, constant exact and unreachable cases.
- q=1, exact powers of two, exact interval endpoints, q near zero, q=0 policy, negative q opt-in, forbidden gap, nonfinite input, dimension mismatch, overflow/underflow, stagnation.
- Analytical and strict controllers agree within declared tolerance on fixed-mask affine cases; strict trace contains no root calculation.
- Randomized score/commit invariants and Python/Numba parity; compare pure and optimized trajectories.
- Extrema and meet-in-the-middle versus exhaustive masks for small signed instances; nonempty/filter constraints.
- TSP complete/sparse directed graphs, missing closing edge, disconnected graph, zero-cost edges, equal-cost tours, no-tour budget exhaustion, dominance/reopening, admissible-bound validation, lazy/eager equivalence.
- Shared frontier: no lost states, no duplicated work except documented reopenings, correct incumbent and certificate, same legal transitions as baseline.
- Historical optimizer regressions: maintain CI paths and ObserverAdamW vector-cost behavior; keep unrelated optimization changes separate.

### 10.2 Reproduction and instrumentation

The current progressive specification gives the maintained test selection:

    python -m pip install -e .
    python -m pip install pytest pytest-cov numpy pandas
    PYTHONPATH=.:experiments/wcs_tsp python -m pytest -q \
      tests/wcs tests/test_combinatorial.py experiments/wcs_tsp/tests

Historical scripts that perform work on import should be refactored or explicitly excluded, not silently counted as passing. Extend the maintained selection for new tests. Record exact commit, Python/NumPy/Numba versions, hardware, random seeds, configuration, test command and raw outputs.

For WCS report residual, success rate, candidate evaluations, actual score evaluations, factor probes, committed cycles, filter/mask size, runtime, memory and failure status. For TSP report valid-tour rate, exact optimum rate against a small-instance oracle, conditional gap and failure rate separately, certified gap where applicable, total expansions, unique states, generated states, reopenings, total probes, CPU/wall time and memory. Match total CPU or expansion budgets; matching only per-probe budgets can be misleading. Separate warm-up/JIT cost and preprocessing from steady-state cost, while also reporting end-to-end totals. Use paired seeds, independent holdouts, repeated timing runs, medians and dispersion or confidence intervals. Never feed oracle results into the search.

Suggested trace fields: run_id, seed, mode, implementation_family, controller, cycle, baseline_id, mask_id, filter_id, q, probe_index, phase, predicted_score, actual_score, residual, accepted, reason, elapsed_ns, expanded, generated, incumbent_cost, admissible_lower_bound, frontier_size. Keep raw CSV/JSONL and a concise reproducible summary.

## 11. Publication boundaries and open questions

- Prove or test the conditions of each theorem separately; distinguish exact arithmetic from floating-point behavior.
- Quantify the effect of initialization support locking, signed WPN and late reactivation on reachable targets.
- Determine whether strict progressive search improves robustness or simply increases work versus the direct affine reference.
- Investigate whether shared-frontier WCS scheduling outperforms random/shuffled scheduling under equal total budgets, not just independent repeated search.
- Compare admissible lower bounds and lazy BGT representations separately from WCS policy. Investigate spectral/Fourier features only as an isolated ablation after the baseline is stable.
- Investigate constrained subset selection and meet-in-the-middle scalability. Do not infer a polynomial exact solution for NP-hard problems from extremal directions or binary search.
- Reproduce the earlier inconsistent viability-pruning figures before publication.
- Retain original authorship, version history and source specifications. New mathematical derivations in this handoff are conditional results or proposals, not claims of novelty in the scientific literature. A literature review and independent verification are still needed before asserting originality.

## 12. Handoff decision

The recommended next coding priority is a genuine strict WPN controller alongside the existing analytical-assisted controller, with the progressive WCS-A contract and score/commit invariant enforced first. In parallel, the TSP research can test shared-frontier scheduling using a separate admissible physical-cost bound and matched total budgets. Keep WCS-B, late initialization, signed WPN, and experimental policies independently configurable. Preserve existing implementation and historical artifacts; integrate only after regression and reproducibility checks.

No source code, benchmark, test suite or previous document was modified or executed as part of this handoff. The coding agent should reconcile these recommendations with the latest implementation before making changes.
