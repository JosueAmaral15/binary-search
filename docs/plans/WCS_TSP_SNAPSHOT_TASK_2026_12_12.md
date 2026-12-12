# WCS-TSP-SNAPSHOT-01 — Controlled shared-frontier snapshot investigation

**Date:** 2026-12-12 · **Priority:** Must Have (research correctness) · **Complexity:** moderate  
**Status:** IN_REVIEW after local validation · **Task owner:** ChatGPT session `chatgpt-wcs-snapshot-6d9f362f`  
**Remote claim:** [GitHub Issue #5](https://github.com/JosueAmaral15/binary-search/issues/5)  
**Implementation branch:** `COM-6d9f362f-d48e-454a-aa87-ff2814757f1a`  
**Expected base:** `main` at `b907e3d601bd3a505ded955d94bdaa5a998f264e` (refresh before any integration).

## Protocol and coordination sources

- [Simplicity 3, English v4.5](https://github.com/JosueAmaral15/simplicity-protocols/blob/main/en/SIMPLICITY_PROTOCOL_3.md): focused tasks, isolated `COM-UUID` branches, tests, precise documentation, rollback and team communication.
- [Multi-agent coordination proposal](https://github.com/JosueAmaral15/simplicity-protocols/blob/main/docs/AI-COORDINATION.md): explicit task owner, remote reservations and conflict detection. **Its header declares it a proposal, not adopted normative policy.** Do not present the optional task-registry machinery as active.
- [Previous WCS-TSP research log](../research/WCS_TSP_RESEARCH_LOG.md) and [Phase X handoff](../RESEARCH_HANDOFF_PHASE_X_WCS_BGT_TSP_2026-12-11.md).

## Scope and dependencies

The user is working with two other AI agents. This task investigates one independent mathematical question: *are differences among WCS-A masks caused by their weights, or by inherited search progress in the online shared frontier?*

- **Dependencies (read only):** `experiments/wcs_tsp/online_wcs.py`, `adapter_legacy.py`, `progressive_tsp.py`, `src/experiment.py`, historical WPN specifications.
- **Owned new paths:** `experiments/wcs_tsp/snapshot_ablation.py`, `benchmark_snapshot.py`, `tests/test_snapshot_ablation.py`, `results/snapshot_20261212/`, this plan and the associated research report.
- **Not owned:** canonical WCS-A/WPN files, `online_wcs.py`, other agents' branches, existing research reports, `main`, and GitHub Actions/Pages.
- **Synchronization:** GitHub Issue #5 is a visible *cooperative* claim, not an atomic mutex. Other agents must coordinate before editing any of these paths. Do not infer that an absent comment equals exclusive ownership under all circumstances.
- `docs/TASKS.md` was not present in the inspected baseline. This task uses a dedicated plan plus Issue #5 rather than introducing an unapproved shared registry/file while other agents work. A maintainer can establish a common task registry separately.

## Implementation steps and acceptance criteria

1. **Freeze a common frontier:** build a BGT2 index, run optional zero-weight A* prefix, verify that every subsequent trial starts from identical state, dominance map, incumbent and frontier. No fork may mutate the original. Done.
2. **Generate candidate masks:** enumerate `000` first, then the other seven masks. Use exact WCS-A initialization (`q=1`), or an expressly *hypothetical* fixed baseline with multiplicative `q=2`. Preserve absorbing zero. Done.
3. **Evaluate counterfactuals:** clone search state, apply one mask's weighted ordering for a fixed expansion cap and record the physical route cost; repeat independent of mask order. Done.
4. **Account for all work:** A* from the same snapshot at a single-trial cap **and** at `sum(actual expansions of all 8 mask trials)`. The second comparator may certify sooner and actually expand less. Done.
5. **Independent oracle:** exact brute force may only evaluate outcomes after the search. It must never select candidates, change ordering or prune the search. Done.
6. **Regression tests:** initial zero mask, zero-lock multiplication, copy independence, order invariance, physical tour cost, budget accounting, invalid input, early certificate, deterministic benchmark. Done locally.
7. **Benchmark:** deterministic two-cohort graph set, sizes 5–8, directed complete/sparse graphs, report all trials and repeated configurations without calling them independent samples. Done locally.
8. **Document findings:** publish equations, protocol, raw CSV/JSON, negative result, reproducible commands and limitations. Done locally; GitHub PR tracks integration.

## Local verification (2026-12-12)

```bash
# From repository root. This command does NOT call GitHub Actions.
PYTHONPATH=.:experiments/wcs_tsp python -m pytest -q \
  tests/binary_search tests/optimization tests/linear_systems \
  tests/integration tests/benchmarks tests/wcs tests/test_combinatorial.py \
  experiments/wcs_tsp/tests

# From experiments/wcs_tsp
PYTHONPATH=../..:. python benchmark_snapshot.py --per-group 8 \
  --outdir results/snapshot_20261212
```

The local reconstructed baseline contains the exact published `online_wcs.py` (Git SHA `f9134e42541091a89a9c381fb8113d6f23d103ec`) and unchanged adapter/BGT sources from the previously published consolidation. **Observed** 362 passed, 3 skipped (12 new tests included); 14 previously published online-WCS tests were not mounted into the local archive and are *not* counted in this command. This is not a substitute for an unseen complete remote test run.

## Risks and rollback

- Retrospectively picking the best of eight snapshots is **lookahead/oracle-of-trials selection**, not a deployable free mask selector. Every trial's expansions are paid for in analysis.
- Prefix-expansion counts can be lower than requested when a search certifies early; record actual counts, never fabricate expansions.
- `phase=multiply` and `phase=zero_locked` use **constructed baseline weight states**; they are not proof that a real WPN trajectory will visit those states.
- With two other agents, preserve exclusive new-file scope and refresh target branch before review; no force pushes, no silent merges and no changes to paid infrastructure.
- Rollback: close/unmerge the task PR and delete the isolated `COM-UUID` branch. No canonical optimizer files are modified.

## Handover / completion criteria

A reviewer can reproduce the benchmark using the commands above, inspect all counterexamples, check issue ownership and verify the exact Git diff before merging. Set the task to **COMPLETED** and close Issue #5 only *after* the PR has been integrated and verified. Until then the issue remains owned and IN_REVIEW.
