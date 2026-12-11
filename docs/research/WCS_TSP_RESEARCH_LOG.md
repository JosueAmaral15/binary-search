# WCS-A / BGT2 / TSP: research decision log

## 2026-12-10 — Objective and baseline contract

**Author's decision: Priority A.** First find a valid Hamiltonian circuit, then minimize its *actual physical road cost*, then treat processing effort as secondary. Changing the WCS feature weights must not change a road's cost. A* and exact enumeration remain independent references, not assumptions that WCS is necessarily superior.

**Canonical WCS-A contract:** the first initial truth-table row must be `000...0`, with WPN=1 and all weights zero. Subsequent committed WPN updates are multiplicative and accumulate history; zeros remain absorbing unless explicitly configured otherwise. The factor schedule explores geometric growth/shrinkage before optional refinement.

**Previous limitation:** restarting bounded A*-style search for every WCS mask throws away earlier frontier exploration, often incurring much more aggregate work than a single ordinary A* search. A discontinuous TSP cost function does not support monotonic bisection in WPN.

## 2026-12-11 — Reusable frontier proposal

**Hypothesis H1:** sharing the incumbent and frontier across policy probes increases the fraction of graphs with a found tour at a fixed total state-expansion cap.

**Hypothesis H2:** using WCS to reweight expansion priorities can improve route costs without weakening proof, *provided pruning remains based on admissible unweighted bounds*.

**Hypothesis H3:** avoiding construction of the full serialized BGT state DAG substantially reduces the upfront index cost while preserving BGT road-graph integrity and actual route costs.

**Implementation:** introduced `online_wcs.py`, `benchmark_online.py`, tests, a cost-first comparison and a roads-only lazy BGT mode. Canonical `combinatorial.py` and previous restart-based experiment remain untouched. The online truth-table evaluations are temporally confounded: every subsequent mask sees a changed frontier. No inference of intrinsic mask quality is justified from these scores alone.

**Results:** See [the benchmark report](WCS_TSP_SHARED_FRONTIER_RESULTS_2026_12_11.md). At cap=20, online WCS found 122/128 feasible tours versus A* 110/128; at cap=80, A* recovered 128/128 exact optima versus WCS 127/128. Shuffled-mask schedules sometimes performed better than ordered WCS. Therefore **H1 has preliminary support under this synthetic graph distribution and selected budgets, H2 is not established as a general route-quality advantage, and H3 was confirmed by a paired representation ablation** (about 22.66 ms to 1.19 ms BGT index construction; identical search outputs).

**Open question:** Are tight-budget improvements due to the WCS factor rule, simply changing priorities, or temporal order of exploration? Future experiments must isolate these explanations and compare equal CPU-time budgets as well as equal state-expansion budgets.

## Publication and reproducibility

Keep source, benchmark scripts, Markdown methodology, report and machine-readable results in the **existing** GitHub repository `JosueAmaral15/binary-search`; no Google Drive backup is required for this iteration. Experiments run locally and do not depend on GitHub Actions or GitHub Pages. The WCS development branch is the integration target until a separate decision is made about merging into `main`.
