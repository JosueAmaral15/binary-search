"""Experimental WCS-A-guided single-frontier branch-and-bound for directed TSP.

Unlike the older multi-restart adapter, all mask/WPN probes share ONE frontier,
state-dominance map and incumbent route. WCS modifies EXPANSION ORDER only:
physical edge costs, admissible lower bounds and proof criteria are untouched.

The first policy evaluation is mask 000, WPN=1 and weights all zero.
An online probe is a *slice of the common search*, NOT an independent WCS-A
truth-table evaluation. Its mask scores depend on their temporal order; the
scientific report explicitly treats them as exploratory, not causal estimates.
"""
from __future__ import annotations

from dataclasses import dataclass
from heapq import heapify, heappop, heappush
from itertools import product
from math import inf, isfinite
from random import Random
from time import perf_counter
from typing import Any

from adapter_legacy import (
    BGTStateIndex, SearchResult, WCSUpdateAdapter, lower_bound, masks_for,
    prepare_index,
    state_features,
)
from progressive_tsp import ProgressiveTSPConfig, factor_schedule, valid_result


def prepare_online_index(adj_or_blob, *, origin: str = 'A', max_cities: int = 10,
                         precompute_state_dag: bool = False) -> BGTStateIndex:
    """Recommended fast index: always round-trip road topology through BGT2.

    By default, state transitions are derived lazily from decoded BGT roads.
    Set precompute_state_dag=True for comparisons against serialized BGT2
    state DAGs; the resulting tours and expansion behavior are identical.
    """
    return prepare_index(adj_or_blob, origin=origin, max_cities=max_cities,
                         use_bgt_state_index=precompute_state_dag)


@dataclass(frozen=True)
class _Node:
    path: tuple[str, ...]
    mask: int
    g: float
    features: tuple[float, float, float]
    seq: int

    @property
    def bound(self) -> float:
        return self.g + self.features[0]


@dataclass(frozen=True)
class PhaseResult:
    expansions: int
    generated: int
    deepest: int
    new_deepest: int
    new_best_cost: float | None
    best_cost: float | None
    route: tuple[str, ...] | None
    certified: bool
    front_size: int


class SharedFrontier:
    """Reweightable best-first queue with safe physical-cost pruning.

    Reusing the queue avoids restarting at the origin for every mask. A state
    with smaller accumulated g dominates a higher-g path ending at the same
    (visited-mask,current-city). Reweighting never discards a state.
    """

    def __init__(self, index: BGTStateIndex, *, tolerance: float = 1e-9):
        if tolerance < 0 or not isfinite(tolerance):
            raise ValueError('Invalid numeric tolerance')
        self.index, self.tol = index, tolerance
        self.frontier: list[tuple[float, int, _Node]] = []
        self.best_g: dict[tuple[int, str], float] = {}
        self.best_cost = inf
        self.best_route: tuple[str, ...] | None = None
        self.expansions = 0
        self.generated = 0
        self.reprioritizations = 0
        self.priority_evaluations = 0
        self.max_open = 0
        self.deepest = 1
        self._seq = 0
        start_mask = index.bit[index.origin]
        h = lower_bound(index, start_mask, index.origin)
        if isfinite(h):
            node = _Node((index.origin,), start_mask, 0.0,
                         state_features(index, start_mask, index.origin, 0.0), 0)
            self.frontier.append((node.bound, 0, node))
            self.best_g[(start_mask, index.origin)] = 0.0
            self.generated = 1
            self.priority_evaluations = 1
            self.max_open = 1

    def _stale(self, node: _Node) -> bool:
        return node.g > self.best_g.get((node.mask, node.path[-1]), inf) + self.tol

    def _live(self, node: _Node) -> bool:
        return not self._stale(node) and isfinite(node.bound) and node.bound < self.best_cost - self.tol

    def _priority(self, node: _Node, weights: tuple[float, float, float]) -> float:
        self.priority_evaluations += 1
        return node.bound + sum(w * f for w, f in zip(weights, node.features))

    def _reweight(self, weights: tuple[float, float, float]) -> None:
        if len(weights) != 3 or not all(isfinite(w) for w in weights):
            raise ValueError('Three finite WCS feature weights are required')
        self.reprioritizations += 1
        # Filter only mathematically dominated or already-pruned states.
        self.frontier = [(self._priority(node, weights), node.seq, node)
                         for _, _, node in self.frontier if self._live(node)]
        heapify(self.frontier)

    def certified(self) -> bool:
        # Weighted priority is NOT a proof bound. Proof uses only g+h.
        return not any(self._live(node) for _, _, node in self.frontier)

    def slice(self, weights: tuple[float, float, float], budget: int) -> PhaseResult:
        if budget < 0:
            raise ValueError('Expansion budget must be nonnegative')
        old_cost = self.best_cost
        before_exp, before_gen, before_depth = self.expansions, self.generated, self.deepest
        self._reweight(weights)
        while self.frontier and self.expansions - before_exp < budget:
            _, _, node = heappop(self.frontier)
            if not self._live(node):
                continue
            self.expansions += 1
            self.deepest = max(self.deepest, len(node.path))
            for nxt, road, kind in self.index.successors(node.mask, node.path[-1]):
                if kind == 'return':
                    if node.mask != self.index.full or nxt != self.index.origin:
                        raise AssertionError('Invalid BGT return transition')
                    total = node.g + road
                    self.generated += 1
                    if total < self.best_cost - self.tol:
                        self.best_cost = total
                        self.best_route = node.path + (self.index.origin,)
                    continue
                if kind != 'advance' or nxt == self.index.origin or node.mask & self.index.bit[nxt]:
                    raise AssertionError('Invalid BGT advance transition')
                mask2 = node.mask | self.index.bit[nxt]
                g2 = node.g + road
                features = state_features(self.index, mask2, nxt, road)
                if not isfinite(features[0]) or g2 + features[0] >= self.best_cost - self.tol:
                    continue
                state = mask2, nxt
                if g2 >= self.best_g.get(state, inf) - self.tol:
                    continue
                self.best_g[state] = g2
                self._seq += 1
                child = _Node(node.path + (nxt,), mask2, g2, features, self._seq)
                heappush(self.frontier, (self._priority(child, weights), child.seq, child))
                self.generated += 1
                self.max_open = max(self.max_open, len(self.frontier))
        improved = self.best_route is not None and self.best_cost < old_cost - self.tol
        result = PhaseResult(
            expansions=self.expansions - before_exp,
            generated=self.generated - before_gen,
            deepest=self.deepest,
            new_deepest=max(0, self.deepest - before_depth),
            new_best_cost=self.best_cost if improved else None,
            best_cost=self.best_cost if self.best_route else None,
            route=self.best_route,
            certified=self.certified(),
            front_size=sum(self._live(node) for _, _, node in self.frontier),
        )
        return result

    def result(self, elapsed_ms: float) -> SearchResult:
        certified = self.certified()
        status = ('optimal_certified' if self.best_route and certified else
                  'tour_without_proof' if self.best_route else
                  'infeasible_certified' if certified else 'budget_exhausted')
        r = SearchResult(self.best_route, self.best_cost, self.expansions,
                         self.generated, self.deepest, certified, elapsed_ms, status)
        if not valid_result(r, self.index):
            raise AssertionError('Invalid Hamiltonian tour or physical cost')
        return r


@dataclass(frozen=True)
class OnlineWCSConfig:
    total_expansions: int = 80
    slice_expansions: int = 3
    max_segments: int = 72
    geometric_steps: int = 3
    midpoint_steps: int = 0
    tie_break: str = 'prefer_active'
    allow_negative_wpn: bool = False
    late_initialization: bool = False
    update_backend: str = 'python'
    random_seed: int = 20261211
    tolerance: float = 1e-9

    def __post_init__(self):
        if self.total_expansions < 1 or self.slice_expansions < 1 or self.max_segments < 8:
            raise ValueError('Invalid budget: first truth table requires eight mask slots')
        if self.geometric_steps < 0 or self.geometric_steps > 10 or not 0 <= self.midpoint_steps <= 20:
            raise ValueError('Invalid WPN schedule length')
        if self.tie_break not in ('prefer_zero', 'prefer_active'):
            raise ValueError('Invalid mask tie-breaking policy')
        if self.update_backend not in ('python', 'module', 'auto'):
            raise ValueError('Invalid WCS update backend')
        if self.tolerance < 0 or not isfinite(self.tolerance):
            raise ValueError('Invalid tolerance')

    def wpn_config(self) -> ProgressiveTSPConfig:
        return ProgressiveTSPConfig(
            max_expansions_per_probe=max(1, self.slice_expansions),
            max_candidate_probes=max(8, self.max_segments),
            geometric_steps=self.geometric_steps,
            midpoint_steps=self.midpoint_steps,
            allow_negative_wpn=self.allow_negative_wpn,
            late_initialization=self.late_initialization,
            tie_break=self.tie_break, quality_policy='cost_then_effort',
            update_backend=self.update_backend,
        )


def _phase_rank(result: PhaseResult, mask: tuple[int, ...], tie_break: str) -> tuple:
    # Only *new* physical improvements are attributed to a time-ordered probe.
    # Depth and effort are provisional signals, not a guarantee of route quality.
    preference = len(mask) if tie_break == 'prefer_zero' else -len(mask)
    if result.new_best_cost is not None:
        return (0, result.new_best_cost, result.expansions, result.generated, preference)
    if result.new_deepest:
        return (1, -result.deepest, result.expansions, result.generated, preference)
    return (2, result.expansions, result.generated, preference)


def run_online_wcs(index: BGTStateIndex, config: OnlineWCSConfig,
                   *, randomize_masks: bool = False) -> dict[str, Any]:
    """One frontier; each mask receives at most one bounded expansion slice.

    The first eight rows are deliberately recorded even after early proof, with
    zero expansions and status='already_certified' for unused rows. The initial
    evaluation is therefore an *online* analogue, not the original independent
    truth table of the scalar WCS optimizer.
    """
    t0 = perf_counter()
    frontier = SharedFrontier(index, tolerance=config.tolerance)
    updater = WCSUpdateAdapter(config.wpn_config().adapter_config())
    rng = Random(config.random_seed)
    trace: list[dict[str, Any]] = []
    cycles: list[dict[str, Any]] = []
    weights = (0.0, 0.0, 0.0)
    remaining = config.total_expansions

    def probe(mask: tuple[int, ...], w: tuple[float, float, float], q: float,
              cycle: int, phase: str) -> PhaseResult:
        nonlocal remaining
        room = min(config.slice_expansions, remaining) if remaining > 0 and not frontier.certified() else 0
        result = frontier.slice(w, room)
        remaining -= result.expansions
        trace.append(dict(row=len(trace)+1, cycle=cycle, phase=phase, q=q,
                          mask=''.join(str(int(i in mask)) for i in range(3)),
                          weights=list(w), expansions=result.expansions,
                          generated=result.generated, deepest=result.deepest,
                          new_deepest=result.new_deepest,
                          newly_improved_cost=result.new_best_cost,
                          best_cost=result.best_cost,
                          route=list(result.route) if result.route else None,
                          frontier_size=result.front_size,
                          certified=result.certified,
                          status=('already_certified' if room == 0 and frontier.certified() else
                                  'budget_exhausted' if room == 0 else 'evaluated')))
        return result

    init = []
    masks = [tuple(i for i, b in enumerate(bits) if b) for bits in product((0, 1), repeat=3)]
    if randomize_masks:
        tail = masks[1:]
        rng.shuffle(tail)
        masks = [masks[0]] + tail
    for mask in masks:
        w = updater.initial(mask)
        r = probe(mask, w, 1.0, 1, 'initial_truth_table')
        init.append((r, w, mask))
    winner = min(init, key=lambda candidate: _phase_rank(candidate[0], candidate[2], config.tie_break))
    weights = winner[1]
    initial_mask = ''.join(str(int(i in winner[2])) for i in range(3))
    cycles.append(dict(cycle=1, phase='initial_truth_table', q=1.0,
                       mask=initial_mask, weights=list(weights),
                       best_cost=frontier.best_cost if frontier.best_route else None,
                       probes=8, accepted=True))

    schedule = factor_schedule(config.wpn_config())
    for cyc, (phase, q) in enumerate(schedule, start=2):
        if remaining <= 0 or frontier.certified() or len(trace) >= config.max_segments:
            break
        candidates = masks_for(weights, config.late_initialization)
        if not candidates:
            break  # Genuine absorbing-zero case; the frontier can still be searched.
        if randomize_masks:
            rng.shuffle(candidates)
        before_cost, before_depth = frontier.best_cost, frontier.deepest
        scored = []
        probes_start = len(trace)
        for mask in candidates:
            if remaining <= 0 or frontier.certified() or len(trace) >= config.max_segments:
                break
            w = updater.update(weights, mask, q)
            r = probe(mask, w, q, cyc, phase)
            scored.append((r, w, mask))
        viable = [x for x in scored if x[0].new_best_cost is not None]
        if viable:
            chosen = min(viable, key=lambda x: _phase_rank(x[0], x[2], config.tie_break))
        elif frontier.best_route is None and frontier.deepest > before_depth:
            chosen = min(scored, key=lambda x: _phase_rank(x[0], x[2], config.tie_break))
        else:
            chosen = None
        if chosen is not None and (frontier.best_cost < before_cost - config.tolerance or
                                   (frontier.best_route is None and frontier.deepest > before_depth)):
            weights = chosen[1]
            winner_mask = ''.join(str(int(i in chosen[2])) for i in range(3))
            accepted = True
        else:
            winner_mask, accepted = '', False
        cycles.append(dict(cycle=cyc, phase=phase, q=q, accepted=accepted,
                           mask=winner_mask, weights=list(weights),
                           best_cost=frontier.best_cost if frontier.best_route else None,
                           probes=len(trace)-probes_start))

    # If all-zero initial weights won, the multiplicative WCS variables stay
    # zero. The independent search engine can still complete the frontier at
    # those *same* zero weights without misrepresenting a WPN update.
    if remaining and not frontier.certified():
        r = frontier.slice(weights, remaining)
        remaining -= r.expansions
        trace.append(dict(row=len(trace)+1, cycle=len(cycles)+1,
                          phase='finish_current_frontier', q=None, mask=None,
                          weights=list(weights), expansions=r.expansions,
                          generated=r.generated, deepest=r.deepest,
                          new_deepest=r.new_deepest, newly_improved_cost=r.new_best_cost,
                          best_cost=r.best_cost,
                          route=list(r.route) if r.route else None,
                          frontier_size=r.front_size, certified=r.certified,
                          status='evaluated'))

    elapsed_ms = (perf_counter() - t0) * 1000
    final = frontier.result(elapsed_ms)
    return dict(route=list(final.route) if final.route else None,
                cost=final.physical_cost if final.route else None,
                certified=final.optimal_certified, status=final.status,
                expansions=frontier.expansions, generated=frontier.generated,
                priority_evaluations=frontier.priority_evaluations,
                reprioritizations=frontier.reprioritizations,
                peak_frontier=frontier.max_open,
                elapsed_ms=elapsed_ms, initial_mask=initial_mask,
                weights=list(weights), cycles=cycles, trace=trace,
                shared_frontier=True, oracle_used=False)


def run_equal_budget_astar(index: BGTStateIndex, max_expansions: int) -> dict[str, Any]:
    """Pure zero-weight A* using the SAME reweightable frontier engine.

    This controls engine implementation differences. It makes just one queue
    ordering decision and is run at the same total expansion budget as WCS.
    """
    t0 = perf_counter()
    search = SharedFrontier(index)
    search.slice((0.0, 0.0, 0.0), max_expansions)
    elapsed_ms = (perf_counter() - t0) * 1000
    result = search.result(elapsed_ms)
    return dict(route=list(result.route) if result.route else None,
                cost=result.physical_cost if result.route else None,
                certified=result.optimal_certified,
                expansions=search.expansions, generated=search.generated,
                priority_evaluations=search.priority_evaluations,
                reprioritizations=search.reprioritizations,
                peak_frontier=search.max_open, elapsed_ms=elapsed_ms)
