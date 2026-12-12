"""Controlled frontier-snapshot ablation for WCS-A-guided directed TSP.

All eight masks act on INDEPENDENT forks of the SAME bounded A* frontier.
This removes the temporal confound in run_online_wcs. It is an *offline*
counterfactual experiment, NOT a production mask selector: choosing the best
trial by observing its outcome consumes all trial expansions, not just the
winning trial. An equal-total-expansion A* comparator makes that cost visible.

This module intentionally does not change WPNController, SharedFrontier,
physical road costs, or BGT2 serialization semantics.
"""
from __future__ import annotations

from copy import copy
from dataclasses import asdict, dataclass
from itertools import product
from math import inf, isfinite
from random import Random
from typing import Any, Iterable

from adapter_legacy import WCSUpdateAdapter
from online_wcs import SharedFrontier
from progressive_tsp import ProgressiveTSPConfig, valid_result


MASKS: tuple[tuple[int, ...], ...] = tuple(
    tuple(i for i, bit in enumerate(bits) if bit)
    for bits in product((0, 1), repeat=3)
)


def mask_label(mask: tuple[int, ...]) -> str:
    return ''.join('1' if i in mask else '0' for i in range(3))


@dataclass(frozen=True)
class SnapshotConfig:
    prefix_expansions: int = 4
    trial_expansions: int = 8
    phase: str = 'initial'  # initial, multiply, zero_locked
    factor: float = 2.0
    mask_seed: int = 20261212

    def __post_init__(self) -> None:
        if self.prefix_expansions < 0 or self.trial_expansions <= 0:
            raise ValueError('Snapshot and trial budgets must be nonnegative/positive')
        if self.phase not in ('initial', 'multiply', 'zero_locked'):
            raise ValueError('Unknown WCS-A phase')
        if not isfinite(self.factor) or self.factor <= 0:
            raise ValueError('Only finite positive exploratory WPN factors are allowed')
        if self.phase == 'initial' and self.factor != 2.0:
            raise ValueError('Initial WPN is fixed at 1; factor is unused and must stay default')


def fork_frontier(original: SharedFrontier) -> SharedFrontier:
    """Copy mutable search state; BGT2 road index is shared read-only.

    _Node objects are frozen. Queue and dominance map are copied separately;
    each trial can change priorities, incumbents and counters independently.
    """
    trial = copy(original)
    trial.frontier = list(original.frontier)
    trial.best_g = dict(original.best_g)
    return trial


def frozen_state_signature(frontier: SharedFrontier) -> tuple:
    """Stable search-state fingerprint without wall-clock or object identities."""
    return (
        tuple(sorted((node.path, node.mask, node.g, node.features, node.seq)
                     for _, _, node in frontier.frontier)),
        tuple(sorted(frontier.best_g.items())),
        frontier.best_cost, frontier.best_route, frontier.expansions,
        frontier.generated, frontier.deepest, frontier._seq,
    )


def candidate_weights(config: SnapshotConfig, mask: tuple[int, ...]) -> tuple[float, float, float]:
    """Use exact existing WCS-A initialization/multiplication semantics."""
    updater = WCSUpdateAdapter(ProgressiveTSPConfig(update_backend='python').adapter_config())
    if config.phase == 'initial':
        return updater.initial(mask)  # q=1; first mask 000 gives (0,0,0).
    base = ((1.0, 0.0, 1.0) if config.phase == 'zero_locked'
            else (1.0, 1.0, 1.0))
    return updater.update(base, mask, config.factor)


def _trial(frontier: SharedFrontier, weights: tuple[float, float, float],
           budget: int) -> dict[str, Any]:
    clone = fork_frontier(frontier)
    base_priority = clone.priority_evaluations
    phase = clone.slice(weights, budget)
    verified = clone.result(0.0)
    if not valid_result(verified, clone.index):
        raise AssertionError('Invalid Hamiltonian path, cost, or certificate')
    return dict(route=list(phase.route) if phase.route is not None else None,
                cost=phase.best_cost, expansions=phase.expansions,
                generated=phase.generated, deepest=phase.deepest,
                new_best_cost=phase.new_best_cost,
                certified=phase.certified,
                priority_evaluations=clone.priority_evaluations - base_priority,
                frontier=phase.front_size)


def _rank(mask: str, outcome: dict[str, Any]) -> tuple:
    """Priority A for counterfactual outcomes, with a provisional depth fallback."""
    if outcome['route'] is not None:
        return (0, outcome['cost'], outcome['expansions'], outcome['generated'], mask)
    return (1, -outcome['deepest'], outcome['expansions'], outcome['generated'], mask)


def assess_snapshot(index, config: SnapshotConfig,
                    *, mask_order: Iterable[tuple[int, ...]] | None = None) -> dict[str, Any]:
    """Every mask receives the identical (zero-weight A*) starting frontier.

    Evaluation cost is SUM(trial expansions), not just the selected trial.
    The best mask is only a retrospective oracle-of-trials upper bound on
    what candidate selection could attain for this ONE snapshot; it cannot
    be compared to free A* without including every trial's cost.
    """
    base = SharedFrontier(index)
    base.slice((0.0, 0.0, 0.0), config.prefix_expansions)
    signature = frozen_state_signature(base)

    masks = list(MASKS) if mask_order is None else list(mask_order)
    if len(masks) != 8 or set(masks) != set(MASKS) or masks[0] != MASKS[0]:
        raise ValueError('Order must start with 000 and contain every other mask once')
    rows = {}
    for mask in masks:
        key = mask_label(mask)
        weights = candidate_weights(config, mask)
        rows[key] = dict(mask=key, weights=list(weights),
                         **_trial(base, weights, config.trial_expansions))
        if frozen_state_signature(base) != signature:
            raise AssertionError('Trial mutated the original starting snapshot')

    # A* at the *single-trial* budget and at the sum of ALL actual probes.
    # Both baselines start at the same snapshot as every WCS mask.
    astar_single = _trial(base, (0.0, 0.0, 0.0), config.trial_expansions)
    total_trial_expansions = sum(v['expansions'] for v in rows.values())
    astar_total = _trial(base, (0.0, 0.0, 0.0), total_trial_expansions)
    if frozen_state_signature(base) != signature:
        raise AssertionError('Comparator mutated the starting snapshot')
    best_key = min(rows, key=lambda key: _rank(key, rows[key]))

    return dict(config=asdict(config), snapshot_signature=repr(signature),
                snapshot_expansions=base.expansions,
                snapshot_cost=base.best_cost if base.best_route else None,
                first_mask='000', initial_wpn=1.0,
                best_mask=best_key, best=rows[best_key],
                candidates=rows, astar_single=astar_single,
                astar_total=astar_total,
                trial_expansions=total_trial_expansions,
                total_work_expansions=base.expansions + total_trial_expansions,
                neutral_mask='000',
                neutral=rows['000'],
                oracle_used=False)


def shuffle_masks(seed: int) -> list[tuple[int, ...]]:
    """Shuffle candidate *evaluation order*, keeping the initial 000 first."""
    tail = list(MASKS[1:]); Random(seed).shuffle(tail)
    return [MASKS[0], *tail]
