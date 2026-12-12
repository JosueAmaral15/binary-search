"""Regression tests: true independent snapshots and honest effort accounting."""
import math
import unittest

from online_wcs import SharedFrontier, prepare_online_index
from snapshot_ablation import (MASKS, SnapshotConfig, assess_snapshot,
                               candidate_weights, fork_frontier, frozen_state_signature,
                               mask_label, shuffle_masks)


ADJ = {
    'A': {'B': 2, 'C': 8, 'D': 11},
    'B': {'A': 7, 'C': 1, 'D': 6},
    'C': {'A': 4, 'B': 3, 'D': 2},
    'D': {'A': 3, 'B': 6, 'C': 1},
}


class SnapshotAblationTests(unittest.TestCase):
    def setUp(self):
        self.index = prepare_online_index(ADJ, max_cities=8)

    def test_first_row_is_zero_and_initial_q_one(self):
        self.assertEqual(mask_label(MASKS[0]), '000')
        self.assertEqual(candidate_weights(SnapshotConfig(), MASKS[0]), (0., 0., 0.))
        self.assertEqual(candidate_weights(SnapshotConfig(), MASKS[-1]), (1., 1., 1.))
        row = assess_snapshot(self.index, SnapshotConfig(0, 2))
        self.assertEqual(row['first_mask'], '000')
        self.assertEqual(row['initial_wpn'], 1.)

    def test_multiplication_and_absorbing_zero(self):
        full = SnapshotConfig(phase='multiply', factor=2.)
        locked = SnapshotConfig(phase='zero_locked', factor=2.)
        self.assertEqual(candidate_weights(full, (1,)), (1., 2., 1.))
        self.assertEqual(candidate_weights(locked, (1,)), (1., 0., 1.))
        self.assertEqual(candidate_weights(locked, (0, 1, 2)), (2., 0., 2.))

    def test_fork_keeps_search_mutable_state_isolated(self):
        original = SharedFrontier(self.index)
        original.slice((0., 0., 0.), 2)
        signature = frozen_state_signature(original)
        clone = fork_frontier(original)
        self.assertIs(clone.index, original.index)
        self.assertIsNot(clone.frontier, original.frontier)
        self.assertIsNot(clone.best_g, original.best_g)
        clone.slice((10., 0., 0.), 4)
        self.assertEqual(frozen_state_signature(original), signature)

    def test_every_mask_order_has_identical_counterfactual_results(self):
        cfg = SnapshotConfig(prefix_expansions=1, trial_expansions=4)
        normal = assess_snapshot(self.index, cfg)
        alternate = assess_snapshot(self.index, cfg, mask_order=shuffle_masks(761))
        for name in normal['candidates']:
            self.assertEqual(normal['candidates'][name], alternate['candidates'][name])
        self.assertEqual(normal['best_mask'], alternate['best_mask'])
        self.assertEqual(normal['astar_total'], alternate['astar_total'])

    def test_all_masks_get_identical_predecessor_snapshot(self):
        cfg = SnapshotConfig(prefix_expansions=2, trial_expansions=3)
        result = assess_snapshot(self.index, cfg)
        self.assertEqual(len(result['candidates']), 8)
        self.assertEqual(sum(x['expansions'] for x in result['candidates'].values()),
                         result['trial_expansions'])
        self.assertEqual(result['total_work_expansions'],
                         result['snapshot_expansions']+result['trial_expansions'])
        self.assertLessEqual(result['astar_total']['expansions'], result['trial_expansions'])
        self.assertFalse(result['oracle_used'])

    def test_routes_are_valid_and_costs_physical(self):
        r = assess_snapshot(self.index, SnapshotConfig(0, 12, phase='multiply'))
        for row in [*r['candidates'].values(), r['astar_single'], r['astar_total']]:
            if row['route'] is not None:
                cities = row['route']
                self.assertEqual(cities[0], cities[-1])
                self.assertEqual(len(cities), len(ADJ)+1)
                self.assertEqual(set(cities[:-1]), set(ADJ))
                self.assertAlmostEqual(sum(ADJ[u][v] for u,v in zip(cities,cities[1:])),row['cost'])

    def test_same_weights_yield_same_trial(self):
        row = assess_snapshot(self.index, SnapshotConfig(phase='zero_locked',trial_expansions=5))
        self.assertEqual(row['candidates']['000']['weights'],row['candidates']['010']['weights'])
        self.assertEqual(row['candidates']['000']['cost'],row['candidates']['010']['cost'])
        self.assertEqual(row['candidates']['000']['expansions'],row['candidates']['010']['expansions'])

    def test_first_mask_stays_zero_even_when_order_is_user_supplied(self):
        with self.assertRaises(ValueError):
            assess_snapshot(self.index, SnapshotConfig(), mask_order=list(MASKS[1:])+[MASKS[0]])

    def test_minimal_reproducible_benchmark(self):
        from benchmark_snapshot import run
        summary, cases, rows = run(per_group=1, seed_bases=(20261212,),
                                   prefixes=(0,), budgets=(3,), phases=('initial',))
        self.assertEqual(summary['distinct_graphs'], 8)
        self.assertEqual(summary['cases'], 8)
        self.assertEqual(summary['order_invariance_checks'], 8)
        self.assertEqual(len(rows), 64)
        self.assertTrue(all(x['best_valid'] <= x['astar_total_valid'] or
                            x['best_cost'] is not None for x in cases))

    def test_invalid_configuration_and_mask_order(self):
        for kwargs in ({'prefix_expansions':-1},{'trial_expansions':0},
                       {'phase':'garbage'},{'factor':float('nan')},
                       {'phase':'initial','factor':4}):
            with self.assertRaises(ValueError): SnapshotConfig(**kwargs)
        with self.assertRaises(ValueError):
            assess_snapshot(self.index, SnapshotConfig(), mask_order=[MASKS[0]]*8)

    def test_early_certification_does_not_fabricate_expansions(self):
        row = assess_snapshot(self.index, SnapshotConfig(prefix_expansions=100,trial_expansions=7))
        self.assertTrue(all(v['expansions']==0 for v in row['candidates'].values()))
        self.assertEqual(row['trial_expansions'],0)
        self.assertTrue(row['astar_total']['certified'])

    def test_repeated_run_is_identical(self):
        cfg=SnapshotConfig(prefix_expansions=1,trial_expansions=5,phase='multiply')
        a=assess_snapshot(self.index,cfg); b=assess_snapshot(self.index,cfg)
        self.assertEqual(a,b)


if __name__=='__main__': unittest.main()
