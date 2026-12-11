"""Regression and mathematical invariants for the shared-frontier research adapter."""
import unittest
from math import inf

from adapter_legacy import prepare_index, bounded_astar
from benchmark import generate_case
from online_wcs import (OnlineWCSConfig, SharedFrontier, run_equal_budget_astar,
                        run_online_wcs, prepare_online_index)
from src.experiment import exact_reference


class OnlineWCSTests(unittest.TestCase):
    def setUp(self):
        self.adj = {
            'A': {'B': 3, 'C': 12, 'D': 6},
            'B': {'A': 8, 'C': 3, 'D': 9},
            'C': {'A': 3, 'B': 8, 'D': 3},
            'D': {'A': 3, 'B': 5, 'C': 4},
        }
        self.index = prepare_index(self.adj)

    def cfg(self, **kwargs):
        return OnlineWCSConfig(total_expansions=35, slice_expansions=2,
                               geometric_steps=2, update_backend='python', **kwargs)

    def test_zero_mask_is_first_and_q_is_one(self):
        result = run_online_wcs(self.index, self.cfg())
        self.assertEqual(result['trace'][0]['mask'], '000')
        self.assertEqual(result['trace'][0]['weights'], [0., 0., 0.])
        self.assertEqual(result['trace'][0]['q'], 1.)
        self.assertEqual([r['mask'] for r in result['trace'][:8]],
                         ['000', '001', '010', '011', '100', '101', '110', '111'])
        self.assertEqual(result['cycles'][0]['probes'], 8)

    def test_weighted_search_preserves_physical_road_costs(self):
        result = run_online_wcs(self.index, self.cfg())
        self.assertIsNotNone(result['route'])
        route = result['route']
        self.assertEqual(len(route), len(self.adj) + 1)
        self.assertEqual(route[0], route[-1])
        self.assertEqual(len(set(route[:-1])), len(self.adj))
        self.assertEqual(result['cost'], sum(self.adj[a][b] for a,b in zip(route, route[1:])))

    def test_budget_is_global_not_per_probe(self):
        cfg = OnlineWCSConfig(total_expansions=7, slice_expansions=2, max_segments=8)
        result = run_online_wcs(self.index, cfg)
        self.assertLessEqual(result['expansions'], 7)
        self.assertEqual(result['expansions'], sum(x['expansions'] for x in result['trace']))
        self.assertEqual(result['trace'][0]['mask'], '000')
        self.assertEqual(len([x for x in result['trace'] if x['phase']=='initial_truth_table']),8)

    def test_fixed_weights_same_search_as_bounded_astar(self):
        for seed in range(10):
            idx = prepare_index(generate_case(7, 2026121100 + seed, seed % 2 == 0))
            for cap in (7, 13, 40):
                eq = run_equal_budget_astar(idx, cap)
                ref = bounded_astar(idx, (0., 0., 0.), cap)
                self.assertEqual(eq['cost'], ref.physical_cost if ref.route else None)
                # The shared frontier can certify a result at the budget boundary
                # by scanning all remaining admissible lower bounds. The
                # legacy implementation only certified when its heap was empty.
                if ref.optimal_certified:
                    self.assertTrue(eq['certified'])
                self.assertEqual(eq['expansions'], ref.expanded)

    def test_exact_optimum_without_budget_limit(self):
        for n in (5,6,7,8):
            for sparse in (False, True):
                idx = prepare_index(generate_case(n, 2026121100 + 10*n + int(sparse), sparse))
                oracle = exact_reference(idx.decoded_roads, 'A', max_cities=8)['cost']
                candidate = run_online_wcs(idx, OnlineWCSConfig(total_expansions=2000, slice_expansions=3))
                self.assertEqual(candidate['cost'], oracle)
                self.assertTrue(candidate['certified'])

    def test_cost_monotonic_and_proof_not_inferred_from_weighted_priority(self):
        idx = prepare_index(generate_case(8, 2099, False))
        engine = SharedFrontier(idx)
        previous = inf
        for w in [(0.,0.,0.),(0.,8.,0.),(4.,1.,2.),(0.,0.,0.)]:
            engine.slice(w, 3)
            self.assertLessEqual(engine.best_cost, previous)
            previous = engine.best_cost
        if engine.certified():
            self.assertEqual(engine.best_cost, exact_reference(idx.decoded_roads,'A',max_cities=8)['cost'])

    def test_zero_lock_is_not_bypassed(self):
        r = run_online_wcs(self.index, self.cfg())
        # After the first table the selected weights can only remain zero or
        # change by multiplication of the already active coordinates.
        start = r['cycles'][0]['weights']
        for cycle in r['cycles'][1:]:
            for a,b in zip(start,cycle['weights']):
                if a == 0:
                    self.assertEqual(b,0.)

    def test_road_only_lazy_states_equivalent_to_full_BGT_state_DAG(self):
        for sparse in (True,False):
            adj = generate_case(7, 9911+int(sparse), sparse)
            full = prepare_index(adj, use_bgt_state_index=True)
            lazy = prepare_index(adj, use_bgt_state_index=False)
            c=OnlineWCSConfig(total_expansions=150)
            a=run_online_wcs(full,c)
            b=run_online_wcs(lazy,c)
            self.assertEqual((a['cost'],a['certified'],a['expansions']),
                             (b['cost'],b['certified'],b['expansions']))
            self.assertGreater(full.state_vertices,0)
            self.assertEqual(lazy.state_vertices,0)
            self.assertEqual(full.decoded_roads,lazy.decoded_roads)

    def test_seed_reproducibility(self):
        x=run_online_wcs(self.index,self.cfg(),randomize_masks=True)
        y=run_online_wcs(self.index,self.cfg(),randomize_masks=True)
        self.assertEqual([(t['q'], t['mask'], t['best_cost']) for t in x['trace']],
                         [(t['q'], t['mask'], t['best_cost']) for t in y['trace']])

    def test_infeasible_certification(self):
        idx=prepare_index({'A':{'B':1}, 'B':{'C':1}, 'C':{}},use_bgt_state_index=False)
        r=run_online_wcs(idx,self.cfg())
        self.assertIsNone(r['route'])
        self.assertTrue(r['certified'])

    def test_bad_config_and_budget(self):
        with self.assertRaises(ValueError): OnlineWCSConfig(total_expansions=0)
        with self.assertRaises(ValueError): OnlineWCSConfig(slice_expansions=0)
        with self.assertRaises(ValueError): OnlineWCSConfig(max_segments=7)
        with self.assertRaises(ValueError): SharedFrontier(self.index).slice((0.,0.,0.), -1)

    def test_new_lazy_index_helper_preserves_bgt_roads(self):
        idx=prepare_online_index(self.adj)
        self.assertEqual(idx.state_vertices,0)
        self.assertEqual(idx.decoded_roads,self.adj)
        self.assertTrue(len(idx.encoded_roads)>0)
        full=prepare_online_index(self.adj,precompute_state_dag=True)
        self.assertGreater(full.state_vertices,0)

    def test_proof_certificates_against_exact_oracle_on_random_graphs(self):
        for n in (5,6,7,8):
            for sparse in (False,True):
                for case in range(8):
                    idx=prepare_online_index(generate_case(n,27000+n*100+case,sparse))
                    result=run_online_wcs(idx,OnlineWCSConfig(total_expansions=38,slice_expansions=2))
                    oracle=exact_reference(idx.decoded_roads,'A',max_cities=8)['cost']
                    self.assertTrue(result['cost'] is None or result['cost']>=oracle-1e-9)
                    if result['certified']:
                        self.assertEqual(result['cost'],oracle)

    def test_module_backend_parity(self):
        try: import numpy
        except ImportError: self.skipTest('NumPy required for module backend')
        c=OnlineWCSConfig(total_expansions=80,update_backend='python')
        d=OnlineWCSConfig(total_expansions=80,update_backend='module')
        a=run_online_wcs(self.index,c)
        b=run_online_wcs(self.index,d)
        self.assertEqual((a['route'],a['weights']), (b['route'],b['weights']))


if __name__=='__main__': unittest.main()
