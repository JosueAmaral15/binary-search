"""Reproducible regression and randomized property tests of adaptive WCS-A."""
import math
import unittest
import numpy as np
from math_toolkit.binary_search.combinatorial import WeightCombinationSearch
from math_toolkit.binary_search.wpn_controller import WPNController


def solver(**options):
    return WeightCombinationSearch(weight_mode='A', max_iter=5, tolerance=1e-10,
                                   early_stopping=False, adaptive_sampling=False,
                                   parallel=False, use_numba=False, **options)


class AdaptiveControllerTests(unittest.TestCase):
    def test_first_cycle_default_one_binary(self):
        s=solver()
        w,table=s.find_optimal_weights([4,7],19,max_iter=1,return_truth_table=True)
        rows=table.to_dict('records') if hasattr(table,'to_dict') else table
        self.assertEqual(len(rows),4)
        self.assertEqual([r['result'] for r in rows],[0,7,4,11])
        self.assertEqual(s.history['wpn_evolution'],[1.0])
        np.testing.assert_array_equal(w,[1,1])
        self.assertEqual(s.history['stop_reason'],'max_iter')

    def test_positive_two_steps(self):
        s=solver()
        w=s.find_optimal_weights([4,7],19)
        self.assertAlmostEqual(float(np.dot([4,7],w)),19,delta=1e-10)
        self.assertTrue(s.history['converged'])
        self.assertEqual(s.history['cycles'],[1,2,3])
        self.assertEqual(s.history['wpn_evolution'][0],1)
        self.assertTrue(any(p['stage']=='bisection' for p in s.history['wpn_trials']))

    def test_negative_target_flag(self):
        standard=solver()
        w=standard.find_optimal_weights([4,7],-100)
        self.assertGreaterEqual(float(np.dot([4,7],w)),-1e-10)
        self.assertFalse(standard.history['converged'])
        extended=solver(allow_negative_wpn=True)
        w=extended.find_optimal_weights([4,7],-100)
        self.assertAlmostEqual(float(np.dot([4,7],w)),-100,places=8)
        self.assertTrue(any(q<0 for q in extended.history['wpn_evolution']))

    def test_negative_coefficients_no_sign_flip_needed(self):
        s=solver()
        w=s.find_optimal_weights([-4,-7],-100)
        self.assertAlmostEqual(float(np.dot([-4,-7],w)),-100,places=8)
        self.assertTrue(all(q>0 for q in s.history['wpn_evolution']))

    def test_mixed_coefficients_negative_target(self):
        s=solver()
        w=s.find_optimal_weights([5,-9],-20)
        self.assertAlmostEqual(float(np.dot([5,-9],w)),-20,places=8)
        self.assertEqual(w[0],0)

    def test_mixed_coefficients_positive_target(self):
        s=solver()
        w=s.find_optimal_weights([-7,14,23],28)
        self.assertAlmostEqual(float(np.dot([-7,14,23],w)),28,places=9)

    def test_zero_target_when_possible(self):
        s=solver()
        w=s.find_optimal_weights([4,-4],0)
        self.assertAlmostEqual(float(np.dot([4,-4],w)),0)
        self.assertEqual(s.history['cycles'],[1])

    def test_zero_target_exact_zero_first_row(self):
        # Now required by the mathematical specification: the 00 row is valid.
        s=solver()
        s.tolerance=0.0
        w, table=s.find_optimal_weights([4,7],0,return_truth_table=True)
        self.assertTrue(s.history['converged'])
        np.testing.assert_array_equal(w,[0,0])
        rows=table.to_dict('records') if hasattr(table,'to_dict') else table
        self.assertEqual(rows[0]['result'],0)
        self.assertEqual(rows[0]['mask'],'00')
        self.assertTrue(rows[0]['accepted'])

    def test_weight_zero_locked_across_iterations(self):
        s=solver(allow_negative_wpn=True)
        w,table=s.find_optimal_weights([4,7],-100,return_truth_table=True)
        rows=table.to_dict('records') if hasattr(table,'to_dict') else table
        zero_indices=np.flatnonzero(rows[[i for i,r in enumerate(rows) if r['cycle']==1 and r['is_winner']][0]]['weights_after']==0)
        for cycle in (r for r in s.history['cycle_details'] if r['cycle']>1):
            for i in zero_indices:
                self.assertEqual(cycle['weights_after'][i],0)

    def test_late_init_optional_independent(self):
        s=solver(late_initialization=True,allow_negative_wpn=True)
        w=s.find_optimal_weights([4,7],-100)
        self.assertAlmostEqual(float(np.dot([4,7],w)),-100,places=8)
        self.assertTrue(s.history['late_initialization'])
        self.assertTrue(s.history['allow_negative_wpn'])

    def test_filter_preserves_original_order(self):
        c=[23,-7,14,-12,5]
        s=solver(index_filtering=True,allow_negative_wpn=True)
        w=s.find_optimal_weights(c,28)
        self.assertAlmostEqual(float(np.dot(c,w)),s.history['best_result'],places=8)
        self.assertTrue(s.history['filtering_history'])

    def test_filter_fallback_never_reactivates_default_zero(self):
        c=[23,-7,14,-12,5,6,10,9]
        s=solver(index_filtering=True,allow_negative_wpn=True)
        w=s.find_optimal_weights(c,28)
        self.assertAlmostEqual(float(np.dot(c,w)),s.history['best_result'],places=9)
        for row in s.history['filtering_history'][1:]:
            self.assertTrue(all(0<=i<len(c) for i in row['index_filtered']))

    def test_geometric_mode_distinct(self):
        s=solver(wpn_strategy='geometric')
        w=s.find_optimal_weights([4,7],19)
        self.assertAlmostEqual(float(np.dot([4,7],w)),s.history['best_result'],places=9)
        self.assertEqual(s.history['wpn_evolution'][0],1)
        self.assertTrue(all(math.log2(abs(q)).is_integer() for q in s.history['wpn_evolution']))

    def test_mode_B_legacy_works(self):
        s=WeightCombinationSearch(weight_mode='B',max_iter=5,
                                  parallel=False,use_numba=False,adaptive_sampling=False)
        w=s.find_optimal_weights([4,7],19)
        self.assertAlmostEqual(float(np.dot([4,7],w)),s.history['best_result'],places=9)

    def test_old_controller_legacy_works(self):
        s=solver(wpn_strategy='legacy')
        w=s.find_optimal_weights([4,7],19)
        self.assertAlmostEqual(float(np.dot([4,7],w)),s.history['best_result'],places=9)

    def test_bounds_prevent_unbounded_factor(self):
        # The factor cap does NOT cap the accumulated weight over many cycles.
        s=solver(max_factor_abs=8,allow_negative_wpn=True)
        w=s.find_optimal_weights([4,7],-100,max_iter=2)
        self.assertTrue(all(abs(q)<=8 for q in s.history['wpn_evolution']))
        self.assertFalse(s.history['converged'])
        self.assertGreater(abs(float(np.dot([4,7],w))+100),1e-8)

    def test_trace_candidate_evaluation(self):
        s=solver(index_filtering=True,allow_negative_wpn=True)
        c=np.array([10,23,-12,5,14],float)
        w,table=s.find_optimal_weights(c,28,return_truth_table=True)
        rows=table.to_dict('records') if hasattr(table,'to_dict') else table
        for r in rows:
            if r['weights_after'] is None:
                continue
            # Sorted working order when index filtering is enabled.
            wc=np.sort(c)
            self.assertAlmostEqual(float(np.dot(wc,r['weights_after'])),r['result'],places=8)
        self.assertAlmostEqual(float(np.dot(c,w)),s.history['best_result'],places=8)

    def test_controller_slope_changes_direction(self):
        ctl=WPNController()
        # R(q)= -5q, target=-20 -> q=4, despite negative residual.
        p=ctl.proposals_for_mask(mask=[1],r0=-5,slope=-5,target=-20)[0]
        self.assertAlmostEqual(p.q,4)
        self.assertGreater(p.probes,0)
        p=ctl.proposals_for_mask(mask=[1],r0=5,slope=5,target=-20)[0]
        self.assertGreater(p.q,0)
        self.assertLessEqual(p.q,1)

    def test_negative_bounds_and_zero(self):
        ctl=WPNController(allow_negative_wpn=True,q_bounds=(-8,8))
        self.assertFalse(ctl.allowed(0))
        self.assertTrue(ctl.allowed(-4))
        self.assertFalse(ctl.allowed(-20))
        self.assertTrue(ctl.allowed(.5))
        self.assertFalse(WPNController().allowed(-1))

    def test_randomized_consistency_properties(self):
        rng=np.random.default_rng(20261105)
        for n in (2,3,4,6):
            for iteration in range(26):
                c=rng.integers(-10,11,size=n).astype(float)
                if not c.any(): c[0]=1
                t=float(rng.integers(-150,151))
                neg=bool(iteration%2)
                filt=bool(iteration%3==0)
                s=solver(index_filtering=filt,allow_negative_wpn=neg)
                w=s.find_optimal_weights(c,t)
                self.assertTrue(np.all(np.isfinite(w)))
                self.assertAlmostEqual(float(np.dot(c,w)),s.history['best_result'],delta=1e-7)
                self.assertAlmostEqual(abs(float(np.dot(c,w))-t),s.history['best_error'],delta=1e-7)
                if s.history['wpn_evolution']:
                    self.assertEqual(s.history['wpn_evolution'][0],1)
                if not neg:
                    self.assertTrue(all(q>0 for q in s.history['wpn_evolution']))
                for row in s.history['cycle_details']:
                    if row['cycle']>1:
                        for before,after in zip(row['weights_before'],row['weights_after']):
                            if before==0:
                                self.assertEqual(after,0)

    def test_tiny_nonzero_coefficients_are_valid(self):
        # The original np.allclose(...,0) rejected small but nonzero inputs.
        s=solver()
        s.tolerance=0.0  # Absolute tolerance 1e-10 would accept the zero baseline.
        w=s.find_optimal_weights([1e-12, 0],1e-12)
        self.assertAlmostEqual(float(np.dot([1e-12,0],w)),1e-12,places=20)

    def test_validation(self):
        for opt in ({'allow_negative_wpn':'yes'}, {'wpn_strategy':'unknown'},
                    {'min_factor_abs':0}, {'max_factor_abs':1},
                    {'bisection_steps':0}):
            with self.assertRaises(ValueError): solver(**opt)

    def test_sign_inversion_can_reverse_twice(self):
        s=solver(allow_negative_wpn=True)
        w=np.array([-3.,0.])
        mask=np.array([True,True])
        np.testing.assert_allclose(s._candidate_weights(w,mask,-2.,None),[6.,0.])

    def test_analytical_bound_when_factors_restricted(self):
        ctl=WPNController(allow_negative_wpn=True,q_bounds=(.125,4))
        p=ctl.proposals_for_mask(mask=[1],r0=2,slope=2,target=100)[0]
        self.assertAlmostEqual(p.q,4)
        self.assertAlmostEqual(p.estimated_result,8)

if __name__=='__main__':
    unittest.main()
