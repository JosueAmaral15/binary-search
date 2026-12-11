"""Contract tests: user-specified progression of WCS-A, 2026-11-06."""
import random
import unittest
import numpy as np
from math_toolkit.binary_search.combinatorial import WeightCombinationSearch


def new_search(**kw):
    return WeightCombinationSearch(
        weight_mode='A', parallel=False, use_numba=False,
        early_stopping=False, adaptive_sampling=False,
        max_iter=15, tolerance=1e-9, **kw)


def rows_of(table):
    return table.to_dict('records') if hasattr(table, 'to_dict') else table


class ProgressiveContract(unittest.TestCase):
    def test_default_policy_and_first_factor(self):
        s=new_search()
        self.assertEqual(s.wpn_strategy,'progressive')
        self.assertEqual(s.initial_wpn,1.0)
        self.assertFalse(s.late_initialization)
        self.assertFalse(s.allow_negative_wpn)

    def test_first_mask_is_zero_then_truth_table(self):
        s=new_search()
        w, table=s.find_optimal_weights([4,7],19,max_iter=1,return_truth_table=True)
        rows=rows_of(table)
        self.assertEqual([r['mask'] for r in rows],['00','01','10','11'])
        self.assertEqual([r['result'] for r in rows],[0,7,4,11])
        self.assertEqual(s.history['wpn_evolution'],[1])
        np.testing.assert_array_equal(rows[0]['weights_before'],[0,0])
        np.testing.assert_array_equal(w,[1,1])
        self.assertTrue(rows[0]['initializing'])
        self.assertFalse(rows[0]['accepted'])

    def test_initial_zero_is_exact_solution_for_zero_target(self):
        s=new_search()
        w,tab=s.find_optimal_weights([9,15,13],0,tolerance=0,return_truth_table=True)
        np.testing.assert_array_equal(w,[0,0,0])
        self.assertEqual(s.history['best_result'],0)
        self.assertTrue(s.history['converged'])
        self.assertEqual(rows_of(tab)[0]['mask'],'000')
        self.assertTrue(rows_of(tab)[0]['accepted'])
        self.assertEqual(len(s.history['wpn_trials']),1)

    def test_all_zero_coefficients_for_zero_target(self):
        s=new_search()
        w=s.find_optimal_weights([0,0,0],0)
        np.testing.assert_array_equal(w,[0,0,0])
        self.assertTrue(s.history['converged'])

    def test_zero_coefficient_mask_cannot_win_nonzero_initialization(self):
        s=new_search(allow_negative_wpn=True)
        w=s.find_optimal_weights([-8,-11,-9,-13,0,-4],10,max_iter=12)
        first=s.history['cycle_details'][0]['weights_after']
        self.assertTrue(any(a != 0 and x != 0 for a,x in zip([-8,-11,-9,-13,0,-4], first)))
        self.assertAlmostEqual(np.dot([-8,-11,-9,-13,0,-4],w),10,delta=1e-9)

    def test_bounded_geometric_factor_can_repeat(self):
        s=new_search(wpn_bounds=(0.5,2.0),max_factor_abs=8.0)
        w=s.find_optimal_weights([4,7,3],777,max_iter=12)
        self.assertTrue(s.history['converged'])
        self.assertAlmostEqual(np.dot([4,7,3],w),777,delta=1e-9)
        self.assertGreaterEqual(s.history['wpn_evolution'].count(2.0),2)

    def test_growth_is_committed_before_refinement(self):
        s=new_search()
        w=s.find_optimal_weights([4,7],19)
        d=s.history['cycle_details']
        self.assertEqual([r['mask'] for r in d[:2]],['11','01'])
        self.assertEqual([r['wpn'] for r in d[:2]],[1,2])
        self.assertEqual([r['result'] for r in d[:2]],[11,18])
        self.assertEqual(d[-1]['cycle'],3)
        self.assertAlmostEqual(np.dot([4,7],w),19,delta=1e-9)
        self.assertIn(4.0,[p['wpn'] for p in s.history['wpn_trials']])
        self.assertTrue(any(p['stage']=='bisection' for p in s.history['wpn_trials']))

    def test_geometric_1_2_4_committed(self):
        s=new_search()
        w=s.find_optimal_weights([13,9,1,1,4],111)
        self.assertEqual(s.history['wpn_evolution'][:3],[1,2,4])
        self.assertEqual([r['result'] for r in s.history['cycle_details'][:3]],[28,56,110])
        self.assertAlmostEqual(np.dot([13,9,1,1,4],w),111,delta=1e-9)

    def test_decay_1_half_quarter(self):
        s=new_search()
        w=s.find_optimal_weights([4,7],.1)
        self.assertEqual(s.history['wpn_evolution'][:4],[1,.5,.25,.125])
        self.assertAlmostEqual(np.dot([4,7],w),.1,delta=1e-9)

    def test_negative_factor_opt_in(self):
        s=new_search(allow_negative_wpn=True)
        w=s.find_optimal_weights([4,7],-100)
        self.assertEqual(s.history['wpn_evolution'][:4],[1,-1,2,4])
        self.assertAlmostEqual(np.dot([4,7],w),-100,delta=1e-9)
        self.assertTrue(any(row['stage'].startswith('geometric_negative') for row in s.history['wpn_trials']))

    def test_negative_off_does_not_flip_sign(self):
        s=new_search()
        w=s.find_optimal_weights([4,7],-100)
        self.assertGreaterEqual(np.dot([4,7],w),0)
        self.assertFalse(s.history['converged'])
        self.assertTrue(all(q>0 for q in s.history['wpn_evolution']))

    def test_negative_small_magnitude_can_be_reached(self):
        s=new_search(allow_negative_wpn=True)
        w=s.find_optimal_weights([4,7],-2)
        self.assertAlmostEqual(np.dot([4,7],w),-2,delta=1e-9)

    def test_zeros_are_absorbing_after_initialization(self):
        s=new_search()
        w=s.find_optimal_weights([12,-7,4,9],14.8)
        self.assertEqual(s.history['cycle_details'][0]['weights_after'][2],0)
        self.assertEqual(w[2],0)
        for d in s.history['cycle_details'][1:]:
            self.assertEqual(d['weights_after'][2],0)

    def test_initialization_late_opt_in(self):
        s=new_search(late_initialization=True)
        w=s.find_optimal_weights([4,7],19)
        self.assertTrue(s.history['late_initialization'])
        self.assertAlmostEqual(np.dot([4,7],w),19,delta=1e-9)

    def test_trial_baseline_frozen_before_one_commit(self):
        s=new_search()
        w,tab=s.find_optimal_weights([4,7],19,return_truth_table=True)
        for c in (2,3):
            sub=[r for r in rows_of(tab) if r['cycle']==c]
            frozen=sub[0]['weights_before']
            for row in sub:
                np.testing.assert_array_equal(frozen,row['weights_before'])

    def test_every_accepted_update_is_multiplicative(self):
        s=new_search(allow_negative_wpn=True)
        s.find_optimal_weights([4,7],-100)
        for d in s.history['cycle_details'][1:]:
            for before,after,bit in zip(d['weights_before'],d['weights_after'],d['mask']):
                self.assertAlmostEqual(after,before*(d['wpn'] if bit=='1' else 1),places=11)

    def test_every_truth_table_row_reconstructs_result(self):
        s=new_search()
        _,tbl=s.find_optimal_weights([4,7],19,return_truth_table=True)
        for row in rows_of(tbl):
            self.assertAlmostEqual(np.dot([4,7],row['weights_after']),row['result'],places=9)

    def test_bounded_factor_does_not_skip_to_unbounded_exact_root(self):
        s=new_search(wpn_bounds=(0.5,2.0),max_factor_abs=8.0)
        w=s.find_optimal_weights([4,7,3],777,max_iter=5)
        self.assertTrue(all(.5<=q<=2 for q in s.history['wpn_evolution']))
        self.assertFalse(s.history['converged'])
        self.assertLess(np.dot([4,7,3],w),777)

    def test_no_analytic_jump_of_factor(self):
        s=new_search()
        s.find_optimal_weights([13,9,1,1,4],111)
        trials=s.history['wpn_trials']
        factors=[r['wpn'] for r in trials]
        self.assertEqual(factors[:4],[1,2,4,8])
        self.assertIn('bisection',[r['stage'] for r in trials])

    def test_original_analytic_policy_remains_opt_in(self):
        s=new_search(wpn_strategy='adaptive')
        w=s.find_optimal_weights([13,9,1,1,4],111)
        self.assertAlmostEqual(np.dot([13,9,1,1,4],w),111,delta=1e-9)
        self.assertEqual(s.history['wpn_strategy'],'adaptive')

    def test_current_history_new_each_run(self):
        s=new_search()
        s.find_optimal_weights([4,7],19)
        s.find_optimal_weights([4,7],0)
        self.assertEqual(s.history['cycles'],[1])
        self.assertEqual(s.history['best_error'],0)

    def test_sign_mixed(self):
        s=new_search()
        w=s.find_optimal_weights([12,-7,4,9],14.8)
        self.assertAlmostEqual(np.dot([12,-7,4,9],w),14.8,delta=1e-9)

    def test_randomized_dot_consistency(self):
        rng=random.Random(20261106)
        for _ in range(50):
            n=rng.choice([2,3,4])
            a=np.array([rng.randint(-9,9) for __ in range(n)],float)
            if not a.any(): a[0]=1
            t=rng.randint(-70,70)
            s=new_search(allow_negative_wpn=rng.choice([True,False]))
            w=s.find_optimal_weights(a,t,max_iter=6)
            self.assertTrue(np.isfinite(w).all())
            self.assertAlmostEqual(float(np.dot(a,w)),s.history['best_result'],delta=1e-7)
            self.assertEqual(s.history['wpn_trials'][0]['wpn'],1)
            for d in s.history['cycle_details'][1:]:
                for a0,a1,bit in zip(d['weights_before'],d['weights_after'],d['mask']):
                    if a0==0 and not s.late_initialization: self.assertEqual(a1,0)
                    elif bit=='0': self.assertEqual(a1,a0)

if __name__=='__main__': unittest.main()
