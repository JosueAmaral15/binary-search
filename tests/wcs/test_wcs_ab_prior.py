"""Deterministic regression tests for corrected WCS A/B policies."""
import math
import unittest
import numpy as np
from math_toolkit.binary_search.combinatorial import WeightCombinationSearch, _calculate_result_numba

class TestPolicies(unittest.TestCase):
    def make(self, mode='A', **extra):
        return WeightCombinationSearch(weight_mode=mode, max_iter=5, tolerance=1e-9,
                                       adaptive_sampling=False, parallel=False,
                                       use_numba=False, **extra)

    def test_A_keep_unselected_and_multiply(self):
        search = self.make('A')
        W = np.array([2., 3., 0.])
        combo = np.array([True, False, True])
        r = search._candidate_weights(W, combo, .5, None)
        np.testing.assert_allclose(r, [1,3,0])
        np.testing.assert_allclose(W, [2,3,0])

    def test_B_replace_and_zero(self):
        search = self.make('B')
        r = search._candidate_weights(np.array([2.,3.,0.]),
                                      np.array([True, False,True]), .5, None)
        np.testing.assert_allclose(r, [.5,0,.5])

    def test_fixed_outside_filter_both_modes(self):
        for mode, exp in [('A',[1,3,0]), ('B',[.5,3,0])]:
            s = self.make(mode)
            W = np.array([2.,3.,0.])
            combo = np.array([True, False,False])
            np.testing.assert_allclose(s._candidate_weights(W,combo,.5,[0]),exp)

    def test_winner_formula_exact_for_both_paths(self):
        for mode in ('A','B'):
            for filt in (None,[0,2]):
                s=self.make(mode)
                c = np.array([15.,47.,-12.])
                w = np.array([2., 3.,-1.])
                combo = np.array([True, False,True])
                expected = np.dot(c,s._candidate_weights(w,combo,-.5,filt))
                for numba in (False,True):
                    s.use_numba=numba
                    self.assertAlmostEqual(s._calculate_result(c,w,combo,-.5,filt),expected)

    def test_zero_bit_retains_even_in_selected_filter_A(self):
        s=self.make('A')
        w=np.array([6.,-3.])
        np.testing.assert_allclose(s._candidate_weights(w,np.array([False,False]),.125,[0]),w)

    def test_B_zero_bit_only_in_active_filter(self):
        s=self.make('B')
        w=np.array([6.,-3.])
        np.testing.assert_allclose(s._candidate_weights(w,np.array([False,False]),.125,[0]),[0,-3])

    def test_mode_switch_and_validation(self):
        s=self.make('accumulate')
        self.assertEqual(s.weight_mode,'A')
        s.set_weight_mode('replace'); self.assertEqual(s.weight_mode,'B')
        s.set_weight_mode('b'); self.assertEqual(s.weight_mode,'B')
        s.find_optimal_weights([2,3],5,weight_mode='A')
        self.assertEqual(s.weight_mode,'A')
        with self.assertRaises(ValueError): s.set_weight_mode('invalid')
        with self.assertRaises(ValueError): self.make('invalid')

    def test_output_order_filtering(self):
        c = [47.,-12.,15.]
        for mode in ('A','B'):
            s = self.make(mode,index_filtering=True)
            w,table = s.find_optimal_weights(c,28,return_truth_table=True)
            self.assertTrue(np.isfinite(np.dot(c,w)))
            records = table.to_dict('records') if hasattr(table, 'to_dict') else table
            self.assertTrue(all('combo_original' in row for row in records))
            self.assertTrue(any(tuple(row['combo_original']) != tuple(row['combo']) for row in records))
            self.assertAlmostEqual(float(np.dot(c,w)),float(s.history['best_result']))

    def test_final_weight_matches_reported_result(self):
        for mode in ('A','B'):
            for filt in (False,True):
                for c,t in [([2,3],5),([15,47,-12],28),([2,3],13),([5,8,13],28)]:
                    s=self.make(mode,index_filtering=filt)
                    w=s.find_optimal_weights(c,t)
                    self.assertAlmostEqual(float(np.dot(c,w)),s.history['best_result'],places=9)
                    self.assertAlmostEqual(abs(float(np.dot(c,w))-t),s.history['best_error'],places=9)
                    self.assertLessEqual(len(s.history['cycles']),5)

    def test_history_fresh_every_search(self):
        s=self.make('A')
        s.find_optimal_weights([2,3],13)
        first=len(s.history['cycles'])
        s.find_optimal_weights([2,3],5)
        self.assertLessEqual(len(s.history['cycles']),first)
        self.assertTrue(s.history['converged'])

    def test_nonfinite_rejection(self):
        s=self.make()
        for c,t in [([float('nan'),1],2),([1,float('inf')],2),([1,2],float('inf'))]:
            with self.assertRaises(ValueError): s.find_optimal_weights(c,t)

    def test_old_mismatch_reproduction_fixed(self):
        c=np.array([15.,47.,-12.]); t=28.
        s=self.make('A')
        w=s.find_optimal_weights(c,t)
        self.assertLess(abs(np.dot(c,w)-t),10.)
        self.assertEqual(s.history['weight_mode'],'A')

    def test_exhaustive_combo_count(self):
        s=self.make()
        self.assertEqual(len(s._generate_combinations(3)),7)
        self.assertEqual(len(s._generate_combinations(4,[0,2])),3)

    def test_truth_table_rows_reconstruct_candidates(self):
        for mode in ('A','B'):
            for filtering in (False, True):
                c = np.array([7.,-3.,2.])
                s=self.make(mode,index_filtering=filtering)
                w, table=s.find_optimal_weights(c,9.,return_truth_table=True)
                records=table.to_dict('records') if hasattr(table,'to_dict') else table
                sorted_c=np.sort(c) if filtering else c
                for row in records:
                    combo_string=row['combo']
                    # pandas formatter turns combo into a string; original tuple column retained separately.
                    combo=np.array(row['combo_original'],dtype=bool)
                    if filtering:
                        perm=np.argsort(c)
                        combo=combo[perm]
                        active=s.history['filtering_history'][row['cycle']-1]['index_filtered']
                    else:
                        active=None
                    actual=s._calculate_result(sorted_c,row['weights_before'],combo,row['wpn'],active,
                                               initializing=row['cycle']==1)
                    self.assertAlmostEqual(actual,row['result'],places=8)

    def test_large_sampled_search(self):
        c=list(range(-6,7))
        for mode in ('A','B'):
            for filtering in (False,True):
                s=WeightCombinationSearch(weight_mode=mode,index_filtering=filtering,
                    max_iter=3,sample_size=80,sampling_threshold=6,parallel=False,use_numba=True)
                w=s.find_optimal_weights(c,20.)
                self.assertTrue(np.all(np.isfinite(w)))
                self.assertAlmostEqual(float(np.dot(c,w)),s.history['best_result'],places=8)

    def test_numba_vs_python_randomized(self):
        rng=np.random.default_rng(2026)
        for mode in ('A','B'):
            s=self.make(mode)
            for n in (1,2,4,10):
                for _ in range(25):
                    c=rng.normal(size=n); w=rng.normal(size=n); w[0]=0
                    combo=rng.random(n)<.5
                    filt=None if rng.random()<.3 else sorted(rng.choice(n,size=int(rng.integers(1,n+1)),replace=False).tolist())
                    wpn=float(rng.choice([-.5,0.25,1,2]))
                    s.use_numba=False; a=s._calculate_result(c,w,combo,wpn,filt)
                    s.use_numba=True; b=s._calculate_result(c,w,combo,wpn,filt)
                    self.assertAlmostEqual(a,b,places=10)


    def test_default_zeros_are_absorbing_after_first_cycle(self):
        s = self.make('A')
        self.assertFalse(s.late_initialization)
        weights = np.array([0., 2.])
        bits = np.array([True, False])
        for wpn in (2., 0.5, -1.):
            np.testing.assert_allclose(s._candidate_weights(weights, bits, wpn, None), [0., 2.])
            for numba in (False, True):
                s.use_numba = numba
                got = s._calculate_result(np.array([4., 7.]), weights, bits, wpn)
                self.assertAlmostEqual(got, 14.)

    def test_first_cycle_is_binary_initialization(self):
        s = self.make('A', early_stopping=False)
        s.max_iter = 1
        w, table = s.find_optimal_weights([4., 7.], 19., return_truth_table=True)
        rows = table.to_dict('records') if hasattr(table, 'to_dict') else table
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(row['initializing'] for row in rows))
        self.assertEqual([float(row['result']) for row in rows], [0., 7., 4., 11.])
        np.testing.assert_allclose(w, [1., 1.])
        # With initial WPN=.5, the first table seeds 0/.5, not 0/0.
        half = self.make('A', early_stopping=False, initial_wpn=.5)
        half.max_iter = 1
        _, half_table = half.find_optimal_weights([4., 7.], 19., return_truth_table=True)
        half_rows = half_table.to_dict('records') if hasattr(half_table, 'to_dict') else half_table
        self.assertEqual([float(row['result']) for row in half_rows], [0., 3.5, 2., 5.5])

    def test_late_initialization_explicit_opt_in(self):
        s = self.make('A', late_initialization=True)
        weights = np.array([0., 2.])
        combo = np.array([True, False])
        np.testing.assert_allclose(s._candidate_weights(weights, combo, .5, None), [.5, 2.])
        s2 = self.make('A', late_initialization=True, late_initialization_base=3.)
        np.testing.assert_allclose(s2._candidate_weights(weights, combo, .5, None), [1.5, 2.])
        for numba in (False, True):
            s2.use_numba = numba
            self.assertAlmostEqual(s2._calculate_result(np.array([4., 7.]),weights,combo,.5),20.)
        # Initial truth-table seeding does not depend on the late base.
        np.testing.assert_allclose(s2._candidate_weights(np.zeros(2),combo,1.,None,initializing=True),[1,0])

    def test_late_initialization_validation_and_mode_B_independence(self):
        for kw in (dict(late_initialization='yes'),
                   dict(late_initialization_base=0),
                   dict(late_initialization_base=float('nan'))):
            with self.assertRaises(ValueError): self.make('A', **kw)
        b0 = self.make('B')
        b1 = self.make('B', late_initialization=True)
        w=np.array([0., 2.]); combo=np.array([True, False])
        np.testing.assert_array_equal(b0._candidate_weights(w, combo, .5, None),
                                      b1._candidate_weights(w, combo, .5, None))

    def test_reconstructed_truth_table_with_late_option(self):
        for enabled in (False, True):
            s = self.make('A', early_stopping=False, late_initialization=enabled)
            _,table=s.find_optimal_weights([4.,7.],19.,return_truth_table=True)
            rows=table.to_dict('records') if hasattr(table,'to_dict') else table
            for row in rows:
                combo=np.array(row['combo_original'],dtype=bool)
                actual=s._calculate_result(np.array([4.,7.]),row['weights_before'],combo,
                                            row['wpn'],initializing=row['cycle']==1)
                self.assertAlmostEqual(actual,row['result'],places=8)

if __name__ == '__main__':
    unittest.main()
