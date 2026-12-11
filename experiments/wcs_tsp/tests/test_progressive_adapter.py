import unittest
from math import isfinite
from progressive_tsp import (ProgressiveTSPConfig, factor_schedule, prepare_index,
                             run_progressive, valid_result, improves)
from benchmark import generate_case
from adapter_legacy import bounded_astar, WCSUpdateAdapter
from src.experiment import exact_reference

class ProgressiveAdapterTest(unittest.TestCase):
    def setUp(self):
        self.adj={'A':{'B':2,'C':4},'B':{'C':3,'A':6},'C':{'A':5,'B':1}}
        self.index=prepare_index(self.adj)

    def cfg(self,**kwargs):
        d=dict(max_expansions_per_probe=5,max_candidate_probes=50,geometric_steps=2,
               update_backend='python')
        d.update(kwargs);return ProgressiveTSPConfig(**d)

    def test_first_iteration_always_zero_then_truth_table(self):
        result=run_progressive(self.index,self.cfg())
        self.assertEqual(result['trace'][0]['q'],1)
        self.assertEqual(result['trace'][0]['mask'],'000')
        self.assertEqual(result['trace'][0]['weights'],[0.,0.,0.])
        self.assertEqual([r['mask'] for r in result['trace'][:8]],
                         ['000','001','010','011','100','101','110','111'])
        self.assertEqual(result['cycles'][0]['probes'],8)

    def test_schedule_growth_before_decay(self):
        s=factor_schedule(self.cfg(geometric_steps=3))
        self.assertEqual([q for _,q in s],[2,4,8,.5,.25,.125])

    def test_zero_lock_and_allowed_late_initialization(self):
        u=WCSUpdateAdapter(self.cfg().adapter_config())
        self.assertEqual(u.update((0.,1.,0.),(0,2),2),(0.,1.,0.))
        late=WCSUpdateAdapter(self.cfg(late_initialization=True).adapter_config())
        self.assertEqual(late.update((0.,1.,0.),(0,),2),(2.,1.,0.))

    def test_bad_config_rejected(self):
        with self.assertRaises(ValueError):self.cfg(max_candidate_probes=7)
        with self.assertRaises(ValueError):self.cfg(tie_break='invalid')

    def test_physical_cost_unchanged(self):
        result=run_progressive(self.index,self.cfg())
        for row in result['trace']:
            if row['route']:
                path=row['route'];actual=sum(self.adj[u][v] for u,v in zip(path,path[1:]))
                self.assertAlmostEqual(row['cost'],actual)

    def test_seed_reproducibility(self):
        r1=run_progressive(self.index,self.cfg(),random_schedule=True)
        r2=run_progressive(self.index,self.cfg(),random_schedule=True)
        self.assertEqual([(x['mask'],x['q'],x['weights'],x['cost']) for x in r1['trace']],
                         [(x['mask'],x['q'],x['weights'],x['cost']) for x in r2['trace']])

    def test_negative_disabled_by_default(self):
        self.assertTrue(all(q>0 for _,q in factor_schedule(self.cfg())))
        self.assertTrue(any(q<0 for _,q in factor_schedule(self.cfg(allow_negative_wpn=True))))

    def test_bgt_random_graphs_reference(self):
        for n in range(5,8):
            for sparse in (True,False):
                index=prepare_index(generate_case(n,340+n,sparse))
                r=run_progressive(index,self.cfg(max_expansions_per_probe=12))
                self.assertLessEqual(r['probes'],50)
                self.assertTrue(r['route'] is None or len(r['route'])==n+1)
                for record in r['trace']:
                    self.assertTrue(record['cost'] is None or record['cost']>=0.)


    def test_equal_cost_is_not_a_refinement_improvement(self):
        r=bounded_astar(self.index,(0.,0.,0.),50)
        self.assertFalse(improves(r,r))

    def test_module_python_parity_if_numpy_installed(self):
        try:import numpy  # noqa
        except ImportError:self.skipTest('NumPy nao instalado')
        index=prepare_index(generate_case(7,20261210+7*10000+1,False))
        a=run_progressive(index,self.cfg(update_backend='python',max_expansions_per_probe=13))
        b=run_progressive(index,self.cfg(update_backend='module',max_expansions_per_probe=13))
        self.assertEqual(a['cost'],b['cost'])
        self.assertEqual(a['weights'],b['weights'])
        self.assertEqual([(r['q'],r['mask'],r['weights']) for r in a['trace']],
                         [(r['q'],r['mask'],r['weights']) for r in b['trace']])

    def test_correctness_against_oracle(self):
        for n in range(5,8):
            index=prepare_index(generate_case(n,20261210+n*10000,False))
            oracle=exact_reference(index.decoded_roads,'A',max_cities=8)['cost']
            r=run_progressive(index,self.cfg(max_expansions_per_probe=13))
            if r['cost'] is not None:self.assertGreaterEqual(r['cost']+1e-8,oracle)

    def test_midpoint_only_after_geometric(self):
        f=factor_schedule(self.cfg(geometric_steps=2,midpoint_steps=1))
        self.assertEqual([q for _,q in f[:4]],[2.,4.,.5,.25])
        self.assertEqual(len(f),8)

if __name__=='__main__':unittest.main()
