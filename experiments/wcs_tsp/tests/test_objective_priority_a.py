import unittest
from adapter_legacy import SearchResult
from objective_policy import objective_key, is_improvement
from progressive_tsp import ProgressiveTSPConfig, prepare_index, run_progressive


def res(cost=None, expanded=5, generated=8, deepest=3):
    from math import inf
    return SearchResult(None if cost is None else ('A','B','A'),
                        inf if cost is None else cost, expanded, generated,
                        deepest, False, 0.0, 'teste')


class TestPriorityA(unittest.TestCase):
    def test_feasibility_before_cost_or_effort(self):
        self.assertLess(objective_key(res(99, 99), (0,)),
                        objective_key(res(None, 1), (0,)))

    def test_lower_cost_overrides_effort(self):
        self.assertLess(objective_key(res(10, 99), (0,)),
                        objective_key(res(11, 1), (0,)))
        self.assertTrue(is_improvement(res(10, 99),res(11, 1)))
        self.assertFalse(is_improvement(res(11, 1),res(10, 99)))

    def test_equal_cost_less_effort(self):
        self.assertLess(objective_key(res(10, 2), (0,1)),
                        objective_key(res(10, 6), ()))
        self.assertTrue(is_improvement(res(10,2),res(10,6)))
        self.assertFalse(is_improvement(res(10,2),res(10,6),policy='strict_cost'))

    def test_equal_cost_generated_secondary(self):
        self.assertTrue(is_improvement(res(10,5,7),res(10,5,9)))

    def test_default_rules_and_zero_truth_table(self):
        cfg=ProgressiveTSPConfig(max_candidate_probes=32,geometric_steps=1,
                                 update_backend='python',max_expansions_per_probe=8)
        self.assertEqual(cfg.quality_policy,'cost_then_effort')
        self.assertFalse(cfg.late_initialization)
        self.assertFalse(cfg.allow_negative_wpn)
        idx=prepare_index({'A':{'B':2,'C':4},'B':{'A':6,'C':3},'C':{'A':5,'B':1}})
        result=run_progressive(idx,cfg)
        self.assertEqual(result['trace'][0]['mask'],'000')
        self.assertEqual(result['trace'][0]['weights'],[0.,0.,0.])
        self.assertEqual(result['trace'][0]['q'],1)
        self.assertEqual(result['quality_policy'],'cost_then_effort')

    def test_legacy_policy_reproducible(self):
        cfg=ProgressiveTSPConfig(quality_policy='strict_cost',max_candidate_probes=24,
                                 geometric_steps=1,update_backend='python')
        self.assertEqual(cfg.quality_policy,'strict_cost')

if __name__=='__main__':unittest.main()
