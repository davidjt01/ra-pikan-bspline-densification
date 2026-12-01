"""Falsify continuation rules with synthetic complete and adverse outcomes."""
import unittest
from experiments import run_outflow_full_20261021 as r
from experiments.evaluate_outflow_full_20261021 import assess


class GateTests(unittest.TestCase):
    def fixture(self):
        rows=[]
        for cfg in r.configurations():
            candidate=cfg['representation']=='tangent' and cfg['relocate']
            value=.4 if candidate else 1.
            for budget in r.endpoint_labels(cfg):
                rows.append(dict(id=r.key(cfg),configuration=cfg,budget_cpu_seconds=budget,
                    schedule_complete=True,values=dict(relative_l2=value,absolute_l2=value,
                        max_absolute_error=value,integration_pass=True,conditions_pass=True,
                        reference_error_adequate=True)))
        return rows,dict(absolute_difference=1e-6,maximum_difference=1e-6)

    def test_all_controls_and_both_discretizations_required(self):
        rows,meta=self.fixture()
        out=assess(rows,meta)
        self.assertTrue(out['additional_case_search_supported'])
        self.assertEqual(5,len(out['discretizations']['fixed']['set_median_l2_ratios']))
        self.assertEqual(10,len(out['discretizations']['cell']['comparisons']))
        # A strong fixed16x32 arm cannot be dropped in favor of a weaker moving comparator.
        for row in rows:
            if row['configuration']['model']=='dense_16x32_fixed' and row['configuration']['sampling']=='fixed':
                row['values'].update(relative_l2=.1,absolute_l2=.1,max_absolute_error=.1)
        out=assess(rows,meta)
        self.assertTrue(out['discretizations']['cell']['promise'])
        self.assertFalse(out['additional_case_search_supported'])
        self.assertTrue(all(x['selected_dense']=='dense_16x32_fixed' for x in out['discretizations']['fixed']['comparisons']))

    def test_failures_maximum_geometry_and_reference(self):
        rows,meta=self.fixture()
        candidate=next(x for x in rows if x['budget_cpu_seconds']==1000 and
            x['configuration']['representation']=='tangent' and x['configuration']['relocate'])
        candidate['values']['max_absolute_error']=2.
        self.assertFalse(assess(rows,meta)['additional_case_search_supported'])
        candidate['values']=None
        self.assertFalse(assess(rows,meta)['additional_case_search_supported'])
        rows,meta=self.fixture()
        for row in rows:
            if row['configuration']['representation']=='tangent' and not row['configuration']['relocate']:
                row['values'].update(relative_l2=.2,absolute_l2=.2,max_absolute_error=.2)
        self.assertFalse(assess(rows,meta)['additional_case_search_supported'])
        rows,meta=self.fixture()
        meta['maximum_difference']=.2
        self.assertFalse(assess(rows,meta)['additional_case_search_supported'])

    def test_neural_terminal_not_pooled_with_equal_cpu(self):
        rows,meta=self.fixture()
        for row in rows:
            if row['configuration']['representation']=='neural' and row['budget_cpu_seconds']=='terminal':
                row['values'].update(relative_l2=.05,absolute_l2=.05,max_absolute_error=.05)
                row['schedule_complete']=False
        out=assess(rows,meta)
        self.assertTrue(out['neural']['1000']['candidate_better_both'])
        self.assertFalse(out['neural']['terminal']['candidate_better_both'])
        self.assertFalse(out['neural']['terminal']['all_long_schedules_complete'])
        self.assertTrue(out['additional_case_search_supported'])


if __name__=='__main__':
    unittest.main()
