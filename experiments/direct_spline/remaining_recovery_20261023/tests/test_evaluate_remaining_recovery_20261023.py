"""Falsify continuation rules with synthetic complete and adverse outcomes."""
import unittest
from experiments import run_remaining_recovery_20261023 as r
from experiments.evaluate_remaining_recovery_20261023 import assess_case as assess,assess as assess_all


class GateTests(unittest.TestCase):
    def fixture(self):
        rows=[]
        for cfg in r.ALL_JOBS:
            if cfg['case']!='B1':
                continue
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
        self.assertTrue(out['robust_development_signal'])
        self.assertEqual(5,len(out['discretizations']['fixed']['set_median_l2_ratios']))
        self.assertEqual(10,len(out['discretizations']['cell']['comparisons']))
        # A strong fixed16x32 arm cannot be dropped in favor of a weaker moving comparator.
        for row in rows:
            if row['configuration']['model']=='dense_16x32_fixed' and row['configuration']['sampling']=='fixed':
                row['values'].update(relative_l2=.1,absolute_l2=.1,max_absolute_error=.1)
        out=assess(rows,meta)
        self.assertTrue(out['discretizations']['cell']['promise'])
        self.assertFalse(out['robust_development_signal'])
        self.assertTrue(all(x['selected_dense']=='dense_16x32_fixed' for x in out['discretizations']['fixed']['comparisons']))

    def test_failures_maximum_geometry_and_reference(self):
        rows,meta=self.fixture()
        candidate=next(x for x in rows if x['budget_cpu_seconds']==1000 and
            x['configuration']['representation']=='tangent' and x['configuration']['relocate'])
        candidate['values']['max_absolute_error']=2.
        self.assertFalse(assess(rows,meta)['robust_development_signal'])
        candidate['values']=None
        self.assertFalse(assess(rows,meta)['robust_development_signal'])
        rows,meta=self.fixture()
        for row in rows:
            if row['configuration']['representation']=='tangent' and not row['configuration']['relocate']:
                row['values'].update(relative_l2=.2,absolute_l2=.2,max_absolute_error=.2)
        self.assertFalse(assess(rows,meta)['robust_development_signal'])
        rows,meta=self.fixture()
        meta['maximum_difference']=.2
        self.assertFalse(assess(rows,meta)['robust_development_signal'])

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
        self.assertTrue(out['robust_development_signal'])

    def test_case_isolation_and_fixed_next_decision(self):
        import copy
        rows,meta=self.fixture()
        all_rows=[]
        for case in r.CASES:
            group=copy.deepcopy(rows)
            for x in group:
                x['configuration']['case']=case
            all_rows.extend(group)
        for x in all_rows:
            if x['configuration']['case']=='B2' and x['configuration']['representation']=='tangent' and x['configuration']['relocate']:
                x['values']['relative_l2']=5.
        result=assess_all(all_rows,{case:meta for case in r.CASES})
        self.assertTrue(result['cases']['B1']['robust_development_signal'])
        self.assertFalse(result['cases']['B2']['robust_development_signal'])
        self.assertTrue(result['cases']['L2']['robust_development_signal'])
        self.assertFalse(result['additional_case_search_supported'])
        self.assertEqual(result['decision'],'complete_remaining_cases_return_to_revision_assessment')

    def test_classical_failure_classification(self):
        from experiments.complete_intended_regime_evaluation_20261020 import classified_classical
        from experiments.evaluate_intended_regime_screen_20261020 import LocalBudgetExceeded
        def fail(exc):
            def solve(*args,**kwargs):
                raise exc
            return solve
        for exc in (RuntimeError('Required step size is less than spacing between numbers.'),
                    FloatingPointError('nonfinite'),LocalBudgetExceeded('ceiling')):
            arrays,result=classified_classical(fail(exc),{},17,lambda:None)
            self.assertIsNone(arrays)
            self.assertEqual(result['disposition'],'failed')
        for exc in (RuntimeError('Evaluation memory ceiling'),RuntimeError('source integrity')):
            with self.assertRaises(RuntimeError):
                classified_classical(fail(exc),{},17,lambda:None)

    def test_all_classical_records_retained_and_numerical_failure_continues(self):
        import tempfile
        import numpy as np
        from pathlib import Path
        from unittest.mock import patch
        from experiments.evaluate_remaining_recovery_20261023 import classical_context
        from experiments.full_validation.intended_regime_problems_20261020 import factory
        with tempfile.TemporaryDirectory() as temporary:
            base=Path(temporary)
            prior=base/'old/evaluation_completion_20261020'
            campaign=base/'new'
            campaign.mkdir()
            r.once(campaign/'manifest.json',{'synthetic':True})
            r.once(prior/'B1_257_retained_failure.json',dict(case='B1',n=257,disposition='failed',work={'cpu_seconds':None}))
            refs={}
            def arrays(spec):
                t,x=np.linspace(0,1,3),np.linspace(-1,1,5)
                tt,xx=np.meshgrid(t,x,indexing='ij')
                points=np.column_stack([tt.ravel(),xx.ravel()])
                values=factory(spec).base(points)[0].reshape(3,5)
                return dict(axis0=t,axis1=x,values=values),points
            for case,spec in r.CASES.items():
                data,points=arrays(spec)
                refs[case]=dict(points=points,weights=np.full(len(points),2/len(points)),target=np.ones(len(points)))
                for n in (257,513):
                    if (case,n)==('B1',257):
                        continue
                    d=prior/'classical'/f'{case}_{n}'
                    d.mkdir(parents=True)
                    np.savez_compressed(d/'solution.npz',**data)
                    r.once(d/'receipt.json',dict(disposition='complete',sha256=r.sha(d/'solution.npz'),work={'cpu_seconds':.1}))
            calls=[]
            def solve(spec,n,guard):
                calls.append((spec['kind'],n))
                guard()
                if spec==r.CASES['B2'] and n==1025:
                    raise RuntimeError('Required step size is less than spacing between numbers.')
                return arrays(spec)[0],{'cpu_seconds':.1,'n':n}
            with patch.object(r,'OLD',base/'old'),patch.object(r,'INNER',base),\
                 patch('experiments.evaluate_remaining_recovery_20261023.INNER',base),\
                 patch('experiments.intended_regime_references_20261020.classical',side_effect=solve):
                rows=classical_context(campaign,refs,lambda:None)
            self.assertEqual(len(rows),15)
            self.assertEqual(len(calls),9)
            self.assertEqual(sum(x['disposition']=='failed' for x in rows),2)
            self.assertEqual(sum(x['reused'] for x in rows),6)
            self.assertEqual(rows[-1]['case'],'L2')
            self.assertEqual(rows[-1]['n'],4097)
            self.assertEqual(len(list((campaign/'classical').glob('*/receipt.json'))),15)


if __name__=='__main__':
    unittest.main()
