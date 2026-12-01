"""Recovery partition and combined-barrier falsification on synthetic receipts."""
import ast
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from experiments import run_remaining_recovery_20261023 as r
from experiments import run_remaining_full_20261023 as original


class RecoveryTests(unittest.TestCase):
    def test_exact_original_population_and_no_complete_reruns(self):
        self.assertEqual(r.ALL_JOBS,original.configurations())
        fresh=r.configurations()
        self.assertEqual(74,len(fresh))
        self.assertEqual(27,sum(c['representation']=='neural' for c in fresh))
        self.assertEqual(47,sum(c['representation']!='neural' for c in fresh))
        self.assertFalse(set(r.REUSED_IDS)&{r.key(c) for c in fresh})
        self.assertEqual(4,len(r.RETRY_IDS))
        self.assertEqual(975,sum(len(r.endpoint_labels(c)) for c in r.ALL_JOBS))
        self.assertEqual(323,sum(len(r.endpoint_labels(c)) for c in fresh))
        self.assertEqual(237,len(r.REUSED_IDS)+len(fresh))
        self.assertEqual(set(r.PARTIAL_CPU),set(r.RETRY_IDS))

    def test_training_code_unchanged_except_module_names(self):
        def function(path,name):
            source=path.read_text().replace('remaining_recovery','remaining_full')
            return ast.dump(next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name),include_attributes=False)
        self.assertEqual(function(r.SOURCE,'fit_job'),function(original.SOURCE,'fit_job'))
        previous=r.INNER/'experiments/full_validation/remaining_full_neural_20261023.py'
        current=r.INNER/'experiments/full_validation/remaining_recovery_neural_20261023.py'
        self.assertEqual(current.read_text().replace('remaining_recovery','remaining_full'),previous.read_text())

    def test_absolute_deadline_and_reserved_budget(self):
        with patch.object(r.time,'time',return_value=r.ABSOLUTE_DEADLINE_UTC-123):
            self.assertEqual(123,r.remaining_wall_allowance())
        with patch.object(r.time,'time',return_value=r.ABSOLUTE_DEADLINE_UTC+1):
            self.assertEqual(0,r.remaining_wall_allowance())
        self.assertEqual(r.RESOURCES['training_cpu_limit']+40785.484375+5200,3529200)
        self.assertLessEqual(sum(c['hard_cpu_limit'] for c in r.configurations()),r.RESOURCES['training_cpu_limit'])

    def fixture(self,base):
        old,new=base/'old',base/'new'
        old.mkdir();new.mkdir()
        r.once(old/'manifest.json',dict(jobs=r.ALL_JOBS))
        r.once(new/'manifest.json',dict(jobs=r.configurations()))
        origin_hash=r.sha(old/'manifest.json')
        for cfg in r.ALL_JOBS:
            job=r.key(cfg)
            if job not in r.REUSED_IDS:continue
            d=old/'runs'/job
            d.mkdir(parents=True)
            r.once(d/'configuration.json',cfg)
            (d/'trajectory.npz').write_bytes(b'synthetic checkpoint, never evaluated')
            r.once(d/'history.json',[])
            r.once(d/'training_inputs.json',{'reference_used':False})
            r.once(d/'status.json',{'disposition':'complete'})
            rec=dict(configuration=cfg,manifest_sha256=origin_hash)
            for field,name in (('configuration_sha256','configuration.json'),('trajectory_sha256','trajectory.npz'),
                               ('history_sha256','history.json'),('training_inputs_sha256','training_inputs.json')):
                rec[field]=r.sha(d/name)
            if cfg['sampling']=='fixed':
                (d/'collocation.npz').write_bytes(b'synthetic points')
                rec['collocation_sha256']=r.sha(d/'collocation.npz')
            r.once(d/'fit_complete.json',rec)
            r.once(d/'process_exit.json',dict(returncode=0,cost_tail_observed=True,full_process_cpu_seconds_observed=1.))
        fresh=dict(dispositions={r.key(c):'complete' for c in r.configurations()},
                   process_costs={r.key(c):{'full_process_cpu_seconds_observed':2.} for c in r.configurations()},controller_error=None)
        return old,new,origin_hash,fresh

    def test_combined_barrier_provenance_tampering_and_duplicates(self):
        with tempfile.TemporaryDirectory() as temporary:
            old,new,origin_hash,fresh=self.fixture(Path(temporary))
            with patch.object(r,'ORIGINAL',old),patch.object(r,'ORIGINAL_MANIFEST_SHA256',origin_hash),\
                 patch.object(r,'require_training_terminal',return_value=fresh):
                result=r.combined_training_terminal({},new)
                self.assertEqual(237,len(result['dispositions']))
                self.assertEqual(163,sum(p==str(old) for p in result['source_campaign_by_job'].values()))
                self.assertEqual(74,sum(p==str(new) for p in result['source_campaign_by_job'].values()))
                self.assertEqual(4,len(result['infrastructure_retry_ids']))
                first=r.REUSED_IDS[0]
                fresh['dispositions'][first]='complete'
                with self.assertRaisesRegex(RuntimeError,'was rerun'):
                    r.combined_training_terminal({},new)
                del fresh['dispositions'][first]
                missing=next(iter(fresh['dispositions']))
                del fresh['dispositions'][missing]
                with self.assertRaisesRegex(RuntimeError,'denominator differs'):
                    r.combined_training_terminal({},new)
                fresh['dispositions'][missing]='complete'
                (old/'runs'/first/'trajectory.npz').write_bytes(b'tampered')
                with self.assertRaisesRegex(RuntimeError,'Reused artifact changed'):
                    r.combined_training_terminal({},new)

    def test_combined_barrier_refuses_before_original_read(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(r,'require_training_terminal',side_effect=RuntimeError('No complete fresh barrier')),\
                 patch.object(r,'read',side_effect=AssertionError('original read too early')):
                with self.assertRaisesRegex(RuntimeError,'fresh barrier'):
                    r.combined_training_terminal({},Path(temporary))


if __name__=='__main__':
    unittest.main()
