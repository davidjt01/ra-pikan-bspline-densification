"""Scientific invariants for revision calculations and completed smoke runs."""
import json
from pathlib import Path
import sys
import unittest
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
SMOKE_RUNS=ROOT/"reproduced/smoke/smoke"
sys.path.insert(0,str(ROOT))
from src.revision_metrics import tensor_weights,error_metrics,failure_summary,paired_statistics,holm
from experiments.run_revision import phase_budgets,source_digest
from src.models import BSplinePIKAN
from src.revision_optimizer import capture_adam,restore_adam
from experiments.load_revision_model import load_checkpoint


class RevisionTests(unittest.TestCase):
    def test_nonuniform_quadrature(self):
        x,y=np.meshgrid([0,.1,.3,1.],[0,.4,1.],indexing="ij")
        pts=np.column_stack([x.ravel(),y.ravel()])
        weights=tensor_weights(pts)
        self.assertAlmostEqual(weights.sum(),1.)
        self.assertAlmostEqual(np.dot(weights,pts[:,0]),.5)
        result=error_metrics(np.full(len(pts),3.),np.ones(len(pts)),pts)
        self.assertAlmostEqual(result["absolute_l2_integral"],2.)
        self.assertAlmostEqual(result["relative_l2_integral"],2.)
        with self.assertRaises(ValueError):tensor_weights(pts[:-1])

    def test_failures_and_extreme_values_retained(self):
        result=failure_summary([1.,2.,20.,float("nan")])
        self.assertEqual(result["n_failed"],1)
        self.assertAlmostEqual(result["finite_mean"],23/3)
        self.assertEqual(result["failure_aware_median"],11.)
        self.assertEqual(paired_statistics([1,float("nan")],[2,3])["status"],"not_tested_nonfinite_pairs")

    def test_paired_direction_and_multiplicity(self):
        result=paired_statistics(np.arange(1,11),np.arange(2,12),bootstrap=100)
        self.assertEqual(result["median_difference"],-1.)
        self.assertEqual(result["rank_biserial_a_minus_b"],-1.)
        self.assertEqual(result["difference_ci_high"],-1.)
        np.testing.assert_allclose(holm([.01,.04,.03]),[.03,.06,.06])
        self.assertEqual(paired_statistics([1,1],[1,1],bootstrap=10)["p_two_sided"],1.)

    def test_budget_remainders(self):
        for n in [8,2000,3000,10000]:
            for cycles in [1,2,3,4]:
                self.assertEqual(sum(phase_budgets(n,cycles)),n)

    def test_moment_transfer(self):
        torch.manual_seed(42)
        model=BSplinePIKAN([2,3,1])
        optimizer=torch.optim.Adam(model.parameters())
        pts=torch.rand(30,2)
        model(pts).square().mean().backward();optimizer.step()
        captured=capture_adam(model,optimizer)
        unchanged=restore_adam(model,captured,3e-4)
        for name,p in model.named_parameters():
            torch.testing.assert_close(unchanged.state[p]["exp_avg"],captured[name][0]["exp_avg"])
        model.extend_uniform(8,fit_pts=pts)
        transferred=restore_adam(model,captured,3e-4)
        for name,p in model.named_parameters():
            state=transferred.state[p]
            self.assertEqual(state["exp_avg"].shape,p.shape)
            self.assertTrue(torch.all(state["exp_avg_sq"]>=0))
            self.assertEqual(state["step"].item(),1)
        transferred.zero_grad();model(pts).square().mean().backward();transferred.step()
        self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))

    def test_checkpoints_reproduce_saved_predictions(self):
        checked=0
        for file in SMOKE_RUNS.glob("*/manifest.json"):
            m=json.loads(file.read_text())
            if m["source_sha256"]!=source_digest():continue
            model,cfg=load_checkpoint(file.with_name("checkpoint_final.pt"))
            with np.load(file.with_name("predictions.npz")) as z:
                pts=torch.tensor(z["pts"])
                with torch.no_grad():pred=torch.cat([model(p).flatten() for p in pts.split(2048)]).numpy()
                np.testing.assert_allclose(pred,z["pred"],rtol=1e-5,atol=1e-6)
            checked+=1
        self.assertGreaterEqual(checked,17)

    def test_completed_smoke_controls(self):
        runs=[]
        for file in SMOKE_RUNS.glob("*/manifest.json"):
            m=json.loads(file.read_text())
            if m["source_sha256"]!=source_digest():continue
            r=json.loads(file.with_name("result.json").read_text())
            self.assertEqual(r["status"],"complete")
            self.assertEqual(r["work"]["adam"],m["config"]["adam_steps"])
            if m["config"]["model"]=="bspline" and m["config"]["benchmark"]=="allen_cahn":runs.append((m,r))
        self.assertGreaterEqual(len(runs),10,"Run current smoke suite first")
        for field in ["initial_collocation_sha256","initial_weights_sha256","conditions_sha256"]:
            self.assertEqual(len({m[field] for m,r in runs}),1,field)
        for cycle in range(3):
            self.assertEqual(len({r["events"][cycle]["candidate_sha256"] for m,r in runs}),1)
            fixed=[r["events"][cycle]["collocation_sha256"] for m,r in runs if m["config"]["sampling"]=="fixed"]
            self.assertEqual(len(set(fixed)),1)
        # The gate can only defer the non-probe remainder; total remains exact.
        for m,r in runs:
            self.assertLessEqual(sum(e["deferred"] for e in r["events"]),m["config"]["adam_steps"])

if __name__=="__main__":unittest.main()
