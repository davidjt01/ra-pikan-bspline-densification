"""Separate engineering data; no production fit or reference accuracy access."""
import copy
import tempfile
import time
import unittest
from pathlib import Path
import numpy as np
import torch
from experiments.full_validation import remaining_full_neural_20261023 as n
from experiments.full_validation.intended_regime_problems_20261020 import factory


class Affine(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.coefficients = torch.nn.Parameter(torch.tensor([.4, -.3, .2], dtype=torch.float64))

    def forward(self, p):
        return p@self.coefficients[:2, None]+self.coefficients[2]


class NeuralEngineeringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.set_default_dtype(torch.float64)

    def test_new_equations_jets_boundary_isolation_and_parameter_gradient(self):
        specs = [dict(kind='asymmetric_burgers', parameter=.012, amplitude=.8, bias=.08, harmonic=.06),
                 dict(kind='focusing_diffusion', parameter=.006, contraction=1.1, center=-.1, sigma=.3)]
        points = np.random.default_rng(99).uniform([0,-1],[1,1],(51,2))
        t,x = points.T
        for spec in specs:
            model = Affine()
            model.problem_spec = spec
            problem = factory(spec)
            a,b,c = model.coefficients.detach().numpy()
            v=a*t+b*x+c
            base=problem.base(points)
            jets=(base[0]+t*(1-x*x)*v,
                  base[1]+(1-x*x)*(v+t*a),
                  base[2]+t*(-2*x*v+(1-x*x)*b),
                  base[3]+t*(-2*v-4*x*b))
            p=torch.tensor(points,requires_grad=True)
            u=n.field(model,p)
            d=torch.autograd.grad(u.sum(),p,create_graph=True)[0]
            xx=torch.autograd.grad(d[:,1].sum(),p)[0][:,1]
            for observed,expected in zip((u.ravel(),d[:,0],d[:,1],xx),jets):
                np.testing.assert_allclose(observed.detach().numpy(),expected,rtol=3e-12,atol=3e-12)
            np.testing.assert_allclose(n.residual(model,p,spec).detach().numpy().ravel(),
                                       problem.residual(points,jets),rtol=3e-12,atol=3e-12)
            self.assertLess(max(n.conditions(model).values()),1e-14)
            for side in (0., .2, torch.tensor([1.])):
                with self.assertRaises(ValueError):
                    n.boundary(p[:,:1],side,spec)
            loss=n.loss_gradient(model,p,spec,7)
            gradient=model.coefficients.grad.clone()
            model.zero_grad(set_to_none=True)
            self.assertAlmostEqual(loss,n.loss_gradient(model,p,spec,len(p)),places=12)
            torch.testing.assert_close(gradient,model.coefficients.grad,rtol=1e-12,atol=1e-12)
            saved=model.coefficients.detach().clone()
            for i in range(3):
                values=[]
                for sign in (-1,1):
                    with torch.no_grad():
                        model.coefficients.copy_(saved)
                        model.coefficients[i]+=sign*1e-6
                    values.append(float(n.residual(model,p,spec).square().mean().detach()))
                self.assertAlmostEqual(float(gradient[i]),(values[1]-values[0])/2e-6,places=8)

    def test_analytic_residual_and_exact_conditions(self):
        model = Affine()
        points = np.random.default_rng(93).uniform([0, -1], [1, 1], (57, 2))
        t, x = points.T
        a, b, c = model.coefficients.detach().numpy()
        v = a*t+b*x+c
        ut = (1+x)*t+(1-x*x)*(2*a*t+b*x+c)
        ux = t*t/2+t*(-2*x*v+(1-x*x)*b)
        uxx = t*(-2*v-4*x*b)
        spec = dict(kind='outflow_layer', parameter=.04, speed=.7)
        np.testing.assert_allclose(n.residual(model, torch.tensor(points), spec).detach().numpy().ravel(),
                                   ut+.7*ux-.04*uxx, rtol=2e-13, atol=2e-13)
        model.problem_spec = spec
        self.assertLess(max(n.conditions(model).values()), 1e-14)

    def test_chunked_gradient_and_finite_difference(self):
        points = torch.tensor(np.random.default_rng(94).uniform([0, -1], [1, 1], (41, 2)))
        spec = dict(kind='outflow_layer', parameter=.04, speed=.7)
        model = Affine()
        loss = n.loss_gradient(model, points, spec, batch=7)
        gradient = model.coefficients.grad.clone()
        model.zero_grad(set_to_none=True)
        self.assertAlmostEqual(loss, n.loss_gradient(model, points, spec, batch=41), places=13)
        torch.testing.assert_close(gradient, model.coefficients.grad, rtol=1e-12, atol=1e-12)
        base = model.coefficients.detach().clone()
        for i in range(3):
            vals = []
            for sign in (-1, 1):
                with torch.no_grad():
                    model.coefficients.copy_(base)
                    model.coefficients[i] += sign*1e-6
                vals.append(float(n.residual(model, points, spec).square().mean().detach()))
            self.assertAlmostEqual(float(gradient[i]), (vals[1]-vals[0])/2e-6, places=8)

    def test_full_dimension_model_gradients_memory_and_serialization(self):
        import io
        from experiments import run_remaining_full_20261023 as r
        for spec in (dict(kind='asymmetric_burgers', parameter=.012, amplitude=.8, bias=.08, harmonic=.06),
                     dict(kind='focusing_diffusion', parameter=.006, contraction=1.1, center=-.1, sigma=.3)):
            points, w = factory(spec, 8).fixed_points(193, 14)
            for architecture in ('mlp_uniform', 'cheby_fixed', 'bspline_fixed'):
                model = n.model_for(dict(model=architecture, seed=194, problem=spec))
                model.zero_grad(set_to_none=True)
                loss = n.loss_gradient(model, torch.tensor(points), spec, 256)
                self.assertTrue(np.isfinite(loss))
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
                stream = io.BytesIO()
                torch.save(dict(snapshots={'100':dict(state_dict=copy.deepcopy(model.state_dict()),
                           cpu_seconds=99.)}), stream)
                stream.seek(0)
                restored = torch.load(stream, weights_only=True)
                self.assertEqual(set(model.state_dict()), set(restored['snapshots']['100']['state_dict']))
                self.assertLess(r.resource_snapshot()['process_peak_gib'], r.RESOURCES['worker_peak_gib'])

    def test_common_points_and_full_dimension_direct_update(self):
        from experiments.full_validation import solver, bounded_rank
        from experiments import run_remaining_full_20261023 as r
        spec = dict(kind='asymmetric_burgers', parameter=.012, amplitude=.8, bias=.08, harmonic=.06)
        problem = factory(spec, 8)
        fixed = problem.fixed_points(193, 14)
        for nx in (16, 32):
            np.testing.assert_array_equal(problem.fixed_points(193, 14)[0], fixed[0])
        for representation in ('dense', 'tangent'):
            cfg = dict(problem=spec, seed=194, nx=32, nt=8, rank=5, order=8,
                       representation=representation, relocate=True, min_width=1e-5, knot_fraction=.25)
            state = solver.initial_state(problem, cfg)
            step = bounded_rank.step if representation == 'tangent' else solver.step
            result, info = step(problem, cfg, state, 0, fixed)
            self.assertTrue(np.isfinite(result['coefficients']).all())
            self.assertLess(info['after'], info['before'])
            self.assertLess(r.resource_snapshot()['process_peak_gib'], r.RESOURCES['worker_peak_gib'])

    def test_short_engineering_optimizer_phases_and_cpu_snapshots(self):
        spec = dict(kind='focusing_diffusion', parameter=.006, contraction=1.1, center=-.1, sigma=.3)
        points, _ = factory(spec, 8).fixed_points(195, 5)
        # Three engineering updates, not a production accuracy measurement.
        cfg = dict(model='mlp_uniform', seed=196, problem=spec, adam_steps=1,
                   lbfgs_steps=2, batch=16, adam_cpu_ceiling=100., max_cpu=100.)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            history, stop = n.train(cfg, points, directory, time.perf_counter(), 2.)
            self.assertEqual('adam', history[0]['phase'])
            self.assertEqual('lbfgs', history[1]['phase'])
            saved = torch.load(directory/'neural.pt', weights_only=True)
            self.assertEqual(stop, saved['stop'])
            self.assertEqual(history, saved['history'])
            for label, snapshot in saved['snapshots'].items():
                if label != 'terminal':
                    self.assertLessEqual(snapshot['cpu_seconds'], int(label))
            model = n.model_for(cfg)
            model.load_state_dict(saved['snapshots']['terminal']['state_dict'])
            self.assertTrue(np.isfinite(n.predict(model, points)).all())

    def test_largest_new_dense_cell_and_fixed_engineering_update(self):
        from experiments.full_validation import solver
        from experiments import run_remaining_full_20261023 as r
        spec = dict(kind='focusing_diffusion', parameter=.006, contraction=1.1, center=-.1, sigma=.3)
        problem = factory(spec,16)
        cfg = dict(problem=spec, seed=197, nx=32, nt=16, rank=5, order=8,
                   representation='dense', relocate=False, min_width=1e-5, knot_fraction=.25)
        for fixed in (None,problem.fixed_points(198,14)):
            state=solver.initial_state(problem,cfg)
            result,info=solver.step(problem,cfg,state,0,fixed)
            self.assertTrue(np.isfinite(result['coefficients']).all())
            self.assertLess(info['after'],info['before'])
            self.assertLess(r.resource_snapshot()['process_peak_gib'],r.RESOURCES['worker_peak_gib'])


if __name__ == '__main__':
    unittest.main()
