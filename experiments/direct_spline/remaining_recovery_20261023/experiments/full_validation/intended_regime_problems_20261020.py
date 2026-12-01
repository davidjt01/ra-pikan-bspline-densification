"""Prescribed PDE/initial/boundary data only; no interior reference solution."""
import numpy as np
from experiments.full_validation.parabolic import Parabolic

CASES = {
    'B1': dict(kind='asymmetric_burgers', parameter=.003, amplitude=1., bias=.12, harmonic=0.),
    'B2': dict(kind='asymmetric_burgers', parameter=.0045, amplitude=1., bias=.20, harmonic=.12),
    'L1': dict(kind='outflow_layer', parameter=.02, speed=1.),
    'L2': dict(kind='focusing_diffusion', parameter=.002, contraction=2., center=.20, sigma=.25),
}


class IntendedParabolic(Parabolic):
    def __init__(self, spec, nt=8):
        super().__init__(spec['kind'], spec['parameter'], nt=nt)
        self.spec = dict(spec)
        if self.kind not in {s['kind'] for s in CASES.values()}:
            raise ValueError('Unsupported intended-regime equation')

    def initial(self, x):
        x = np.asarray(x)
        s = self.spec
        if self.kind == 'asymmetric_burgers':
            a, b, d = s.get('amplitude', 1.), s.get('bias', 0.), s.get('harmonic', 0.)
            return (-a*np.sin(np.pi*x)+b*np.cos(np.pi*x/2)+d*np.sin(2*np.pi*x),
                    -a*np.pi*np.cos(np.pi*x)-b*np.pi/2*np.sin(np.pi*x/2)+2*np.pi*d*np.cos(2*np.pi*x),
                    a*np.pi**2*np.sin(np.pi*x)-b*np.pi**2/4*np.cos(np.pi*x/2)-4*np.pi**2*d*np.sin(2*np.pi*x))
        if self.kind == 'outflow_layer':
            return (np.zeros_like(x),)*3
        z, v = x-s['center'], s['sigma']**2
        u = np.exp(-z*z/(2*v))
        return u, -z/v*u, (z*z/v**2-1/v)*u

    def boundary(self, t, side):
        """Endpoint-only prescribed trace. Interior positions are rejected."""
        if not np.isscalar(side) or side not in (-1., 1.):
            raise ValueError('Boundary API accepts only x=-1 or x=+1')
        t = np.asarray(t)
        if self.kind == 'asymmetric_burgers':
            return np.zeros_like(t), np.zeros_like(t)
        if self.kind == 'outflow_layer':
            return (t*t, 2*t) if side == 1 else (np.zeros_like(t), np.zeros_like(t))
        s = self.spec
        rate, diffusivity, sigma = s['contraction'], s['parameter'], s['sigma']
        v = sigma**2*np.exp(-2*rate*t)+(diffusivity/rate)*(1-np.exp(-2*rate*t))
        vp = -2*rate*(v-diffusivity/rate)
        z = side-s['center']
        u = sigma/np.sqrt(v)*np.exp(-z*z/(2*v))
        return u, u*.5*vp*(z*z/v**2-1/v)

    def base(self, points):
        t, x = points.T
        h, hx, hxx = self.initial(x)
        hl, hr = self.initial(np.array([-1., 1.]))[0]
        gl, glt = self.boundary(t, -1.)
        gr, grt = self.boundary(t, 1.)
        return (h+(1-x)/2*(gl-hl)+(1+x)/2*(gr-hr),
                (1-x)/2*glt+(1+x)/2*grt,
                hx+(gr-hr-gl+hl)/2, hxx)

    def coefficients(self, points):
        if self.kind == 'outflow_layer':
            return np.full(len(points), self.spec['speed']), 0.
        return -self.spec['contraction']*(points[:, 1]-self.spec['center']), -self.spec['contraction']

    def residual(self, points, jets):
        u, ut, ux, uxx = jets
        if self.kind == 'asymmetric_burgers':
            return ut+u*ux-self.parameter*uxx
        speed, divergence = self.coefficients(points)
        return ut+speed*ux+divergence*u-self.parameter*uxx

    def derivative(self, points, current, delta):
        du, dt, dx, dxx = delta
        if self.kind == 'asymmetric_burgers':
            u, _, ux, _ = current
            if du.ndim == 2:
                u, ux = u[:, None], ux[:, None]
            return dt+u*dx+ux*du-self.parameter*dxx
        speed, divergence = self.coefficients(points)
        if du.ndim == 2:
            speed = speed[:, None]
        return dt+speed*dx+divergence*du-self.parameter*dxx

    def conditions(self, edges, c):
        t = np.linspace(0, 1, 257)
        x = 2*t-1
        ic = np.column_stack([np.zeros_like(x), x])
        initial_error = self.base(ic)[0]+self.field(ic, edges, c)[0]-self.initial(x)[0]
        defects = []
        for side in (-1., 1.):
            points = np.column_stack([t, np.full_like(t, side)])
            defects.append(self.base(points)[0]+self.field(points, edges, c)[0]-self.boundary(t, side)[0])
        return dict(ic_max=float(np.max(np.abs(initial_error))),
                    bc_max=float(np.max(np.abs(defects))))


def factory(spec, nt=8):
    return IntendedParabolic(spec, nt)
