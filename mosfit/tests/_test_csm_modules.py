"""Regression tests for the CSM engine, diffusion and constraint modules."""
import numpy as np

try:
    import pytest
    _parametrize = pytest.mark.parametrize
except ImportError:  # CI runs this file as a plain script without pytest
    def _parametrize(*args, **kwargs):
        return lambda f: f

from mosfit.modules.constraints.csmconstraints import CSMConstraints
from mosfit.modules.engines.csm import CSM
from mosfit.modules.transforms.diffusion_csm import DiffusionCSM


class _StubModel(object):
    def pool(self):
        return None

    def printer(self):
        return None


# A Ransome & Villar (2025) SN IIn posterior draw with a very short CSM
# diffusion time (t0 ~ 0.04 d), which made diffusion_csm return nan.
SHORT_T0 = dict(s=1.3302, n=8.7295, r0=2.5059, mcsm=4.1549, mejecta=44.586,
                vejecta=21252.3, rho=5.7798e-14)
TYPICAL = dict(s=1.5, n=9.0, r0=20.0, mcsm=3.0, mejecta=15.0, vejecta=6000.0,
               rho=3e-13)


def _run(p, times):
    common = dict(s=p['s'], n=p['n'], delta=0.0, r0=p['r0'], mcsm=p['mcsm'],
                  mejecta=p['mejecta'], rho=p['rho'], kappa=0.34,
                  vejecta=p['vejecta'], resttexplosion=0.0, efficiency=0.5)
    dense = np.unique(np.concatenate(
        [np.geomspace(1e-3, times.max(), 2000), times]))
    eng = CSM(name='csm', model=_StubModel())
    lin = eng.process(dense_times=dense, **common)['luminosities']
    dif = DiffusionCSM(name='diffusion_csm', model=_StubModel())
    out = dif.process(rest_times=dense, dense_times=dense,
                      dense_luminosities=np.asarray(lin), **common)
    return dense, np.asarray(lin), np.asarray(out['luminosities'])


def _old_diffusion(dense, lin, times, t0):
    """The previous exp(t'/t0) ... exp(-t/t0) formulation (for regression)."""
    from scipy.interpolate import interp1d
    linterp = interp1d(dense, lin, bounds_error=False, fill_value=0.0)
    lsp = np.logspace(np.log10(t0 / dense[-1]) - 3, 0, 1500)
    xm = np.unique(np.concatenate((lsp, 1 - lsp)))
    it = times.reshape(-1, 1) * xm
    args = linterp(it) * np.exp(it / t0)
    return np.trapezoid(args, it) * np.exp(-times / t0) / t0


def test_diffusion_finite_for_short_diffusion_time():
    times = np.array([50.0, 200.0, 400.0, 800.0])
    dense, lin, lout = _run(SHORT_T0, times)
    idx = np.searchsorted(dense, times)
    assert np.all(np.isfinite(lout)) and np.all(lout[idx] > 0)
    # with t0 << t the kernel is ~ a delta function: L_out ~ L_in
    assert np.allclose(lout[idx], lin[idx], rtol=0.05)


def test_diffusion_unchanged_where_old_scheme_did_not_overflow():
    times = np.array([5.0, 20.0, 60.0, 150.0, 300.0])
    dense, lin, lout = _run(TYPICAL, times)
    dif = DiffusionCSM(name='d', model=_StubModel())
    idx = np.searchsorted(dense, times)
    # recover t0 exactly as the module does
    from mosfit.constants import AU_CGS, C_CGS, DAY_CGS, M_SUN_CGS
    s, kappa = TYPICAL['s'], 0.34
    q = TYPICAL['rho'] * (TYPICAL['r0'] * AU_CGS) ** s
    R0 = TYPICAL['r0'] * AU_CGS
    Rcsm = ((3 - s) / (4 * np.pi * q) * TYPICAL['mcsm'] * M_SUN_CGS +
            R0 ** (3 - s)) ** (1 / (3 - s))
    Rph = abs((-2 * (1 - s) / (3 * kappa * q) + Rcsm ** (1 - s)) **
              (1 / (1 - s)))
    Mth = abs(4 * np.pi * q / (3 - s) * (Rph ** (3 - s) - R0 ** (3 - s)))
    t0 = kappa * Mth / (4 * np.pi ** 3 / 9 * C_CGS * Rph) / DAY_CGS
    assert dif is not None and t0 > 1.0
    old = _old_diffusion(dense, lin, times, t0)
    np.testing.assert_allclose(lout[idx], old, rtol=1e-3)


@_parametrize('s, Bfs, As', [
    (0.0, [1.256, 1.181, 1.154, 1.140, 1.131, 1.121, 1.116],
     [2.4, 1.2, 0.71, 0.47, 0.33, 0.19, 0.12]),
    (2.0, [1.377, 1.299, 1.267, 1.250, 1.239, 1.226, 1.218],
     [0.62, 0.27, 0.15, 0.096, 0.067, 0.038, 0.025]),
])
def test_constraint_constants_match_chevalier_table(s, Bfs, As):
    """csm_table.dat reproduces Chevalier (1982) Table 1 to its printed
    precision (A is quoted to 2 significant figures, e.g. 0.12 vs 0.1238)."""
    c = CSMConstraints(name='csmconstraints', model=_StubModel())
    for n, bf, a in zip([6, 7, 8, 9, 10, 12, 14], Bfs, As):
        assert abs(c._Bf_func([n, s])[0] / bf - 1) < 0.005
        assert abs(c._A_func([n, s])[0] / a - 1) < 0.035


def test_csm_table_is_smooth():
    """The previous table had ~1-25% integration noise in A; ln A should be
    a smooth function of n at every s."""
    import os
    import mosfit
    tab = np.loadtxt(os.path.join(os.path.dirname(mosfit.__file__), 'models',
                                  'csm', 'data', 'csm_table.dat'),
                     delimiter=',')
    for s in np.unique(tab[:, 0]):
        lnA = np.log(tab[np.isclose(tab[:, 0], s), 4])
        assert np.max(np.abs(np.diff(lnA, 2))) < 0.06


def test_constraint_constants_vary_with_intermediate_s():
    c = CSMConstraints(name='csmconstraints', model=_StubModel())
    e = CSM(name='csm', model=_StubModel())
    for s in (0.5, 1.0, 1.5):
        a = c._A_func([9.0, s])[0]
        assert c._A_func([9.0, 2.0])[0] < a < c._A_func([9.0, 0.0])[0]
        # identical to what the engine uses
        assert np.isclose(a, e.A_func([9.0, s])[0])
        assert np.isclose(c._Bf_func([9.0, s])[0], e.Bf_func([9.0, s])[0])


if __name__ == '__main__':
    # CI (mosfit/tests/run_all.py) runs each _test_*.py as a script.
    test_diffusion_finite_for_short_diffusion_time()
    test_diffusion_unchanged_where_old_scheme_did_not_overflow()
    for _s, _bfs, _as in [
            (0.0, [1.256, 1.181, 1.154, 1.140, 1.131, 1.121, 1.116],
             [2.4, 1.2, 0.71, 0.47, 0.33, 0.19, 0.12]),
            (2.0, [1.377, 1.299, 1.267, 1.250, 1.239, 1.226, 1.218],
             [0.62, 0.27, 0.15, 0.096, 0.067, 0.038, 0.025])]:
        test_constraint_constants_match_chevalier_table(_s, _bfs, _as)
    test_constraint_constants_vary_with_intermediate_s()
    test_csm_table_is_smooth()
    print('CSM module tests passed.')
