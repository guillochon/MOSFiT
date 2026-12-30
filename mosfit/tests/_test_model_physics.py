"""Regression tests for the model fixes discussed in GitHub issue 283."""
from __future__ import print_function

import importlib
import os

import numpy as np

import mosfit
from mosfit.constants import (C_CGS, DAY_CGS, G_CGS, KM_CGS, M_SUN_CGS)
from mosfit.tests.dummies import DummyModel


def _make(path, cls):
    module = importlib.import_module('mosfit.modules.' + path)
    return getattr(module, cls)(name='test', model=DummyModel())


def _lums(out):
    return np.asarray(next(
        v for k, v in out.items() if k.endswith('luminosities')))


def test_bns_prompt_collapse_threshold():
    """The disk is red above (2.38 - 3.606 G M / R c^2) M, Bauswein+ 2013."""
    v_min = 0.03 * C_CGS / KM_CGS
    rng = np.random.default_rng(0)
    for name in ('bns_ejecta', 'bns_ejecta_generative'):
        module = _make('energetics.' + name, 'BNSEjecta')
        collapsed = []
        for _ in range(300):
            m_tov = rng.uniform(2.0, 2.5)
            out = module.process(
                Mchirp=rng.uniform(0.9, 1.6), q=rng.uniform(0.7, 1.0),
                Mtov=m_tov, radius_ns=rng.uniform(10.0, 14.0),
                LambdaSym=rng.uniform(100, 1000), disk_frac=0.15, alpha=1.0,
                cos_theta_open=0.707, kappa_red=10.0, kappa_blue=0.5,
                errMdyn=1.0, errMdisk=1.0)
            compactness = G_CGS * m_tov * M_SUN_CGS / (
                module._radius_ns * KM_CGS * C_CGS ** 2)
            m_thr = (2.38 - 3.606 * compactness) * m_tov
            expected = module._m_total >= max(m_thr, m_tov)
            collapsed.append(expected)
            assert np.isclose(out['vejecta_purple'], v_min) == expected
            assert out['vejecta_purple'] > 0.999 * v_min
        assert 0 < sum(collapsed) < len(collapsed)


def _projected_caps(cos_view, cos_open, n=1500):
    """Projected area of the visible parts of two polar caps, by quadrature."""
    mu = cos_open + (1.0 - cos_open) * (np.arange(n) + 0.5) / n
    phi = 2.0 * np.pi * (np.arange(n) + 0.5) / n
    sin_view = np.sqrt(1.0 - cos_view ** 2)
    side = np.sqrt(1.0 - mu[:, None] ** 2) * np.cos(phi) * sin_view
    top = side + mu[:, None] * cos_view
    bottom = side - mu[:, None] * cos_view
    cell = (1.0 - cos_open) / n * 2.0 * np.pi / n
    return cell * (np.clip(top, 0, None) + np.clip(bottom, 0, None)).sum()


def test_projected_cap_areas():
    for cos_open in (0.174, 0.5, 0.707107, 0.866025):
        for cos_view in (0.05, 0.3, 0.5, 0.75, 0.99):
            kilonova = _make(
                'energetics.aspherical_kilonova', 'AsphericalKilonova'
            ).process(cos_theta=cos_view, cos_theta_open=cos_open)
            wind = _make(
                'energetics.aspherical_wind', 'AsphericalWind'
            ).process(cos_theta=cos_view, cos_theta_open_dyn=cos_open,
                      area_blue=0.0, area_blue_ref=0.0, area_red=np.pi,
                      area_red_ref=np.pi)
            area = _projected_caps(cos_view, cos_open)
            ref = _projected_caps(0.5, cos_open)
            np.testing.assert_allclose(
                [kilonova['area_blue'], kilonova['area_blue_ref'],
                 np.pi - wind['area_dyn'], np.pi - wind['area_dyn_ref']],
                [area, ref, area, ref], atol=2e-3)


def test_kinetic_energy_constraint_is_continuous():
    times = np.linspace(0.0, 100.0, 201)
    e_nu = 1.0e51
    mejecta = 5.0
    for name, cls, extra in (
            ('slsn_constraints', 'SLSNConstraints',
             dict(Pspin=2.4, Mns=1.8)),
            ('slsnni_constraints', 'SLSNConstraints',
             dict(Pspin=2.4, Mns=1.8, fnickel=0.0)),
            ('fallback_constraints', 'FallbackConstraints',
             dict(Lat1sec=1.0e55, ton=1.0))):
        # Radiated energies below and above the neutrino energy.
        for e_rad in (1.0e50, 2.0e51):
            lums = np.full(201, e_rad / (100.0 * DAY_CGS))

            def score(e_k):
                vej = np.sqrt(2 * e_k / (mejecta * M_SUN_CGS)) / KM_CGS
                return _make('constraints.' + name, cls).process(
                    mejecta=mejecta, vejecta=vej, kappa=0.1,
                    dense_times=times.copy(), resttexplosion=0.0,
                    dense_luminosities=lums, neutrino_energy=e_nu,
                    tnebular_min=0.0, **extra)['score_modifier']
            e_min = max(e_rad, e_nu)
            np.testing.assert_allclose(
                score(0.999 * e_min) - score(1.001 * e_min), 0.0, atol=1e-4)
            np.testing.assert_allclose(
                score(0.5 * e_min) - score(1.001 * e_min),
                -(0.5 * e_min / e_nu) ** 2 / 2.0, rtol=1e-3)


def test_magnetar_collapse_ignores_epochs_before_merger():
    post = np.concatenate(([1.0e-7], np.logspace(-6, 1, 100)))
    results = []
    for pre in ([], [-1.0], [-2.0, -1.0]):
        out = _make('engines.bns_magnetar', 'BNSMagnetar').process(
            dense_times=np.concatenate((pre, post)), resttexplosion=0.0,
            Pspin=0.8, Bfield=10.0, epsilon_therm=1.0, albedo=0.5,
            pair_multiplicity=0.1, Mtov=2.2, radius_ns=12.0, M_rem=2.5,
            kappa=1.0, vejecta=60000.0)
        lums = _lums(out)
        assert np.all(lums[:len(pre)] == 0.0)
        results.append((out['t_collapse'], lums[len(pre):]))
    assert results[0][1][-1] == 0.0 and results[0][1][0] > 0.0
    for t_collapse, lums in results[1:]:
        assert t_collapse == results[0][0]
        np.testing.assert_array_equal(lums, results[0][1])


def _nsbh(**kwargs):
    args = dict(Mchirp=2.22, q=0.28, LambdaEff=11.0, chi=0.8, fMag=1.0,
                Mtov=2.17, errMdyn=1.0, errMdisk=1.0)
    args.update(kwargs)
    return _make('energetics.nsbh_ejecta', 'NSBHEjecta').process(**args)


def test_nsbh_reproduces_published_masses():
    """Table 1 (lower) of Gompertz et al. (2023), a 5 + 1.4 Msun binary."""
    generative = _make(
        'energetics.nsbh_ejecta_generative', 'NSBHEjecta').process(
            M1=5.0, M2=1.4, radius_ns=12.0, chi=0.8, fMag=1.0, Mtov=2.17,
            errMdyn=1.0, errMdisk=1.0)
    for out in (_nsbh(), generative):
        np.testing.assert_allclose(
            [out['mejecta_dyn'], out['mejecta_thermal'],
             out['mejecta_magnetic']], [0.047, 0.036, 0.036], atol=1e-3)


def test_nsbh_scatter_parameters_are_applied():
    base = _nsbh()
    np.testing.assert_allclose(
        _nsbh(errMdyn=1.2)['mejecta_dyn'], 1.2 * base['mejecta_dyn'])
    np.testing.assert_allclose(
        _nsbh(errMdisk=1.2)['mejecta_thermal'], 1.2 * base['mejecta_thermal'])


def test_nsbh_masses_finite_and_positive():
    rng = np.random.default_rng(0)
    for _ in range(1000):
        out = _nsbh(Mchirp=rng.uniform(1, 6), q=rng.uniform(0.1, 1),
                    LambdaEff=rng.uniform(0, 100), chi=rng.uniform(-1, 1),
                    fMag=rng.uniform(0.1, 1))
        masses = np.array([v for k, v in out.items() if 'mejecta' in k])
        assert np.all(np.isfinite(masses)) and np.all(masses >= 0.0), out


def test_late_time_diffusion():
    """With constant heating and full trapping L_out = 1 - exp(-t^2/td^2)."""
    # The aspherical version uses ten times fewer integration points.
    for path, cls, rtol, extra in (
            ('transforms.diffusion', 'Diffusion', 2e-3, {}),
            ('transforms.diffusion_aspherical', 'DiffusionAspherical', 0.05,
             dict(area_proj=1.0, area_ref=1.0))):
        for ratio in (1.0, 10.0, 100.0, 1000.0, 3000.0):
            module = _make(path, cls)
            tau = np.sqrt(module.DIFF_CONST * 0.1 / 1.0e4) / DAY_CGS
            times = np.concatenate(
                ([0.0], tau * ratio * np.logspace(-5, 0, 200)))
            times[-1] = tau * ratio
            out = module.process(
                kappa=0.1, kappagamma=1.0e10, mejecta=1.0, vejecta=1.0e4,
                dense_times=times, rest_times=times, resttexplosion=0.0,
                dense_luminosities=np.ones_like(times), **extra)
            np.testing.assert_allclose(
                _lums(out)[-1], -np.expm1(-ratio ** 2), rtol=rtol)


def test_filter_quadrature_zero_points():
    """A flat AB source has the same magnitude in every filter."""
    from mosfit.modules.observables.photometry import Photometry
    folder = os.path.join(os.path.dirname(mosfit.__file__), 'modules',
                          'observables', 'filters')
    for name in ('Swift_UVOT.UVW2', '2MASS_2MASS.J', 'SLOAN_SDSS.i',
                 'Palomar_ZTF.g', 'Palomar_ZTF.r', 'PAN-STARRS_PS1.w'):
        wavs, trans = np.loadtxt(
            os.path.join(folder, name + '_AB.dat'), unpack=True)[:2]
        sample = np.unique(np.append(
            np.linspace(wavs[0], wavs[-1], 24), wavs[np.argmax(trans)]))
        weights = Photometry._quadrature_weights(sample, wavs, trans)
        flux = weights.dot(sample ** -2.0) / np.trapezoid(
            trans / wavs ** 2, wavs)
        assert abs(2.5 * np.log10(flux)) < 5e-3, (name, flux)


if __name__ == '__main__':
    for key, func in list(globals().items()):
        if key.startswith('test_') and callable(func):
            func()
            print(key, 'passed')
