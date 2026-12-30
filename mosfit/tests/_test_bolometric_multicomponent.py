"""Bolometric luminosity of models with several emitting components."""
import os
import sys

import numpy as np

if __name__ == '__main__':
    os.chdir(os.path.join(os.path.dirname(__file__), '..', '..'))
    from schwimmbad import SerialPool

    from mosfit.fitter import Fitter
    from mosfit.model import Model

    # The bolometric luminosity is the sum over all emitting components.
    for name in ('kilonova', 'bns', 'bns_generative', 'bns_magnetar', 'nsbh',
                 'nsbh_generative', 'shockni'):
        rows = [{'time': str(100.0 + t), 'band': 'V', 'magnitude': '20',
                 'e_magnitude': '0.1'} for t in (0.0, 20.0)]
        rows += [{'time': '102.0', 'luminosity': '1e41', 'e_luminosity': '1e40'}]
        data = {name: {'name': name, 'photometry': rows,
                       'lumdist': [{'value': '100'}], 'ebv': [{'value': '0'}],
                       'redshift': [{'value': '0.0'}]}}
        fitter = Fitter(test=True, quiet=True, exit_on_prompt=True)
        model = Model(model=name, data=data, test=True, fitter=fitter,
                      printer=fitter._printer, pool=SerialPool())
        assert model.load_data(data, event_name=name)
        checked = 0
        for seed in range(200):
            x = np.random.default_rng(seed).uniform(
                size=model.get_num_free_parameters())
            if 'texplosion' in model._free_parameters:
                x[model._free_parameters.index('texplosion')] = 0.997
            out = model.run_stack(x, root='objective')
            i = list(out['observation_types']).index('luminosity')
            parts = [np.asarray(out[k])[out['dense_indices'][i]] for k in out
                     if k.startswith('dense_luminosities_')]
            if not np.all(np.isfinite(parts)) or not np.sum(parts) > 0.0:
                continue
            np.testing.assert_allclose(
                out['model_observations'][i], np.sum(parts), rtol=1e-10,
                err_msg=name)
            checked += 1
        assert checked, name

    # Zero-mass ejecta components must contribute zero luminosity rather than
    # NaN, while negative or NaN masses must keep propagating NaN.
    from mosfit.modules.transforms.diffusion import Diffusion
    from mosfit.modules.transforms.diffusion_aspherical import (
        DiffusionAspherical)
    from mosfit.tests.dummies import DummyModel

    times = np.array([1.0, 2.0, 5.0])
    base_kwargs = {
        'rest_times': times, 'dense_times': times,
        'dense_luminosities': np.zeros_like(times),
        'resttexplosion': 0.0, 'kappa': 0.5, 'kappagamma': 10000.0,
        'vejecta': 3.0e4, 'area_proj': 1.0, 'area_ref': 1.0,
    }
    for cls in (Diffusion, DiffusionAspherical):
        mod = cls(name='diff', model=DummyModel())
        mod._provide_dense = True
        lums_zero = mod.process(mejecta=0.0, **base_kwargs)['dense_luminosities']
        np.testing.assert_array_equal(lums_zero, np.zeros_like(times))
        for bad_mass in (-1.0e-3, np.nan):
            lums_bad = mod.process(
                mejecta=bad_mass, **base_kwargs)['dense_luminosities']
            assert np.all(np.isnan(lums_bad)), (cls.__name__, bad_mass)

    # End-to-end: bns and bns_magnetar draws with mejecta_blue == 0 must give
    # finite bolometric luminosity and likelihood equal to the component sum.
    for name in ('bns', 'bns_magnetar'):
        rows = [{'time': str(100.0 + t), 'band': 'V', 'magnitude': '20',
                 'e_magnitude': '0.1'} for t in (0.0, 20.0)]
        rows += [{'time': '102.0', 'luminosity': '1e41', 'e_luminosity': '1e40'}]
        data = {name: {'name': name, 'photometry': rows,
                       'lumdist': [{'value': '100'}], 'ebv': [{'value': '0'}],
                       'redshift': [{'value': '0.0'}]}}
        fitter = Fitter(test=True, quiet=True, exit_on_prompt=True)
        model = Model(model=name, data=data, test=True, fitter=fitter,
                      printer=fitter._printer, pool=SerialPool())
        assert model.load_data(data, event_name=name)
        checked_zero = 0
        for seed in range(50):
            x = np.random.default_rng(seed).uniform(
                size=model.get_num_free_parameters())
            if 'texplosion' in model._free_parameters:
                x[model._free_parameters.index('texplosion')] = 0.997
            out = model.run_stack(x, root='objective')
            if out.get('mejecta_blue') != 0.0:
                continue
            if not np.isfinite(out.get('mejecta_tot', np.nan)):
                continue
            i = list(out['observation_types']).index('luminosity')
            parts = [np.asarray(out[k])[out['dense_indices'][i]] for k in out
                     if k.startswith('dense_luminosities_')]
            assert np.all(np.isfinite(parts)), (name, seed, parts)
            assert np.isfinite(out['value']), (name, seed, out['value'])
            np.testing.assert_allclose(
                out['model_observations'][i], np.sum(parts), rtol=1e-10,
                err_msg=name)
            checked_zero += 1
            break
        assert checked_zero, f'no zero-mass mejecta_blue draw found for {name}'
    print('ok')
    sys.exit(0)
