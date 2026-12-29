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
    print('ok')
    sys.exit(0)
