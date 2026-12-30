"""Errors of flux densities and count rates in the output."""
import os
import sys

import numpy as np

if __name__ == '__main__':
    os.chdir(os.path.join(os.path.dirname(__file__), '..', '..'))
    import json
    import tempfile

    from mosfit import model as mmodel
    from mosfit.fitter import Fitter

    # Give the radio and X-ray rows of the output known values and errors.
    VALS = {'fluxdensity': (1.0e-27, 1.0e-28), 'countrate': (50.0, 5.0)}
    real = mmodel.Model.run_stack


    def run_stack(self, x, root='objective'):
        out = real(self, x, root=root)
        if root == 'output':
            for otype, (val, err) in VALS.items():
                sel = np.asarray(out['observation_types']) == otype
                out['model_observations'][sel] = val
                out['model_variances'][sel] = err
        return out


    mmodel.Model.run_stack = run_stack
    rows = [{'time': str(t), 'band': 'V', 'magnitude': '20',
             'e_magnitude': '0.1'} for t in (100.0, 130.0)]
    rows.append({'time': '120.0', 'frequency': '10', 'u_frequency': 'GHz',
                 'fluxdensity': '100', 'e_fluxdensity': '10',
                 'u_fluxdensity': '\u00b5Jy'})
    rows.append({'time': '125.0', 'instrument': 'XRT', 'countrate': '0.1',
                 'e_countrate': '0.01'})
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'sn.json')
        with open(path, 'w') as f:
            json.dump({'sn': {
                'name': 'sn', 'photometry': rows, 'ebv': [{'value': '0'}],
                'redshift': [{'value': '0.1'}]}}, f)
        entries, _, _ = Fitter(quiet=True, test=True).fit_events(
            events=[path], models=['default'], iterations=0, num_walkers=2,
            exclude_kinds=['none'], method='ensembler', write=False)
    found = set()
    for p in entries[0][0]['photometry']:
        if 'realization' not in p:
            continue
        for key, val, err in (('fluxdensity', 100.0, 10.0),
                              ('countrate', 50.0, 5.0)):
            if key in p:
                found.add(key)
                for name, ref in ((key, val), ('e_lower_' + key, err),
                                  ('e_upper_' + key, err)):
                    np.testing.assert_allclose(float(p[name]), ref, rtol=1e-3,
                                               err_msg=name)
    assert found == set(VALS), found
    print('ok')
    sys.exit(0)
