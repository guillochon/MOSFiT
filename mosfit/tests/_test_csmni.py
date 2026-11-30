"""Smoke test for the CSM + nickel (`csmni`) model.

`csmni` shares the `csm` engine, `diffusion_csm`, `csmconstraints` and
`models/csm/data/csm_table.dat` with `csm`, but nothing else in the test suite
builds it. Draw realizations from its priors with both samplers and check that
every realization yields finite model photometry. The prior includes explosion
times up to 500 d before the data, where the old diffusion integral overflowed
to nan and those realizations silently produced no photometry at all.

The photosphere temperature floor is held at 5000 K. Its prior reaches down
to 1 K, and a floor that low lets late-time photospheres cool to ~10-30 K,
where the optical Planck function is ~exp(-1000): the flux is zero in double
precision and those points are rightly dropped. About 1% of prior draws lose
every point that way, which is physics, not the regression tested here.
"""
from __future__ import print_function

import os
import sys

import numpy as np

if __name__ == '__main__':
    os.chdir(os.path.join(os.path.dirname(__file__), '..', '..'))
    import mosfit

    n_walkers = 16

    for method in ('dynesty', 'ensembler'):
        fitter = mosfit.fitter.Fitter(
            quiet=True, test=True, exit_on_prompt=True, prefer_cache=True)
        entries, ps, lnprobs = fitter.fit_events(
            events=[],
            models=['csmni'],
            iterations=0,
            num_walkers=n_walkers,
            method=method,
            fracking=False,
            user_fixed_parameters=['temperature', '5000'],
            write=False)
        assert entries, method
        entry = entries[0][0]
        reals = entry['models'][0]['realizations']
        assert len(reals) == n_walkers, (method, len(reals))

        model_phot = [p for p in entry['photometry']
                      if 'realization' in p and 'magnitude' in p]
        mags = np.array([float(p['magnitude']) for p in model_phot])
        assert mags.size > 0, method
        assert np.all(np.isfinite(mags)), (method, mags[~np.isfinite(mags)])

        # Every realization must produce photometry (none silently dropped).
        with_phot = {p['realization'] for p in model_phot}
        missing = [r['alias'] for r in reals if r['alias'] not in with_phot]
        assert not missing, (method, 'realizations without photometry',
                             missing)

        print('csmni generative {} ok ({} model points)'.format(
            method, mags.size))

    sys.exit(0)
