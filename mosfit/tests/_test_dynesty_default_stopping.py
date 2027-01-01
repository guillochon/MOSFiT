"""Stopping of the dynesty sampler with and without `-R`."""
import os
import sys

import numpy as np

if __name__ == '__main__':
    os.chdir(os.path.join(os.path.dirname(__file__), '..', '..'))
    import functools
    import time

    import dynesty

    import mosfit.fitter as ft
    import mosfit.main as main
    from mosfit.samplers.nester import Nester

    # Without `-R` the evidence threshold is the documented default.
    seen = {}


    class FakeFitter(object):
        def __init__(self, **kwargs):
            seen.update(kwargs)

        def fit_events(self, **kwargs):
            pass


    real, main.Fitter = main.Fitter, FakeFitter
    argv = sys.argv
    for extra, expected in (([], 0.02), (['-R'], 0.02), (['-R', '1'], 1.0)):
        sys.argv = ['mosfit', '-e', 'x.json', '-m', 'slsn', '--quiet',
                    '--no-copy-at-launch'] + extra
        main.main()
        crit = seen['convergence_criteria']
        assert not isinstance(crit, bool) and crit == expected, (extra, crit)
    main.Fitter, sys.argv = real, argv

    # Stopping at `-i` keeps the live points, so a Gaussian whose bulk is still
    # inside the live set at that point gets the right evidence (ln Z = 0).
    ndim, sig = 3, 0.05


    def lnl(x):
        r = (np.asarray(x) - 0.5) / sig
        return float(-0.5 * np.sum(r ** 2) - ndim * np.log(
            sig * np.sqrt(2.0 * np.pi)))


    class FakeModel(object):
        _num_free_parameters = ndim
        _num_measurements = 10


    ft.ln_likelihood, ft.draw_from_icdf = lnl, np.asarray
    fitter = ft.Fitter(quiet=True, test=True)
    fitter._maximum_walltime = False
    fitter._start_time = time.time()
    # dynesty draws from its own generator, which `np.random.seed` does not
    # reach. Unseeded, ln Z scatters by ~0.4 and misses the bound below in ~3%
    # of runs.
    dynesty.DynamicNestedSampler = functools.partial(
        dynesty.DynamicNestedSampler, rstate=np.random.default_rng(1))
    nester = Nester(fitter, FakeModel(), 300, convergence_type=None,
                    convergence_criteria=0.02, live_points_per_dim=40)
    nester.run([])
    print('ln Z = %.2f +- %.2f (niter=%d)' % (
        nester._logz, nester._e_logz, nester._niter))
    assert nester._niter <= 300 + ndim * 40 + 1
    assert abs(nester._logz) < 1.0
    assert nester._logz == nester._results.logz[-1]
    print('ok')
    sys.exit(0)
