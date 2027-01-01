"""Output of UltraNest runs."""
import os
import sys

import numpy as np

if __name__ == '__main__':
    os.chdir(os.path.join(os.path.dirname(__file__), '..', '..'))
    import json
    import types

    import mosfit.samplers.ultranester as un
    from mosfit.fitter import Fitter

    # Options of one run must not leak into the next one.
    fitter = Fitter(quiet=True, test=True)
    un.UltraNester(fitter, num_walkers=77)
    assert 'min_num_live_points' not in un.UltraNester(fitter)._run_kwargs

    # Light curves are written for samples of the posterior, not for those with
    # the lowest weights. UltraNest itself is not needed for this.
    SIG = 0.03


    def fake_run(self, walker_data):
        ndim = self._model.get_num_free_parameters()
        np.random.seed(0)
        n = 4000
        pts = np.full((n, ndim), 0.5)
        pts[:, 0] = np.random.uniform(size=n)
        logl = -0.5 * ((pts[:, 0] - 0.7) / SIG) ** 2
        wts = np.exp(logl) / np.sum(np.exp(logl))
        self._results = {'weighted_samples': {
            'points': pts, 'logl': logl, 'weights': wts}}
        self._logz, self._e_logz, self._niter = 0.0, 0.1, n
        self._nwalkers = 60
        self._sampler = types.SimpleNamespace(
            mpi_rank=0, comm=types.SimpleNamespace(bcast=lambda x, root: x))


    un.UltraNester.run = fake_run
    path = os.path.join('mosfit', 'tests', 'events', 'sim_default.json')
    entries, _, _ = Fitter(quiet=True, test=True).fit_events(
        events=[path], models=['default'], method='ultranest', iterations=1,
        write=False)
    entry = entries[0][0]
    used = {p['realization'] for p in entry['photometry'] if 'realization' in p}
    name = None
    vals = []
    for real in entry['models'][0]['realizations']:
        if real['alias'] not in used:
            continue
        pars = [p['fraction'] for p in real['parameters'].values()
                if 'fraction' in p]
        vals.append([v for v in pars if v != 0.5][0])
    print(len(vals), 'light curves, mean %.3f sd %.3f' % (
        np.mean(vals), np.std(vals)))
    assert abs(np.mean(vals) - 0.7) < 0.02 and np.std(vals) < 2.0 * SIG
    print('ok')
    sys.exit(0)
