"""Walkers drawn from a file with weights."""
import os
import sys

import numpy as np

if __name__ == '__main__':
    os.chdir(os.path.join(os.path.dirname(__file__), '..', '..'))
    import time

    import mosfit.fitter as ft
    from mosfit.model import Model
    from mosfit.samplers.ensembler import Ensembler


    class Par(object):
        def fraction(self, value, clip=True):
            return value

        def prior_icdf(self, x):
            return x


    class OneParModel(Model):
        def __init__(self, fitter):
            self._num_free_parameters = 1
            self._num_measurements = 5
            self._free_parameters = ['a']
            self._modules = {'a': Par()}
            self._fitter = fitter


    # `-w walkers.h5 -G -N 200` on the output of a nested sampling run, whose
    # samples are stored in order of increasing weight.
    np.random.seed(0)
    a = np.random.uniform(size=5000)
    w = np.exp(-0.5 * ((a - 0.7) / 0.03) ** 2)
    order = np.argsort(w)
    walkers = [[0, {'a': {'value': v}}, p]
               for v, p in zip(a[order], w[order] / np.sum(w))]
    fitter = ft.Fitter(quiet=True, test=True)
    fitter._maximum_walltime = False
    fitter._draw_above_likelihood = False
    fitter._start_time = time.time()
    ft.model = OneParModel(fitter)
    sampler = Ensembler(fitter, ft.model, 0, num_walkers=200)
    sampler.run(walkers)
    sampler.prepare_output()
    draws = sampler.get_samples()[0][:, 0]
    print('mean %.3f, sd %.3f' % (draws.mean(), draws.std()))
    assert len(set(draws)) == 200
    assert abs(draws.mean() - 0.7) < 0.01 and 0.02 < draws.std() < 0.045
    print('ok')
    sys.exit(0)
