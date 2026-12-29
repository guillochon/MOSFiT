"""Burn-in walker redraw in the Ensembler sampler."""
import os
import sys

import numpy as np

if __name__ == '__main__':
    os.chdir(os.path.join(os.path.dirname(__file__), '..', '..'))
    import time

    import mosfit.fitter as ft
    import mosfit.mossampler as ms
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

        def ln_likelihood(self, x):
            return -10.0

        def ln_prior(self, x):
            return 0.0


    def run_case(init_p, init_lnlike, betas, step):
        """Run one burn-in step with fixed sampler state and perturbation."""
        ntemps, nwalkers, ndim = init_p.shape

        class StubSampler(object):
            def __init__(self, *args, **kwargs):
                self.ntemps = ntemps
                self.nwalkers = nwalkers
                self.betas = np.array(betas, dtype=float)
                self.nprop = np.ones((ntemps, nwalkers), dtype=float)
                self.nprop_accepted = np.ones((ntemps, nwalkers), dtype=float)
                self.chain = np.zeros((ntemps, nwalkers, 1, ndim))
                self.lnprobability = np.zeros((ntemps, nwalkers, 1))
                self.lnlikelihood = np.zeros((ntemps, nwalkers, 1))

            def sample(self, p0, iterations=1, gibbs=True):
                p = init_p.copy()
                lnlike = init_lnlike.copy()
                lnprob = self.betas[:, None] * lnlike
                yield p, lnprob, lnlike

            def reset(self):
                pass

        fitter = ft.Fitter(quiet=True, test=True)
        fitter._maximum_walltime = False
        fitter._draw_above_likelihood = False
        fitter._start_time = time.time()
        fitter._maximum_memory = np.inf
        fitter._debug = False
        ft.model = OneParModel(fitter)
        real_ms = ms.MOSSampler
        real_lnl, real_lnp = ft.ln_likelihood, ft.ln_prior
        real_normal, real_randint = np.random.normal, np.random.randint
        try:
            ms.MOSSampler = StubSampler
            ft.ln_likelihood = lambda x: -10.0
            ft.ln_prior = lambda x: 0.0
            np.random.normal = lambda scale=0.01, size=None: np.full(
                size, step, dtype=float)
            # Always pick target walker 1 at temperature 0 (near the edge).
            picks = iter([0, 1] * 20)
            np.random.randint = lambda high: next(picks) % high
            ens = Ensembler(fitter, ft.model, 2, num_walkers=nwalkers,
                            num_temps=ntemps, fracking=False)
            ens.run([])
            return ens._p.copy(), ens._lnprob.copy(), ens._lnlike.copy()
        finally:
            ms.MOSSampler = real_ms
            ft.ln_likelihood, ft.ln_prior = real_lnl, real_lnp
            np.random.normal, np.random.randint = real_normal, real_randint

    # 1. Upper-edge reflection and beta-weighted lnprob for hot walkers.
    p = np.full((2, 6, 1), 0.95)
    lnlike = np.full((2, 6), -10.0)
    p[1, 0, 0] = 0.2
    lnlike[1, 0] = -1000.0
    out_p, out_lnprob, out_lnlike = run_case(p, lnlike, [1.0, 0.2], step=0.10)
    # Reflected from 0.95 + 0.10 = 1.05 back to 0.95 - 0.10 = 0.85, not 1.0.
    np.testing.assert_allclose(out_p[1, 0, 0], 0.85, atol=1e-12)
    # Hot temperature (beta = 0.2) must store beta * ln_like + ln_prior = -2.0.
    np.testing.assert_allclose(out_lnprob[1, 0], -2.0, atol=1e-12)

    # 2. Per-temperature MAD: a distant hot chain must not inflate cold MAD.
    p2 = np.full((2, 10, 1), 0.5)
    lnlike2 = np.full((2, 10), -1000.0)
    lnlike2[0, 0] = -1050.0  # 50 below cold peers (MAD = 5 -> threshold 25)
    p2[0, 0, 0] = 0.1
    out_p2, _, _ = run_case(p2, lnlike2, [1.0, 0.01], step=0.01)
    assert out_p2[0, 0, 0] != 0.1, 'outlier walker at ti=0 was not redrawn'

    # 3. Fracking comparison must use the tempered lnprob for hot chains.
    from types import SimpleNamespace
    p3 = np.full((2, 6, 1), 0.25)
    lnlike3 = np.full((2, 6), -100.0)
    fitter3 = ft.Fitter(quiet=True, test=True)
    fitter3._maximum_walltime = False
    fitter3._draw_above_likelihood = False
    fitter3._start_time = time.time()
    fitter3._maximum_memory = np.inf
    fitter3._debug = False
    ft.model = OneParModel(fitter3)

    class StubSamplerFrack(object):
        def __init__(self, *args, **kwargs):
            self.ntemps = 2
            self.nwalkers = 6
            self.betas = np.array([1.0, 0.2], dtype=float)
            self.nprop = np.ones((2, 6), dtype=float)
            self.nprop_accepted = np.ones((2, 6), dtype=float)
            self.chain = np.zeros((2, 6, 1, 1))
            self.lnprobability = np.zeros((2, 6, 1))
            self.lnlikelihood = np.zeros((2, 6, 1))

        def sample(self, p0, iterations=1, gibbs=True):
            p = p3.copy()
            lnlike = lnlike3.copy()
            lnprob = self.betas[:, None] * lnlike
            yield p, lnprob, lnlike

        def reset(self):
            pass

    real_ms = ms.MOSSampler
    real_lnl, real_lnp, real_frack = ft.ln_likelihood, ft.ln_prior, ft.frack
    real_choice = np.random.choice
    try:
        ms.MOSSampler = StubSamplerFrack
        # Fracking finds a much better point (ln_like = -50 vs -100), so for
        # the hot chain (beta=0.2) tempered lnprob improves from -20 to -10,
        # even though untempered -bh.fun = -50 < -20.
        ft.ln_likelihood = lambda x: -50.0
        ft.ln_prior = lambda x: 0.0
        ft.frack = lambda arg: SimpleNamespace(
            x=np.array([0.75]), fun=50.0)
        # Pick index 6 -> (wi=1, ti=0), the hot chain.
        np.random.choice = lambda a, size=None, replace=True, p=None: [6]
        ens3 = Ensembler(fitter3, ft.model, 1, burn=1, num_walkers=6,
                         num_temps=2, fracking=True, frack_step=1)
        ens3.run([])
        np.testing.assert_allclose(ens3._p[1, 0, 0], 0.75, atol=1e-12)
        np.testing.assert_allclose(ens3._lnprob[1, 0], -10.0, atol=1e-12)
        np.testing.assert_allclose(ens3._lnlike[1, 0], -50.0, atol=1e-12)
    finally:
        ms.MOSSampler = real_ms
        ft.ln_likelihood, ft.ln_prior, ft.frack = (
            real_lnl, real_lnp, real_frack)
        np.random.choice = real_choice

    print('ok')
    sys.exit(0)
