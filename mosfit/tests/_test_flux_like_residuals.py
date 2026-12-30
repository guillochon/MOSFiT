"""Residuals and errors of count rates, flux densities and luminosities."""
import os
import sys

import numpy as np

if __name__ == '__main__':
    os.chdir(os.path.join(os.path.dirname(__file__), '..', '..'))
    from mosfit.modules.arrays.diagonal import Diagonal
    from mosfit.modules.arrays.kernel import Kernel
    from mosfit.tests.dummies import DummyModel

    KEYS = {'magnitude': 'magnitudes', 'countrate': 'countrates',
            'fluxdensity': 'fluxdensities', 'luminosity': 'observed_luminosities'}


    def run(otype, obs, model, ul=False, err=None, upper=None, lower=None,
            variance=0.0):
        kwargs = {'u_fluxdensities': [None]}
        for key in KEYS.values():
            for pre in ('', 'e_', 'e_upper_', 'e_lower_'):
                kwargs[pre + key] = [None]
        key = KEYS[otype]
        kwargs.update({
            key: [obs], 'e_' + key: [err], 'e_upper_' + key: [upper],
            'e_lower_' + key: [lower], 'upperlimits': [ul], 'observed': [True],
            'observation_types': np.array([otype], dtype=object),
            'model_observations': np.array([model]), 'variance': variance,
            'default_upper_limit_error': 0.1, 'default_no_error_bar_error': 0.0,
            'all_times': [1.0], 'all_band_indices': [0],
            'all_frequencies': [None]})
        kernel = Kernel(name='k', model=DummyModel())
        kernel.receive_requests(average_wavelengths=[5000.0])
        noise = kernel.process(**kwargs)['obandvs'][0]
        out = Diagonal(name='d', model=DummyModel()).process(**kwargs)
        return out['kresiduals'][0], np.sqrt(out['kdiagonal'][0]), noise


    for otype in ('countrate', 'fluxdensity', 'luminosity'):
        # Upper limits: only a brighter model is penalised, with the given error.
        np.testing.assert_allclose(
            run(otype, 10.0, 14.0, ul=True, err=2.0)[:2], [4.0, 2.0])
        assert run(otype, 10.0, 6.0, ul=True, err=2.0)[0] == 0.0
        # Asymmetric errors: +4 / -1.
        assert run(otype, 10.0, 14.0, upper=4.0, lower=1.0)[1] == 4.0
        assert run(otype, 10.0, 9.0, upper=4.0, lower=1.0)[1] == 1.0
        # The white-noise term is a magnitude error on the model value.
        np.testing.assert_allclose(
            run(otype, 10.0, 9.0, err=1.0, variance=0.2)[2],
            9.0 * (10.0 ** 0.08 - 1.0))
    # Magnitudes keep their meaning: "upper" is brighter, as in `astrocats`.
    assert run('magnitude', 20.0, 19.0, ul=True, err=0.1)[0] == 1.0
    assert run('magnitude', 20.0, 21.0, ul=True, err=0.1)[0] == 0.0
    assert np.isclose(run('magnitude', 20.0, 20.5, upper=0.1, lower=0.5)[1], 0.5)
    # A luminosity limit without error bar gets 0.1 mag, not 0.1 erg / s.
    np.testing.assert_allclose(
        run('luminosity', 1e42, 2e42, ul=True)[1], 1e42 * (10 ** 0.04 - 1.0))

    # A NaN model value on a flux-like upper limit must yield -inf, not a
    # finite score from clamping NaN variance to MIN_COV_TERM.
    from mosfit.modules.objectives.likelihood import Likelihood
    like = Likelihood(name='likelihood', model=DummyModel())
    for otype in ('countrate', 'fluxdensity', 'luminosity'):
        resid, err, noise = run(
            otype, 10.0, np.nan, ul=True, err=2.0, variance=0.1)
        val = like.process(
            fractions=[0.5], model_observations=np.array([np.nan]),
            observed=[True], upperlimits=[True],
            obandvs=np.array([noise]), kdiagonal=np.array([err ** 2]),
            kresiduals=np.array([resid]))['value']
        assert val == -np.inf, (otype, val)
    print('ok')
    sys.exit(0)
