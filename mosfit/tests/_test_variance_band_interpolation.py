"""Band-dependent variances between the anchor bands."""
import os
import sys

import numpy as np

if __name__ == '__main__':
    os.chdir(os.path.join(os.path.dirname(__file__), '..', '..'))
    from mosfit.modules.arrays.kernel import Kernel
    from mosfit.modules.observables.photometry import Photometry
    from mosfit.tests.dummies import DummyModel

    waves = np.array([4000.0, 4500.0, 5900.0, 6000.0, 7000.0])
    phot = Photometry(name='photometry', model=DummyModel())
    phot._average_wavelengths = waves
    phot.set_variance_bands([[4000.0, 'B'], [6000.0, 'R']])
    kernel = Kernel(name='kernel', model=DummyModel())
    kernel.receive_requests(average_wavelengths=waves,
                            variance_bands=phot._variance_bands)
    n = len(waves) + 1
    kwargs = {k: [None] * n for k in (
        'magnitudes', 'fluxdensities', 'countrates', 'observed_luminosities',
        'all_frequencies')}
    kwargs.update({'variance-band-B': 0.1, 'variance-band-R': 0.9})
    out = kernel.process(
        variance=0.05, all_times=np.arange(n, dtype=float),
        all_band_indices=np.append(np.arange(len(waves)), -2),
        observed=np.ones(n, dtype=bool), model_observations=np.full(n, 20.0),
        observation_types=np.array(['magnitude'] * n, dtype=object), **kwargs)
    np.testing.assert_allclose(
        out['abandvs'],
        np.append(np.interp(waves, [4000.0, 6000.0], [0.1, 0.9]), 0.05))

    # X-ray bands have an empty name '' stored under `variance-band-`. Radio
    # and bolometric rows (negative band indices) must still use the general
    # variance rather than picking up the X-ray band variance.
    xray_waves = np.array([5.0, 4000.0])
    phot_x = Photometry(name='photometry', model=DummyModel())
    phot_x._average_wavelengths = xray_waves
    phot_x.set_variance_bands([[5.0, ''], [4000.0, 'B']])
    kernel_x = Kernel(name='kernel', model=DummyModel())
    kernel_x.receive_requests(average_wavelengths=xray_waves,
                              variance_bands=phot_x._variance_bands)
    m = 4
    kwargs_x = {k: [None] * m for k in (
        'magnitudes', 'fluxdensities', 'countrates', 'observed_luminosities')}
    kwargs_x['all_frequencies'] = [None, None, 1.0e10, None]
    kwargs_x.update({'variance-band-': 0.7, 'variance-band-B': 0.1})
    models_x = np.array([2.0, 20.0, 1.0e-26, 1.0e41])
    out_x = kernel_x.process(
        variance=0.05, all_times=np.arange(m, dtype=float),
        all_band_indices=np.array([0, 1, -1, -2]),
        observed=np.ones(m, dtype=bool), model_observations=models_x,
        observation_types=np.array(
            ['countrate', 'magnitude', 'fluxdensity', 'luminosity'],
            dtype=object),
        **kwargs_x)
    expected_x = np.array([
        (10.0 ** (0.7 / 2.5) - 1.0) * models_x[0],
        0.1,
        (10.0 ** (0.05 / 2.5) - 1.0) * models_x[2],
        (10.0 ** (0.05 / 2.5) - 1.0) * models_x[3],
    ])
    np.testing.assert_allclose(out_x['abandvs'], expected_x)
    print('ok')
    sys.exit(0)
