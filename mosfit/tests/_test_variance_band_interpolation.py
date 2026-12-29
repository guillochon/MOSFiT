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
    print('ok')
    sys.exit(0)
