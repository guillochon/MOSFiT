"""Photoelectric absorption in the line-of-sight extinction."""
import os
import sys

import numpy as np

if __name__ == '__main__':
    os.chdir(os.path.join(os.path.dirname(__file__), '..', '..'))
    from mosfit.modules.seds.losextinction import LOSExtinction
    from mosfit.tests.dummies import DummyModel

    KEV_ANG = 12.398419843


    def transmission(waves, nh, z=0.0):
        ext = LOSExtinction(name='ext', model=DummyModel())
        ext._sample_wavelengths = np.atleast_2d(waves)
        return ext.process(
            seds=np.ones_like(ext._sample_wavelengths), nhhost=nh, rvhost=3.1,
            ebv=0.0, redshift=z, all_bands=['x'],
            all_band_indices=np.array([0]), all_frequencies=[None])['seds'][0]


    # Morrison & McCammon (1983), Table 2: sigma E^3 [1e-24 cm^2 keV^3].
    energy = np.array([0.2, 1.0, 2.0, 5.0, 9.0])
    sigma = 1.0e-24 / energy ** 3 * np.array([
        34.6 + 267.9 * 0.2 - 476.1 * 0.04, 120.6 + 169.3 - 47.7,
        202.7 + 104.7 * 2.0 - 17.0 * 4.0, 433.9 - 2.4 * 5.0 + 0.75 * 25.0,
        701.2 + 25.2 * 9.0])
    waves = KEV_ANG / energy[::-1]
    np.testing.assert_allclose(
        transmission(waves, 1.0e21), np.exp(-1.0e21 * sigma[::-1]), rtol=1e-6)
    # The host absorbs in its rest frame.
    np.testing.assert_allclose(
        transmission(waves * 2.0, 1.0e21, z=1.0),
        np.exp(-1.0e21 * sigma[::-1]), rtol=1e-6)
    trans = transmission(np.array([1600.0, 1700.0, 1900.0]), 1.0e18, z=1.0)
    np.testing.assert_allclose(
        trans[:2], transmission(np.array([800.0, 850.0]), 1.0e18), rtol=1e-10)
    print('ok')
    sys.exit(0)
