"""Radio flux densities and X-ray count rates."""
import os
import sys

import numpy as np

if __name__ == '__main__':
    os.chdir(os.path.join(os.path.dirname(__file__), '..', '..'))
    import astropy.constants as c
    from astropy.cosmology import Planck15
    from schwimmbad import SerialPool

    from mosfit.fitter import Fitter
    from mosfit.model import Model

    z = 0.5
    rows = [{'time': str(t), 'band': 'V', 'magnitude': '20',
             'e_magnitude': '0.1'} for t in (100.0, 130.0)]
    rows.append({'time': '120.0', 'frequency': '10', 'u_frequency': 'GHz',
                 'fluxdensity': '100', 'e_fluxdensity': '10',
                 'u_fluxdensity': '\u00b5Jy'})
    data = {'sn': {'name': 'sn', 'photometry': rows, 'ebv': [{'value': '0'}],
                   'redshift': [{'value': str(z)}]}}
    fitter = Fitter(test=True, quiet=True, exit_on_prompt=True)
    model = Model(model='ic', data=data, test=True, fitter=fitter,
                  printer=fitter._printer, pool=SerialPool())
    # `ic` declares support for radio data, so the row must be kept.
    assert model.load_data(data, event_name='sn', smooth_times=3)
    x = np.full(model.get_num_free_parameters(), 0.5)
    dist = 4.0 * np.pi * Planck15.luminosity_distance(z).to('cm').value ** 2
    nu = 1.0e10 * (1.0 + z)
    for root in ('objective', 'output'):
        out = model.run_stack(x, root=root)
        otypes = out['observation_types']
        assert 'fluxdensity' in otypes, 'radio data was dropped'
        for i in np.flatnonzero(otypes == 'fluxdensity'):
            lum_nu = (out['seds'][i][0] * 1.0e8 * c.c.cgs.value / nu ** 2)
            np.testing.assert_allclose(
                out['model_observations'][i], (1.0 + z) * lum_nu / dist,
                rtol=1e-6)
            assert lum_nu > 0.0

    # A 10 sigma miss of a 100 uJy point has to cost 50 in ln(L).
    from mosfit.modules.objectives.likelihood import Likelihood
    from mosfit.tests.dummies import DummyModel
    like = Likelihood(name='likelihood', model=DummyModel())
    vals = [like.process(
        fractions=[0.5], model_observations=np.array([1e-27]),
        observed=[True], upperlimits=[False], obandvs=np.array([0.0]),
        kdiagonal=np.array([1e-28 ** 2]), kresiduals=np.array([r]))['value']
        for r in (0.0, 1e-27)]
    np.testing.assert_allclose(vals[0] - vals[1], 50.0)

    # --- X-ray count rates from effective-area curves.
    from mosfit.constants import FOUR_PI, H_C_ANG_CGS, MPC_CGS
    from mosfit.modules.observables.photometry import Photometry
    from mosfit.tests.dummies import DummyModel

    KEV = 1.602176634e-9
    for inst, fname in (('ACIS-S', 'chandra_acis-s'), ('PN', 'xmm_pn_medium'),
                        ('XRT', 'swift_xrt_pc'), ('PSPC', 'rosat_pspc_r4tor7')):
        phot = Photometry(name='photometry', model=DummyModel())
        bi = [i for i, b in enumerate(phot._unique_bands)
              if b['name'] == '' and b['instruments'] == inst][0]
        phot.load_bands([bi])
        phot._preprocessed = True
        # A line at 1.5 keV: rate = photon luminosity x area / (4 pi d^2).
        energy, area = np.loadtxt(os.path.join(
            'mosfit', 'modules', 'observables', 'filters', fname + '.area'),
            usecols=(0, 1)).T
        lam = H_C_ANG_CGS / (1.5 * KEV)
        wavs = lam + np.linspace(-0.05, 0.05, 25)
        grid = np.tile(np.linspace(0.0, 1.0, 25), (len(phot._unique_bands), 1))
        grid[bi] = wavs
        seds = 1.0e40 * np.exp(-0.5 * ((wavs - lam) / 0.01) ** 2)[None, :]
        lum = np.trapezoid(seds[0], wavs)
        out = phot.process(
            all_band_indices=np.array([bi]),
            observation_types=np.array(['countrate'], dtype=object),
            observed=np.array([True]), lumdist=100.0, redshift=0.0,
            luminosities=np.array([1.0e40]), sample_wavelengths=grid, seds=seds,
            all_frequencies=np.array([None], dtype=object))
        rate = lum / (1.5 * KEV) * np.interp(1.5, energy, area) / (
            FOUR_PI * (100.0 * MPC_CGS) ** 2)
        np.testing.assert_allclose(
            out['model_observations'][0], rate, rtol=0.01, err_msg=inst)
    print('ok')
    sys.exit(0)
