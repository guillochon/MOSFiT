"""Definitions for the `LOSExtinction` class."""
from collections import OrderedDict

import astropy.constants as c
import astropy.units as u
import numpy as np
from mosfit.modules.seds.sed import SED

from extinction import apply as eapp
from extinction import odonnell94


# Important: Only define one ``Module`` class per file.


class LOSExtinction(SED):
    """Adds extinction to SED from both host galaxy and MW."""

    MW_RV = 3.1
    H_CGS = c.h.cgs.value
    C_CGS = c.c.cgs.value
    H_C_CGS = c.h.cgs.value * c.c.cgs.value
    ANG_CGS = u.Angstrom.cgs.scale
    KEV_CGS = u.keV.cgs.scale
    LYMAN = 912.0

    def __init__(self, **kwargs):
        """Initialize module."""
        super(LOSExtinction, self).__init__(**kwargs)

        self._ref_table = {
            '1': [
                {'bibcode': '1994ApJ...422..158O'}
            ],
            '2': [
                {'bibcode': '1983ApJ...270..119M'},
                {'bibcode': '1994AJ....107.2108R'}
            ]
        }

        self._mm83 = np.array(
            [[0.03, 17.3, 608.1, -2150.0],
             [0.1, 34.6, 267.9, -476.1],
             [0.284, 78.1, 18.8, 4.3],
             [0.4, 71.4, 66.8, -51.4],
             [0.532, 95.5, 145.8, -61.1],
             [0.707, 308.9, -380.6, 294.0],
             [0.867, 120.6, 169.3, -47.7],
             [1.303, 141.3, 146.8, -31.5],
             [1.84, 202.7, 104.7, -17.0],
             [2.471, 342.7, 18.7, 0.0],
             [3.21, 352.2, 18.7, 0.0],
             [4.038, 433.9, -2.4, 0.75],
             [7.111, 629.0, 30.9, 0.0],
             [8.331, 701.2, 25.2, 0.0]
             ])
        self._min_xray = 0.03
        self._max_xray = 10.0
        # Shortest wavelength covered by the table, in Angstroms.
        self._min_wavelength = self.H_C_CGS / (
            self._max_xray * self.KEV_CGS) / self.ANG_CGS
        self._almin = 1.0e-24 * (
            self._mm83[0, 1] + self._mm83[0, 2] * self._min_xray +
            self._mm83[0, 3] * self._min_xray ** 2) / self._min_xray ** 3
        self._almax = 1.0e-24 * (
            self._mm83[-1, 1] + self._mm83[-1, 2] * self._max_xray +
            self._mm83[-1, 3] * self._max_xray ** 2) / self._max_xray ** 3

    def process(self, **kwargs):
        """Process module."""
        #kwargs = self.prepare_input(self.key('luminosities'), **kwargs)
        if getattr(self._model._fitter, '_lynx', False):
            # Rest-frame SEDs are handed to the caller unreddened: dust along
            # the line of sight belongs to whoever places the source on the
            # sky, not to the source model itself.
            ret = {
                'sample_wavelengths': self._sample_wavelengths,
                self.key('seds'): self.as_rectangular_seds(
                    kwargs[self.key('seds')]),
                self.key('avhost'): 0.0,
                'sesn_valid_mask': kwargs.get('sesn_valid_mask'),
            }
            ps = kwargs.get('emulator_preset_systematic_mag')
            if ps is not None:
                ret['emulator_preset_systematic_mag'] = ps
            return ret
        self.preprocess(**kwargs)
        zp1 = 1.0 + kwargs[self.key('redshift')]
        self._seds = self.as_rectangular_seds(kwargs[self.key('seds')])
        #print("in losextinction, seds: "+str(self._seds))
        self._nh_host = kwargs[self.key('nhhost')]
        self._rv_host = kwargs[self.key('rvhost')]
        self._bands = kwargs['all_bands']
        self._band_indices = kwargs['all_band_indices']
        self._frequencies = kwargs['all_frequencies']
        self._band_rest_wavelengths = self._sample_wavelengths / zp1

        av_host = self._nh_host / 1.8e21

        extinct_cache = OrderedDict()
        band_indices = np.asarray(self._band_indices)
        unique_bis = np.unique(band_indices[band_indices >= 0])
        for bi in unique_bis:
            bi = int(bi)
            extinct_cache[bi] = np.zeros_like(
                self._band_rest_wavelengths[bi])
            # The host reddens in its own rest frame.
            ind, x_ind = self._regimes(self._band_rest_wavelengths[bi])
            if np.any(ind):
                extinct_cache[bi][ind] = odonnell94(
                    self._band_rest_wavelengths[bi][ind],
                    av_host, self._rv_host)
            if np.any(x_ind):
                extinct_cache[bi][x_ind] = self.mm83(
                    self._nh_host,
                    self._band_rest_wavelengths[bi][x_ind])
            ext = np.asarray(self._mw_extinct[bi] + extinct_cache[bi],
                             dtype=float)
            idx = np.flatnonzero(band_indices == bi)
            factor = eapp(ext, np.ones_like(ext), inplace=False)
            self._seds[idx] *= factor

        # Units of `seds` is ergs / s / Angstrom.
        ret = {
            'sample_wavelengths': self._sample_wavelengths,
            self.key('seds'): self._seds,
            self.key('avhost'): av_host,
            'sesn_valid_mask': kwargs.get('sesn_valid_mask'),  # ← forward it
        }
        ps = kwargs.get('emulator_preset_systematic_mag')
        if ps is not None:
            ret['emulator_preset_systematic_mag'] = ps
        return ret

    def preprocess(self, **kwargs):
        """Preprocess module."""
        if self._preprocessed:
            return
        self._ebv = kwargs[self.key('ebv')]
        self._av_mw = self.MW_RV * self._ebv
        self._nh_mw = self._av_mw * 1.8e21
        # Pre-calculate LOS dust from MW for all bands
        self._mw_extinct = np.zeros_like(self._sample_wavelengths)
        add_refs = set()
        for si, sw in enumerate(self._sample_wavelengths):
            ind, x_ind = self._regimes(sw)
            if len(ind) > 0:
                self._mw_extinct[si][ind] = odonnell94(
                    sw[ind], self._av_mw, self.MW_RV)
                add_refs.add('1')
            if len(x_ind) > 0:
                self._mw_extinct[si][x_ind] = self.mm83(
                    self._nh_mw, sw[x_ind])
                add_refs.add('2')
        for ref in list(add_refs):
            self._REFERENCES.extend(self._ref_table[ref])
        self._preprocessed = True

    def _regimes(self, waves):
        """Masks of the wavelengths with dust and with X-ray extinction.

        Photoelectric absorption is intentionally cut off above ``_max_xray``
        (10 keV, i.e. below ``_min_wavelength``), so the ``E^-3`` extrapolation
        above 10 keV in ``mm83`` is never reached from ``process`` /
        ``preprocess``.
        """
        return (waves >= self.LYMAN,
                (waves >= self._min_wavelength) & (waves < self.LYMAN))

    def mm83(self, nh, waves):
        """X-ray extinction in the ISM from Morisson & McCammon 1983.

        Returned in magnitudes, like the dust extinction laws.
        """
        waves = np.asarray(waves, dtype=float)
        y = self.H_C_CGS / (waves * self.ANG_CGS * self.KEV_CGS)
        i = np.clip(np.searchsorted(self._mm83[:, 0], y) - 1, 0, None)
        al = 1.0e-24 * (
            self._mm83[i, 1] + self._mm83[i, 2] * y +
            self._mm83[i, 3] * y ** 2) / y ** 3
        # Extrapolate as E^-3 outside of the tabulated range (the >10 keV
        # branch is only reached when `mm83` is called directly; `process`
        # intentionally cuts off absorption above `_max_xray` = 10 keV).
        al = np.where(
            y < self._min_xray, self._almin * (self._min_xray / y) ** 3, al)
        al = np.where(
            y > self._max_xray, self._almax * (self._max_xray / y) ** 3, al)
        return 2.5 / np.log(10.0) * nh * al
