"""Definitions for the `SLSNConstraints` class."""
import numpy as np
from astrocats.catalog.source import SOURCE

from mosfit.constants import DAY_CGS, KM_CGS, M_SUN_CGS, M_P_CGS, MEV_CGS
from mosfit.modules.constraints.constraint import Constraint


# Important: Only define one ``Module`` class per file.


class SLSNConstraints(Constraint):
    """SLSN constraints.

    1. Kinetic energy cannot excede magnetar rotational energy
    2. Ejecta remain optically thick to thermal photons for at least 100d
    """

    _REFERENCES = [
        {SOURCE.BIBCODE: '2017arXiv170600825N'}
    ]

    def __init__(self, **kwargs):
        """Initialize module."""
        super(SLSNConstraints, self).__init__(**kwargs)
        self._wants_dense = True

        # Energy from burning Nickel
        self._excess_constant = -(
            56.0 / 4.0 * 2.4249 - 53.9037) / M_P_CGS * MEV_CGS

    def process(self, **kwargs):
        """Process module. Add constraints below."""
        self._score_modifier = 0.0
        self._Pspin = kwargs[self.key('Pspin')]
        self._Mns = kwargs[self.key('Mns')]
        self._mejecta = kwargs[self.key('mejecta')] * M_SUN_CGS
        self._vejecta = kwargs[self.key('vejecta')] * KM_CGS
        self._kappa = kwargs[self.key('kappa')]
        self._times = kwargs[self.key('dense_times')]
        self._rest_t_explosion = kwargs[self.key('resttexplosion')]
        self._lums = kwargs[self.key('dense_luminosities')]
        self._neutrino_energy = kwargs[self.key('neutrino_energy')]
        self._t_neb_min = kwargs[self.key('tnebular_min')]
        self._fnickel = kwargs[self.key('fnickel')]

        # Magnetar rotational energy
        self._Ep = 2.6e52 * (self._Mns / 1.4) ** (3. /
                                                  2.) * self._Pspin ** (-2)

        # Ejecta kinetic energy
        self._Ek = 0.5 * self._mejecta * (self._vejecta) ** 2

        # Construct array of rest-frame times since explosion
        norm_times = self._times - self._rest_t_explosion

        # Maximum energy from burning, assumes pure Helium to Nickel.
        self._Emax = self._excess_constant * self._mejecta * self._fnickel

        # Shift array to get delta_t between observations
        shift_times = norm_times[:-1]
        shift_times = np.insert(shift_times, 0, 0.0)

        norm_times[norm_times < 0] = 0.0
        shift_times[shift_times < 0] = 0.0

        L_arr = np.array(self._lums)

        # integrate bolometric light curve to find radiative losses
        E_rad = sum(L_arr * (norm_times - shift_times) * DAY_CGS)

        # Kinetic energy < magnetar energy - radiative loss + neutrinos (10^51)
        if self._Ek > (self._Ep + self._Emax) - E_rad + self._neutrino_energy:
            self._score_modifier += -(
                self._Ek - ((self._Ep + self._Emax) - E_rad + self._neutrino_energy)) ** 2 / (
                    2 * self._neutrino_energy ** 2)

        # Kinetic energy > radiative loss and > neutrino energy
        Ek_min = max(E_rad, self._neutrino_energy)
        if self._Ek < Ek_min:
            self._score_modifier += -(Ek_min - self._Ek) ** 2 / (
                2 * self._neutrino_energy ** 2)

        # Time from explosion at which optical depth in ejecta reaches tau=1
        t_nebular = np.sqrt(3 * self._kappa * self._mejecta / (
            4 * np.pi * self._vejecta ** 2)) / DAY_CGS

        # Penalty if t_nebular<observed t_nebular (scaled so that penalty ~100
        # at t_obs-t_neb=50)
        if t_nebular < self._t_neb_min:
            self._score_modifier += -((self._t_neb_min -
                                       t_nebular) ** 2 / (2. * 3.5 ** 2))

        return {self.key('score_modifier'): self._score_modifier}
