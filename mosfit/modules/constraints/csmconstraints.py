"""Definitions for the `CSMConstraints` class."""
import os

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from mosfit.constants import KM_CGS, LIKELIHOOD_FLOOR, M_SUN_CGS
from mosfit.modules.constraints.constraint import Constraint


# Important: Only define one ``Module`` class per file.


class CSMConstraints(Constraint):
    """CSM constraints.

    1. R0 <= Rph <= Rcsm. The photospheric radius is within the CSM
    2. td < ts. The diffusion time is less than the shock crossing time.

    The self-similar constants (beta_F, A) are interpolated in (n, s) from the
    same table the `CSM` engine uses, so the constraint is consistent with the
    engine for any 0 <= s <= 2 (previously s = 2 values were used for all
    s != 0).

    Note: this module is currently not used by the `csm` or `csmni` models.
    It was listed in both, but its score modifier never reached the
    likelihood (the generic `constraint` module from `model.json`, which
    returns 0, overwrote it), so it has never affected a fit. It was removed
    from those models to make that explicit. To enforce it, add it back and
    point the model's `likelihood` at it, e.g.
    ``"likelihood": {"kind": "objective",
    "inputs": ["diagonal", "csmconstraints"]}``. Note that in a large SN IIn
    posterior sample most draws violate condition 2, and its diffusion time
    differs from the one used by `diffusion_csm`.
    """

    def __init__(self, **kwargs):
        """Initialize module."""
        super(CSMConstraints, self).__init__(**kwargs)
        csm_file = os.path.join(os.path.dirname(__file__), '..', '..',
                                'models', 'csm', 'data', 'csm_table.dat')
        ss, ns, Bfs, _, As = np.loadtxt(csm_file, delimiter=',', unpack=True)
        ss, ns = np.unique(ss), np.unique(ns)
        self._Bf_func = RegularGridInterpolator(
            (ns, ss), np.reshape(Bfs, (len(ss), len(ns))).T)
        self._A_func = RegularGridInterpolator(
            (ns, ss), np.reshape(As, (len(ss), len(ns))).T)

    def process(self, **kwargs):
        """Process module. Add constraints below."""
        self._score_modifier = 0.0

        self._n = kwargs[self.key('n')]
        self._delta = kwargs[self.key('delta')]
        self._mejecta = kwargs[self.key('mejecta')] * M_SUN_CGS
        self._vejecta = kwargs[self.key('vejecta')] * KM_CGS
        self._kappa = kwargs[self.key('kappa')]
        self._rho = kwargs[self.key('rho')]
        self._r0 = kwargs[self.key('r0')] * 1.496e13  # AU to cm
        self._s = kwargs[self.key('s')]
        self._mcsm = kwargs[self.key('mcsm')] * M_SUN_CGS
        self._Esn = 3. * self._vejecta ** 2 * self._mejecta / 10.

        beta_f = self._Bf_func([self._n, self._s])[0]
        A = self._A_func([self._n, self._s])[0]

        self._gn = (1.0 / (4.0 * np.pi * (self._n - self._delta)) * (
            2.0 * (5.0 - self._delta) * (self._n - 5.0) * self._Esn) ** (
                (self._n - 3.) / 2.0) / (
                    (3.0 - self._delta) * (self._n - 3.0) * self._mejecta) ** (
                        (self._n - 5.0) / 2.0)
        )  # g ** n is scaling parameter for ejecta density profile
        self._q = self._rho * self._r0 ** self._s
        self._R_csm = ((3. - self._s) / (4. * np.pi * self._q) *
                       self._mcsm + self._r0 ** (3. - self._s)) ** (
                           1. / (3. - self._s))
        self._R_ph = (self._R_csm ** (1. - self._s) - 2. * (1. - self._s) /
                      (3. * self._kappa * self._q)) ** (1. / (1. - self._s))
        # mass of the optically thick CSM (tau > 2/3)
        self._Mcsm_th = 4.0 * np.pi * self._q / (3.0 - self._s) * (
            self._R_ph ** (3.0 - self._s) - self._r0 ** (3.0 - self._s))
        self._ts = (
            (self._R_csm - self._r0) / beta_f / (A * self._gn / self._q) ** (
                1. / (self._n - self._s))) ** ((self._n - self._s) /
                                               (self._n - 3))
        self._td = np.sqrt(2. * self._kappa * self._Mcsm_th /
                           (self._vejecta * 13.7 * 3.e10))
        # Constraint 1: R0<= Rph <= Rcsm
        if (self._R_csm < self._R_ph) | (self._r0 > self._R_ph):
            self._score_modifier += LIKELIHOOD_FLOOR

        # Constraint 2: td < ts
        if (self._ts < self._td):
            self._score_modifier += LIKELIHOOD_FLOOR
        return {self.key('score_modifier'): self._score_modifier}
