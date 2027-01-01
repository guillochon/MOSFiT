"""Phases of the rest-frame SED source."""
import os
import sys

import numpy as np

if __name__ == '__main__':
    os.chdir(os.path.join(os.path.dirname(__file__), '..', '..'))
    from mosfit.lynx import LynxSource

    waves = np.linspace(3000.0, 9000.0, 5)
    pars = {'mejecta': 5.0, 'vejecta': 1.0e4}
    ref = LynxSource(model='slsn', phases=np.array([0.0, 10.0, 20.0, 40.0]),
                     wavelengths=waves).compute_sed(parameters=pars)
    assert np.all(ref[0] == 0.0) and np.all(ref[1:] > 0.0)
    for phases, rows in (([40.0, 10.0, 20.0, 0.0], [3, 1, 2, 0]),
                         ([-5.0, 0.0, 10.0, 20.0, 40.0], [0, 0, 1, 2, 3]),
                         ([10.0, 10.0, 40.0], [1, 1, 3])):
        src = LynxSource(model='slsn', phases=np.array(phases),
                         wavelengths=waves)
        out = src.compute_sed(parameters=pars)
        np.testing.assert_allclose(out, ref[rows], rtol=0.01,
                                   err_msg=str(phases))
        assert np.isclose(src.minphase(), min(0.0, min(phases)))
    print('ok')
    sys.exit(0)
