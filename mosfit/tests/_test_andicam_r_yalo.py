"""ANDICAM R_YALO filter rule points to CTIO/ANDICAM.R_YALO, not B_YALO."""
import os
import sys

if __name__ == '__main__':
    os.chdir(os.path.join(os.path.dirname(__file__), '..', '..'))
    from mosfit.modules.observables.photometry import Photometry
    from mosfit.tests.dummies import DummyModel

    phot = Photometry(name='photometry', model=DummyModel())
    bi = phot.find_band_index('R_YALO', instrument='ANDICAM')
    assert bi >= 0, 'ANDICAM R_YALO band not found'
    svo = phot._unique_bands[bi].get('SVO')
    assert svo == 'CTIO/ANDICAM.R_YALO', svo
    print('ok')
    sys.exit(0)
