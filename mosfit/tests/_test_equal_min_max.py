"""Parameters with identical minimum and maximum values."""
import os
import sys
import tempfile

if __name__ == '__main__':
    os.chdir(os.path.join(os.path.dirname(__file__), '..', '..'))
    from mosfit.modules.parameters.arbitrary import Arbitrary
    from mosfit.modules.parameters.parameter import Parameter
    from mosfit.modules.parameters.powerlaw import PowerLaw
    from mosfit.tests.dummies import DummyModel

    # `min_value` == `max_value` fixes the parameter to that value, not to the
    # default of the model file.
    for default in ({}, {'value': 0.2}):
        par = Parameter(name='kappa', model=DummyModel(), min_value=0.3,
                        max_value=0.3, **default)
        assert par.process()['kappa'] == 0.3, par.process()

        pl = PowerLaw(name='pl', model=DummyModel(), alpha=-2.0,
                      min_value=0.3, max_value=0.3, **default)
        assert pl.process()['pl'] == 0.3, pl.process()

    pl_fixed = PowerLaw(name='pl', model=DummyModel(), alpha=-2.0, value=0.5)
    assert pl_fixed.process()['pl'] == 0.5, pl_fixed.process()

    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv',
                                     delete=False) as tf:
        tf.write('X,Y\n0.1,1.0\n1.0,1.0\n')
        prior_path = tf.name
    try:
        for default in ({}, {'value': 0.2}):
            arb = Arbitrary(name='arb', model=DummyModel(),
                            filename=prior_path, min_value=0.3,
                            max_value=0.3, **default)
            assert arb.process()['arb'] == 0.3, arb.process()
        arb_fixed = Arbitrary(name='arb', model=DummyModel(),
                              filename=prior_path, value=0.5)
        assert arb_fixed.process()['arb'] == 0.5, arb_fixed.process()
    finally:
        os.unlink(prior_path)

    print('ok')
    sys.exit(0)
