"""Parameters with identical minimum and maximum values."""
import os
import sys

import numpy as np

if __name__ == '__main__':
    os.chdir(os.path.join(os.path.dirname(__file__), '..', '..'))
    from mosfit.modules.parameters.parameter import Parameter
    from mosfit.tests.dummies import DummyModel

    # `min_value` == `max_value` fixes the parameter to that value, not to the
    # default of the model file.
    for default in ({}, {'value': 0.2}):
        par = Parameter(name='kappa', model=DummyModel(), min_value=0.3,
                        max_value=0.3, **default)
        assert par.process()['kappa'] == 0.3, par.process()
    print('ok')
    sys.exit(0)
