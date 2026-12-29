"""Consistency of the prior densities with the prior transforms."""
import os
import sys

import numpy as np

if __name__ == '__main__':
    os.chdir(os.path.join(os.path.dirname(__file__), '..', '..'))
    import tempfile

    from mosfit.modules.parameters.arbitrary import Arbitrary
    from mosfit.modules.parameters.gaussian import Gaussian
    from mosfit.modules.parameters.kroupa import Kroupa
    from mosfit.modules.parameters.powerlaw import PowerLaw
    from mosfit.tests.dummies import DummyModel


    def make(cls, **kwargs):
        return cls(name='p', model=DummyModel(), **kwargs)


    def check(par):
        """`lnprior_pdf` must be the density that `prior_icdf` samples."""
        u = np.linspace(0.01, 0.99, 2001)
        x = np.array([float(par.prior_icdf(v)) for v in u])
        ref = -np.log(np.gradient(x, u))
        diff = np.array([float(par.lnprior_pdf(v)) for v in x]) - ref
        assert np.ptp(diff[5:-5]) < 0.02, (type(par).__name__, np.ptp(diff[5:-5]))


    check(make(PowerLaw, min_value=1.0, max_value=10.0, alpha=3.0))
    check(make(PowerLaw, min_value=1e3, max_value=1e5, alpha=-2.0, log=True))
    check(make(Kroupa, min_value=0.1, max_value=30.0))
    check(make(Gaussian, min_value=-3.0, max_value=5.0, mu=0.0, sigma=1.0))
    check(make(Gaussian, min_value=0.1, max_value=10.0, mu=1.0, sigma=0.3,
               log=True))
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'prior.csv')
        with open(path, 'w') as f:
            f.write('X,Y\n0,1\n5,6\n10,11\n')
        for log in (False, True):
            par = make(Arbitrary, min_value=1.0, max_value=10.0, filename=path,
                       log=log)
            check(par)
            # p(v) = 1 + v on [1, 10]: the median solves v + v^2 / 2 = 30.75.
            np.testing.assert_allclose(par.value(par.prior_icdf(0.5)),
                                       np.sqrt(62.5) - 1.0, rtol=1e-4)
            assert par.prior_icdf(0.0) == 0.0 and par.prior_icdf(1.0) == 1.0
    print('ok')
    sys.exit(0)
