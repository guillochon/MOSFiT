"""Definitions for the `arbitrary` class."""
import numpy as np
import pandas as pd

from mosfit.modules.parameters.parameter import Parameter

# Important: Only define one ``Module`` class per file.


class Arbitrary(Parameter):
    """Parameter with Arbitrary prior.

    The prior is read from a file with two columns, headed ``X`` (value of the
    parameter) and ``Y`` (its probability density, which does not have to be
    normalized), and interpolated linearly.

    Contribution by Peter S. H. Cheung
    """

    N_GRID = 10000

    def __init__(self, **kwargs):
        """Initialize module."""
        super(Arbitrary, self).__init__(**kwargs)
        self._filename = kwargs.get(self.key('filename'), None)
        if self._min_value is None or self._max_value is None:
            return

        table = pd.read_csv(self._filename, header=0).sort_values('X')
        self._px = table.X.to_numpy(dtype=float)
        self._py = table.Y.to_numpy(dtype=float)

        # Tabulate the CDF on the coordinate that is sampled, which is
        # ln(value) for logarithmic parameters.
        self._x = np.linspace(self._min_value, self._max_value, self.N_GRID)
        pdf = self._pdf(self._x)
        self._cdf = np.concatenate(([0.0], np.cumsum(
            0.5 * (pdf[1:] + pdf[:-1]) * np.diff(self._x))))
        if not self._cdf[-1] > 0.0:
            raise ValueError(
                'Prior for `{}` is zero within its range!'.format(self._name))
        self._norm = self._cdf[-1]
        self._cdf /= self._norm

    def _pdf(self, coord):
        """Density of the sampled coordinate, up to normalization."""
        value = np.exp(coord) if self._log else np.asarray(coord)
        # Keep round-off from pushing the ends out of the table.
        for edge in (self._px[0], self._px[-1]):
            value = np.where(np.isclose(value, edge, rtol=1e-12), edge, value)
        pdf = np.interp(value, self._px, self._py, left=0.0, right=0.0)
        return pdf * value if self._log else pdf

    def lnprior_pdf(self, x):
        """Evaluate natural log of probability density function."""
        value = self.value(x)
        if self._log:
            value = np.log(value)
        with np.errstate(divide='ignore'):
            return np.log(self._pdf(value) / self._norm)

    def prior_icdf(self, u):
        """Evaluate inverse cumulative density function."""
        value = np.interp(u, self._cdf, self._x)
        return (value - self._min_value) / (self._max_value - self._min_value)
