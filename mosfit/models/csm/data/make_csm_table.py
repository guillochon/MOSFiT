"""Regenerate ``csm_table.dat``: Chevalier (1982) self-similar constants.

Columns: s, n, beta_F (= R1/Rc), beta_R (= R2/Rc), A, on the same grid as the
original table (10 values of s in [0, 2] x 30 values of n in [6, 14]).

The similarity equations are those of Jiang, Jiang & Villar (2020, RNAAS 4,
16; https://github.com/Brightenj11/SSS-CSM). The original table was made by
integrating in the similarity variable eta with atol = 1e-3 and stopping
exactly at the contact discontinuity, which is a singular point of the
equations. That left numerical noise in A (median 1.6%, up to ~25% near
s ~ 1.8, n >~ 12). Here the velocity U is used as the independent variable,
which approaches the contact discontinuity (U -> 1/lambda) smoothly, and the
integration is run at rtol = 1e-11. The result agrees with the values printed
in Chevalier (1982) Table 1 for s = 0 and s = 2 to their quoted precision.

Usage: python make_csm_table.py [output_path]
"""
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy.integrate import solve_ivp

GAMMA = 5.0 / 3.0
S_GRID = np.linspace(0.0, 2.0, 10)
N_GRID = np.linspace(6.0, 14.0, 30)


def _rhs_inner(eta, U, P, C, n, s, lm, g):
    """d(U, P, C)/d eta for the shocked ejecta (Jiang et al. 2020)."""
    rep = (lm * U - 1) * eta
    M = np.zeros((3, 3))
    M[0, 0] = rep
    M[0, 1] = lm * eta * C ** 2 / (g * P)
    M[1, 0] = lm * eta
    M[1, 1] = rep / P
    M[1, 2] = -2 * rep / C
    M[2, 1] = rep * (1 - g)
    M[2, 2] = 2 * P * g * rep / C
    r = np.array([-(2 - n) * C ** 2 / g - U ** 2 + U,
                  -(n - 3) * (1 - U),
                  -P * ((n - 5) - g * (n - 3) - U * (n - 2 - n * g))])
    return np.linalg.solve(M, r)


def _rhs_outer(eta, U, P, C, n, s, lm, g):
    """d(U, P, C)/d eta for the shocked CSM (Jiang et al. 2020)."""
    rep = ((1 - lm * U) ** 2 - lm ** 2 * C ** 2) * eta
    r = np.array([
        U * (1 - U) * (1 - lm * U) +
        C ** 2 * ((2 * lm - 2 + s) - 3 * lm * g * U) / g,
        2 + U * (s - 2 - 2 * lm + lm * g - 3 * g) +
        lm * U ** 2 * (2 - s + 2 * g) + lm * C ** 2 * (s - 2),
        2 + U * (1 - 3 * lm - 3 * g + g * lm) + 2 * g * lm * U ** 2 +
        C ** 2 / (1 - lm * U) * (((-2 * lm ** 2 / g) - (s * lm / g) - 2 * lm +
                                  s * lm + (2 * lm / g)) + 2 * lm ** 2 * U)])
    return r / np.array([rep, rep / P, 2 * rep / C])


def _to_contact(rhs, y0, n, s, lm, g, rtol=1e-11):
    """Integrate (eta, P, C) in U from the shock to U = 1/lambda."""
    def f(U, z):
        d = rhs(z[0], U, z[1], z[2], n, s, lm, g)
        return [1.0 / d[0], d[1] / d[0], d[2] / d[0]]
    U_c = 1.0 / lm
    # stop just short of the singular point; solver may halt even closer
    U_end = U_c + np.sign(y0[0] - U_c) * 1e-12 * U_c
    sol = solve_ivp(f, (y0[0], U_end), [1.0, y0[1], y0[2]],
                    method='DOP853', rtol=rtol, atol=1e-15)
    miss = abs(sol.t[-1] * lm - 1.0)
    return sol.y[0][-1], sol.y[1][0], sol.y[1][-1], miss


def constants(s, n):
    """Return (beta_F, beta_R, A, max relative miss of U_c)."""
    lm = (n - s) / (n - 3.0)
    g = GAMMA
    y_in = [0.25 * (3 / lm + 1), 0.75 * (1 - 1 / lm) ** 2,
            np.sqrt(g * 0.75 * (1 - 1 / lm) ** 2 / 4)]
    eta2, P20, P2c, m2 = _to_contact(_rhs_inner, y_in, n, s, lm, g)
    y_out = [2 / (lm * (g + 1)), 2 / (lm ** 2 * (g + 1)),
             np.sqrt(2 * g * (g - 1) / (lm ** 2 * (g + 1) ** 2))]
    eta1, P10, P1c, m1 = _to_contact(_rhs_outer, y_out, n, s, lm, g)
    A = P2c / P20 * ((3 - s) / (n - 3)) ** 2 * P10 / P1c
    return eta1 ** (1 / lm), (1 / eta2) ** (1 / lm), A, max(m1, m2)


def _row(sn):
    s, n = sn
    bf, br, a, miss = constants(s, n)
    return s, n, bf, br, a, miss


def main(out):
    import warnings
    warnings.filterwarnings('ignore')
    grid = [(s, n) for s in S_GRID for n in N_GRID]  # s outer, n inner
    with Pool() as pool:
        rows = pool.map(_row, grid)
    worst = max(r[5] for r in rows)
    if worst > 1e-6:
        raise RuntimeError('contact discontinuity not reached: %g' % worst)
    with open(out, 'w') as fh:
        for s, n, bf, br, a, _ in rows:
            fh.write('%r,%r,%.6f,%.6f,%.6f\n' % (float(s), float(n), bf, br, a))
    print('wrote %s (%d rows); max |U_end*lambda - 1| = %.1e'
          % (out, len(rows), worst))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'csm_table.dat'))
