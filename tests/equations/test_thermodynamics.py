import numpy as np
import numpy.testing as npt
from scipy.constants import k

from nht.equations.thermodynamics import bose_einstein, fermi_dirac


def test_fermi_dirac():
    E, mu, T = 1, 1, 300

    n = fermi_dirac(E, mu, T)

    npt.assert_equal(n, 1 / 2)


def test_bose_einstein():
    T = 300
    mu = -2 * k * T
    E = mu + k * T * np.log(2)

    n = bose_einstein(E, mu, T)

    npt.assert_allclose(n, 1)
