import numpy.testing as npt
from scipy.constants import e

from nht.equations.electrodynamics import electron_energy_from_potential


def test_electron_energy_from_potential():
    U = 1
    K = electron_energy_from_potential(U)
    npt.assert_equal(K, e)
