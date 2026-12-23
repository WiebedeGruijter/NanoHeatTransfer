import numpy.testing as npt

from nht.equations.heat_transfer import Fouriers_law, thermal_resistance
from nht.util.constants import thermal_conductivities


def test_Fouriers_law():

    k = thermal_conductivities.SiO2
    dT_dx = 1

    q = Fouriers_law(k, dT_dx)

    npt.assert_allclose(q, -k)


def test_thermal_resistance():

    k = thermal_conductivities.SiO2

    L = 1
    A = 1

    R = thermal_resistance(k, L, A)

    npt.assert_allclose(R, 1 / k)
