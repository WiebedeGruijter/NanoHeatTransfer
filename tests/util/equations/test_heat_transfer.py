import numpy.testing as npt

from nht.equations.heat_transfer import (
    Fouriers_law,
    steady_heat_conduction,
    thermal_resistance,
)
from nht.util.constants import ThermalConductivities


def test_Fouriers_law():

    k = ThermalConductivities.SiO2
    dT_dx = 1

    q = Fouriers_law(k, dT_dx)

    npt.assert_allclose(q, -k)


def test_thermal_resistance():

    k = ThermalConductivities.SiO2

    L = 1
    A = 1

    R = thermal_resistance(k, L, A)

    npt.assert_allclose(R, 1 / k)


def test_steady_heat_conduction():

    dT = 100
    R = 10

    Qdot = steady_heat_conduction(R, dT)

    npt.assert_allclose(Qdot, dT / R)
