import numpy as np
import numpy.testing as npt

from nht.equations.heat_transfer import (
    Fouriers_law,
    heat_equation_1D,
    steady_heat_conduction,
    thermal_resistance,
    thermal_timescale,
)
from nht.util.constants import SpecificHeats, ThermalConductivities


def test_Fouriers_law():
    import matplotlib.pyplot as plt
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


def test_heat_equation():
    x = np.linspace(-10, 10, 20)
    T = x**2

    k = ThermalConductivities.SiO2
    rho = 1
    c = SpecificHeats.SiO2

    dT_dt = heat_equation_1D(T, x, k, rho, c)

    npt.assert_allclose(dT_dt, 2 * k / rho / c)


def test_thermal_timescale():

    R = 2
    C = 3

    t = thermal_timescale(R, C)

    npt.assert_equal(t, 6)
