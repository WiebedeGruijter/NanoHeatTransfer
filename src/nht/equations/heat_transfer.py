import numpy as np


def Fouriers_law(k, dT_dx):
    """
    k: Thermal conductivity in W * m*-1 * K^-1
    dT_dx: Temperature gradient in K * m^-1

    Returns:
    Heat flux in W * m^-2

    """
    return -k * dT_dx


def thermal_resistance(k, L, A):
    """
    k: Thermal conductivity in W * m^-1 * K^-1
    L: Length in m
    A: Surface area in m^2

    Returns:
    Thermal resistance R in K * W^-1"""
    return L / k / A


def steady_heat_conduction(R, dT):
    """
    R: Thermal resistance in K * W^-1
    dT: Temperature differential in K

    Returns:
    Heat flow in W
    """
    return dT / R


def heat_equation_1D(T, x, k, rho, c):
    """
    T: Temperature in K
    x: Distance in m
    k: Thermal conductivity in W * m^-1 * K^-1
    rho: Density in kg * m^-3
    c: Specific heat in J * kg*-1 * K^-1

    Returns:
    Time derivative of T in K * s^-1
    """
    alpha = k / (rho * c)
    return alpha * np.gradient(np.gradient(T, x, edge_order=2), x, edge_order=2)

def thermal_timescale(R, C):
    """
    R: Thermal resistance in K * W^-1
    C: Heat capacity in J * K^-1

    Returns:
    THermal timescale t in s
    """
    return R * C