import numpy as np
from scipy.constants import h, hbar


def de_Broglie_wavelength(p):
    """
    p: Momentum in kg * m * s^-1

    Returns:
    Wavelength in m
    """
    return h / p


def fermis_golden_rule(rho, fHi):
    """
    rho: Density of states in J^-1
    fHi: Matrix element of the perturbation between initial and final state in J

    Returns:
    Transition rate (probability per unit time) in s^-1
    """
    return (2 * np.pi / hbar) * fHi**2 * rho
