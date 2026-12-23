from scipy.constants import h


def de_Broglie_wavelength(p):
    """p: Momentum in kg * m * s^-1"""
    return h / p
