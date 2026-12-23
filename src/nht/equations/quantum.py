from scipy.constants import h


def de_Broglie_wavelength(p):
    """
    p: Momentum in kg * m * s^-1

    Returns:
    Wavelength in m
    """
    return h / p
