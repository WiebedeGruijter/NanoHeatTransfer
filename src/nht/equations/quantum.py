import numpy as np
from scipy.constants import h


def de_Broglie_wavelength(p):
    """p: Momentum"""
    return h / p
