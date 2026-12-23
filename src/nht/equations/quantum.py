import numpy as np
from scipy.constants import h


def de_Broglie_wavelength(p: np.ndarray) -> np.ndarray:
    """p: Momentum"""
    return h / p
