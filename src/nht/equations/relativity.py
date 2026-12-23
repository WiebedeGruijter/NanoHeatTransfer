import numpy as np
from scipy.constants import c, h


def de_Broglie_wavelength(p: np.ndarray) -> np.ndarray:
    """p: Momentum"""
    return h / p


def relativistic_momentum(m: np.ndarray, K: np.ndarray) -> np.ndarray:
    """
    m: Mass
    K: Kinetic energy
    """
    return np.sqrt(2 * m * K * (1 + K / (2 * m * c**2)))
