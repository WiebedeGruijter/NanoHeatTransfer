import numpy as np
from scipy.constants import c


def relativistic_momentum(m, K):
    """
    m: Mass in kg
    K: Kinetic energy in J

    Returns:
    Momentum p in kg * m^-1 * s^-1
    """
    return np.sqrt(2 * m * K * (1 + K / (2 * m * c**2)))
