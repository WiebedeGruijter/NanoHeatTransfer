import numpy as np
from scipy.constants import e


def electron_energy_from_potential(U):
    """
    q: Electric charge in units of e
    U: Accelerating potential"""
    return e * U
