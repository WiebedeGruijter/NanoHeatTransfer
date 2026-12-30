import numpy as np
from scipy.constants import k


def fermi_dirac(E, mu, T):
    """
    E: Energy in J
    mu: Chemical potential in J
    T: Temperature in K

    Returns: Occupation probability
    """
    return 1 / (1 + np.exp((E - mu) / (k * T)))

def bose_einstein(E, mu, T):
    """
    E: Energy in J
    mu: Chemical potential in J
    T: Temperature in K

    Returns: Average number of particles <n> in state E
    """
    return 1 / (np.exp((E - mu) / (k * T)) - 1)