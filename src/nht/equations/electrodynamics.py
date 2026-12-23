from scipy.constants import e


def electron_energy_from_potential(U):
    """
    U: Accelerating potential in J * C^-1"""
    return e * U
