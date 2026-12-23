from scipy.constants import e


def electron_energy_from_potential(U):
    """
    U: Accelerating potential in J * C^-1
    
    Returns:
    Acquired electron energy K in J
    """
    return e * U
