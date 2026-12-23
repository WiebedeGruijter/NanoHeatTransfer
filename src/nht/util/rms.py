import numpy as np


def rms(a: np.ndarray):
    return np.sqrt(np.mean(a**2))
