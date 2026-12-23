import numpy as np


def rms(a: np.ndarray) -> np.float64:
    return np.sqrt(np.mean(a**2))
