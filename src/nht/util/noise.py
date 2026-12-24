import numpy as np


def add_random_noise(a, std):

    return a + np.random.normal(loc=0, scale=std, size=a.shape)
