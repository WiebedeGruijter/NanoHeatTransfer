import numpy as np

from nht.util.noise import add_random_noise


def test_add_random_noise():

    a = np.linspace(0, 100, 10)
    a_noisy = add_random_noise(a, std=1)
    assert a != a_noisy
