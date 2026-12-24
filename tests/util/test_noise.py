import numpy as np
import numpy.testing as npt

from nht.util.noise import add_random_noise


def test_add_random_noise():
    np.random.seed(0)
    a = np.linspace(0, 100, 100000)
    noise = add_random_noise(a, std=2) - a

    npt.assert_allclose(noise.mean(), 0, atol=0.05)
    npt.assert_allclose(noise.std(), 2, rtol=0.02)
