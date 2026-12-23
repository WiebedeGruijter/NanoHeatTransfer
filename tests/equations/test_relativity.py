import numpy as np
import numpy.testing as npt
from scipy.constants import m_e

from nht.equations.relativity import relativistic_momentum


def test_relativistic_momentum():
    K = 1
    p = relativistic_momentum(m_e, K)
    p_test = np.float64(3.3356409519817934e-09)
    npt.assert_allclose(p, p_test, atol=1e-12)
