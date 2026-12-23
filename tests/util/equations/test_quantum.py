import numpy.testing as npt
from scipy.constants import h

from nht.equations.quantum import de_Broglie_wavelength


def test_de_Broglie_wavelength():

    p = 1
    l = de_Broglie_wavelength(p)

    npt.assert_allclose(l, 1 / h, atol=1e-12)
