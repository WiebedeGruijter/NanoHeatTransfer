import numpy.testing as npt
from scipy.constants import h

from nht.equations.quantum import *


def test_de_Broglie_wavelength():

    p = 1
    l = de_Broglie_wavelength(p)

    npt.assert_allclose(l, h, atol=1e-12)


def test_fermis_golden_rule():
    """Test the implementation and scaling properties of Fermi's golden rule"""
    base = fermis_golden_rule(rho=2.0, fHi=3.0)
    npt.assert_allclose(
        fermis_golden_rule(4.0, 3.0), 2 * base, rtol=1e-12
    )  # linear in rho
    npt.assert_allclose(
        fermis_golden_rule(2.0, 6.0), 4 * base, rtol=1e-12
    )  # quadratic in fHi
