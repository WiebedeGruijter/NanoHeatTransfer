from nht.equations.thermodynamics import fermi_dirac
import numpy.testing as npt

def test_fermi_dirac():
  E, mu, T = 1, 1, 300

  n = fermi_dirac(E, mu, T)

  npt.assert_equal(n, 1/2)
