import numpy.testing as npt

from nht.equations.heat_transfer import Fouriers_law
from nht.util.constants import thermal_conductivities


def test_Fouriers_law():

    k = thermal_conductivities.SiO2
    dT_dx = 1

    q = Fouriers_law(k, dT_dx)

    npt.assert_allclose(q, -k)
