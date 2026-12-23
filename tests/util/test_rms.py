import numpy as np
import numpy.testing as npt

from nht.util.rms import rms


def test_rms() -> None:
    a = np.array([-2, 5])
    rms_a = rms(a)
    expected_rms_a = np.sqrt(np.mean(a**2))

    npt.assert_array_equal(rms_a, expected_rms_a)
