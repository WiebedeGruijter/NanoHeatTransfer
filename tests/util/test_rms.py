import numpy as np
import numpy.testing as npt

from nht.util import rms


def test_rms() -> None:
    a = np.ndarray([-2, 5])
    rms_a = rms(a)
    expected_rms_a = np.ndarray([2, 5])

    npt.assert_array_equal(rms_a, expected_rms_a)
