import numpy as np
from nht.util import rms
import numpy.testing as npt

def test_rms():
  a = np.ndarray([-2, 5])
  rms_a = rms(a)
  expected_rms_a = np.ndarray([2, 5])

  npt.assert_array_equal(a, expected_rms_a)
