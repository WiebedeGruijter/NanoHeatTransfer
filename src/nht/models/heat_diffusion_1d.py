import numpy as np


class HeatDiffusion1D:

    def get_x_coordinate(self) -> np.ndarray:
        return np.linspace(0, 1, 10)
