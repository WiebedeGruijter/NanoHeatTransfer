import numpy as np


class HeatDiffusion1D:

    def get_x_coordinate(self):
        return np.linspace(0, 1, 10)

    def get_time(self):
        return np.linspace(0, 1e-6, 50)