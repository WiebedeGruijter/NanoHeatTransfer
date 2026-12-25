# %%
import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import m_e
from scipy.integrate import solve_ivp
from scipy.optimize import curve_fit

from nht.equations.electrodynamics import electron_energy_from_potential
from nht.equations.heat_transfer import thermal_resistance, thermal_timescale, heat_equation_1D
from nht.equations.quantum import de_Broglie_wavelength
from nht.equations.relativity import relativistic_momentum
from nht.util.constants import (
    Densities,
    ExpansionCoefficients,
    LatticeParameters,
    SpecificHeats,
    ThermalConductivities,
)
from nht.util.noise import add_random_noise

# %%
r = 10e-9 # Radius of the particle
L = 2e-9 # Thickness of the shell
s = 2e-9 # Some space in the support to model
x = np.linspace(0, r+L+s, 200)

t = np.linspace(0, 200e-9, 200)

k_Au = ThermalConductivities.Au
k_Si = ThermalConductivities.SiO2

k_tot = np.zeros(x.shape)
k_tot[x < r] = k_Au
k_tot[x > r] = k_Si
# %%
