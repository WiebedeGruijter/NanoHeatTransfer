# %%
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from nht.equations.heat_transfer import (
    heat_equation_1D,
)
from nht.util.constants import (
    Densities,
    SpecificHeats,
    ThermalConductivities,
)


# %%
def dT_dt(t, T, x, k, rho, c):

    return heat_equation_1D(T, x, k, rho, c)


# %%
r = 10e-9  # Radius of the particle
L = 2e-9  # Thickness of the shell
s = 2e-9  # Some space in the support to model
x = np.linspace(0, r + L + s, 300)

t = np.linspace(0, 200e-9, 200)

k_tot = np.zeros(x.shape)
k_tot[x < r] = ThermalConductivities.Au
k_tot[x > r] = ThermalConductivities.SiO2

rho_tot = np.zeros(x.shape)
rho_tot[x < r] = Densities.Au
rho_tot[x > r] = Densities.SiO2

c_tot = np.zeros(x.shape)
c_tot[x < r] = SpecificHeats.Au
c_tot[x > r] = SpecificHeats.SiO2
# %%
initial_conditions = 300 * np.ones(x.shape)
result = solve_ivp(
    dT_dt,
    [t[0], t[-1]],
    initial_conditions,
    t_eval=t,
    args=(x, k_tot, rho_tot, c_tot),
    method="BDF",
)

# %%
plt.figure()
for i in range(len(t)):
    plt.plot(x, result.y[:, i])
plt.show()
# %%
