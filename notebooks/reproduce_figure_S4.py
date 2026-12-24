# %%
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from nht.equations.heat_transfer import steady_heat_conduction
from nht.util.constants import Densities, SpecificHeats

# %% [markdown]
# We assume bare gold nanorods of dimensions r=15nm and L=50nm.
# We start with the peak temperature of 800K, setting the reference to 0 (room temperature)

# %%
r = 15e-9
L = 50e-9

# We assume heat is only lost through the carbon support, with contact fraction 1/4
contact_fraction = 1 / 4
A = 2 * np.pi * r * L * contact_fraction


def dT_dt(t, dT, R, C):
    return steady_heat_conduction(R, dT) / C


volume = np.pi * r**2 * L
mass = volume * Densities.Au

C = mass * SpecificHeats.Au

initial_conditions = [800]
t = np.linspace(0, 1000, 100) * 1e-10

R = 1e-8 / A  # ITR
result = solve_ivp(dT_dt, [t[0], t[-1]], initial_conditions, t_eval=t, args=(R, C))
# %%
fig, ax = plt.subplots()
plt.plot(t, result.y.flatten(), label="Particle")
plt.legend()
plt.ylabel("Temperature [K]")
plt.xlabel("Time [s]")
plt.show()
# %%
