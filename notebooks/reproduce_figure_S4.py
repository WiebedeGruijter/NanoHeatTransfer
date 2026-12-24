# %%
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import curve_fit

from nht.equations.heat_transfer import steady_heat_conduction
from nht.util.constants import Densities, SpecificHeats

# %% Data from the figure S4
# fmt: off
t_data = np.array([0, 3, 5, 10, 15, 20, 29, 37, 56, 70, 86, 101, 118, 135, 166,
                   198, 229, 262, 293, 324, 388, 451, 515, 576, 677, 777, 877,
                   977, 1074])  # µs
dT_data = np.array([755, 698, 655, 589, 535, 491, 417, 359, 270, 210, 165, 132,
                    107, 87, 51, 31, 20, 11, 6, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0])  # K
# fmt: on
# %% [markdown]
# We assume bare gold nanorods of dimensions r=15nm and L=50nm.
# We start with the peak temperature of 800K, setting the reference to 0 (room temperature)


# %%
def dT_dt(t, T, R, C):
    T0 = 0
    return steady_heat_conduction(R, T0 - T) / C


def heat_capacity(r, L):
    volume = np.pi * r**2 * L
    mass = volume * Densities.Au

    C = mass * SpecificHeats.Au

    return C


def T_t(t, R):

    C = heat_capacity(r, L)

    initial_conditions = [755]

    result = solve_ivp(dT_dt, [t[0], t[-1]], initial_conditions, t_eval=t, args=(R, C))

    return result.y.flatten()


t = np.linspace(0, t_data[-1], 100) * 1e-6

r = 15e-9
L = 50e-9

# We assume heat is only lost through the carbon support, with contact fraction 1/4
contact_fraction = 1 / 4
A = 2 * np.pi * r * L * contact_fraction

R = 1e-3 / A  # ITR
popt, pcov = curve_fit(T_t, t_data * 1e-6, dT_data, p0=[R])

R = popt[0]

T = T_t(t, R)
# %%
fig, ax = plt.subplots()
plt.plot(t * 1e6, T, label="Model")

plt.scatter(t_data, dT_data, label="Experimental data", color="Orange")
plt.legend()
plt.ylabel("Temperature [K]")
plt.xlabel("Time [us]")
plt.show()
# %%
