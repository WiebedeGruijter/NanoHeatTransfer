#%%
import numpy as np
import matplotlib.pyplot as plt

from scipy.constants import h, m_e, e, c #Source: CODATA dataset via scipy constants, version 1.16.3

from nht.equations.electrodynamics import electron_energy_from_potential
from nht.equations.relativity import relativistic_momentum
from nht.equations.quantum import de_Broglie_wavelength

#%% [markdown]
# 1. Compute the relativistic de Broglie wavelength of electrons at an accelerating voltage you choose (state which and why).

#%% [markdown]
# $$ \lambda = \frac{h}{p} $$
#
# $$ E^2 = p^2c^2 + m^2c^4 $$
#
# $$ p = \sqrt{(\frac{E}{c})^2 - m^2c^2} $$
#
# $$ E = mc^2 + K $$
#
# $$ p = \sqrt{2mK(1 + \frac{K}{2mc^2})} $$
# where
# $$ K = q*U $$
# %%
voltage = 300e3 # using the JEOL GrandARM TEM

K = electron_energy_from_potential(voltage)

p = relativistic_momentum(m_e, K)

l = de_Broglie_wavelength(p)

print(f"Relativistic wavelength: {l}")

# %% [markdown]
# Write a function that returns the radius of the Au (111) diffraction ring on the detector as a function of temperature, given a camera length and the linear thermal expansion of gold. Keep the temperature dependence of the expansion coefficient in mind: is a constant coefficient good enough over your range?


# %% [markdown]
# First we calculate the lattice spacing from the Miller indices.
# $$ d = a / \sqrt{1^2 + 1^2 + 1^2} $$
# where a is the lattice parameter
# %%
def lattice_spacing_T(d0, dT):
    return d0 * (1 + alpha_0 * dT + 0.5 * beta * dT**2)

def spacing_from_indices(lattice_spacing, miller_indices):
    return lattice_spacing / np.sqrt(miller_indices[0]**2 + miller_indices[1]**2 + miller_indices[2]**2)

def diffraction_angle(l, d):
    return l / d

def diffraction_ring_radius(theta, camera_distance):
    return theta * camera_distance

