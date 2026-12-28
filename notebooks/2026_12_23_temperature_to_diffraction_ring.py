# %%
import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import (  # Source: CODATA dataset via scipy constants, version 1.16.3
    m_e,
)

from nht.equations.electrodynamics import electron_energy_from_potential
from nht.equations.quantum import de_Broglie_wavelength
from nht.equations.relativity import relativistic_momentum
from nht.util.constants import ExpansionCoefficients, LatticeParameters

# %% [markdown]
# 1. Compute the relativistic de Broglie wavelength of electrons at an accelerating voltage you choose (state which and why).

# %% [markdown]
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
voltage = 300e3  # using the JEOL GrandARM TEM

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
def lattice_spacing_T(d0, dT, alpha):
    return d0 * (1 + alpha * dT + 0.5 * beta * dT**2)


def spacing_from_indices(lattice_spacing, miller_indices):
    return lattice_spacing / np.sqrt(
        miller_indices[0] ** 2 + miller_indices[1] ** 2 + miller_indices[2] ** 2
    )


def diffraction_angle(l, d):
    return l / d


def diffraction_ring_radius(theta, camera_distance):
    return theta * camera_distance


a_Au = LatticeParameters.Au
alpha_Au = ExpansionCoefficients.Au
beta = 2.5e-9  # K^-2, slope of alpha(T), approximate, from memory

miller_indices = [1, 1, 1]
camera_distance = 10e-2

T = np.linspace(300, 800, 26)  # Temperature values

lattice_spacing = lattice_spacing_T(a_Au, T - T[0], alpha_Au)

effective_spacing = spacing_from_indices(lattice_spacing, miller_indices)

angle_out = diffraction_angle(l, effective_spacing)

ring_radius = diffraction_ring_radius(angle_out, camera_distance)

print(f"Radius of the ring: {ring_radius}")
# %% [markdown]
# Plot the ring-radius shift versus temperature rise from 0 to 500 K.

# %%
dR = (ring_radius - ring_radius[0]) * 1e6
dT = T - T[0]
plt.figure()
plt.plot(dT, dR)
plt.xlabel("Temperature change [K]")
plt.ylabel("Change in ring radius [um]")
plt.title(f"The ring radius shrinks by {round(abs(dR[-1]), 1)}um over {dT[-1]}K")
plt.show()

# %% [markdown]
#Hold on, think about the detector: the Timepix3 has 55 µm pixels. What precision in ring radius do you need to resolve a 20 K change? Is a single ring enough, or do you need to fit many rings or many electrons? Write down your answer with numbers and your assumptions.

# %%
# We want to constrain the ring to within a single shift caused by a 20K temperature change
min_ring_shift = min(abs(np.diff(ring_radius)))
print(f"Ring shift: {min_ring_shift * 1e9} nm")

# Divide by 3 to get to 3 sigma
desired_3_sigma = min_ring_shift / 3

# The population mean can be estimated to be 3 * 55um (remains to be seen in the la what the real number will be). 
# $$ \sigma = \frac{w}{\sqrt{N}} $$

w = 3 * 55e-6
N_photons = w**2 / desired_3_sigma**2
print(f"Number of photons required: {round(N_photons)}")

# It also seems to me you would need to fit multiple rings. A single ring would allow you to calculate 
# the temperature change if you had all the numbers known, but in practice the TEM
# will need to be calibrated to remove instrumental noise. 
# %% [markdown]
# I want to do a quick simulation to see how the number of photons scales the standard error on the mean we measure

R = 0 # We can coordinate shift to the center of the ring

N_trials = 500

all_trials = []
for i in range(N_trials):
    print(i)
    single_measurements = np.random.normal(size=int(N_photons/4), loc=R, scale=w)
    all_trials.append(np.mean(single_measurements)*1e9)

R1 = ring_radius[1]-ring_radius[0]

all_trials_1 = []
for i in range(N_trials):
    print(i)
    single_measurements = np.random.normal(size=int(N_photons/4), loc=R1, scale=w)
    all_trials_1.append(np.mean(single_measurements)*1e9)

# %%
plt.hist(all_trials)
plt.title(f"std: {np.std(all_trials)}")
# %%
plt.hist(all_trials_1)
plt.title(f"std: {np.std(all_trials_1)}")
# %%
diff = np.array(all_trials) - np.array(all_trials_1)
plt.hist(diff)
plt.title(f"std: {np.std(diff)}")

#%% [markdown]
# It all checks out. The standard deviation scales as sqrt(N). I've got my head wrapped around it now.
# Next I would like to see how we go from a radius measurement (which we obtain), to the temperature, so backwards from what we did above.

# %%
radius_measurement = ring_radius[1]
theta = radius_measurement / camera_distance # Calculate the diffraction angle

effective_spacing = l / theta # Use de Broglie wavelength to convert theta to spacing

lattice_spacing = effective_spacing * np.sqrt(3) # Reverse Miller indices

# Let's assume a linear expansion coefficient and set beta to 0 (reasonable for 20K step at room temperature)
temperature_difference = (lattice_spacing - a_Au) / (a_Au * alpha_Au)
# %%
print(f"Temperature difference: {temperature_difference}")
# And we recover the 20K. So in my understanding this rests upon proper calibration of the radius at room temperature.
# If we did not have this, we could not be certain about temperature, the lattice spacing at room temperature, or the camera distance.
# %%

