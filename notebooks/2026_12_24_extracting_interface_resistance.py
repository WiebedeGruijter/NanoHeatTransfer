# %%
import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import m_e
from scipy.integrate import solve_ivp
from scipy.optimize import curve_fit

from nht.equations.electrodynamics import electron_energy_from_potential
from nht.equations.heat_transfer import thermal_resistance, thermal_timescale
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
def total_resistance(R_list):
    R_total = 0
    for R in R_list:
        R_total += R
    return R_total


def T_s(t, A_pulse, tau):
    return 300 + A_pulse * (t / tau) * np.exp(1 - t / tau)


def dT_dt(t, T, A_pulse, tau_pulse, tau_thermal):
    Ts = T_s(t, A_pulse, tau_pulse)
    return (Ts - T) / tau_thermal


def calculate_heat_capacity(r, density, specific_heat):

    volume = 4 / 3 * np.pi * r**3

    mass = volume * density

    C = mass * specific_heat  # J / K
    return C


k = ThermalConductivities.SiO2  # Source: AZOM materials

shell_thicknesses = np.linspace(2, 20, 6) * 1e-9

r = 10e-9

contact_fraction = 1 / 16  # An assumption, won't be orders of magnitude off
A = 4 * np.pi * r**2 * contact_fraction
R = (
    1e-8 / A
)  # in K / W, could not find a value in literature but is the right order of magnitude from previous data I analyzed

density = Densities.Au
specific_heat = SpecificHeats.Au

t = np.linspace(0, 200e-9, 200)

initial_conditions = [300]
tau_pulse = 20e-9
A_pulse = 500

results = []
timescales = []
for L in shell_thicknesses:
    R_bulk = thermal_resistance(k, L, A)

    R_total = total_resistance([R, R_bulk, R])

    C = calculate_heat_capacity(r, density, specific_heat)

    timescales.append(thermal_timescale(R_total, C))

    result = solve_ivp(
        dT_dt,
        [t[0], t[-1]],
        initial_conditions,
        t_eval=t,
        args=(A_pulse, tau_pulse, thermal_timescale(R_total, C)),
        rtol=1e-8,
    )
    results.append(result)


# %%
plt.figure()
for i, result in enumerate(results):
    plt.plot(
        t * 1e6,
        result.y.flatten(),
        label=f"{round(shell_thicknesses[i] * 1e9, 1)}nm, tau={round(timescales[i] * 1e9, 10)}ns",
    )

plt.ylabel("T [K]")
plt.xlabel("t [us]")
plt.legend()
plt.show()

# %%
plt.figure()
plt.plot(shell_thicknesses * 1e9, np.array(timescales) * 1e9, marker="o")
plt.xlabel("Shell thickness [nm]")
plt.ylabel("Timescale [ns]")
plt.show()


# %% Convert to radius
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


voltage = 300e3  # using the JEOL GrandARM TEM

K = electron_energy_from_potential(voltage)

p = relativistic_momentum(m_e, K)

l = de_Broglie_wavelength(p)

a_Au = LatticeParameters.Au
alpha_Au = ExpansionCoefficients.Au
beta = 2.5e-9  # K^-2, slope of alpha(T), approximate, from memory

miller_indices = [1, 1, 1]
camera_distance = 10e-2

ring_radii = []
noisy_ring_radii = []
for result in results:
    T = result.y.flatten()

    lattice_spacing = lattice_spacing_T(a_Au, T - T[0], alpha_Au)

    effective_spacing = spacing_from_indices(lattice_spacing, miller_indices)

    angle_out = diffraction_angle(l, effective_spacing)

    ring_radius = diffraction_ring_radius(angle_out, camera_distance)
    ring_radii.append(ring_radius)

    # Add noise based on the std calculated previously
    std = 237e-9  # From 1.4
    noisy_ring_radius = add_random_noise(ring_radius, std)
    noisy_ring_radii.append(noisy_ring_radius)

# %%
plt.figure()
for i, ring_radius in enumerate(ring_radii):
    plt.plot(t * 1e6, ring_radius)
    plt.scatter(t * 1e6, noisy_ring_radii[i], alpha=0.1)
    break

plt.ylabel("Ring radius [m]")
plt.xlabel("t [us]")
plt.show()

# %% Recovering tau from the noisy data


def radius_from_T(t, A_pulse, tau):
    result = solve_ivp(
        dT_dt,
        [t[0], t[-1]],
        initial_conditions,
        t_eval=t,
        args=(A_pulse, tau_pulse, tau),
        rtol=1e-8,
    )
    T = result.y.flatten()
    lattice_spacing = lattice_spacing_T(a_Au, T - T[0], alpha_Au)

    effective_spacing = spacing_from_indices(lattice_spacing, miller_indices)

    angle_out = diffraction_angle(l, effective_spacing)

    ring_radius = diffraction_ring_radius(angle_out, camera_distance)
    return ring_radius


def recover_timescale(t, data):
    recovered_timescales = []
    recovered_intercepts = []
    recovered_timescales_std = []
    recovered_intercepts_std = []
    for measurement in data:
        popt, pcov = curve_fit(
            radius_from_T,
            t,
            measurement,
            p0=[500, 1e-9],
            bounds=([0, 1e-11], [2000, 1e-6]),  # ([lowest A, tau], [highest A, tau])
            x_scale=[100, 1e-9],  # typical size of each parameter
            diff_step=1e-4,  # nudge each by 0.01% of its value
            sigma=np.full(t.size, std),  # new
            absolute_sigma=True,  # new
        )
        recovered_timescales.append(popt[1])
        recovered_intercepts.append(popt[0])

        recovered_timescales_std.append(np.sqrt(np.diag(pcov)[1]))
        recovered_intercepts_std.append(np.sqrt(np.diag(pcov)[0]))
    return (
        recovered_timescales,
        recovered_intercepts,
        recovered_timescales_std,
        recovered_intercepts_std,
    )


(
    recovered_timescales,
    recovered_intercepts,
    recovered_timescales_std,
    recovered_intercepts_std,
) = recover_timescale(t, noisy_ring_radii)
# %%
plt.figure()
for i, recovered_tau in enumerate(recovered_timescales):
    plt.plot(
        t * 1e6,
        radius_from_T(t, recovered_intercepts[i], recovered_tau),
        label=f"recovered tau={round(1e9 * recovered_tau, 6)}ns",
    )
    plt.scatter(t * 1e6, noisy_ring_radii[i], alpha=0.1)
plt.xlabel("t [us]")
plt.ylabel("Radius [m]")
plt.legend()
plt.show()

# %% Monte Carlo simulation for a single thickness
N_samples = 100

tau_samples = []
for i in range(N_samples):
    (
        tau_sample,
        _,
        tau_sample_std,
        _,
    ) = recover_timescale(t, [add_random_noise(ring_radii[0], std)])
    tau_samples.append(tau_sample[0])

print(f"std from curve_fit: {tau_sample_std[0]}")
print(f"std from Monte Carlo: {np.std(tau_samples)}")


# %%
def linear_fit(x, a, b):
    return a * x + b


popt, pcov = curve_fit(linear_fit, shell_thicknesses, recovered_timescales)
slope, intercept = popt
slope_std, intercept_std = np.sqrt(np.diag(pcov))

recovered_ITR = intercept / 2 / C
recovered_ITR_std = intercept_std / 2 / C
recovered_k = C / slope / A
recovered_k_std = recovered_k * slope_std / slope

# %%
plt.figure()
plt.plot(
    shell_thicknesses * 1e9,
    np.array(timescales) * 1e9,
    label="Input timescales",
    marker="o",
)
plt.plot(
    shell_thicknesses * 1e9,
    linear_fit(shell_thicknesses, slope, intercept) * 1e9,
    linestyle="--",
    label="Linear fit",
    color="grey",
)
plt.errorbar(
    shell_thicknesses * 1e9,
    np.array(recovered_timescales) * 1e9,
    yerr=np.array(recovered_timescales_std) * 1e9,
    fmt="o",
    capsize=3,
    label="measurements (±1σ)",
    color="grey",
)
plt.xlabel("Shell thickness [nm]")
plt.ylabel("Timescale [ns]")
plt.legend()
plt.show()
# %%
print(
    f"Recovered ITR: {recovered_ITR:.2e} +- {recovered_ITR_std:.2e}, Original ITR: {R:.2e}"
)
print(f"Recovered k: {recovered_k:.2e} +- {recovered_k_std:.2e}, Original k: {k:.2e}")
# %%
# Increasing the noise levels increases the uncertainty on the measurements.
# For large enough measurements 0 will fall within the 1 sigma level of the intercept, i.e. the amplitude.
