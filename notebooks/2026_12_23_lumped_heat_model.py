# %%
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from nht.equations.heat_transfer import thermal_resistance
from nht.util.constants import ThermalConductivities

# %% [markdown]
# Write the ODE for the particle temperature when the support temperature T_s(t) is prescribed. Define T_s(t) as a pulse: fast rise, exponential decay, with parameters you can change.

# %% [markdown]
# We use a simplified model. Gold nanoparticle as a sphere of uniform temperature with a shell around it, giving it resistance R. Heat capacity is C.


# %%
def T_s(t, A_pulse, tau):
    return 300 + A_pulse * (t / tau) * np.exp(1 - t / tau)


def dT_dt(t, T, A_pulse, tau_pulse, R, C):
    Ts = T_s(t, A_pulse, tau_pulse)
    return (Ts - T) / (R * C)


def calculate_constants(L, k):
    # Specific heat of gold is 0.129 J/g/K (From Georgia State University table of specific heats)
    # Density of gold is 19.32 g/cm^3 (Source LBMA)
    # Assume a radius of the sphere
    r = 10e-9  # From Dieperink phd thesis, this seems to be in the right order of magnitude
    volume = 4 / 3 * np.pi * r**3 * 1e6  # cm^3
    density = 19.32
    mass = volume * density  # In gram
    specific_heat = 0.129
    C = mass * specific_heat  # J / K

    # Calculate the thermal resistance R = L / (k * A)

    contact_fraction = (
        1 / 16
    )  # Let's assume only a fraction is in contact with the support
    A = 4 * np.pi * (r / 2) ** 2 * contact_fraction
    R = thermal_resistance(k, L, A)

    return R, C


def calculate_heating_timescale(R, C):
    return R * C  # s


# %%
# Let's assume a silica dielectric shell
L = 20e-9  # Assume some titania shell thickness
k = ThermalConductivities.SiO2

t = np.linspace(0, 2e-6, 500)

# %% [markdown]
# Solve it with scipy.integrate.solve_ivp and plot particle and support temperature together for one pulse.

initial_conditions = [300]
tau_pulse = 20e-9
A_pulse = 500
R, C = calculate_constants(L, k)
result = solve_ivp(
    dT_dt, [t[0], t[-1]], initial_conditions, t_eval=t, args=(A_pulse, tau_pulse, R, C)
)
# %%
fig, ax = plt.subplots()
plt.plot(t, T_s(t, A_pulse, tau_pulse), label="Source")
plt.plot(t, result.y.flatten(), label="Particle")
plt.legend()
plt.ylabel("Temperature [K]")
plt.xlabel("Time [s]")
plt.show()

# %% [markdown]
# Define the time constant τ of the particle and find how it scales with shell thickness. Plot τ versus thickness for a silica shell from 0 to 20 nm, using bulk conductivity for now. Then try a thin-film conductivity that is lower than bulk: how much does your conclusion change?


# %% [markdown]
# We define the time constant $\tau = RC$

# %%

shells = np.arange(1, 21, 0.1)*1e-9
all_timescales = []
for shell_thickness in shells:
  R, C = calculate_constants(shell_thickness, k)
  tau = calculate_heating_timescale( R, C)
  all_timescales.append(tau)
# %%
plt.figure()
plt.plot(shells*1e9, all_timescales)
plt.xlabel("Shell thickness [nm]")
plt.ylabel("Timescale [us]")
plt.title("Heating timescale increases with shell thickness")
plt.show()
# %%
# Now for a Si thin film conductivity 
k = 1 # Source: Nature
shells = np.arange(1, 21, 0.1)*1e-9
all_timescales = []
for shell_thickness in shells:
  R, C = calculate_constants(shell_thickness, k)
  tau = calculate_heating_timescale(R, C)
  all_timescales.append(tau)
  
# %%
plt.figure()
plt.plot(shells*1e9, all_timescales)
plt.xlabel("Shell thickness [nm]")
plt.ylabel("Timescale [us]")
plt.title("Heating timescale increases with shell thickness")
plt.show()
# %% [markdown]
# The timescale increases if we lower the conductivity. This makes sense because less heat is being transported through the shell per meter

#%% [markdown]
# Switch to a pulse train. For which repetition rates does the particle fully return to ambient between pulses, and for which does it accumulate heat? Make a map of the steady-state mean temperature rise versus repetition rate and shell thickness.
# %%
def pulse_train(t, A_pulse, tau, rate, tmax):
  temp_out = np.zeros_like(t)
  pulse_offsets = np.arange(0, tmax, 1/rate)
  for pulse_offset in pulse_offsets:
    temp = A_pulse * ((t - pulse_offset) / tau) * np.exp(1 - (t - pulse_offset) / tau)
    if type(t)==np.float64 and t<pulse_offset:
       temp=0
    if type(t)==np.ndarray:
      temp[t<pulse_offset] = 0
    temp_out += temp
  return 300 + temp_out

def dT_dt_pulse(t, T, A_pulse, tau_pulse, R, C, rate, tmax):
    Ts = pulse_train(t, A_pulse, tau_pulse, rate, tmax)
    return (Ts - T) / (R * C)

#%%
initial_conditions = [300]
tau_pulse = 20e-9
A_pulse = 500
rate = 24e6
L=10e-9
R, C = calculate_constants(L, k)
result = solve_ivp(dT_dt_pulse, [t[0], t[-1]], initial_conditions, t_eval=t, args=(A_pulse, tau_pulse, R, C, rate, t[-1]))
# %%
fig, ax = plt.subplots()
plt.plot(t, pulse_train(t, A_pulse, tau_pulse, rate, t[-1]), label="Source")
plt.plot(t, result.y.flatten(), label="Particle")
plt.legend()
plt.ylabel("Temperature [K]")
plt.xlabel("Time [us]")
plt.show()


# %% [markdown]

# For a repetition rate of 2e6, so two pulses, the particle returns to its ambient state before being heated again.
# Higher than that it accumulates heat up to a new quasi-static state.

# %%
def calculate_steady_state_T(result, t):
   return min(result.y.flatten()[t>t/2])

rates = np.linspace(1e6, 10e6, 12)
shells = np.arange(1, 21, 2)*1e-9

heatmap = np.zeros((len(rates), len(shells)))
for i, rate in enumerate(rates):
   for j, shell_thickness in enumerate(shells):
      print(f"\rRate: {i+1}/{len(rates)} | Shell: {j+1}/{len(shells)}", end="", flush=True)
      R, C = calculate_constants(shell_thickness, k)
      result = solve_ivp(dT_dt_pulse, [t[0], t[-1]], initial_conditions, t_eval=t, args=(A_pulse, tau_pulse, R, C, rate, t[-1]))

      steady_state_T = calculate_steady_state_T(result, t)
      heatmap[i, j] = steady_state_T
print('done')
# %%
X, Y = np.meshgrid(rates, shells)

plt.figure()
plt.pcolormesh(X*1e-6, Y*1e9, heatmap.T, shading='auto', cmap='inferno')
plt.xlabel("Repetition rate [MHz]")
plt.ylabel("Shell thickness [nm]")
plt.colorbar(label="Mean particle temperature [K]")
plt.title("Steady-state mean particle temperature")
plt.show()
# %% Marginalize over repetition rate
mean_T_vs_shell = np.mean(heatmap, axis=0)

plt.figure()
plt.plot(shells*1e9, mean_T_vs_shell, 'o-', linewidth=2)
plt.xlabel("Shell thickness [nm]")
plt.ylabel("Mean particle temperature [K]")
plt.title("Mean temperature vs. shell thickness (averaged over repetition rates)")
plt.grid(alpha=0.3)
plt.show()
# %% Marginalize over shell thickness
mean_T_vs_shell = np.mean(heatmap, axis=1)

plt.figure()
plt.plot(rates, mean_T_vs_shell, 'o-', linewidth=2)
plt.xlabel("Rate [s^-1]")
plt.ylabel("Mean particle temperature [K]")
plt.title("Mean temperature vs. repetition rates (averaged over shell thickness)")
plt.grid(alpha=0.3)
plt.show()
# %%
