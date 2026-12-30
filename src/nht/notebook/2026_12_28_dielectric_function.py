# %%
import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import m_e
from scipy.integrate import solve_ivp


# %%
def bound_electron_ode(t, y, m, gamma, w0, E0, w):
    x, v = y
    dxdt = v

    dvdt = -gamma * v - w0**2 * x - 1 * np.cos(w * t)
    return [dxdt, dvdt]


t = np.linspace(0, 200, 4000)

m = m_e
gamma = 0.1
w0 = 1
E0 = 1e-19
w = 1

sol = solve_ivp(
    bound_electron_ode,
    [t[0], t[-1]],
    [0, 0],
    t_eval=t,
    args=(m, gamma, w0, E0, w),
    rtol=1e-8,
)
# %%
plt.figure()
plt.plot(sol.t, sol.y[0], label="Displacement")
plt.plot(sol.t, sol.y[1], label="Velocity")
plt.xlabel("time t")
plt.ylabel("displacement x")
plt.legend()
plt.show()

# %%
