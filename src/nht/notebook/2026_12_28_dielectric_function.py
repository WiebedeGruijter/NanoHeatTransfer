#%%
import numpy as np
from scipy.constants import e
from scipy.integrate import solve_ivp
# %%
def bound_electron_ode(t, y, m, gamma, w0, E0):
  x, v = y
  dxdt = v
  

  return 


x = np.linspace(-10, 10, 100) * 1e-9
t = np.linspace(0, 50, 200) * 1e-9

