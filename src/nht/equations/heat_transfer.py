
def Fouriers_law(k, dT_dx):
  """
  k: Thermal conductivity in W * m*-1 * K^-1
  dT_dx: Temperature gradient in K * m^-1

  returns:
  Heat flux in W * m^-2

  """
  return -k * dT_dx