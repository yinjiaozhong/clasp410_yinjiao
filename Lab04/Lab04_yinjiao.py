
import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from snowball_functions import temp_warm, insolation

# Task 1: Snowball Earth Model
# parameters
S0 = 1370
R = 6378e3
lam = 100
epsilon = 1.0
albedo = 0.3
sigma = 5.67e-8
rho = 1020
C = 4.2e6
dz = 50
npoints = 18
dt = 1
tmax = 10000
seconds_per_year = 365 * 24 * 3600


def snowball_earth(npoints, dt, tmax, lam, epsilon, albedo, mode):
    """Run the model and return the final temperature profile."""
    dlat = 180 / npoints # Latitude spacing.
    lats = np.linspace(dlat/2., 180-dlat/2., npoints) # Lat cell centers.
    dy = R * np.deg2rad(dlat)
    dt_sec = dt * seconds_per_year
    Temp = temp_warm(lats)

    # Diffusion matrix with no-flux boundaries
    E = np.diag(np.ones(npoints-1), 1)
    K = (-2*np.eye(npoints) + E + E.T) / dy**2
    K[0, 0], K[-1, -1] = -1/dy**2, -1/dy**2
    L = np.eye(npoints) - lam * dt_sec * K

    # Centered differences for the spherical correction
    B = (E - E.T) / (2*dy)
    B[0, :], B[-1, :] = 0, 0
    Axz = np.sin(np.deg2rad(lats))
    area_gradient = B @ Axz
    insol = insolation(S0, lats)

    for _ in range(int(tmax/dt)):
        rhs = Temp.copy()

        if mode >= 2:
            rhs += lam * dt_sec * (B @ Temp) * area_gradient / Axz

        if mode >= 3:
            # Convert to Kelvin for outgoing radiation
            forcing = (insol*(1-albedo) - epsilon*sigma*(Temp+273.15)**4) / (rho*C*dz)
            rhs += dt_sec * forcing

        Temp = np.linalg.solve(L, rhs)

    return lats, Temp


lats, T_diff = snowball_earth(npoints, dt, tmax, lam, epsilon, albedo, 1)
_, T_sphere = snowball_earth(npoints, dt, tmax, lam, epsilon, albedo, 2)
_, T_radiation = snowball_earth(npoints, dt, tmax, lam, epsilon, albedo, 3)
T_initial = temp_warm(lats)

# Task 1: Compare model configurations

plot_lats = lats - 90

plt.figure(figsize=(8, 5))
plt.plot(plot_lats, T_initial, 'k--', label='Initial warm Earth')
plt.plot(plot_lats, T_diff, 'r-', label='Basic diffusion')
plt.plot(plot_lats, T_sphere, color='goldenrod', label='Diffusion + spherical correction')
plt.plot(plot_lats, T_radiation, 'g-', label='Diffusion + spherical correction + radiation')
plt.xlabel('Latitude (°)')
plt.ylabel('Temperature (°C)')
plt.title('Task 1: Snowball Earth Model')
plt.legend(fontsize=9)
plt.grid(alpha=0.3)
plt.tight_layout()

fig_dir = Path(__file__).resolve().parent / 'figures'
fig_dir.mkdir(exist_ok=True)
plt.savefig(fig_dir / 'Task1_Solver_Comparison.png', dpi=300)
plt.show()

print(f'Diffusion only: {T_diff.mean():.2f} °C')
print(f'Spherical correction: {T_sphere.mean():.2f} °C')
print(f'With radiation: {T_radiation.mean():.2f} °C')
