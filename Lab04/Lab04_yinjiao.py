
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


# Task 2: Parameter Sensitivity

lam_values = np.arange(0, 151, 25)
eps_values = np.linspace(0, 1, 6)
target = temp_warm(lats)

# Use a larger time step for parameter testing
dt_test = 10

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

for lam_test in lam_values:
    _, T = snowball_earth(npoints, dt_test, tmax, lam_test, epsilon, albedo, 3)
    axes[0].plot(plot_lats, T, label=f'λ = {lam_test}')

for eps_test in eps_values:
    _, T = snowball_earth(npoints, dt_test, tmax, lam, eps_test, albedo, 3)
    axes[1].plot(plot_lats, T, label=f'ε = {eps_test:.1f}')

for ax in axes:
    ax.plot(plot_lats, target, 'k--', linewidth=2, label='Warm Earth')
    ax.set_xlabel('Latitude (°)')
    ax.set_ylabel('Temperature (°C)')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

axes[0].set_title('Diffusivity (ε = 1.0)')
axes[1].set_title('Emissivity (λ = 100 m²/s)')
plt.tight_layout()
plt.savefig(fig_dir / 'Task2_Parameter_Sensitivity.png', dpi=300)
plt.show()


# Task 2: Find the Best Parameter Combination
# Refine the search around the first best fit
lam_fine = np.arange(50, 101, 5)
eps_fine = np.arange(0.65, 0.951, 0.025)

best_rmse = np.inf
best_lam, best_eps = None, None

for lam_test in lam_fine:
    for eps_test in eps_fine:
        _, T = snowball_earth(npoints, dt_test, tmax, lam_test, eps_test, albedo, 3)
        rmse = np.sqrt(np.mean((T-target)**2))

        if rmse < best_rmse:
            best_rmse = rmse
            best_lam, best_eps = lam_test, eps_test
# Rerun the selected parameters with the original time step
_, T_best = snowball_earth(npoints, dt, tmax, best_lam, best_eps, albedo, 3)
final_rmse = np.sqrt(np.mean((T_best-target)**2))

plt.figure(figsize=(8, 5))
plt.plot(plot_lats, target, 'k--', linewidth=2, label='Warm Earth')
plt.plot(plot_lats, T_best, color='tab:blue', linewidth=2, label='Tuned model')
plt.xlabel('Latitude (°)')
plt.ylabel('Temperature (°C)')
plt.title('Task 2: Warm-Earth Equilibrium')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(fig_dir / 'Task2_Warm_Earth_Fit.png', dpi=300)
plt.show()

print(f'Best diffusivity: {best_lam:.0f} m²/s')
print(f'Best emissivity: {best_eps:.2f}')
print(f'Final RMSE: {final_rmse:.2f} °C')
