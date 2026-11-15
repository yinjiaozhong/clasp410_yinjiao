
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


def snowball_earth(npoints, dt, tmax, lam, epsilon, albedo, mode, initial_temp=None, dynamic=False, gamma=1.0):
    """Run the model and return the final temperature profile."""
    dlat = 180 / npoints # Latitude spacing.
    lats = np.linspace(dlat/2., 180-dlat/2., npoints) # Lat cell centers.
    dy = R * np.deg2rad(dlat)
    dt_sec = dt * seconds_per_year
    Temp = temp_warm(lats) if initial_temp is None else np.full(npoints, initial_temp, dtype=float) if np.isscalar(initial_temp) else np.array(initial_temp, dtype=float).copy()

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
    insol = insolation(S0 * gamma, lats)


    for _ in range(int(tmax/dt)):
        rhs = Temp.copy()

        if mode >= 2:
            rhs += lam * dt_sec * (B @ Temp) * area_gradient / Axz

        if mode >= 3:
            if dynamic:
                # Update ice cover from the current temperature
                albedo_now = np.full(npoints, 0.3)
                loc_ice = Temp <= -10
                albedo_now[loc_ice] = 0.6
            else:
                albedo_now = albedo

            forcing = (insol*(1-albedo_now) - epsilon*sigma*(Temp+273.15)**4) / (rho*C*dz)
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


# Task 3: Initial Conditions and Ice-Albedo Feedback

lam_best = best_lam
epsilon_best = best_eps

_, T_hot = snowball_earth(npoints, dt, tmax, lam_best, epsilon_best, albedo, 3, initial_temp=60, dynamic=True)
_, T_cold = snowball_earth(npoints, dt, tmax, lam_best, epsilon_best, albedo, 3, initial_temp=-60, dynamic=True)

# Flash freeze: warm initial temperatures with ice-covered albedo
_, T_flash = snowball_earth(npoints, dt, tmax, lam_best, epsilon_best, 0.6, 3, initial_temp=target)

plt.figure(figsize=(8, 5))
plt.plot(plot_lats, target, 'k--', label='Initial warm Earth')
plt.plot(plot_lats, T_hot, color='tab:red', label='Hot Earth (60°C)')
plt.plot(plot_lats, T_cold, color='tab:blue', label='Cold Earth (-60°C)')
plt.plot(plot_lats, T_flash, color='tab:purple', label='Flash freeze (α = 0.6)')
plt.axhline(-10, color='gray', linestyle=':', label='Freezing threshold')
plt.xlabel('Latitude (°)')
plt.ylabel('Temperature (°C)')
plt.title('Task 3: Initial Conditions and Equilibrium')
plt.legend(fontsize=9)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(fig_dir / 'Task3_Initial_Conditions.png', dpi=300)
plt.show()

weights = np.sin(np.deg2rad(lats))

print(f'Hot Earth: {np.average(T_hot, weights=weights):.2f} °C')
print(f'Cold Earth: {np.average(T_cold, weights=weights):.2f} °C')
print(f'Flash freeze: {np.average(T_flash, weights=weights):.2f} °C')

# Check whether the frozen state persists with dynamic albedo
_, T_flash_dynamic = snowball_earth(npoints, dt, tmax, lam_best, epsilon_best, albedo, 3, initial_temp=T_flash, dynamic=True)

print(f'Flash freeze after releasing fixed albedo: {np.average(T_flash_dynamic, weights=weights):.2f} °C')


# Task 4: Solar Forcing and Hysteresis

gamma_up = np.round(np.arange(0.4, 1.401, 0.05), 2)
gamma_down = gamma_up[::-1]
tmax_hysteresis = 50000
weights = np.sin(np.deg2rad(lats))

# Allow more time for the first frozen state
T_start = np.full(npoints, -60.0)
_, T_start = snowball_earth(npoints, dt, 50000, lam_best, epsilon_best, albedo, 3, initial_temp=T_start, dynamic=True, gamma=0.4)
mean_up, mean_down = [], []

# Increase solar forcing from a frozen Earth
for gamma in gamma_up:
    _, T_start = snowball_earth(npoints, dt, tmax_hysteresis, lam_best, epsilon_best, albedo, 3, initial_temp=T_start, dynamic=True, gamma=gamma)
    mean_up.append(np.average(T_start, weights=weights))

# Decrease solar forcing from the final warm state
for gamma in gamma_down:
    _, T_start = snowball_earth(npoints, dt, tmax_hysteresis, lam_best, epsilon_best, albedo, 3, initial_temp=T_start, dynamic=True, gamma=gamma)
    mean_down.append(np.average(T_start, weights=weights))

plt.figure(figsize=(8, 5))
plt.plot(gamma_up, mean_up, 'o-', color='tab:red', label='Increasing solar forcing')
plt.plot(gamma_down, mean_down, 's-', color='tab:blue', label='Decreasing solar forcing')
plt.axvline(1.0, color='gray', linestyle='--', label='Present-day solar forcing')
plt.xlabel('Solar multiplier (γ)')
plt.ylabel('Global mean temperature (°C)')
plt.title('Task 4: Snowball Earth Hysteresis')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(fig_dir / 'Task4_Hysteresis.png', dpi=300)
plt.show()

print(f'Increasing branch: {np.round(mean_up, 2)}')
print(f'Decreasing branch: {np.round(mean_down, 2)}')
