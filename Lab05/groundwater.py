import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
from scipy.interpolate import interp1d, RegularGridInterpolator
from scipy.sparse import spdiags, kron, eye
from scipy.sparse.linalg import spsolve

Path("Lab05/figures").mkdir(parents=True, exist_ok=True)

# Task 1: Create the computational grid

# Domain size (m)
Lx = 20000
Ly = 10000

# Grid spacing (m)
dx = 500
dy = 500

# Create grid and boundary nodes
x = np.arange(0, Lx + dx, dx)
y = np.arange(0, Ly + dy, dy)

X, Y = np.meshgrid(x, y)

# Number of interior nodes
Nx = len(x) - 2
Ny = len(y) - 2

print("Full grid shape:", X.shape)
print("Interior grid shape:", (Ny, Nx))
print("Number of unknowns:", Nx * Ny)


# Task 2: Define observed fluid potential

# Left boundary
left_y = np.array([0, 3, 6, 8]) * 1000
left_phi = np.array([967, 985, 1000, 990])

# Right boundary
right_y = np.array([1, 4, 9]) * 1000
right_phi = np.array([965, 995, 970])

# Contamination source (m)
spill_x = 2500
spill_y = 7500

# Municipal water supply (m)
well_x_min = 7000
well_x_max = 15000
well_y = 0

# Hydraulic conductivity (m/s)
K_min = 0.05
K_max = 0.20
K = (K_min + K_max) / 2


# Task 3: plot the model domain

plt.figure(figsize=(12, 6))

# Observation wells
plt.scatter(np.zeros(len(left_y)), left_y / 1000, color="red", label="Observation wells", zorder=3)

plt.scatter(np.ones(len(right_y)) * Lx / 1000, right_y / 1000, color="red", zorder=3)

# Label observed fluid potential
for yi, p in zip(left_y, left_phi):
    plt.text(0.3, yi / 1000, str(p))

for yi, p in zip(right_y, right_phi):
    plt.text(19.7, yi / 1000, str(p), ha="right")

# Contamination source
plt.scatter(spill_x / 1000, spill_y / 1000, marker="*", color="orange", s=200, label="Contamination source", zorder=4)

# Municipal water supply
plt.plot([well_x_min / 1000, well_x_max / 1000], [0, 0], color="blue", linewidth=5, label="Municipal water supply")

plt.xlim(-0.5, 20.5)
plt.ylim(-0.5, 10.5)

plt.xticks(np.arange(0, 21, 1))
plt.yticks(np.arange(0, 11, 1))

plt.xlabel("Easting (km)")
plt.ylabel("Northing (km)")
plt.title("Lab 5: Groundwater Contamination")
plt.grid(alpha=0.3)
plt.legend(loc="upper center")
plt.gca().set_aspect("equal")
plt.tight_layout()

plt.savefig("Lab05/figures/01_model_domain.png", dpi=300)
plt.show()

# Task 4: Interpolate boundary conditions

# Left boundary
hydro_left = interp1d(left_y,left_phi,kind="linear",fill_value="extrapolate")(y)

# Right boundary
hydro_right = interp1d(right_y,right_phi,kind="linear",fill_value="extrapolate")(y)

# Bottom boundary
hydro_bot = interp1d([x[0], x[-1]],[hydro_left[0], hydro_right[0]])(x)

# Top boundary
hydro_top = interp1d([x[0], x[-1]],[hydro_left[-1], hydro_right[-1]])(x)

print("Left boundary:", hydro_left)
print("Right boundary:", hydro_right)
print("Bottom boundary:", hydro_bot)
print("Top boundary:", hydro_top)

# Task 5: Construct the sparse Laplacian matrix

# X-direction second derivative
diags_x = np.ones(Nx)
data_x = np.array([-2*diags_x, diags_x, diags_x])
diag_x = np.array([0, -1, 1])
Dxx = spdiags(data_x, diag_x, Nx, Nx) / dx**2

# Y-direction second derivative
diags_y = np.ones(Ny)
data_y = np.array([-2*diags_y, diags_y, diags_y])
diag_y = np.array([0, -1, 1])
Dyy = spdiags(data_y, diag_y, Ny, Ny) / dy**2

# Combine the two derivative matrices
A = (kron(Dxx, eye(Ny)) + kron(eye(Nx), Dyy)).tocsr()

print("Dxx shape:", Dxx.shape)
print("Dyy shape:", Dyy.shape)
print("Laplacian shape:", A.shape)
print("Nonzero elements:", A.nnz)

# Construct the right-hand side
rhs_array = np.zeros((Ny, Nx))
rhs_array[:, 0] += hydro_left[1:-1] / dx**2
rhs_array[:, -1] += hydro_right[1:-1] / dx**2
rhs_array[0, :] += hydro_bot[1:-1] / dy**2
rhs_array[-1, :] += hydro_top[1:-1] / dy**2

rhs_column = rhs_array.ravel(order="F")

# Task 6: Solve the fluid potential field

phi_interior = spsolve(-A, rhs_column).reshape((Ny, Nx), order="F")

# Combine boundary and interior values
phi = np.zeros((len(y), len(x)))
phi[:, 0] = hydro_left
phi[:, -1] = hydro_right
phi[0, :] = hydro_bot
phi[-1, :] = hydro_top
phi[1:-1, 1:-1] = phi_interior

# Numerical validation
residual = -A @ phi_interior.ravel(order="F") - rhs_column

print("Potential field shape:", phi.shape)
print("Minimum potential:", phi.min())
print("Maximum potential:", phi.max())
print("Maximum residual:", np.max(np.abs(residual)))

assert np.max(np.abs(residual)) < 1e-10, "Validation failed"

# Plot fluid potential contours
plt.figure(figsize=(12, 6))
cs = plt.contour(X/1000, Y/1000, phi, levels=np.arange(955, 1005, 5), cmap="jet", linewidths=1.8)
plt.clabel(cs, inline=True, fontsize=10, fmt="%d")
plt.scatter(np.zeros(len(left_y)), left_y/1000, color="red", label="Observation wells")
plt.scatter(np.full(len(right_y), Lx/1000), right_y/1000, color="red")
plt.scatter(spill_x/1000, spill_y/1000, marker="*", color="orange", s=200, label="Contamination source")
plt.plot([well_x_min/1000, well_x_max/1000], [0, 0], color="blue", linewidth=5, label="Municipal water supply")
plt.xlabel("Easting (km)")
plt.ylabel("Northing (km)")
plt.title("Contours of Fluid Potential")
plt.xlim(-0.5, 20.5)
plt.ylim(-0.5, 10.5)
plt.gca().set_aspect("equal")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig("Lab05/figures/03_fluid_potential.png", dpi=300)
plt.show()

# Task 7: Calculate groundwater velocity using Darcy's Law

g = 9.81

# Calculate fluid potential gradients
dphi_dy, dphi_dx = np.gradient(phi, dy, dx)

# Calculate Darcy flux components
u = -K/g * dphi_dx
v = -K/g * dphi_dy

# Calculate flow magnitude
speed = np.sqrt(u**2 + v**2)

# Convert from m/s to m/day
speed_day = speed * 86400

print("Hydraulic conductivity:", K, "m/s")
print("Minimum flow magnitude:", speed_day.min(), "m/day")
print("Maximum flow magnitude:", speed_day.max(), "m/day")
print("Mean flow magnitude:", speed_day.mean(), "m/day")

# Plot groundwater flow magnitude and direction
plt.figure(figsize=(12, 6))

cf = plt.contourf(X/1000, Y/1000, speed_day, levels=20, cmap="Blues")
plt.colorbar(cf, label="Darcy flux magnitude (m/day)")

# Fluid potential contours
cs = plt.contour(X/1000, Y/1000, phi, levels=np.arange(955, 1005, 5), colors="gray", linewidths=0.8)
plt.clabel(cs, fontsize=9, fmt="%d")

# Groundwater flow vectors
step = 2
plt.quiver(X[::step, ::step]/1000, Y[::step, ::step]/1000, u[::step, ::step], v[::step, ::step], color="black", angles="xy", scale_units="xy")

# Contamination source and municipal water supply
plt.scatter(spill_x/1000, spill_y/1000, marker="*", color="orange", s=200, label="Contamination source", zorder=5)
plt.plot([well_x_min/1000, well_x_max/1000], [0, 0], color="blue", linewidth=5, label="Municipal water supply")

plt.xlabel("Easting (km)")
plt.ylabel("Northing (km)")
plt.title("Groundwater Flow Direction and Magnitude")
plt.xlim(-0.5, 20.5)
plt.ylim(-0.5, 10.5)
plt.gca().set_aspect("equal")
plt.legend()
plt.tight_layout()
plt.savefig("Lab05/figures/04_groundwater_velocity.png", dpi=300)
plt.show()

# Validate groundwater flow direction
dot_product = u*dphi_dx + v*dphi_dy

print("Maximum flow-gradient dot product:", dot_product.max())

assert np.all(dot_product <= 1e-12), "Flow direction validation failed"

print("Flow direction validation passed!")

# Task 8: Track contamination trajectory
# Effective porosity assumption
porosity = 1.0

# Interpolate groundwater transport velocity
u_interp = RegularGridInterpolator((y, x), u/porosity, bounds_error=False, fill_value=np.nan)
v_interp = RegularGridInterpolator((y, x), v/porosity, bounds_error=False, fill_value=np.nan)

# Simulation parameters
dt = 86400
max_years = 100
max_steps = int(max_years*365.25*86400/dt)

# Initial contamination location
xp, yp = spill_x, spill_y
trajectory = [[xp, yp]]
elapsed_time = 0
status = "Maximum simulation time reached"

# Euler time stepping
for i in range(max_steps):
    up = u_interp([[yp, xp]]).item()
    vp = v_interp([[yp, xp]]).item()

    if not np.isfinite(up) or not np.isfinite(vp):
        status = "Invalid velocity"
        break

    xn = xp + up*dt
    yn = yp + vp*dt

    # Check whether the particle crosses a domain boundary
    crossings = []

    if xn <= 0 and xn < xp:
        crossings.append(((0-xp)/(xn-xp), "West"))
    if xn >= Lx and xn > xp:
        crossings.append(((Lx-xp)/(xn-xp), "East"))
    if yn <= 0 and yn < yp:
        crossings.append(((0-yp)/(yn-yp), "South"))
    if yn >= Ly and yn > yp:
        crossings.append(((Ly-yp)/(yn-yp), "North"))

    if crossings:
        fraction, boundary = min(crossings)
        xp, yp = xp + fraction*(xn-xp), yp + fraction*(yn-yp)
        elapsed_time += fraction*dt
        trajectory.append([xp, yp])

        if boundary == "South" and well_x_min <= xp <= well_x_max:
            status = "Reached municipal water supply"
        else:
            status = f"Exited through {boundary} boundary"
        break

    xp, yp = xn, yn
    elapsed_time += dt
    trajectory.append([xp, yp])

trajectory = np.array(trajectory)
travel_days = elapsed_time/86400
travel_years = travel_days/365.25

print("Simulation status:", status)
print("Travel time:", travel_days, "days")
print("Travel time:", travel_years, "years")
print("Final location (km):", trajectory[-1]/1000)

# Plot contamination trajectory
plt.figure(figsize=(12, 6))
cf = plt.contourf(X/1000, Y/1000, phi, levels=30, cmap="viridis")
plt.colorbar(cf, label="Fluid potential (m²/s²)")

cs = plt.contour(X/1000, Y/1000, phi, levels=np.arange(955, 1005, 5), colors="white", linewidths=0.7)
plt.clabel(cs, fontsize=9, fmt="%d")

# Groundwater flow direction
step = 3
plt.quiver(X[::step, ::step]/1000, Y[::step, ::step]/1000, u[::step, ::step], v[::step, ::step], color="white", alpha=0.6)

# Contamination trajectory
plt.plot(trajectory[:, 0]/1000, trajectory[:, 1]/1000, color="red", linewidth=2.5, label="Contamination trajectory")
plt.scatter(spill_x/1000, spill_y/1000, marker="*", color="orange", s=200, label="Contamination source", zorder=5)
plt.scatter(trajectory[-1, 0]/1000, trajectory[-1, 1]/1000, marker="X", color="red", s=100, label="Final location", zorder=5)
plt.plot([well_x_min/1000, well_x_max/1000], [0, 0], color="blue", linewidth=5, label="Municipal water supply")

plt.xlabel("Easting (km)")
plt.ylabel("Northing (km)")
plt.title(f"Contamination Trajectory (K = {K:.3f} m/s)")
plt.xlim(-0.5, 20.5)
plt.ylim(-0.5, 10.5)
plt.gca().set_aspect("equal")
plt.legend(loc="upper right")
plt.tight_layout()
plt.savefig("Lab05/figures/05_contamination_trajectory.png", dpi=300)
plt.show()

# Calculate total trajectory length
travel_distance = np.sum(np.sqrt(np.sum(np.diff(trajectory, axis=0)**2, axis=1)))

print("Total travel distance:", travel_distance/1000, "km")
print("Mean transport speed:", travel_distance/travel_days if travel_days > 0 else np.nan, "m/day")

# Task 9: Sensitivity and uncertainty analysis


def track_particle(K_test, dt=86400, max_years=100, x_grid=x, y_grid=y, grad_x=dphi_dx, grad_y=dphi_dy):
    """
    Track the contaminant particle using the Forward Euler method.

    Inputs:
        K_test: hydraulic conductivity (m/s)
        dt: time step (s)
        max_years: maximum simulation time (years)
        x_grid, y_grid: grid coordinates (m)
        grad_x, grad_y: fluid potential gradients (m/s^2)

    Returns:
        path: particle coordinates (m)
        travel time (days)
        distance: total travel distance (m)
        status: final transport status
    """
    # Calculate transport velocity
    u_test = -K_test/g*grad_x/porosity
    v_test = -K_test/g*grad_y/porosity

    u_func = RegularGridInterpolator((y_grid, x_grid), u_test, bounds_error=False, fill_value=np.nan)
    v_func = RegularGridInterpolator((y_grid, x_grid), v_test, bounds_error=False, fill_value=np.nan)
    xp, yp = spill_x, spill_y
    path = [[xp, yp]]
    elapsed_time = 0
    status = "Maximum simulation time reached"
    max_steps = int(max_years*365.25*86400/dt)

    for i in range(max_steps):
        up = u_func([[yp, xp]]).item()
        vp = v_func([[yp, xp]]).item()

        if not np.isfinite(up) or not np.isfinite(vp):
            status = "Invalid velocity"
            break

        xn, yn = xp + up*dt, yp + vp*dt
        crossings = []

        if xn <= 0 and xn < xp:
            crossings.append(((0-xp)/(xn-xp), "West"))
        if xn >= Lx and xn > xp:
            crossings.append(((Lx-xp)/(xn-xp), "East"))
        if yn <= 0 and yn < yp:
            crossings.append(((0-yp)/(yn-yp), "South"))
        if yn >= Ly and yn > yp:
            crossings.append(((Ly-yp)/(yn-yp), "North"))

        if crossings:
            fraction, boundary = min(crossings)
            xp, yp = xp + fraction*(xn-xp), yp + fraction*(yn-yp)
            elapsed_time += fraction*dt
            path.append([xp, yp])

            if boundary == "South" and well_x_min <= xp <= well_x_max:
                status = "Reached municipal water supply"
            else:
                status = f"Exited through {boundary} boundary"
            break

        xp, yp = xn, yn
        elapsed_time += dt
        path.append([xp, yp])

    path = np.array(path)
    distance = np.sum(np.sqrt(np.sum(np.diff(path, axis=0)**2, axis=1)))

    return path, elapsed_time/86400, distance, status

# Test different hydraulic conductivity values
K_values = np.linspace(K_min, K_max, 7)
results = []
trajectories = {}

for K_test in K_values:
    path, days, distance, status = track_particle(K_test)
    trajectories[K_test] = path
    results.append([K_test, days, days/365.25, distance/1000, path[-1, 0]/1000, path[-1, 1]/1000, status])

results_df = pd.DataFrame(results, columns=["K", "Travel_days", "Travel_years", "Distance_km", "Final_x_km", "Final_y_km", "Status"])

print("\nHydraulic conductivity sensitivity:")
print(results_df.round(4).to_string(index=False))

results_df.to_csv("Lab05/K_sensitivity.csv", index=False)

# Compare numerical results with theoretical predictions
K_ref = K
T_ref = travel_years

K_theory = np.linspace(K_min, K_max, 100)
T_theory = T_ref*K_ref/K_theory

arrived = results_df["Status"] == "Reached municipal water supply"

plt.figure(figsize=(8, 5))
plt.plot(K_theory, T_theory, "--", color="gray", linewidth=2, label="Theoretical relationship")
plt.scatter(results_df.loc[arrived, "K"], results_df.loc[arrived, "Travel_years"], color="royalblue", s=60, label="Numerical simulation", zorder=3)
plt.scatter(K_ref, T_ref, color="red", s=80, label="Baseline simulation", zorder=4)
plt.xlabel("Hydraulic conductivity (m/s)")
plt.ylabel("Arrival time (years)")
plt.title("Sensitivity of Arrival Time to Hydraulic Conductivity")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("Lab05/figures/06_K_sensitivity.png", dpi=300)
plt.show()

# Compare trajectories under different hydraulic conductivity values
plt.figure(figsize=(12, 6))

cs = plt.contour(X/1000, Y/1000, phi, levels=np.arange(955, 1005, 5), colors="gray", linewidths=0.8)
plt.clabel(cs, fontsize=9, fmt="%d")

colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(K_values)))

for K_test, color in zip(K_values, colors):
    path = trajectories[K_test]
    plt.plot(path[:, 0]/1000, path[:, 1]/1000, color=color, linewidth=2, label=f"K = {K_test:.3f} m/s")

plt.scatter(spill_x/1000, spill_y/1000, marker="*", color="orange", s=200, label="Contamination source", zorder=5)
plt.plot([well_x_min/1000, well_x_max/1000], [0, 0], color="blue", linewidth=5, label="Municipal water supply")
plt.xlabel("Easting (km)")
plt.ylabel("Northing (km)")
plt.title("Contamination Trajectories under Different Hydraulic Conductivities")
plt.xlim(-0.5, 20.5)
plt.ylim(-0.5, 10.5)
plt.gca().set_aspect("equal")
plt.legend(loc="upper right", fontsize=9)
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig("Lab05/figures/07_trajectory_sensitivity.png", dpi=300)
plt.show()

# Task 10: Numerical convergence tests

# Temporal convergence test
dt_values = np.array([0.25, 0.5, 1, 5, 10])
temporal_results = []

for dt_test in dt_values:
    path, days, distance, status = track_particle(K, dt=dt_test*86400)
    temporal_results.append([dt_test, days/365.25, distance/1000, path[-1, 0]/1000, path[-1, 1]/1000, status])

temporal_df = pd.DataFrame(temporal_results, columns=["dt_days", "Travel_years", "Distance_km", "Final_x_km", "Final_y_km", "Status"])

# Use the finest time step as the numerical reference
T_reference = temporal_df.iloc[0]["Travel_years"]
temporal_df["Relative_error_pct"] = abs(temporal_df["Travel_years"]-T_reference)/T_reference*100

print("\nTemporal convergence test:")
print(temporal_df.round(6).to_string(index=False))

temporal_df.to_csv("Lab05/temporal_convergence.csv", index=False)

# Plot temporal convergence
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(temporal_df["dt_days"], temporal_df["Travel_years"], "o-", color="royalblue")
axes[0].axhline(T_reference, color="gray", linestyle="--", label="Reference (0.25 day)")
axes[0].set_xlabel("Time step (days)")
axes[0].set_ylabel("Arrival time (years)")
axes[0].set_title("(a) Temporal convergence")
axes[0].legend()

axes[1].plot(temporal_df["dt_days"], temporal_df["Relative_error_pct"], "o-", color="darkorange")
axes[1].set_xlabel("Time step (days)")
axes[1].set_ylabel("Relative error (%)")
axes[1].set_title("(b) Relative numerical error")

for ax in axes:
    ax.set_xscale("log")
    ax.set_xticks(dt_values)
    ax.set_xticklabels(["0.25", "0.5", "1", "5", "10"])
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("Lab05/figures/08_temporal_convergence.png", dpi=300)
plt.show()

# Solve groundwater potential for different grid resolutions
def solve_groundwater(dx_test, dy_test, north_offset=0, south_offset=0):
    """
    Solve the groundwater potential for a given grid and boundary conditions.

    Inputs:
        dx_test, dy_test: grid spacing (m)
        north_offset: northern boundary perturbation (m^2/s^2)
        south_offset: southern boundary perturbation (m^2/s^2)

    Returns:
        x_test, y_test: grid coordinates (m)
        phi_test: fluid potential field (m^2/s^2)
        grad_x, grad_y: fluid potential gradients (m/s^2)
    """
    x_test = np.arange(0, Lx+dx_test, dx_test)
    y_test = np.arange(0, Ly+dy_test, dy_test)
    Nx_test, Ny_test = len(x_test)-2, len(y_test)-2

    # Interpolate boundary conditions
    left = interp1d(left_y, left_phi, kind="linear", fill_value="extrapolate")(y_test)
    right = interp1d(right_y, right_phi, kind="linear", fill_value="extrapolate")(y_test)
    bottom = interp1d([0, Lx], [left[0], right[0]])(x_test)
    top = interp1d([0, Lx], [left[-1], right[-1]])(x_test)
    # Apply boundary perturbations
    bottom += south_offset*np.sin(np.pi*x_test/Lx)
    top += north_offset*np.sin(np.pi*x_test/Lx)

    # Construct sparse derivative matrices
    ex, ey = np.ones(Nx_test), np.ones(Ny_test)
    Dxx_test = spdiags(np.array([-2*ex, ex, ex]), [0, -1, 1], Nx_test, Nx_test)/dx_test**2
    Dyy_test = spdiags(np.array([-2*ey, ey, ey]), [0, -1, 1], Ny_test, Ny_test)/dy_test**2
    A_test = (kron(Dxx_test, eye(Ny_test))+kron(eye(Nx_test), Dyy_test)).tocsr()

    # Construct right-hand side
    rhs = np.zeros((Ny_test, Nx_test))
    rhs[:, 0] += left[1:-1]/dx_test**2
    rhs[:, -1] += right[1:-1]/dx_test**2
    rhs[0, :] += bottom[1:-1]/dy_test**2
    rhs[-1, :] += top[1:-1]/dy_test**2

    # Solve fluid potential
    phi_test = np.zeros((len(y_test), len(x_test)))
    phi_test[:, 0], phi_test[:, -1] = left, right
    phi_test[0, :], phi_test[-1, :] = bottom, top
    phi_test[1:-1, 1:-1] = spsolve(-A_test, rhs.ravel(order="F")).reshape((Ny_test, Nx_test), order="F")

    # Calculate potential gradients
    grad_y, grad_x = np.gradient(phi_test, dy_test, dx_test)

    return x_test, y_test, phi_test, grad_x, grad_y

# Spatial convergence test
grid_sizes = [2000, 1000, 500, 250, 125]
spatial_results = []
spatial_paths = {}

for ds in grid_sizes:
    x_test, y_test, phi_test, grad_x, grad_y = solve_groundwater(ds, ds)
    path, days, distance, status = track_particle(K, dt=0.25*86400, x_grid=x_test, y_grid=y_test, grad_x=grad_x, grad_y=grad_y)
    spatial_paths[ds] = path
    spatial_results.append([ds, days/365.25, distance/1000, path[-1, 0]/1000, path[-1, 1]/1000, status])

spatial_df = pd.DataFrame(spatial_results, columns=["Grid_m", "Travel_years", "Distance_km", "Final_x_km", "Final_y_km", "Status"])

# Use the finest grid as the numerical reference
T_reference = spatial_df.iloc[-1]["Travel_years"]
spatial_df["Relative_error_pct"] = abs(spatial_df["Travel_years"]-T_reference)/T_reference*100

print("\nSpatial convergence test:")
print(spatial_df.round(6).to_string(index=False))

spatial_df.to_csv("Lab05/spatial_convergence.csv", index=False)

# Plot spatial convergence
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(spatial_df["Grid_m"], spatial_df["Travel_years"], "o-", color="royalblue")
axes[0].axhline(T_reference, color="gray", linestyle="--", label="Reference (125 m)")
axes[0].set_xlabel("Grid spacing (m)")
axes[0].set_ylabel("Arrival time (years)")
axes[0].set_title("(a) Spatial convergence")
axes[0].legend()

axes[1].plot(spatial_df["Grid_m"], spatial_df["Relative_error_pct"], "o-", color="darkorange")
axes[1].set_xlabel("Grid spacing (m)")
axes[1].set_ylabel("Relative error (%)")
axes[1].set_title("(b) Relative numerical error")

for ax in axes:
    ax.set_xscale("log")
    ax.set_xticks(sorted(grid_sizes))
    ax.set_xticklabels(sorted(grid_sizes))
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("Lab05/figures/09_spatial_convergence.png", dpi=300)
plt.show()

# Task 11: Boundary condition sensitivity analysis

scenarios = {
    "Baseline": (0, 0),
    "North high": (5, 0),
    "North low": (-5, 0),
    "South high": (0, 5),
    "South low": (0, -5)
}

boundary_results = []
boundary_paths = {}

for name, (north, south) in scenarios.items():
    x_test, y_test, phi_test, grad_x, grad_y = solve_groundwater(dx, dy, north_offset=north, south_offset=south)
    path, days, distance, status = track_particle(K, dt=86400, x_grid=x_test, y_grid=y_test, grad_x=grad_x, grad_y=grad_y)
    boundary_paths[name] = path
    boundary_results.append([name, north, south, days/365.25, distance/1000, path[-1, 0]/1000, path[-1, 1]/1000, status])

boundary_df = pd.DataFrame(boundary_results, columns=["Scenario", "North_offset", "South_offset", "Travel_years", "Distance_km", "Final_x_km", "Final_y_km", "Status"])

print("\nBoundary condition sensitivity:")
print(boundary_df.round(4).to_string(index=False))

boundary_df.to_csv("Lab05/boundary_sensitivity.csv", index=False)

# Plot boundary sensitivity trajectories
plt.figure(figsize=(12, 6))

cs = plt.contour(X/1000, Y/1000, phi, levels=np.arange(955, 1005, 5), colors="gray", linewidths=0.8, alpha=0.6)
plt.clabel(cs, fontsize=9, fmt="%d")

colors = ["black", "red", "orange", "royalblue", "green"]

for (name, path), color in zip(boundary_paths.items(), colors):
    plt.plot(path[:, 0]/1000, path[:, 1]/1000, color=color, linewidth=2, label=name)
    plt.scatter(path[-1, 0]/1000, path[-1, 1]/1000, color=color, marker="x", s=60)

plt.scatter(spill_x/1000, spill_y/1000, marker="*", color="orange", s=200, label="Contamination source", zorder=5)
plt.plot([well_x_min/1000, well_x_max/1000], [0, 0], color="blue", linewidth=5, label="Municipal water supply")

plt.xlabel("Easting (km)")
plt.ylabel("Northing (km)")
plt.title("Sensitivity of Contamination Trajectories to Boundary Conditions")
plt.xlim(-0.5, 20.5)
plt.ylim(-0.5, 10.5)
plt.gca().set_aspect("equal")
plt.legend(loc="upper right")
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig("Lab05/figures/10_boundary_sensitivity.png", dpi=300)
plt.show()
