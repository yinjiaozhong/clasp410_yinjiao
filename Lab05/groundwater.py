import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from scipy.sparse import spdiags, kron, eye
from scipy.sparse.linalg import spsolve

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

