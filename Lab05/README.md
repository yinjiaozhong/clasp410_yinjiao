# Lab 5: Groundwater Contamination Modeling

## 1. Objective

The objective of this lab is to simulate groundwater flow and investigate whether contamination from a spill can reach the municipal water supply. A two-dimensional groundwater model is developed using observed fluid potentials, finite difference methods, sparse matrices, and Lagrangian particle tracking.

## 2. Methodology

### Computational Grid and Boundary Conditions

The study area covers 20 km × 10 km. A uniform grid spacing of 500 m is used, resulting in 741 interior unknowns. Fluid potentials along the boundaries are estimated using linear interpolation and extrapolation of the observation well measurements.

### Groundwater Potential

Under steady-state conditions with uniform hydraulic conductivity and no internal sources or sinks, the groundwater potential satisfies the Laplace equation:

∇²φ = 0

Second-order centered finite differences are used to approximate the spatial derivatives. Sparse matrices and Kronecker products are used to construct the two-dimensional Laplacian operator. The resulting linear system is solved using `scipy.sparse.linalg.spsolve`.

### Groundwater Flow and Contamination Transport

Groundwater flow is calculated using Darcy's law. The contamination trajectory is simulated using the Forward Euler method with a time step of one day. Groundwater velocities at the particle location are obtained through spatial interpolation.

The simulation stops when the particle reaches a model boundary or the maximum simulation time.

## 3. Results

### Baseline Simulation

The baseline simulation uses a hydraulic conductivity of 0.125 m/s.

| Parameter | Result |
|---|---:|
| Grid spacing | 500 m |
| Time step | 1 day |
| Travel time | 21.82 years |
| Total travel distance | 13.54 km |
| Mean transport speed | 1.70 m/day |
| Final location | (11.24, 0) km |
| Municipal water supply reached | Yes |

The contaminant initially moves northeast before turning southeast and eventually reaches the municipal water supply along the southern boundary.

### Hydraulic Conductivity Sensitivity

Seven hydraulic conductivity values ranging from 0.05 to 0.20 m/s are tested. The contaminant reaches the municipal water supply in all seven simulations, with arrival times ranging from 13.64 to 54.54 years.

The numerical results agree with the theoretical inverse relationship between hydraulic conductivity and travel time. The contamination trajectories remain nearly identical because changing a spatially uniform hydraulic conductivity changes the flow magnitude but not its direction.

### Numerical Convergence

Temporal convergence is evaluated using time steps ranging from 0.25 to 10 days. Spatial convergence is evaluated using grid spacings ranging from 125 to 2000 m.

The selected time step of one day produces a relative difference of 0.0176% compared with the 0.25-day reference. The selected grid spacing of 500 m produces a relative difference of 0.0999% compared with the 125 m reference.

These results support the selected spatial and temporal resolutions.

### Boundary Condition Sensitivity

The northern and southern boundary potentials are independently perturbed by up to ±5 m²/s² while maintaining the original corner values.

| Scenario | Travel time (years) | Final destination |
|---|---:|---|
| Baseline | 21.82 | Municipal water supply |
| North high | 15.13 | Municipal water supply |
| North low | 15.53 | Northern boundary |
| South high | 46.40 | Municipal water supply |
| South low | 14.75 | Municipal water supply |

Unlike hydraulic conductivity, changing the boundary conditions affects both the travel time and the contamination trajectory. When the northern boundary potential is reduced, the contaminant exits through the northern boundary instead of reaching the municipal water supply.

## 4. Discussion and Limitations

The baseline simulation suggests that contamination may reach the municipal water supply. However, the sensitivity experiments show that the predicted arrival time and destination depend on the assumed boundary conditions.

The model assumes steady-state groundwater flow, spatially uniform hydraulic conductivity, and a simplified effective porosity. Contaminant dispersion, diffusion, chemical reactions, and temporal changes in groundwater flow are not included.

The boundary perturbations represent hypothetical scenarios rather than measured uncertainties. Therefore, the simulated arrival times should be interpreted as model-based estimates rather than exact predictions.

## 5. Conclusion

A two-dimensional groundwater flow model was successfully developed using sparse matrices and finite difference methods. Under the baseline conditions, the contaminant reaches the municipal water supply after approximately 21.82 years.

Hydraulic conductivity controls how fast the contaminant travels, while boundary conditions can control both how fast and where it travels. Additional groundwater observations would help reduce uncertainty in the predicted contamination trajectory.

## 6. How to Run

Required Python packages:

- NumPy
- SciPy
- Matplotlib
- Pandas

Run the following command from the repository root:

```bash
python Lab05/groundwater.py
```

The program generates groundwater potential maps, flow fields, contamination trajectories, sensitivity analyses, and numerical convergence results.