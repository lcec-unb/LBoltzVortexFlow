# LBoltzVortexFlow

LBoltzVortexFlow is a code that simulates two-dimensional multiphase flows, with or without magnetic fluids and their associated fields and effects. The flow is solved with the lattice Boltzmann method (BGK collision operator), the magnetic field with a Poisson equation, and the interaction between the two fluids with the Cahn-Hilliard (free-energy) model.

## Structure

| Folder | Content |
|---|---|
| `lbm/` | D2Q9 lattice Boltzmann step with capillary, magnetic and Darcy forcing |
| `cahn_hilliard/` | Phase-field (Cahn-Hilliard) solver |
| `Magnetismo/` | Magnetostatic Poisson solver (SOR) and permanent-magnet field |
| `initialization/` | Initial interface profile and pressure field |
| `gpu/` | CUDA port of the three solvers (numba.cuda) |
| `post_process/` | Output, VTK export and growth-rate extraction |

## Running

```bash
pip install -r requirements.txt
python main.py
```

The cases to run are listed in `casos.json`. Each case writes its output (VTK snapshots, time series and a run report) to its own folder.
