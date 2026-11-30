# Ground Effect Aerodynamics with a Parallel Lattice Boltzmann Solver

**SCI 596 (Scientific Computing and Visualization) final project, USC, Fall 2026**

A 2D Lattice Boltzmann (LBM) wind tunnel for an inverted race car wing running close to the ground,
written first as a NumPy prototype and then as a C/OpenMP solver validated against it.
The project asks a simple question: **how does downforce change as a wing gets closer to the road,
and why does a low resolution simulation get the answer wrong?**

<! -- After running omp/gif_omp.sl, copy results_gif/anim_re9600_h40.gif to results/omp/ -->
![Vortex shedding behind an inverted wing in ground effect](/anim_re9600_h40.gif)
![](/wing.jpeg)
---

## Highlights

- **Physics:** D2Q9 LBM with BGK collisions, a Smagorinsky turbulence model, a moving ground,
  inflow/outflow boundaries and momentum exchange force measurement.
- **Verification:** the C/OpenMP solver reproduces the Python reference to machine precision
  (velocity fields agree to ~10⁻¹⁵, forces to 9 digits) and gives bit identical results on any thread count.
- **Performance:** **27.5× speedup on 32 threads (86% parallel efficiency), 491 million lattice
  updates per second** on one USC CARC node.
- **Result:** at low Reynolds number, viscosity hides ground effect completely. As Re increases, the
  downforce collapse moves closer to the ground and a real ground effect gain appears (+14% at h/c = 0.25, Re 9600).

---

## Background

Since 2022, Formula 1 cars generate most of their downforce from the floor and wings working close
to the ground (*ground effect*). Air squeezed between a wing and the road speeds up, its pressure drops,
and the wing is pulled down harder than it would be in free air. Too close to the ground, however,
the flow chokes and downforce collapses. This collapse also drives the *porpoising* instability
(cars bouncing at high speed), which is the planned extension of this project.

## Method

### Why Lattice Boltzmann instead of Navier–Stokes?
LBM tracks distributions of fluid particles moving in 9 directions on a grid; in the low Mach limit it
recovers the incompressible Navier–Stokes equations. It was chosen because:

1. **Every update is local** (a cell only talks to its neighbours), with no global pressure Poisson solve,
   so it parallelizes almost perfectly. This is the same locality as the linked list cell method in parallel MD.
2. **Geometry is trivial**: a solid is just a set of grid cells with a bounce back rule; no body fitted mesh.
3. **Moving boundaries** (the road, and later a bouncing car) need no re meshing.

### Model
| Component | Implementation |
|---|---|
| Lattice | D2Q9, BGK collision, relaxation time τ (viscosity ν = (τ − ½)/3) |
| Turbulence | Smagorinsky subgrid model (C_s = 0.12) for the higher Re runs |
| Wing | Inverted NACA 4412, chord 80 or 160 cells, 4° angle of attack (nose down) |
| Ground | Moving wall at the free stream speed (the road moves relative to the car) |
| Boundaries | Fixed velocity inlet, zero gradient outlet, free stream top |
| Forces | Momentum exchange on every fluid→wing link (2 f_i c_i per bounced particle) |
| Outputs | Downforce and drag coefficients averaged over the last third of each run, plus oscillation amplitude |

### Code structure
```
python/   lbm_wing.py        NumPy prototype and reference solution
          run_sweep.sl       Slurm job: ride height sweeps (parallel processes)
omp/      lbm_wing_omp.c     C/OpenMP solver (same physics, same command line options)
          Makefile
          sweep_omp.sl       ride height sweeps at Re 4800 and Re 9600
          scaling_omp.sl     OpenMP strong scaling study (1–32 threads)
          gif_omp.sl         animation run
          plot_results.py    flow field, sweep and scaling plots
          make_gif.py        vorticity frames  > animated GIF
results/  logs and figures from the runs below
```

### Parallelization (OpenMP)
- Structure of arrays layout `f[i][y][x]` so each direction is a contiguous array (streaming becomes `memcpy`).
- Pull scheme streaming and fused collide/bounce back loops, parallelized over grid rows (`schedule(static)`).
- Force on the wing computed as an OpenMP `reduction` over a precomputed list of boundary links.
- Parallel first touch initialization, `OMP_PROC_BIND=close`, `OMP_PLACES=cores`.
- Reproducible initial noise from a hash of the cell index, so results do not depend on the thread count.

---

## Results

### 1. Verification: C/OpenMP vs. Python
On a reduced test case with identical initial conditions, the two codes produce the same wing mask cell for cell,
velocity fields that agree to ~10⁻¹⁵, and force coefficients that agree to 9 significant digits (with and without the
turbulence model). On the full production sweep at Re 4800 (different random initial noise), they agree to the third decimal:

| h (cells) | Python C_down | C/OpenMP C_down |
|---|---|---|
| 6 | −0.169 | −0.169 |
| 12 | 0.173 | 0.174 |
| 20 | 0.261 | 0.260 |
| 60 | 0.248 | 0.249 |
| 120 | 0.281 | 0.281 |

### 2. Ground effect depends on Reynolds number

![Downforce relative to free air for three Reynolds numbers](results/ground_effect_vs_re.png)

| Re | Downforce starts collapsing below h/c ≈ | Gain over free air at best height |
|---|---|---|
| 1200 | 0.75 | none (monotonic decrease) |
| 4800 | 0.25 | ≈ 0% |
| 9600 | 0.2 | **+14%** (h/c = 0.25) |

**Interpretation.** The boundary layer on the wing's suction surface scales roughly as 5c/√Re:
about 11 cells at Re 1200 and 6 cells at Re 4800 (chord 80). When the gap to the ground is only a few
boundary layer thicknesses, the flow under the wing chokes and downforce collapses. As Re increases,
the boundary layer thins, the collapse moves closer to the ground, and the Venturi suction under the
wing produces a real gain over free air. Wind tunnel experiments on single element wings at
Re ≈ 5×10⁵ (Zerihan & Zhang, 2000) find a much larger gain peaking near h/c ≈ 0.1; the trend in these
simulations points in that direction but is far from that regime.

<p float="left">
  <img src="results/omp/sweep_re9600.png" width="49%"/>
  <img src="results/omp/vorticity_re9600_h24.png" width="49%"/>
</p>

Error bars show the amplitude of the force oscillation caused by vortex shedding, not the uncertainty
of the mean. The vorticity plot (h/c = 0.15, Re 9600) shows the shed vortices interacting with the moving ground.

### 3. Performance

![OpenMP strong scaling](results/omp/scaling.png)

Strong scaling on a 1040 × 560 grid (582k cells, Smagorinsky on), one exclusive CARC node:

| Threads | Time (1000 steps) | Speedup | Efficiency | MLUPS |
|---|---|---|---|---|
| 1 | 32.58 s | 1.00 | 100% | 17.9 |
| 2 | 16.70 s | 1.95 | 98% | 34.9 |
| 4 | 9.04 s | 3.60 | 90% | 64.4 |
| 8 | 5.32 s | 6.12 | 77% | 109.5 |
| 16 | 2.31 s | 14.08 | 88% | 251.8 |
| 32 | 1.19 s | 27.49 | 86% | 491.3 |

(MLUPS = million lattice site updates per second.) The force coefficients are identical for every
thread count. A full production run (582k cells, 12,000 steps) takes about 34 s on 16 threads; the
equivalent NumPy prototype takes minutes per run on a much smaller grid.

---

## How to run

**Requirements:** a C compiler with OpenMP (gcc), Python 3.8+ with `numpy` and `matplotlib` (for plots and the prototype).

```bash
pip install -r requirements.txt

# C/OpenMP solver
cd omp && make
OMP_NUM_THREADS=8 ./lbm_wing_omp --h 12 --aoa 4 --tau 0.505 --smag 0.12 --out test
python plot_results.py field test          # -> test.png
./lbm_wing_omp --help                       # all options

# Python prototype
cd ../python
python lbm_wing.py --h 12 --aoa 4
```

On USC CARC (Slurm): `cd omp && sbatch sweep_omp.sl`, `sbatch scaling_omp.sl`, `sbatch gif_omp.sl`
(edit the account and partition at the top of each script for other clusters).

> On login nodes with many cores, set `export OPENBLAS_NUM_THREADS=1` before running the plotting scripts.

---

## Limitations
- **2D**: no wing tip vortices or 3D relief effects; trends are comparable with experiments, absolute numbers are not.
- **Low Reynolds number** (≤ 10⁴ vs. ~10⁶ for a real car) and an LES model in place of resolved turbulence.
-  **Re and resolution changed together** between the Re 4800 and Re 9600 sweeps; a grid-convergence check is planned.
   **Stair stepped wing surface** (simple bounce back) and weak acoustic waves from the impulsive start.

## Future work
1. Grid convergence check and a Re ≈ 19,200 sweep (chord 320 cells, ~2.3M cells).
2. **Full 2D car**: front wing, Venturi floor, diffuser and rear wing, with per component forces and aero balance.
3. **Porpoising**: couple the car to a spring–mass suspension and find the speed and stiffness where it starts bouncing.
4. GPU (CUDA/SYCL) and MPI domain decomposition versions.

## References
- P. Mocz, *Create Your Own Lattice Boltzmann Simulation (With Python)*: the starting point of the Python prototype.
- T. Krüger et al., *The Lattice Boltzmann Method: Principles and Practice*, Springer, 2017.
- A. J. C. Ladd, "Numerical simulations of particulate suspensions via a discretized Boltzmann equation", *J. Fluid Mech.* 271, 1994 (momentum-exchange forces).
- J. Zerihan and X. Zhang, "Aerodynamics of a single element wing in ground effect", *Journal of Aircraft* 37(6), 2000.
