"""
2D Lattice Boltzmann (D2Q9, BGK) simulation of an inverted race-car wing in ground effect.

Based on Philip Mocz's "Create Your Own Lattice Boltzmann Simulation" (cylinder flow),
extended with:
  - an inverted NACA 4-digit wing with angle of attack and ride height
  - a moving ground (the road moves under the car in the car's frame)
  - inlet / outlet boundaries instead of periodic wrap-around
  - downforce and drag via the momentum-exchange method

All quantities are in lattice units (dx = dt = 1). Y index increases upward; the ground is row 0.

Usage:
    python lbm_wing.py                      # one run, default ride height
    python lbm_wing.py --h 10 --aoa 6       # ride height 10 cells, 6 deg angle of attack
    python lbm_wing.py --sweep              # downforce vs ride height (ground-effect curve)
"""

import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path

# ---------------------------------------------------------------------------
# D2Q9 lattice (same ordering as the original tutorial)
#   8 1 2
#   7 0 3
#   6 5 4
# ---------------------------------------------------------------------------
NL = 9
cxs = np.array([0, 0, 1, 1, 1, 0, -1, -1, -1])
cys = np.array([0, 1, 1, 0, -1, -1, -1, 0, 1])
weights = np.array([4/9, 1/9, 1/36, 1/9, 1/36, 1/9, 1/36, 1/9, 1/36])
OPP = np.array([0, 5, 6, 7, 8, 1, 2, 3, 4])   # opposite direction of each i


def equilibrium(rho, ux, uy):
    """Maxwell-Boltzmann equilibrium expanded to 2nd order in velocity (c_s^2 = 1/3)."""
    cu = cxs * ux[..., None] + cys * uy[..., None]          # c_i . u   for every direction
    usq = (ux**2 + uy**2)[..., None]
    return rho[..., None] * weights * (1 + 3*cu + 4.5*cu**2 - 1.5*usq)


def naca_inverted(chord, m=0.04, p=0.4, t=0.12, n=200):
    """Closed outline of a NACA mpxx airfoil, flipped upside down (camber points to the ground)."""
    beta = np.linspace(0, np.pi, n)
    x = 0.5 * (1 - np.cos(beta))                              # cluster points at the edges
    yt = 5*t*(0.2969*np.sqrt(x) - 0.1260*x - 0.3516*x**2 + 0.2843*x**3 - 0.1036*x**4)
    yc = np.where(x < p, m/p**2*(2*p*x - x**2), m/(1-p)**2*((1-2*p) + 2*p*x - x**2))
    dyc = np.where(x < p, 2*m/p**2*(p - x), 2*m/(1-p)**2*(p - x))
    th = np.arctan(dyc)
    xu, yu = x - yt*np.sin(th), yc + yt*np.cos(th)
    xl, yl = x + yt*np.sin(th), yc - yt*np.cos(th)
    xs = np.concatenate([xu, xl[::-1]]) * chord
    ys = -np.concatenate([yu, yl[::-1]]) * chord              # minus sign = inverted wing
    return xs, ys


def wing_mask(Nx, Ny, chord, x_le, h, aoa_deg):
    """Boolean mask of solid wing cells.
    aoa_deg > 0 tilts the leading edge DOWN, which increases downforce on an inverted wing.
    h = gap (in cells) between the lowest point of the wing and the ground surface."""
    xs, ys = naca_inverted(chord)
    a = np.deg2rad(aoa_deg)
    # rotate about the quarter-chord point; negative angle drops the leading edge
    xc = 0.25 * chord
    xr = xc + (xs - xc)*np.cos(a) - ys*np.sin(a)
    yr = (xs - xc)*np.sin(a) + ys*np.cos(a)       # leading edge (xs < xc) moves down
    xr += x_le
    yr += (1 + h) - yr.min()                                   # ground surface is at y = 0.5..1
    X, Y = np.meshgrid(np.arange(Nx), np.arange(Ny))
    pts = np.column_stack([X.ravel(), Y.ravel()])
    return Path(np.column_stack([xr, yr])).contains_points(pts).reshape(Ny, Nx)


def run(h=12, aoa=4.0, chord=80, Nx=520, Ny=140, U=0.1, tau=0.52,
        Nt=6000, moving_ground=True, plot=True, tag="", cs_smag=0.0, noise=0.001):
    nu = (tau - 0.5) / 3
    Re = U * chord / nu
    print(f"[run] h={h} aoa={aoa}  Re={Re:.0f}  nu={nu:.4f}  grid={Nx}x{Ny}  steps={Nt}")

    rho0 = 1.0
    wing = wing_mask(Nx, Ny, chord, x_le=int(1.2*chord), h=h, aoa_deg=aoa)
    ground = np.zeros((Ny, Nx), bool)
    ground[0, :] = True
    solid = wing | ground
    fluid = ~solid

    # For the force: link i of a wing cell is a "hit" if the particle came from a fluid cell.
    # After streaming, a particle in direction i at cell x came from x - c_i.
    hit = [wing & np.roll(np.roll(fluid, cxs[i], axis=1), cys[i], axis=0) for i in range(NL)]

    # Initial condition: uniform flow U to the right, tiny noise to trigger vortex shedding
    ux0 = np.full((Ny, Nx), U)
    uy0 = np.zeros((Ny, Nx))
    F = equilibrium(np.ones((Ny, Nx))*rho0, ux0, uy0)
    F *= 1 + noise*np.random.default_rng(0).standard_normal(F.shape)
    Fin = equilibrium(np.full(Ny, rho0), np.full(Ny, U), np.zeros(Ny))   # inlet column
    u_wall = U if moving_ground else 0.0

    hist_t, hist_fx, hist_fy = [], [], []
    for it in range(Nt):
        # 1) Drift: every particle moves one cell along its direction
        for i in range(NL):
            F[:, :, i] = np.roll(F[:, :, i], cxs[i], axis=1)
            F[:, :, i] = np.roll(F[:, :, i], cys[i], axis=0)

        # 2) Open boundaries: fixed inflow on the left, zero-gradient outflow on the right,
        #    free stream on the top
        F[:, 0, :] = Fin
        F[:, -1, :] = F[:, -2, :]
        F[-1, :, :] = equilibrium(np.full(Nx, rho0), np.full(Nx, U), np.zeros(Nx))

        # 3) Force on the wing (momentum exchange): each particle that hits the wing with
        #    velocity c_i bounces back with -c_i, so the wing receives 2 * F_i * c_i
        fx = fy = 0.0
        for i in range(1, NL):
            s = F[:, :, i][hit[i]].sum()
            fx += 2 * s * cxs[i]
            fy += 2 * s * cys[i]

        # 4) Bounce-back: particles inside solid cells reverse direction
        bndry = F[solid, :][:, OPP]
        # Moving ground: add the momentum of the wall (standard moving-wall bounce-back)
        if u_wall != 0.0:
            g = F[ground, :][:, OPP]
            g += 6 * weights * rho0 * (cxs * u_wall)
            bndry[ground[solid]] = g

        # 5) Fluid variables and collision (relax toward equilibrium)
        rho = F.sum(2)
        ux = (F * cxs).sum(2) / rho
        uy = (F * cys).sum(2) / rho
        Feq = equilibrium(rho, ux, uy)
        if cs_smag > 0:
            # Smagorinsky LES: raise the local relaxation time where the flow is strongly
            # sheared, so small-scale turbulence is damped instead of blowing up
            dF = F - Feq
            Pxx = (dF * cxs * cxs).sum(2); Pyy = (dF * cys * cys).sum(2)
            Pxy = (dF * cxs * cys).sum(2)
            Q = np.sqrt(2 * (Pxx**2 + Pyy**2 + 2 * Pxy**2))
            tau_eff = 0.5 * (tau + np.sqrt(tau**2 + 18 * cs_smag**2 * Q / rho))
            F -= dF / tau_eff[..., None]
        else:
            F += -(1.0/tau) * (F - Feq)

        F[solid, :] = bndry

        if it % 20 == 0:
            hist_t.append(it); hist_fx.append(fx); hist_fy.append(fy)
        if not np.isfinite(F[1, 1, 0]):
            raise RuntimeError("Simulation went unstable - increase tau or lower U")

    # Coefficients averaged over the last third of the run (after the flow settles)
    hist_fx, hist_fy = np.array(hist_fx), np.array(hist_fy)
    k = len(hist_fx) * 2 // 3
    q = 0.5 * rho0 * U**2 * chord                              # dynamic pressure x chord
    Cd = hist_fx[k:].mean() / q
    Cdown = -hist_fy[k:].mean() / q                            # downforce = negative lift
    print(f"       downforce coeff C_down = {Cdown:.3f}   drag coeff C_d = {Cd:.3f}   "
          f"L/D = {Cdown/Cd:.2f}")

    np.savez_compressed(f"fields{tag}.npz", ux=ux, uy=uy, rho=rho, solid=solid)
    if plot:
        # Vorticity field
        vort = (np.roll(uy, -1, axis=1) - np.roll(uy, 1, axis=1)) \
             - (np.roll(ux, -1, axis=0) - np.roll(ux, 1, axis=0))
        vort[solid] = np.nan
        fig, ax = plt.subplots(2, 1, figsize=(11, 6.5),
                               gridspec_kw={"height_ratios": [2, 1]})
        ax[0].imshow(vort, origin="lower", cmap="bwr", vmin=-0.03, vmax=0.03)
        ax[0].imshow(np.where(solid, 1.0, np.nan), origin="lower", cmap="gray_r",
                     vmin=0, vmax=1.5)
        ax[0].set_title(f"Vorticity: inverted wing, ride height {h} cells, AoA {aoa}°, Re {Re:.0f}")
        ax[0].set_xticks([]); ax[0].set_yticks([])
        t = np.array(hist_t)
        ax[1].plot(t, -hist_fy/q, label="downforce coeff")
        ax[1].plot(t, hist_fx/q, label="drag coeff")
        ax[1].axvline(t[k], color="gray", ls=":", lw=1)
        ax[1].set_xlabel("time step"); ax[1].legend()
        lo = min(np.min(-hist_fy[k:]), np.min(hist_fx[k:])) / q
        hi = max(np.max(-hist_fy[k:]), np.max(hist_fx[k:])) / q
        ax[1].set_ylim(min(0, lo) - 0.2, hi + 0.5)
        fig.tight_layout()
        fig.savefig(f"wing{tag}.png", dpi=130)
        plt.close(fig)
    return Cdown, Cd


def _one(args):
    h, kw = args
    try:
        # each ride height saves its own fields file, so parallel runs don't overwrite each other
        return run(h=h, plot=False, tag=f"_h{h}", **kw)
    except Exception as e:                      # one unstable case shouldn't kill the whole sweep
        print(f"[run] h={h} FAILED: {e}", flush=True)
        return (np.nan, np.nan)


def sweep(heights=(6, 12, 20, 30, 45, 60), workers=None, **kw):
    """Ground-effect curve: downforce vs ride height. The tallest case is close to free air.
    Each ride height is an independent simulation, so they run in parallel processes."""
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_one, [(h, kw) for h in heights]))
    Cdn = [r[0] for r in res]
    Cd = [r[1] for r in res]
    chord = kw.get("chord", 80)
    hc = np.array(heights) / chord
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(hc, Cdn, "o-", label="downforce coeff")
    ax.plot(hc, Cd, "s--", label="drag coeff")
    ax.set_xlabel("ride height / chord  (h/c)"); ax.set_ylabel("coefficient")
    ax.set_title("Ground effect on an inverted wing (LBM)")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig("ground_effect_sweep.png", dpi=130)
    np.savetxt("ground_effect_sweep.csv", np.column_stack([heights, hc, Cdn, Cd]),
               delimiter=",", header="h_cells,h_over_c,C_down,C_d", comments="")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=int, default=12, help="ride height in cells")
    ap.add_argument("--aoa", type=float, default=4.0, help="angle of attack in degrees")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--tau", type=float, default=0.52, help="relaxation time (sets viscosity)")
    ap.add_argument("--ny", type=int, default=280, help="domain height in cells (taller = less blockage)")
    ap.add_argument("--smag", type=float, default=0.0, help="Smagorinsky constant, e.g. 0.12 (0 = off)")
    ap.add_argument("--workers", type=int, default=None, help="parallel processes for --sweep")
    ap.add_argument("--fixed-ground", action="store_true", help="stationary ground (less realistic)")
    ap.add_argument("--sweep", action="store_true", help="run the ride-height sweep")
    a = ap.parse_args()
    if a.sweep:
        sweep(heights=(6, 12, 20, 30, 45, 60, 120), workers=a.workers, aoa=a.aoa, Nt=a.steps,
              tau=a.tau, Ny=a.ny, cs_smag=a.smag, moving_ground=not a.fixed_ground)
    else:
        run(h=a.h, aoa=a.aoa, Nt=a.steps, tau=a.tau, Ny=a.ny, cs_smag=a.smag,
            moving_ground=not a.fixed_ground)
