"""
Plots for the C/OpenMP LBM solver output.

  python plot_results.py field  wing          # wing_fields.bin + wing_forces.csv -> wing.png
  python plot_results.py sweep  sweep.csv     # ground-effect curve (with oscillation error bars)
  python plot_results.py scaling scaling.csv  # OpenMP speedup and parallel efficiency
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_fields(prefix):
    raw = open(f"{prefix}_fields.bin", "rb").read()
    nx, ny = np.frombuffer(raw[:8], np.int32)
    n = int(nx) * int(ny)
    ux = np.frombuffer(raw[8:8 + 8*n]).reshape(ny, nx)
    uy = np.frombuffer(raw[8 + 8*n:8 + 16*n]).reshape(ny, nx)
    solid = np.frombuffer(raw[8 + 16*n:8 + 17*n], np.uint8).reshape(ny, nx).astype(bool)
    return ux, uy, solid


def plot_field(prefix):
    ux, uy, solid = read_fields(prefix)
    vort = (np.roll(uy, -1, axis=1) - np.roll(uy, 1, axis=1)) \
         - (np.roll(ux, -1, axis=0) - np.roll(ux, 1, axis=0))
    vort[solid] = np.nan
    f = np.loadtxt(f"{prefix}_forces.csv", delimiter=",", skiprows=1)
    fig, ax = plt.subplots(2, 1, figsize=(11, 7), gridspec_kw={"height_ratios": [2, 1]})
    ax[0].imshow(vort, origin="lower", cmap="bwr", vmin=-0.03, vmax=0.03)
    ax[0].imshow(np.where(solid, 1.0, np.nan), origin="lower", cmap="gray_r", vmin=0, vmax=1.5)
    ax[0].set_title(f"Vorticity ({prefix})"); ax[0].set_xticks([]); ax[0].set_yticks([])
    k = len(f) * 2 // 3
    ax[1].plot(f[:, 0], f[:, 2], label="downforce coeff")
    ax[1].plot(f[:, 0], f[:, 1], label="drag coeff")
    ax[1].axvline(f[k, 0], color="gray", ls=":", lw=1)
    lo, hi = f[k:, 1:].min(), f[k:, 1:].max()
    ax[1].set_ylim(min(0, lo) - 0.2, hi + 0.5)
    ax[1].set_xlabel("time step"); ax[1].legend()
    fig.tight_layout(); fig.savefig(f"{prefix}.png", dpi=130)
    print(f"wrote {prefix}.png")


def plot_sweep(csv):
    d = np.genfromtxt(csv, delimiter=",", names=True)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for re in np.unique(d["Re"]):
        s = d[d["Re"] == re]
        s = s[np.argsort(s["h_over_c"])]
        ax.errorbar(s["h_over_c"], s["C_down"], yerr=s["C_down_std"], marker="o", capsize=3,
                    label=f"downforce, Re {re:.0f}")
        ax.plot(s["h_over_c"], s["C_d"], "s--", ms=4, label=f"drag, Re {re:.0f}")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("ride height / chord  (h/c)"); ax.set_ylabel("coefficient")
    ax.set_title("Ground effect on an inverted wing (LBM, C/OpenMP)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    out = csv.rsplit(".", 1)[0] + ".png"
    fig.tight_layout(); fig.savefig(out, dpi=130)
    print(f"wrote {out}")


def plot_scaling(csv):
    d = np.genfromtxt(csv, delimiter=",", names=True)
    d = d[np.argsort(d["threads"])]
    p, t = d["threads"], d["time_s"]
    speedup = t[0] / t * p[0]
    eff = speedup / p
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(p, speedup, "o-", label="measured")
    ax[0].plot(p, p, "k--", lw=1, label="ideal")
    ax[0].set_xlabel("OpenMP threads"); ax[0].set_ylabel("speedup"); ax[0].legend()
    ax[0].set_xscale("log", base=2); ax[0].set_yscale("log", base=2)
    ax[1].plot(p, eff, "o-")
    ax[1].set_xlabel("OpenMP threads"); ax[1].set_ylabel("parallel efficiency")
    ax[1].set_xscale("log", base=2); ax[1].set_ylim(0, 1.1)
    for a in ax: a.grid(alpha=0.3)
    fig.suptitle(f"Strong scaling, {int(d['Nx'][0])}x{int(d['Ny'][0])} grid")
    out = csv.rsplit(".", 1)[0] + ".png"
    fig.tight_layout(); fig.savefig(out, dpi=130)
    for pi, ti, si, ei, mi in zip(p, t, speedup, eff, d["MLUPS"]):
        print(f"threads {int(pi):3d}  time {ti:8.2f} s  speedup {si:6.2f}  efficiency {ei:5.2f}  {mi:7.1f} MLUPS")
    print(f"wrote {out}")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("field", "sweep", "scaling"):
        print(__doc__); sys.exit(1)
    {"field": plot_field, "sweep": plot_sweep, "scaling": plot_scaling}[sys.argv[1]](sys.argv[2])
