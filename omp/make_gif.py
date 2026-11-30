"""
Turn the vorticity frames saved by `lbm_wing_omp --snap N` into an animated GIF.

  python make_gif.py PREFIX [--fps 20] [--width 8] [--dpi 90] [--every 1] [--crop-top 0.6]

Reads PREFIX_vort.bin (frames) and PREFIX_forces.csv (downforce history, optional)
and writes PREFIX.gif. Example:

  ../lbm_wing_omp --h 40 --chord 160 --nx 1040 --ny 560 --tau 0.505 --smag 0.12 \
                  --steps 12000 --snap 40 --snap-start 6000 --out anim_h40
  python ../make_gif.py anim_h40
"""
import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--width", type=float, default=8, help="figure width in inches")
    ap.add_argument("--dpi", type=int, default=90)
    ap.add_argument("--every", type=int, default=1, help="use every n-th frame")
    ap.add_argument("--crop-top", type=float, default=0.6,
                    help="fraction of the domain height to show (the top is mostly empty)")
    ap.add_argument("--vmax", type=float, default=0.03, help="vorticity color range")
    a = ap.parse_args()

    fn = f"{a.prefix}_vort.bin"
    nx, ny = np.fromfile(fn, dtype=np.int32, count=2)
    nx, ny = int(nx), int(ny)
    frame_t = np.dtype([("step", np.int32), ("vort", np.float32, (ny, nx))])
    frames = np.memmap(fn, dtype=frame_t, mode="r", offset=8)   # read lazily, frame by frame
    idx = np.arange(0, len(frames), a.every)
    ytop = max(1, int(ny * a.crop_top))
    print(f"{len(frames)} frames of {nx}x{ny}; animating {len(idx)}")

    # Downforce history (optional) for the live readout
    forces = None
    if os.path.exists(f"{a.prefix}_forces.csv"):
        forces = np.loadtxt(f"{a.prefix}_forces.csv", delimiter=",", skiprows=1)

    aspect = ytop / nx
    fig = plt.figure(figsize=(a.width, a.width * aspect + 0.6))
    ax = fig.add_axes([0, 0, 1, (a.width * aspect) / (a.width * aspect + 0.6)])
    ax.set_axis_off()
    cmap = plt.get_cmap("bwr").copy()
    cmap.set_bad("dimgray")                     # solid cells (NaN) drawn in gray
    im = ax.imshow(frames[idx[0]]["vort"][:ytop], origin="lower", cmap=cmap,
                   vmin=-a.vmax, vmax=a.vmax, interpolation="bilinear")
    txt = fig.text(0.01, 0.98, "", va="top", ha="left", fontsize=10, family="monospace")

    def update(k):
        fr = frames[idx[k]]
        im.set_data(fr["vort"][:ytop])
        s = f"step {int(fr['step']):6d}"
        if forces is not None:
            j = np.argmin(np.abs(forces[:, 0] - fr["step"]))
            s += f"   downforce coeff {forces[j, 2]:+.2f}   drag coeff {forces[j, 1]:.2f}"
        txt.set_text(s)
        return im, txt

    anim = FuncAnimation(fig, update, frames=len(idx), blit=False)
    out = f"{a.prefix}.gif"
    anim.save(out, writer=PillowWriter(fps=a.fps), dpi=a.dpi)
    print(f"wrote {out} ({os.path.getsize(out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
