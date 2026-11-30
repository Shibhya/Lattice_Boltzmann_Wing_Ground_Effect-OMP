#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --partition=main
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=gif_omp.out
#SBATCH -A anakano_429

# Animation of the flow at Re ~9600, h/c = 0.25 (the ride height with the most downforce).
module purge
module load gcc python

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OMP_PROC_BIND=close
export OMP_PLACES=cores

make
mkdir -p results_gif && cd results_gif

# 12000 steps; save a frame every 40 steps after the start-up transient (150 frames, ~350 MB)
../lbm_wing_omp --h 40 --chord 160 --nx 1040 --ny 560 --tau 0.505 --smag 0.12 \
                --steps 12000 --snap 40 --snap-start 6000 --out anim_re9600_h40

# Build the GIF (NumPy single-threaded, see the OpenBLAS issue on the login node)
export OPENBLAS_NUM_THREADS=1
python ../make_gif.py anim_re9600_h40 --fps 20

# The frame file is large and no longer needed once the GIF exists
[ -f anim_re9600_h40.gif ] && rm -f anim_re9600_h40_vort.bin
