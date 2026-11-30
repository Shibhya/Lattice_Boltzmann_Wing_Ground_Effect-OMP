#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --partition=main
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=sweep_omp.out
#SBATCH -A anakano_429

# Ride-height sweeps with the C/OpenMP solver. Each run uses all cores of the job.
module purge
module load gcc

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OMP_PROC_BIND=close        # keep each thread on its own core
export OMP_PLACES=cores

make
mkdir -p results_omp && cd results_omp

HEIGHTS="4 6 8 12 16 20 30 45 60 120"

echo '##### Re ~4800 (tau 0.505, Smagorinsky), same grid as the Python run #####'
for h in $HEIGHTS; do
  ../lbm_wing_omp --h $h --tau 0.505 --smag 0.12 --steps 6000 \
                  --out re4800_h$h --summary sweep_re4800.csv
done

echo '##### Higher Re: chord 160 on a 2x finer grid, Re ~9600 #####'
# Doubling the resolution makes the boundary layer resolvable at higher Re.
# Heights are doubled too, so h/c matches the runs above.
for h in $HEIGHTS; do
  ../lbm_wing_omp --h $((2*h)) --chord 160 --nx 1040 --ny 560 --tau 0.505 --smag 0.12 \
                  --steps 12000 --out re9600_h$((2*h)) --summary sweep_re9600.csv
done
