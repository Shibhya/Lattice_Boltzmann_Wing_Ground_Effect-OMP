#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --partition=main
#SBATCH --exclusive               # whole node, so timings aren't disturbed by other jobs
#SBATCH --time=00:30:00
#SBATCH --output=scaling_omp.out
#SBATCH -A anakano_429

# OpenMP strong-scaling study: same problem, increasing number of threads.
module purge
module load gcc

export OMP_PROC_BIND=close
export OMP_PLACES=cores

make
mkdir -p results_scaling && cd results_scaling
rm -f scaling.csv

for t in 1 2 4 8 16 32; do
  echo "##### $t threads #####"
  OMP_NUM_THREADS=$t ../lbm_wing_omp --h 12 --nx 1040 --ny 560 --chord 160 \
                     --tau 0.505 --smag 0.12 --steps 1000 --out scal_t$t --summary scaling.csv
done
