#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --partition=main
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=lbm_sweep.out
#SBATCH -A anakano_429

# Python with numpy + matplotlib (check names with: module spider python)
module purge
module load gcc python

# One thread per NumPy process, so the 7 sweep processes each get their own core
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

echo '##### Sweep, Re ~1200 (laminar) #####'
mkdir -p results_re1200 && cd results_re1200
python ../lbm_wing.py --sweep --workers 7 --steps 6000 --tau 0.52
cd ..

echo '##### Sweep, Re ~4800 (Smagorinsky LES) #####'
mkdir -p results_re4800 && cd results_re4800
python ../lbm_wing.py --sweep --workers 7 --steps 6000 --tau 0.505 --smag 0.12
cd ..

echo '##### Single run with plots (h=12, AoA=4) #####'
mkdir -p results_single && cd results_single
python ../lbm_wing.py --h 12 --aoa 4 --steps 6000 --tau 0.505 --smag 0.12
cd ..
