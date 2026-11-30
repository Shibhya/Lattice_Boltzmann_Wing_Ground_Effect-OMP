CC      = gcc
CFLAGS  = -O3 -Wall -fopenmp
LDLIBS  = -lm

# Note: no -march=native, because the login node and compute nodes can have different CPUs.

lbm_wing_omp: lbm_wing_omp.c
	$(CC) $(CFLAGS) -o $@ $< $(LDLIBS)

clean:
	rm -f lbm_wing_omp
