/*
 * lbm_wing_omp.c
 * 2D Lattice Boltzmann (D2Q9, BGK + optional Smagorinsky LES) simulation of an inverted
 * race-car wing in ground effect, parallelized with OpenMP.
 *
 * C/OpenMP port of lbm_wing.py (same physics, same boundary conditions, same force method).
 * Based on Philip Mocz's "Create Your Own Lattice Boltzmann Simulation".
 *
 * Data layout: structure-of-arrays, f[i*N + y*Nx + x], i = lattice direction.
 * One time step:
 *   1. stream   (pull scheme, f -> ft)                     -- parallel over rows
 *   2. inlet / outlet / top boundaries on ft
 *   3. force on the wing by momentum exchange (hit links)   -- parallel reduction
 *   4. collide fluid cells, bounce back solid cells (ft -> f) -- parallel over rows
 *
 * Build:  gcc -O3 -fopenmp -o lbm_wing_omp lbm_wing_omp.c -lm
 * Run:    OMP_NUM_THREADS=8 ./lbm_wing_omp --h 12 --aoa 4 --tau 0.505 --smag 0.12
 *         ./lbm_wing_omp --help
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <omp.h>

/* D2Q9 lattice, same ordering as the Python version
 *   8 1 2
 *   7 0 3
 *   6 5 4                                                     */
static const int    CX[9]  = {0, 0, 1, 1, 1, 0, -1, -1, -1};
static const int    CY[9]  = {0, 1, 1, 0, -1, -1, -1, 0, 1};
static const double W[9]   = {4./9, 1./9, 1./36, 1./9, 1./36, 1./9, 1./36, 1./9, 1./36};
static const int    OPP[9] = {0, 5, 6, 7, 8, 1, 2, 3, 4};

typedef struct {
    int Nx, Ny, chord, h, Nt, moving_ground, record_every, snap_every, snap_start;
    double aoa, U, tau, smag, noise;
    char out[256], summary[256];
} Params;

static void usage(void) {
    printf("Usage: lbm_wing_omp [options]\n"
           "  --h N           ride height in cells (default 12)\n"
           "  --aoa DEG       angle of attack, + = nose down (default 4)\n"
           "  --steps N       time steps (default 6000)\n"
           "  --tau T         relaxation time, sets viscosity (default 0.52)\n"
           "  --smag C        Smagorinsky constant, 0 = off (default 0)\n"
           "  --nx N --ny N   grid size (default 520 x 280)\n"
           "  --chord N       wing chord in cells (default 80)\n"
           "  --U u           inflow speed, lattice units (default 0.1)\n"
           "  --noise a       initial noise amplitude (default 0.001)\n"
           "  --fixed-ground  stationary ground instead of moving road\n"
           "  --out PREFIX    output file prefix (default 'wing')\n"
           "  --summary FILE  append a one-line CSV summary to FILE\n"
           "  --snap N        save a vorticity frame every N steps (for animations; 0 = off)\n"
           "  --snap-start N  first step to save frames from (default 0)\n");
}

static void parse(int argc, char **argv, Params *p) {
    *p = (Params){.Nx = 520, .Ny = 280, .chord = 80, .h = 12, .Nt = 6000, .moving_ground = 1,
                  .record_every = 20, .snap_every = 0, .snap_start = 0, .aoa = 4.0, .U = 0.1, .tau = 0.52, .smag = 0.0,
                  .noise = 0.001};
    strcpy(p->out, "wing");
    p->summary[0] = '\0';
    for (int a = 1; a < argc; a++) {
        char *k = argv[a];
        int has = a + 1 < argc;
        if      (!strcmp(k, "--h")      && has) p->h = atoi(argv[++a]);
        else if (!strcmp(k, "--aoa")    && has) p->aoa = atof(argv[++a]);
        else if (!strcmp(k, "--steps")  && has) p->Nt = atoi(argv[++a]);
        else if (!strcmp(k, "--tau")    && has) p->tau = atof(argv[++a]);
        else if (!strcmp(k, "--smag")   && has) p->smag = atof(argv[++a]);
        else if (!strcmp(k, "--nx")     && has) p->Nx = atoi(argv[++a]);
        else if (!strcmp(k, "--ny")     && has) p->Ny = atoi(argv[++a]);
        else if (!strcmp(k, "--chord")  && has) p->chord = atoi(argv[++a]);
        else if (!strcmp(k, "--U")      && has) p->U = atof(argv[++a]);
        else if (!strcmp(k, "--noise")  && has) p->noise = atof(argv[++a]);
        else if (!strcmp(k, "--out")    && has) snprintf(p->out, sizeof p->out, "%s", argv[++a]);
        else if (!strcmp(k, "--summary")&& has) snprintf(p->summary, sizeof p->summary, "%s", argv[++a]);
        else if (!strcmp(k, "--snap")   && has) p->snap_every = atoi(argv[++a]);
        else if (!strcmp(k, "--snap-start") && has) p->snap_start = atoi(argv[++a]);
        else if (!strcmp(k, "--fixed-ground")) p->moving_ground = 0;
        else { usage(); exit(!strcmp(k, "--help") ? 0 : 1); }
    }
    if (p->tau <= 0.5) { fprintf(stderr, "tau must be > 0.5\n"); exit(1); }
}

/* Equilibrium distribution, 2nd order in u (c_s^2 = 1/3) */
static inline void equilibrium(double rho, double ux, double uy, double fe[9]) {
    double usq = 1.5 * (ux * ux + uy * uy);
    for (int i = 0; i < 9; i++) {
        double cu = CX[i] * ux + CY[i] * uy;
        fe[i] = rho * W[i] * (1.0 + 3.0 * cu + 4.5 * cu * cu - usq);
    }
}

/* ---------------- geometry: inverted NACA 4-digit wing -------------------------------- */
/* Fills px, py (2n points) with the wing outline, identical to naca_inverted() in Python */
static void naca_inverted(int chord, double m, double pp, double t, int n, double *px, double *py) {
    double *xu = malloc(n * sizeof *xu), *yu = malloc(n * sizeof *yu);
    double *xl = malloc(n * sizeof *xl), *yl = malloc(n * sizeof *yl);
    for (int k = 0; k < n; k++) {
        double beta = M_PI * k / (n - 1);
        double x = 0.5 * (1 - cos(beta));
        double yt = 5 * t * (0.2969 * sqrt(x) - 0.1260 * x - 0.3516 * x * x
                             + 0.2843 * x * x * x - 0.1036 * x * x * x * x);
        double yc, dyc;
        if (x < pp) { yc = m / (pp * pp) * (2 * pp * x - x * x);
                      dyc = 2 * m / (pp * pp) * (pp - x); }
        else        { yc = m / ((1 - pp) * (1 - pp)) * ((1 - 2 * pp) + 2 * pp * x - x * x);
                      dyc = 2 * m / ((1 - pp) * (1 - pp)) * (pp - x); }
        double th = atan(dyc);
        xu[k] = x - yt * sin(th); yu[k] = yc + yt * cos(th);
        xl[k] = x + yt * sin(th); yl[k] = yc - yt * cos(th);
    }
    for (int k = 0; k < n; k++) { px[k] = xu[k] * chord;         py[k] = -yu[k] * chord; }
    for (int k = 0; k < n; k++) { px[n + k] = xl[n - 1 - k] * chord; py[n + k] = -yl[n - 1 - k] * chord; }
    free(xu); free(yu); free(xl); free(yl);
}

/* Even-odd ray-casting point-in-polygon test (polygon implicitly closed) */
static int inside(const double *px, const double *py, int n, double x, double y) {
    int in = 0;
    for (int i = 0, j = n - 1; i < n; j = i++) {
        if (((py[i] > y) != (py[j] > y)) &&
            (x < (px[j] - px[i]) * (y - py[i]) / (py[j] - py[i]) + px[i]))
            in = !in;
    }
    return in;
}

/* wing[c] = 1 for solid wing cells. aoa > 0 drops the leading edge (more downforce). */
static void wing_mask(const Params *p, uint8_t *wing) {
    const int n = 200, np2 = 2 * n;
    double *xs = malloc(np2 * sizeof *xs), *ys = malloc(np2 * sizeof *ys);
    naca_inverted(p->chord, 0.04, 0.4, 0.12, n, xs, ys);
    double a = p->aoa * M_PI / 180.0, xc = 0.25 * p->chord, ymin = 1e30;
    int x_le = (int)(1.2 * p->chord);
    for (int k = 0; k < np2; k++) {
        double xr = xc + (xs[k] - xc) * cos(a) - ys[k] * sin(a);
        double yr = (xs[k] - xc) * sin(a) + ys[k] * cos(a);
        xs[k] = xr + x_le; ys[k] = yr;
        if (yr < ymin) ymin = yr;
    }
    for (int k = 0; k < np2; k++) ys[k] += (1 + p->h) - ymin;
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < p->Ny; y++)
        for (int x = 0; x < p->Nx; x++)
            wing[y * p->Nx + x] = (uint8_t)inside(xs, ys, np2, x, y);
    free(xs); free(ys);
}

/* Reproducible pseudo-random number in [-sqrt(3), sqrt(3)] (unit variance), independent
 * of the number of threads. */
static inline double hash_noise(uint64_t k) {
    k += 0x9E3779B97F4A7C15ULL;
    k = (k ^ (k >> 30)) * 0xBF58476D1CE4E5B9ULL;
    k = (k ^ (k >> 27)) * 0x94D049BB133111EBULL;
    k ^= k >> 31;
    return ((k >> 11) * (1.0 / 9007199254740992.0) * 2.0 - 1.0) * sqrt(3.0);
}

int main(int argc, char **argv) {
    Params p;
    parse(argc, argv, &p);
    const int Nx = p.Nx, Ny = p.Ny;
    const size_t N = (size_t)Nx * Ny;
    const double rho0 = 1.0, U = p.U, tau = p.tau, smag = p.smag;
    const double nu = (tau - 0.5) / 3.0, Re = U * p.chord / nu;
    const double u_wall = p.moving_ground ? U : 0.0;
    const int nthreads = omp_get_max_threads();

    printf("[run] h=%d aoa=%.1f  Re=%.0f  nu=%.4f  grid=%dx%d  steps=%d  threads=%d  smag=%.3f\n",
           p.h, p.aoa, Re, nu, Nx, Ny, p.Nt, nthreads, smag);

    /* --- allocate (first touch in parallel, so pages land near the threads that use them) */
    double *f  = malloc(9 * N * sizeof *f);
    double *ft = malloc(9 * N * sizeof *ft);
    uint8_t *wing = malloc(N), *ground = malloc(N), *solid = malloc(N);
    if (!f || !ft || !wing || !ground || !solid) { fprintf(stderr, "out of memory\n"); return 1; }

    wing_mask(&p, wing);
    for (size_t c = 0; c < N; c++) {
        ground[c] = (c < (size_t)Nx);          /* row y = 0 is the road */
        solid[c] = wing[c] | ground[c];
    }

    /* --- hit links for the force: wing cell c, direction i, particle came from a fluid cell */
    size_t nhit = 0, cap = 1024;
    int *hit_c = malloc(cap * sizeof *hit_c), *hit_i = malloc(cap * sizeof *hit_i);
    for (int y = 0; y < Ny; y++)
        for (int x = 0; x < Nx; x++) {
            int c = y * Nx + x;
            if (!wing[c]) continue;
            for (int i = 1; i < 9; i++) {
                int xs = (x - CX[i] + Nx) % Nx, ys = (y - CY[i] + Ny) % Ny;
                if (!solid[ys * Nx + xs]) {
                    if (nhit == cap) { cap *= 2; hit_c = realloc(hit_c, cap * sizeof *hit_c);
                                       hit_i = realloc(hit_i, cap * sizeof *hit_i); }
                    hit_c[nhit] = c; hit_i[nhit] = i; nhit++;
                }
            }
        }

    /* --- initial condition: uniform flow + small reproducible noise */
    double fin[9];
    equilibrium(rho0, U, 0.0, fin);
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < Ny; y++)
        for (int x = 0; x < Nx; x++) {
            size_t c = (size_t)y * Nx + x;
            for (int i = 0; i < 9; i++) {
                f[i * N + c] = fin[i] * (1.0 + p.noise * hash_noise(i * N + c));
                ft[i * N + c] = 0.0;
            }
        }

    /* --- force history */
    int nrec_max = p.Nt / p.record_every + 1, nrec = 0;
    double *hfx = malloc(nrec_max * sizeof *hfx), *hfy = malloc(nrec_max * sizeof *hfy);
    int *hstep = malloc(nrec_max * sizeof *hstep);

    /* --- optional vorticity frames for animations. File layout:
     *     int32 Nx, int32 Ny, then per frame: int32 step, float32 vort[N]                    */
    FILE *fsnap = NULL;
    double *sux = NULL, *suy = NULL;
    float *svort = NULL;
    int nsnap = 0;
    if (p.snap_every > 0) {
        char sn[300];
        snprintf(sn, sizeof sn, "%s_vort.bin", p.out);
        fsnap = fopen(sn, "wb");
        sux = malloc(N * sizeof *sux); suy = malloc(N * sizeof *suy); svort = malloc(N * sizeof *svort);
        if (!fsnap || !sux || !suy || !svort) { fprintf(stderr, "cannot set up snapshots\n"); return 1; }
        int32_t dims[2] = {Nx, Ny};
        fwrite(dims, sizeof(int32_t), 2, fsnap);
    }

    double t0 = omp_get_wtime();
    for (int it = 0; it < p.Nt; it++) {

        /* 1) Stream (pull): ft(x) = f(x - c_i), periodic wrap like np.roll */
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < Ny; y++)
            for (int i = 0; i < 9; i++) {
                int ys = y - CY[i]; if (ys < 0) ys += Ny; else if (ys >= Ny) ys -= Ny;
                const double *src = f + i * N + (size_t)ys * Nx;
                double *dst = ft + i * N + (size_t)y * Nx;
                const int cx = CX[i];
                if (cx == 0)      { memcpy(dst, src, Nx * sizeof *dst); }
                else if (cx == 1) { dst[0] = src[Nx - 1]; memcpy(dst + 1, src, (Nx - 1) * sizeof *dst); }
                else              { memcpy(dst, src + 1, (Nx - 1) * sizeof *dst); dst[Nx - 1] = src[0]; }
            }

        /* 2) Open boundaries: inflow (left), zero-gradient outflow (right), free stream (top) */
        for (int y = 0; y < Ny; y++)
            for (int i = 0; i < 9; i++) ft[i * N + (size_t)y * Nx] = fin[i];
        for (int y = 0; y < Ny; y++)
            for (int i = 0; i < 9; i++)
                ft[i * N + (size_t)y * Nx + Nx - 1] = ft[i * N + (size_t)y * Nx + Nx - 2];
        for (int x = 0; x < Nx; x++)
            for (int i = 0; i < 9; i++) ft[i * N + (size_t)(Ny - 1) * Nx + x] = fin[i];

        /* 3) Force on the wing: each hitting particle transfers 2 * f_i * c_i */
        if (it % p.record_every == 0) {
            double fx = 0.0, fy = 0.0;
            #pragma omp parallel for reduction(+:fx,fy) schedule(static)
            for (size_t k = 0; k < nhit; k++) {
                double v = 2.0 * ft[hit_i[k] * N + hit_c[k]];
                fx += v * CX[hit_i[k]];
                fy += v * CY[hit_i[k]];
            }
            hstep[nrec] = it; hfx[nrec] = fx; hfy[nrec] = fy; nrec++;
        }

        /* Optional animation frame: vorticity from the post-streaming state */
        if (fsnap && it >= p.snap_start && (it - p.snap_start) % p.snap_every == 0) {
            #pragma omp parallel for schedule(static)
            for (size_t c = 0; c < N; c++) {
                double rho = 0, mx = 0, my = 0;
                for (int i = 0; i < 9; i++) { double v = ft[i * N + c]; rho += v; mx += v * CX[i]; my += v * CY[i]; }
                sux[c] = mx / rho; suy[c] = my / rho;
            }
            #pragma omp parallel for schedule(static)
            for (int y = 0; y < Ny; y++) {
                int yp = (y + 1) % Ny, ym = (y - 1 + Ny) % Ny;
                for (int x = 0; x < Nx; x++) {
                    int xp = (x + 1) % Nx, xm = (x - 1 + Nx) % Nx;
                    size_t c = (size_t)y * Nx + x;
                    svort[c] = solid[c] ? NAN :
                        (float)((suy[(size_t)y * Nx + xp] - suy[(size_t)y * Nx + xm])
                              - (sux[(size_t)yp * Nx + x] - sux[(size_t)ym * Nx + x]));
                }
            }
            int32_t st = it;
            fwrite(&st, sizeof st, 1, fsnap);
            fwrite(svort, sizeof(float), N, fsnap);
            nsnap++;
        }

        /* 4) Collide fluid cells, bounce back solid cells (ft -> f) */
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < Ny; y++)
            for (int x = 0; x < Nx; x++) {
                size_t c = (size_t)y * Nx + x;
                double fl[9];
                for (int i = 0; i < 9; i++) fl[i] = ft[i * N + c];

                if (solid[c]) {
                    for (int i = 0; i < 9; i++) f[i * N + c] = fl[OPP[i]];
                    if (ground[c] && u_wall != 0.0)           /* moving-wall bounce-back */
                        for (int i = 0; i < 9; i++) f[i * N + c] += 6.0 * W[i] * rho0 * CX[i] * u_wall;
                    continue;
                }

                double rho = 0, mx = 0, my = 0;
                for (int i = 0; i < 9; i++) { rho += fl[i]; mx += fl[i] * CX[i]; my += fl[i] * CY[i]; }
                double ux = mx / rho, uy = my / rho, fe[9];
                equilibrium(rho, ux, uy, fe);

                if (smag > 0.0) {
                    /* Smagorinsky LES: larger local tau where the flow is strongly sheared */
                    double pxx = 0, pyy = 0, pxy = 0;
                    for (int i = 0; i < 9; i++) {
                        double d = fl[i] - fe[i];
                        pxx += d * CX[i] * CX[i]; pyy += d * CY[i] * CY[i]; pxy += d * CX[i] * CY[i];
                    }
                    double Q = sqrt(2.0 * (pxx * pxx + pyy * pyy + 2.0 * pxy * pxy));
                    double te = 0.5 * (tau + sqrt(tau * tau + 18.0 * smag * smag * Q / rho));
                    for (int i = 0; i < 9; i++) f[i * N + c] = fl[i] - (fl[i] - fe[i]) / te;
                } else {
                    for (int i = 0; i < 9; i++) f[i * N + c] = fl[i] - (fl[i] - fe[i]) / tau;
                }
            }

        if (!isfinite(f[N + Nx + 1]) || !isfinite(f[(size_t)(Ny / 2) * Nx + Nx / 2])) {
            fprintf(stderr, "[run] h=%d FAILED: unstable at step %d - increase tau or lower U\n",
                    p.h, it);
            return 2;
        }
    }
    double elapsed = omp_get_wtime() - t0;
    if (fsnap) {
        fclose(fsnap); free(sux); free(suy); free(svort);
        printf("       saved %d vorticity frames to %s_vort.bin\n", nsnap, p.out);
    }
    double mlups = (double)N * p.Nt / elapsed / 1e6;

    /* --- coefficients averaged over the last third of the run */
    int k0 = nrec * 2 / 3;
    double q = 0.5 * rho0 * U * U * p.chord, sfx = 0, sfy = 0, sfy2 = 0;
    for (int k = k0; k < nrec; k++) { sfx += hfx[k]; sfy += hfy[k]; sfy2 += hfy[k] * hfy[k]; }
    int nk = nrec - k0;
    double Cd = sfx / nk / q, Cdown = -sfy / nk / q;
    double Cdown_std = sqrt(fmax(sfy2 / nk - (sfy / nk) * (sfy / nk), 0.0)) / q;

    printf("       downforce coeff C_down = %.3f (+/- %.3f oscillation)   drag coeff C_d = %.3f   L/D = %.2f\n",
           Cdown, Cdown_std, Cd, Cdown / Cd);
    printf("       time %.2f s   performance %.1f MLUPS\n", elapsed, mlups);

    /* --- outputs ------------------------------------------------------------------------ */
    char fn[300];
    snprintf(fn, sizeof fn, "%s_forces.csv", p.out);
    FILE *fp = fopen(fn, "w");
    if (fp) {
        fprintf(fp, "step,C_d,C_down\n");
        for (int k = 0; k < nrec; k++) fprintf(fp, "%d,%.8f,%.8f\n", hstep[k], hfx[k] / q, -hfy[k] / q);
        fclose(fp);
    }

    /* Fields from the last post-streaming state (same as the Python version). Binary layout:
     * int32 Nx, int32 Ny, float64 ux[N], float64 uy[N], uint8 solid[N]                       */
    snprintf(fn, sizeof fn, "%s_fields.bin", p.out);
    fp = fopen(fn, "wb");
    if (fp) {
        double *ux = malloc(N * sizeof *ux), *uy = malloc(N * sizeof *uy);
        #pragma omp parallel for schedule(static)
        for (size_t c = 0; c < N; c++) {
            double rho = 0, mx = 0, my = 0;
            for (int i = 0; i < 9; i++) { double v = ft[i * N + c]; rho += v; mx += v * CX[i]; my += v * CY[i]; }
            ux[c] = mx / rho; uy[c] = my / rho;
        }
        int32_t dims[2] = {Nx, Ny};
        fwrite(dims, sizeof(int32_t), 2, fp);
        fwrite(ux, sizeof(double), N, fp);
        fwrite(uy, sizeof(double), N, fp);
        fwrite(solid, 1, N, fp);
        fclose(fp);
        free(ux); free(uy);
    }

    if (p.summary[0]) {
        fp = fopen(p.summary, "a");
        if (fp) {
            fseek(fp, 0, SEEK_END);
            if (ftell(fp) == 0)
                fprintf(fp, "h_cells,h_over_c,aoa,Re,smag,C_down,C_down_std,C_d,threads,Nx,Ny,steps,time_s,MLUPS\n");
            fprintf(fp, "%d,%.5f,%.2f,%.1f,%.3f,%.6f,%.6f,%.6f,%d,%d,%d,%d,%.3f,%.2f\n",
                    p.h, (double)p.h / p.chord, p.aoa, Re, smag, Cdown, Cdown_std, Cd,
                    nthreads, Nx, Ny, p.Nt, elapsed, mlups);
            fclose(fp);
        }
    }

    free(f); free(ft); free(wing); free(ground); free(solid);
    free(hit_c); free(hit_i); free(hfx); free(hfy); free(hstep);
    return 0;
}
