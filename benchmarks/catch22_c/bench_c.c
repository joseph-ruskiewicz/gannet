/* bench_c.c — non-interactive timing harness for the canonical
 * catch22 C library. Mirrors examples/bench_catch22.rs on the Rust
 * side: same n schedule, same xorshift64 + Box-Muller normals, same
 * "median ms per full 22-feature panel" metric.
 *
 * Build alongside libcatch22.a in this directory:
 *   gcc -O3 bench_c.c libcatch22.a -lm -o bench_c
 * Run:
 *   ./bench_c
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <stdint.h>
#include "catch22.h"

/* xorshift64 + Box-Muller — matches examples/bench_catch22.rs RNG so
 * inputs are statistically identical to the Rust bench. */
static uint64_t rng_state;
static uint64_t next_u64(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return rng_state;
}
static double next_normal(void) {
    double u1 = (double)next_u64() / (double)UINT64_MAX;
    if (u1 < 1e-300) u1 = 1e-300;
    double u2 = (double)next_u64() / (double)UINT64_MAX;
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

/* v1.0 panel including normalization and default masking. */
static void run_panel(const double *raw, int n) {
    double out[22];
    if (catch22_compute(raw, n, 0, 1, out, NULL) != CATCH22_OK) abort();
    volatile double sink = out[0];
    (void)sink;
}

static int dcmp(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median_ms(const int iters, const double *raw, int n) {
    double *samples = malloc(iters * sizeof *samples);
    /* Warm-up so first-iteration costs (page faults, BSS touches) don't
     * skew the median — matches what the Rust bench does. */
    run_panel(raw, n);
    for (int i = 0; i < iters; ++i) {
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        run_panel(raw, n);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double secs = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
        samples[i] = secs * 1000.0;
    }
    qsort(samples, iters, sizeof *samples, dcmp);
    double med = samples[iters / 2];
    free(samples);
    return med;
}

int main(void) {
    static const struct { int n, iters; } sched[] = {
        {200,    200},
        {1000,    50},
        {5000,    20},
        {20000,   10},
        {50000,    5},
        {100000,   3},
    };
    const int nsched = sizeof sched / sizeof sched[0];

    rng_state = 0xCAFEBABEull;
    /* one large buffer reused across n's */
    int max_n = 0;
    for (int i = 0; i < nsched; ++i) if (sched[i].n > max_n) max_n = sched[i].n;
    double *raw  = malloc(max_n * sizeof *raw);

    printf("\ncanonical catch22 C kernel, full 22-feature panel\n\n");
    printf("%8s  %10s\n", "n", "ms/call");
    printf("------------------------\n");
    for (int i = 0; i < nsched; ++i) {
        int n = sched[i].n;
        rng_state = 0xCAFEBABEull;
        for (int j = 0; j < n; ++j) raw[j] = next_normal();
        double med = median_ms(sched[i].iters, raw, n);
        printf("%8d  %10.3f\n", n, med);
        fflush(stdout);
    }
    free(raw);
    return 0;
}
