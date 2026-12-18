# Canonical catch22 C kernel benchmark

Times the upstream
[catch22 C kernel](https://github.com/DynamicsAndNeuralSystems/catch22)
on the same Gaussian inputs and `n` schedule as
`examples/bench_catch22.rs`. Pair the two outputs for an apples-to-apples
kernel-vs-kernel comparison (no Python wrapper in either column).

## Build & run

```sh
# 1. Use the v1.0 reference bundled with the pinned Python release.
mkdir -p .reference
python3 -m pip download --no-deps --no-binary=:all: pycatch22==1.0.2 -d .reference
tar xzf .reference/pycatch22-1.0.2.tar.gz -C .reference

# 2. Build the C library.
cd .reference/pycatch22-1.0.2/src/catch22/C
gcc -O3 -c $(ls *.c | grep -v '^main.c$')
ar rcs libcatch22.a *.o

# 3. Build and run the bench harness against it.
gcc -O3 -I. \
    -o bench_c \
    ../../../../../benchmarks/catch22_c/bench_c.c libcatch22.a -lm
./bench_c
```

The harness uses the same xorshift64 + Box–Muller RNG as the Rust bench,
so the inputs are statistically identical. It runs the full 22-feature
panel (z-score + every kernel main.c invokes) per timed iteration and
reports the median wall-clock per call.

`.reference/` is gitignored — keep the upstream clone there to avoid
mixing it into the gannet source tree.
