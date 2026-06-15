# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

This repository is a research project for testing and developing optimization algorithms (specifically Particle Swarm Optimization variants) against standard benchmark functions. All code comments and naming are in Chinese.

## Structure

- **哨兵pso.c** — Standalone C implementation of a "Sentinel PSO" algorithm. This is a modified PSO where a subset of particles (`NUM_SCOUTS`) act as scouts that ignore social/cognitive influences and randomly sweep the search space, while the remaining particles follow standard PSO velocity updates. Optimizes the Rastrigin function (2D).

- **测试函数_c/** — C++ (Visual Studio) project containing:
  - `benchmark.h/.cpp` — Implementations of 13 standard test functions (Sphere, Schwefel, Rosenbrock, Rastrigin, Ackley, Griewank, etc.), numbered F1–F13.
  - `Algorithm.h/.cpp` — Algorithm entry point (`alg()`). Initializes a population and evaluates fitness; this is where new optimization algorithms should be added.
  - `global.h` — Shared constants (`NP`, `D`, `MAXFEs`) and data structures (`individual`, `population`). Modify these to change problem dimensionality or population size.
  - `main.cpp` — Runs all 13 benchmark functions sequentially.

- **测试函数_matlab/** — MATLAB equivalents of the same benchmark functions.
  - `benchmark_func.m` — 13 benchmark functions (by Dr. P. N. Suganthan), dispatched by function number.
  - `main.m` — Sets up problem bounds for each function, generates a population, and evaluates fitness.

## Key Parameters (global.h)

| Constant | Default | Meaning |
|----------|---------|---------|
| `NP` | 10 | Population size |
| `D` | 30 | Problem dimensionality |
| `MAXFEs` | 200000 | Maximum function evaluations |

## Building and Running

### Sentinel PSO (standalone C)
```bash
gcc 哨兵pso.c -o sentinel_pso -lm
./sentinel_pso
```

### C++ Benchmark Project
Open `测试函数_c/test_function.sln` in Visual Studio. Build and run from the IDE, or use the MSVC command line:
```bash
cl /EHsc main.cpp Algorithm.cpp benchmark.cpp
test_function.exe
```

### MATLAB
Run `main.m` from the MATLAB command window. Requires `benchmark_func.m` to be on the path.

## Adding a New Algorithm

1. Define your algorithm logic in `Algorithm.cpp` (inside the `alg()` function) or create a new `.cpp`/`.h` pair.
2. The `population` struct holds individuals with `dim[D]` (position) and `fitness` fields — call `benchmark(pop, funNum)` to evaluate.
3. Benchmark function bounds are defined in `LOWBOUND`/`UPBOUND` arrays in `Algorithm.cpp` (indexed by `funNum - 1`).
