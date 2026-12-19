# Performance & tuning

## The one idea: residency

Most GPU approaches offload only the linear solve. The matrix is rebuilt on the CPU and copied to the GPU every
iteration, so assembly, momentum and turbulence stay on one CPU core.

| | where the work runs |
|---|---|
| OpenFOAM + AMGX / PETSc | assembly on CPU, linear solve on GPU, **matrix copied every iteration** |
| SPUMA | GPU fork on unified memory — full residency, no per-iteration copy |
| **brae** | **mesh, fields and every solve stay on the device from first iteration to last** |

## The fast path (on by default)

Two optimisations, both **accuracy-preserving** and **on by default**. Opt out by setting either to `0`.

| flag (default on) | what it does | accuracy |
|---|---|---|
| `BRAE_PCG_DEVICE` | keeps the pressure PCG's Krylov loop resident on the GPU (removes a per-iteration CPU sync) | bit-identical to the host path at iteration 1; same converged state |
| `BRAE_AMG_FP32` | runs the bandwidth-bound multigrid preconditioner in FP32 (half the bytes); the outer solve stays FP64 | bit-identical (mixed precision is confined to the preconditioner) |

Other tuning knobs (advanced; sensible defaults):

| flag | effect |
|---|---|
| `BRAE_AMG_GS=1` | multicolor Gauss-Seidel smoother (vs the default Jacobi), fewer cycles on some anisotropic meshes |
| `BRAE_AMG_TSGS=1` | two-stage Gauss-Seidel (parallel polynomial) smoother, coloring-free |
| `BRAE_AMG_SA=1` | smoothed-aggregation multigrid (vs default pairwise), stronger on cyclic / graded meshes |
| `BRAE_GS_DEVICE=1` | device-resident k/ε Gauss-Seidel scalar solve |

## One GH200, four solvers

Measured 2026-11-18 with brae `main` at df3cd8cb, on one NVIDIA GH200 superchip (96 GiB HBM3 GPU, 72 Grace cores).

| | |
|---|---|
| **brae** | the GPU, with the shell pinned to the same superchip's Grace cores; defaults, and pimpleFoam with `BRAE_GS_HOST_SMOOTHER=0` (the GPU sweeps; opt-in on `main` then, the default on these meshes since, see below) |
| **OpenFOAM** | v2412, 72 MPI ranks on the 72 Grace cores, scotch decomposition, the case's own linear solvers |
| **cases** | stock v2412 tutorials, scaled by multiplying every block's cell counts in `blockMeshDict` by one factor |
| **both codes** | function objects removed, `residualControl` removed, no writes, fixed `deltaT` (the tutorial's, divided by the scale factor, so the Courant number stays the tutorial's), interFoam's mesh refinement off (`staticFvMesh`) |
| **timed** | the median gap between successive step lines, over steps 11 to 60 (steady) or 11 to 40 (transient). Start-up, mesh reading and the first steps fall outside it, the same way for both codes |
| **largest mesh** | brae only, grown until the GPU's memory is about 95 % full; memory is nvidia-smi's peak during the run |

![Seconds per step against mesh size for the four solvers](images/one-gh200-seconds-per-step.png)

- **pimpleFoam** sweeps its U, k and epsilon Gauss-Seidel solves on the GPU, level by level, in OpenFOAM's cell
  order. It was measured on df3cd8cb with `BRAE_GS_HOST_SMOOTHER=0`, then opt-in. It is now the default on a mesh
  of at least 138 cells a level of the sweep's schedule (400 where a level is too wide for one block and the sweep
  launches level by level), which every size here is: TJunction has 541 at 0.25 M cells. A re-timing gave 0.148 s
  at 4.1 M cells and 0.466 s at 19.8 M. Below about 2 M cells OpenFOAM is still ahead (1.8× at 0.25 M, 1.2× at
  1 M).
- `BRAE_GS_HOST_SMOOTHER=1` (the default on df3cd8cb) runs the same sweeps on one CPU thread: 4.48 s a step at
  19.8 M cells, 2.5× slower than OpenFOAM. After 40 steps at 4 M cells it wrote the same U, p, k, epsilon, nut and
  phi, byte for byte, as the GPU sweeps. By default the CPU sweep stays where the GPU one measured slower, on a
  mesh of fewer cells a level (TJunction's tutorial mesh has 34 and was 1.5× slower on the GPU), and on a matrix
  with a cyclic or cyclicAMI pair, which it carries as OpenFOAM's sweep does.
- **rhoSimpleFoam** is the aerofoil, a 2-D mesh one cell thick. On the transonic squareBend, OpenFOAM with 72 ranks
  went to negative temperature within five iterations at every scaled size tried except ×3, where the two codes
  were level (0.272 s and 0.273 s at 3.0 M cells).

## Benchmarks

| | |
|---|---|
| **measured** | total wall for 100 SIMPLE iterations, scaled-pitzDaily |
| **hardware** | one NVIDIA GB10 — 20 Grace cores + one Blackwell GPU, unified LPDDR5x, **no HBM** |
| **excluded, both sides** | one-time prep: `decomposePar` for OpenFOAM, `brae -partition` for brae (caches mesh + AMG, see [Run it](../README.md#run-it)) |

| cells | **brae** (Blackwell GPU) | OpenFOAM (20 Grace cores) | OpenFOAM+AMGX (same GPU) | OpenFOAM+PETSc-GPU (same GPU) | SPUMA (same GPU) |
|---|---:|---:|---:|---:|---:|
| 990k | 21.6 s | 15.9 s | 80.0 s | 89.3 s | 92.4 s |
| 4.89M | 107.7 s | 107.0 s | 572.5 s | 601.6 s | 623.2 s |
| 10.28M | 232.5 s | 228.8 s | 1174.2 s | 1253.0 s | 1056.3 s |
| 14.97M | 339.6 s | 354.4 s | 1696.4 s | 1790.3 s | 1359.3 s |
| 35.6M | 877.1 s | 990.4 s | 4111.0 s | - | —¹ |

SPUMA is the [CINECA / EU-exaFOAM OpenFOAM-GPU port](https://gitlab-hpc.cineca.it/exafoam/spuma) (a full GPU fork
of OpenFOAM on unified memory), the closest full-residency peer to brae. ¹ SPUMA diverged to NaN on the extreme
35.6M scaled mesh at stock solver settings.

**Reading it:**

- **~4-5× faster than every other GPU approach** on the *same* GPU, OpenFOAM's own AMGX/PETSc offloads **and** the
  SPUMA port, at every size, the residency payoff.
- **SPUMA is a full-residency port, not an offload** (a GPU fork of OpenFOAM on unified memory): at ≤5M it is
  roughly tied with AMGX/PETSc, but from ~10M up it *overtakes* them (1056 s vs 1174/1253 at 10.28M) because, like
  brae, it avoids the offloads' per-iteration matrix rebuild-and-copy. It still stays ~4-4.5× behind brae, and its
  GPU sits only ~7-8% utilized at these sizes (its design point is tens of millions of cells per GPU).
- **Parity-to-ahead of a 20-core Grace CPU node**, and the lead grows with mesh size (0.74× at 990k → 1.13× at
  35.6M). Small meshes under-utilize the GPU; large meshes saturate it.

## Why GB10 is a conservative baseline

| | |
|---|---|
| GB10 has **no HBM** | its GPU shares the same ~273 GB/s unified memory as the 20 Grace cores |
| so the GPU **cannot** structurally out-run the CPU there | for a bandwidth-bound solver, parity *is* the ceiling |
| brae clears it at scale anyway | on the most bandwidth-constrained hardware a GPU port can run on |
| on HBM the usable bandwidth is ~10× higher | H100 ~3.3 TB/s, GH200 ~4 TB/s — measured below |

## GH200: the same code on HBM

Same source, **rhoSimpleFoam**, 100 fixed SIMPLE iterations, solver wall only, one GH200 against all 64 Grace cores:

| case | cells | brae | OpenFOAM 64c | SPUMA | vs OF | vs SPUMA |
|---|---:|---:|---:|---:|---:|---:|
| aerofoilNACA0012 | 10,000,000 | 108.2 s | 916.7 s | — | **8.47×** | — |
| aerofoilNACA0012 | 1,024,000 | 11.1 s | 44.5 s | 1495.2 s | 4.00× | **135×** |
| squareBendLiq | 896,000 | 6.8 s | 8.4 s | 92.2 s | 1.24× | **13.6×** |
| squareBend | 112,000 | 1.6 s | 1.8 s | — | 1.14× | — |
| squareBendLiq | 112,000 | 1.7 s | 1.6 s | 22.0 s | 0.92× | **12.9×** |

SPUMA is the [CINECA / EU-exaFOAM OpenFOAM-GPU port](https://gitlab-hpc.cineca.it/exafoam/spuma), the closest
full-residency peer. Two rows are blank because SPUMA was not run at that mesh size, not because it failed.

![rhoSimpleFoam throughput against mesh size, one GH200 versus 64 Grace cores, log-log](../bench/results/rhoSimpleFoam/brae_benchmark_scaling.png)

| | |
|---|---|
| **8.47×** at 10M cells | inside the 8-12× predicted above from the bandwidth ratio alone |
| brae plateaus at **9.2 M cell-iterations/s** | from ~1M cells up |
| **OpenFOAM turns down** past 1M (2.3 -> 1.1) | the widening gap is OpenFOAM losing throughput, not brae gaining it |
| `0.92x` row kept on purpose | below ~10^5 cells a GH200 is not the right tool |
| sm_121 and sm_90 print every digit identical | squareBend, 10 iterations |

### All six tutorials, five codes

![Wall time for 100 SIMPLE iterations across the six rhoSimpleFoam tutorials: brae, brae warm, OpenFOAM on 64 cores, AMGX, PETSc and SPUMA, log scale](../bench/results/rhoSimpleFoam/brae_benchmark_arms.png)

| | |
|---|---|
| brae and brae-warm | left of everything, at every size |
| OpenFOAM 64c | the only CPU arm, and the only one close |
| AMGX / PETSc | the offloads — clustered 400-1600 s, the per-iteration matrix rebuild |
| SPUMA | full residency like brae, but 10-100x behind it here |
| timing asymmetry | **brae's wall includes its start-up; OpenFOAM's excludes `decomposePar`** |

Per-case tables: [rhoSimpleFoam on a GH200](../bench/results/rhoSimpleFoam/rhoSimpleFoam_gh200.md).

## Mesh renumbering

`BRAE_RENUMBER=cm` solves the case in OpenFOAM's CuthillMcKee cell order. `BRAE_RENUMBER=rcm` uses its reverse.
`BRAE_RENUMBER=none`, the default, keeps the case's order. Any other value is refused by name.

- The mesh is put in the order `renumberMesh -overwrite` would write: the same algorithm and the same ties.
  This happens after the polyMesh is read and before anything is built from it.
- The case on disk is not changed. Every field is mapped in on read and mapped back on write. A restart, a
  function object's file and a later OpenFOAM run all see the case's own numbering.
- Supported: simpleFoam and pimpleFoam on one GPU, static meshes.
- Refused by name: moving meshes, cyclicAMI, cyclicACMI, processor patches and the other solvers.

What it buys is the Gauss-Seidel sweep: memory locality when the sweep runs on a host thread, and fewer
level-schedule steps when it runs on the device. The other kernels take the same time in either order. GPU memory
does not change. Measured on one GH200 (Arrhenius jobs 6918926 and 6919622):

| case | case order | CuthillMcKee | renumbering at start-up |
|---|---|---|---|
| pimpleFoam, 1M cells, 2-D, host sweep | 255 ms/step | 116 ms/step (2.2x) | 8 s |
| pimpleFoam, 19.8M cells, 3-D, host sweep | 4,458 ms/step | 1,915 ms/step (2.3x) | 18 s |
| pimpleFoam, 19.8M cells, device sweep | 461 ms/step | no change: the case's order already has the fewest levels | |
| simpleFoam, 12k to 1.9M cells | | 0.96x to 1.10x | |

Why it is not the default:

- A different order gives a different Gauss-Seidel sweep, DILU factorisation and pressure agglomeration. The
  answer moves by what the solvers leave unconverged, as OpenFOAM's own run of a renumbered case does. On pitzDaily
  the run differs from the case-order run by 3.296232e-8; OpenFOAM's two orders differ by 3.296226e-8
  (`renumber_restart`).
- It does not always help: on motorBike the CuthillMcKee order has more levels than the case's, 266 against 93.

Use `cm` on pimpleFoam cases whose order has many levels. The notice at start-up prints the level count before and
after renumbering. A case decomposed for several GPUs is renumbered once, with OpenFOAM's `renumberMesh`, before
`decomposePar`.

## Accuracy is not traded for speed

| | |
|---|---|
| fast path vs reference path | identical iteration count, **U 0.016% / p 0.11%** (turbulent pitzDaily) |
| FP32 in the preconditioner | bit-identical — mixed precision never touches the outer double-precision solve |
| brae run to run | **byte-identical** — deterministic reductions, gated by `rho_run_to_run_identity` |
| brae vs OpenFOAM, operator level | **1e-10 to 1e-13** — the GPU sums in a different order |
| brae vs OpenFOAM, 100 iterations | sub-1% — the above compounding through the nonlinear iteration |

Why not bit-identical: [getting-started.md](getting-started.md#why-the-results-are-not-bit-identical).
