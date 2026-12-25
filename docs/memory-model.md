# Memory model and data layout

Why brae lays out its data the way it does, answering the two questions that come up most: *why a device
memory pool instead of pinned memory or `thrust` vectors?* and *why keep OpenFOAM's LDU matrix instead of
converting to CSR for cuSPARSE?*

![Where brae keeps a run's data: the mesh, fields, LDU matrices, the pressure AMG, the Gauss-Seidel schedule and the device pool in GPU memory; the case, the time directories, the pinned mailboxes and the AMG cache on the CPU side](images/memory-layout.png)

## Summary

| concern | brae's choice | why |
|---|---|---|
| per-iteration transfers | none (device-resident) | the actual speedup; no migration tax |
| bulk storage | explicit `cudaMalloc`, pooled | makes "0 copies/iter" measurable; kills allocator churn |
| temporaries | caching pool (size-keyed free list) | per-iteration malloc/free churn -> ~0; predictable timing |
| pinned host memory | 2 scalars only (reduction mailbox) | fast single-value sync; not a data store |
| field layout | structure-of-arrays | coalesced access |
| matrix | LDU + cell-gather (not CSR/cuSPARSE) | atomic-free, reproducible, shared addressing; net faster in-solver |
| rebuild costs | AMG hierarchy cache + CUDA-graph replay | reuse across iterations |

**The theme: the speedup is residency, not any allocator trick.** Everything below does the expensive thing once
and reuses it — a device buffer, the AMG hierarchy, a captured CUDA graph.

## The detail

| choice | what | why, measured |
|---|---|---|
| **Explicit device memory, not managed** | `cudaMalloc` behind `DeviceBuffer<T>`, never `cudaMallocManaged` | every host-device copy is a named call, so "0 copies per iteration" is enforceable. Unified memory would hide exactly the transfers being eliminated |
| **The device pool** | `DevicePool` keeps freed blocks in a size-keyed free list (`src/cuda/device_buffer.cuh`) | the loop churns short-lived temporaries — fluxes, gradients, AMG workspace. After iteration 1, steady-state malloc/free drops to **~0**. A/B with `BRAE_NO_DEVICE_POOL=1` |
| **Pinned memory is not the lever** | exactly **2 pinned scalars** (`device_blas.cu`), a reduction mailbox | pinned speeds up host-device transfers; brae's point is not to do them inside the loop. A mailbox for one number, not a data store |
| **No `thrust::device_vector`** | — | same alloc + sync cost the pool removes, and no stable pointer for CUDA-graph capture |
| **LDU + cell-gather, not CSR** | OpenFOAM's format kept; SpMV is one thread per cell | no atomics, no race, **fixed reproducible accumulation order**. cuSPARSE measured and rejected: ~1.3× faster in isolation, **net ~1.25× slower in-solver** — every call must convert LDU→CSR, doubling traffic on a bandwidth-bound kernel, and would not survive graph capture (`validation/perf/spmv_bench.cu`) |
| **Caches beyond the pool** | AMG hierarchy structure serialized and reloaded warm (simpleFoam writes it by default; `-partition` builds it without solving); V-cycle and PCG body captured as CUDA graphs | same "reuse, don't rebuild" idea — and graph replay needs the stable pointers the pool provides |
| **The tradeoff** | cell-gather over an unstructured mesh gives irregular neighbour access | inherent to unstructured FV; renumbering improves locality but does not remove it. Gather won because every stage shares LDU addressing — measured, not assumed |

## Memory switches

`src/cuda/memx.cuh` holds the memory switches. Every public solver registers the memory profile `single`
(`src/applications/solvers/common/memory_profile_single.cuh`), so the switches below are on by default. None changes a
computed value: each has a gate that compares every written file, byte for byte, with the switch off.

| switches | simpleFoam | pimpleFoam | rhoSimpleFoam | interFoam | rhoCentralFoam |
|---|---|---|---|---|---|
| device pool on shared slabs (`ALLOC_SPLIT`) | on | on | on | on | on |
| idle blocks back to the driver at each step's end (`POOL_TRIM`) | | on | | | on |
| pressure AMG-PCG work space (`AMG_LEAN_SCRATCH`, `PAMG_RESIDUAL`, `PAMG_NO_RESTRICT`) | on | on | on | on | |
| finest AMG rows without their source list (`PRESS_FINE_SRC`) | on | on | on | | |
| PCG graph on the solver's own pressure buffers (`PRESS_FEED`) | on | on | on | | |
| pressure cycle values between solves (`PAMG3_VALUES`) | on | on | on | | |
| pressure PCG vectors between solves (`PAMG3_KRYLOV`) | on | on | on | on | |
| Gauss-Seidel descending walk and residual (`GS_LEAN_LEVELS`, `GS_LEAN_NORM`) | on | on | on | on | on |
| Gauss-Seidel operands between solves (`GS3_RELEASE`) | on | on | on | on | |
| unread persistent buffers (`FIELDS_BND_COMP0`, `FIELDS_CONST_DROP`, `FIELDS_ONES_SHARED`, `MESH_*`, `PERSIST_*`) | on | on | on | | |
| all-zero boundary state arrays as views of one zero block, checked every step (`STORE3_STATE_ZERO`) | on | on | on | | |
| old levels aged by a swap; second old levels and prevIter released after their last reader (`FIELDS_AGE_SWAP`, `FIELDS_STEP_RELEASE`) | | on | | | |
| host heap trimmed at the loop's start and after the first step (`HOST_TRIM`) | on | on | on | on | on |
| turbulence and transport temporaries (`TURB_RELEASE`, `TURB_ASM`) | on | on | on | | |
| momentum temporaries, grad(p), the momentum matrix, grad(U), the pressure matrix after the flux (`MOM_LIFE`, `MOM3_GRADP`, `PSTEP_*`) | on | on | on | | |
| grad(U) made once per momentum assembly and shared by its readers (`GRADU_ONCE`, `MOM_DESHELD`, `MOM_GLU`, `MOM3_LAPEARLY`, `MOM_MEMO`) | on | on | on | | |

- `BRAE_MEMX_PROFILE=off` turns every switch off. Use it to rule the switches out when troubleshooting.
- `BRAE_MEMX_<NAME>=0` turns one switch off. `=1` forces one; a forced switch on a case it does not cover is refused by
  name.
- A switch decides whether it covers the case before it changes anything. Where it does not (`MOM3_GRADP` on a cyclic or
  AMI mesh, for example) it stays off and says so.
- `BRAE_MEMX_VERBOSE=1` prints every switch a run takes.
- `GRADU_ONCE`: the stress term forms grad(U) once per momentum assembly. DEShybrid's factor, limitedLinearV's limiter,
  Maxwell's term and the predictor's linearUpwind and non-orthogonal gradients then read that tensor wherever they would form
  the same bits themselves. That means the same scheme, limiter and patch values. A site whose form differs makes its own:
  a linearUpwind gradient with another limiter, or a site that re-derives patch values the stress term takes as stored.
  The non-orthogonal correction takes the tensor only where another reader already holds it through the matrix. On its own
  it makes its gradient after the matrix, as before.
  The switch stays off on a mesh with both a cyclic and a cyclicAMI, and on a leastSquares grad(U).
  `BRAE_GRADU_ONCE_CHECK=1` makes every site that takes the tensor form its own as well, and stops the run on one
  differing bit.
- `PAMG3_*`, `GS3_RELEASE` and `PSTEP_PMATREL` hand buffers that a captured graph names back to the pool between
  solves. The next solve takes each one back at its old address when that block is still free. If it is not, the nodes
  that name it are rewritten to the new address in place (`src/cuda/graph_relocate.cuh`), so the graph is not captured
  again. A graph lists those nodes at its first move, and a later rewrite touches only them.
- A rewrite costs about 0.7 us for each node it changes. With the defaults, the measured cases rewrite a graph rarely. With
  `PSTEP_PMATREL` turned off alone, pimpleFoam at 20M cells rewrote two Gauss-Seidel operands at every solve, at 6 ms a
  step. `BRAE_POOL_STATS=1` shows such rewrites.
  `BRAE_GRAPH_RELOCATE=0` captures the graph again instead. `BRAE_POOL_STATS=1` prints one `[graph]` line for each
  rewrite.
