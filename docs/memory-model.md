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

## Memory savings

Each saving below is the only code path: there is nothing to set and nothing to turn off. None changes a computed value:
each keeps the same operations in the same order and changes only where a buffer lives and for how long. Measure memory
with `nvidia-smi` or Nsight Systems; `BRAE_POOL_STATS=1` prints the device pool's census by site.

| saving | simpleFoam | pimpleFoam | rhoSimpleFoam | interFoam | rhoCentralFoam |
|---|---|---|---|---|---|
| device blocks of 2 MiB or more carved from shared slabs | yes | yes | yes | yes | yes |
| idle blocks back to the driver at each step's end | | yes | | yes | yes |
| pressure AMG-PCG work space: unread vectors, residual in place, no face restriction, PCG vectors between solves | yes | yes | yes | yes | |
| finest AMG rows without their source list | yes | yes | yes | | |
| PCG graph on the solver's own pressure buffers; cycle values back to the pool between solves | yes | yes | yes | | |
| Gauss-Seidel: descending walk only where swept, residual in the product's vector | yes | yes | yes | yes | yes |
| Gauss-Seidel operands back to the pool between solves | yes | yes | yes | yes | |
| unread persistent buffers: boundary, mesh, constant arrays, uploads shared by content | yes | yes | yes | | |
| all-zero boundary state arrays as views of one zero block, checked every step | yes | yes | yes | | |
| old levels aged by a swap; second old levels and prevIter released after their last reader | | yes | | | |
| host heap trimmed at the loop's start and after the first step | yes | yes | yes | yes | yes |
| turbulence and transport temporaries released at their last read | yes | yes | yes | | |
| momentum temporaries, grad(p), the momentum matrix and the pressure matrix released after their last reader | yes | yes | yes | | |
| grad(U) made once per momentum assembly and shared by its readers | yes | yes | yes | | |

interFoam keeps the finest AMG rows' source list: without it its 20M-cell step took 2.6 ms longer for 0.9 GiB.

- Each saving checks its own case before it changes anything. Where the case is not covered (the held grad(p) on a cyclic
  or AMI mesh, for example) that part runs as before.
- grad(U) once: the stress term forms grad(U) once per momentum assembly. DEShybrid's factor, limitedLinearV's limiter,
  Maxwell's term and the predictor's linearUpwind and non-orthogonal gradients then read that tensor wherever they would
  form the same bits themselves: the same scheme, limiter and patch values. A site whose form differs makes its own: a
  linearUpwind gradient with another limiter, or a site that re-derives patch values the stress term takes as stored.
  The non-orthogonal correction takes the tensor only where another reader already holds it through the matrix. It is not
  shared on a mesh with both a cyclic and a cyclicAMI, nor for a leastSquares grad(U). `BRAE_GRADU_ONCE_CHECK=1` makes
  every site that takes the tensor form its own as well, and stops the run on one differing bit.
- Buffers that a captured graph names go back to the pool between solves. The next solve takes each one back at its old
  address when that block is still free. If it is not, the nodes that name it are rewritten to the new address in place
  (`src/cuda/graph_relocate.cuh`), so the graph is not captured again. A rewrite costs about 0.7 us for each node it
  changes; the measured cases rewrite a graph rarely. `BRAE_POOL_STATS=1` prints one `[graph]` line for each rewrite.
