#pragma once

// A pressure hierarchy's buffers trimmed after it is built or read and before its first solve; none changes a value. Where the
// finest rows keep their source list is the hierarchy's own (AMGData::fineRowsKeepSource), decided where the rows are made.

#include "device_amg.cuh"

namespace brae
{

// `stableBuffers`: the caller's pressure matrix and source keep their addresses from solve to solve, so the PCG graph reads them
// in place, without a copy of its own. `galerkinEverySolve`: the caller runs amgGalerkin before each solve and never lets the
// coarse matrices stand
inline void pressureAmgLeanBuffers(
    AMGData& amg,
    bool stableBuffers,
    bool corrScaling,
    bool galerkinEverySolve = false)
{
    if (stableBuffers)
    {
        amg.pcgFeed = true;
    }
    // the V-cycle work vectors the cycle in force never reads released, and each grid's residual formed in its product's vector;
    // kept where a Chebyshev, two-stage or multicolour Gauss-Seidel smoother, fused level products or the scaled coarse
    // correction reads them (amgPcgScratchReleasable)
    amgReleasePcgUnreadScratch(amg, corrScaling);
    // the face restriction, which only the cache writer and the clone read; a smoothed-aggregation hierarchy keeps it
    amgReleaseFaceRestrict(amg);
    // between two solves: the cycle's values back to the pool, the captured graph rewritten where one comes back at another
    // address (graph_relocate.cuh). Not where a smoother, form or the scaled coarse correction keeps values across solves
    if (galerkinEverySolve && amgSolveValuesParkable(amg, corrScaling))
    {
        amg.parkValues = true;
    }
    // ...and the PCG's four vectors
    amg.parkKrylov = true;
}

} // namespace brae
