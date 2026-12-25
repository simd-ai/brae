#pragma once

// The memory switches on a pressure hierarchy, after it is built or read and before its first solve; none changes a value.
// BRAE_MEMX_PRESS_FINE_SRC acts where the finest rows are made.

#include "device_amg.cuh"
#include "memx.cuh"

#include <cstddef>
#include <cstdio>

namespace brae
{

inline void pressureAmgMemorySwitches(
    AMGData& amg,
    bool stableBuffers,
    bool corrScaling)
{
    // each switch's line once, the first time it is taken
    static bool saidFeed = false;
    static bool saidUnread = false;
    static bool saidResidual = false;
    static bool saidRestrict = false;
    if (memx::eligible("BRAE_MEMX_PRESS_FEED",
                       stableBuffers,
                       "this caller hands its pressure matrix and source in buffers that are new at every solve"))
    {
        amg.pcgFeed = true;
        if (!saidFeed && memx::announce("BRAE_MEMX_PRESS_FEED"))
        {
            saidFeed = true;
            std::printf("brae: memx: BRAE_MEMX_PRESS_FEED%s: the pressure's PCG graph reads the matrix and source in "
                        "place, without a copy of its own\n",
                        memx::how("BRAE_MEMX_PRESS_FEED"));
        }
    }
    const bool releasable = amgPcgScratchReleasable(amg, corrScaling);
    const char* why = "a Chebyshev, two-stage or multicolour Gauss-Seidel smoother, fused level products or the scaled "
                      "coarse correction reads them";
    const bool unread = memx::eligible("BRAE_MEMX_AMG_LEAN_SCRATCH", releasable, why);
    const bool residual = memx::eligible("BRAE_MEMX_PAMG_RESIDUAL", releasable, why);
    if (unread || residual)
    {
        const std::size_t bytes = amgReleasePcgUnreadScratch(amg, corrScaling, unread, residual);
        if (!saidUnread && unread && memx::announce("BRAE_MEMX_AMG_LEAN_SCRATCH"))
        {
            saidUnread = true;
            std::printf("brae: memx: BRAE_MEMX_AMG_LEAN_SCRATCH%s: the V-cycle work vectors the cycle in force never "
                        "reads are released (%.1f MB)\n",
                        memx::how("BRAE_MEMX_AMG_LEAN_SCRATCH"),
                        static_cast<double>(bytes)/1e6);
        }
        if (!saidResidual && residual && memx::announce("BRAE_MEMX_PAMG_RESIDUAL"))
        {
            saidResidual = true;
            std::printf("brae: memx: BRAE_MEMX_PAMG_RESIDUAL%s: each grid's residual is formed in its product's "
                        "vector\n",
                        memx::how("BRAE_MEMX_PAMG_RESIDUAL"));
        }
    }
    if (memx::eligible("BRAE_MEMX_PAMG_NO_RESTRICT",
                       !amg.saSmooth,
                       "a smoothed-aggregation hierarchy is kept whole"))
    {
        const std::size_t bytes = amgReleaseFaceRestrict(amg);
        if (!saidRestrict && memx::announce("BRAE_MEMX_PAMG_NO_RESTRICT"))
        {
            saidRestrict = true;
            std::printf("brae: memx: BRAE_MEMX_PAMG_NO_RESTRICT%s: the hierarchy's face restriction is released "
                        "once its cache is written (%.1f MB)\n",
                        memx::how("BRAE_MEMX_PAMG_NO_RESTRICT"),
                        static_cast<double>(bytes)/1e6);
        }
    }
    std::fflush(stdout);
}

} // namespace brae
