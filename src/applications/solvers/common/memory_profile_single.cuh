#pragma once

// The memory profile "single" of the standalone solvers: a switch's value where the environment names none.
// A main registers its table before the first device buffer, since the pool reads its switches when it is made.

#include "device_buffer.cuh"
#include "memx.cuh"

#include <malloc.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>

namespace brae
{

inline std::map<std::string, std::string> memoryProfileSingle(
    const std::string& solver)
{
    // the device pool: blocks of 2 MiB or more carved from shared slabs, so the footprint follows the bytes in use at the
    // peak instead of each size class's own high water. No value computed changes
    std::map<std::string, std::string> t = {
        {"BRAE_MEMX_ALLOC_SPLIT", "1"},
        {"BRAE_MEMX_ALLOC_SPLIT_MIB", "2"},
    };
    // the host heap's free pages back to the kernel at the loop's start and after its first step
    t["BRAE_MEMX_HOST_TRIM"] = "1";
    if (solver == "simpleFoam" || solver == "pimpleFoam" || solver == "rhoSimpleFoam")
    {
        // DeviceSimpleSolver's persistent buffers: arrays no reader of the case takes, or that hold a copy of another's bytes.
        // Each falls back by itself where the case is not covered
        t["BRAE_MEMX_FIELDS_BND_COMP0"] = "1";
        t["BRAE_MEMX_MESH_INVNW_WALLCELL"] = "1";
        t["BRAE_MEMX_MESH_NO_DC"] = "1";
        t["BRAE_MEMX_MESH_NO_WALLW"] = "1";
        t["BRAE_MEMX_FIELDS_CONST_DROP"] = "1";
        t["BRAE_MEMX_FIELDS_ONES_SHARED"] = "1";
        t["BRAE_MEMX_PERSIST_ALIAS"] = "1";
        t["BRAE_MEMX_PERSIST_PCORR"] = "1";
        t["BRAE_MEMX_PERSIST_CODED_CF"] = "1";
        t["BRAE_MEMX_PERSIST_EXTRAP"] = "1";
        // the boundaries' all-zero state arrays that nothing writes as views of one zero block, checked every step
        t["BRAE_MEMX_STORE3_STATE_ZERO"] = "1";
        // the turbulence closures' and the scalar transport's temporaries, each back to the pool at its last read
        t["BRAE_MEMX_TURB_RELEASE"] = "1";
        t["BRAE_MEMX_TURB_ASM"] = "1";
        // the momentum assembly's temporaries at their last read, grad(p) made where the sources first read it
        t["BRAE_MEMX_MOM_LIFE"] = "1";
        t["BRAE_MEMX_MOM3_GRADP"] = "1";
        // the momentum matrix back after the last pressure corrector's H(), a grad(U) the sources do not read before them
        t["BRAE_MEMX_PSTEP_MOMREL"] = "1";
        t["BRAE_MEMX_PSTEP_GRADU"] = "1";
        // ...and the pressure matrix and source after the flux, which the next corrector assembles again
        t["BRAE_MEMX_PSTEP_PMATREL"] = "1";
        // grad(U) made once a momentum assembly and held for its readers of the same form; the capped laplacian's fluxes folded
        // early; the closure's grad(U) memo back after its last read
        t["BRAE_MEMX_GRADU_ONCE"] = "1";
        t["BRAE_MEMX_MOM_DESHELD"] = "1";
        t["BRAE_MEMX_MOM_GLU"] = "1";
        t["BRAE_MEMX_MOM3_LAPEARLY"] = "1";
        t["BRAE_MEMX_MOM_MEMO"] = "1";
    }
    // the pressure AMG-PCG: unread work vectors, residual in place, face restriction
    if (solver != "rhoCentralFoam")
    {
        t["BRAE_MEMX_AMG_LEAN_SCRATCH"] = "1";
        t["BRAE_MEMX_PAMG_RESIDUAL"] = "1";
        t["BRAE_MEMX_PAMG_NO_RESTRICT"] = "1";
    }
    // ...and the finest rows without their source list. Not interFoam: its 20M-cell step took 2.6 ms longer for 0.9 GiB
    if (solver == "simpleFoam" || solver == "pimpleFoam" || solver == "rhoSimpleFoam")
    {
        t["BRAE_MEMX_PRESS_FINE_SRC"] = "1";
    }
    // the PCG graph on DeviceSimpleSolver's own pressure buffers, which keep their addresses; between solves the cycle's values
    // back to the pool, its captured graph rewritten where they come back elsewhere
    if (solver == "simpleFoam" || solver == "pimpleFoam" || solver == "rhoSimpleFoam")
    {
        t["BRAE_MEMX_PRESS_FEED"] = "1";
        t["BRAE_MEMX_PAMG3_VALUES"] = "1";
    }
    // ...and the pressure PCG's four vectors
    if (solver != "rhoCentralFoam")
    {
        t["BRAE_MEMX_PAMG3_KRYLOV"] = "1";
    }
    // the device Gauss-Seidel loop: the descending walk only where swept, the residuals in the product's vector
    t["BRAE_MEMX_GS_LEAN_LEVELS"] = "1";
    t["BRAE_MEMX_GS_LEAN_NORM"] = "1";
    // ...and a device Gauss-Seidel solve's operands, level walk or colour sweep, back to the pool at its end
    if (solver != "rhoCentralFoam")
    {
        t["BRAE_MEMX_GS3_RELEASE"] = "1";
    }
    if (solver == "simpleFoam" || solver == "rhoSimpleFoam" || solver == "interFoam")
    {
        return t;
    }
    if (solver == "pimpleFoam" || solver == "rhoCentralFoam")
    {
        // the transient step's end is the pool's step end, as interFoam's device loop has it always: a block or slab idle
        // for BRAE_POOL_KEEP_STEPS steps goes back to the driver
        t["BRAE_MEMX_POOL_TRIM"] = "1";
        if (solver == "pimpleFoam")
        {
            // the old levels aged by swapping buffers; the second old levels and p's prevIter back to the pool after their
            // last reader in the step, the next step ageing them into place again
            t["BRAE_MEMX_FIELDS_AGE_SWAP"] = "1";
            t["BRAE_MEMX_FIELDS_STEP_RELEASE"] = "1";
        }
        return t;
    }
    throw std::logic_error("brae: no memory profile table for the solver " + solver);
}

// the solver's table, then the pool, which reads its switches when it is made; the profile's line (or, forced or under
// BRAE_MEMX_VERBOSE=1, the pool switches' own) says what the run takes
inline void registerMemoryProfileSingle(
    const std::string& solver)
{
    memx::setDefaultProfile("single", memoryProfileSingle(solver));
    const detail::DevicePool& pool = detail::devicePool();
    if (pool.splitOn() && memx::announce("BRAE_MEMX_ALLOC_SPLIT"))
    {
        std::printf("brae: memx: BRAE_MEMX_ALLOC_SPLIT%s: device blocks of %zu MiB or more are extents of shared slabs\n",
                    memx::how("BRAE_MEMX_ALLOC_SPLIT"),
                    pool.splitMinBytes() >> 20);
    }
    if (pool.fitOn() && memx::announce("BRAE_MEMX_ALLOC_FIT"))
    {
        std::printf("brae: memx: BRAE_MEMX_ALLOC_FIT%s: a device block of 2 MiB or more is its request in whole pages\n",
                    memx::how("BRAE_MEMX_ALLOC_FIT"));
    }
    std::fflush(stdout);
}

// a driver's step has ended. BRAE_MEMX_POOL_TRIM: the pool hands back what has sat idle too long
// (DevicePool::endOfStep); else only the pool's step count moves, which the stress arm's odd steps read
inline void memxPoolStepEnd()
{
    static const bool on = memx::on("BRAE_MEMX_POOL_TRIM");
    if (!on)
    {
        detail::devicePool().countStep();
        return;
    }
    static bool said = false;
    if (!said && memx::announce("BRAE_MEMX_POOL_TRIM"))
    {
        std::printf("brae: memx: BRAE_MEMX_POOL_TRIM%s: the device pool hands a block idle for BRAE_POOL_KEEP_STEPS steps "
                    "back to the driver at each step's end\n",
                    memx::how("BRAE_MEMX_POOL_TRIM"));
        std::fflush(stdout);
    }
    said = true;
    detail::devicePool().endOfStep();
}

// the process's resident set, kB (/proc/self/status VmRSS; 0 where it cannot be read)
inline long memxResidentKiB()
{
    std::ifstream in("/proc/self/status");
    std::string line;
    while (std::getline(in, line))
    {
        if (line.compare(0, 6, "VmRSS:") == 0)
        {
            return std::atol(line.c_str() + 6);
        }
    }
    return 0;
}

// BRAE_MEMX_HOST_TRIM: the host heap's free pages handed back to the kernel (malloc_trim) at `when`. Host memory only: no
// device buffer and no value moves
inline void memxHostTrim(
    const char* when)
{
    static const bool on = memx::on("BRAE_MEMX_HOST_TRIM");
    if (!on)
    {
        return;
    }
    if (!memx::announce("BRAE_MEMX_HOST_TRIM"))
    {
        malloc_trim(0);
        return;
    }
    const long before = memxResidentKiB();
    const int handed = malloc_trim(0);
    const long after = memxResidentKiB();
    std::printf("brae: memx: BRAE_MEMX_HOST_TRIM%s: the host heap trimmed at %s: resident %.1f -> %.1f MiB (%s)\n",
                memx::how("BRAE_MEMX_HOST_TRIM"),
                when,
                static_cast<double>(before) / 1024.0,
                static_cast<double>(after) / 1024.0,
                handed != 0 ? "pages handed back" : "nothing to hand back");
    std::fflush(stdout);
}

// ...at the loop's start, and at the end of its first step, which frees the set-up's last host arrays: a driver calls this
// at every step's end
inline void memxHostTrimAfterFirstStep()
{
    static bool done = false;
    if (done)
    {
        return;
    }
    done = true;
    memxHostTrim("the first step's end");
}

// BRAE_POOL_STATS=1: the part of the driver's loop that runs, for the census's attribution (a string literal)
inline void poolPhase(
    const char* name)
{
    detail::DevicePool& pool = detail::devicePool();
    if (pool.statsOn())
    {
        pool.phase(name);
    }
}

// ...the pool's census at a step's end, at the steps simpleFoam's driver reports (2, every 25th)
inline void poolStatsAtStepEnd(
    long step)
{
    detail::DevicePool& pool = detail::devicePool();
    if (!pool.statsOn())
    {
        return;
    }
    if (step != 2 && step % 25 != 0)
    {
        return;
    }
    const std::string when = "step " + std::to_string(step);
    pool.report(when.c_str());
    if (step == 2)
    {
        pool.reportLive(when.c_str());
    }
}

// ...and at the loop's start and end
inline void poolStatsAt(
    const char* when,
    bool classes)
{
    detail::DevicePool& pool = detail::devicePool();
    if (!pool.statsOn())
    {
        return;
    }
    pool.report(when);
    if (classes)
    {
        pool.reportClasses(when);
    }
}

} // namespace brae
