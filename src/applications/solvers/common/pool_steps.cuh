#pragma once

// What a driver's loop tells the device pool and the host heap at its start and at each step's end, and the pool's census
// under BRAE_POOL_STATS=1.

#include "device_buffer.cuh"

#include <malloc.h>

#include <string>

namespace brae
{

// a transient step has ended: a block or slab idle for BRAE_POOL_KEEP_STEPS steps goes back to the driver
inline void poolStepEnd()
{
    detail::devicePool().endOfStep();
}

// a steady iteration has ended: only the pool's step count moves, which the stress control's odd steps read
inline void poolStepCount()
{
    detail::devicePool().countStep();
}

// the host heap's free pages back to the kernel; no device buffer and no value moves
inline void hostTrim()
{
    malloc_trim(0);
}

// ...at the end of the first step too, which frees the set-up's last host arrays: a driver calls this at every step's end
inline void hostTrimAfterFirstStep()
{
    static bool done = false;
    if (done)
    {
        return;
    }
    done = true;
    hostTrim();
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
