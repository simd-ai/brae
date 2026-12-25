#pragma once
// cf GPU offload foundation (G0): DeviceBuffer<T>, RAII device memory with explicit H2D/D2H. Explicit
// device buffers (not managed memory) keep the residency discipline visible: every host<->device copy is
// a named call, so the G7 goal (device-resident SIMPLE loop, zero copies per iteration) is measurable.
// The CPU baseline stays the oracle; each GPU kernel is validated against it.
#include "cf_types.cuh"
#include "memx.cuh"
#include <chrono>
#include <cstdio>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <vector>
#include <map>          // BRAE_POOL_STATS: allocation-size histogram
#include <set>          // BRAE_POOL_POISON: the take numbers to poison
#include <algorithm>    // sort, for the histogram report
#include <unordered_map>
#include <functional>   // BRAE_POOL_STATS: the structures' own census reporters
#include <dlfcn.h>      // BRAE_POOL_STATS: the large-block ledger's frame offsets
#include <execinfo.h>
#include <cstdlib>
#include <cstdio>
#include <cstring>      // BRAE_MEMX_ALLOC_*: the switches' values, the trace's phase names
#include <unistd.h>     // BRAE_MEMX_ALLOC_TRACE: the file of a process with no rank

namespace brae {

inline void cudaCheck(cudaError_t e, const char* what)
{
    if (e != cudaSuccess) throw std::runtime_error(std::string("brae cuda: ") + what + ": " + cudaGetErrorString(e));
}

// Entry-count census for the caches keyed on a field pointer, under BRAE_CACHE_STATS=1. Such a cache
// stays bounded only while the pointer is stable: the legacy driver allocates its psi fresh every outer
// iteration, so a cache keyed on it gains an entry per solve (items 75, 76). Prints on each new high mark.
inline void cacheStat(const char* name, std::size_t n)
{
    static const bool on = std::getenv("BRAE_CACHE_STATS") != nullptr;
    if (!on) return;
    static std::unordered_map<std::string, std::size_t> high;
    std::size_t& h = high[name];
    if (n > h) { h = n; std::fprintf(stderr, "[cache] %s entries=%zu\n", name, n); }
}

namespace detail {
// Caching device allocator: blocks freed by a DeviceBuffer are RETAINED in a size-keyed free list and handed back
// to the next same-size request, instead of round-tripping through cudaMalloc/cudaFree on every temporary. The
// device SIMPLE loop churns ~290 malloc+free/iter on per-iteration temporaries (nsys: cudaMalloc+cudaFree = 36.5%
// of host API time after the sync work); once every size is warm (after iter 1) steady-state malloc/free -> ~0.
// Returned memory is NOT zeroed, same contract as cudaMalloc, and cf always writes a buffer before reading it.
// Single-threaded use (cf runs one solve on one host thread; the GPU path is not entered concurrently). Disable
// with BRAE_NO_DEVICE_POOL=1 to A/B against the raw-cudaMalloc behaviour. The pool is intentionally leaked (never
// destructed) so there is no static-destruction-order hazard and no cudaFree after the CUDA context is torn down.
class DevicePool
{
public:
    DevicePool()
    :
        enabled_(std::getenv("BRAE_NO_DEVICE_POOL") == nullptr),
        exact_(std::getenv("BRAE_CONTROL_POOL_EXACT") != nullptr),
        short_(std::getenv("BRAE_CONTROL_POOL_SHORT_CLASS") != nullptr),
        stats_(std::getenv("BRAE_POOL_STATS") != nullptr)
    {
        // BRAE_POOL_BIG_MIB: the smallest block the census tracks one by one (64 MiB unless set); a mesh of a few
        // million cells has its cell fields below 64 MiB, so a lifetime audit there needs it lower
        if (const char* m = std::getenv("BRAE_POOL_BIG_MIB"))
        {
            const long mib = std::atol(m);
            if (mib < 1)
            {
                throw std::runtime_error(std::string("brae: BRAE_POOL_BIG_MIB=") + m + " is not a size of 1 MiB or more.");
            }
            big_ = static_cast<std::size_t>(mib) << 20;
        }
        readPoison();
        const char* e = std::getenv("BRAE_POOL_KEEP_STEPS");
        const long asked = e ? std::atol(e) : 0;
        if (e && asked < 1)
        {
            throw std::runtime_error(std::string("brae: BRAE_POOL_KEEP_STEPS=") + e + " is not a count of 1 or more.");
        }
        if (asked > 0) keep_ = static_cast<unsigned long>(asked);
        readMemx();
    }
    // A REQUEST IS ROUNDED UP TO A SIZE CLASS, and the free list is keyed on the class. Keyed on the exact byte
    // count, a block was reusable only by a request of exactly that size -- right on a mesh that keeps its
    // sizes, where every size is warm after the first step. On a mesh whose sizes CHANGE nothing was ever reused
    // and nothing was ever freed. MEASURED 2026-10-05 after the first step, over the benchmark interval:
    //   RAS/motorBike (refines every step)   839 cudaMalloc a step, 10.5 ms of a 134 ms step; idle list
    //                                        28 MB -> 3,607 MB in 30 steps
    //   damBreakWithObstacle (refines)       680 a step, 15.3 ms of 169; idle 78 MB -> 5,221 MB in 25 steps
    //   RAS/mixerVesselAMI (the AMI's lists) 38 a step; idle 395 MB -> 2,392 MB in 29 steps
    //   RAS/DTCHullMoving (fixed topology)   0.7 a step; idle 683 MB -> 709 MB
    // -- a refining or rotating case run to its end would exhaust the device. The classes are eight to an octave
    // (a request above 1 KiB is rounded up to a multiple of an eighth of the power of two below it; one below
    // to a power of two, 64 bytes at least), so a block is at most 12.5% larger than asked and a size that
    // drifts by a few percent stays in its class.
    //   BRAE_CONTROL_POOL_EXACT=1         the exact-size keys and no trimming, as before
    //   BRAE_CONTROL_POOL_SHORT_CLASS=1   a gate's CONTROL, deliberately wrong: a request is rounded DOWN, so a
    //                                     block is shorter than its buffer (the run is stopped at the first one)
    std::size_t classOf(std::size_t bytes) const
    {
        if (exact_) return bytes;
        std::size_t base = 64;
        while ((base << 1) < bytes)
        {
            base <<= 1;
        }
        if (bytes <= base) return base;
        if (base < 1024) return base << 1;
        // BRAE_MEMX_ALLOC_CLASSES=16|32|64 (memory study): that many classes an octave instead of eight
        const std::size_t step = base >> octaveShift_;
        const std::size_t over = bytes - base;
        if (short_) return base + (over/step)*step;
        return base + ((over + step - 1)/step)*step;
    }
    void* take(std::size_t bytes)
    {
        if (bytes == 0) return nullptr;
        const std::size_t cls = classOf(bytes);
        if (cls < bytes)
        {
            throw std::runtime_error(
                "brae device pool: a request of " + std::to_string(bytes) + " bytes was given the class of "
                + std::to_string(cls) + ", which is shorter than the buffer it is for.");
        }
        if (enabled_ && split_ && cls >= splitMin_) return takeExtent(bytes, cls);
        // the bytes the block holds: its class, or under BRAE_MEMX_ALLOC_FIT a request of 2 MiB or more in whole pages
        const std::size_t want = blockFor(bytes, cls);
        if (enabled_)
        {
            auto it = free_.find(cls);
            if (it != free_.end() && !it->second.empty())
            {
                std::vector<Idle>& idle = it->second;
                std::size_t pick = idle.size() - 1;
                if (fit_)
                {
                    // the smallest idle block of the class that holds the request; of equal ones, the last given back
                    pick = idle.size();
                    for (std::size_t i = idle.size(); i-- > 0;)
                    {
                        if (idle[i].bytes < bytes) continue;
                        if (pick == idle.size() || idle[i].bytes < idle[pick].bytes) pick = i;
                    }
                }
                if (pick < idle.size())
                {
                    void* p = idle[pick].p;
                    const std::size_t got = idle[pick].bytes;
                    idle.erase(idle.begin() + static_cast<std::ptrdiff_t>(pick));
                    heldBytes_ -= got;
                    if (fit_) blockBytes_[p] = got;
                    countTake(p, cls, got, bytes, true);
                    return p;
                }
            }
        }
        void* p = driverMalloc(want);
        mallocBytes_ += want;
        ++mallocs_;
        // the footprint only grows here, so its peak is taken here (BRAE_MEMORY_PROBE)
        if (mallocBytes_ - freedBytes_ > peakFootprint_)
        {
            peakFootprint_ = mallocBytes_ - freedBytes_;
        }
        hist_[cls].first += want;
        ++hist_[cls].second;
        if (stats_) mallocByPhase_[phase_] += want;
        if (fit_) blockBytes_[p] = want;
        countTake(p, cls, want, bytes, false);
        return p;
    }
    void give(void* p, std::size_t bytes)
    {
        if (!p) return;
        if (stress_ && bytes) stressFill(p, bytes);
        const std::size_t cls = classOf(bytes);
        if (enabled_ && split_ && bytes && cls >= splitMin_)
        {
            giveExtent(p, bytes, cls);
            return;
        }
        std::size_t block = cls;
        if (fit_)
        {
            const auto b = blockBytes_.find(p);
            if (b != blockBytes_.end())
            {
                block = b->second;
                blockBytes_.erase(b);
            }
        }
        countGive(p, cls, block, bytes);
        if (enabled_ && bytes)
        {
            free_[cls].push_back(Idle{p, step_, block});
            heldBytes_ += block;
        }
        else
        {
            cudaFree(p);
        }
    }
    // BRAE_POOL_STATS=1: the part of the caller's loop that is running, for the report's attribution of the
    // bytes cudaMalloc'ed and of the peak of the bytes in use. A string literal; nothing but the report reads it.
    void phase(const char* name)
    {
        phase_ = name;
        if (trace_) tracePhase(name);
        // a class's blocks alive when a phase begins count as that phase's too, though it takes none
        if (stats_)
        {
            for (auto& kv : classStat_)
            {
                std::size_t& inPhase = kv.second.maxByPhase[name];
                if (kv.second.live > inPhase) inPhase = kv.second.live;
            }
        }
        if (poisonPhase_.empty() || poisonPhase_ != name) return;
        // BRAE_POOL_POISON: the chosen blocks overwritten at this phase's entry, from its poisonFrom_-th entry on.
        // A block whose value here is never read before it is written again leaves every field as it was.
        if (++poisonEntries_ < poisonFrom_) return;
        std::size_t n = 0, bytes = 0;
        for (const auto& kv : bigLive_)
        {
            if (!poisonIds_.count(kv.second.seq) && !takenAtPoisonSite(kv.second)) continue;
            cudaCheck(cudaMemset(kv.first, poisonByte_, kv.second.cls), "pool poison");
            ++n;
            bytes += kv.second.cls;
        }
        std::fprintf(stderr, "[poison] %s entry %lu: %zu blocks, %.3f GB, byte 0x%02x\n", name, poisonEntries_, n,
                     bytes/1073741824.0, poisonByte_);
    }
    // A STEP OF THE CALLER'S LOOP HAS ENDED: a block that has sat idle for `keep` steps is handed back to the
    // driver. A step's own temporaries are taken and given at every step, so what stays idle that long is a size
    // the run has moved away from -- the mesh before a change, the start-up's work arrays. A class's idle blocks
    // are taken from the back and given to the back, so the oldest are at the front. Not called by a loop that
    // wants the list kept for good (every block is then retained, as before); never under the exact-size keys.
    void endOfStep()
    {
        ++step_;
        if (!enabled_ || exact_ || step_ <= keep_) return;
        const auto t0 = std::chrono::steady_clock::now();
        for (auto& kv : free_)
        {
            std::vector<Idle>& idle = kv.second;
            std::size_t n = 0;
            while (n < idle.size() && idle[n].step + keep_ < step_)
            {
                cudaFree(idle[n].p);
                ++n;
            }
            if (n == 0) continue;
            std::size_t gone = 0;
            for (std::size_t i = 0; i < n; ++i)
            {
                gone += idle[i].bytes;
            }
            idle.erase(idle.begin(), idle.begin() + static_cast<std::ptrdiff_t>(n));
            if (stats_) classStat_[kv.first].trimmed += n;
            heldBytes_ -= gone;
            freedBytes_ += gone;
            frees_ += n;
        }
        trimSlabs(false);
        freeSeconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    // every idle block handed back to the driver at once (take's out-of-memory path)
    void releaseIdle()
    {
        for (auto& kv : free_)
        {
            std::size_t gone = 0;
            for (const Idle& b : kv.second)
            {
                cudaFree(b.p);
                gone += b.bytes;
            }
            freedBytes_ += gone;
            heldBytes_ -= gone;
            frees_ += kv.second.size();
            kv.second.clear();
        }
        trimSlabs(true);
    }
    // what the pool has asked the driver for so far: the calls, the seconds in them, and the bytes idle in the
    // free list -- for a caller that reports them per step (the interFoam device loop, BRAE_INTER_PHASE_TIME)
    std::size_t mallocs() const
    {
        return mallocs_;
    }
    double mallocSeconds() const
    {
        return mallocSeconds_;
    }
    std::size_t heldBytes() const
    {
        return heldBytes_;
    }
    std::size_t mallocBytes() const
    {
        return mallocBytes_;
    }
    std::size_t frees() const
    {
        return frees_;
    }
    double freeSeconds() const
    {
        return freeSeconds_;
    }
    std::size_t freedBytes() const
    {
        return freedBytes_;
    }
    // the most the pool has held from the driver at once (cudaMalloc less what endOfStep handed back)
    std::size_t peakFootprint() const
    {
        return peakFootprint_;
    }
    // false under BRAE_NO_DEVICE_POOL=1, where a give is a cudaFree that the footprint does not see
    bool enabled() const
    {
        return enabled_;
    }
    bool exactKeys() const
    {
        return exact_;
    }
    // BRAE_POOL_STATS=1 only (0 otherwise): the bytes the live buffers span now, their most, and the phase of that most
    bool statsOn() const
    {
        return stats_;
    }
    std::size_t liveBytes() const
    {
        return liveBytes_;
    }
    std::size_t peakLive() const
    {
        return peakLive_;
    }
    const char* peakPhase() const
    {
        return peakPhase_;
    }
    // the bytes the pool holds from the driver now: what an out-of-memory sees, the live buffers and the idle blocks together
    std::size_t footprint() const
    {
        return mallocBytes_ - freedBytes_;
    }
    // BRAE_POOL_STATS=1: the live blocks of BRAE_POOL_BIG_MIB or more summed BY CALL SITE -- the call stack of the take (from the
    // caller of DeviceBuffer on), the phase of the take and the block's size class -- now and at the moment the bytes in use
    // peaked. reportLive prints every block with its stack, which at 1 MiB is thousands of lines a report on a 16 M-cell mesh;
    // a site's blocks of one size are one line here. Lines of a report sum to the big blocks' bytes; the bytes in use less that
    // sum is what blocks under the floor hold. Resolve the offsets with addr2line -f -C -e <brae> <offset>... (a memory
    // census of a large transient case, 2026-11-21)
    void reportSites(const char* when) const
    {
        if (!stats_) return;
        printSites(when, "now", bigLive_, liveBytes_);
        printSites(when, "peak", peakBig_, peakLive_);
        for (const auto& kv : census_)
        {
            kv.second(when);
        }
    }
    // BRAE_POOL_STATS=1: a structure that names its own buffers (a hierarchy, an operator) registers a reporter, which
    // reportSites calls with its `when`; the owner removes it before its buffers go. Not called without the stats
    void addCensus(
        const void* owner,
        std::function<void(const char*)> reporter)
    {
        if (!stats_) return;
        census_[owner] = std::move(reporter);
    }
    void removeCensus(const void* owner)
    {
        census_.erase(owner);
    }
    // BRAE_POOL_STATS=1: what the pool asked the driver for, and how much of that is sitting in the
    // free list rather than in use.
    void report(const char* when) const
    {
        if (!std::getenv("BRAE_POOL_STATS")) return;
        std::size_t sizes = free_.size(), blocks = 0;
        for (const auto& kv : free_) blocks += kv.second.size();
        std::fprintf(stderr,
            "[pool] %-10s cudaMalloc %8.3f GB in %zu calls | idle in free list %8.3f GB "
            "(%zu distinct sizes, %zu blocks)\n",
            when, mallocBytes_/1073741824.0, mallocs_, heldBytes_/1073741824.0, sizes, blocks);
        // The footprint is what the driver holds for the pool (what an out-of-memory is about); in use is what
        // the buffers alive now span, and its peak is the most the run has needed at once. The footprint less
        // the peak is what reuse leaves on the table: blocks idle in one size class while another class asked
        // the driver for more. Idle since start-up: the classes no request has taken since the loop began.
        std::size_t idleStartup = 0;
        for (const auto& kv : free_)
        {
            const auto lt = lastTakePhase_.find(kv.first);
            if (lt != lastTakePhase_.end() && std::string(lt->second) == "start-up")
            {
                idleStartup += kv.second.size()*kv.first;
            }
        }
        std::fprintf(stderr,
            "[pool] %-10s footprint %8.3f GB | in use %8.3f GB | peak in use %8.3f GB (in %s) | idle in classes "
            "last taken at start-up %8.3f GB\n",
            when, (mallocBytes_ - freedBytes_)/1073741824.0, liveBytes_/1073741824.0, peakLive_/1073741824.0,
            peakPhase_, idleStartup/1073741824.0);
        if (split_)
        {
            std::size_t slabBytes = 0, freeBytes = 0, largest = 0;
            for (const auto& kv : slabs_) slabBytes += kv.second;
            for (const auto& kv : freeExtents_)
            {
                freeBytes += kv.first;
                if (kv.first > largest) largest = kv.first;
            }
            std::fprintf(stderr, "[pool] %-10s slabs %zu, %.3f GB; free extents %zu, %.3f GB, the largest %.2f MB; slabs all free %zu\n",
                         when, slabs_.size(), slabBytes/1073741824.0, freeExtents_.size(), freeBytes/1073741824.0,
                         largest/1048576.0, wholeFree_.size());
            if (stress_)
            {
                std::fprintf(stderr, "[pool] %-10s stress: %zu blocks filled at their give, %zu fills skipped (a capture or no context), "
                             "%zu extents cut from a slab's end\n",
                             when, stressFills_, stressSkipped_, stressFromEnd_);
            }
        }
        for (const auto& kv : mallocByPhase_)
        {
            std::fprintf(stderr, "[pool]   cudaMalloc in %-12s %8.3f GB | peak in use in it %8.3f GB\n", kv.first.c_str(),
                         kv.second/1073741824.0, peakByPhase_.count(kv.first) ? peakByPhase_.at(kv.first)/1073741824.0 : 0.0);
        }
        // The biggest consumers, by total bytes. Sizes are the attribution: a buffer is sized by what it
        // spans, so nCells*8 is a cell field, nFaces*8 a face field, and the tail of odd sizes is the
        // AMG hierarchy's coarse levels. Cheaper and more honest than guessing at call sites.
        std::vector<std::pair<std::size_t, std::pair<std::size_t, std::size_t>>> v(hist_.begin(), hist_.end());
        std::sort(v.begin(), v.end(),
                  [](const auto& a, const auto& b) { return a.second.first > b.second.first; });
        const std::size_t n = v.size() < 12 ? v.size() : 12;
        for (std::size_t i = 0; i < n; ++i)
        {
            std::fprintf(stderr, "[pool]   %10.2f MB total  %5zu x %10.2f MB\n",
                         v[i].second.first/1048576.0, v[i].second.second, v[i].first/1048576.0);
        }
    }
    // BRAE_POOL_STATS=1: the footprint BY SIZE CLASS. A freed block serves only a later take of its own class, so
    // a class's share of the footprint is the most of its blocks ever alive at once (less those handed back), and
    // freeing a buffer earlier lowers the footprint only if it lowers that most. "at peak" is how many were alive
    // when the bytes in use peaked; the rest of the class's blocks sat idle then. Classes of 1 MiB or more.
    void reportClasses(const char* when) const
    {
        if (!stats_) return;
        std::vector<std::pair<std::size_t, ClassStat>> v(classStat_.begin(), classStat_.end());
        std::sort(v.begin(), v.end(),
                  [](const auto& a, const auto& b) { return a.first*a.second.maxLive > b.first*b.second.maxLive; });
        std::fprintf(stderr, "[class] %s: class MB | most alive (MB) | alive at the peak in use | takes | "
                     "from the free list | handed back\n", when);
        for (const auto& kv : v)
        {
            if (kv.first < (std::size_t(1) << 20)) continue;
            const ClassStat& c = kv.second;
            std::fprintf(stderr, "[class] %10.2f | %5zu (%9.2f) | %5zu | %7zu | %7zu | %5zu\n", kv.first/1048576.0,
                         c.maxLive, c.maxLive*(kv.first/1048576.0), c.atPeak, c.takes, c.reused, c.trimmed);
        }
        // The pool asks the driver for a block only when its class has none idle, so a class's cudaMalloc count is
        // its most alive at once: while nothing has been handed back, the two sums over every class agree.
        std::size_t most = 0;
        std::size_t back = 0;
        for (const auto& kv : classStat_)
        {
            most += kv.first*kv.second.maxLive;
            back += kv.first*kv.second.trimmed;
        }
        std::fprintf(stderr, "[class] %s: the classes' most alive sum to %.3f GB, cudaMalloc %.3f GB, handed back %.3f GB\n",
                     when, most/1073741824.0, mallocBytes_/1073741824.0, back/1073741824.0);
        // ...and what the buffers alive at the peak in use asked for: the classes' rounding, and what is left of it once
        // each is counted in the whole pages cudaMalloc gives a large block (a memory study's figures)
        std::fprintf(stderr, "[classreq] %s: at the peak in use, blocks %.3f GB, asked %.3f GB, asked in whole pages %.3f GB\n",
                     when, peakLive_/1073741824.0, peakAsked_/1073741824.0, peakPages_/1073741824.0);
        for (const auto& kv : v)
        {
            const ClassStat& c = kv.second;
            if (kv.first < (std::size_t(1) << 20) || c.atPeak == 0) continue;
            std::fprintf(stderr, "[classreq] %10.2f | %5zu at the peak | asked %10.2f MB | rounding %8.2f MB\n", kv.first/1048576.0,
                         c.atPeak, c.atPeakAsked/1048576.0, (c.atPeak*kv.first - c.atPeakAsked)/1048576.0);
        }
        // ...and, for the classes of 64 MiB of footprint or more, the most alive in each phase: the phases at the
        // class's most are where a release can lower it
        for (const auto& kv : v)
        {
            const ClassStat& c = kv.second;
            if (kv.first*c.maxLive < (std::size_t(64) << 20)) continue;
            std::fprintf(stderr, "[class] %10.2f MB by phase:", kv.first/1048576.0);
            for (const auto& ph : c.maxByPhase)
            {
                std::fprintf(stderr, " %s %zu", ph.first.c_str(), ph.second);
            }
            std::fprintf(stderr, "\n");
        }
    }
    // BRAE_POOL_STATS=1: every live block of 64 MiB or more, with the phase of its last take and that take's
    // call stack as offsets into the executable (resolve with addr2line -f -C -e <brae> <offset>...)
    void reportLive(const char* when) const
    {
        if (!stats_) return;
        std::fprintf(stderr, "[live] %s: %zu blocks of %zu MiB or more; at the peak in use %zu\n", when,
                     bigLive_.size(), big_ >> 20, peakBig_.size());
        printBig("now", bigLive_);
        printBig("peak", peakBig_);
        // ...and what was alive at each phase's own peak, so the overlap of lifetimes is visible per phase
        for (const auto& kv : peakBigByPhase_)
        {
            printBig(("@" + kv.first).c_str(), kv.second);
        }
    }
private:
    // a template so that it may precede Big's declaration below
    template <typename BigMap>
    static void printBig(const char* tag, const BigMap& m)
    {
        for (const auto& kv : m)
        {
            const auto& b = kv.second;
            std::fprintf(stderr, "[live] %-4s #%-6zu %8.2f MB  %-12s", tag, b.seq, b.cls/1048576.0, b.phase);
            for (int i = 0; i < b.nFrames; ++i)
            {
                Dl_info info;
                if (dladdr(b.frames[i], &info) && info.dli_fbase)
                {
                    std::fprintf(stderr, " %lx", static_cast<unsigned long>(
                        reinterpret_cast<char*>(b.frames[i]) - reinterpret_cast<char*>(info.dli_fbase)));
                }
            }
            std::fprintf(stderr, "\n");
        }
    }
    // reportSites' sum by site; the stack's first two frames are the pool's own (countTake, take) and are left out of the key
    template <typename BigMap>
    static void printSites(
        const char* when,
        const char* tag,
        const BigMap& m,
        std::size_t inUse)
    {
        struct Site
        {
            std::size_t bytes = 0;
            std::size_t blocks = 0;
        };
        std::map<std::pair<std::vector<unsigned long>, std::pair<std::string, std::size_t>>, Site> sites;
        std::size_t big = 0;
        for (const auto& kv : m)
        {
            const auto& b = kv.second;
            std::vector<unsigned long> offsets;
            for (int i = 2; i < b.nFrames; ++i)
            {
                Dl_info info;
                if (dladdr(b.frames[i], &info) && info.dli_fbase)
                {
                    offsets.push_back(static_cast<unsigned long>(
                        reinterpret_cast<char*>(b.frames[i]) - reinterpret_cast<char*>(info.dli_fbase)));
                }
            }
            Site& s = sites[{offsets, {std::string(b.phase), b.cls}}];
            s.bytes += b.cls;
            s.blocks += 1;
            big += b.cls;
        }
        std::fprintf(stderr, "[site] %s %s: in use %.6f GiB, %zu blocks of the floor or more %.6f GiB in %zu sites\n", when, tag,
                     inUse/1073741824.0, m.size(), big/1073741824.0, sites.size());
        for (const auto& kv : sites)
        {
            std::fprintf(stderr, "[site] %s %s %12zu %5zu %-14s", when, tag, kv.second.bytes, kv.second.blocks,
                         kv.first.second.first.c_str());
            std::fprintf(stderr, " cls=%zu", kv.first.second.second);
            for (const unsigned long off : kv.first.first)
            {
                std::fprintf(stderr, " %lx", off);
            }
            std::fprintf(stderr, "\n");
        }
    }
    struct Idle
    {
        void*         p = nullptr;
        unsigned long step = 0;
        std::size_t   bytes = 0;   // what the block holds: its class, or its capacity under BRAE_MEMX_ALLOC_FIT
    };
    // cudaMalloc, and on failure the idle blocks handed back and one more try, then the named error
    void* driverMalloc(std::size_t bytes)
    {
        void* p = nullptr;
        const auto t0 = std::chrono::steady_clock::now();
        if (cudaMalloc(&p, bytes) != cudaSuccess)
        {
            // OUT OF DEVICE MEMORY. Blocks idle in the free list are the pool's, not the run's: hand them back and ask once
            // more, as a caching allocator must before it gives up. Then say what was asked, where, and what the pool held --
            // occDrivAerStaticMesh's 65M on one GH200 stopped at step 1 with "pool cudaMalloc: out of memory" and nothing else
            // (Arrhenius 5115765), 6.0 GB idle in four classes after the set-up (5116453).
            cudaGetLastError();
            const std::size_t idleBefore = heldBytes_;
            releaseIdle();
            const cudaError_t again = cudaMalloc(&p, bytes);
            if (again != cudaSuccess)
            {
                cudaGetLastError();
                std::size_t freeB = 0, totalB = 0;
                // cudaMalloc's own error, and cudaMemGetInfo's when it fails too: a run that never had a context (the
                // first allocation, the device busy or unavailable) may not be out of memory at all, and read "0.000 of 0.000 GB
                // free" with no cause (GB10, 2026-11-19, a 3-D case started beside a full test suite).
                const cudaError_t info = cudaMemGetInfo(&freeB, &totalB);
                cudaGetLastError();
                char cause[200];
                if (info == cudaSuccess)
                    std::snprintf(cause, sizeof cause, "cudaMalloc: %s", cudaGetErrorName(again));
                else
                    std::snprintf(cause, sizeof cause, "cudaMalloc: %s; cudaMemGetInfo failed too: %s", cudaGetErrorName(again),
                                  cudaGetErrorString(info));
                char use[200];
                if (stats_)
                    std::snprintf(use, sizeof use, "%.3f GB in use now, peak in use %.3f GB in '%s'", liveBytes_/1073741824.0,
                                  peakLive_/1073741824.0, peakPhase_);
                else
                    std::snprintf(use, sizeof use, "BRAE_POOL_STATS=1 counts what is in use");
                char msg[960];
                std::snprintf(msg, sizeof msg,
                              "brae device pool: out of device memory asking for %.3f GB in phase '%s': the pool holds %.3f GB "
                              "(%s; %.3f GB idle handed back first), the device has %.3f of %.3f GB free (%s)",
                              bytes/1073741824.0, phase_, (mallocBytes_ - freedBytes_)/1073741824.0, use,
                              idleBefore/1073741824.0, freeB/1073741824.0, totalB/1073741824.0, cause);
                report("at OOM");
                throw std::runtime_error(msg);
            }
            std::fprintf(stderr, "brae device pool: %.3f GB idle handed back to fit a %.3f GB request in phase '%s'\n",
                         idleBefore/1073741824.0, bytes/1073741824.0, phase_);
        }
        mallocSeconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return p;
    }
    static std::size_t pageUp(std::size_t bytes)
    {
        return (bytes + kPage - 1)/kPage*kPage;
    }
    // BRAE_MEMX_ALLOC_FIT=1: a request of a page or more is given a block of its own size in whole pages, which cudaMalloc
    // would round it to anyway; below a page, its class
    std::size_t blockFor(
        std::size_t bytes,
        std::size_t cls) const
    {
        if (!fit_ || bytes < kPage) return cls;
        return pageUp(bytes);
    }
    // BRAE_MEMX_ALLOC_SPLIT=1: a request whose class is BRAE_MEMX_ALLOC_SPLIT_MIB (32) or more is served from slabs, each one
    // cudaMalloc of a request in whole pages, cut into extents: the smallest free extent that holds the request is split, and
    // a given-back extent is merged with the free ones beside it in its slab. A slab with no extent in use goes back to the
    // driver after `keep` steps idle, as a class's block does
    void* takeExtent(
        std::size_t bytes,
        std::size_t cls)
    {
        const std::size_t need = pageUp(bytes);
        const auto it = freeExtents_.lower_bound(need);
        if (it != freeExtents_.end())
        {
            char* a = it->second;
            freeExtents_.erase(it);
            Extent& e = extents_.at(a);
            // BRAE_MEMX_ALLOC_SPLIT_STRESS: on odd steps the request is cut from the extent's END, so a buffer taken at every
            // step lands at another address from one step to the next and a cache keyed on an address meets a new one
            if (stress_ && (step_ & 1) && e.bytes > need)
            {
                const std::size_t restBytes = e.bytes - need;
                char* mine = a + restBytes;
                char* slab = e.slab;
                e.bytes = restBytes;
                freeExtents_.emplace(restBytes, a);
                extents_[mine] = Extent{need, slab, false};
                wholeFree_.erase(slab);
                heldBytes_ -= need;
                ++stressFromEnd_;
                countTake(mine, cls, need, bytes, true);
                return mine;
            }
            if (e.bytes > need)
            {
                char* rest = a + need;
                const std::size_t restBytes = e.bytes - need;
                char* slab = e.slab;
                e.bytes = need;
                extents_[rest] = Extent{restBytes, slab, true};
                freeExtents_.emplace(restBytes, rest);
            }
            Extent& mine = extents_.at(a);
            mine.free = false;
            wholeFree_.erase(mine.slab);
            heldBytes_ -= need;
            countTake(a, cls, need, bytes, true);
            return a;
        }
        char* p = static_cast<char*>(driverMalloc(need));
        slabs_[p] = need;
        extents_[p] = Extent{need, p, false};
        mallocBytes_ += need;
        ++mallocs_;
        if (mallocBytes_ - freedBytes_ > peakFootprint_)
        {
            peakFootprint_ = mallocBytes_ - freedBytes_;
        }
        hist_[cls].first += need;
        ++hist_[cls].second;
        if (stats_) mallocByPhase_[phase_] += need;
        countTake(p, cls, need, bytes, false);
        return p;
    }
    void giveExtent(
        void* given,
        std::size_t bytes,
        std::size_t cls)
    {
        char* p = static_cast<char*>(given);
        auto it = extents_.find(p);
        if (it == extents_.end() || it->second.free)
        {
            throw std::logic_error("brae device pool: a block given back that is no extent in use of a slab");
        }
        const std::size_t block = it->second.bytes;
        char* slab = it->second.slab;
        countGive(p, cls, block, bytes);
        it->second.free = true;
        heldBytes_ += block;
        // the next extent of the same slab, if free, joins this one
        auto next = std::next(it);
        if (next != extents_.end() && next->second.free && next->second.slab == slab && next->first == p + it->second.bytes)
        {
            eraseFreeExtent(next->second.bytes, next->first);
            it->second.bytes += next->second.bytes;
            extents_.erase(next);
        }
        // and this one joins the previous, if free
        if (it != extents_.begin())
        {
            auto prev = std::prev(it);
            if (prev->second.free && prev->second.slab == slab && prev->first + prev->second.bytes == p)
            {
                eraseFreeExtent(prev->second.bytes, prev->first);
                prev->second.bytes += it->second.bytes;
                extents_.erase(it);
                it = prev;
            }
        }
        freeExtents_.emplace(it->second.bytes, it->first);
        if (it->first == slab && it->second.bytes == slabs_.at(slab)) wholeFree_[slab] = step_;
    }
    void eraseFreeExtent(
        std::size_t bytes,
        char* at)
    {
        auto range = freeExtents_.equal_range(bytes);
        for (auto i = range.first; i != range.second; ++i)
        {
            if (i->second != at) continue;
            freeExtents_.erase(i);
            return;
        }
        throw std::logic_error("brae device pool: a free extent missing from the size index");
    }
    // BRAE_MEMX_ALLOC_SPLIT_STRESS: the bytes a buffer gives back filled with 0xff (a NaN in a double, -1 in a label) on the
    // thread's stream, after the work queued there: a reader that kept the address past the give, or a resize that counted on
    // the class handing the same block back with its values, then reads what no field holds. Not while the thread's stream is
    // being captured, where the fill would become part of the graph, and not after the context has gone (a static buffer's
    // destructor at exit): a give must not throw
    void stressFill(
        void* p,
        std::size_t bytes)
    {
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(cudaStreamPerThread, &capture) != cudaSuccess || capture != cudaStreamCaptureStatusNone)
        {
            cudaGetLastError();
            ++stressSkipped_;
            return;
        }
        if (cudaMemsetAsync(p, 0xff, bytes, cudaStreamPerThread) != cudaSuccess)
        {
            cudaGetLastError();
            ++stressSkipped_;
            return;
        }
        ++stressFills_;
    }
    // the slabs with no extent in use: all of them (`all`, the out-of-memory path) or those idle more than `keep` steps
    void trimSlabs(bool all)
    {
        for (auto w = wholeFree_.begin(); w != wholeFree_.end();)
        {
            if (!all && w->second + keep_ >= step_)
            {
                ++w;
                continue;
            }
            char* slab = w->first;
            const std::size_t bytes = slabs_.at(slab);
            eraseFreeExtent(bytes, slab);
            extents_.erase(slab);
            slabs_.erase(slab);
            cudaFree(slab);
            heldBytes_ -= bytes;
            freedBytes_ += bytes;
            ++frees_;
            w = wholeFree_.erase(w);
        }
    }
    void countTake(
        void* p,
        std::size_t cls,
        std::size_t block,
        std::size_t asked,
        bool fromFreeList)
    {
        if (trace_) traceTake(p, asked, block);
        if (!stats_) return;
        liveBytes_ += block;
        liveAsked_ += asked;
        livePages_ += pageUp(asked);
        lastTakePhase_[cls] = phase_;
        ClassStat& c = classStat_[cls];
        ++c.takes;
        if (fromFreeList) ++c.reused;
        if (++c.live > c.maxLive) c.maxLive = c.live;
        c.liveAsked += asked;
        std::size_t& inPhase = c.maxByPhase[phase_];
        if (c.live > inPhase) inPhase = c.live;
        if (block >= big_)
        {
            Big& b = bigLive_[p];
            b.cls = block;
            b.phase = phase_;
            b.seq = ++seq_;
            b.nFrames = backtrace(b.frames, 16);
        }
        std::size_t& ph = peakByPhase_[phase_];
        if (liveBytes_ > ph)
        {
            ph = liveBytes_;
            peakBigByPhase_[phase_] = bigLive_;
        }
        if (liveBytes_ > peakLive_)
        {
            peakLive_ = liveBytes_;
            peakPhase_ = phase_;
            peakBig_ = bigLive_;
            peakAsked_ = liveAsked_;
            peakPages_ = livePages_;
            for (auto& kv : classStat_)
            {
                kv.second.atPeak = kv.second.live;
                kv.second.atPeakAsked = kv.second.liveAsked;
            }
        }
    }
    void countGive(
        void* p,
        std::size_t cls,
        std::size_t block,
        std::size_t asked)
    {
        if (trace_) traceGive(p);
        if (!stats_) return;
        liveBytes_ -= block;
        liveAsked_ -= asked;
        livePages_ -= pageUp(asked);
        ClassStat& c = classStat_[cls];
        --c.live;
        c.liveAsked -= asked;
        bigLive_.erase(p);
    }
    // BRAE_MEMX_ALLOC_TRACE=<n>: every take and give of the start-up and of the first n steps (a step begins at the phase
    // 'advance'), one line each, to memx_trace.r<rank>.txt in the working directory: "t <id> <asked> <block>", "g <id>",
    // "p <phase>" -- the lifetimes, offline (a memory study's tool; it costs a write a take)
    void tracePhase(const char* name)
    {
        if (std::strcmp(name, "advance") == 0 && ++traceSteps_ > traceLimit_)
        {
            std::fclose(trace_);
            trace_ = nullptr;
            return;
        }
        std::fprintf(trace_, "p %s\n", name);
    }
    void traceTake(
        void* p,
        std::size_t asked,
        std::size_t block)
    {
        const unsigned long long id = ++traceSeq_;
        traceIds_[p] = id;
        std::fprintf(trace_, "t %llu %zu %zu\n", id, asked, block);
    }
    void traceGive(void* p)
    {
        const auto it = traceIds_.find(p);
        if (it == traceIds_.end()) return;
        std::fprintf(trace_, "g %llu\n", it->second);
        traceIds_.erase(it);
    }
    static bool memxFlag(const char* name)
    {
        const char* v = std::getenv(name);
        return v && *v && std::strcmp(v, "0") != 0;
    }
    // the memory study's switches (BRAE_MEMX_ALLOC_*): FIT, SPLIT and SPLIT_MIB through the memory profile (memx.cuh), the
    // others off unless set
    void readMemx()
    {
        // the pool controls keep the exact or the short class on purpose: a fitted block or a slab would hide what they test
        const bool control = exact_ || short_;
        const std::string controlWhy = "BRAE_CONTROL_POOL_EXACT or _SHORT_CLASS keeps its own block sizes";
        fit_ = memx::eligible("BRAE_MEMX_ALLOC_FIT", !control, controlWhy);
        split_ = memx::eligible("BRAE_MEMX_ALLOC_SPLIT", !control, controlWhy);
        const std::string m = memx::value("BRAE_MEMX_ALLOC_SPLIT_MIB");
        if (!m.empty())
        {
            const long mib = std::atol(m.c_str());
            if (mib < 2) throw std::runtime_error("brae: BRAE_MEMX_ALLOC_SPLIT_MIB=" + m + " is not 2 or more.");
            splitMin_ = static_cast<std::size_t>(mib) << 20;
        }
        if (const char* c = std::getenv("BRAE_MEMX_ALLOC_CLASSES"))
        {
            const std::string v(c);
            if (v == "8") octaveShift_ = 3;
            else if (v == "16") octaveShift_ = 4;
            else if (v == "32") octaveShift_ = 5;
            else if (v == "64") octaveShift_ = 6;
            else throw std::runtime_error("brae: BRAE_MEMX_ALLOC_CLASSES=" + v + " is not 8, 16, 32 or 64.");
        }
        if ((fit_ || split_ || octaveShift_ != 3) && (exact_ || short_))
        {
            throw std::runtime_error("brae: BRAE_MEMX_ALLOC_FIT, _SPLIT and _CLASSES do not go with BRAE_CONTROL_POOL_EXACT or _SHORT_CLASS.");
        }
        stress_ = memxFlag("BRAE_MEMX_ALLOC_SPLIT_STRESS");
        if (stress_ && !split_)
        {
            throw std::runtime_error("brae: BRAE_MEMX_ALLOC_SPLIT_STRESS=1 moves the slabs' extents: it needs BRAE_MEMX_ALLOC_SPLIT=1.");
        }
        if (stress_)
        {
            std::fprintf(stderr,
                         "brae device pool: BRAE_MEMX_ALLOC_SPLIT_STRESS=1 (a test of the caches, not a mode to run): every block "
                         "given back is filled with 0xff bytes, and on odd steps a slab's extent is cut from its end\n");
        }
        if (const char* t = std::getenv("BRAE_MEMX_ALLOC_TRACE"))
        {
            traceLimit_ = std::strtoul(t, nullptr, 10);
            const char* r = std::getenv("SLURM_PROCID");
            if (!r) r = std::getenv("PMI_RANK");
            if (!r) r = std::getenv("OMPI_COMM_WORLD_RANK");
            const std::string name = std::string("memx_trace.r") + (r ? r : std::to_string(static_cast<long>(getpid())).c_str()) + ".txt";
            trace_ = std::fopen(name.c_str(), "w");
            if (!trace_) throw std::runtime_error("brae: BRAE_MEMX_ALLOC_TRACE: cannot write " + name);
            std::setvbuf(trace_, nullptr, _IOFBF, std::size_t(1) << 22);
        }
    }
    std::unordered_map<std::size_t, std::vector<Idle>> free_;
    // the memory study's pool variants (readMemx), all off by default: the page cudaMalloc rounds a large block to, the
    // fitted blocks' sizes, the slabs and their extents, and the take/give trace
    static constexpr std::size_t kPage = std::size_t(2) << 20;
    bool fit_ = false;
    bool split_ = false;
    std::size_t splitMin_ = std::size_t(32) << 20;
    unsigned octaveShift_ = 3;
    std::unordered_map<void*, std::size_t> blockBytes_;
    struct Extent
    {
        std::size_t bytes = 0;
        char*       slab = nullptr;
        bool        free = false;
    };
    std::map<char*, Extent> extents_;
    std::multimap<std::size_t, char*> freeExtents_;
    std::map<char*, std::size_t> slabs_;
    std::map<char*, unsigned long> wholeFree_;
    // BRAE_MEMX_ALLOC_SPLIT_STRESS: the fills made, those skipped under a capture, and the extents cut from a slab's end
    bool stress_ = false;
    std::size_t stressFills_ = 0;
    std::size_t stressSkipped_ = 0;
    std::size_t stressFromEnd_ = 0;
    std::FILE* trace_ = nullptr;
    unsigned long traceLimit_ = 0;
    unsigned long traceSteps_ = 0;
    unsigned long long traceSeq_ = 0;
    std::unordered_map<void*, unsigned long long> traceIds_;
    // BRAE_POOL_STATS only: the bytes the live buffers asked for, and the same in whole pages, now and at the peak in use
    std::size_t liveAsked_ = 0;
    std::size_t livePages_ = 0;
    std::size_t peakAsked_ = 0;
    std::size_t peakPages_ = 0;
    std::size_t mallocBytes_ = 0, heldBytes_ = 0, mallocs_ = 0;
    std::size_t frees_ = 0;
    std::size_t freedBytes_ = 0;
    std::size_t peakFootprint_ = 0;
    double mallocSeconds_ = 0;
    double freeSeconds_ = 0;
    unsigned long step_ = 0;
    // steps a block may sit idle before it goes back to the driver (BRAE_POOL_KEEP_STEPS)
    unsigned long keep_ = 4;
    std::map<std::size_t, std::pair<std::size_t, std::size_t>> hist_;   // size -> {total bytes, count}
    // BRAE_POOL_STATS only: the bytes in use and their peak, where they peaked, cudaMalloc by phase, and the
    // phase of each size class's last take
    std::size_t liveBytes_ = 0;
    std::size_t peakLive_ = 0;
    const char* phase_ = "start-up";
    const char* peakPhase_ = "start-up";
    std::map<std::string, std::size_t> mallocByPhase_;
    std::map<std::string, std::size_t> peakByPhase_;   // the most in use while each phase ran
    std::unordered_map<std::size_t, const char*> lastTakePhase_;
    // per size class: blocks alive now, the most alive at once, alive at the moment of the peak in use, takes, the
    // takes the free list served, and blocks handed back to the driver (reportClasses)
    struct ClassStat
    {
        std::size_t live = 0;
        std::size_t maxLive = 0;
        std::size_t atPeak = 0;
        std::size_t takes = 0;
        std::size_t reused = 0;
        std::size_t trimmed = 0;
        std::size_t liveAsked = 0;     // the bytes its live buffers asked for
        std::size_t atPeakAsked = 0;   // ...at the moment of the peak in use
        std::map<std::string, std::size_t> maxByPhase;   // the most alive while each phase ran
    };
    std::map<std::size_t, ClassStat> classStat_;
    // every live block of big_ or more: its class, the phase and the call stack of its last take, and the take's
    // number among the tracked ones (the same from run to run of one binary on one case, so a poison names it)
    std::size_t big_ = std::size_t(64) << 20;
    struct Big
    {
        std::size_t cls = 0;
        const char* phase = "";
        std::size_t seq = 0;
        void*       frames[16] = {};
        int         nFrames = 0;
    };
    std::size_t seq_ = 0;
    std::unordered_map<void*, Big> bigLive_;
    std::unordered_map<void*, Big> peakBig_;   // bigLive_ at the moment of the peak in use
    std::map<std::string, std::unordered_map<void*, Big>> peakBigByPhase_;   // ...and at each phase's own peak
    // BRAE_POOL_POISON=<phase>:<nan|big>:<ids>, ids a comma list of take numbers, a-b ranges and x<offset> sites
    // (every live block one of whose frames is that offset): at every entry to
    // <phase> from the second on (BRAE_POOL_POISON_FROM), the live blocks of those takes are filled with 0xff
    // bytes (a NaN in double and in float) or 0x7f bytes (finite and huge in both). A lifetime audit's tool.
    void readPoison()
    {
        const char* e = std::getenv("BRAE_POOL_POISON");
        if (!e) return;
        // parsed from the right: a phase name may itself hold a colon (mom:matrix)
        const std::string spec(e);
        const std::size_t b = spec.rfind(':');
        const std::size_t a = (b == std::string::npos || b == 0) ? std::string::npos : spec.rfind(':', b - 1);
        if (!stats_ || a == std::string::npos)
        {
            throw std::runtime_error("brae: BRAE_POOL_POISON=" + spec + " needs BRAE_POOL_STATS=1 and the form "
                                     "<phase>:<nan|big>:<ids>");
        }
        poisonPhase_ = spec.substr(0, a);
        const std::string kind = spec.substr(a + 1, b - a - 1);
        if (kind == "nan") poisonByte_ = 0xff;
        else if (kind == "big") poisonByte_ = 0x7f;
        else throw std::runtime_error("brae: BRAE_POOL_POISON sentinel '" + kind + "' is neither nan nor big");
        std::size_t i = b + 1;
        while (i < spec.size())
        {
            std::size_t j = spec.find(',', i);
            if (j == std::string::npos) j = spec.size();
            const std::string item = spec.substr(i, j - i);
            if (!item.empty() && item[0] == 'x')
            {
                poisonSites_.insert(std::stoul(item.substr(1), nullptr, 16));
                i = j + 1;
                continue;
            }
            const std::size_t dash = item.find('-');
            const std::size_t lo = std::stoul(item.substr(0, dash));
            const std::size_t hi = (dash == std::string::npos) ? lo : std::stoul(item.substr(dash + 1));
            for (std::size_t k = lo; k <= hi; ++k) poisonIds_.insert(k);
            i = j + 1;
        }
        if (const char* f = std::getenv("BRAE_POOL_POISON_FROM")) poisonFrom_ = std::stoul(f);
    }
    // a block re-taken at every iteration has a new take number each time; its call site does not change, so a
    // site (x<offset>, a frame's offset into the executable as the live lists print it) names it for good
    bool takenAtPoisonSite(const Big& b) const
    {
        if (poisonSites_.empty()) return false;
        for (int i = 0; i < b.nFrames; ++i)
        {
            Dl_info info;
            if (!dladdr(b.frames[i], &info) || !info.dli_fbase) continue;
            const unsigned long off = static_cast<unsigned long>(
                reinterpret_cast<char*>(b.frames[i]) - reinterpret_cast<char*>(info.dli_fbase));
            if (poisonSites_.count(off)) return true;
        }
        return false;
    }
    std::map<const void*, std::function<void(const char*)>> census_;
    std::set<unsigned long> poisonSites_;
    std::string poisonPhase_;
    int poisonByte_ = 0xff;
    std::set<std::size_t> poisonIds_;
    unsigned long poisonFrom_ = 2;
    unsigned long poisonEntries_ = 0;
    bool enabled_;
    bool exact_;
    bool short_;
    bool stats_;
};
inline DevicePool& devicePool() { static DevicePool* p = new DevicePool(); return *p; }   // intentionally leaked
} // namespace detail

template <typename T>
class DeviceBuffer
{
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(std::size_t n) { resize(n); }
    explicit DeviceBuffer(const std::vector<T>& h) { resize(h.size()); copyFrom(h); }
    ~DeviceBuffer() { if (d_ && !borrowedAs_) detail::devicePool().give(d_, n_ * sizeof(T)); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& o) noexcept : d_(o.d_), n_(o.n_), borrowedAs_(o.borrowedAs_)
    {
        o.d_ = nullptr;
        o.n_ = 0;
        o.borrowedAs_ = nullptr;
    }
    DeviceBuffer& operator=(DeviceBuffer&& o)
    {
        if (this != &o)
        {
            if (borrowedAs_ && o.d_) refuseBorrowed("a move of another block into it");
            if (d_ && !borrowedAs_) detail::devicePool().give(d_, n_ * sizeof(T));
            d_ = o.d_;
            n_ = o.n_;
            borrowedAs_ = o.borrowedAs_;
            o.d_ = nullptr;
            o.n_ = 0;
            o.borrowedAs_ = nullptr;
        }
        return *this;
    }

    // A NON-OWNING VIEW of owner's block: the same pointer and length (or a range of it, below), never handed back to the pool. For a member of an
    // object whose owner is a member of the same object and outlives it by construction. Destruction, release(),
    // resize(0) and a move of an empty buffer into it DROP the view (null, size 0, nothing handed back); copyFrom, a
    // resize to another nonzero length and a move of another block into it would write or reallocate the owner's block,
    // and throw and name the view instead. A write through data() cannot be detected: the site that borrows says why
    // nothing writes through the view, and why the owner is not written, resized or released while it lives (the owner
    // is not told). `as` names the view and must outlive it (a string literal, or storage kept as long). The pool's take
    // and give are not changed.
    static DeviceBuffer borrow(
        const DeviceBuffer& owner,
        const char* as)
    {
        return borrow(owner, 0, owner.n_, as);
    }
    // the same view of count entries of owner's block from entry offset on
    static DeviceBuffer borrow(
        const DeviceBuffer& owner,
        std::size_t offset,
        std::size_t count,
        const char* as)
    {
        // a null name would make the view an owner, its destruction a second give of the owner's block
        if (as == nullptr) throw std::runtime_error("brae: DeviceBuffer::borrow without a name for the view: refused");
        if (owner.d_ == nullptr || owner.n_ == 0)
            throw std::runtime_error(std::string("brae: the borrowed device buffer ") + as + " would view an empty buffer: refused");
        if (offset > owner.n_ || count > owner.n_ - offset)
            throw std::runtime_error(std::string("brae: the borrowed device buffer ") + as + " would view entries " + std::to_string(offset)
                                     + " to " + std::to_string(offset) + " + " + std::to_string(count) + " of a buffer of "
                                     + std::to_string(owner.n_) + ": refused");
        DeviceBuffer b;
        b.d_ = owner.d_ + offset;
        b.n_ = count;
        b.borrowedAs_ = as;
        return b;
    }
    bool borrowed() const { return borrowedAs_ != nullptr; }

    // the block back to the pool, or a view dropped; the buffer is then empty
    void release() { resize(0); }

    void resize(std::size_t n)
    {
        if (n == n_) return;
        if (borrowedAs_ && n != 0) refuseBorrowed("a resize to another length");
        if (d_ && !borrowedAs_) detail::devicePool().give(d_, n_ * sizeof(T));   // return OLD block (OLD n_) to the pool
        n_ = n;
        d_ = nullptr;
        borrowedAs_ = nullptr;
        if (n_) d_ = static_cast<T*>(detail::devicePool().take(n_ * sizeof(T)));
    }
    void copyFrom(const std::vector<T>& h)                                // H2D
    {
        if (borrowedAs_) refuseBorrowed("copyFrom");
        if (h.size() != n_) resize(h.size());
        cudaCheck(cudaMemcpy(d_, h.data(), n_ * sizeof(T), cudaMemcpyHostToDevice), "H2D");
    }
    void copyTo(std::vector<T>& h) const                                 // D2H
    {
        h.resize(n_);
        cudaCheck(cudaMemcpy(h.data(), d_, n_ * sizeof(T), cudaMemcpyDeviceToHost), "D2H");
    }
    std::vector<T> host() const { std::vector<T> h; copyTo(h); return h; }

    T*       data()       { return d_; }
    const T* data() const { return d_; }
    std::size_t size() const { return n_; }

private:
    [[noreturn]] void refuseBorrowed(
        const char* what) const
    {
        throw std::runtime_error(std::string("brae: ") + what + " on the borrowed device buffer " + borrowedAs_
                                 + ", a view of another buffer's block (DeviceBuffer::borrow): refused rather than detached");
    }

    T*          d_ = nullptr;
    std::size_t n_ = 0;
    const char* borrowedAs_ = nullptr;   // non-null: a view made by borrow(), named
};

// SEVERAL HOST ARRAYS UP IN ONE TRANSFER: add() names each destination and its host array; flush() packs them into one
// pinned host block, copies the block to a device staging buffer once and then each slice into its destination, all
// on the thread's stream -- so every kernel or copy queued after flush() sees the new values, as after copyFrom. The
// same bytes land; nothing is computed. copyFrom is a synchronous pageable copy and a wait per array: twenty a step
// in rhoCentralFoam's mesh.update() (1.2 ms of a movingCone step). The host arrays need only live until flush(); the
// pinned block is not refilled before the last flush's copy out of it has finished.
class PackedUpload
{
public:
    PackedUpload() = default;
    PackedUpload(const PackedUpload&) = delete;
    PackedUpload& operator=(const PackedUpload&) = delete;
    ~PackedUpload()
    {
        if (done_) cudaEventDestroy(done_);
        if (host_) cudaFreeHost(host_);
    }
    void add(DeviceBuffer<scalar>& dst, const std::vector<scalar>& src) { items_.push_back({&dst, &src}); }
    void flush()
    {
        std::size_t n = 0;
        for (const Item& it : items_) n += it.src->size();
        if (n == 0)
        {
            items_.clear();
            return;
        }
        if (done_) cudaCheck(cudaEventSynchronize(done_), "packed upload: the last copy");
        if (n > cap_)
        {
            if (host_) cudaFreeHost(host_);
            host_ = nullptr;
            cudaCheck(cudaMallocHost(reinterpret_cast<void**>(&host_), n*sizeof(scalar)), "packed upload: pinned block");
            cap_ = n;
        }
        if (staging_.size() < n) staging_.resize(n);
        std::size_t off = 0;
        for (const Item& it : items_)
        {
            std::copy(it.src->begin(), it.src->end(), host_ + off);
            off += it.src->size();
        }
        cudaCheck(cudaMemcpyAsync(staging_.data(), host_, n*sizeof(scalar), cudaMemcpyHostToDevice,
                                  cudaStreamPerThread), "packed upload: H2D");
        off = 0;
        for (const Item& it : items_)
        {
            const std::size_t m = it.src->size();
            if (it.dst->size() != m) it.dst->resize(m);
            if (m)
                cudaCheck(cudaMemcpyAsync(it.dst->data(), staging_.data() + off, m*sizeof(scalar),
                                          cudaMemcpyDeviceToDevice, cudaStreamPerThread), "packed upload: D2D");
            off += m;
        }
        if (!done_) cudaCheck(cudaEventCreateWithFlags(&done_, cudaEventDisableTiming), "packed upload: event");
        cudaCheck(cudaEventRecord(done_, cudaStreamPerThread), "packed upload: record");
        items_.clear();
    }

private:
    struct Item
    {
        DeviceBuffer<scalar>* dst;
        const std::vector<scalar>* src;
    };
    std::vector<Item> items_;
    scalar* host_ = nullptr;
    std::size_t cap_ = 0;
    DeviceBuffer<scalar> staging_;
    cudaEvent_t done_ = nullptr;
};

} // namespace brae
