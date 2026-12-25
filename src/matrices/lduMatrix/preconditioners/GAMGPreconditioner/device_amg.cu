// Device AMG preconditioner: host agglomeration (static) + device Galerkin and V-cycle smoothing.
// Used by deviceAMGPCG. Feature flags live in one BRAE_AMG_* block at the top of the anonymous namespace.
#include "device_amg.cuh"
#include <unistd.h>
#include "inter_phase_time.cuh"
#include "device_blas.cuh"
#include "device_ldu.cuh"       // deviceParallelAmul (halo-coupled matvec) for the distributed whole-loop graph PCG
#include "device_halo.cuh"      // DeviceHalo + its DeviceReducer (on-stream NVSHMEM reduce)
#include "device_amg_detail.cuh"  // shared inline primitives: safeDiag/warpReduceSum/blockDot + env-flag readers + AMG constants
#include "device_amg_coarse.cuh"  // deviceCoarsePCG/JacobiSingleBlock (internal coarse solvers, defined in device_amg_coarse.cu)
#include "amg_kernels.cuh"        // mixed-precision V-cycle template kernels (zeroT/smoothT/residualT/gsColorT/restrictT/prolongT)
#include "device_amg_internal.cuh"// shared AMG-core infra: LduF/lduF/cast_ (FP32 stack), Coloring/greedyColor/gsSweep, gsScaleInvK
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <algorithm>
#include <utility>
#include <stdexcept>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <map>
#include <unordered_map>
#include <vector>
#include <mutex>
#include <optional>

namespace cg = cooperative_groups;

namespace brae {

// V-cycle entry points defined in device_amg_vcycle.cu (external linkage); the PCG drivers below call them.
void vcycleAt(int g, AMGData& amg, const DeviceLduView& Ag, const DeviceBuffer<scalar>& bg, DeviceBuffer<scalar>& xg);
void vcycleAtF(int g, AMGData& amg, const DeviceLduView& topoG, const LduF& Ag, const float* bg, float* xg);
void amgCastFP32(AMGData& amg, const DeviceLduView& A);

AMGGraphCache::~AMGGraphCache()
{
    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
}

PCGGraphCache::~PCGGraphCache()
{
    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
}

namespace {
// General Galerkin RAP scatter (BRAE_AMG_SA): A_c[dst] += w * A_fine[src] over a precomputed triple list.
// srcKind/dstKind: 0=diag 1=upper 2=lower. One thread per triple into the zeroed coarse LDU; the SA twin of galDiagK/galFaceK.
__global__
void rapScatterK(
    int nT,
    const label* __restrict__ srcKind,
    const label* __restrict__ srcIdx,
    const scalar* __restrict__ w,
    const label* __restrict__ dstKind,
    const label* __restrict__ dstIdx,
    const scalar* __restrict__ fineDiag,
    const scalar* __restrict__ fineUp,
    const scalar* __restrict__ fineLo,
    scalar* __restrict__ cDiag,
    scalar* __restrict__ cUp,
    scalar* __restrict__ cLo)
{
    const int t = blockIdx.x*blockDim.x + threadIdx.x;
    if (t >= nT) return;
    const int sk = srcKind[t], si = srcIdx[t];
    const scalar src = (sk==0) ? fineDiag[si] : (sk==1) ? fineUp[si] : fineLo[si];
    const scalar v = w[t]*src;
    const int dk = dstKind[t], di = dstIdx[t];
    if (dk==0) atomicAdd(&cDiag[di], v);
    else if (dk==1) atomicAdd(&cUp[di], v);
    else atomicAdd(&cLo[di], v);
}
// The same triple product in a fixed order, two launches (AMGLevel::rapStart has why two): every triple's
// product, a thread a triple...
__global__
void rapTermsK(
    int nT,
    const label* __restrict__ srcKind,
    const label* __restrict__ srcIdx,
    const scalar* __restrict__ w,
    const scalar* __restrict__ fineDiag,
    const scalar* __restrict__ fineUp,
    const scalar* __restrict__ fineLo,
    scalar* __restrict__ term)
{
    const int t = blockIdx.x*blockDim.x + threadIdx.x;
    if (t >= nT) return;
    const int sk = srcKind[t];
    const int si = srcIdx[t];
    const scalar src = (sk == 0) ? fineDiag[si] : (sk == 1) ? fineUp[si] : fineLo[si];
    term[t] = w[t]*src;
}

// ...then each coarse entry's run of them added in order, a thread an entry: nCoarse diagonals, then the upper
// and the lower faces. amgSaFixedOrder put a destination's triples next to one another. Writes every entry, so
// the coarse matrix needs no zeroing first.
__global__
void rapSumK(
    int nDest,
    int nCoarse,
    int nCoarseFaces,
    int reversed,
    const label* __restrict__ start,
    const scalar* __restrict__ term,
    scalar* __restrict__ cDiag,
    scalar* __restrict__ cUp,
    scalar* __restrict__ cLo)
{
    const int d = blockIdx.x*blockDim.x + threadIdx.x;
    if (d >= nDest) return;
    const int lo = start[d];
    const int hi = start[d + 1];
    scalar acc = 0;
    for (int j = 0; j < hi - lo; ++j)
    {
        acc += term[reversed ? hi - 1 - j : lo + j];
    }
    if (d < nCoarse)
    {
        cDiag[d] = acc;
    }
    else if (d < nCoarse + nCoarseFaces)
    {
        cUp[d - nCoarse] = acc;
    }
    else
    {
        cLo[d - nCoarse - nCoarseFaces] = acc;
    }
}
// Injection Galerkin (default path): coarse LDU from fine diag/upper/lower via faceRestrict/faceFlip.
//
// DETERMINISM. These used to SCATTER with atomicAdd -- cDiag[map[c]] += fineDiag[c] and
// cUp[fr[f]] += up[f] -- and the contention is heavy by construction: agglomeration exists precisely to
// map many fine entities onto one coarse entity. The summation order was therefore whatever order the
// blocks happened to finish in, so the COARSE OPERATOR itself differed bit-for-bit between two runs of
// the same binary on the same case. That changes the preconditioner, which changes the Krylov path,
// which stops the pressure solve at a different iterate. Measured on pitzDaily/kEpsilon: two identical
// 1-iteration runs already disagreed by 1.9e-8, growing to 1.6e-6 by iteration 2, 1.4e-3 by 5 and
// 3.6e-2 by 20 -- the SIMPLE loop amplifies the seed.
//
// The cure is to GATHER instead. The agglomeration is static for the life of the mesh (that is why the
// AMG hierarchy can be cached at all), so the inverse maps -- which fine cells feed a coarse cell, which
// fine faces feed a coarse face -- are built once on the host as CSR lists and reused by every solve.
// One thread per COARSE entity then sums its own contributions in ascending fine index, a fixed order,
// and WRITES the result rather than accumulating into it. That also removes the need to pre-zero the
// coarse arrays on this path.
//
// Cost: three label arrays per level, built once. No per-solve work is added.
__global__
void galDiagGatherK(
    int nCoarse,
    const label* __restrict__ cellStart,   // [nCoarse+1] into cellList
    const label* __restrict__ cellList,    // fine cells feeding this coarse cell, ascending
    const label* __restrict__ dfaceStart,  // [nCoarse+1] into dfaceList
    const label* __restrict__ dfaceList,   // fine faces INTERNAL to this agglomerate (faceRestrict < 0)
    const scalar* __restrict__ fineDiag,
    const scalar* __restrict__ up,
    const scalar* __restrict__ lo,
    scalar* __restrict__ cDiag)
{
    const int ci = blockIdx.x*blockDim.x + threadIdx.x;
    if (ci >= nCoarse) return;
    scalar s = 0.0;
    for (label k = cellStart[ci]; k < cellStart[ci+1]; ++k) s += fineDiag[cellList[k]];
    // A face interior to an agglomerate contributes both its off-diagonals to the coarse DIAGONAL.
    for (label k = dfaceStart[ci]; k < dfaceStart[ci+1]; ++k)
    {
        const label f = dfaceList[k];
        s += up[f] + lo[f];
    }
    cDiag[ci] = s;
}
__global__
void galFaceGatherK(
    int nCoarseFaces,
    const label* __restrict__ faceStart,   // [nCoarseFaces+1] into faceList/faceFlipList
    const label* __restrict__ faceList,    // fine faces feeding this coarse face, ascending
    const label* __restrict__ faceFlipList,
    const scalar* __restrict__ up,
    const scalar* __restrict__ lo,
    scalar* __restrict__ cUp,
    scalar* __restrict__ cLo)
{
    const int cf = blockIdx.x*blockDim.x + threadIdx.x;
    if (cf >= nCoarseFaces) return;
    scalar u = 0.0, l = 0.0;
    for (label k = faceStart[cf]; k < faceStart[cf+1]; ++k)
    {
        const label f = faceList[k];
        // flip means the fine face's owner/neighbour orientation is reversed relative to the coarse
        // face's, so upper and lower swap -- exactly as the scatter version did.
        if (!faceFlipList[k]) { u += up[f]; l += lo[f]; }
        else                  { u += lo[f]; l += up[f]; }
    }
    cUp[cf] = u;
    cLo[cf] = l;
}
// ...for a fine matrix with ONE off-diagonal (upper and lower the same buffer): the flip picks between two equal
// values, so the coarse face's sum is galFaceGatherK's u term for term, and its l is the same sum again
__global__
void galFaceGatherSymK(
    int nCoarseFaces,
    const label* __restrict__ faceStart,
    const label* __restrict__ faceList,
    const scalar* __restrict__ off,
    scalar* __restrict__ cOff)
{
    const int cf = blockIdx.x*blockDim.x + threadIdx.x;
    if (cf >= nCoarseFaces) return;
    scalar u = 0.0;
    for (label k = faceStart[cf]; k < faceStart[cf+1]; ++k)
    {
        u += off[faceList[k]];
    }
    cOff[cf] = u;
}


} // namespace



namespace {

// Invert map/faceRestrict into the CSR gather lists the deterministic Galerkin kernels read.
//
// Counting sort, so each coarse entity's list comes out in ASCENDING fine index -- a fixed traversal
// order, which is the whole point. Runs once per level at hierarchy build; the AMG cache stores the
// agglomeration this is derived from, so a cached hierarchy rebuilds these for free.
template <class AgglomT>
void buildGalerkinGather(
    AMGLevel& L,
    const AgglomT& a,
    int nFine,
    bool keepFlips = true)
{
    const int nC = a.nCoarse, nCF = a.nCoarseFaces;
    const int nFaces = static_cast<int>(a.faceRestrict.size());

    // coarse cell <- fine cells
    std::vector<label> cs(nC + 1, 0), cl(nFine);
    for (int c = 0; c < nFine; ++c) ++cs[a.map[c] + 1];
    for (int i = 0; i < nC; ++i) cs[i+1] += cs[i];
    {
        std::vector<label> at(cs.begin(), cs.end() - 1);
        for (int c = 0; c < nFine; ++c) cl[at[a.map[c]]++] = c;
    }

    // coarse cell <- fine faces interior to the agglomerate (faceRestrict < 0), and
    // coarse face  <- fine faces (faceRestrict >= 0), with the flip carried alongside.
    std::vector<label> ds(nC + 1, 0), fs(nCF + 1, 0);
    for (int f = 0; f < nFaces; ++f)
    {
        const label cf = a.faceRestrict[f];
        if (cf >= 0) ++fs[cf + 1];
        else         ++ds[(-1 - cf) + 1];
    }
    for (int i = 0; i < nC;  ++i) ds[i+1] += ds[i];
    for (int i = 0; i < nCF; ++i) fs[i+1] += fs[i];

    std::vector<label> dl(ds[nC]), fl(fs[nCF]), ff(fs[nCF]);
    {
        std::vector<label> dat(ds.begin(), ds.end() - 1), fat(fs.begin(), fs.end() - 1);
        for (int f = 0; f < nFaces; ++f)
        {
            const label cf = a.faceRestrict[f];
            if (cf >= 0)
            {
                const label k = fat[cf]++;
                fl[k] = f;
                ff[k] = a.faceFlip[f];
            }
            else dl[dat[-1 - cf]++] = f;
        }
    }

    L.galCellStart.copyFrom(cs);   L.galCellList.copyFrom(cl);
    L.galDFaceStart.copyFrom(ds);  L.galDFaceList.copyFrom(dl);
    L.galFaceStart.copyFrom(fs);   L.galFaceList.copyFrom(fl);
    // a hierarchy built for one off-diagonal (AMGBuildLean::symmetric): its gather never reads the flips
    if (keepFlips) L.galFaceFlipList.copyFrom(ff);
}

// THE BUILD'S PARAMETERS, read in ONE place: buildAMG and agglomerate take them from here, and so does the
// disk cache's signature (amgHierarchySignature) -- a hierarchy built under another value is another hierarchy.
// INSTRUMENT (BRAE_AMG_COARSE_DUMP=<dir>): the coarsest grid's matrix, dense and row-major at 17 digits, for the
// coarse-solve benchmark (tests/bench_amg_coarse_solve.cu); the first BRAE_AMG_COARSE_DUMP_MAX (4) a process.
static void dumpCoarsestForBenchmark(
    const DeviceLduView& cv)
{
    static const char* dir = std::getenv("BRAE_AMG_COARSE_DUMP");
    if (!dir) return;
    static int written = 0;
    static const int most = std::getenv("BRAE_AMG_COARSE_DUMP_MAX") ? std::atoi(std::getenv("BRAE_AMG_COARSE_DUMP_MAX")) : 4;
    if (written >= most) return;
    const int n = cv.nCells;
    const int nf = cv.nInternalFaces;
    std::vector<scalar> diag(n), upper(nf), lower(nf);
    std::vector<label> owner(nf), nei(nf);
    cudaCheck(cudaDeviceSynchronize(), "coarse dump sync");
    cudaCheck(cudaMemcpy(diag.data(), cv.diag, n*sizeof(scalar), cudaMemcpyDeviceToHost), "coarse dump diag");
    if (nf > 0)
    {
        cudaCheck(cudaMemcpy(upper.data(), cv.upper, nf*sizeof(scalar), cudaMemcpyDeviceToHost), "coarse dump upper");
        cudaCheck(cudaMemcpy(lower.data(), cv.lower, nf*sizeof(scalar), cudaMemcpyDeviceToHost), "coarse dump lower");
        cudaCheck(cudaMemcpy(owner.data(), cv.owner, nf*sizeof(label), cudaMemcpyDeviceToHost), "coarse dump owner");
        cudaCheck(cudaMemcpy(nei.data(), cv.nei, nf*sizeof(label), cudaMemcpyDeviceToHost), "coarse dump nei");
    }
    std::vector<scalar> dense(static_cast<std::size_t>(n)*n, 0.0);
    for (int c = 0; c < n; ++c) dense[static_cast<std::size_t>(c)*n + c] = diag[c];
    for (int f = 0; f < nf; ++f)
    {
        dense[static_cast<std::size_t>(owner[f])*n + nei[f]] += upper[f];
        dense[static_cast<std::size_t>(nei[f])*n + owner[f]] += lower[f];
    }
    char name[512];
    std::snprintf(name, sizeof(name), "%s/coarsest_%d_%d.txt", dir, static_cast<int>(getpid()), written);
    FILE* fp = std::fopen(name, "w");
    if (!fp) return;
    std::fprintf(fp, "%d\n", n);
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j) std::fprintf(fp, j ? " %.17g" : "%.17g", dense[static_cast<std::size_t>(i)*n + j]);
        std::fprintf(fp, "\n");
    }
    std::fclose(fp);
    std::printf("INSTRUMENT: the coarsest grid's matrix (%d cells) written to %s\n", n, name);
    ++written;
}

int amgTarget()
{
    const char* e = std::getenv("BRAE_AMG_TARGET");
    const int v = e ? std::atoi(e) : 64;
    return v > 0 ? v : 64;
}
// HOW MANY PAIRWISE PASSES MAKE A LEVEL. BRAE_AMG_MERGE=k sets it for every mesh. Unset: one, and TWO on a fine
// grid of `amgMergeSmallMeshes` cells or fewer where a solver has asked for that rule (brae_interFoam: 10,000).
// On a small mesh a level costs its kernel launches, not its cells, and a hierarchy of half the levels is the
// cheaper cycle. MEASURED 2026-10-06 with BRAE_AMG_MERGE=2 over the 42 interFoam tutorials: every mesh of 10,000
// cells or fewer 3-15% faster a step with the step count unchanged (damBreak 6.8 -> 6.0 ms, 2,268 cells: 7
// grids -> 4, 8.6 -> 9.6 iterations a solve); flat from 400,000 cells up (DTCHull 331.8 -> 335.2); and on four
// wave cases between 14,000 and 160,000 cells one more time step in thirty, a step further from serial
// OpenFOAM's count -- which is why the rule stops at 10,000 and is not the default everywhere.
int smallMeshMergeCells = 0;

}   // namespace

void amgMergeSmallMeshes(int cellsOrFewer)
{
    smallMeshMergeCells = cellsOrFewer;
}
int amgMergeFor(int nFine)
{
    const char* e = std::getenv("BRAE_AMG_MERGE");
    if (e)
    {
        const int v = std::atoi(e);
        return v > 0 ? v : 1;
    }
    return (smallMeshMergeCells > 0 && nFine <= smallMeshMergeCells) ? 2 : 1;
}

namespace {

double amgSocBeta()
{
    const char* e = std::getenv("BRAE_AMG_SOC");
    return e ? std::atof(e) : 0.0;
}

// THE COARSE FACES OF ONE AGGLOMERATION: the unique (lower, higher) coarse-cell pairs in owner-sorted order (the
// coarse SpMV needs that order), each fine face's coarse face (or -1 - cell for a face inside an agglomerate) and
// flip, and the coarse face weights (the sum of the fine ones, added in ascending fine face).
// coarseFacesBySort is how it was done: every crossing face's pair into one vector, a global sort, unique, and
// a binary search a fine face. MEASURED on damBreakWithObstacle (42k to 91k cells, a hierarchy built at 0.8 of
// the steps): 27 of the build's 38 ms a step were these two -- the sort 11.7, the searches 15.2.
// coarseFacesByBucket gives the SAME lists in linear time: the crossing faces bucketed by their lower coarse cell
// (a counting sort), each bucket -- a handful of entries -- sorted by the higher cell, a run of equal ones being
// one coarse face. Buckets in ascending lower cell and runs in ascending higher cell IS the lexicographic order
// of the pairs. The weights are added in a last pass over the fine faces in ascending order, as the sort-based
// form adds them, so the sums are the same bits.
//   BRAE_CONTROL_AMG_COARSE_FACES_SORT=1      the global sort, as before
//   BRAE_CONTROL_AMG_COARSE_FACES_CHECK=1     both, compared entry for entry
//   BRAE_CONTROL_AMG_COARSE_FACES_UNSORTED=1  a gate's CONTROL, deliberately wrong: the buckets are not sorted
void coarseFacesBySort(
    const std::vector<label>&  owner,
    const std::vector<label>&  nei,
    const std::vector<scalar>& fw,
    const std::vector<label>&  map,
    std::vector<label>&        cOwn,
    std::vector<label>&        cNei,
    std::vector<label>&        faceRestrict,
    std::vector<label>&        faceFlip,
    std::vector<scalar>&       cfw)
{
    const int nFaces = static_cast<int>(owner.size());
    std::vector<std::pair<label,label>> pr;
    pr.reserve(nFaces);
    for (int f = 0; f < nFaces; ++f)
    {
        const label co=map[owner[f]], cn=map[nei[f]];
        if (co!=cn) pr.emplace_back(std::min(co,cn), std::max(co,cn));
    }
    std::sort(pr.begin(), pr.end());
    pr.erase(std::unique(pr.begin(), pr.end()), pr.end());
    const int nCF = static_cast<int>(pr.size());
    cOwn.assign(nCF, 0);
    cNei.assign(nCF, 0);
    faceRestrict.assign(nFaces, 0);
    faceFlip.assign(nFaces, 0);
    for (int i = 0; i < nCF; ++i)
    {
        cOwn[i]=pr[i].first;
        cNei[i]=pr[i].second;
    }
    auto findCF = [&](
        label a,
        label b)
    {
        return static_cast<label>(std::lower_bound(pr.begin(), pr.end(), std::make_pair(a, b)) - pr.begin());
    };
    cfw.assign(nCF, 0.0);
    for (int f = 0; f < nFaces; ++f)
    {
        const label co=map[owner[f]], cn=map[nei[f]];
        if (co==cn)
        {
            faceRestrict[f]=-1-co;
            faceFlip[f]=0;
        }
        else
        {
            const label cf=findCF(std::min(co,cn),std::max(co,cn));
            faceRestrict[f]=cf;
            faceFlip[f]=(co>cn)?1:0;
            cfw[cf]+=fw[f];
        }
    }
}

void coarseFacesByBucket(
    const std::vector<label>&  owner,
    const std::vector<label>&  nei,
    const std::vector<scalar>& fw,
    const std::vector<label>&  map,
    label                      nCoarse,
    std::vector<label>&        cOwn,
    std::vector<label>&        cNei,
    std::vector<label>&        faceRestrict,
    std::vector<label>&        faceFlip,
    std::vector<scalar>&       cfw)
{
    static const bool unsorted = std::getenv("BRAE_CONTROL_AMG_COARSE_FACES_UNSORTED") != nullptr;
    const int nFaces = static_cast<int>(owner.size());
    faceRestrict.assign(nFaces, 0);
    faceFlip.assign(nFaces, 0);
    // the crossing faces, bucketed by their lower coarse cell
    std::vector<label> start(static_cast<std::size_t>(nCoarse) + 1, 0);
    for (int f = 0; f < nFaces; ++f)
    {
        const label co = map[owner[f]];
        const label cn = map[nei[f]];
        if (co != cn) ++start[std::min(co, cn) + 1];
    }
    for (label c = 0; c < nCoarse; ++c)
    {
        start[c + 1] += start[c];
    }
    const label nCross = start[nCoarse];
    // an entry: the higher coarse cell and the fine face
    std::vector<std::pair<label,label>> entry(static_cast<std::size_t>(nCross));
    {
        std::vector<label> at(start.begin(), start.end() - 1);
        for (int f = 0; f < nFaces; ++f)
        {
            const label co = map[owner[f]];
            const label cn = map[nei[f]];
            if (co != cn) entry[at[std::min(co, cn)]++] = std::make_pair(std::max(co, cn), static_cast<label>(f));
        }
    }
    cOwn.clear();
    cNei.clear();
    cOwn.reserve(static_cast<std::size_t>(nCross));
    cNei.reserve(static_cast<std::size_t>(nCross));
    for (label c = 0; c < nCoarse; ++c)
    {
        const auto b = entry.begin() + start[c];
        const auto e = entry.begin() + start[c + 1];
        if (!unsorted) std::sort(b, e);
        label last = -1;
        for (auto it = b; it != e; ++it)
        {
            if (it->first != last)
            {
                last = it->first;
                cOwn.push_back(c);
                cNei.push_back(last);
            }
            faceRestrict[it->second] = static_cast<label>(cOwn.size()) - 1;
        }
    }
    // the faces inside an agglomerate, the flips, and the weights in ascending fine face
    cfw.assign(cOwn.size(), 0.0);
    for (int f = 0; f < nFaces; ++f)
    {
        const label co = map[owner[f]];
        const label cn = map[nei[f]];
        if (co == cn)
        {
            faceRestrict[f] = -1 - co;
            faceFlip[f] = 0;
        }
        else
        {
            faceFlip[f] = (co > cn) ? 1 : 0;
            cfw[faceRestrict[f]] += fw[f];
        }
    }
}

// One pairwise agglomeration step (host): merge cells of a grid (owner/nei/faceWeights, nC cells) into a coarse
// grid. Returns the cell->coarse map, the coarse addressing (cOwn/cNei + gather starts), the face restriction,
// and the carried coarse face weights (sum of the agglomerated fine face weights) for the NEXT level.
struct Agglom
{
    int nCoarse = 0, nCoarseFaces = 0;
    std::vector<label> map, cOwn, cNei, cOS, cLS, cLosort, faceRestrict, faceFlip;
    std::vector<scalar> coarseFaceWeights;
};
Agglom agglomerate(
    const std::vector<label>& owner,
    const std::vector<label>& nei,
    const std::vector<scalar>& fw,
    int nC)
{
    // BRAE_INTER_PHASE_TIME: a level's agglomeration part by part (summed over the levels of a build)
    std::optional<interPhase::Nested> part;
    part.emplace("hierarchy: the cells' faces and the pairwise matching (host)");
    const int nFaces = static_cast<int>(owner.size());
    std::vector<label> nNbr(nC, 0);
    for (int f = 0; f < nFaces; ++f)
    {
        nNbr[owner[f]]++;
        nNbr[nei[f]]++;
    }
    std::vector<label> off(nC+1, 0);
    for (int c = 0; c < nC; ++c)
        off[c+1]=off[c]+nNbr[c];
    std::vector<label> cellFaces(off[nC]);
    std::fill(nNbr.begin(), nNbr.end(), 0);
    for (int f = 0; f < nFaces; ++f)
    {
        cellFaces[off[owner[f]]+nNbr[owner[f]]++]=f;
        cellFaces[off[nei[f]]+nNbr[nei[f]]++]=f;
    }
    // Optional strength-of-connection filter (BRAE_AMG_SOC=beta; 0 disables). A face is strong when
    // fw[f] >= beta*sqrt(D[o]*D[m]), D = row-sum of fw; matching only strong faces gives semi-coarsening along
    // the strong direction on anisotropic meshes (sweet spot beta~0.05).
    static const scalar socBeta = amgSocBeta();
    std::vector<scalar> D;
    if (socBeta > 0.0)
    {
        D.assign(nC, 0.0);
        for (int f = 0; f < nFaces; ++f)
        {
            D[owner[f]] += fw[f];
            D[nei[f]] += fw[f];
        }
    }
    auto strongF = [&](label f){ return socBeta <= 0.0 || fw[f] >= socBeta*std::sqrt(D[owner[f]]*D[nei[f]]); };
    std::vector<label> map(nC, -1);
    label nCoarse = 0;
    for (int c = 0; c < nC; ++c)
    {
        if (map[c] >= 0) continue;
        int mf = -1;
        scalar mw = -1e300;
        for (label o = off[c]; o < off[c+1]; ++o)
        {
            const label f = cellFaces[o];
            if (map[owner[f]]<0 && map[nei[f]]<0 && strongF(f) && fw[f]>mw)
            {
                mf=f;
                mw=fw[f];
            }
        }
        if (mf >= 0)
        {
            map[owner[mf]]=nCoarse;
            map[nei[mf]]=nCoarse;
            ++nCoarse;
        }
        else
        {
            int cm=-1;
            scalar cmw=-1e300;
            for (label o=off[c]; o<off[c+1]; ++o)
            {
                const label f=cellFaces[o];
                if (fw[f]>cmw)
                {
                    cm=f;
                    cmw=fw[f];
                }
            }
            if (cm>=0) map[c]=std::max(map[owner[cm]], map[nei[cm]]);
        }
    }
    for (int c = 0; c < nC; ++c)
        if (map[c] < 0) map[c] = nCoarse++;
    // Coarse-face dedup: unique (min,max) coarse-cell pairs in owner-sorted order (the coarse SpMV requires it).
    // sort+unique on a flat vector rather than a std::map: same ordering, cache-friendly, lookups are a binary search.
    part.emplace("hierarchy: the coarse faces and each face's coarse face (host)");
    std::vector<label> cOwn, cNei, faceRestrict, faceFlip;
    std::vector<scalar> cfw;
    static const bool bySort = std::getenv("BRAE_CONTROL_AMG_COARSE_FACES_SORT") != nullptr;
    static const bool checkBoth = std::getenv("BRAE_CONTROL_AMG_COARSE_FACES_CHECK") != nullptr;
    if (bySort)
    {
        static bool said = false;
        if (!said)
        {
            said = true;
            std::printf("  *** CONTROL: the AMG hierarchy's coarse faces are found by the global sort, as before "
                        "(BRAE_CONTROL_AMG_COARSE_FACES_SORT). ***\n");
        }
        coarseFacesBySort(owner, nei, fw, map, cOwn, cNei, faceRestrict, faceFlip, cfw);
    }
    else
    {
        coarseFacesByBucket(owner, nei, fw, map, nCoarse, cOwn, cNei, faceRestrict, faceFlip, cfw);
        if (checkBoth)
        {
            std::vector<label> sOwn, sNei, sRestrict, sFlip;
            std::vector<scalar> sW;
            coarseFacesBySort(owner, nei, fw, map, sOwn, sNei, sRestrict, sFlip, sW);
            const char* what = sOwn != cOwn || sNei != cNei ? "the coarse faces"
                             : sRestrict != faceRestrict ? "a fine face's coarse face"
                             : sFlip != faceFlip ? "a fine face's flip"
                             : sW.size() != cfw.size()
                            || (!sW.empty() && std::memcmp(sW.data(), cfw.data(), sW.size()*sizeof(scalar)) != 0)
                             ? "the coarse face weights" : nullptr;
            if (what)
            {
                throw std::runtime_error(
                    std::string("brae buildAMG: BRAE_CONTROL_AMG_COARSE_FACES_CHECK: ") + what
                    + " from the buckets are not the ones the global sort gives.");
            }
        }
    }
    part.emplace("hierarchy: the coarse gather lists (host)");
    const int nCF = static_cast<int>(cOwn.size());
    std::vector<label> cOS(nCoarse+1,0), cLS(nCoarse+1,0), cLosort(nCF);
    for (int f=0;f<nCF;++f)
    {
        cOS[cOwn[f]+1]++;
        cLS[cNei[f]+1]++;
    }
    for (int c=0;c<nCoarse;++c)
    {
        cOS[c+1]+=cOS[c];
        cLS[c+1]+=cLS[c];
    }
    {
        std::vector<label> pos(cLS.begin(),cLS.end());
        for (int f=0;f<nCF;++f)
            cLosort[pos[cNei[f]]++]=f;
    }
    Agglom a;
    a.nCoarse=static_cast<int>(nCoarse);
    a.nCoarseFaces=nCF;
    a.map=std::move(map);
    a.cOwn=std::move(cOwn);
    a.cNei=std::move(cNei);
    a.cOS=std::move(cOS);
    a.cLS=std::move(cLS);
    a.cLosort=std::move(cLosort);
    a.faceRestrict=std::move(faceRestrict);
    a.faceFlip=std::move(faceFlip);
    a.coarseFaceWeights=std::move(cfw);
    return a;
}

} // namespace  (greedyColor needs EXTERNAL linkage -- the standalone GS solver in device_amg_gauss_seidel.cu reuses it)

// Greedy cell coloring (host): give each cell the smallest color unused by any of its face-neighbours, so same-color
// cells never share a face. Returns the cells reordered by color (CSR) + the per-color offsets. Typically ~4-6
// colors on a 2D mesh, ~8-12 in 3D. Feeds the multicolor Gauss-Seidel smoother (one parallel sweep per color).
Coloring greedyColor(
    const std::vector<label>& owner,
    const std::vector<label>& nei,
    int nC)
{
    const int nFaces = static_cast<int>(owner.size());
    std::vector<label> nNbr(nC,0);
    for (int f=0;f<nFaces;++f)
    {
        nNbr[owner[f]]++;
        nNbr[nei[f]]++;
    }
    std::vector<label> off(nC+1,0);
    for (int c=0;c<nC;++c)
        off[c+1]=off[c]+nNbr[c];
    std::vector<label> adj(off[nC]);
    std::fill(nNbr.begin(),nNbr.end(),0);
    for (int f=0;f<nFaces;++f)
    {
        adj[off[owner[f]]+nNbr[owner[f]]++]=nei[f];
        adj[off[nei[f]]+nNbr[nei[f]]++]=owner[f];
    }
    std::vector<label> color(nC,-1);
    int nColors=0;
    std::vector<char> used;
    for (int c=0;c<nC;++c)
    {
        used.assign(nColors+1,0);
        for (label o=off[c]; o<off[c+1]; ++o)
        {
            const label nb=adj[o];
            if (color[nb]>=0)
            {
                if (color[nb]>=(int)used.size()) used.resize(color[nb]+1,0);
                used[color[nb]]=1;
            }
        }
        int col=0;
        while (col<(int)used.size() && used[col])
            ++col;
        color[c]=col;
        if (col+1>nColors) nColors=col+1;
    }
    std::vector<label> start(nColors+1,0);
    for (int c=0;c<nC;++c)
        start[color[c]+1]++;
    for (int k=0;k<nColors;++k)
        start[k+1]+=start[k];
    std::vector<label> cells(nC);
    std::vector<label> pos(start.begin(),start.end());
    for (int c=0;c<nC;++c)
        cells[pos[color[c]]++]=c;
    return {nColors, std::move(cells), std::move(start)};
}

namespace {  // resume internal-linkage AMG-build helpers
// Smoothed-aggregation host build (BRAE_AMG_SA), a port of the reference GAMG smoothed-aggregation build.
// The smoothed prolongator P = (I - omega D^-1 A) P_tent and the general Galerkin A_c = P^T A P depend on the
// matrix VALUES, but the hierarchy is built once at setup from only the GRAPH + face weights (|Sf|). So P is shaped
// from a fixed geometric proxy, the graph-Laplacian (diag = row-sum of |Sf|, off-diag = -|Sf|), whose zero interior
// row sums let the smoothed P interpolate the constant near-null-space exactly. Each coarser proxy level is the RAP
// of the one above; P is then fixed, and only the coarse OPERATOR VALUES are re-evaluated from the real fine matrix
// each SIMPLE step via a precomputed RAP scatter (device, outside the captured V-cycle graph).
struct HostLdu
{
    int nCells = 0;
    std::vector<label>  lowerAddr, upperAddr;                  // owner / neighbour per face
    std::vector<scalar> diag, lower, upper;
    int numFaces() const { return static_cast<int>(upperAddr.size()); }
    void spmv(const std::vector<scalar>& x, std::vector<scalar>& y) const
    {
        y.assign(nCells, 0.0);
        for (int c = 0; c < nCells; ++c) y[c] = diag[c]*x[c];
        for (int f = 0; f < numFaces(); ++f)
        {
            y[lowerAddr[f]] += upper[f]*x[upperAddr[f]];
            y[upperAddr[f]] += lower[f]*x[lowerAddr[f]];
        }
    }
};
// Geometric graph-Laplacian proxy from (owner,nei,faceWeights), the fixed stand-in for the fine pressure matrix.
HostLdu proxyLaplacian(
    const std::vector<label>& owner,
    const std::vector<label>& nei,
    const std::vector<scalar>& fw,
    int n)
{
    HostLdu A;
    A.nCells = n;
    const int nF = static_cast<int>(owner.size());
    A.lowerAddr = owner;
    A.upperAddr = nei;
    A.upper.assign(nF, 0.0);
    A.lower.assign(nF, 0.0);
    A.diag.assign(n, 0.0);
    for (int f = 0; f < nF; ++f)
    {
        A.upper[f] = -fw[f];
        A.lower[f] = -fw[f];
        A.diag[owner[f]] += fw[f];
        A.diag[nei[f]] += fw[f];
    }
    for (int c = 0; c < n; ++c)
        if (!(A.diag[c] > 0.0)) A.diag[c] = 1.0;   // guard isolated cell
    return A;
}
// Spectral radius of D^-1 A (power iteration) for the smoother damping omega = 4/(3 lambda). Ports the reference
// estimateSpectralRadius.
scalar hostSpectralRadius(
    const HostLdu& A,
    int iters = 15)
{
    const int n = A.nCells;
    if (n == 0) return 1.0;
    std::vector<scalar> x(n), y;
    for (int i = 0; i < n; ++i)
        x[i] = 1.0 + 0.1*(i % 7);
    scalar lambda = 1.0;
    for (int it = 0; it < iters; ++it)
    {
        A.spmv(x, y);
        scalar nz = 0.0, nx = 0.0;
        std::vector<scalar> z(n);
        for (int i = 0; i < n; ++i)
        {
            z[i] = y[i]/A.diag[i];
            nz += z[i]*z[i];
            nx += x[i]*x[i];
        }
        if (nx <= 0.0 || nz <= 0.0) break;
        lambda = std::sqrt(nz/nx);
        const scalar inv = 1.0/std::sqrt(nz);
        for (int i = 0; i < n; ++i)
            x[i] = z[i]*inv;
    }
    return (lambda > 0.0) ? lambda : 1.0;
}
// Greedy compact aggregation (Vanek-Mandel-Brezina SA), a port of the reference aggregateCompact: grow each
// aggregate as a seed + its free neighbours (~3^d cells). Compact aggregates keep the smoothed A_c = P^T A P stencil
// bounded per level, unlike chained pairwise aggregates. beta = strength-of-connection filter (0 = off).
// Returns the tentative prolongator as a fine->coarse map + the coarse count.
struct CompactAgg
{
    std::vector<label> map;
    int nCoarse = 0;
};
CompactAgg aggregateCompact(
    const HostLdu& A,
    double beta)
{
    const int n = A.nCells, nF = A.numFaces();
    std::vector<int> off(n+1, 0);
    for (int f = 0; f < nF; ++f)
    {
        ++off[A.lowerAddr[f]+1];
        ++off[A.upperAddr[f]+1];
    }
    for (int c = 1; c <= n; ++c)
        off[c] += off[c-1];
    std::vector<int> adj(2*nF);
    std::vector<scalar> adjS(2*nF);
    std::vector<int> cur = off;
    for (int f = 0; f < nF; ++f)
    {
        const int o = A.lowerAddr[f], m = A.upperAddr[f];
        const scalar s = std::max(std::fabs(A.upper[f]), std::fabs(A.lower[f]));
        const int ko = cur[o]++;
        adj[ko] = m;
        adjS[ko] = s;
        const int km = cur[m]++;
        adj[km] = o;
        adjS[km] = s;
    }
    std::vector<unsigned char> strong(2*nF, 1);
    if (beta > 0.0)
        for (int c = 0; c < n; ++c)
            for (int k = off[c]; k < off[c+1]; ++k)
            {
                const int j = adj[k];
                const scalar thr = beta*std::sqrt(std::fabs(A.diag[c])*std::fabs(A.diag[j]));
                strong[k] = (adjS[k] >= thr) ? 1 : 0;
            }
    CompactAgg agg;
    agg.map.assign(n, -1);
    auto f2c = [&](int c) -> label& { return agg.map[c]; };
    for (int c = 0; c < n; ++c)                               // phase 1: seed + STRONG free neighbours
    {
        if (f2c(c) != -1) continue;
        bool allFree = true;
        for (int k = off[c]; k < off[c+1]; ++k)
            if (strong[k] && f2c(adj[k]) != -1)
            {
                allFree = false;
                break;
            }
        if (!allFree) continue;
        const int cc = agg.nCoarse++;
        f2c(c) = cc;
        for (int k = off[c]; k < off[c+1]; ++k)
            if (strong[k]) f2c(adj[k]) = cc;
    }
    for (int c = 0; c < n; ++c)                               // phase 2: attach to strongest STRONG aggregate
    {
        if (f2c(c) != -1) continue;
        int best = -1;
        scalar bestS = -1.0;
        for (int k = off[c]; k < off[c+1]; ++k)
        {
            if (!strong[k]) continue;
            const int g = f2c(adj[k]);
            if (g == -1) continue;
            if (adjS[k] > bestS)
            {
                bestS = adjS[k];
                best = g;
            }
        }
        if (best != -1) f2c(c) = best;
    }
    for (int c = 0; c < n; ++c)                               // phase 3: leftover seeds + STRONG free neighbours
    {
        if (f2c(c) != -1) continue;
        const int cc = agg.nCoarse++;
        f2c(c) = cc;
        for (int k = off[c]; k < off[c+1]; ++k)
            if (strong[k] && f2c(adj[k]) == -1) f2c(adj[k]) = cc;
    }
    return agg;
}
// Sparse smoothed prolongator P=(I-omega D^-1 A)P_tent (CSR by fine row). map = tentative 0/1 aggregation (each fine
// cell -> one coarse cell). Faithful to the reference buildSmoothedProlongator (filterBeta omitted).
struct HostP
{
    int nFine = 0, nCoarse = 0;
    std::vector<label> rowPtr, col;
    std::vector<scalar> val;
};
HostP buildSmoothedP(
    const HostLdu& A,
    const std::vector<label>& map,
    int nCoarse)
{
    const int nF = A.nCells, nFaces = A.numFaces();
    const scalar lambda = hostSpectralRadius(A), omega = 4.0/(3.0*lambda);
    std::vector<int> off(nF+1, 0);
    for (int f = 0; f < nFaces; ++f)
    {
        ++off[A.lowerAddr[f]+1];
        ++off[A.upperAddr[f]+1];
    }
    for (int c = 1; c <= nF; ++c)
        off[c] += off[c-1];
    std::vector<int> adjOther(2*nFaces);
    std::vector<scalar> adjA(2*nFaces);
    std::vector<int> cur = off;
    for (int f = 0; f < nFaces; ++f)
    {
        const int o = A.lowerAddr[f], nb = A.upperAddr[f];
        adjOther[cur[o]] = nb;
        adjA[cur[o]] = A.upper[f];
        ++cur[o];
        adjOther[cur[nb]] = o;
        adjA[cur[nb]] = A.lower[f];
        ++cur[nb];
    }
    HostP P;
    P.nFine = nF;
    P.nCoarse = nCoarse;
    P.rowPtr.assign(nF+1, 0);
    for (int f = 0; f < nF; ++f)
    {
        std::map<int, scalar> row;                            // coarse col -> value
        const scalar s = omega/A.diag[f];
        for (int k = off[f]; k < off[f+1]; ++k)
            row[map[adjOther[k]]] -= s*adjA[k];
        row[map[f]] += 1.0 - s*A.diag[f];
        for (const auto& e : row)
        {
            P.col.push_back(e.first);
            P.val.push_back(e.second);
        }
        P.rowPtr[f+1] = static_cast<label>(P.col.size());
    }
    return P;
}
// General Galerkin A_c = P^T A P. Returns the coarse LDU (proxy values, feeding the next level's aggregation) and
// the scatter recipe that re-evaluates A_c each step from the real fine matrix. The coarse-face structure is
// value-independent (srcKind/dstKind: 0=diag 1=upper 2=lower), so the recipe is emitted once against the proxy
// (outer products Ac[P.col[f][i]][P.col[g][j]] += P[f][i]*a*P[g][j]) and replayed on the real values.
struct RapRecipe
{
    std::vector<label> srcKind, srcIdx, dstKind, dstIdx;
    std::vector<scalar> w;
};
HostLdu coarsenRAPRecipe(
    const HostLdu& A,
    const HostP& P,
    RapRecipe& rec)
{
    const long long nC = P.nCoarse;
    std::unordered_map<long long, scalar> Ac;                 // pass 1: proxy values -> discover entries/faces
    auto addVal = [&](int f, int g, scalar a)
    {
        for (label kp = P.rowPtr[f]; kp < P.rowPtr[f+1]; ++kp)
        {
            const long long I = P.col[kp];
            const scalar pfia = P.val[kp]*a;
            if (pfia == 0.0) continue;
            for (label kq = P.rowPtr[g]; kq < P.rowPtr[g+1]; ++kq)
                Ac[I*nC + P.col[kq]] += pfia*P.val[kq];
        }
    };
    for (int f = 0; f < A.nCells; ++f)
        addVal(f, f, A.diag[f]);
    for (int f = 0; f < A.numFaces(); ++f)
    {
        const int o = A.lowerAddr[f], nb = A.upperAddr[f];
        addVal(o, nb, A.upper[f]);
        addVal(nb, o, A.lower[f]);
    }
    HostLdu C;
    C.nCells = static_cast<int>(nC);
    C.diag.assign(nC, 0.0);
    // Coarse faces MUST be sorted by (owner, neighbour): the device coarse SpMV's ownerStart is a plain prefix-sum
    // that requires faces owned by a cell to be contiguous (like the injection path's ordered pairIdx). An ORDERED
    // map keyed by lo*nC+hi gives exactly that ordering; assign sorted face indices, then fill values + emit recipe.
    std::map<long long, int> faceOf;
    for (const auto& e : Ac)
    {
        const int I = static_cast<int>(e.first/nC), J = static_cast<int>(e.first%nC);
        if (I == J)
        {
            C.diag[I] = e.second;
            continue;
        }
        const int lo = std::min(I,J), hi = std::max(I,J);
        faceOf.emplace(static_cast<long long>(lo)*nC + hi, 0);
    }
    const int nCF = static_cast<int>(faceOf.size());
    {
        int idx = 0;
        for (auto& kv : faceOf)
            kv.second = idx++;
    }   // sorted (lo,hi) -> face index
    C.lowerAddr.resize(nCF);
    C.upperAddr.resize(nCF);
    C.upper.assign(nCF, 0.0);
    C.lower.assign(nCF, 0.0);
    for (const auto& kv : faceOf)
    {
        C.lowerAddr[kv.second] = static_cast<int>(kv.first/nC);
        C.upperAddr[kv.second] = static_cast<int>(kv.first%nC);
    }
    for (const auto& e : Ac)
    {
        const int I = static_cast<int>(e.first/nC), J = static_cast<int>(e.first%nC);
        if (I == J) continue;
        const int lo = std::min(I,J), hi = std::max(I,J);
        const int cf = faceOf[static_cast<long long>(lo)*nC + hi];
        if (I < J) C.upper[cf] = e.second;
        else C.lower[cf] = e.second;
    }
    auto emit = [&](int f, int g, label sk, label sidx)       // pass 2: emit triples (faces now assigned)
    {
        for (label kp = P.rowPtr[f]; kp < P.rowPtr[f+1]; ++kp)
        {
            const int I = P.col[kp];
            const scalar pfi = P.val[kp];
            if (pfi == 0.0) continue;
            for (label kq = P.rowPtr[g]; kq < P.rowPtr[g+1]; ++kq)
            {
                const int J = P.col[kq];
                const scalar w = pfi*P.val[kq];
                if (w == 0.0) continue;
                label dk, di;
                if (I == J)
                {
                    dk = 0;
                    di = I;
                }
                else
                {
                    const int lo = std::min(I,J), hi = std::max(I,J);
                    dk = (I < J) ? 1 : 2;
                    di = faceOf[static_cast<long long>(lo)*nC + hi];
                }
                rec.srcKind.push_back(sk);
                rec.srcIdx.push_back(sidx);
                rec.w.push_back(w);
                rec.dstKind.push_back(dk);
                rec.dstIdx.push_back(di);
            }
        }
    };
    for (int f = 0; f < A.nCells; ++f)
        emit(f, f, 0, f);
    for (int f = 0; f < A.numFaces(); ++f)
    {
        const int o = A.lowerAddr[f], nb = A.upperAddr[f];
        emit(o, nb, 1, f);
        emit(nb, o, 2, f);
    }
    return C;
}
} // namespace

// Allocate the V-cycle scratch, persistent buffers, and graph caches that don't depend on the agglomeration values;
// shared by buildAMG (after building the hierarchy) and loadAMGCache (after deserializing it).
// The Galerkin gather lists, rebuilt from the agglomeration the CACHE stores. buildGalerkinGather's own
// comment has always said "the AMG cache stores the agglomeration this is derived from, so a cached
// hierarchy rebuilds these for free" -- and nothing did: loadAMGCache restored map/faceRestrict/faceFlip
// and left galCellStart..galFaceFlipList EMPTY, so the first Galerkin re-fill after a cache load read
// index 0 of a zero-length buffer. Measured: run 1 writes .brae_amgcache and runs clean, run 2 dies in
// galDiagGatherK with "Invalid __global__ read of size 4 bytes / Access to 0x180 is out of bounds",
// surfacing at the next cudaGetLastError as "amul: an illegal memory access was encountered".
//
// Rebuilt rather than serialised: these lists are a pure function of map, faceRestrict and faceFlip,
// all three of which the cache already holds, and calling the SAME builder the build path calls is the
// only form that cannot drift from it. It also leaves the cache FORMAT unchanged, so a file written
// before this fix loads correctly afterwards.
void rebuildGalerkinGather(
    AMGLevel& L,
    int       nFine)
{
    struct Shim
    {
        int                 nCoarse, nCoarseFaces;
        std::vector<label>  map, faceRestrict, faceFlip;
    } a;
    a.nCoarse      = L.nCoarse;
    a.nCoarseFaces = L.nCoarseFaces;
    a.map          = L.map.host();
    a.faceRestrict = L.faceRestrict.host();
    a.faceFlip     = L.faceFlip.host();
    if (static_cast<int>(a.map.size()) != nFine) return;   // shape mismatch: caller rebuilds cold
    buildGalerkinGather(L, a, nFine);
}

void finalizeAMG(
    AMGData& A,
    int nFine)
{
    interPhase::Nested timedFinal("hierarchy: the work vectors and graph caches (finalizeAMG)");
    const int G = A.nLevels();
    A.vAx.resize(G+1);
    A.vR.resize(G+1);
    A.vX.resize(G+1);
    A.vB.resize(G+1);
    A.vD.resize(G+1);
    A.vPc.resize(G+1);
    for (int g = 0; g <= G; ++g)
    {
        const int sz = (g==0) ? nFine : A.level[g-1].nCoarse;
        A.vAx[g].resize(sz);
        A.vR[g].resize(sz);
        A.vX[g].resize(sz);
        A.vB[g].resize(sz);
        A.vD[g].resize(sz);
        A.vPc[g].resize(sz);
    }
    A.sScNum.resize(1);
    A.sScDen.resize(1);
    A.sScAlpha.resize(1);
    A.sZrOld.resize(1);
    A.lambdaMax.assign(G+1, 1.0);
    A.spectrumReady = false;
    A.wA.resize(nFine);
    A.rA.resize(nFine);
    A.sWArA.resize(1);
    A.sWArAold.resize(1);
    A.sPap.resize(1);
    A.sAlpha.resize(1);
    A.sNegAlpha.resize(1);
    A.sBeta.resize(1);
    A.sResNorm.resize(1);
    A.gcache = std::make_unique<AMGGraphCache>();
    A.gcacheF = std::make_unique<AMGGraphCache>();
}

// Build the AMG hierarchy, or reload it from cacheDir/.brae_amgcache if a valid one is present (newer than the
// polyMesh/owner file -> mesh unchanged). writeCache=true persists it (the "partition" step / BRAE_MESH_CACHE).
// TWO PAIRWISE PASSES AS ONE LEVEL: `first` takes the fine grid to an intermediate one and `second` takes that
// one further; the result takes the fine grid straight to the second's coarse grid. A fine face inside an
// agglomerate of either pass is inside the merged one; a face that survives both carries both flips.
// Pairwise agglomeration alone coarsens 2:1, so the coarse levels together hold more faces than the fine one
// (RAS/DTCHull: 14 levels, 3.45M coarse faces under 2.5M fine); merged passes coarsen 4:1 or 8:1.
Agglom composeAgglom(
    const Agglom& first,
    Agglom&& second)
{
    Agglom a = std::move(second);
    std::vector<label> map(first.map.size());
    for (std::size_t c = 0; c < map.size(); ++c)
    {
        map[c] = a.map[static_cast<std::size_t>(first.map[c])];
    }
    std::vector<label> faceRestrict(first.faceRestrict.size());
    std::vector<label> faceFlip(first.faceRestrict.size());
    for (std::size_t f = 0; f < faceRestrict.size(); ++f)
    {
        const label r1 = first.faceRestrict[f];
        if (r1 < 0)
        {
            faceRestrict[f] = -1 - a.map[static_cast<std::size_t>(-1 - r1)];
            faceFlip[f] = 0;
            continue;
        }
        const label r2 = a.faceRestrict[static_cast<std::size_t>(r1)];
        faceRestrict[f] = r2;
        faceFlip[f] = (r2 < 0) ? 0 : (first.faceFlip[f] ^ a.faceFlip[static_cast<std::size_t>(r1)]);
    }
    a.map = std::move(map);
    a.faceRestrict = std::move(faceRestrict);
    a.faceFlip = std::move(faceFlip);
    return a;
}

// WHAT A HIERARCHY IS BUILT BY, as one number: bump AMG_BUILD_VERSION whenever agglomerate, composeAgglom,
// aggregateCompact, buildSmoothedP or coarsenRAPRecipe change what they produce for the same input -- a file
// written before the change is then another build's and is not read.
constexpr unsigned long long AMG_BUILD_VERSION = 1;

namespace {

// 64 bits over the bytes, eight at a time: not a cryptographic hash, a fingerprint two meshes do not share by
// accident. MEASURED at 896,000 cells (28 MB of addressing and weights): 3.7 ms.
struct Fingerprint
{
    unsigned long long h = 0x9E3779B97F4A7C15ull;

    void word(unsigned long long w)
    {
        h ^= w;
        h *= 0xFF51AFD7ED558CCDull;
        h ^= h >> 33;
    }
    void bytes(
        const void* p,
        std::size_t n)
    {
        const unsigned char* b = static_cast<const unsigned char*>(p);
        std::size_t i = 0;
        for (; i + 8 <= n; i += 8)
        {
            unsigned long long w;
            std::memcpy(&w, b + i, 8);
            word(w);
        }
        if (i < n)
        {
            unsigned long long w = 0;
            std::memcpy(&w, b + i, n - i);
            word(w);
        }
        word(static_cast<unsigned long long>(n));
    }
    template<class T>
    void value(const T& v)
    {
        bytes(&v, sizeof(T));
    }
    template<class T>
    void list(const std::vector<T>& v)
    {
        bytes(v.data(), v.size()*sizeof(T));
    }
};

}   // namespace

unsigned long long amgHierarchySignature(
    const std::vector<label>&  fineOwner,
    const std::vector<label>&  fineNei,
    const std::vector<scalar>& faceWeights,
    int                        nFine,
    bool                       smoothedAggregation)
{
    Fingerprint f;
    f.value(AMG_BUILD_VERSION);
    f.value(static_cast<unsigned long long>(sizeof(label)));
    f.value(static_cast<unsigned long long>(sizeof(scalar)));
    f.value(static_cast<long long>(nFine));
    // (2 for a smoothed hierarchy since 2026-10-06: its triple-product recipe is kept, and so written, in
    // destination order -- amgSaFixedOrder. A file from before is another build's and is built again once.)
    f.value(static_cast<long long>(smoothedAggregation ? 2 : 0));
    f.value(static_cast<long long>(useGS() ? 1 : 0));
    f.value(static_cast<long long>(amgTarget()));
    f.value(static_cast<long long>(amgMergeFor(nFine)));
    f.value(amgSocBeta());
    f.list(fineOwner);
    f.list(fineNei);
    f.list(faceWeights);
    return f.h;
}

std::string amgCachePath(
    const std::string& cacheDir,
    bool               smoothedAggregation)
{
    return cacheDir + (smoothedAggregation ? "/.brae_amgcache_sa" : "/.brae_amgcache");
}

AMGData buildOrLoadAMG(
    const std::vector<label>& fineOwner,
    const std::vector<label>& fineNei,
    const std::vector<scalar>& faceWeights,
    int nFine,
    const std::string& cacheDir,
    bool writeCache,
    const bool* smoothedAggregation,
    AMGCacheRead* how)
{
    // BRAE_CONTROL_AMG_CACHE_STALE=1 is a gate's CONTROL, deliberately wrong: the file is read without asking
    // whether it is this mesh's -- what every reader of it did before the signature
    static const bool stale = std::getenv("BRAE_CONTROL_AMG_CACHE_STALE") != nullptr;
    static const bool check = std::getenv("BRAE_CONTROL_AMG_CACHE_CHECK") != nullptr;
    const bool sa = smoothedAggregation ? *smoothedAggregation : useSA();
    const std::string amgPath = amgCachePath(cacheDir, sa);
    std::optional<interPhase::Nested> part;
    part.emplace("hierarchy: the mesh's signature, the cache's key");
    const unsigned long long signature = amgHierarchySignature(fineOwner, fineNei, faceWeights, nFine, sa);
    part.emplace("hierarchy: the cache file read");
    AMGData A;
    const AMGCacheRead read = readAMGCache(amgPath, A, signature, sa, !stale);
    part.reset();
    if (how) *how = read;
    if (read == AMGCacheRead::loaded)
    {
        if (check)
        {
            const AMGData fresh = buildAMG(fineOwner, fineNei, faceWeights, nFine, &sa);
            const char* what = firstAMGDifference(A, fresh);
            if (what)
            {
                throw std::runtime_error(
                    std::string("brae buildOrLoadAMG: BRAE_CONTROL_AMG_CACHE_CHECK: of the hierarchy read from ")
                    + amgPath + ", " + what + " is not what building it for this mesh gives.");
            }
        }
        return A;     // warm: the cached hierarchy is this mesh's and this build's
    }
    A = buildAMG(fineOwner, fineNei, faceWeights, nFine, &sa);
    if (writeCache)
    {
        part.emplace("hierarchy: the cache file written");
        if (!writeAMGCache(A, amgPath, signature))
        {
            std::printf("brae NOTICE: the AMG hierarchy could not be written to %s (no space, or no permission); "
                        "the run goes on and the next one builds it again\n", amgPath.c_str());
        }
    }
    return A;
}

AMGData buildAMG(
    const std::vector<label>& fineOwner,
    const std::vector<label>& fineNei,
    const std::vector<scalar>& faceWeights,
    int nFine,
    const bool* smoothedAggregation)
{
    return buildAMG(fineOwner, fineNei, faceWeights, nFine, smoothedAggregation, AMGBuildLean());
}

namespace
{

// a coarse grid's face addressing on the host, kept until the next level shows it is not the coarsest (AMGBuildLean::coarseRows)
struct HeldAddressing
{
    bool held = false;
    std::vector<label> own, nei, ownerStart, losort, losortStart;
};

void uploadAddressing(
    AMGLevel& L,
    const std::vector<label>& own,
    const std::vector<label>& nei,
    const std::vector<label>& ownerStart,
    const std::vector<label>& losort,
    const std::vector<label>& losortStart)
{
    L.cOwn.copyFrom(own);
    L.cNei.copyFrom(nei);
    L.cOwnerStart.copyFrom(ownerStart);
    L.cLosort.copyFrom(losort);
    L.cLosortStart.copyFrom(losortStart);
}

}   // namespace

AMGData buildAMG(
    const std::vector<label>& fineOwner,
    const std::vector<label>& fineNei,
    const std::vector<scalar>& faceWeights,
    int nFine,
    const bool* smoothedAggregation,
    const AMGBuildLean& lean)
{
    // Keep coarsening until the coarsest grid is <= TARGET cells. Overridable (BRAE_AMG_TARGET)
    // so a tiny mesh can still be made to build a real hierarchy: the demo/teaching cases are
    // below the default target and would otherwise get zero levels (coarsest solve only).
    static const int TARGET = amgTarget();
    // (not static: the rule is the fine grid's, and a refining mesh's hierarchy is built at more than one size)
    const int MERGE = amgMergeFor(nFine);
    AMGData A;
    A.nFine = nFine;
    // Multicolor Gauss-Seidel smoother (BRAE_AMG_GS): color every smoothed grid once at build (host, static geometry).
    auto pushColoring = [&](const Coloring& c)
    {
        GridColoring gc;
        gc.nColors=c.nColors;
        gc.cells.copyFrom(c.cells);
        gc.start.copyFrom(c.start);
        gc.startH=c.start;
        A.coloring.push_back(std::move(gc));
    };
    const bool gs = useGS();
    A.gsSmooth = gs;
    const bool sa = smoothedAggregation ? *smoothedAggregation : useSA();
    A.saSmooth = sa;                    // smoothed aggregation (BRAE_AMG_SA): general RAP coarse op
    if (lean.any() && (sa || gs))
        throw std::runtime_error("brae AMG: a lean hierarchy (AMGBuildLean) is the injection Galerkin's with the weighted-Jacobi cycle: "
                                 "not for smoothed aggregation (BRAE_AMG_SA) or the Gauss-Seidel smoother (BRAE_AMG_GS)");
    A.lean = lean;
    // AMGBuildLean::coarseRows: the grids that get the double cycle's rows are amgGatherCsr64's, those under BRAE_AMG_CSR64_BELOW
    // cells with a face; their rows are made here from the host's addressing, and each level's addressing waits on the host until
    // the next level shows it is not the coarsest grid's
    const int rowsBelow = lean.coarseRows ? amgCsr64BelowCells() : 0;
    std::vector<std::vector<label>> rowsRow, rowsCol, rowsSrc;
    HeldAddressing heldAddressing;
    int rowsGrids = 0;
    std::size_t rowsEntries = 0;
    std::vector<label> owner = fineOwner, nei = fineNei;
    std::vector<scalar> fw = faceWeights;
    int n = nFine;
    HostLdu proxy;
    if (sa) proxy = proxyLaplacian(fineOwner, fineNei, faceWeights, nFine);   // level-0 geometric proxy
    // SA strength-of-connection filter (BRAE_AMG_SOC, 0 = OFF = every neighbour strong), feeds compact aggregation.
    static const double saSoc = amgSocBeta();
    if (gs) pushColoring(greedyColor(fineOwner, fineNei, nFine));   // coloring[0] = fine grid
    while (n > TARGET)
    {
        if (!sa)                                              // injection (default): face-based Galerkin
        {
            Agglom a = agglomerate(owner, nei, fw, n);
            if (a.nCoarse >= n || a.nCoarseFaces == 0) break;   // no further coarsening possible
            // k pairwise passes a level (composeAgglom, amgMergeFor): one, or two on a small mesh.
            // MEASURED on RAS/DTCHull's p_rgh, 25 steps, solve ms a step / PCG iterations: 1 pass 115.5 / 921,
            // 2 passes 116.3 / 1262 (each cycle cheaper, more of them), 2 passes with two sweeps each side
            // 116.8 / 938, 3 passes 136.9 / 1279 -- flat at that size, so one pass stays there.
            for (int pass = 1; pass < MERGE && a.nCoarse > TARGET; ++pass)
            {
                Agglom next = agglomerate(a.cOwn, a.cNei, a.coarseFaceWeights, a.nCoarse);
                if (next.nCoarse >= a.nCoarse || next.nCoarseFaces == 0) break;
                a = composeAgglom(a, std::move(next));
            }
            if (gs) pushColoring(greedyColor(a.cOwn, a.cNei, a.nCoarse));   // coloring[k+1] = coarse grid k+1
            AMGLevel L;
            L.nFine = n;
            L.nCoarse = a.nCoarse;
            L.nCoarseFaces = a.nCoarseFaces;
            {
                interPhase::Nested timedUp("hierarchy: a level's addressing uploaded");
                L.map.copyFrom(a.map);
                L.addressingId = nextDeviceAddressingId();
                const bool rowsHere = rowsBelow > 0 && a.nCoarse < rowsBelow && a.nCoarseFaces > 0;
                if (rowsHere)
                {
                    // this grid's rows stand for its face addressing on the device; the addressing waits on the host in case the grid
                    // is the coarsest
                    heldAddressing = HeldAddressing();
                    std::vector<label> row, col, src;
                    amgRows64OnHost(a.nCoarse, a.cOS, a.cLS, a.cLosort, a.cNei, a.cOwn, row, col, src);
                    const std::size_t grid = A.level.size() + 1;
                    rowsRow.resize(grid + 1);
                    rowsCol.resize(grid + 1);
                    rowsSrc.resize(grid + 1);
                    rowsEntries += col.size();
                    ++rowsGrids;
                    rowsRow[grid] = std::move(row);
                    rowsCol[grid] = std::move(col);
                    rowsSrc[grid] = std::move(src);
                    heldAddressing.held = true;
                    heldAddressing.own = a.cOwn;
                    heldAddressing.nei = a.cNei;
                    heldAddressing.ownerStart = a.cOS;
                    heldAddressing.losort = a.cLosort;
                    heldAddressing.losortStart = a.cLS;
                }
                else
                {
                    heldAddressing = HeldAddressing();
                    uploadAddressing(L, a.cOwn, a.cNei, a.cOS, a.cLosort, a.cLS);
                }
                if (!lean.faceRestrict)
                {
                    L.faceRestrict.copyFrom(a.faceRestrict);
                    L.faceFlip.copyFrom(a.faceFlip);
                }
            }
            {
                interPhase::Nested timedGather("hierarchy: the Galerkin gather lists (host) and their upload");
                buildGalerkinGather(L, a, n, !lean.symmetric);
            }
            {
                interPhase::Nested timedRest("hierarchy: a level's coarse matrix sized, the level kept");
                L.cDiag.resize(a.nCoarse);
                L.cUpper.resize(a.nCoarseFaces);
                // no cLower yet: the first Galerkin takes it for a matrix with two off-diagonals (amgTakeCoarseLower)
                A.level.push_back(std::move(L));
            }
            owner = std::move(a.cOwn);
            nei = std::move(a.cNei);
            fw = std::move(a.coarseFaceWeights);
            n = a.nCoarse;
        }
        else                                               // SMOOTHED AGGREGATION: compact aggregate + smoothed P + RAP
        {
            CompactAgg a = aggregateCompact(proxy, saSoc);      // tentative prolongator (map) on the proxy graph
            if (a.nCoarse >= n || proxy.numFaces() == 0) break;
            HostP P = buildSmoothedP(proxy, a.map, a.nCoarse);
            RapRecipe rec;
            HostLdu C = coarsenRAPRecipe(proxy, P, rec);
            const int nCF = C.numFaces();
            if (nCF == 0) break;                                // coarse graph disconnected -> stop coarsening
            if (gs) pushColoring(greedyColor(C.lowerAddr, C.upperAddr, a.nCoarse));
            AMGLevel L;
            L.nFine = n;
            L.nCoarse = a.nCoarse;
            L.nCoarseFaces = nCF;
            L.map.copyFrom(a.map);                              // retained for uniformity (SA uses the sparse P, not map)
            L.addressingId = nextDeviceAddressingId();
            L.cOwn.copyFrom(C.lowerAddr);
            L.cNei.copyFrom(C.upperAddr);   // coarse SpMV addressing from RAP faces (owner<nbr)
            std::vector<label> cOS(a.nCoarse+1, 0), cLS(a.nCoarse+1, 0), cLosort(nCF);
            for (int f = 0; f < nCF; ++f)
            {
                cOS[C.lowerAddr[f]+1]++;
                cLS[C.upperAddr[f]+1]++;
            }
            for (int c = 0; c < a.nCoarse; ++c)
            {
                cOS[c+1] += cOS[c];
                cLS[c+1] += cLS[c];
            }
            {
                std::vector<label> pos(cLS.begin(), cLS.end());
                for (int f = 0; f < nCF; ++f)
                    cLosort[pos[C.upperAddr[f]]++] = f;
            }
            L.cOwnerStart.copyFrom(cOS);
            L.cLosort.copyFrom(cLosort);
            L.cLosortStart.copyFrom(cLS);
            L.cDiag.resize(a.nCoarse);
            L.cUpper.resize(nCF);
            L.cLower.resize(nCF);
            L.Prow.copyFrom(P.rowPtr);
            L.Pcol.copyFrom(P.col);
            L.Pval.copyFrom(P.val);   // sparse smoothed prolongator
            L.nTriples = static_cast<int>(rec.w.size());        // RAP scatter recipe (re-evaluated each step)
            L.rapSrcKind.copyFrom(rec.srcKind);
            L.rapSrcIdx.copyFrom(rec.srcIdx);
            L.rapDstKind.copyFrom(rec.dstKind);
            L.rapDstIdx.copyFrom(rec.dstIdx);
            L.rapW.copyFrom(rec.w);
            amgSaFixedOrder(L);
            A.level.push_back(std::move(L));
            std::vector<scalar> cfw(nCF);                        // next level's agglomeration weights = |coarse off-diag|
            for (int f = 0; f < nCF; ++f)
                cfw[f] = std::max(std::fabs(C.upper[f]), std::fabs(C.lower[f]));
            owner = C.lowerAddr;
            nei = C.upperAddr;
            fw = std::move(cfw);
            n = a.nCoarse;
            proxy = std::move(C);
        }
    }
    A.nCoarse = A.level.empty() ? nFine : A.level.front().nCoarse;
    A.nCoarseFaces = A.level.empty() ? 0 : A.level.front().nCoarseFaces;
    if (lean.coarseRows)
    {
        // the coarsest grid keeps its addressing for its dense factorisation (amgGalerkin) and its iterated solves
        if (heldAddressing.held && !A.level.empty())
            uploadAddressing(A.level.back(), heldAddressing.own, heldAddressing.nei, heldAddressing.ownerStart, heldAddressing.losort,
                             heldAddressing.losortStart);
        const int G = A.nLevels();
        A.csr64Row.resize(G + 1);
        A.csr64Col.resize(G + 1);
        A.csr64Src.resize(G + 1);
        A.csr64Val.resize(G + 1);
        for (int g = 1; g <= G && g < static_cast<int>(rowsRow.size()); ++g)
        {
            if (rowsRow[g].empty()) continue;
            A.csr64Row[g].copyFrom(rowsRow[g]);
            A.csr64Col[g].copyFrom(rowsCol[g]);
            A.csr64Src[g].copyFrom(rowsSrc[g]);
            A.csr64Val[g].resize(rowsCol[g].size());
        }
        // amgGatherCsr64 gathers their values at every Galerkin and makes none
        A.csr64Built = true;
        std::printf("brae AMG: NOTICE: the double cycle's row layout on %d coarse grids under %d cells: %zu entries, made from the host's "
                    "addressing, which only the coarsest grid keeps on the device (a lean hierarchy)\n",
                    rowsGrids,
                    rowsBelow,
                    rowsEntries);
    }
    if (std::getenv("BRAE_AMG_DEBUG"))
    {
        std::printf("[AMG] hierarchy: %d levels  (TARGET=%d)\n  L0(fine)=%d cells", A.nLevels(), TARGET, nFine);
        for (int k = 0; k < A.nLevels(); ++k)
            std::printf(" -> L%d=%d(%df)", k+1, A.level[k].nCoarse, A.level[k].nCoarseFaces);
        const double ratio = A.nLevels() ? std::pow((double)nFine / A.level.back().nCoarse, 1.0/A.nLevels()) : 1.0;
        std::printf("\n  coarsest=%d cells  avg coarsening=%.2fx/level\n",
                    A.level.empty()? nFine : A.level.back().nCoarse, ratio);
    }
    finalizeAMG(A, nFine);                                      // V-cycle scratch + persistent buffers + graph caches
    return A;
}

namespace
{
// a[i] and b[i] as bit patterns: +0 and -0 differ, a NaN is itself. Every thread that finds a difference
// writes the same 1, so the unordered writes are one answer.
__global__
void sameBitsK(
    int n,
    const scalar* __restrict__ a,
    const scalar* __restrict__ b,
    int* __restrict__ differs)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (__double_as_longlong(a[i]) != __double_as_longlong(b[i]))
    {
        *differs = 1;
    }
}
}   // namespace

const int* amgFineCompare(
    AMGData& A,
    const DeviceBuffer<scalar>& fineDiag,
    const DeviceBuffer<scalar>& fineUpper,
    const DeviceBuffer<scalar>& fineLower)
{
    if (!A.keptValid || A.keptDiag.size() != fineDiag.size() || A.keptUpper.size() != fineUpper.size()
     || A.keptLower.size() != fineLower.size())
    {
        return nullptr;
    }
    A.keptDiffers.resize(1);
    cudaCheck(cudaMemsetAsync(A.keptDiffers.data(), 0, sizeof(int), cudaStreamPerThread), "amgFineCompare");
    const int nC = static_cast<int>(fineDiag.size());
    const int nF = static_cast<int>(fineUpper.size());
    sameBitsK<<<nBlocks(nC),TPB>>>(nC, fineDiag.data(), A.keptDiag.data(), A.keptDiffers.data());
    if (nF > 0)
    {
        sameBitsK<<<nBlocks(nF),TPB>>>(nF, fineUpper.data(), A.keptUpper.data(), A.keptDiffers.data());
        sameBitsK<<<nBlocks(nF),TPB>>>(nF, fineLower.data(), A.keptLower.data(), A.keptDiffers.data());
    }
    cudaCheck(cudaGetLastError(), "amgFineCompare");
    return A.keptDiffers.data();
}

void amgGalerkinKept(
    AMGData& A,
    const DeviceBuffer<scalar>& fineDiag,
    const DeviceBuffer<scalar>& fineUpper,
    const DeviceBuffer<scalar>& fineLower)
{
    amgGalerkin(A, fineDiag, fineUpper, fineLower);
    deviceCopy(A.keptDiag, fineDiag);
    deviceCopy(A.keptUpper, fineUpper);
    deviceCopy(A.keptLower, fineLower);
    A.keptValid = true;
}

void amgGalerkinStands(AMGData& A)
{
    A.fp32Stands = A.fp32Current;
}


void amgSaFixedOrder(AMGLevel& L)
{
    const int nC = L.nCoarse;
    const int nCF = L.nCoarseFaces;
    if (L.Prow.size() == 0)
    {
        L.Rrow.resize(0);
        L.Rfine.resize(0);
        L.Rval.resize(0);
        L.RvalF.resize(0);
        L.rapStart.resize(0);
        L.Rterm.resize(0);
        L.RtermF.resize(0);
        L.rapTerm.resize(0);
        return;
    }
    // P^T by coarse row: a counting sort of P's entries by column, the fine rows met in ascending order
    const std::vector<label> rowPtr = L.Prow.host();
    const std::vector<label> col = L.Pcol.host();
    const std::vector<scalar> val = L.Pval.host();
    const int nF = static_cast<int>(rowPtr.size()) - 1;
    std::vector<label> rRow(nC + 1, 0);
    for (const label c : col)
    {
        ++rRow[c + 1];
    }
    for (int c = 0; c < nC; ++c)
    {
        rRow[c + 1] += rRow[c];
    }
    std::vector<label> at(rRow.begin(), rRow.end() - 1);
    std::vector<label> rFine(col.size());
    std::vector<scalar> rVal(col.size());
    for (int f = 0; f < nF; ++f)
    {
        for (label k = rowPtr[f]; k < rowPtr[f + 1]; ++k)
        {
            const label j = at[col[k]]++;
            rFine[j] = f;
            rVal[j] = val[k];
        }
    }
    L.Rrow.copyFrom(rRow);
    L.Rfine.copyFrom(rFine);
    L.Rval.copyFrom(rVal);
    // (the products' buffers: fixed addresses for the life of the level, as a captured cycle needs)
    L.Rterm.resize(rVal.size());
    L.RtermF.resize(rVal.size());
    L.rapTerm.resize(L.nTriples);
    // (the single-precision values are cast with the prolongator's, amgPrepareFP32)
    L.RvalF.resize(0);
    // the triples by destination: diagonals, then upper faces, then lower faces; the recipe's order within one
    std::vector<label> dstKind = L.rapDstKind.host();
    std::vector<label> dstIdx = L.rapDstIdx.host();
    const int nDest = nC + 2*nCF;
    const auto dest = [&](std::size_t t)
    {
        return dstKind[t] == 0 ? dstIdx[t] : dstKind[t] == 1 ? nC + dstIdx[t] : nC + nCF + dstIdx[t];
    };
    std::vector<label> start(nDest + 1, 0);
    for (std::size_t t = 0; t < dstKind.size(); ++t)
    {
        ++start[dest(t) + 1];
    }
    for (int d = 0; d < nDest; ++d)
    {
        start[d + 1] += start[d];
    }
    std::vector<label> next(start.begin(), start.end() - 1);
    std::vector<label> order(dstKind.size());
    bool sorted = true;
    for (std::size_t t = 0; t < dstKind.size(); ++t)
    {
        const label to = next[dest(t)]++;
        order[to] = static_cast<label>(t);
        sorted = sorted && to == static_cast<label>(t);
    }
    L.rapStart.copyFrom(start);
    if (sorted)
    {
        return;
    }
    // the recipe's five lists in that order, so that a destination's triples are read one after another
    const auto permuted = [&](const auto& from)
    {
        auto to = from;
        for (std::size_t k = 0; k < order.size(); ++k)
        {
            to[k] = from[order[k]];
        }
        return to;
    };
    L.rapSrcKind.copyFrom(permuted(L.rapSrcKind.host()));
    L.rapSrcIdx.copyFrom(permuted(L.rapSrcIdx.host()));
    L.rapW.copyFrom(permuted(L.rapW.host()));
    L.rapDstKind.copyFrom(permuted(dstKind));
    L.rapDstIdx.copyFrom(permuted(dstIdx));
}

// A level without a lower off-diagonal (AMGLevel::coarseLower) takes one the first time a fine matrix with two
// comes, and keeps it. If a Galerkin ran before, cycles may have been captured that read cUpper as the lower:
// this hierarchy's graphs are dropped, and every other cache is told (deviceGraphGeneration), as when a solver's
// long-lived buffers go.
static void amgTakeCoarseLower(AMGData& A)
{
    bool taken = false;
    for (AMGLevel& L : A.level)
    {
        if (static_cast<int>(L.cLower.size()) == L.nCoarseFaces) continue;
        L.cLower.resize(L.nCoarseFaces);
        taken = true;
    }
    // BRAE_CONTROL_AMG_LOWER_GRAPHS_KEPT=1, a gate's CONTROL, deliberately wrong: the graphs are kept, and a replay
    // reads cUpper as the lower (tests/test_amg_one_off_diagonal.cu). Read at each call: the gate sets it for one arm.
    if (!taken || !A.galerkinRun || std::getenv("BRAE_CONTROL_AMG_LOWER_GRAPHS_KEPT")) return;
    A.gcache = std::make_unique<AMGGraphCache>();
    A.gcacheF = std::make_unique<AMGGraphCache>();
    A.pcgCache.reset();
    bumpDeviceGraphGeneration();
}

void amgGalerkin(
    AMGData& A,
    const DeviceBuffer<scalar>& fineDiag,
    const DeviceBuffer<scalar>& fineUpper,
    const DeviceBuffer<scalar>& fineLower)
{
    amgGalerkin(A, fineDiag.data(), fineUpper.data(), fineLower.data(), static_cast<int>(fineUpper.size()));
}

void amgGalerkin(
    AMGData& A,
    const scalar* fineDiagP,
    const scalar* fineUpperP,
    const scalar* fineLowerP,
    int nFineFaces)
{
    if (A.valuesReleased)
        throw std::logic_error("brae AMG: amgGalerkin of a hierarchy whose values are handed back (amgReleaseValues): take them again first");
    // AMGData::coarseUpperTransient: the coarse grids' upper coefficients handed back at the end of the last call, taken again
    // here; every one is written whole below, before anything reads it
    if (A.coarseUpperTransient)
    {
        if (A.saSmooth || A.gsSmooth || A.corrScaling || A.fp32Alloc || A.pair.n != 0 || useChebyshev())
            throw std::runtime_error("brae AMG: AMGData::coarseUpperTransient is for the injection "
                                     "hierarchy's direct double weighted-Jacobi cycle with no coupled pair: a single-precision copy, a "
                                     "smoothed hierarchy, a Gauss-Seidel or Chebyshev smoother, the scaled coarse correction and a pair "
                                     "read the coarse upper coefficients in the cycle");
        for (AMGLevel& L : A.level)
        {
            if (static_cast<int>(L.cUpper.size()) != L.nCoarseFaces) L.cUpper.resize(L.nCoarseFaces);
        }
    }
    // the coarse matrices are about to change: nothing kept describes them, and no cast is theirs
    A.keptValid = false;
    A.fp32Current = false;
    A.fp32Stands = false;
    // ONE OFF-DIAGONAL FOR A FINE MATRIX HANDED WITH ONE (upper and lower the same buffer: simpleFoam's
    // symmetric pressure, interFoam's pcorr). The gather below then sums the same values in the same order into
    // a coarse face's upper and lower, so they are the same bits on every grid, and an injection level keeps
    // one: its view hands cUpper as the lower. The lifetime audit (2026-10-17) found cUpper and cLower equal
    // byte for byte on all 16 coarse grids of boxy5 at 4.94 M cells, 225 MiB there. A smoothed level keeps both
    // (its RAP recipe writes them apart), and so does a level that has once taken its own.
    const bool oneOffDiagonal = !A.saSmooth && fineUpperP == fineLowerP;
    if (!oneOffDiagonal && A.lean.symmetric)
        throw std::runtime_error("brae AMG: a hierarchy built for one off-diagonal (AMGBuildLean::symmetric) keeps no flips for a fine matrix "
                                 "with two: hand upper as the lower, or build it with its flips");
    if (!oneOffDiagonal) amgTakeCoarseLower(A);
    for (int k = 0; k < A.nLevels(); ++k)                      // grid k matrix -> grid k+1 (Galerkin scatter)
    {
        AMGLevel& L = A.level[k];
        const scalar* fd;
        const scalar* fu;
        const scalar* fl;
        int nFaces;
        if (k == 0)
        {
            fd = fineDiagP;
            fu = fineUpperP;
            fl = fineLowerP;
            nFaces = nFineFaces;
        }
        else
        {
            fd = A.level[k-1].cDiag.data();
            fu = A.level[k-1].cUpper.data();
            fl = A.level[k-1].coarseLower();
            nFaces = A.level[k-1].nCoarseFaces;
        }
        if (A.saSmooth)                                          // general Galerkin A_c = P^T A P (precomputed RAP recipe)
        {
            // GATHERED IN A FIXED ORDER, as the injection path below has been: this scattered with atomicAdd
            // while the smoothed hierarchy was opt-in, and stayed so after pcorr on a 2-D moving mesh took it
            // by default (AMGLevel::rapStart has what that cost). BRAE_CONTROL_AMG_SA_SCATTER=1 scatters.
            if (amgSaScatter())
            {
                zeroT<scalar><<<nBlocks(L.nCoarse),TPB>>>(L.nCoarse, L.cDiag.data());
                zeroT<scalar><<<nBlocks(L.nCoarseFaces),TPB>>>(L.nCoarseFaces, L.cUpper.data());
                zeroT<scalar><<<nBlocks(L.nCoarseFaces),TPB>>>(L.nCoarseFaces, L.cLower.data());
                rapScatterK<<<nBlocks(L.nTriples),TPB>>>(
                    L.nTriples, L.rapSrcKind.data(), L.rapSrcIdx.data(), L.rapW.data(),
                    L.rapDstKind.data(), L.rapDstIdx.data(), fd, fu, fl,
                    L.cDiag.data(), L.cUpper.data(), L.cLower.data());
            }
            else
            {
                const int nDest = L.nCoarse + 2*L.nCoarseFaces;
                if (static_cast<int>(L.rapStart.size()) != nDest + 1)
                {
                    throw std::runtime_error(
                        "brae AMG: a smoothed-aggregation level has no fixed-order list of its triple product "
                        "(amgSaFixedOrder was not run where the level's recipe was set)");
                }
                rapTermsK<<<nBlocks(L.nTriples),TPB>>>(
                    L.nTriples, L.rapSrcKind.data(), L.rapSrcIdx.data(), L.rapW.data(), fd, fu, fl,
                    L.rapTerm.data());
                rapSumK<<<nBlocks(nDest),TPB>>>(
                    nDest, L.nCoarse, L.nCoarseFaces, amgSaGatherReversed() ? 1 : 0, L.rapStart.data(),
                    L.rapTerm.data(), L.cDiag.data(), L.cUpper.data(), L.cLower.data());
            }
        }
        else       // injection Galerkin (default): fixed-order GATHER per coarse entity, no pre-zero needed
        {
            galDiagGatherK<<<nBlocks(L.nCoarse),TPB>>>(
                L.nCoarse, L.galCellStart.data(), L.galCellList.data(),
                L.galDFaceStart.data(), L.galDFaceList.data(), fd, fu, fl, L.cDiag.data());
            if (L.cLower.size() > 0)
            {
                galFaceGatherK<<<nBlocks(L.nCoarseFaces),TPB>>>(
                    L.nCoarseFaces, L.galFaceStart.data(), L.galFaceList.data(), L.galFaceFlipList.data(),
                    fu, fl, L.cUpper.data(), L.cLower.data());
            }
            else
            {
                galFaceGatherSymK<<<nBlocks(L.nCoarseFaces),TPB>>>(
                    L.nCoarseFaces, L.galFaceStart.data(), L.galFaceList.data(), fu, L.cUpper.data());
            }
        }
    }
    cudaCheck(cudaGetLastError(), "galerkin");
    // THE MULTICOLOUR GAUSS-SEIDEL SMOOTHER'S PERMUTED COEFFICIENTS (BRAE_AMG_GS + BRAE_AMG_GS_PERM;
    // device_amg_smoothers.cu, THE LAYOUT, has the design and the measurement). The coefficients are
    // what just changed on every smoothed grid, so this is where they are re-gathered into the
    // colour-major order the sweep reads: once per outer iteration, against the ~5 sweeps per level an
    // outer iteration runs, and -- the part that is not an optimisation -- OUTSIDE every graph capture.
    // A gather made conditional on "have I done this solve" and evaluated inside a captured V-cycle
    // bakes its answer into the graph, and every replay would then smooth with the coefficients of the
    // iteration the graph was captured in.
    //
    // Grid 0's come from THIS call's fineDiag/fineUpper/fineLower -- the same arrays the coarse
    // operators below were built from, so the smoother is exactly as current as they are. The gather is
    // a no-op on a grid whose layout is not built yet; the first V-cycle builds it and gathers once
    // (amgEnsurePermutedGSLayout), and from the next Galerkin on this owns it.
    if (A.gsSmooth)
    {
        for (int g = 0; g < A.nLevels() && g < static_cast<int>(A.coloring.size()); ++g)
        {
            if (g == 0)
            {
                amgGatherPermutedGSCoeffs(A.coloring[0], fineDiagP, fineUpperP, fineLowerP);
            }
            else
            {
                const AMGLevel& Lg = A.level[g-1];
                amgGatherPermutedGSCoeffs(A.coloring[g], Lg.cDiag.data(), Lg.cUpper.data(), Lg.coarseLower());
            }
        }
    }
    // The coarse operators just changed, so any Chebyshev spectrum estimate keyed to the old
    // operator is stale. Across SIMPLE steps the pressure matrix is re-weighted non-uniformly
    // (face fluxes / Ap evolve with the velocity field), which shifts the spectrum of D^-1 A,
    // not just its diagonal scale -- a frozen interval eventually fails to cover the top modes
    // and the Chebyshev smoother stops damping them. Re-estimate on the next solve. No cost
    // unless BRAE_CHEBYSHEV is on (ensureSpectrum early-returns otherwise).
    // THE DIRECT COARSEST SOLVE'S FACTORISATION (BRAE_AMG_COARSE_LU; device_amg_detail.cuh has the
    // design). The coarsest coefficients are what just changed, so this is where the dense LU is
    // refreshed: once per outer iteration against the V-cycles that outer iteration runs, and -- the
    // part that is not an optimisation -- OUTSIDE every graph capture, for the same reason the permuted
    // GS coefficients are gathered here. A factorisation made conditional inside a captured V-cycle
    // would bake the coefficients of the iteration the graph was captured in into every replay.
    // The coarsest solve's kind is read here whatever the level, so that a BRAE_AMG_COARSE_SOLVE no direct level
    // reaches is still refused or said.
    const CoarseSolveKind coarseKind = coarseSolveKind();
    if (useDenseCoarse() && A.nLevels() > 0 && A.level.back().nCoarse <= denseCoarseMax())
    {
        const int n = A.level.back().nCoarse;
        if (A.coarseLUn != n)
        {
            A.coarseLU.resize(static_cast<std::size_t>(n)*n);
            A.coarsePiv.resize(n);
            A.coarseLUn = n;
        }
        deviceCoarseLUFactor(A.level.back().coarseView(), A.coarseLU, A.coarsePiv);
        deviceCoarseDirectPrepare(coarseKind, A.level.back().coarseView(), nullptr, A.coarseLU, A.coarsePiv, A.coarseDirect);
        dumpCoarsestForBenchmark(A.level.back().coarseView());
    }
    else
    {
        A.coarseLUn = 0;
    }
    A.spectrumReady = false;
    A.galerkinRun = true;
    static bool saDbgOnce = false;                             // report the SA coarse-operator health just once
    if (A.saSmooth && std::getenv("BRAE_AMG_DEBUG") && !saDbgOnce)   // diag sign + dominance + coarsest definiteness
    {
        saDbgOnce = true;
        cudaCheck(cudaDeviceSynchronize(), "sa dbg sync");
        for (int k = 0; k < A.nLevels(); ++k)
        {
            AMGLevel& L = A.level[k];
            std::vector<scalar> d = L.cDiag.host(), u = L.cUpper.host(), lo = L.cLower.host();
            std::vector<label> oo = L.cOwn.host(), nn = L.cNei.host();
            std::vector<scalar> rowoff(L.nCoarse, 0.0);
            for (int f = 0; f < L.nCoarseFaces; ++f)
            {
                rowoff[oo[f]] += std::fabs(u[f]);
                rowoff[nn[f]] += std::fabs(lo[f]);
            }
            scalar dmin = 1e300, dmax = -1e300, domMax = 0.0;
            int nNeg = 0, nNan = 0;
            for (int c = 0; c < L.nCoarse; ++c)
            {
                if (!std::isfinite(d[c]))
                {
                    ++nNan;
                    continue;
                }
                dmin = std::min(dmin, d[c]);
                dmax = std::max(dmax, d[c]);
                if (d[c] < 0) ++nNeg;
                if (std::fabs(d[c]) > 0) domMax = std::max(domMax, rowoff[c]/std::fabs(d[c]));
            }
            std::fprintf(stderr, "[SA] L%d nC=%d faces=%d diag[min=%.3e max=%.3e neg=%d nan=%d] maxOffDiagDom=%.3f\n",
                         k+1, L.nCoarse, L.nCoarseFaces, dmin, dmax, nNeg, nNan, domMax);
            if (k == A.nLevels()-1 && L.nCoarse <= 64 && nNan == 0)   // coarsest: dense LDL pivot signs (definiteness)
            {
                const int m = L.nCoarse;
                std::vector<scalar> M(m*m, 0.0);
                for (int c = 0; c < m; ++c)
                    M[c*m+c] = d[c];
                for (int f = 0; f < L.nCoarseFaces; ++f)
                {
                    M[oo[f]*m+nn[f]] = u[f];
                    M[nn[f]*m+oo[f]] = lo[f];
                }
                int npos = 0, nneg = 0, nzero = 0;                      // symmetric LDL^T (no pivoting), pivot signs
                std::vector<scalar> A2 = M;
                for (int i = 0; i < m; ++i)
                {
                    scalar piv = A2[i*m+i];
                    if (std::fabs(piv) < 1e-300)
                    {
                        ++nzero;
                        continue;
                    }
                    if (piv > 0) ++npos;
                    else ++nneg;
                    for (int j = i+1; j < m; ++j)
                    {
                        const scalar fct = A2[j*m+i]/piv;
                        for (int kk = i; kk < m; ++kk)
                            A2[j*m+kk] -= fct*A2[i*m+kk];
                    }
                }
                std::fprintf(stderr, "[SA]   coarsest LDL pivots: pos=%d neg=%d zero=%d  -> %s\n",
                             npos, nneg, nzero, (npos==0||nneg==0) ? "DEFINITE" : "INDEFINITE");
            }
        }
    }
    amgGatherCsr64(A);
    // AMGData::coarseUpperTransient: read by nothing until the next call on a grid whose products are its rows, and on the coarsest
    // when its factorisation is this call's
    if (A.coarseUpperTransient)
    {
        const int G = A.nLevels();
        for (int k = 0; k < G; ++k)
        {
            AMGLevel& L = A.level[k];
            const int g = k + 1;
            const bool rows = g < static_cast<int>(A.csr64Val.size()) && A.csr64Val[g].size() > 0;
            const bool factorised = g == G && A.coarseLUn == L.nCoarse;
            if ((g < G && rows) || factorised) L.cUpper = DeviceBuffer<scalar>();
        }
    }
}

// BRAE_POOL_STATS=1: every device buffer of the hierarchy by name and grid, bytes and element count, in one line a grid and a
// total -- the structure a pool census attributes by call site only (DevicePool::reportSites). `who` names the hierarchy, and
// `fine` its finest grid's matrix where the holder keeps one beside it (0 bytes when not). A memory census of a large
// transient case, 2026-11-21; nothing here touches the device
void amgMemoryReport(
    const AMGData& A,
    const char* who,
    const char* when)
{
    std::size_t total = 0;
    std::string line;
    std::size_t lineBytes = 0;
    auto add = [&](const char* name, std::size_t bytes, std::size_t count)
    {
        if (bytes == 0) return;
        char b[96];
        std::snprintf(b, sizeof b, " %s=%zu/%zu", name, bytes, count);
        line += b;
        lineBytes += bytes;
    };
    auto addL = [&](const char* name, const DeviceBuffer<label>& x) { add(name, x.size()*sizeof(label), x.size()); };
    auto addS = [&](const char* name, const DeviceBuffer<scalar>& x) { add(name, x.size()*sizeof(scalar), x.size()); };
    auto addF = [&](const char* name, const DeviceBuffer<float>& x) { add(name, x.size()*sizeof(float), x.size()); };
    auto addI = [&](const char* name, const DeviceBuffer<int>& x) { add(name, x.size()*sizeof(int), x.size()); };
    auto flush = [&](const std::string& head)
    {
        std::fprintf(stderr, "[amg-mem] %s %s %s bytes %zu:%s\n", when, who, head.c_str(), lineBytes, line.c_str());
        total += lineBytes;
        line.clear();
        lineBytes = 0;
    };
    const int G = A.nLevels();
    for (int k = 0; k < G; ++k)
    {
        const AMGLevel& L = A.level[k];
        addL("map", L.map);
        addL("cOwn", L.cOwn);
        addL("cNei", L.cNei);
        addL("cOwnerStart", L.cOwnerStart);
        addL("cLosort", L.cLosort);
        addL("cLosortStart", L.cLosortStart);
        addL("faceRestrict", L.faceRestrict);
        addL("faceFlip", L.faceFlip);
        addS("cDiag", L.cDiag);
        addS("cUpper", L.cUpper);
        addS("cLower", L.cLower);
        addL("galCellStart", L.galCellStart);
        addL("galCellList", L.galCellList);
        addL("galDFaceStart", L.galDFaceStart);
        addL("galDFaceList", L.galDFaceList);
        addL("galFaceStart", L.galFaceStart);
        addL("galFaceList", L.galFaceList);
        addL("galFaceFlipList", L.galFaceFlipList);
        addL("Prow", L.Prow);
        addL("Pcol", L.Pcol);
        addS("Pval", L.Pval);
        addF("PvalF", L.PvalF);
        addL("rapSrcKind", L.rapSrcKind);
        addL("rapSrcIdx", L.rapSrcIdx);
        addL("rapDstKind", L.rapDstKind);
        addL("rapDstIdx", L.rapDstIdx);
        addS("rapW", L.rapW);
        addL("Rrow", L.Rrow);
        addL("Rfine", L.Rfine);
        addS("Rval", L.Rval);
        addF("RvalF", L.RvalF);
        addL("rapStart", L.rapStart);
        addS("Rterm", L.Rterm);
        addF("RtermF", L.RtermF);
        addS("rapTerm", L.rapTerm);
        char head[128];
        std::snprintf(head, sizeof head, "level %d (grid %d->%d, %d -> %d cells, %d coarse faces)", k, k, k + 1, L.nFine, L.nCoarse,
                      L.nCoarseFaces);
        flush(head);
    }
    for (int g = 0; g <= G; ++g)
    {
        auto at = [g](const auto& v) -> decltype(&v[0]) { return static_cast<std::size_t>(g) < v.size() ? &v[g] : nullptr; };
        if (const GridColoring* c = at(A.coloring))
        {
            addL("gsCells", c->cells);
            addL("gsStart", c->start);
            addL("gsRowStart", c->rowStart);
            addL("gsRowNbr", c->rowNbr);
            addL("gsRowSrc", c->rowSrc);
            addS("gsCoeff", c->coeff);
            addS("gsDiagP", c->diagP);
            addS("gsBP", c->bP);
            addS("gsPsiP", c->psiP);
        }
        if (const DeviceBuffer<scalar>* x = at(A.vAx)) addS("vAx", *x);
        if (const DeviceBuffer<scalar>* x = at(A.vR)) addS("vR", *x);
        if (const DeviceBuffer<scalar>* x = at(A.vX)) addS("vX", *x);
        if (const DeviceBuffer<scalar>* x = at(A.vB)) addS("vB", *x);
        if (const DeviceBuffer<scalar>* x = at(A.vD)) addS("vD", *x);
        if (const DeviceBuffer<scalar>* x = at(A.vPc)) addS("vPc", *x);
        if (const DeviceBuffer<float>* x = at(A.fDiag)) addF("fDiag", *x);
        if (const DeviceBuffer<float>* x = at(A.fUpper)) addF("fUpper", *x);
        if (const DeviceBuffer<float>* x = at(A.fLower)) addF("fLower", *x);
        if (const DeviceBuffer<float>* x = at(A.vAxF)) addF("vAxF", *x);
        if (const DeviceBuffer<float>* x = at(A.vRF)) addF("vRF", *x);
        if (const DeviceBuffer<float>* x = at(A.vXF)) addF("vXF", *x);
        if (const DeviceBuffer<float>* x = at(A.vBF)) addF("vBF", *x);
        if (const DeviceBuffer<label>* x = at(A.csrRow)) addL("csrRow", *x);
        if (const DeviceBuffer<label>* x = at(A.csrCol)) addL("csrCol", *x);
        if (const DeviceBuffer<label>* x = at(A.csrSrc)) addL("csrSrc", *x);
        if (const DeviceBuffer<float>* x = at(A.csrVal)) addF("csrVal", *x);
        if (const DeviceBuffer<label>* x = at(A.csr64Row)) addL("csr64Row", *x);
        if (const DeviceBuffer<label>* x = at(A.csr64Col)) addL("csr64Col", *x);
        if (const DeviceBuffer<label>* x = at(A.csr64Src)) addL("csr64Src", *x);
        if (const DeviceBuffer<scalar>* x = at(A.csr64Val)) addS("csr64Val", *x);
        char head[64];
        std::snprintf(head, sizeof head, "grid %d", g);
        flush(head);
    }
    addS("sScNum", A.sScNum);
    addS("sScDen", A.sScDen);
    addS("sScAlpha", A.sScAlpha);
    addS("sZrOld", A.sZrOld);
    addS("wA", A.wA);
    addS("rA", A.rA);
    addS("keptDiag", A.keptDiag);
    addS("keptUpper", A.keptUpper);
    addS("keptLower", A.keptLower);
    addI("keptDiffers", A.keptDiffers);
    addS("coarseLU", A.coarseLU);
    addI("coarsePiv", A.coarsePiv);
    addS("cdFc", A.coarseDirect.fc);
    addS("cdF2", A.coarseDirect.f2);
    addS("cdWork", A.coarseDirect.work);
    addS("cdProbe", A.coarseDirect.probe);
    std::size_t pair = A.pair.off.size()*sizeof(label) + A.pair.w.size()*sizeof(scalar) + A.pair.ifc.size()*sizeof(scalar)
                     + A.pair.dense.size()*sizeof(scalar) + A.pair.term.size()*sizeof(scalar) + A.pair.chunkSum.size()*sizeof(scalar)
                     + A.pair.strip.size()*sizeof(scalar);
    for (const auto& v : A.pair.own) pair += v.size()*sizeof(label);
    for (const auto& v : A.pair.nbr) pair += v.size()*sizeof(label);
    for (const auto& v : A.pair.ownCells) pair += v.size()*sizeof(label);
    for (const auto& v : A.pair.ownStart) pair += v.size()*sizeof(label);
    for (const auto& v : A.pair.ownFaces) pair += v.size()*sizeof(label);
    add("pair", pair, 0);
    if (A.pcgCache)
    {
        const PCGGraphCache& c = *A.pcgCache;
        addS("pcgPA", c.pA);
        addS("pcgAx", c.Ax);
        addS("pcgB", c.gB);
        addS("pcgDiag", c.gDiag);
        addS("pcgUpper", c.gUpper);
        addS("pcgLower", c.gLower);
        addS("pcgCycCoeff", c.gCycCoeff);
        addS("pcgCycJump", c.gCycJump);
        addS("pcgAmiIfc", c.gAmiIfc);
        addS("pcgAmiJump", c.gAmiJump);
    }
    flush("hierarchy-wide");
    std::fprintf(stderr, "[amg-mem] %s %s total %zu bytes (%.3f GiB) over %d levels\n", when, who, total, total/1073741824.0, G);
}

// the same for a matrix a holder keeps beside its hierarchy (its finest grid, an operator's copy)
void lduMemoryReport(
    const DeviceLduMatrix& M,
    const char* who,
    const char* when)
{
    const std::size_t s = sizeof(scalar);
    const std::size_t l = sizeof(label);
    const std::size_t total = (M.diag.size() + M.upper.size() + M.lower.size())*s
                            + (M.owner.size() + M.nei.size() + M.ownerStart.size() + M.losort.size() + M.losortStart.size())*l;
    std::fprintf(stderr, "[amg-mem] %s %s ldu %d cells %d faces bytes %zu: diag=%zu upper=%zu lower=%zu owner=%zu nei=%zu ownerStart=%zu "
                 "losort=%zu losortStart=%zu\n", when, who, M.nCells, M.nFaces, total, M.diag.size()*s, M.upper.size()*s, M.lower.size()*s,
                 M.owner.size()*l, M.nei.size()*l, M.ownerStart.size()*l, M.losort.size()*l, M.losortStart.size()*l);
}

} // namespace brae
