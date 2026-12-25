// AMG V-cycle: the recursive FP64 V-cycle (vcycleAt) + its mixed-precision FP32 mirror (amgCastFP32/vcycleAtF)
// + the public entry points (amgVCycleApply / amgPrepareFP32). Each level: pre-smooth, restrict residual, recurse,
// prolong+scale the correction, post-smooth; the coarsest level dispatches to the coarse solvers. Smoothers
// (ensureSpectrum/chebyshevSmooth/twoStageGSSmooth/gsSweep) + coarse solvers are called across TUs via the AMG
// headers. Verbatim split of device_amg.cu -- no logic change. The PCG drivers (device_amg.cu) call vcycleAt/
// vcycleAtF/amgCastFP32 (external linkage) via local decls there.
#include <chrono>
#include "device_amg.cuh"          // AMGData / AMGLevel / GridColoring / DeviceLduView / DeviceSolverPerf
#include "device_amg_split.cuh"    // BRAE_AMG_PCG_SPLIT: a lap after every part of a cycle
#include "device_amg_detail.cuh"   // constants (OMEGA/NPRE/NPOST/CHEB_*/SB_*/NCOARSE_CG) + env flags + nBlocks/TPB
#include "device_amg_internal.cuh" // LduF/lduF/cast_/amulF, gsSweep + smoother decls (ensureSpectrum/cheb/tsGS)
#include "device_amg_coarse.cuh"   // deviceCoarsePCG / deviceCoarseJacobiSingleBlock
#include "amg_kernels.cuh"         // zeroT/smoothT/residualT/restrictT/prolongT<T>
#include "device_ldu.cuh"          // DeviceLduView / deviceAmul
#include "device_blas.cuh"         // deviceCopy / deviceDot / deviceReciprocalV
#include "memx.cuh"                // the memory switches and their profile
#include <cuda_runtime.h>
#include <cstdio>
#include <limits>
#include <vector>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace brae {

// The V-cycle options that are only valid for a SYMMETRIC operator. Each names itself and what to set
// instead, and each throws on its own so a message never has to be read as a list. Called by vcycleAt on
// every asymmetric entry with (useChebyshev(), amg.corrScaling, amg.saSmooth).
void amgRefuseAsymmetric(
    bool chebyshev,
    bool corrScaling,
    bool smoothedAggregation)
{
    if (chebyshev)
    {
        // chebyshevSmooth runs the polynomial over [lambdaMax/CHEB_EIGRATIO, CHEB_UPPER_SAFETY*lambdaMax]
        // (device_amg_smoothers.cu:153-190), an interval estimated by a power iteration that converges to a
        // dominant REAL eigenvalue. An asymmetric operator's spectrum is complex, so the interval does not
        // cover it, and an under-covered Chebyshev polynomial AMPLIFIES the modes it misses.
        throw std::runtime_error(
            "brae AMG V-cycle: the Chebyshev smoother (BRAE_CHEBYSHEV) is not valid for an ASYMMETRIC "
            "matrix -- its spectral interval comes from a power iteration that presumes a dominant real "
            "eigenvalue, and an interval that under-covers the spectrum amplifies the modes it misses. "
            "Unset BRAE_CHEBYSHEV (weighted Jacobi, the default) or use BRAE_AMG_GS / BRAE_AMG_TSGS, "
            "which are asymmetric-safe.");
    }
    if (corrScaling)
    {
        // OpenFOAM makes the same refusal by construction: GAMGSolver.C:82 sets
        // scaleCorrection_(matrix.symmetric()), so the scaled correction is off for an asymmetric matrix.
        throw std::runtime_error(
            "brae AMG V-cycle: coarse-correction scaling is not valid for an ASYMMETRIC matrix -- the "
            "line search alpha = (r.c)/(c.Ac) rests on c.Ac being the A-norm of c, which needs a "
            "symmetric A. OpenFOAM disables it the same way (GAMGSolver.C:82, "
            "scaleCorrection_(matrix.symmetric())). Pass corrScaling = false.");
    }
    if (smoothedAggregation)
    {
        throw std::runtime_error(
            "brae AMG V-cycle: smoothed aggregation (BRAE_AMG_SA) is not supported for an ASYMMETRIC "
            "matrix -- its prolongator is smoothed with a SYMMETRIC proxy Laplacian built from the face "
            "weights (device_amg.cu:442-467), and its restriction scatters atomically, so the result is "
            "not reproducible (device_amg.cu:1036-1038). It is untested on an asymmetric operator. "
            "Unset BRAE_AMG_SA (pairwise agglomeration with injection, the default).");
    }
}

namespace {
__global__
void prolongToK(
    int nF,
    const label* __restrict__ map,
    const scalar* __restrict__ xc,
    scalar* __restrict__ pc)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c < nF) pc[c] = xc[map[c]];   // prolong INTO pc (not added yet)
}
// Smoothed-aggregation sparse prolongator apply (BRAE_AMG_SA): restrict = P^T, prolong = P. Templated on the
// value type, as the cycles' other work kernels are: T = scalar is the double-precision cycle's kernel as it
// was, T = float the single-precision cycle's, over the prolongator's values cast once (AMGLevel::PvalF).
// restrict: rc += P^T r  (each fine cell f scatters val*r[f] into its coarse columns, atomically).
template <typename T>
__global__
void restrictSparseT(
    int nF,
    const label* __restrict__ rowPtr,
    const label* __restrict__ col,
    const T* __restrict__ val,
    const T* __restrict__ r,
    T* __restrict__ rc)
{
    const int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= nF) return;
    const T rf = r[f];
    for (int k = rowPtr[f]; k < rowPtr[f+1]; ++k)
        atomicAdd(&rc[col[k]], val[k]*rf);
}
// restrict in a fixed order, rc = P^T r over P^T by coarse row (AMGLevel::Rrow, Rfine, Rval -- amgSaFixedOrder),
// two launches (AMGLevel::rapStart has why two): every entry's product, a thread an entry...
template <typename T>
__global__
void restrictTermsT(
    int nnz,
    const label* __restrict__ fine,
    const T* __restrict__ val,
    const T* __restrict__ r,
    T* __restrict__ term)
{
    const int k = blockIdx.x*blockDim.x + threadIdx.x;
    if (k >= nnz) return;
    term[k] = val[k]*r[fine[k]];
}

// ...then each coarse cell's run of them added in order, a thread a cell. Writes rc, so no zeroing first.
template <typename T>
__global__
void restrictSumT(
    int nC,
    int reversed,
    const label* __restrict__ rowPtr,
    const T* __restrict__ term,
    T* __restrict__ rc)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= nC) return;
    const int lo = rowPtr[c];
    const int hi = rowPtr[c + 1];
    T acc = 0;
    for (int j = 0; j < hi - lo; ++j)
    {
        acc += term[reversed ? hi - 1 - j : lo + j];
    }
    rc[c] = acc;
}
// prolong (ADD): x[f] += sum_k P[f][k]*xc[col], the smoothed-P twin of prolongT.
template <typename T>
__global__
void prolongSparseT(
    int nF,
    const label* __restrict__ rowPtr,
    const label* __restrict__ col,
    const T* __restrict__ val,
    const T* __restrict__ xc,
    T* __restrict__ x)
{
    const int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= nF) return;
    T s = T(0);
    for (int k = rowPtr[f]; k < rowPtr[f+1]; ++k)
        s += val[k]*xc[col[k]];
    x[f] += s;
}
// prolong (SET): pc[f] = sum_k P[f][k]*xc[col], the corrScaling line-search path (writes pc, not added yet).
__global__
void prolongToSparseK(
    int nF,
    const label* __restrict__ rowPtr,
    const label* __restrict__ col,
    const scalar* __restrict__ val,
    const scalar* __restrict__ xc,
    scalar* __restrict__ pc)
{
    const int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= nF) return;
    scalar s = 0.0;
    for (int k = rowPtr[f]; k < rowPtr[f+1]; ++k)
        s += val[k]*xc[col[k]];
    pc[f] = s;
}

// THE COUPLED PAIR'S TERM OF A PRODUCT, on any grid (AMGPair): y[own] += ifc*sum_k w[k]*x[nbr[k]] over a face's
// slots -- lduMatrix::Amul's interface update, cyclicAMIFvPatchField::updateInterfaceMatrix on the fine grid.
// `off` null is a one-to-one pair: one slot a face, weight 1. Atomic, as the fine product's own interface
// kernels are: a cell may own several of the pair's faces.
template <typename T>
__global__
void pairAddT(
    int n,
    const label* __restrict__ own,
    const label* __restrict__ nbr,
    const label* __restrict__ off,
    const T* __restrict__ w,
    const T* __restrict__ ifc,
    const T* __restrict__ x,
    T* __restrict__ y)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    T s = T(0);
    if (off)
    {
        for (int k = off[i]; k < off[i+1]; ++k)
        {
            s += w[k]*x[nbr[k]];
        }
    }
    else
    {
        s = x[nbr[i]];
    }
    atomicAdd(&y[own[i]], ifc[i]*s);
}
// The same term with a cell's faces added in face order (AMGPair::ownCells): one thread an own cell.
template <typename T>
__global__
void pairGatherT(
    int nOwn,
    const label* __restrict__ cells,
    const label* __restrict__ start,
    const label* __restrict__ faces,
    const label* __restrict__ nbr,
    const label* __restrict__ off,
    const T* __restrict__ w,
    const T* __restrict__ ifc,
    const T* __restrict__ x,
    T* __restrict__ y)
{
    const int j = blockIdx.x*blockDim.x + threadIdx.x;
    if (j >= nOwn) return;
    const int c = cells[j];
    T acc = y[c];
    for (int f = start[j]; f < start[j+1]; ++f)
    {
        const int i = faces[f];
        T s = T(0);
        if (off)
        {
            for (int k = off[i]; k < off[i+1]; ++k)
            {
                s += w[k]*x[nbr[k]];
            }
        }
        else
        {
            s = x[nbr[i]];
        }
        acc += ifc[i]*s;
    }
    y[c] = acc;
}
// ...AND A GRID'S DENSE MATRIX, in two launches. One thread a ROW walking the row's faces was the first cut:
// a coarse cell owns thousands of the pair's faces, and that walk -- made at every solve -- was what the
// ordered sums cost (MEASURED on mixerVesselAMI: the p_rgh iterations 255 -> 302 ms a step and pcorr's 49 ->
// 70, all of it here; the products themselves 0.6% of the step). So each chunk of a row's faces is summed
// into a strip of its own, one thread a chunk...
template <typename T>
__global__
void pairDenseChunkT(
    int nChunks,
    const label* __restrict__ chunkStart,
    const label* __restrict__ faces,
    const label* __restrict__ nbr,
    const label* __restrict__ off,
    const T* __restrict__ w,
    const T* __restrict__ ifc,
    int nC,
    T* __restrict__ strip)
{
    const int q = blockIdx.x*blockDim.x + threadIdx.x;
    if (q >= nChunks) return;
    T* row = strip + static_cast<std::size_t>(q)*nC;
    for (int f = chunkStart[q]; f < chunkStart[q+1]; ++f)
    {
        const int i = faces[f];
        if (!off)
        {
            row[nbr[i]] += ifc[i];
            continue;
        }
        for (int k = off[i]; k < off[i+1]; ++k)
        {
            row[nbr[k]] += ifc[i]*w[k];
        }
    }
}
// ...and a row's strips are added entry by entry in chunk order, one thread an entry of an own cell's row
template <typename T>
__global__
void pairDenseMergeT(
    int nOwn,
    int nC,
    const label* __restrict__ cells,
    const label* __restrict__ cellChunk,
    const T* __restrict__ strip,
    T* __restrict__ dense)
{
    const long long t = static_cast<long long>(blockIdx.x)*blockDim.x + threadIdx.x;
    if (t >= static_cast<long long>(nOwn)*nC) return;
    const int j = static_cast<int>(t/nC);
    const int c = static_cast<int>(t%nC);
    T acc = T(0);
    for (int q = cellChunk[j]; q < cellChunk[j+1]; ++q)
    {
        acc += strip[static_cast<std::size_t>(q)*nC + c];
    }
    dense[static_cast<std::size_t>(cells[j])*nC + c] = acc;
}
// THE SAME SUM IN TWO OR THREE LAUNCHES, for a grid where a cell owns many faces (AMGPair::chunkStart has why).
// Every face's term, in the by-own order, one thread a face...
template <typename T>
__global__
void pairTermsT(
    int n,
    const label* __restrict__ faces,
    const label* __restrict__ nbr,
    const label* __restrict__ off,
    const T* __restrict__ w,
    const T* __restrict__ ifc,
    const T* __restrict__ x,
    T* __restrict__ term)
{
    const int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= n) return;
    const int i = faces[f];
    T s = T(0);
    if (off)
    {
        for (int k = off[i]; k < off[i+1]; ++k)
        {
            s += w[k]*x[nbr[k]];
        }
    }
    else
    {
        s = x[nbr[i]];
    }
    term[f] = ifc[i]*s;
}
// ...then a cell's run of them added to it in order, one thread a cell (a run of up to PAIR_DIRECT_MAX)...
template <typename T>
__global__
void pairRunSumT(
    int nOwn,
    const label* __restrict__ cells,
    const label* __restrict__ start,
    const T* __restrict__ term,
    T* __restrict__ y)
{
    const int j = blockIdx.x*blockDim.x + threadIdx.x;
    if (j >= nOwn) return;
    const int c = cells[j];
    T acc = y[c];
    for (int f = start[j]; f < start[j+1]; ++f)
    {
        acc += term[f];
    }
    y[c] = acc;
}
// ...or, where a cell's run is longer than that, each chunk of PAIR_CHUNK terms summed in order first
template <typename T>
__global__
void pairChunkSumT(
    int nChunks,
    const label* __restrict__ chunkStart,
    const T* __restrict__ term,
    T* __restrict__ chunkSum)
{
    const int q = blockIdx.x*blockDim.x + threadIdx.x;
    if (q >= nChunks) return;
    T acc = T(0);
    for (int f = chunkStart[q]; f < chunkStart[q+1]; ++f)
    {
        acc += term[f];
    }
    chunkSum[q] = acc;
}
// ...and a cell's chunks added to it in order
template <typename T>
__global__
void pairCellSumT(
    int nOwn,
    const label* __restrict__ cells,
    const label* __restrict__ cellChunk,
    const T* __restrict__ chunkSum,
    T* __restrict__ y)
{
    const int j = blockIdx.x*blockDim.x + threadIdx.x;
    if (j >= nOwn) return;
    const int c = cells[j];
    T acc = y[c];
    for (int q = cellChunk[j]; q < cellChunk[j+1]; ++q)
    {
        acc += chunkSum[q];
    }
    y[c] = acc;
}
// the terms a chunk holds, and the most faces a cell may own for one thread to walk them (pairGatherT)
// The faces a cell may own for one thread to walk them and their neighbour slots (pairGatherT); for one thread
// to add their ready terms (pairRunSumT); and the terms a chunk holds beyond that. MEASURED on mixerVesselAMI,
// the p_rgh iterations, ms a step, as each form was tried: the atomic adds 255; one thread a cell walking every
// face on every grid 580; a thread a chunk of 32 faces walking them 46 more than a thread a face making the
// terms first; and with these three, 267 -- 12 over the atomic adds, 1.6% of the step with pcorr's 2.
constexpr int PAIR_GATHER_MAX = 16;
constexpr int PAIR_DIRECT_MAX = 512;
constexpr int PAIR_CHUNK = 64;
// BRAE_CONTROL_PAIR_SUMS_UNORDERED=1 (DeviceCyclic::ifRank has it): the atomic adds a face, as they were
inline bool pairSumsUnordered()
{
    static const bool on = std::getenv("BRAE_CONTROL_PAIR_SUMS_UNORDERED") != nullptr;
    return on;
}
// the control's negation (BRAE_CONTROL_AMG_PAIR_WRONG_SIGN)
__global__
void pairNegateK(
    int n,
    scalar* __restrict__ ifc)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) ifc[i] = -ifc[i];
}
// a grid's cell of each pair entry, from the grid above's: coarse[i] = map[fine[i]]
__global__
void pairMapK(
    int n,
    const label* __restrict__ map,
    const label* __restrict__ fine,
    label* __restrict__ coarse)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) coarse[i] = map[fine[i]];
}
// the largest grid, in cells, whose pair is held dense (AMGPair::denseF): 1,024 squared is 4 MB of floats
constexpr int PAIR_DENSE_MAX = 1024;

// y += D x for the pair held dense on a small grid (AMGPair::denseF): a row a thread
__global__
void pairDenseMulK(
    int nC,
    const float* __restrict__ dense,
    const float* __restrict__ x,
    float* __restrict__ y)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= nC) return;
    const float* row = dense + static_cast<std::size_t>(i)*nC;
    float s = 0.0f;
    for (int j = 0; j < nC; ++j)
    {
        s += row[j]*x[j];
    }
    y[i] += s;
}
// the pair's entries of a grid's dense matrix: dense[own][nbr] += ifc*w, into a zeroed n*n
template <typename T>
__global__
void pairDenseK(
    int n,
    const label* __restrict__ own,
    const label* __restrict__ nbr,
    const label* __restrict__ off,
    const T* __restrict__ w,
    const T* __restrict__ ifc,
    int nC,
    T* __restrict__ dense)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (!off)
    {
        atomicAdd(&dense[own[i]*nC + nbr[i]], ifc[i]);
        return;
    }
    for (int k = off[i]; k < off[i+1]; ++k)
    {
        atomicAdd(&dense[own[i]*nC + nbr[k]], ifc[i]*w[k]);
    }
}

// Energy-minimising coarse-correction scale (OF GAMG): alpha = (r . c)/(c . Ac), guarded since c.Ac = ||c||_A^2 >= 0.
__global__
void scaleFactorK(
    const scalar* __restrict__ num,
    const scalar* __restrict__ den,
    scalar* __restrict__ out)
{
    if (threadIdx.x==0 && blockIdx.x==0)
    {
        const scalar d = *den;
        *out = (d > 1e-30) ? (*num)/d : 1.0;
    }
}
} // anon

void amgCouplePair(
    AMGData& amg,
    const DeviceLduView& A)
{
    AMGPair& p = amg.pair;
    static const bool uncoupled = std::getenv("BRAE_CONTROL_AMG_PAIR_UNCOUPLED") != nullptr;
    const int n = A.nCyc > 0 ? A.nCyc : A.nAmi;
    const int G = amg.nLevels();
    // a hierarchy that holds the pair in its own coarse matrices is handed nothing more (AMGData::
    // pairInCoarseMatrices); BRAE_CONTROL_AMG_PAIR_TWICE=1 is the gate's control and couples it all the same
    static const bool twice = std::getenv("BRAE_CONTROL_AMG_PAIR_TWICE") != nullptr;
    const bool heldAlready = amg.pairInCoarseMatrices && !twice;
    if (n > 0 && amg.pairInCoarseMatrices)
    {
        static bool saidHeld = false;
        if (!saidHeld)
        {
            saidHeld = true;
            std::printf(twice
                ? "  *** CONTROL MODE (BRAE_CONTROL_AMG_PAIR_TWICE): the matrix's coupled pair is carried on every "
                  "grid of a hierarchy whose coarse matrices hold it already\n"
                : "  AMG-PCG: the hierarchy's own coarse matrices hold the matrix's coupled pair (%d faces); it is "
                  "not carried on the grids a second time\n", n);
        }
    }
    if (n == 0 || uncoupled || amg.saSmooth || G == 0 || heldAlready)
    {
        if (p.n != 0)
        {
            p.n = 0;
            ++p.epoch;
        }
        return;
    }
    if (A.nCyc > 0 && A.nAmi > 0)
    {
        throw std::runtime_error(
            "brae AMG: the matrix view carries a one-to-one pair AND an AMI stencil. deviceLduViewPair hands "
            "the pair in one form or the other; the hierarchy carries one.");
    }
    const bool stencil = A.nAmi > 0;
    int nSlots = n;
    if (stencil)
    {
        label last = 0;
        cudaCheck(cudaMemcpy(&last, A.amiOff + n, sizeof(label), cudaMemcpyDeviceToHost), "pair slots");
        nSlots = static_cast<int>(last);
    }
    static bool said = false;
    if (!said)
    {
        said = true;
        std::printf("  AMG-PCG: the matrix's coupled pair (%d faces, %d neighbour slots) is carried on every grid "
                    "of the hierarchy; BRAE_CONTROL_AMG_PAIR_UNCOUPLED=1 leaves the hierarchy without it\n",
                    n, nSlots);
    }
    // the buffers a captured cycle reads: when one moves, the cycle is captured again (AMGPair::epoch)
    bool moved = p.n == 0 || p.stencil != stencil || static_cast<int>(p.own.size()) != G + 1;
    p.own.resize(static_cast<std::size_t>(G) + 1);
    p.nbr.resize(static_cast<std::size_t>(G) + 1);
    const auto sized = [&moved](
        auto& buffer,
        std::size_t count)
    {
        if (buffer.size() == count) return;
        buffer.resize(count);
        moved = true;
    };
    for (int g = 0; g <= G; ++g)
    {
        sized(p.own[static_cast<std::size_t>(g)], static_cast<std::size_t>(n));
        sized(p.nbr[static_cast<std::size_t>(g)], static_cast<std::size_t>(nSlots));
    }
    sized(p.ifc, static_cast<std::size_t>(n));
    sized(p.ifcF, static_cast<std::size_t>(n));
    sized(p.off, stencil ? static_cast<std::size_t>(n) + 1 : 0);
    sized(p.w, stencil ? static_cast<std::size_t>(nSlots) : 0);
    sized(p.wF, stencil ? static_cast<std::size_t>(nSlots) : 0);
    // the fine pair, copied: the view's arrays are the caller's and may move between solves
    const std::size_t nb = static_cast<std::size_t>(n);
    const std::size_t ns = static_cast<std::size_t>(nSlots);
    cudaCheck(cudaMemcpyAsync(p.own[0].data(), stencil ? A.amiOwn : A.cycOwn, nb*sizeof(label),
                              cudaMemcpyDeviceToDevice, cudaStreamPerThread), "pair own");
    cudaCheck(cudaMemcpyAsync(p.nbr[0].data(), stencil ? A.amiNbr : A.cycNbr, ns*sizeof(label),
                              cudaMemcpyDeviceToDevice, cudaStreamPerThread), "pair nbr");
    cudaCheck(cudaMemcpyAsync(p.ifc.data(), stencil ? A.amiIfc : A.cycCoeff, nb*sizeof(scalar),
                              cudaMemcpyDeviceToDevice, cudaStreamPerThread), "pair coefficients");
    // BRAE_CONTROL_AMG_PAIR_WRONG_SIGN=1 is a gate's CONTROL, deliberately wrong: the hierarchy's copy of the
    // coefficients negated, so every grid's cycle couples the two sides with the opposite sign to the matrix's.
    static const bool wrongSign = std::getenv("BRAE_CONTROL_AMG_PAIR_WRONG_SIGN") != nullptr;
    if (wrongSign)
    {
        pairNegateK<<<nBlocks(n),TPB>>>(n, p.ifc.data());
    }
    cast_<scalar,float><<<nBlocks(n),TPB>>>(n, p.ifc.data(), p.ifcF.data());
    if (stencil)
    {
        cudaCheck(cudaMemcpyAsync(p.off.data(), A.amiOff, (nb + 1)*sizeof(label), cudaMemcpyDeviceToDevice,
                                  cudaStreamPerThread), "pair offsets");
        cudaCheck(cudaMemcpyAsync(p.w.data(), A.amiW, ns*sizeof(scalar), cudaMemcpyDeviceToDevice,
                                  cudaStreamPerThread), "pair weights");
        cast_<scalar,float><<<nBlocks(nSlots),TPB>>>(nSlots, p.w.data(), p.wF.data());
    }
    // ...and mapped down the grids
    for (int g = 1; g <= G; ++g)
    {
        const label* map = amg.level[static_cast<std::size_t>(g) - 1].map.data();
        pairMapK<<<nBlocks(n),TPB>>>(n, map, p.own[static_cast<std::size_t>(g) - 1].data(),
                                     p.own[static_cast<std::size_t>(g)].data());
        pairMapK<<<nBlocks(nSlots),TPB>>>(nSlots, map, p.nbr[static_cast<std::size_t>(g) - 1].data(),
                                          p.nbr[static_cast<std::size_t>(g)].data());
    }
    cudaCheck(cudaGetLastError(), "pair mapped down the grids");
    // ...and listed by own cell on every grid (AMGPair::ownCells), once: a counting sort of each grid's list
    // on the host, the faces of a cell left in face order
    if (p.byOwnFaces != n || p.byOwnAddressing != A.addressingId
     || p.ownCells.size() != static_cast<std::size_t>(G) + 1)
    {
        p.ownCells.clear();
        p.ownStart.clear();
        p.ownFaces.clear();
        p.ownCells.resize(static_cast<std::size_t>(G) + 1);
        p.ownStart.resize(static_cast<std::size_t>(G) + 1);
        p.ownFaces.resize(static_cast<std::size_t>(G) + 1);
        p.chunkStart.clear();
        p.cellChunk.clear();
        p.chunkStart.resize(static_cast<std::size_t>(G) + 1);
        p.cellChunk.resize(static_cast<std::size_t>(G) + 1);
        p.mostFaces.assign(static_cast<std::size_t>(G) + 1, 0);
        std::size_t mostChunks = 0;
        for (int g = 0; g <= G; ++g)
        {
            const std::size_t gg = static_cast<std::size_t>(g);
            const std::vector<label> own = p.own[gg].host();
            const int ng = g == 0 ? A.nCells : amg.level[gg - 1].nCoarse;
            std::vector<label> count(static_cast<std::size_t>(ng) + 1, 0);
            for (const label c : own)
            {
                ++count[static_cast<std::size_t>(c) + 1];
            }
            std::vector<label> cells;
            std::vector<label> start;
            std::vector<label> slot(static_cast<std::size_t>(ng), 0);
            label at = 0;
            for (int c = 0; c < ng; ++c)
            {
                const label k = count[static_cast<std::size_t>(c) + 1];
                if (k == 0) continue;
                cells.push_back(c);
                start.push_back(at);
                slot[static_cast<std::size_t>(c)] = at;
                at += k;
            }
            start.push_back(at);
            std::vector<label> faces(own.size(), 0);
            for (std::size_t i = 0; i < own.size(); ++i)
            {
                faces[static_cast<std::size_t>(slot[static_cast<std::size_t>(own[i])]++)] = static_cast<label>(i);
            }
            p.ownCells[gg].copyFrom(cells);
            p.ownStart[gg].copyFrom(start);
            p.ownFaces[gg].copyFrom(faces);
            // a cell's run of faces cut into chunks of PAIR_CHUNK
            std::vector<label> chunkStart;
            std::vector<label> cellChunk;
            label most = 0;
            for (std::size_t j = 0; j + 1 < start.size(); ++j)
            {
                cellChunk.push_back(static_cast<label>(chunkStart.size()));
                most = std::max(most, start[j + 1] - start[j]);
                for (label f = start[j]; f < start[j + 1]; f += PAIR_CHUNK)
                {
                    chunkStart.push_back(f);
                }
            }
            cellChunk.push_back(static_cast<label>(chunkStart.size()));
            chunkStart.push_back(at);
            mostChunks = std::max(mostChunks, chunkStart.size());
            p.mostFaces[gg] = static_cast<int>(most);
            p.chunkStart[gg].copyFrom(chunkStart);
            p.cellChunk[gg].copyFrom(cellChunk);
        }
        p.term.resize(static_cast<std::size_t>(n));
        p.termF.resize(static_cast<std::size_t>(n));
        p.chunkSum.resize(mostChunks);
        p.chunkSumF.resize(mostChunks);
        p.byOwnFaces = n;
        p.byOwnAddressing = A.addressingId;
        moved = true;
    }
    // ...and summed into a dense matrix on each small grid below the finest and above the coarsest (the coarsest
    // is solved by its LU). BRAE_CONTROL_AMG_PAIR_SPARSE=1 keeps every grid's entries face by face, as before.
    static const bool sparseOnly = std::getenv("BRAE_CONTROL_AMG_PAIR_SPARSE") != nullptr;
    if (p.denseF.size() != static_cast<std::size_t>(G) + 1)
    {
        p.denseF.clear();
        p.denseF.resize(static_cast<std::size_t>(G) + 1);
        moved = true;
    }
    for (int g = 1; g < G; ++g)
    {
        const int ng = amg.level[static_cast<std::size_t>(g) - 1].nCoarse;
        const bool dense = !sparseOnly && ng <= PAIR_DENSE_MAX;
        const std::size_t nn = dense ? static_cast<std::size_t>(ng)*static_cast<std::size_t>(ng) : 0;
        DeviceBuffer<float>& d = p.denseF[static_cast<std::size_t>(g)];
        sized(d, nn);
        if (!dense) continue;
        zeroT<float><<<nBlocks(static_cast<int>(nn)),TPB>>>(static_cast<int>(nn), d.data());
        if (pairSumsUnordered())
        {
            pairDenseK<float><<<nBlocks(n),TPB>>>(n, p.own[static_cast<std::size_t>(g)].data(),
                                                  p.nbr[static_cast<std::size_t>(g)].data(),
                                                  stencil ? p.off.data() : nullptr, p.wF.data(), p.ifcF.data(),
                                                  ng, d.data());
            continue;
        }
        const std::size_t gg = static_cast<std::size_t>(g);
        const int nOwn = static_cast<int>(p.ownCells[gg].size());
        const int nChunks = static_cast<int>(p.chunkStart[gg].size()) - 1;
        const std::size_t nStrip = static_cast<std::size_t>(nChunks)*static_cast<std::size_t>(ng);
        if (p.stripF.size() < nStrip)
        {
            p.stripF.resize(nStrip);
        }
        zeroT<float><<<nBlocks(static_cast<int>(nStrip)),TPB>>>(static_cast<int>(nStrip), p.stripF.data());
        pairDenseChunkT<float><<<nBlocks(nChunks),TPB>>>(
            nChunks, p.chunkStart[gg].data(), p.ownFaces[gg].data(), p.nbr[gg].data(),
            stencil ? p.off.data() : nullptr, p.wF.data(), p.ifcF.data(), ng, p.stripF.data());
        pairDenseMergeT<float><<<nBlocks(nOwn*ng),TPB>>>(
            nOwn, ng, p.ownCells[gg].data(), p.cellChunk[gg].data(), p.stripF.data(), d.data());
    }
    cudaCheck(cudaGetLastError(), "pair dense on the small grids");
    // the coarsest grid's direct solve: the factorisation amgGalerkin made is of the LDU matrix alone
    const int nc = amg.level.back().nCoarse;
    if (amg.coarseLUn == nc && nc > 0)
    {
        const std::size_t nn = static_cast<std::size_t>(nc)*static_cast<std::size_t>(nc);
        p.dense.resize(nn);
        zeroT<scalar><<<nBlocks(static_cast<int>(nn)),TPB>>>(static_cast<int>(nn), p.dense.data());
        const std::size_t gc = static_cast<std::size_t>(G);
        if (pairSumsUnordered())
        {
            pairDenseK<scalar><<<nBlocks(n),TPB>>>(n, p.own[gc].data(), p.nbr[gc].data(),
                                                   stencil ? p.off.data() : nullptr, p.w.data(), p.ifc.data(),
                                                   nc, p.dense.data());
        }
        else
        {
            const int nOwn = static_cast<int>(p.ownCells[gc].size());
            const int nChunks = static_cast<int>(p.chunkStart[gc].size()) - 1;
            const std::size_t nStrip = static_cast<std::size_t>(nChunks)*static_cast<std::size_t>(nc);
            if (p.strip.size() < nStrip)
            {
                p.strip.resize(nStrip);
            }
            zeroT<scalar><<<nBlocks(static_cast<int>(nStrip)),TPB>>>(static_cast<int>(nStrip), p.strip.data());
            pairDenseChunkT<scalar><<<nBlocks(nChunks),TPB>>>(
                nChunks, p.chunkStart[gc].data(), p.ownFaces[gc].data(), p.nbr[gc].data(),
                stencil ? p.off.data() : nullptr, p.w.data(), p.ifc.data(), nc, p.strip.data());
            pairDenseMergeT<scalar><<<nBlocks(nOwn*nc),TPB>>>(
                nOwn, nc, p.ownCells[gc].data(), p.cellChunk[gc].data(), p.strip.data(), p.dense.data());
        }
        cudaCheck(cudaGetLastError(), "pair on the coarsest grid");
        deviceCoarseLUFactor(amg.level.back().coarseView(), amg.coarseLU, amg.coarsePiv, p.dense.data());
        deviceCoarseDirectPrepare(coarseSolveKind(), amg.level.back().coarseView(), p.dense.data(), amg.coarseLU, amg.coarsePiv,
                                  amg.coarseDirect);
    }
    p.n = n;
    p.nSlots = nSlots;
    p.stencil = stencil;
    if (moved) ++p.epoch;
}

namespace {

// the pair's term added to a product on grid g, in the cycle's precision; nothing where there is no pair
inline void pairAdd(
    const AMGData& amg,
    int g,
    const scalar* x,
    scalar* y)
{
    const AMGPair& p = amg.pair;
    if (p.n == 0) return;
    const std::size_t gg = static_cast<std::size_t>(g);
    if (pairSumsUnordered())
    {
        pairAddT<scalar><<<nBlocks(p.n),TPB>>>(p.n, p.own[gg].data(), p.nbr[gg].data(),
                                               p.stencil ? p.off.data() : nullptr, p.w.data(), p.ifc.data(), x, y);
        return;
    }
    const int nOwn = static_cast<int>(p.ownCells[gg].size());
    if (p.mostFaces[gg] <= PAIR_GATHER_MAX)
    {
        pairGatherT<scalar><<<nBlocks(nOwn),TPB>>>(
            nOwn, p.ownCells[gg].data(), p.ownStart[gg].data(), p.ownFaces[gg].data(), p.nbr[gg].data(),
            p.stencil ? p.off.data() : nullptr, p.w.data(), p.ifc.data(), x, y);
        return;
    }
    const int nChunks = static_cast<int>(p.chunkStart[gg].size()) - 1;
    pairTermsT<scalar><<<nBlocks(p.n),TPB>>>(
        p.n, p.ownFaces[gg].data(), p.nbr[gg].data(), p.stencil ? p.off.data() : nullptr, p.w.data(),
        p.ifc.data(), x, p.term.data());
    if (p.mostFaces[gg] <= PAIR_DIRECT_MAX)
    {
        pairRunSumT<scalar><<<nBlocks(nOwn),TPB>>>(
            nOwn, p.ownCells[gg].data(), p.ownStart[gg].data(), p.term.data(), y);
        return;
    }
    pairChunkSumT<scalar><<<nBlocks(nChunks),TPB>>>(
        nChunks, p.chunkStart[gg].data(), p.term.data(), p.chunkSum.data());
    pairCellSumT<scalar><<<nBlocks(nOwn),TPB>>>(
        nOwn, p.ownCells[gg].data(), p.cellChunk[gg].data(), p.chunkSum.data(), y);
}
inline void pairAdd(
    const AMGData& amg,
    int g,
    const float* x,
    float* y)
{
    const AMGPair& p = amg.pair;
    if (p.n == 0) return;
    const std::size_t gg = static_cast<std::size_t>(g);
    if (gg < p.denseF.size() && p.denseF[gg].size() > 0)
    {
        const int ng = amg.level[gg - 1].nCoarse;
        pairDenseMulK<<<nBlocks(ng),TPB>>>(ng, p.denseF[gg].data(), x, y);
        return;
    }
    if (pairSumsUnordered())
    {
        pairAddT<float><<<nBlocks(p.n),TPB>>>(p.n, p.own[gg].data(), p.nbr[gg].data(),
                                              p.stencil ? p.off.data() : nullptr, p.wF.data(), p.ifcF.data(), x, y);
        return;
    }
    const int nOwn = static_cast<int>(p.ownCells[gg].size());
    if (p.mostFaces[gg] <= PAIR_GATHER_MAX)
    {
        pairGatherT<float><<<nBlocks(nOwn),TPB>>>(
            nOwn, p.ownCells[gg].data(), p.ownStart[gg].data(), p.ownFaces[gg].data(), p.nbr[gg].data(),
            p.stencil ? p.off.data() : nullptr, p.wF.data(), p.ifcF.data(), x, y);
        return;
    }
    const int nChunks = static_cast<int>(p.chunkStart[gg].size()) - 1;
    pairTermsT<float><<<nBlocks(p.n),TPB>>>(
        p.n, p.ownFaces[gg].data(), p.nbr[gg].data(), p.stencil ? p.off.data() : nullptr, p.wF.data(),
        p.ifcF.data(), x, p.termF.data());
    if (p.mostFaces[gg] <= PAIR_DIRECT_MAX)
    {
        pairRunSumT<float><<<nBlocks(nOwn),TPB>>>(
            nOwn, p.ownCells[gg].data(), p.ownStart[gg].data(), p.termF.data(), y);
        return;
    }
    pairChunkSumT<float><<<nBlocks(nChunks),TPB>>>(
        nChunks, p.chunkStart[gg].data(), p.termF.data(), p.chunkSumF.data());
    pairCellSumT<float><<<nBlocks(nOwn),TPB>>>(
        nOwn, p.ownCells[gg].data(), p.cellChunk[gg].data(), p.chunkSumF.data(), y);
}

}   // namespace

bool amgSinglePrecisionCycle(const AMGData& amg)
{
    // BRAE_CONTROL_AMG_SA_DOUBLE=1: a smoothed-aggregation hierarchy keeps the double-precision cycle, as it
    // did before the single-precision one had the sparse prolongator's transfers.
    static const bool saDouble = std::getenv("BRAE_CONTROL_AMG_SA_DOUBLE") != nullptr;
    if (amg.saSmooth && saDouble) return false;
    // A two-stage Gauss-Seidel asked for (BRAE_AMG_TSGS) is run where it exists, in the double-precision cycle.
    // It was SILENTLY IGNORED: the single-precision cycle was chosen all the same and has weighted Jacobi only,
    // so an arm with the switch measured Jacobi under another name -- on RAS/DTCHull, 1,072 iterations with it
    // and 1,072 without (853 once the cycle was forced to double precision beside it).
    return useFP32() && !amg.gsSmooth && !useChebyshev() && !useTSGS();
}

// FUSED LEVEL PRODUCTS (amgFusedLevelProducts, opt-in, off by default). On a grid with rows, the weighted-Jacobi cycle forms
// A x into vAx and a second kernel reads it once: residualT (r = b - A x) after the pre-smooth, smoothT (x += omega (b - A x) / d)
// after the prolongation. Here the product's row sum stays in a register and the same expression is applied to it: the row is
// summed as amulCsrDK sums it (the diagonal's product, then each entry's product rounded before its add, in the row's order), and
// the residual and the sweep are residualT's and smoothT's expressions. The post-smooth cannot update x in place (its neighbours
// read x), so the cycle keeps the grid's x0 and its prolonged correction in vAx, which no longer holds a product, and the sweep
// writes x. What it saves on a fused grid, a cell and a cycle: twice the product's write of A x and the next kernel's read of it
// (16 bytes each time), and smoothT's second reads of the diagonal and of x (16 more), 48 bytes; it reads nothing new (b was
// residualT's and smoothT's read already). MEASURED on one GH200 (Nsight Systems), the double cycle on a pressure grid of 16.5 M
// cells: the product 466 us, residualT 108 and smoothT 177, all at ~3.6 TB/s; the 792 MB not moved there are ~220 us of those
// four kernels' 1,217 us a cycle at that rate (an estimate: the fused cycle was not profiled).
// tests/test_amg_fused_level_products.cu holds the cycle and a whole solve to the unfused cycle's bits.
static int fusedLevelProducts = 0;

void amgFusedLevelProducts(int mode)
{
    fusedLevelProducts = mode;
}

int amgFusedLevelProductsMode()
{
    return fusedLevelProducts;
}

namespace
{

// r = b - A x in place in the product's vector: residualT's expression, its operand and its result the same element
template<class T>
__global__
void residualInPlaceT(
    int n,
    const T* __restrict__ b,
    T* ax)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) ax[i] = b[i] - ax[i];
}

// r = b - A psi on a grid's rows: amulCsrDK's sum, then residualT's expression
__global__
void amulCsrResidualDK(
    int nC,
    const scalar* __restrict__ diag,
    const label* __restrict__ row,
    const label* __restrict__ col,
    const scalar* __restrict__ val,
    const scalar* __restrict__ psi,
    const scalar* __restrict__ b,
    scalar* __restrict__ r)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= nC) return;
    scalar s = diag[c]*psi[c];
    for (label i = row[c]; i < row[c+1]; ++i)
        s = __dmul_rn(val[i], psi[col[i]]) + s;
    r[c] = b[c] - s;
}

// x = psi + omega (b - A psi) / d on a grid's rows: amulCsrDK's sum, then smoothT's expression with psi for x's old value.
// reversed: the CONTROL (amgFusedLevelProducts(2)), deliberately wrong: the row summed from its last entry, another rounding
__global__
void amulCsrSmoothDK(
    int nC,
    const scalar* __restrict__ diag,
    const label* __restrict__ row,
    const label* __restrict__ col,
    const scalar* __restrict__ val,
    const scalar* __restrict__ psi,
    const scalar* __restrict__ b,
    scalar* __restrict__ x,
    int reversed)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= nC) return;
    scalar s = diag[c]*psi[c];
    if (reversed)
    {
        for (label i = row[c+1] - 1; i >= row[c]; --i)
            s = __dmul_rn(val[i], psi[col[i]]) + s;
    }
    else
    {
        for (label i = row[c]; i < row[c+1]; ++i)
            s = __dmul_rn(val[i], psi[col[i]]) + s;
    }
    x[c] = psi[c] + scalar(OMEGA)*(b[c]-s)/safeDiag(diag[c]);
}

}   // namespace

static bool fineRowsAre(
    const AMGData& amg,
    const DeviceLduView& A);

// The rows a fused grid reads: the finest grid's (amgGatherFineCsr64) when they are the view's, a coarse grid's (amgGatherCsr64)
// when it has them; none otherwise, and the grid keeps the two kernels
static bool levelRows(
    const AMGData& amg,
    int g,
    const DeviceLduView& Ag)
{
    if (g == 0) return fineRowsAre(amg, Ag);
    return g < static_cast<int>(amg.csr64Val.size()) && amg.csr64Val[g].size() > 0 && amg.pair.n == 0;
}

// The double cycle's product on grid g: the row layout where the grid has one (amgGatherCsr64; on the finest grid
// amgGatherFineCsr64's, when its rows are the caller's view's), amulKernel otherwise. The same sum in the same order.
static inline void amgSpmvD(
    AMGData& amg,
    int g,
    const DeviceLduView& Ag,
    const DeviceBuffer<scalar>& x,
    DeviceBuffer<scalar>& y)
{
    if (g == 0)
    {
        amgFineAmul(amg, Ag, x, y);
        return;
    }
    // the coarse grids hold rows only when BRAE_AMG_CSR64_BELOW made them (amgGatherCsr64 sizes the lists to every grid); otherwise the
    // lists hold the finest grid's alone, and a coarse grid's index is past them (job 4988466: the double cycle crashed there)
    if (g < static_cast<int>(amg.csr64Val.size()) && amg.csr64Val[g].size() > 0)
    {
        y.resize(Ag.nCells);
        amulCsrDK<<<nBlocks(Ag.nCells),TPB>>>(Ag.nCells, Ag.diag, amg.csr64Row[g].data(), amg.csr64Col[g].data(),
                                              amg.csr64Val[g].data(), x.data(), y.data());
        cudaCheck(cudaGetLastError(), "amulCsrD");
        return;
    }
    deviceAmul(Ag, x, y);
}

// Recursive V-cycle at grid g: x_g <- M^-1 b_g (x_g overwritten). g==nLevels is the coarsest grid (an approximate
// solve; single-block or fused-cluster when small); above it: pre-smooth, restrict the residual to g+1, recurse,
// prolong the correction, post-smooth.
void vcycleAt(
    int g,
    AMGData& amg,
    const DeviceLduView& Ag,
    const DeviceBuffer<scalar>& bg,
    DeviceBuffer<scalar>& xg,
    bool asymmetric)
{
    const int n = Ag.nCells;
    if (asymmetric) amgRefuseAsymmetric(useChebyshev(), amg.corrScaling, amg.saSmooth);
    // A COUPLED PAIR (AMGPair): on the finest grid deviceAmul applies it from the caller's view; on every coarser
    // grid the view is the hierarchy's own and holds internal faces only, so each product there is followed by
    // pairAdd. The weighted-Jacobi sweeps and the residual carry it; the Gauss-Seidel and Chebyshev smoothers'
    // own products, and a coarsest grid solved without its dense LU, do not.
    // x starts at zero. A grid whose pre-smooth is weighted Jacobi writes its first sweep straight from b
    // (smoothFromZeroT: the sweep's own expression with the two zeros written in, so its result to the bit) and
    // needs neither the zeroing nor the product of a zero vector -- what vcycleAtF has done since the pressure
    // work. This cycle zeroed x and formed A*0 at every grid of every iteration: MEASURED 2026-10-04 with
    // BRAE_AMG_PCG_SPLIT on pcorr's smoothed hierarchy, waveMakerPiston at 896,000 cells, the pre-smooth of the
    // finest grid 454 us an iteration where its post-smooth, the same sweep, is 403.
    // BRAE_CONTROL_AMG_ZERO_PRODUCT=1 forms both, as before. BRAE_CONTROL_AMG_FROM_ZERO_STALE=1 is a gate's
    // CONTROL, deliberately wrong: neither the zeroing nor the from-zero sweep, so the first sweep starts from
    // whatever the last cycle left in x.
    static const bool zeroProduct = std::getenv("BRAE_CONTROL_AMG_ZERO_PRODUCT") != nullptr;
    static const bool staleStart = std::getenv("BRAE_CONTROL_AMG_FROM_ZERO_STALE") != nullptr;
    const bool jacobiPre = !useChebyshev() && !(asymmetric ? useTSGSAsym() : useTSGS()) && !amg.gsSmooth;
    const bool fromZero = !zeroProduct && g != amg.nLevels() && jacobiPre && nPreSweeps() > 0;
    if (g < amg.nLevels() && amg.scratchKept == AMGData::ScratchKept::singleCycle)
        throw std::logic_error("brae AMG: the double cycle on a hierarchy whose double work vectors were released for the "
                               "single-precision one (amgReleasePcgUnreadScratch)");
    if (!fromZero) zeroT<scalar><<<nBlocks(n),TPB>>>(n, xg.data());
    if (g == amg.nLevels())                                    // coarsest: approximate solve
    {
        // BRAE_NCOARSE_CG overrides the coarsest PCG iteration CAP (item 80: it converges, it does not count).
        static const int ncoarseCG = [](){ const char* e = std::getenv("BRAE_NCOARSE_CG"); return (e && std::atoi(e) > 0) ? std::atoi(e) : NCOARSE_CG; }();
        // The asymmetric coarsest solve iterates to COARSE_REL_TOL and this is only its CAP -- see the
        // constant's note: a fixed count there breaks the outer Krylov method.
        static const int ncoarseAsymCap = [](){ const char* e = std::getenv("BRAE_NCOARSE_CG"); return (e && std::atoi(e) > 0) ? std::atoi(e) : NCOARSE_ASYM_CAP; }();
        // The coarsest solve is the ONE part of the V-cycle that a nonsymmetric operator invalidates:
        // deviceCoarsePCG is a conjugate gradient, whose step length presumes p.Ap is an A-norm. Its
        // asymmetric twin is a BiCGStab, which is what OpenFOAM builds for an asymmetric coarsest level
        // (GAMGSolver.C:299-328). Every other branch below is weighted Jacobi and needs no distinction.
        // The DIRECT coarsest solve, when amgGalerkin factorised this grid (BRAE_AMG_COARSE_LU; the
        // test is against the grid size so a hierarchy whose coarsest changed, or a caller that never
        // ran a Galerkin update, falls through to the iterative solvers below). Exact for both the
        // symmetric and the asymmetric operator, so it precedes the CG/BiCGStab split.
        if (amg.coarseLUn == n) deviceCoarseDirectSolve(n, amg.coarseLU, amg.coarsePiv, amg.coarseDirect, bg, xg);
        else if (n <= SB_CG_MAX && asymmetric) deviceCoarseBiCGStab(Ag, bg, xg, ncoarseAsymCap);
        else if (n <= SB_CG_MAX) deviceCoarsePCG(Ag, bg, xg, ncoarseCG);            // tiny coarsest: single-block Jacobi-PCG (cheap+accurate)
        else if (n <= SB_MAX) deviceCoarseJacobiSingleBlock(Ag, bg, xg, NCOARSE);   // larger: single-block many-sweep Jacobi
        else if (deviceCoarseFitsCluster(n) && n <= COARSE_FUSE_MAX) deviceCoarseJacobiFused(Ag, bg, xg, NCOARSE);
        else for (int s = 0; s < NCOARSE; ++s)
        {
            deviceAmul(Ag, xg, amg.vAx[g]);
            if (g > 0) pairAdd(amg, g, xg.data(), amg.vAx[g].data());
            smoothT<scalar><<<nBlocks(n),TPB>>>(n, bg.data(), amg.vAx[g].data(), Ag.diag, xg.data());
        }
        amgSplit::lap(g, amgSplit::coarsest);
        return;
    }
    // FUSED LEVEL PRODUCTS (see amgFusedLevelProducts): the weighted-Jacobi cycle with one sweep a side, from zero, on a grid
    // with rows. x0 and its prolonged correction live in vAx[g]; the post-smooth writes x_g
    const bool fused = fusedLevelProducts != 0 && !asymmetric && jacobiPre && fromZero && !staleStart && !amg.saSmooth
        && !amg.corrScaling && nPreSweeps() == 1 && nPostSweeps() == 1 && levelRows(amg, g, Ag);
    if (fused)
    {
        if (amg.vR[g].size() == 0)
            throw std::logic_error("brae AMG: the fused level products read the residual's own vector, which was released (amgReleaseResidualScratch)");
        DeviceBuffer<scalar>& xw = amg.vAx[g];
        xw.resize(n);
        const label* row = amg.csr64Row[g].data();
        const label* col = amg.csr64Col[g].data();
        const scalar* val = amg.csr64Val[g].data();
        smoothFromZeroT<scalar><<<nBlocks(n),TPB>>>(n, bg.data(), Ag.diag, xw.data());
        amgSplit::lap(g, amgSplit::smoothPre);
        amulCsrResidualDK<<<nBlocks(n),TPB>>>(n, Ag.diag, row, col, val, xw.data(), bg.data(), amg.vR[g].data());
        cudaCheck(cudaGetLastError(), "fused residual");
        amgSplit::lap(g, amgSplit::residual);
        const int ncf = amg.level[g].nCoarse;
        const AMGLevel& Lf = amg.level[g];
        restrictGatherT<scalar><<<nBlocks(ncf),TPB>>>(
            ncf, Lf.galCellStart.data(), Lf.galCellList.data(), amg.vR[g].data(), amg.vB[g+1].data());
        amgSplit::lap(g, amgSplit::restriction);
        vcycleAt(g+1, amg, amg.level[g].coarseView(), amg.vB[g+1], amg.vX[g+1], asymmetric);
        prolongT<scalar><<<nBlocks(n),TPB>>>(n, Lf.map.data(), amg.vX[g+1].data(), xw.data());
        amgSplit::lap(g, amgSplit::prolongation);
        amulCsrSmoothDK<<<nBlocks(n),TPB>>>(n, Ag.diag, row, col, val, xw.data(), bg.data(), xg.data(), fusedLevelProducts == 2 ? 1 : 0);
        cudaCheck(cudaGetLastError(), "fused smooth");
        amgSplit::lap(g, amgSplit::smoothPost);
        return;
    }
    if (useChebyshev()) chebyshevSmooth(Ag, bg, xg, amg.vD[g], amg.vAx[g], amg.lambdaMax[g], chebDeg());  // pre-smooth (x=0)
    else if (asymmetric ? useTSGSAsym() : useTSGS()) twoStageGSSmooth(Ag, bg, xg, amg.vD[g], amg.vAx[g], nPreSweeps(), tsgsOrder(), true);     // OF v2606 twoStageGaussSeidel (fwd)
    else if (amg.gsSmooth) for (int s = 0; s < nPreSweeps(); ++s) gsSweep(Ag, bg, xg, amg.coloring[g], true);    // forward GS
    else for (int s = 0; s < nPreSweeps(); ++s)
    {
        if (s == 0 && fromZero && !staleStart)
        {
            smoothFromZeroT<scalar><<<nBlocks(n),TPB>>>(n, bg.data(), Ag.diag, xg.data());
            continue;
        }
        amgSpmvD(amg, g, Ag, xg, amg.vAx[g]);
        if (g > 0) pairAdd(amg, g, xg.data(), amg.vAx[g].data());
        smoothT<scalar><<<nBlocks(n),TPB>>>(n, bg.data(), amg.vAx[g].data(), Ag.diag, xg.data());
    }
    amgSplit::lap(g, amgSplit::smoothPre);
    amgSpmvD(amg, g, Ag, xg, amg.vAx[g]);
    if (g > 0) pairAdd(amg, g, xg.data(), amg.vAx[g].data());
    // the residual in its own vector, or in place in the product's where amgReleaseResidualScratch released vR (the same expression)
    const bool residualInPlace = amg.vR[g].size() == 0;
    scalar* rg = residualInPlace ? amg.vAx[g].data() : amg.vR[g].data();
    if (residualInPlace)
    {
        if (amg.corrScaling) throw std::logic_error("brae AMG: the scaled coarse correction reads the residual's own vector, which was released");
        residualInPlaceT<scalar><<<nBlocks(n),TPB>>>(n, bg.data(), rg);
    }
    else
    {
        residualT<scalar><<<nBlocks(n),TPB>>>(n, bg.data(), amg.vAx[g].data(), amg.vR[g].data());
    }
    amgSplit::lap(g, amgSplit::residual);
    const int nc = amg.level[g].nCoarse;
    const AMGLevel& Lg = amg.level[g];
    if (amg.saSmooth)                                            // restrict rc = P^T r (sparse smoothed prolongator)
    {
        // gathered by coarse row in a fixed order (AMGLevel::Rrow); BRAE_CONTROL_AMG_SA_SCATTER=1 scatters
        if (amgSaScatter())
        {
            zeroT<scalar><<<nBlocks(nc),TPB>>>(nc, amg.vB[g+1].data());
            restrictSparseT<scalar><<<nBlocks(n),TPB>>>(
                n, Lg.Prow.data(), Lg.Pcol.data(), Lg.Pval.data(), rg, amg.vB[g+1].data());
        }
        else
        {
            const int nnz = static_cast<int>(Lg.Rval.size());
            scalar* term = amg.level[g].Rterm.data();
            restrictTermsT<scalar><<<nBlocks(nnz),TPB>>>(
                nnz, Lg.Rfine.data(), Lg.Rval.data(), rg, term);
            restrictSumT<scalar><<<nBlocks(nc),TPB>>>(
                nc, amgSaGatherReversed() ? 1 : 0, Lg.Rrow.data(), term, amg.vB[g+1].data());
        }
    }
    else                                          // fixed-order gather; writes rc, so no pre-zero needed
        restrictGatherT<scalar><<<nBlocks(nc),TPB>>>(
            nc, Lg.galCellStart.data(), Lg.galCellList.data(), rg, amg.vB[g+1].data());
    amgSplit::lap(g, amgSplit::restriction);
    vcycleAt(g+1, amg, amg.level[g].coarseView(), amg.vB[g+1], amg.vX[g+1], asymmetric);   // recurse to the next coarser grid
    if (amg.corrScaling)
    {
        if (amg.vPc[g].size() == 0)
            throw std::logic_error("brae AMG: the scaled coarse correction on a hierarchy whose vPc was released "
                                   "(amgReleasePcgUnreadScratch)");
        // OF-GAMG-style scaled coarse correction: alpha = (r . A pc)/(A pc . A pc); xg += alpha*pc. The single
        // line-search per level fixes the magnitude of the prolongation. All scalars stay on the device
        // (deviceDotInto/scaleFactorK/AxpyDev) so it adds NO host sync and remains capturable into the V-cycle graph.
        if (amg.saSmooth) prolongToSparseK<<<nBlocks(n),TPB>>>(n, Lg.Prow.data(), Lg.Pcol.data(), Lg.Pval.data(), amg.vX[g+1].data(), amg.vPc[g].data());
        else              prolongToK<<<nBlocks(n),TPB>>>(n, Lg.map.data(), amg.vX[g+1].data(), amg.vPc[g].data());  // c = P*corr
        deviceAmul(Ag, amg.vPc[g], amg.vAx[g]);                                       // Ac
        if (g > 0) pairAdd(amg, g, amg.vPc[g].data(), amg.vAx[g].data());
        deviceDotInto(amg.vR[g], amg.vPc[g], amg.sScNum.data());                      // r . c   (energy-min, OF GAMG)
        deviceDotInto(amg.vPc[g], amg.vAx[g], amg.sScDen.data());                     // c . Ac  (= ||c||_A^2 > 0)
        scaleFactorK<<<1,1>>>(amg.sScNum.data(), amg.sScDen.data(), amg.sScAlpha.data());
        deviceAxpyDev(amg.sScAlpha.data(), amg.vPc[g], xg);                           // xg += alpha * c
    }
    else if (amg.saSmooth)
        prolongSparseT<scalar><<<nBlocks(n),TPB>>>(
            n, Lg.Prow.data(), Lg.Pcol.data(), Lg.Pval.data(), amg.vX[g+1].data(), xg.data());
    else
        prolongT<scalar><<<nBlocks(n),TPB>>>(n, Lg.map.data(), amg.vX[g+1].data(), xg.data());
    amgSplit::lap(g, amgSplit::prolongation);
    if (useChebyshev()) chebyshevSmooth(Ag, bg, xg, amg.vD[g], amg.vAx[g], amg.lambdaMax[g], chebDeg());  // post-smooth
    else if (asymmetric ? useTSGSAsym() : useTSGS()) twoStageGSSmooth(Ag, bg, xg, amg.vD[g], amg.vAx[g], nPostSweeps(), tsgsOrder(), false);  // twoStageGaussSeidel (bwd -> symmetric)
    else if (amg.gsSmooth) for (int s = 0; s < nPostSweeps(); ++s) gsSweep(Ag, bg, xg, amg.coloring[g], false);  // backward GS (symmetric V-cycle)
    else for (int s = 0; s < nPostSweeps(); ++s)
    {
        amgSpmvD(amg, g, Ag, xg, amg.vAx[g]);
        if (g > 0) pairAdd(amg, g, xg.data(), amg.vAx[g].data());
        smoothT<scalar><<<nBlocks(n),TPB>>>(n, bg.data(), amg.vAx[g].data(), Ag.diag, xg.data());
    }
    amgSplit::lap(g, amgSplit::smoothPost);
}

// The SYMMETRIC entry point, unchanged for every existing caller (device_amg.cu and device_amg_pcg.cu
// declare this 5-argument form themselves). It is a separate overload rather than a default argument on
// the function above because those local declarations would otherwise make their calls ambiguous.
void vcycleAt(
    int g,
    AMGData& amg,
    const DeviceLduView& Ag,
    const DeviceBuffer<scalar>& bg,
    DeviceBuffer<scalar>& xg)
{
    vcycleAt(g, amg, Ag, bg, xg, false);
}

// Mixed-precision (FP32) V-cycle: a mirror of the default V-cycle (weighted-Jacobi + map restrict/prolong) with the
// matrix values and work vectors in FP32 (half the bytes on the BW-bound SpMV+smooth); the topology (labels) is
// shared with the FP64 path. The coarsest level casts back to FP64 and reuses the exact FP64 coarse solve. Only the
// default smoother is supported here (GS/Chebyshev/corrScaling stay FP64: amgSinglePrecisionCycle and its callers).
// It reuses the templated zeroT/smoothT/residualT/restrictT/prolongT<float>; only the casts and the FP32 SpMV (amulF)
// are FP32-specific.
// A SMOOTHED-AGGREGATION hierarchy runs here too (2026-10-04): its coarse matrices are LDU views like any other
// level's and are cast with them; its transfers are restrictSparseT/prolongSparseT<float> over PvalF. It ran the
// double-precision cycle until then: MEASURED with BRAE_AMG_PCG_SPLIT on pcorr, waveMakerPiston at 896,000
// cells, us an iteration on the finest grid, double against this cycle's on the same mesh: post-smooth 405 / 222,
// residual 359 / 215.
// (amulFK/amulF -- the FP32 SpMV -- now live in device_amg_internal.cuh, shared with the FP32 GS solver.)
// ---- FP-12: the coarse operator as contiguous rows -------------------------------------------
//
// The FP32 SpMV reads its off-diagonals through two indirections -- upper[f] with psi[nei[f]] over the
// cell's owner faces, then lower[f] with psi[owner[f]] over losort -- into arrays ordered by FACE, not
// by cell. On the fine grid that is bandwidth-bound work and the order does not matter; on a coarse
// grid it is a few hundred threads chasing scattered addresses with nothing to hide the latency, and it
// shows: 4.2 us on a level under 1,000 cells where an elementwise kernel on the same grid takes 0.76,
// and 2.5 of the pressure phase's 6.6 ms per iteration across the hierarchy (nsys on
// gasMixing/injectorPipe, 74,650 cells, 11 levels, ~15 V-cycles per iteration).
//
// So each grid below a threshold gets its rows laid out contiguously: entry i of row c is a (value,
// column) pair, the cell's owner faces in ownerStart order first and then its neighbour faces in losort
// order -- the exact sequence amulFK sums in. Same terms, same order, same bits (amulCsrFK).
//
// The values are refilled once per solve from the FP64 face arrays (csrGatherValsK), which REPLACES the
// two cast_ launches that grid's upper and lower would otherwise need, so the layout costs no extra
// launch. The structure is built once per hierarchy: agglomeration is static for the life of the mesh.
//
// BRAE_AMG_CSR=0 restores the face form everywhere; BRAE_AMG_CSR_BELOW moves the threshold.
//
// The values are gathered through the grid's own addressing (csrGatherFacesK), not through a stored list of
// where each one comes from: that list was as large as the columns, 0.42 GiB on boxy5 at 4.94 M cells.
// BRAE_AMG_CSR_SRC=1 keeps the list and the entry-by-entry gather (csrGatherValsK) -- the same bits.
namespace {

bool amgCsrStoredSrc()
{
    static const bool on = std::getenv("BRAE_AMG_CSR_SRC") && std::atoi(std::getenv("BRAE_AMG_CSR_SRC")) != 0;
    return on;
}

int amgCsrOn()
{
    static const int on = []()
    {
        const char* e = std::getenv("BRAE_AMG_CSR");
        return (e && std::atoi(e) == 0) ? 0 : 1;
    }();
    return on;
}
// EVERY grid by default, the fine one included. Swept on gasMixing/injectorPipe (74,650 cells), p solve
// in ms per iteration: 4.3 with the face form everywhere, then 4.3 / 4.2 / 4.0 / 3.9 / 3.8 as the
// threshold rises through 512 / 2,048 / 8,192 / 16,384 / every grid. The fine grid gains too -- its
// owner half is already sequential in the face arrays but its neighbour half is read through losort,
// and the row layout makes both contiguous.
int amgCsrBelow()
{
    static const int n = []()
    {
        const char* e = std::getenv("BRAE_AMG_CSR_BELOW");
        return (e && std::atoi(e) > 0) ? std::atoi(e) : std::numeric_limits<int>::max();
    }();
    return n;
}

// label arrays come back from wherever they live -- a DeviceBuffer for a coarse grid, a raw device
// pointer for the fine one.
std::vector<label> pullLabels(const label* d, int n)
{
    std::vector<label> h(n);
    if (n > 0) cudaCheck(cudaMemcpy(h.data(), d, n*sizeof(label), cudaMemcpyDeviceToHost), "csr pull");
    return h;
}

// One grid's rows, built on the host from its addressing. Returns false when the grid keeps the face
// form (too large to gain, or nothing to lay out).
bool buildCsrForGrid(AMGData& amg, int g, const LduF& A)
{
    if (A.nCells <= 0 || A.nInternalFaces <= 0) return false;
    if (A.nCells > amgCsrBelow()) return false;

    const std::vector<label> ownerStart = pullLabels(A.ownerStart, A.nCells + 1);
    const std::vector<label> losortStart = pullLabels(A.losortStart, A.nCells + 1);
    const std::vector<label> losort = pullLabels(A.losort, A.nInternalFaces);
    const std::vector<label> nei = pullLabels(A.nei, A.nInternalFaces);
    const std::vector<label> owner = pullLabels(A.owner, A.nInternalFaces);

    const bool storeSrc = amgCsrStoredSrc();
    std::vector<label> row(A.nCells + 1, 0), col, src;
    col.reserve(2*A.nInternalFaces);
    if (storeSrc) src.reserve(2*A.nInternalFaces);
    for (int c = 0; c < A.nCells; ++c)
    {
        row[c] = static_cast<label>(col.size());
        for (label f = ownerStart[c]; f < ownerStart[c+1]; ++f)      // upper[f] * psi[nei[f]]
        {
            col.push_back(nei[f]);
            if (storeSrc) src.push_back(f);
        }
        for (label k = losortStart[c]; k < losortStart[c+1]; ++k)    // lower[f] * psi[owner[f]]
        {
            const label f = losort[k];
            col.push_back(owner[f]);
            if (storeSrc) src.push_back(-f - 1);
        }
    }
    row[A.nCells] = static_cast<label>(col.size());

    amg.csrRow[g].copyFrom(row);
    amg.csrCol[g].copyFrom(col);
    if (storeSrc) amg.csrSrc[g].copyFrom(src);
    amg.csrVal[g].resize(col.size());
    return true;
}

}   // namespace

// Builds the CSR mirror for every grid that qualifies. Called once, from amgCastFP32, after the FP32
// diagonals and work vectors exist and before the face-form copies, which only a grid it leaves out
// takes; the agglomeration behind it is static for the life of the mesh.
void amgBuildCsrFP32(AMGData& amg, const DeviceLduView& A)
{
    const int G = amg.nLevels();
    amg.csrRow.resize(G+1);
    amg.csrCol.resize(G+1);
    amg.csrSrc.resize(G+1);
    amg.csrVal.resize(G+1);
    for (int g = 0; g <= G; ++g)
    {
        const DeviceLduView v = (g==0) ? A : amg.level[g-1].coarseView();
        const LduF f = lduF(v, amg.fDiag[g], amg.fUpper[g], amg.fLower[g]);
        buildCsrForGrid(amg, g, f);
    }
    amg.csrBuilt = true;
}

// THE DOUBLE CYCLE'S ROW LAYOUT (BRAE_AMG_CSR64_BELOW=<cells>, off by default, the experiment of 2026-10-30; the private multi-GPU
// build sets it on every coarse grid). Off here by default because the coarse grids' values are gathered by amgGalerkin, outside the
// captured cycle: tests/test_amg_one_off_diagonal.cu's control, a cycle kept across the switch to a lower of its own, could no longer
// show the cycle reading the old lower (public suite on Arrhenius, job 4982403). On motorBike at 16 GH200s the grids under 50,000 cells a GPU are 5.6% of
// the hierarchy's cells and 51% of the double V-cycle's time, 80% of each grid's in its two products: amulKernel's merge of two face
// lists, three chained reads an entry, with few threads to hide the latency. The single-precision row layout is 1.6 to 2.5 times
// faster there, where hardly any bytes move, so that gap is the layout's. On the FINEST grid (amgGatherFineCsr64 below) the rows
// read 7% more bytes than amulKernel and still take 13.5% less time, 2.52 -> 3.10 TB/s on a GH200 (Nsight Compute, 2.9 M cells):
// what binds there is the chain of reads, not the bytes; device_spmv.cu's FP-11 rejection measured BiCGStab solves, whose few
// products a matrix do not pay for the gather.
//
// A row here is the cell's faces in increasing face index, amulKernel's order and OpenFOAM's face loop's, not the single-precision
// layout's owner-then-neighbour: the same sum in the same order, so the same bits as the double cycle without the layout.
// BRAE_CONTROL_AMG_CSR64_ORDER=1 is a gate's CONTROL, deliberately different: each row owner faces first, the same sum in another
// order, so other bits. BRAE_CONTROL_AMG_CSR64_STALE=1 is another, deliberately wrong: the values gathered once and never again.
static int amgCsr64Below()
{
    static const int n = []()
    {
        const char* e = std::getenv("BRAE_AMG_CSR64_BELOW");
        return (e && std::atoi(e) > 0) ? std::atoi(e) : 0;
    }();
    return n;
}

// BRAE_AMG_FINE_CSR=0: the finest grid keeps amulKernel (the fallback); anything else, or unset, takes the rows
static bool amgFineCsrOn()
{
    static const bool on = []()
    {
        const char* e = std::getenv("BRAE_AMG_FINE_CSR");
        return !(e && *e && std::atoi(e) == 0);
    }();
    return on;
}

static bool csr64OwnerFirst()
{
    static const bool on = std::getenv("BRAE_CONTROL_AMG_CSR64_ORDER") != nullptr;
    return on;
}

static bool csr64Stale()
{
    static const bool on = std::getenv("BRAE_CONTROL_AMG_CSR64_STALE") != nullptr;
    return on;
}

// BRAE_MEMX_PRESS_FINE_SRC (through the memory profile): host-made finest rows keep no csr64Src (an int per off-diagonal entry,
// 380 MB a GPU on a 66 M-cell mesh over 4); the fill walks each row's faces instead, from addressing the caller already holds. A view
// with no losort or losortStart to walk (owner, nei and losort left off the device and none borrowed) keeps its csr64Src: not taken
// from the profile, refused forced. Asked per matrix, before its rows are made
static bool csr64NoSrc(
    const DeviceLduView& A)
{
    static const bool asked = memx::on("BRAE_MEMX_PRESS_FINE_SRC");
    if (!asked) return false;
    return memx::eligible("BRAE_MEMX_PRESS_FINE_SRC",
                          A.losort != nullptr && A.losortStart != nullptr,
                          "the finest grid's view has no losort or losortStart to walk its rows from");
}

// csr64GatherK's copy without csr64Src: each row walks its faces in amgRows64OnHost's order, so the same values land at the same places
static __global__
void csr64MergeK(
    int nCells,
    const label* __restrict__ row,
    const label* __restrict__ ownerStart,
    const label* __restrict__ losortStart,
    const label* __restrict__ losort,
    const scalar* __restrict__ upper,
    const scalar* __restrict__ lower,
    bool ownerFirst,
    scalar* __restrict__ val)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= nCells) return;
    label at = row[c];
    label f = ownerStart[c];
    const label fEnd = ownerStart[c + 1];
    label k = losortStart[c];
    const label kEnd = losortStart[c + 1];
    while (f < fEnd || k < kEnd)
    {
        const label fl = (k < kEnd) ? losort[k] : 0x7fffffff;
        if (f < fEnd && (ownerFirst || f < fl))
        {
            val[at] = upper[f];
            ++f;
        }
        else
        {
            val[at] = lower[fl];
            ++k;
        }
        ++at;
    }
}

int amgCsr64BelowCells()
{
    return amgCsr64Below();
}

void amgRows64OnHost(
    int nCells,
    const std::vector<label>& ownerStart,
    const std::vector<label>& losortStart,
    const std::vector<label>& losort,
    const std::vector<label>& nei,
    const std::vector<label>& owner,
    std::vector<label>& row,
    std::vector<label>& col,
    std::vector<label>& src)
{
    const bool ownerFirst = csr64OwnerFirst();
    row.assign(static_cast<std::size_t>(nCells) + 1, 0);
    col.clear();
    src.clear();
    col.reserve(2*nei.size());
    src.reserve(2*nei.size());
    for (int c = 0; c < nCells; ++c)
    {
        row[c] = static_cast<label>(col.size());
        label f = ownerStart[c];
        label k = losortStart[c];
        // amulKernel's walk: the two ascending lists merged by face index
        while (f < ownerStart[c+1] || k < losortStart[c+1])
        {
            const label fl = (k < losortStart[c+1]) ? losort[k] : 0x7fffffff;
            if (f < ownerStart[c+1] && (ownerFirst || f < fl))
            {
                col.push_back(nei[f]);
                src.push_back(f);
                ++f;
            }
            else
            {
                col.push_back(owner[fl]);
                src.push_back(-fl - 1);
                ++k;
            }
        }
    }
    row[nCells] = static_cast<label>(col.size());
}

// one grid's rows in amulKernel's order (owner faces first under the ORDER control), and where each value comes from
static void buildRows64(
    const DeviceLduView& v,
    DeviceBuffer<label>& rowD,
    DeviceBuffer<label>& colD,
    DeviceBuffer<label>& srcD,
    DeviceBuffer<scalar>& valD,
    bool keepSrc = true)
{
    const std::vector<label> ownerStart = pullLabels(v.ownerStart, v.nCells + 1);
    const std::vector<label> losortStart = pullLabels(v.losortStart, v.nCells + 1);
    const std::vector<label> losort = pullLabels(v.losort, v.nInternalFaces);
    const std::vector<label> nei = pullLabels(v.nei, v.nInternalFaces);
    const std::vector<label> owner = pullLabels(v.owner, v.nInternalFaces);
    std::vector<label> row, col, src;
    amgRows64OnHost(v.nCells, ownerStart, losortStart, losort, nei, owner, row, col, src);
    rowD.copyFrom(row);
    colD.copyFrom(col);
    if (keepSrc)
    {
        srcD.copyFrom(src);
    }
    else
    {
        srcD = DeviceBuffer<label>();
    }
    valD.resize(col.size());
}

void amgGatherCsr64(AMGData& amg)
{
    if (amg.valuesReleased)
        throw std::logic_error("brae AMG: the coarse rows' gather of a hierarchy whose values are handed back (amgReleaseValues): take them again first");
    const int below = amgCsr64Below();
    if (below == 0) return;
    const int G = amg.nLevels();
    const bool first = !amg.csr64Built;
    if (first)
    {
        const std::chrono::steady_clock::time_point began = std::chrono::steady_clock::now();
        // index 0 is the finest grid's (amgGatherFineCsr64), kept as it is
        amg.csr64Row.resize(G+1);
        amg.csr64Col.resize(G+1);
        amg.csr64Src.resize(G+1);
        amg.csr64Val.resize(G+1);
        int grids = 0;
        std::size_t entries = 0;
        for (int g = 1; g <= G; ++g)
        {
            const DeviceLduView v = amg.level[g-1].coarseView();
            if (v.nCells >= below || v.nInternalFaces <= 0) continue;
            buildRows64(v, amg.csr64Row[g], amg.csr64Col[g], amg.csr64Src[g], amg.csr64Val[g]);
            ++grids;
            entries += amg.csr64Val[g].size();
        }
        amg.csr64Built = true;
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
        std::printf("brae AMG: NOTICE: the double cycle's row layout on %d coarse grids under %d cells: %zu entries, built in %.4f s\n",
                    grids, below, entries, seconds);
    }
    if (csr64Stale() && !first) return;
    for (int g = 1; g <= G; ++g)
    {
        const int nnz = static_cast<int>(amg.csr64Val[g].size());
        if (nnz == 0) continue;
        const DeviceLduView v = amg.level[g-1].coarseView();
        csr64GatherK<<<nBlocks(nnz),TPB>>>(nnz, amg.csr64Src[g].data(), v.upper, v.lower, amg.csr64Val[g].data());
    }
    cudaCheck(cudaGetLastError(), "csr64 gather");
}

// the finest grid's rows are this view's: made from its addressing, at its size, with no coupled faces
static bool fineRowsAre(
    const AMGData& amg,
    const DeviceLduView& A)
{
    return amg.csr64FineKey != nullptr && amg.csr64FineKey == A.ownerStart && amg.csr64FineCells == A.nCells
        && amg.csr64FineFaces == A.nInternalFaces && A.nCyc == 0 && A.nAmi == 0 && !amg.csr64Val.empty()
        && amg.csr64Val[0].size() > 0;
}

// rows that keep no csr64Src: each row walks the view's faces instead of gathering
static void fillFineMerged(
    AMGData& amg,
    const DeviceLduView& A,
    const scalar* upper,
    const scalar* lower)
{
    if (A.ownerStart == nullptr || A.losortStart == nullptr || A.losort == nullptr)
        throw std::runtime_error("brae AMG: BRAE_MEMX_PRESS_FINE_SRC=1: the finest grid is filled from a view with no ownerStart, losortStart "
                                 "or losort to walk its rows from");
    csr64MergeK<<<nBlocks(A.nCells),TPB>>>(A.nCells,
                                           amg.csr64Row[0].data(),
                                           A.ownerStart,
                                           A.losortStart,
                                           A.losort,
                                           upper,
                                           lower,
                                           csr64OwnerFirst(),
                                           amg.csr64Val[0].data());
    cudaCheck(cudaGetLastError(), "fine csr64 fill, by row");
    amg.csr64FineFilled = true;
}

bool amgPrepareFineCsr64(
    AMGData& amg,
    const DeviceLduView& A)
{
    // NO CAPTURED GRAPH IS DROPPED HERE: the graphs' own keys decide what replays (the one-off-diagonal and captured-cycle-view gates
    // hold them), and a graph captured with the rows reads their blocks at every replay. So the rows' blocks never move once made: a
    // view of the same size is made into them in place (DeviceBuffer::copyFrom keeps a block of the same size), a view of another
    // size keeps amulKernel. Dropping the graphs here instead hid the one-off-diagonal gate's control and crashed interFoam's
    // captured cycle, whose solves hold the cache across this call (public suite on Arrhenius, job 4977432)
    if (!amgFineCsrOn() || A.nCyc > 0 || A.nAmi > 0 || A.nInternalFaces <= 0)
    {
        // a view the rows cannot serve: its products take amulKernel, and the rows stay as they are
        amg.csr64FineKey = nullptr;
        return false;
    }
    if (amg.csr64Row.empty())
    {
        amg.csr64Row.resize(1);
        amg.csr64Col.resize(1);
        amg.csr64Src.resize(1);
        amg.csr64Val.resize(1);
    }
    const bool made = amg.csr64FineKey == A.ownerStart && amg.csr64FineCells == A.nCells && amg.csr64FineFaces == A.nInternalFaces;
    if (!made)
    {
        if (amg.csr64Val[0].size() > 0 && (amg.csr64FineCells != A.nCells || amg.csr64FineFaces != A.nInternalFaces))
        {
            // rows of another size are held, and a graph captured with them may still replay for their view: this one keeps amulKernel
            amg.csr64FineKey = nullptr;
            return false;
        }
        const std::chrono::steady_clock::time_point began = std::chrono::steady_clock::now();
        amg.csr64FineMerged = csr64NoSrc(A);
        buildRows64(A, amg.csr64Row[0], amg.csr64Col[0], amg.csr64Src[0], amg.csr64Val[0], !amg.csr64FineMerged);
        amg.csr64FineKey = A.ownerStart;
        amg.csr64FineCells = A.nCells;
        amg.csr64FineFaces = A.nInternalFaces;
        amg.csr64FineFilled = false;
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
        std::printf("brae AMG: NOTICE: the finest grid's row layout, %d cells, %zu entries%s, built in %.4f s (BRAE_AMG_FINE_CSR=0: amulKernel)\n",
                    A.nCells,
                    amg.csr64Val[0].size(),
                    amg.csr64FineMerged ? " without its source list" : "",
                    seconds);
    }
    return true;
}

void amgFillFineCsr64(
    AMGData& amg,
    const DeviceLduView& A)
{
    if (amg.valuesReleased)
        throw std::logic_error("brae AMG: the finest rows' fill of a hierarchy whose values are handed back (amgReleaseValues): take them again first");
    if (!fineRowsAre(amg, A)) return;
    // TEST CONTROL BRAE_CONTROL_AMG_CSR64_STALE: the values filled once and never again (a capture then holds no fill at all)
    if (csr64Stale() && amg.csr64FineFilled) return;
    if (amg.csr64FineMerged)
    {
        fillFineMerged(amg, A, A.upper, A.lower);
        return;
    }
    const int nnz = static_cast<int>(amg.csr64Val[0].size());
    csr64GatherK<<<nBlocks(nnz),TPB>>>(nnz, amg.csr64Src[0].data(), A.upper, A.lower, amg.csr64Val[0].data());
    cudaCheck(cudaGetLastError(), "fine csr64 fill");
    amg.csr64FineFilled = true;
}

void amgGatherFineCsr64(
    AMGData& amg,
    const DeviceLduView& A)
{
    if (amgPrepareFineCsr64(amg, A)) amgFillFineCsr64(amg, A);
}

void amgPrepareFineCsr64Host(
    AMGData& amg,
    const DeviceLduView& A,
    const std::vector<label>& owner,
    const std::vector<label>& nei,
    const std::vector<scalar>* upper,
    const std::vector<scalar>* lower)
{
    const int nF = static_cast<int>(owner.size());
    if (!amgFineCsrOn() || A.nCyc > 0 || A.nAmi > 0 || nF <= 0 || nF != A.nInternalFaces || A.ownerStart == nullptr
        || static_cast<int>(nei.size()) != nF)
    {
        throw std::runtime_error("brae AMG: rows from the host's addressing for a matrix that keeps none on the device: this one cannot "
                                 "have rows (BRAE_AMG_FINE_CSR=0, a coupled pair, no faces, or no key), and it has no amulKernel to fall back on");
    }
    if (amg.csr64Row.empty())
    {
        amg.csr64Row.resize(1);
        amg.csr64Col.resize(1);
        amg.csr64Src.resize(1);
        amg.csr64Val.resize(1);
    }
    if (amg.csr64Val[0].size() > 0 && !(amg.csr64FineCells == A.nCells && amg.csr64FineFaces == A.nInternalFaces))
        throw std::runtime_error("brae AMG: rows of another size are held, and a matrix that keeps no face addressing has no amulKernel to fall back on");
    const std::chrono::steady_clock::time_point began = std::chrono::steady_clock::now();
    // buildDeviceLdu's ownerStart and losort, on the host
    std::vector<label> ownerStart(static_cast<std::size_t>(A.nCells) + 1, 0);
    std::vector<label> losortStart(static_cast<std::size_t>(A.nCells) + 1, 0);
    std::vector<label> losort(static_cast<std::size_t>(nF));
    for (int f = 0; f < nF; ++f)
    {
        ownerStart[owner[f] + 1]++;
        losortStart[nei[f] + 1]++;
    }
    for (int c = 0; c < A.nCells; ++c)
    {
        ownerStart[c + 1] += ownerStart[c];
        losortStart[c + 1] += losortStart[c];
    }
    {
        std::vector<label> pos(losortStart.begin(), losortStart.end());
        for (int f = 0; f < nF; ++f)
        {
            losort[pos[nei[f]]++] = f;
        }
    }
    std::vector<label> row, col, src;
    amgRows64OnHost(A.nCells, ownerStart, losortStart, losort, nei, owner, row, col, src);
    amg.csr64Row[0].copyFrom(row);
    amg.csr64Col[0].copyFrom(col);
    // BRAE_MEMX_PRESS_FINE_SRC: no csr64Src; the fill walks the view's ownerStart, losortStart and losort
    amg.csr64FineMerged = csr64NoSrc(A);
    if (amg.csr64FineMerged)
    {
        amg.csr64Src[0] = DeviceBuffer<label>();
    }
    else
    {
        amg.csr64Src[0].copyFrom(src);
    }
    amg.csr64FineKey = A.ownerStart;
    amg.csr64FineCells = A.nCells;
    amg.csr64FineFaces = A.nInternalFaces;
    amg.csr64FineFilled = false;
    if (upper != nullptr && lower != nullptr)
    {
        // csr64GatherK's copy, on the host: the same doubles
        std::vector<scalar> val(src.size());
        for (std::size_t i = 0; i < src.size(); ++i)
        {
            const label s = src[i];
            val[i] = s >= 0 ? (*upper)[static_cast<std::size_t>(s)] : (*lower)[static_cast<std::size_t>(-s - 1)];
        }
        amg.csr64Val[0].copyFrom(val);
        amg.csr64FineFilled = true;
    }
    else
    {
        amg.csr64Val[0].resize(col.size());
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
    std::printf("brae AMG: NOTICE: the finest grid's row layout from the host's addressing (no face addressing on the device), %d cells, "
                "%zu entries, built in %.4f s\n",
                A.nCells,
                col.size(),
                seconds);
}

void amgFillFineCsr64From(
    AMGData& amg,
    const DeviceLduView& A,
    const scalar* upper,
    const scalar* lower)
{
    if (amg.valuesReleased)
        throw std::logic_error("brae AMG: the finest rows' fill of a hierarchy whose values are handed back (amgReleaseValues): take them again first");
    if (!fineRowsAre(amg, A))
        throw std::logic_error("brae AMG: amgFillFineCsr64From on a view whose rows are not made (amgPrepareFineCsr64Host)");
    if (csr64Stale() && amg.csr64FineFilled) return;
    if (amg.csr64FineMerged)
    {
        fillFineMerged(amg, A, upper, lower);
        return;
    }
    const int nnz = static_cast<int>(amg.csr64Val[0].size());
    csr64GatherK<<<nBlocks(nnz),TPB>>>(nnz, amg.csr64Src[0].data(), upper, lower, amg.csr64Val[0].data());
    cudaCheck(cudaGetLastError(), "fine csr64 fill from");
    amg.csr64FineFilled = true;
}

void amgFineAmul(
    AMGData& amg,
    const DeviceLduView& A,
    const DeviceBuffer<scalar>& x,
    DeviceBuffer<scalar>& y)
{
    if (!fineRowsAre(amg, A))
    {
        deviceAmul(A, x, y);
        return;
    }
    y.resize(A.nCells);
    amulCsrDK<<<nBlocks(A.nCells),TPB>>>(A.nCells, A.diag, amg.csr64Row[0].data(), amg.csr64Col[0].data(), amg.csr64Val[0].data(),
                                         x.data(), y.data());
    cudaCheck(cudaGetLastError(), "fine amulCsrD");
}

// Cast the (current) FP64 fine + coarse matrices to their FP32 mirrors. Allocates the mirrors + FP32 work vectors once.
void amgCastFP32(
    AMGData& amg,
    const DeviceLduView& A)
{
    // the face restriction released (amgReleaseFaceRestrict) is read by nothing here
    if (amg.lean.coarseRows || amg.lean.symmetric)
        throw std::runtime_error("brae AMG: the single-precision cycle reads the face addressing a lean hierarchy (AMGBuildLean) does not keep");
    const int G = amg.nLevels();
    if (!amg.fp32Alloc)
    {
        amg.fDiag.resize(G+1);
        amg.fUpper.resize(G+1);
        amg.fLower.resize(G+1);
        amg.vAxF.resize(G+1);
        amg.vRF.resize(G+1);
        amg.vXF.resize(G+1);
        amg.vBF.resize(G+1);
        for (int g=0; g<=G; ++g)
        {
            const DeviceLduView v = (g==0) ? A : amg.level[g-1].coarseView();
            amg.fDiag[g].resize(v.nCells);
            amg.vAxF[g].resize(v.nCells);
            if (!amg.residualInProduct)
            {
                amg.vRF[g].resize(v.nCells);
            }
            amg.vXF[g].resize(v.nCells);
            amg.vBF[g].resize(v.nCells);
        }
        // The row layout first, so that a grid's face-form copies are taken only where it has none: a CSR grid's
        // off-diagonals are gathered into csrVal and its SpMV reads them there (amgSpmvF), so its fUpper/fLower
        // would never be written or read. The lifetime audit (2026-10-17) found them idle: 0.42 GiB on boxy5 at
        // 4.94 M cells, every grid in CSR.
        if (amgCsrOn() && !amg.csrBuilt) amgBuildCsrFP32(amg, A);       // FP-12, once per hierarchy
        for (int g=0; g<=G; ++g)
        {
            if (!amg.csrVal.empty() && amg.csrVal[g].size() > 0) continue;
            const DeviceLduView v = (g==0) ? A : amg.level[g-1].coarseView();
            amg.fUpper[g].resize(v.nInternalFaces);
            amg.fLower[g].resize(v.nInternalFaces);
        }
        if (amg.saSmooth)
        {
            // the sparse prolongator's values, once: they are fixed for the life of the hierarchy.
            // BRAE_CONTROL_AMG_SA_P_NOT_CAST=1 is a gate's CONTROL, deliberately wrong: the single-precision
            // values are left zero, so the cycle transfers nothing and has no coarse correction.
            static const bool notCast = std::getenv("BRAE_CONTROL_AMG_SA_P_NOT_CAST") != nullptr;
            for (int g = 0; g < G; ++g)
            {
                AMGLevel& L = amg.level[g];
                const int nnz = static_cast<int>(L.Pval.size());
                L.PvalF.resize(L.Pval.size());
                if (nnz == 0) continue;
                // ...and P^T's, the same values by coarse row (amgSaFixedOrder)
                if (L.Rval.size() != L.Pval.size())
                {
                    throw std::runtime_error(
                        "brae AMG: a smoothed-aggregation level has no fixed-order list of its restriction "
                        "(amgSaFixedOrder was not run where the level's prolongator was set)");
                }
                L.RvalF.resize(L.Rval.size());
                if (notCast)
                {
                    zeroT<float><<<nBlocks(nnz),TPB>>>(nnz, L.PvalF.data());
                    zeroT<float><<<nBlocks(nnz),TPB>>>(nnz, L.RvalF.data());
                    continue;
                }
                cast_<scalar,float><<<nBlocks(nnz),TPB>>>(nnz, L.Pval.data(), L.PvalF.data());
                cast_<scalar,float><<<nBlocks(nnz),TPB>>>(nnz, L.Rval.data(), L.RvalF.data());
            }
        }
        amg.fp32Alloc = true;
    }
    // THE SAME MATRIX AGAIN (amgGalerkinStands): the copies of the last cast are this matrix's, grid for grid
    if (amg.fp32Stands)
    {
        amg.fp32Stands = false;
        return;
    }
    amg.fp32Current = true;
    for (int g=0; g<=G; ++g)
    {
        const DeviceLduView v = (g==0) ? A : amg.level[g-1].coarseView();
        cast_<scalar,float><<<nBlocks(v.nCells),TPB>>>(v.nCells, v.diag, amg.fDiag[g].data());
        if (v.nInternalFaces>0)
        {
            // A CSR grid takes its off-diagonals through the row layout instead, in ONE launch where
            // the face form needs two -- the same values, gathered into the order the SpMV reads them.
            const int nnz = amgCsrOn() ? static_cast<int>(amg.csrVal[g].size()) : 0;
            if (nnz > 0 && amg.csrSrc[g].size() > 0)
            {
                csrGatherValsK<<<nBlocks(nnz),TPB>>>(nnz, amg.csrSrc[g].data(), v.upper, v.lower,
                                                     amg.csrVal[g].data());
            }
            else if (nnz > 0)
            {
                csrGatherFacesK<<<nBlocks(2*v.nInternalFaces),TPB>>>(v.nInternalFaces, amg.csrRow[g].data(), v.owner,
                                                                     v.nei, v.ownerStart, v.losortStart, v.losort,
                                                                     v.upper, v.lower, amg.csrVal[g].data());
            }
            else
            {
                cast_<scalar,float><<<nBlocks(v.nInternalFaces),TPB>>>(v.nInternalFaces, v.upper, amg.fUpper[g].data());
                cast_<scalar,float><<<nBlocks(v.nInternalFaces),TPB>>>(v.nInternalFaces, v.lower, amg.fLower[g].data());
            }
        }
    }
}
// FP32 recursive V-cycle. topoG = grid g's FP64 view (topology + the FP64 coarsest solve); Ag = grid g's FP32 matrix.
// FP-12 TRIED FUSING THE COARSE HIERARCHY INTO ONE KERNEL AND IT IS SLOWER. The idea was the one that
// worked for device_dilu.cu's level walk: from the first level small enough for a single block, do the
// whole rest of the V-cycle -- down, the coarsest LU solve, and back up -- in ONE kernel with
// __syncthreads where the launches were. It was written, and it is exactly bit-identical (every
// residual line over 100 iterations of gasMixing/injectorPipe matched the separate-launch path). It
// was also measured, and every threshold lost: fusing below 64 / 128 / 256 / 512 / 1024 / 2048 cells
// gives a pressure phase of 6.7 / 6.7 / 6.9 / 6.9 / 7.1 / 7.0 ms per iteration against 6.5 for the
// separate launches.
//
// WHY, and this is the part worth keeping: these kernels are ALREADY graph nodes, so the node-to-node
// overhead is not what the V-cycle is paying. Fusing below 64 cells removes a dozen node boundaries on
// levels where one block of 256 threads is more than enough parallelism, and it still gained nothing --
// so the boundaries are cheap. What the coarse levels actually pay is the DEVICE-SIDE duration of a
// scattered indirect gather: the FP32 SpMV takes 4.2 us on a level under 1,000 cells where zeroT on the
// same grid takes 0.76, because owner/losort indirection with few threads has no parallelism to hide
// the latency. One block makes that strictly worse. The lever that remains is the coarse operator's
// LAYOUT -- a per-level CSR whose inner loop is one contiguous read instead of two indirections -- not
// the launch structure.
// The FP32 SpMV for grid g: the contiguous-row form where that grid has one, the face form otherwise.
// Same sum, same order, same bits either way (see amgBuildCsrFP32).
static inline void amgSpmvF(AMGData& amg, int g, const LduF& Ag, const float* x, float* y)
{
    if (!amg.csrVal.empty() && amg.csrVal[g].size() > 0)
    {
        amulCsrFK<<<nBlocks(Ag.nCells),TPB>>>(Ag.nCells, Ag.diag, amg.csrRow[g].data(),
                                              amg.csrCol[g].data(), amg.csrVal[g].data(), x, y);
        cudaCheck(cudaGetLastError(), "amulCsrF");
        return;
    }
    amulF(Ag, x, y);
}

void vcycleAtF(
    int g,
    AMGData& amg,
    const DeviceLduView& topoG,
    const LduF& Ag,
    const float* bg,
    float* xg,
    bool asymmetric)
{
    const int n = Ag.nCells;
    if (asymmetric) amgRefuseAsymmetric(useChebyshev(), amg.corrScaling, amg.saSmooth);
    // A COUPLED PAIR (AMGPair): this cycle's matrices are the internal faces' on EVERY grid, the finest included,
    // so every product is followed by pairAdd.
    // x starts at zero. A level that pre-smooths writes its first sweep straight from b (smoothFromZeroT) and
    // needs neither this nor the product of a zero vector; BRAE_CONTROL_AMG_ZERO_PRODUCT=1 forms both, as before.
    // BRAE_CONTROL_AMG_FROM_ZERO_STALE=1: the deliberately wrong control vcycleAt describes.
    static const bool zeroProduct = std::getenv("BRAE_CONTROL_AMG_ZERO_PRODUCT") != nullptr;
    static const bool staleStart = std::getenv("BRAE_CONTROL_AMG_FROM_ZERO_STALE") != nullptr;
    const bool fromZero = !zeroProduct && g != amg.nLevels() && nPreSweeps() > 0;
    if (!fromZero) zeroT<float><<<nBlocks(n),TPB>>>(n, xg);
    if (g == amg.nLevels())                                    // coarsest: cast to FP64, exact FP64 solve, cast back
    {
        cast_<float,scalar><<<nBlocks(n),TPB>>>(n, bg, amg.vB[g].data());
        static const int ncoarseCG = [](){ const char* e=std::getenv("BRAE_NCOARSE_CG"); return (e&&std::atoi(e)>0)?std::atoi(e):NCOARSE_CG; }();
        // The asymmetric coarsest solve iterates to COARSE_REL_TOL and this is only its CAP.
        static const int ncoarseAsymCap = [](){ const char* e=std::getenv("BRAE_NCOARSE_CG"); return (e&&std::atoi(e)>0)?std::atoi(e):NCOARSE_ASYM_CAP; }();
        // Same coarsest split as the FP64 V-cycle: CG is not a solve on a nonsymmetric operator.
        if (amg.coarseLUn == n) deviceCoarseDirectSolve(n, amg.coarseLU, amg.coarsePiv, amg.coarseDirect, amg.vB[g], amg.vX[g]);
        else if (n <= SB_CG_MAX && asymmetric) deviceCoarseBiCGStab(topoG, amg.vB[g], amg.vX[g], ncoarseAsymCap);
        else if (n <= SB_CG_MAX) deviceCoarsePCG(topoG, amg.vB[g], amg.vX[g], ncoarseCG);
        else
        {
            zeroT<scalar><<<nBlocks(n),TPB>>>(n, amg.vX[g].data());
            for (int s=0;s<NCOARSE;++s)
            {
                deviceAmul(topoG, amg.vX[g], amg.vAx[g]);
                pairAdd(amg, g, amg.vX[g].data(), amg.vAx[g].data());
                smoothT<scalar><<<nBlocks(n),TPB>>>(n, amg.vB[g].data(), amg.vAx[g].data(), topoG.diag, amg.vX[g].data());
            }
        }
        cast_<scalar,float><<<nBlocks(n),TPB>>>(n, amg.vX[g].data(), xg);
        amgSplit::lap(g, amgSplit::coarsest);
        return;
    }
    for (int s=0; s<nPreSweeps(); ++s)     // BRAE_NPRE, as the FP64 cycle reads it; NPRE by default
    {
        if (s == 0 && fromZero && !staleStart)
        {
            smoothFromZeroT<float><<<nBlocks(n),TPB>>>(n, bg, Ag.diag, xg);
            continue;
        }
        amgSpmvF(amg, g, Ag, xg, amg.vAxF[g].data());
        pairAdd(amg, g, xg, amg.vAxF[g].data());
        smoothT<float><<<nBlocks(n),TPB>>>(n, bg, amg.vAxF[g].data(), Ag.diag, xg);
    }
    amgSplit::lap(g, amgSplit::smoothPre);
    amgSpmvF(amg, g, Ag, xg, amg.vAxF[g].data());
    pairAdd(amg, g, xg, amg.vAxF[g].data());
    float* rg = amg.vRF[g].size() == 0 ? amg.vAxF[g].data() : amg.vRF[g].data();
    if (amg.vRF[g].size() == 0)
    {
        residualInPlaceT<float><<<nBlocks(n),TPB>>>(n, bg, rg);
    }
    else
    {
        residualT<float><<<nBlocks(n),TPB>>>(n, bg, amg.vAxF[g].data(), rg);
    }
    amgSplit::lap(g, amgSplit::residual);
    const AMGLevel& Lg = amg.level[g];
    const int nc = Lg.nCoarse;
    if (amg.saSmooth)                                            // rc = P^T r, the sparse smoothed prolongator
    {
        if (amgSaScatter())
        {
            zeroT<float><<<nBlocks(nc),TPB>>>(nc, amg.vBF[g+1].data());
            restrictSparseT<float><<<nBlocks(n),TPB>>>(
                n, Lg.Prow.data(), Lg.Pcol.data(), Lg.PvalF.data(), rg, amg.vBF[g+1].data());
        }
        else
        {
            const int nnz = static_cast<int>(Lg.Rval.size());
            float* term = amg.level[g].RtermF.data();
            restrictTermsT<float><<<nBlocks(nnz),TPB>>>(
                nnz, Lg.Rfine.data(), Lg.RvalF.data(), rg, term);
            restrictSumT<float><<<nBlocks(nc),TPB>>>(
                nc, amgSaGatherReversed() ? 1 : 0, Lg.Rrow.data(), term, amg.vBF[g+1].data());
        }
    }
    else
    {
        restrictGatherT<float><<<nBlocks(nc),TPB>>>(
            nc, Lg.galCellStart.data(), Lg.galCellList.data(), rg, amg.vBF[g+1].data());
    }
    amgSplit::lap(g, amgSplit::restriction);
    const DeviceLduView topoC = Lg.coarseView();
    const LduF Ac = lduF(topoC, amg.fDiag[g+1], amg.fUpper[g+1], amg.fLower[g+1]);
    vcycleAtF(g+1, amg, topoC, Ac, amg.vBF[g+1].data(), amg.vXF[g+1].data(), asymmetric);
    if (amg.saSmooth)
    {
        prolongSparseT<float><<<nBlocks(n),TPB>>>(
            n, Lg.Prow.data(), Lg.Pcol.data(), Lg.PvalF.data(), amg.vXF[g+1].data(), xg);
    }
    else
    {
        prolongT<float><<<nBlocks(n),TPB>>>(n, Lg.map.data(), amg.vXF[g+1].data(), xg);
    }
    amgSplit::lap(g, amgSplit::prolongation);
    for (int s=0; s<nPostSweeps(); ++s)    // BRAE_NPOST; NPOST by default
    {
        amgSpmvF(amg, g, Ag, xg, amg.vAxF[g].data());
        pairAdd(amg, g, xg, amg.vAxF[g].data());
        smoothT<float><<<nBlocks(n),TPB>>>(n, bg, amg.vAxF[g].data(), Ag.diag, xg);
    }
    amgSplit::lap(g, amgSplit::smoothPost);
}

// The SYMMETRIC FP32 entry point, unchanged for its existing callers (same overload-not-default reason
// as vcycleAt above).
void vcycleAtF(
    int g,
    AMGData& amg,
    const DeviceLduView& topoG,
    const LduF& Ag,
    const float* bg,
    float* xg)
{
    vcycleAtF(g, amg, topoG, Ag, bg, xg, false);
}

// amgVCycleApply runs the FP32 V-cycle automatically -- the same mixed-precision path the single-GPU deviceAMGPCG
// uses, now available to the distributed Krylov (the pressure V-cycle's SpMV+smoother are bandwidth-bound, so
// FP32 halves their bytes ~= 2x, while the r->FP32/FP32->z casts and the FP64 coarsest solve keep it accurate).
void amgPrepareFP32(AMGData& amg, const DeviceLduView& A)
{
    if (amgSinglePrecisionCycle(amg)) amgCastFP32(amg, A);
}

// z = M^-1 r : ONE symmetric AMG V-cycle applied as a PRECONDITIONER, factored out of deviceAMGPCG so the
// DISTRIBUTED Krylov (device_pcg.cu) can precondition each rank's LOCAL block with AMG. The V-cycle is built on
// internal faces only, so it omits the processor-interface coupling -- exactly the block-Jacobi / additive-Schwarz
// design: the outer distributed matvec (deviceParallelAmul) supplies the interface, the local V-cycle need only
// approximate the local block. amg must be built (buildAMG) and current (amgGalerkin gives it this step's coarse
// operators). Runs the FP32 V-cycle when amgPrepareFP32 cast the matrices this solve, else the FP64 one.
void amgVCycleApply(AMGData& amg, const DeviceLduView& A,
                    const DeviceBuffer<scalar>& r, DeviceBuffer<scalar>& z, bool captureVcycle)
{
    if (amg.valuesReleased)
        throw std::logic_error("brae AMG: a V-cycle of a hierarchy whose values are handed back (amgReleaseValues): take them again and refresh first");
    ensureSpectrum(amg, A);                // one-time Chebyshev spectrum estimate (no-op unless the Chebyshev smoother is on)
    const bool fp32 = amg.fp32Alloc && amgSinglePrecisionCycle(amg);
    const int nC = A.nCells;

    if (!captureVcycle)
    {
        // DIRECT launch (default): every V-cycle kernel is a fresh launch.
        if (fp32)
        {
            const LduF A0 = lduF(A, amg.fDiag[0], amg.fUpper[0], amg.fLower[0]);         // grid-0 FP32 matrix view
            cast_<scalar,float><<<nBlocks(nC),TPB>>>(nC, r.data(), amg.vBF[0].data());   // r -> FP32
            vcycleAtF(0, amg, A, A0, amg.vBF[0].data(), amg.vXF[0].data());              // FP32 V-cycle
            cast_<float,scalar><<<nBlocks(nC),TPB>>>(nC, amg.vXF[0].data(), z.data());   // FP32 -> z (FP64)
        }
        else vcycleAt(0, amg, A, r, z);    // FP64 V-cycle
        return;
    }

    // GRAPH REPLAY: the V-cycle is host-scalar-free and runs on FIXED buffers (amg.rA/wA), so capture it once
    // (keyed on A.diag; the coarse VALUES change each step but the graph references the buffers, read at replay) and
    // replay -- removing the launch overhead of the V-cycle's many small kernels (13 levels x SpMV+smoother per PCG
    // iter, the dominant per-iteration launch cost). Copy r -> persistent amg.rA, replay, amg.wA -> z. Same
    // capture/replay the single-GPU deviceAMGPCG uses; now available to the distributed pressure solve.
    deviceCopy(amg.rA, r);
    if (fp32)
    {
        const LduF A0 = lduF(A, amg.fDiag[0], amg.fUpper[0], amg.fLower[0]);
        AMGGraphCache& gcf = *amg.gcacheF;
        if (!gcf.exec || gcf.key != A.diag || gcf.keyEpoch != deviceReductionScratchEpoch()
            || gcf.keyAddressingId != A.addressingId || gcf.keyPairEpoch != amg.pair.epoch
            || amgGraphViewMoved(gcf, A))
        {
            if (gcf.exec)  { cudaGraphExecDestroy(gcf.exec);  gcf.exec  = nullptr; }
            if (gcf.graph) { cudaGraphDestroy(gcf.graph);     gcf.graph = nullptr; }
            cudaCheck(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal), "amgF capture begin");
            cast_<scalar,float><<<nBlocks(nC),TPB>>>(nC, amg.rA.data(), amg.vBF[0].data());
            vcycleAtF(0, amg, A, A0, amg.vBF[0].data(), amg.vXF[0].data());
            cast_<float,scalar><<<nBlocks(nC),TPB>>>(nC, amg.vXF[0].data(), amg.wA.data());
            cudaCheck(cudaStreamEndCapture(cudaStreamPerThread, &gcf.graph), "amgF capture end");
            cudaCheck(cudaGraphInstantiate(&gcf.exec, gcf.graph, 0), "amgF graph instantiate");
            gcf.key = A.diag;
            gcf.keyEpoch = deviceReductionScratchEpoch();
            gcf.keyAddressingId = A.addressingId;
            gcf.keyPairEpoch = amg.pair.epoch;
            amgGraphViewStamp(gcf, A);
        }
        cudaCheck(cudaGraphLaunch(gcf.exec, cudaStreamPerThread), "amgF graph launch");
    }
    else
    {
        AMGGraphCache& gc = *amg.gcache;
        if (!gc.exec || gc.key != A.diag || gc.keyEpoch != deviceReductionScratchEpoch()
            || gc.keyAddressingId != A.addressingId || gc.keyPairEpoch != amg.pair.epoch
            || amgGraphViewMoved(gc, A))
        {
            if (gc.exec)  { cudaGraphExecDestroy(gc.exec);  gc.exec  = nullptr; }
            if (gc.graph) { cudaGraphDestroy(gc.graph);     gc.graph = nullptr; }
            cudaCheck(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal), "amg capture begin");
            vcycleAt(0, amg, A, amg.rA, amg.wA);
            cudaCheck(cudaStreamEndCapture(cudaStreamPerThread, &gc.graph), "amg capture end");
            cudaCheck(cudaGraphInstantiate(&gc.exec, gc.graph, 0), "amg graph instantiate");
            gc.key = A.diag;
            gc.keyEpoch = deviceReductionScratchEpoch();
            gc.keyAddressingId = A.addressingId;
            gc.keyPairEpoch = amg.pair.epoch;
            amgGraphViewStamp(gc, A);
        }
        cudaCheck(cudaGraphLaunch(gc.exec, cudaStreamPerThread), "amg graph launch");
    }
    deviceCopy(z, amg.wA);
}

// THE CYCLE'S UNREAD SCRATCH, released for a caller that applies this hierarchy to a SYMMETRIC matrix by the direct
// double-precision cycle only (amgVCycleApply with captureVcycle false and no single-precision copies; vcycleAt's
// asymmetric false): finalizeAMG sizes six work vectors on every grid and two on the finest for every cycle the core has,
// and this one reads, on grid g, vAx and vR (and vB, vX below the finest, where the caller's r and z stand on it). Not
// read here: the finest grid's vB and vX; every grid's vD (the Chebyshev smoother and the two-stage Gauss-Seidel only, and
// the spectrum estimate reads vX[0] only for Chebyshev); every grid's vPc (the scaled coarse correction only); wA and rA
// (the captured cycle and the single-GPU PCG only). Nothing is released when a smoother or a form that reads them is in
// force. Returns the bytes released (handed back to the pool). A memory census of a large transient case, 2026-11-21: on
// a 16.6 M-cell mesh these are 6 vectors of 133 MB on the finest grid and two on every coarse one
std::size_t amgReleaseUnreadScratch(AMGData& amg)
{
    if (useChebyshev() || useTSGS() || amg.gsSmooth || amg.corrScaling || amg.fp32Alloc) return 0;
    std::size_t bytes = 0;
    auto drop = [&bytes](DeviceBuffer<scalar>& x)
    {
        bytes += x.size()*sizeof(scalar);
        x = DeviceBuffer<scalar>();
    };
    const int G = amg.nLevels();
    if (!amg.vB.empty()) drop(amg.vB[0]);
    if (!amg.vX.empty()) drop(amg.vX[0]);
    for (int g = 0; g <= G && g < static_cast<int>(amg.vD.size()); ++g) drop(amg.vD[g]);
    for (int g = 0; g <= G && g < static_cast<int>(amg.vPc.size()); ++g) drop(amg.vPc[g]);
    drop(amg.wA);
    drop(amg.rA);
    return bytes;
}

// The residual's own vector on every grid (amgReleaseResidualScratch, device_amg.cuh). In the direct double cycle vR[g] is written
// by residualT and read by the restriction only, and vAx[g] between those two is the product the residual is made of, read by
// nothing after it until the post-smooth's product writes it again: r = b - A x in place in vAx, the same expression, restricted
// from there. Kept where a form reads them later: the scaled coarse correction (r . c after the recursion, and vAx for A c), the
// Chebyshev spectrum estimate (vR as its work), the fused products (vR beside their x in vAx), the single-precision cycle (whose
// spectrum and fallbacks are the double one's)
std::size_t amgReleaseResidualScratch(AMGData& amg)
{
    if (useChebyshev() || amg.corrScaling || amg.fp32Alloc || fusedLevelProducts != 0) return 0;
    std::size_t bytes = 0;
    for (DeviceBuffer<scalar>& x : amg.vR)
    {
        bytes += x.size()*sizeof(scalar);
        x = DeviceBuffer<scalar>();
    }
    return bytes;
}

bool amgPcgScratchReleasable(
    const AMGData& amg,
    bool corrScaling)
{
    // before the first solve only: a captured graph or the FP32 copy may name a vector after it
    const bool solved = amg.pcgCache || amg.fp32Alloc || (amg.gcache && amg.gcache->exec) || (amg.gcacheF && amg.gcacheF->exec);
    if (solved || amg.scratchKept != AMGData::ScratchKept::all) return false;
    return !(corrScaling || useChebyshev() || useTSGS() || amg.gsSmooth || fusedLevelProducts != 0);
}

std::size_t amgReleasePcgUnreadScratch(
    AMGData& amg,
    bool corrScaling,
    bool unread,
    bool residual)
{
    if (!amgPcgScratchReleasable(amg, corrScaling) || (!unread && !residual)) return 0;
    const bool single = amgSinglePrecisionCycle(amg);
    const int G = amg.nLevels();
    std::size_t bytes = 0;
    auto drop = [&bytes](std::vector<DeviceBuffer<scalar>>& v, int g)
    {
        if (g >= static_cast<int>(v.size())) return;
        bytes += v[g].size()*sizeof(scalar);
        v[g] = DeviceBuffer<scalar>();
    };
    for (int g = 0; g <= G; ++g)
    {
        if (unread)
        {
            drop(amg.vD, g);
            drop(amg.vPc, g);
        }
        if (unread && single && g < G)
        {
            // the single-precision cycle reads its own float vectors on every grid but the coarsest
            drop(amg.vAx, g);
            drop(amg.vX, g);
            drop(amg.vB, g);
        }
        if ((unread && single) || residual)
        {
            drop(amg.vR, g);
        }
    }
    if (unread && !single)
    {
        // the finest grid's right-hand side and correction are the PCG's rA and wA
        drop(amg.vB, 0);
        drop(amg.vX, 0);
    }
    amg.residualInProduct = single && residual;
    if (unread)
    {
        amg.scratchKept = single ? AMGData::ScratchKept::singleCycle : AMGData::ScratchKept::doubleCycle;
    }
    return bytes;
}

// every value buffer amgReleaseValues hands back, in one fixed order: the levels' coarse matrices, then each grid's rows' values and
// work vectors
template <class Amg, class Visit>
static void amgForEachValue(
    Amg& amg,
    Visit visit)
{
    for (auto& L : amg.level)
    {
        visit(L.cDiag);
        visit(L.cUpper);
        visit(L.cLower);
    }
    for (auto& x : amg.csr64Val)
    {
        visit(x);
    }
    for (auto* group : {&amg.vAx, &amg.vR, &amg.vX, &amg.vB, &amg.vD, &amg.vPc})
    {
        for (auto& x : *group)
        {
            visit(x);
        }
    }
}

std::size_t amgReleaseValues(AMGData& amg)
{
    if (amg.valuesReleased) throw std::logic_error("brae AMG: amgReleaseValues: the hierarchy's values are already handed back");
    // the forms whose own buffers live beside these, and whose values this does not hand back, are not for it
    if (!amgValuesReleasable(amg))
        throw std::runtime_error("brae AMG: amgReleaseValues is for the direct double weighted-Jacobi cycle of an injection hierarchy: "
                                 "a single-precision copy, a smoothed hierarchy, a Gauss-Seidel or Chebyshev smoother or the scaled "
                                 "coarse correction keeps values of its own");
    std::size_t bytes = 0;
    amg.releasedSizes.clear();
    amgForEachValue(amg, [&](DeviceBuffer<scalar>& x)
    {
        amg.releasedSizes.push_back(x.size());
        bytes += x.size()*sizeof(scalar);
        x = DeviceBuffer<scalar>();
    });
    amg.valuesReleased = true;
    return bytes;
}

bool amgValuesReleasable(const AMGData& amg)
{
    return !(amg.fp32Alloc || amg.saSmooth || amg.gsSmooth || amg.corrScaling || useChebyshev());
}

bool amgJacobiCycle()
{
    return !useGS() && !useTSGS() && !useChebyshev() && !useSA();
}

bool amgFineRowsOn()
{
    return amgFineCsrOn();
}

bool amgCoarseRowsOn()
{
    return amgCsr64Below() > 0;
}

void amgTakeValues(AMGData& amg)
{
    if (!amg.valuesReleased) return;
    std::size_t k = 0;
    amgForEachValue(amg, [&](DeviceBuffer<scalar>& x)
    {
        if (k >= amg.releasedSizes.size()) throw std::logic_error("brae AMG: amgTakeValues: the hierarchy changed shape since its values were handed back");
        const std::size_t n = amg.releasedSizes[k];
        k += 1;
        if (n > 0) x.resize(n);
    });
    if (k != amg.releasedSizes.size()) throw std::logic_error("brae AMG: amgTakeValues: the hierarchy changed shape since its values were handed back");
    amg.valuesReleased = false;
}

void amgValueKey(
    const AMGData& amg,
    std::vector<const void*>& key)
{
    amgForEachValue(amg, [&](const DeviceBuffer<scalar>& x)
    {
        key.push_back(x.data());
    });
}

// the single-precision values and work vectors, in one fixed order after amgForEachValue's
template <class Amg, class Visit>
static void amgForEachValueF(
    Amg& amg,
    Visit visit)
{
    for (auto* group : {&amg.fDiag, &amg.fUpper, &amg.fLower, &amg.vAxF, &amg.vRF, &amg.vXF, &amg.vBF, &amg.csrVal})
    {
        for (auto& x : *group)
        {
            visit(x);
        }
    }
}

bool amgSolveValuesParkable(
    const AMGData& amg,
    bool corrScaling)
{
    return !(amg.saSmooth || amg.gsSmooth || corrScaling || useChebyshev() || useTSGS() || amgCsr64Below() > 0 || amg.keptValid);
}

std::size_t amgParkSolveValues(
    AMGData& amg)
{
    if (amg.valuesParked) return 0;
    std::size_t bytes = 0;
    amg.parkedSizes.clear();
    amgForEachValue(amg, [&](DeviceBuffer<scalar>& x)
    {
        amg.parkedSizes.push_back(x.size());
        bytes += x.size()*sizeof(scalar);
        x.park();
    });
    amgForEachValueF(amg, [&](DeviceBuffer<float>& x)
    {
        amg.parkedSizes.push_back(x.size());
        bytes += x.size()*sizeof(float);
        x.park();
    });
    // the single-precision copies went with them, and a cycle captured outside the PCG graph names them by address
    amg.fp32Current = false;
    amg.fp32Stands = false;
    amg.valuesParked = true;
    return bytes;
}

void amgTakeSolveValues(
    AMGData& amg)
{
    if (!amg.valuesParked) return;
    std::size_t k = 0;
    const auto take = [&](auto& x)
    {
        if (k >= amg.parkedSizes.size())
            throw std::logic_error("brae AMG: amgTakeSolveValues: the hierarchy changed shape since its values were parked");
        const std::size_t n = amg.parkedSizes[k];
        k += 1;
        x.resize(n);
    };
    amgForEachValue(amg, [&](DeviceBuffer<scalar>& x)
    {
        take(x);
    });
    amgForEachValueF(amg, [&](DeviceBuffer<float>& x)
    {
        take(x);
    });
    if (k != amg.parkedSizes.size())
        throw std::logic_error("brae AMG: amgTakeSolveValues: the hierarchy changed shape since its values were parked");
    amg.valuesParked = false;
    // the V-cycle graphs of the plain loop are keyed on the matrix, not on these: captured again
    if (amg.gcache && amg.gcache->exec) amg.gcache = std::make_unique<AMGGraphCache>();
    if (amg.gcacheF && amg.gcacheF->exec) amg.gcacheF = std::make_unique<AMGGraphCache>();
}

void amgMovableBuffers(
    const AMGData& amg,
    GraphBuffers& out)
{
    amgForEachValue(amg, [&](const DeviceBuffer<scalar>& x)
    {
        out.add(x.data(), x.size()*sizeof(scalar));
    });
    amgForEachValueF(amg, [&](const DeviceBuffer<float>& x)
    {
        out.add(x.data(), x.size()*sizeof(float));
    });
    out.add(amg.wA.data(), amg.wA.size()*sizeof(scalar));
    out.add(amg.rA.data(), amg.rA.size()*sizeof(scalar));
}

} // namespace brae
