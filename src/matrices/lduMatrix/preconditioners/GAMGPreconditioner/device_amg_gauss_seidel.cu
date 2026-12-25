// Standalone symGaussSeidel LINEAR SOLVER (OpenFOAM smoothSolver's stopping rule around a MULTICOLOUR
// Gauss-Seidel sweep -- not symGaussSeidelSmoother's index order; see device_amg.cuh): the FP64 host loop,
// the device-resident conditional-graph variant (BRAE_GS_DEVICE, CUDA>=13), and the FP32 twin (BRAE_TURB_FP32).
// Used for the momentum/turbulence GaussSeidel solver option -- it is NOT part of the AMG V-cycle (it only reuses
// the multicolor sweep gsSweep + the FP32 SpMV amulF, both from headers). Verbatim split of device_amg.cu -- no
// logic change. The greedy coloring builder greedyColor stays in the AMG core; declared locally below.
#include "device_amg.cuh"          // AMGData / GridColoring / DeviceSolverPerf / deviceSymGaussSeidel decl
#include "device_amg_detail.cuh"   // safeDiag / nBlocks / TPB / BRAE_HAS_GS_DEVICE
#include "device_amg_internal.cuh" // Coloring, gsSweep, gsScaleInvK, LduF/lduF/cast_, amulF
#include "device_sym_gauss_seidel.cuh"  // the level-scheduled sweep the default path runs
#include "amg_kernels.cuh"         // gsColorT<> (the multicolor GS kernel)
#include "device_ldu.cuh"          // DeviceLduView / deviceAmul
#include "device_blas.cuh"         // deviceCopy / deviceAxpy / deviceSumMagInto
#include "device_pcg.cuh"          // normFactorOnHost / announceNormFactorMode / deviceReadScalar
#include "memx.cuh"
#include "graph_relocate.cuh"
#include <cuda_runtime.h>
#include <map>
#include <stdexcept>
#include <cstring>
#include <thread>
#include <string>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <chrono>

namespace brae {

// BRAE_MEMX_GS_LEAN_LEVELS: a GaussSeidel solve's level set holds the ascending walk only; a symGaussSeidel solve on
// the same mesh grows the descending one in place, the buffers already held staying where they are
static bool gsLeanLevels()
{
    static const bool lean = memx::on("BRAE_MEMX_GS_LEAN_LEVELS");
    return lean;
}
static GSLevelParts gsSolveParts(
    bool symmetric)
{
    const bool lean = gsLeanLevels();
    static bool said = false;
    if (lean && !symmetric && !said)
    {
        said = true;
        if (memx::announce("BRAE_MEMX_GS_LEAN_LEVELS"))
        {
            std::printf("brae: memx: BRAE_MEMX_GS_LEAN_LEVELS%s: a GaussSeidel solve's level set holds its ascending walk "
                        "only\n",
                        memx::how("BRAE_MEMX_GS_LEAN_LEVELS"));
        }
    }
    GSLevelParts parts;
    parts.backward = symmetric || !lean;
    return parts;
}

// BRAE_MEMX_GS_LEAN_NORM: the device loop forms its residuals in the product's vector and keeps no residual vector
static bool gsLeanNorm()
{
    static const bool on = []()
    {
        const bool lean = memx::eligible("BRAE_MEMX_GS_LEAN_NORM",
                                         !deviceResidualAsAmul(),
                                         "the loop residual as source - A psi (BRAE_CONTROL_DEVICE_GS_RESIDUAL_AMUL) reads both");
        if (lean && memx::announce("BRAE_MEMX_GS_LEAN_NORM"))
        {
            std::printf("brae: memx: BRAE_MEMX_GS_LEAN_NORM%s: the device smoothSolver loop's residuals are formed in its "
                        "product's vector\n",
                        memx::how("BRAE_MEMX_GS_LEAN_NORM"));
        }
        return lean;
    }();
    return on;
}

// BRAE_MEMX_GS3_RELEASE: a device solve's per-solve operands go back to the pool at its end, each at its address (the level
// walk's graphs are rewritten where one comes back elsewhere, graph_relocate.cuh; the colour sweep captures none)
bool gaussSeidelReleaseOperands()
{
    static const bool on = []()
    {
        const bool release = memx::on("BRAE_MEMX_GS3_RELEASE");
        if (release && memx::announce("BRAE_MEMX_GS3_RELEASE"))
        {
            std::printf("brae: memx: BRAE_MEMX_GS3_RELEASE%s: a device Gauss-Seidel solve's operands in walk order go back to "
                        "the pool at its end\n",
                        memx::how("BRAE_MEMX_GS3_RELEASE"));
        }
        return release;
    }();
    return on;
}

// r = b - A x in the product's vector: the copy-and-axpy's b + (-1) A x, the same bits
__global__
void gsResidualInPlaceK(
    int n,
    const scalar* __restrict__ b,
    scalar* ax)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n)
    {
        ax[i] = b[i] - ax[i];
    }
}

// the initial residual into r, or in place in Ax under BRAE_MEMX_GS_LEAN_NORM (r is then Ax)
static void gsInitialResidual(
    const DeviceLduView& A,
    const DeviceBuffer<scalar>& psi,
    const DeviceBuffer<scalar>& b,
    DeviceBuffer<scalar>& Ax,
    DeviceBuffer<scalar>& r)
{
    deviceAmul(A, psi, Ax);
    if (&r == &Ax)
    {
        // TEST CONTROL BRAE_CONTROL_GS_LEAN_NORM_SKIP, deliberately wrong: the initial residual left as A psi
        static const bool skip = std::getenv("BRAE_CONTROL_GS_LEAN_NORM_SKIP") != nullptr;
        const int n = static_cast<int>(Ax.size());
        if (n > 0 && !skip)
        {
            gsResidualInPlaceK<<<nBlocks(n), TPB, 0, cudaStreamPerThread>>>(n, b.data(), Ax.data());
        }
        return;
    }
    deviceCopy(r, b);
    deviceAxpy(-1.0, Ax, r);
}

// greedy multicolor coloring -- built by the AMG hierarchy (device_amg.cu); shared with the GS solver's cache.
Coloring greedyColor(const std::vector<label>& owner, const std::vector<label>& nei, int nC);

// Greedy cell coloring for the symGaussSeidel scalar solver, cached per mesh (keyed on A.owner, the graph is fixed
// per mesh; the matrix VALUES change every call, the coloring does not). Shared by the host-loop and device-graph paths.
static const GridColoring& gsColoringFor(const DeviceLduView& A)
{
    static std::map<const label*, GridColoring> colorCache;
    cacheStat("gs-coloring", colorCache.size());
    auto it = colorCache.find(A.owner);
    // the pointer is recycled by the pool; the addressing id and the sizes say whether it is the same graph
    if (it != colorCache.end()
     && (it->second.nCells != A.nCells || it->second.addressingId != A.addressingId))
    {
        colorCache.erase(it);
        it = colorCache.end();
    }
    if (it == colorCache.end())
    {
        const int nF = A.nInternalFaces;
        std::vector<label> ownerH(nF), neiH(nF);
        cudaMemcpy(ownerH.data(), A.owner, nF*sizeof(label), cudaMemcpyDeviceToHost);
        cudaMemcpy(neiH.data(),   A.nei,   nF*sizeof(label), cudaMemcpyDeviceToHost);
        Coloring c = greedyColor(ownerH, neiH, A.nCells);
        GridColoring gc;
        gc.nColors=c.nColors;
        gc.nCells = A.nCells;
        gc.addressingId = A.addressingId;
        gc.cells.copyFrom(c.cells);
        gc.start.copyFrom(c.start);
        gc.startH=c.start;
        it = colorCache.emplace(A.owner, std::move(gc)).first;
    }
    return it->second;
}

// Device-resident symGaussSeidel (BRAE_GS_DEVICE). The host-loop symGaussSeidel below reads the residual norm to the
// host after every sweep (a blocking D2H) to decide {converged? stop}; on the turbulent k/epsilon path that read is
// the dominant host stall. This variant moves the decision onto the GPU via a conditional-graph WHILE node: the loop
// body (fwd+bwd sweep, residual recompute, normalize, stop-test) is captured once and replayed on-device while a tiny
// kernel drives the loop condition with cudaGraphSetConditional(). It is exact, not batched: the on-device test is the
// same per-sweep predicate (res<tol || res<relTol*init || iter>=maxIter), so the sweep count and psi are bit-identical
// to the host loop. The only host sync left is the one initial-residual read per solve, which SIMPLE needs anyway.
//
// Graph-replay invariants: the k/epsilon matrix is reassembled into per-call temporaries each outer iter, so the
// incoming (diag,upper,lower,b) pointers move; the graph instead references stable cache-owned buffers and the current
// matrix is copied in (async D2D) before each replay. The graph cache is keyed on psi (a persistent field buffer), so k
// and epsilon get independent graph instances; the buffers they read are the mesh's one operand set (GSOperandSet).
// normFactor is a device-resident scalar; tol/relTol/maxIter are baked in at capture. WHILE nodes require CUDA >= 13;
// on older toolkits this path compiles out and the host loop below is used.
#if CUDART_VERSION >= 13000
// The host loop's stop test, run on the device: `sweeps += nSweeps` (smoothSolver.C:205 counts sweeps,
// not evaluations), then stop on `(converged || sweeps >= maxIter) && sweeps >= minIter`. One thread; the
// handle is the WHILE node's condition.
__global__
void gsSetCondK(
    cudaGraphConditionalHandle h,
    const scalar* res,
    scalar tol,
    const scalar* init,
    scalar relTol,
    int* iter,
    int maxIter,
    int minIter,
    int sweepsPer)
{
    if (threadIdx.x || blockIdx.x) return;
    const int it = (*iter += sweepsPer);
    const scalar r = *res;
    // smoothSolver.C:202-208: on while (n < maxIter && !converged) || n < minIter -- minIter outranks maxIter
    const bool converged = (r < tol) || (r < relTol * (*init));
    const bool stop = (converged || (it >= maxIter)) && (it >= minIter);
    cudaGraphSetConditional(h, stop ? 0u : 1u);
}
// THE OPERANDS, ONE SET PER MESH. A solve copies its matrix and source in, permutes them into walk order
// and evaluates its residual in them; nothing in the set outlives the solve that filled it, and the solves
// on a mesh run one after another on the thread's stream, so every field solved on the mesh in turn takes
// the same set. Slot k is component k of a fused solve; a scalar solve takes slot 0. One set per field
// was 64 B per cell + 48 B per internal face each: on TJunction at 19.04 M cells, five fields, 18.3 GiB of
// a 21.2 GiB rise in GPU peak. One set per mesh: peak 62,774 -> 46,902 MiB there, 13,216 -> 10,144 MiB at
// 3.875 M, the same step time (0.421/0.434 s against 0.421/0.428 s, alternating on one GH200, 2026-12-18)
// and every field, residual and sweep count byte-identical.
struct GSOperandSet
{
    DeviceBuffer<scalar> gsUpper, gsLower;                                     // shared by the components
    GSLevelCoefs lc;                                                           // the coefficients in walk order
    DeviceBuffer<scalar> gsDiag[GS_FUSED_MAX], gsB[GS_FUSED_MAX], Ax[GS_FUSED_MAX], r[GS_FUSED_MAX];
    GSLevelCells cc[GS_FUSED_MAX];                                             // diagonal and source in walk order
    // The graphs bake these buffers' addresses: a graph whose buffers moved is rewritten in place (gsOperandsNamed)
};
static GSOperandSet& gsOperandsFor(
    const DeviceLduView& A)
{
    static auto& sets = *new std::map<const void*, GSOperandSet>();          // leaked, as the graph caches below
    GSOperandSet& s = sets[(const void*)A.owner];
    cacheStat("gs-operands", sets.size());
    return s;
}
static void gsOperandsSize(
    GSOperandSet& s,
    int nSlots,
    int nC,
    int nF)
{
    s.gsUpper.resize(nF);
    s.gsLower.resize(nF);
    for (int k = 0; k < nSlots; ++k)
    {
        s.gsDiag[k].resize(nC);
        s.gsB[k].resize(nC);
        s.Ax[k].resize(nC);
        if (gsLeanNorm())
        {
            s.r[k] = DeviceBuffer<scalar>();
        }
        else
        {
            s.r[k].resize(nC);
        }
    }
}
static void gsNamed(
    GraphBuffers& out,
    const DeviceBuffer<scalar>& x)
{
    out.add(x.data(), x.size()*sizeof(scalar));
}
// what a graph of `nSlots` components reads of the set, the descending walk's operands only for a symmetric sweep
static GraphBuffers gsOperandsNamed(
    const GSOperandSet& s,
    int nSlots,
    bool symmetric)
{
    GraphBuffers out;
    gsNamed(out, s.gsUpper);
    gsNamed(out, s.gsLower);
    gsNamed(out, s.lc.fwd);
    if (symmetric)
    {
        gsNamed(out, s.lc.bwd);
    }
    for (int k = 0; k < nSlots; ++k)
    {
        gsNamed(out, s.gsDiag[k]);
        gsNamed(out, s.gsB[k]);
        gsNamed(out, s.Ax[k]);
        gsNamed(out, s.r[k]);
        gsNamed(out, s.cc[k].fwdDiag);
        gsNamed(out, s.cc[k].fwdB);
        if (symmetric)
        {
            gsNamed(out, s.cc[k].bwdDiag);
            gsNamed(out, s.cc[k].bwdB);
        }
    }
    return out;
}
// BRAE_MEMX_GS3_RELEASE: the set back to the pool at a solve's end; the next solve sizes it again
static void gsOperandsPark(
    GSOperandSet& s)
{
    if (!gaussSeidelReleaseOperands()) return;
    s.gsUpper.park();
    s.gsLower.park();
    s.lc.fwd.park();
    s.lc.bwd.park();
    for (int k = 0; k < GS_FUSED_MAX; ++k)
    {
        s.gsDiag[k].park();
        s.gsB[k].park();
        s.Ax[k].park();
        s.r[k].park();
        s.cc[k].fwdDiag.park();
        s.cc[k].bwdDiag.park();
        s.cc[k].fwdB.park();
        s.cc[k].bwdB.park();
    }
}
struct GSGraphCache
{
    cudaGraphExec_t exec = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphConditionalHandle handle{};
    const void* key = nullptr;
    int scratchEpoch = -1;        // deviceReductionScratchEpoch() at capture
    const void* owner = nullptr;  // the mesh the baked levels, CSR and buffer sizes belong to
    int nC = -1, nF = -1;
    unsigned long long addressingId = 0;   // ...and its content's identity, since the pointer is recycled
    // tol/relTol/maxIter/minIter/nSweeps/symmetric are ARGUMENTS of the captured kernels, so a solve
    // that changes any of them on the same field (kFinal after k, a tightened arm in a gate) must
    // re-capture. Keying on psi alone replayed the previous solve's rule.
    scalar tol = -1, relTol = -1;
    int    maxIter = -1, minIter = -1, sweepsPer = -1;
    bool   symmetric = true;
    const GSOperandSet* ops = nullptr;     // the mesh's operand set the capture baked, the WHILE node's body, and what it names
    cudaGraph_t body = nullptr;
    GraphBuffers held;
    DeviceBuffer<scalar> gNormF, gInit, gRes;
    DeviceBuffer<int> gIter;
    ~GSGraphCache()
    {
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
    }
};
// OpenFOAM's smoothSolver loop, on the device: sweep, residual, stop test, all inside a conditional-graph
// WHILE node, replayed with one launch. The host loop below reads the residual back once per sweep and
// blocks on it; measured on T3A (item 55), those reads were 31 of the turbulence hook's ~43 ms per outer
// iteration against 11.5 ms of kernels -- the CPU and GPU never overlapped. This path syncs TWICE per
// solve: the initial residual (OpenFOAM's `Initial residual`, which the report needs first) and the
// final residual + count after the loop (item 52's report line). Same sweeps, same residual, same stop,
// so tests/gs_ladder and tests/solve_report_vs_openfoam hold it to OpenFOAM exactly as the host loop.
static void deviceSymGaussSeidelGraph(
    const DeviceLduView& A,
    const DeviceBuffer<scalar>& b,
    DeviceBuffer<scalar>& psi,
    const scalar* dNormFactor,
    scalar tol,
    scalar relTol,
    int maxIter,
    int minIter,
    int sweepsPer,
    bool symmetric,
    DeviceSolverPerf& perf)
{
    const DeviceGaussSeidelLevels& lv = gsLevelsFor(A, gsSolveParts(symmetric));
    static auto& cache = *new std::map<const void*, GSGraphCache>();  // leaked (no static-dtor-after-context-teardown hazard)
    GSGraphCache& c = cache[psi.data()];
    cacheStat("gs-graph", cache.size());
    GSOperandSet& o = gsOperandsFor(A);
    const int nC = A.nCells, nF = A.nInternalFaces;
    gsOperandsSize(o, 1, nC, nF);
    c.gNormF.resize(1);
    c.gInit.resize(1);
    c.gRes.resize(1);
    c.gIter.resize(1);
    // copy the current matrix + rhs into the mesh's stable graph-referenced buffers (async D2D, no host sync)
    cudaMemcpyAsync(o.gsDiag[0].data(), A.diag,  nC*sizeof(scalar), cudaMemcpyDeviceToDevice, cudaStreamPerThread);
    cudaMemcpyAsync(o.gsUpper.data(),   A.upper, nF*sizeof(scalar), cudaMemcpyDeviceToDevice, cudaStreamPerThread);
    cudaMemcpyAsync(o.gsLower.data(),   A.lower, nF*sizeof(scalar), cudaMemcpyDeviceToDevice, cudaStreamPerThread);
    cudaMemcpyAsync(o.gsB[0].data(),    b.data(),nC*sizeof(scalar), cudaMemcpyDeviceToDevice, cudaStreamPerThread);
    cudaMemcpyAsync(c.gNormF.data(), dNormFactor, sizeof(scalar), cudaMemcpyDeviceToDevice, cudaStreamPerThread);
    DeviceLduView sA = A;
    sA.diag = o.gsDiag[0].data();
    sA.upper = o.gsUpper.data();
    sA.lower = o.gsLower.data();  // stable values + mesh topology
    // this solve's operands in walk order (item 60b): permuted once here, read by every captured sweep. GaussSeidel's
    // ascending walk reads the forward half only, so only a symmetric solve sizes and fills the backward one
    // (16 B a cell and 16 B an internal face of the 80 and 80 a one-component walk adds)
    gsLevelCoefsRefresh(sA, lv, o.lc, symmetric);
    gsLevelCellsRefresh(sA, o.gsB[0], lv, o.cc[0], symmetric);
    DeviceBuffer<scalar>& gsB = o.gsB[0];
    DeviceBuffer<scalar>& Ax = o.Ax[0];
    DeviceBuffer<scalar>& r = gsLeanNorm() ? o.Ax[0] : o.r[0];
    // initial residual (also PRE-SIZES Ax/r and the reduction scratch, so the capture allocates nothing)
    gsInitialResidual(sA, psi, gsB, Ax, r);
    deviceSumMagInto(r, c.gInit.data());
    gsScaleInvK<<<1,1,0,cudaStreamPerThread>>>(c.gInit.data(), c.gNormF.data());     // gInit = sum|r| / normFactor
    scalar initRes;
    // read 1 of 2: OF initialResidual. A mailbox publish where the D2H copy sat, and a host spin instead
    // of a queue drain; BRAE_READ_SCALAR_SYNC=1 restores the copy and the sync here and everywhere else.
    const DeviceReadValue initV[1] =
    {
        {c.gInit.data(), &initRes, false}
    };
    deviceReadValues(initV, 1);
    if (initRes < tol && minIter <= 0)
    {
        perf = {initRes, initRes, 0};
        gsOperandsPark(o);
        return;
    }
    cudaMemsetAsync(c.gIter.data(), 0, sizeof(int), cudaStreamPerThread);
    // the reduction scratch is freed and regrown on demand; a graph holding the old pointer must rebuild
    const int epoch = deviceReductionScratchEpoch();
    bool recapture = !c.exec || c.key != psi.data() || c.tol != tol || c.relTol != relTol
                        || c.maxIter != maxIter || c.minIter != minIter || c.sweepsPer != sweepsPer
                        || c.symmetric != symmetric || c.scratchEpoch != epoch
                        || c.owner != (const void*)A.owner || c.nC != nC || c.nF != nF
                        || c.addressingId != A.addressingId
                        || c.ops != &o;
    if (!recapture)
    {
        recapture = graphRelocate({c.graph, c.body}, c.exec, c.held, gsOperandsNamed(o, 1, symmetric), "Gauss-Seidel")
                 == GraphMove::recapture;
    }
    if (recapture)
    {
        if (c.exec)
        {
            cudaGraphExecDestroy(c.exec);
            c.exec  = nullptr;
        }
        if (c.graph)
        {
            cudaGraphDestroy(c.graph);
            c.graph = nullptr;
        }
        cudaCheck(cudaGraphCreate(&c.graph, 0), "gs graph create");
        cudaCheck(cudaGraphConditionalHandleCreate(&c.handle, c.graph, 1, cudaGraphCondAssignDefault), "gs cond handle");
        cudaGraphNodeParams cp = {};
        cp.type = cudaGraphNodeTypeConditional;
        cp.conditional.handle = c.handle;
        cp.conditional.type = cudaGraphCondTypeWhile;
        cp.conditional.size = 1;
        cudaGraphNode_t cnode;
        cudaCheck(cudaGraphAddNode(&cnode, c.graph, nullptr, nullptr, 0, &cp), "gs cond node");
        cudaGraph_t body = cp.conditional.phGraph_out[0];
        cudaCheck(cudaStreamBeginCaptureToGraph(cudaStreamPerThread, body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal), "gs capture begin");
        // smoothSolver.C:186: nSweeps sweeps, THEN one residual evaluation
        for (int sw = 0; sw < sweepsPer; ++sw) deviceSymGaussSeidelSweepExact(sA, gsB, psi, lv, symmetric, &o.lc, &o.cc[0]);
        // ...which is lduMatrix::residual, not source - A.psi (deviceResidual, device_ldu.cuh)
        if (deviceResidualAsAmul())
        {
            deviceAmul(sA, psi, Ax);
            deviceCopy(r, gsB);
            deviceAxpy(-1.0, Ax, r);
        }
        else
        {
            deviceResidual(sA, psi, gsB, r);
        }
        deviceSumMagInto(r, c.gRes.data());
        gsScaleInvK<<<1,1,0,cudaStreamPerThread>>>(c.gRes.data(), c.gNormF.data());      // finalRes = sum|r| / normFactor
        gsSetCondK<<<1,1,0,cudaStreamPerThread>>>(c.handle, c.gRes.data(), tol, c.gInit.data(), relTol,
                                                  c.gIter.data(), maxIter, minIter, sweepsPer);
        cudaGraph_t tmp;
        cudaCheck(cudaStreamEndCapture(cudaStreamPerThread, &tmp), "gs capture end");
        cudaCheck(cudaGraphInstantiate(&c.exec, c.graph, 0), "gs graph instantiate");
        c.key = psi.data(); c.scratchEpoch = epoch;
        c.owner = A.owner; c.nC = nC; c.nF = nF; c.addressingId = A.addressingId;
        c.tol = tol; c.relTol = relTol; c.maxIter = maxIter; c.minIter = minIter;
        c.sweepsPer = sweepsPer; c.symmetric = symmetric;
        c.ops = &o;
        c.body = body;
        c.held = gsOperandsNamed(o, 1, symmetric);
    }
    cudaCheck(cudaGraphLaunch(c.exec, cudaStreamPerThread), "gs graph launch");       // replay: loop runs to its stop on-device
    // read 2 of 2: the report. The host loop paid a blocking read once per sweep.
    scalar finalRes;
    int nIter;
    // The residual and the sweep count in ONE publish and ONE wait, in the order the two copies had. The
    // graph was LAUNCHED here, not captured, so this read is outside any capture.
    const DeviceReadValue repV[2] =
    {
        {c.gRes.data(), &finalRes, false},
        {c.gIter.data(), &nIter, true}
    };
    deviceReadValues(repV, 2);
    perf = {initRes, finalRes, nIter};
    // the read waited for the graph; every later use of these blocks is queued after it on this stream
    gsOperandsPark(o);
    if (std::getenv("BRAE_GS_DEBUG"))
        std::printf("    GS[dev] init=%.4e final=%.4e sweeps=%d (relTol=%.2g nSweeps=%d)\n", initRes, finalRes, nIter, relTol, sweepsPer);
}

// ---------------------------------------------------------------------------------------------------
// The FUSED loop (item 60a): the components of one vector matrix in one WHILE graph. Per iteration of the
// body: nSweeps fused sweeps over the still-active components, then every component's residual
// (the same amul / copy / axpy / sumMag on its own diag, source and psi as the scalar graph runs), then
// ONE stop kernel that applies gsSetCondK's test to each active component -- counting its sweeps,
// recording its final residual, retiring it when it stops -- and keeps the loop alive while any remains.
// A component's sequence of sweeps, residual evaluations and its stopping point are therefore exactly
// what the scalar graph gives it; the only thing shared is the launch.
__global__
void gsFusedCondK(
    cudaGraphConditionalHandle h,
    int nComp,
    const scalar* res,
    scalar tol,
    const scalar* init,
    scalar relTol,
    int* iter,
    int maxIter,
    int minIter,
    int sweepsPer,
    int* active,
    scalar* fin)
{
    if (threadIdx.x || blockIdx.x) return;
    unsigned any = 0u;
    for (int k = 0; k < nComp; ++k)
    {
        if (!active[k]) continue;
        const int it = (iter[k] += sweepsPer);
        const scalar r = res[k];
        fin[k] = r;
        // smoothSolver.C:202-208: on while (n < maxIter && !converged) || n < minIter -- minIter outranks maxIter
        const bool converged = (r < tol) || (r < relTol * init[k]);
        const bool stop = (converged || (it >= maxIter)) && (it >= minIter);
        if (stop) active[k] = 0;
        else      any = 1u;
    }
    cudaGraphSetConditional(h, any);
}
__global__
void gsScaleInvNK(int n, scalar* x, const scalar* nf)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) x[i] = x[i] / nf[i];
}
struct GSFusedGraphCache
{
    cudaGraphExec_t exec = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphConditionalHandle handle{};
    int nComp = 0;
    const void* psiKey[GS_FUSED_MAX] = {};
    const void* owner = nullptr;
    int nC = -1, nF = -1, scratchEpoch = -1;
    unsigned long long addressingId = 0;
    scalar tol = -1, relTol = -1;
    int    maxIter = -1, minIter = -1, sweepsPer = -1;
    bool   symmetric = true;
    const GSOperandSet* ops = nullptr;     // the mesh's operand set the capture baked, the WHILE node's body, and what it names
    cudaGraph_t body = nullptr;
    GraphBuffers held;
    DeviceBuffer<scalar> gNormF, gInit, gRes, gFinal;                          // [nComp]
    DeviceBuffer<int>    gIter, gActive;                                       // [nComp]
    ~GSFusedGraphCache()
    {
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
    }
};
static void deviceSymGaussSeidelGraphFused(
    int nComp,
    const GSFusedComponent* comps,
    scalar tol,
    scalar relTol,
    int maxIter,
    int minIter,
    int sweepsPer,
    bool symmetric,
    DeviceSolverPerf* perf)
{
    const DeviceLduView& A0 = *comps[0].A;
    const DeviceGaussSeidelLevels& lv = gsLevelsFor(A0, gsSolveParts(symmetric));
    static auto& cache = *new std::map<const void*, GSFusedGraphCache>();
    GSFusedGraphCache& c = cache[comps[0].psi->data()];
    cacheStat("gs-fused-graph", cache.size());
    GSOperandSet& o = gsOperandsFor(A0);
    const int nC = A0.nCells, nF = A0.nInternalFaces;
    gsOperandsSize(o, nComp, nC, nF);
    for (auto* v : {&c.gNormF, &c.gInit, &c.gRes, &c.gFinal}) v->resize(nComp);
    c.gIter.resize(nComp);
    c.gActive.resize(nComp);
    cudaMemcpyAsync(o.gsUpper.data(), A0.upper, nF*sizeof(scalar), cudaMemcpyDeviceToDevice, cudaStreamPerThread);
    cudaMemcpyAsync(o.gsLower.data(), A0.lower, nF*sizeof(scalar), cudaMemcpyDeviceToDevice, cudaStreamPerThread);
    scalar nfH[GS_FUSED_MAX];
    DeviceLduView sA[GS_FUSED_MAX];
    // the padding zeroed, so no word of the struct but its pointers can read as a device address (graphRelocateStructsOf)
    GSFusedOperands ops;
    std::memset(static_cast<void*>(&ops), 0, sizeof ops);
    ops.nComp = nComp;
    ops.active = c.gActive.data();
    for (int k = 0; k < nComp; ++k)
    {
        cudaMemcpyAsync(o.gsDiag[k].data(), comps[k].A->diag,   nC*sizeof(scalar), cudaMemcpyDeviceToDevice, cudaStreamPerThread);
        cudaMemcpyAsync(o.gsB[k].data(),    comps[k].b->data(), nC*sizeof(scalar), cudaMemcpyDeviceToDevice, cudaStreamPerThread);
        nfH[k] = comps[k].normFactor;
        if (comps[k].dNormFactor)
            cudaMemcpyAsync(c.gNormF.data() + k, comps[k].dNormFactor, sizeof(scalar), cudaMemcpyDeviceToDevice, cudaStreamPerThread);
        sA[k] = *comps[k].A;
        sA[k].diag  = o.gsDiag[k].data();
        sA[k].upper = o.gsUpper.data();
        sA[k].lower = o.gsLower.data();
        ops.diag[k] = o.gsDiag[k].data();
        ops.b[k]    = o.gsB[k].data();
        ops.psi[k]  = comps[k].psi->data();
    }
    for (int k = 0; k < nComp; ++k)
        if (!comps[k].dNormFactor)
            cudaMemcpyAsync(c.gNormF.data() + k, nfH + k, sizeof(scalar), cudaMemcpyHostToDevice, cudaStreamPerThread);
    // this solve's operands in walk order (item 60b): the shared coefficients once, the cells per component; the
    // backward half for a symmetric solve only, as in the scalar graph above
    gsLevelCoefsRefresh(sA[0], lv, o.lc, symmetric);
    const GSLevelCells* ccp[GS_FUSED_MAX] = {};
    for (int k = 0; k < nComp; ++k)
    {
        gsLevelCellsRefresh(sA[k], o.gsB[k], lv, o.cc[k], symmetric);
        ccp[k] = &o.cc[k];
    }
    // every component's initial residual, one read (sync 1 of 2); this also pre-sizes the scratch
    DeviceBuffer<scalar>* rk[GS_FUSED_MAX] = {};
    for (int k = 0; k < nComp; ++k)
    {
        rk[k] = gsLeanNorm() ? &o.Ax[k] : &o.r[k];
        gsInitialResidual(sA[k], *comps[k].psi, o.gsB[k], o.Ax[k], *rk[k]);
        deviceSumMagInto(*rk[k], c.gInit.data() + k);
    }
    gsScaleInvNK<<<1, 32, 0, cudaStreamPerThread>>>(nComp, c.gInit.data(), c.gNormF.data());
    scalar initH[GS_FUSED_MAX];
    // The nComp initial residuals in one wait. They are contiguous, so the copy was one; the mailbox
    // carries them as nComp values read by the one publish thread, which is the same snapshot.
    DeviceReadValue initV[GS_FUSED_MAX];
    for (int k = 0; k < nComp; ++k)
    {
        initV[k] = {c.gInit.data() + k, initH + k, false};
    }
    deviceReadValues(initV, nComp);
    int activeH[GS_FUSED_MAX];
    int nActive = 0;
    for (int k = 0; k < nComp; ++k)
    {
        perf[k] = {initH[k], initH[k], 0};
        activeH[k] = (initH[k] < tol && minIter <= 0) ? 0 : 1;      // the scalar graph's early-out, per component
        nActive += activeH[k];
    }
    if (nActive == 0)
    {
        gsOperandsPark(o);
        return;
    }
    cudaMemcpyAsync(c.gActive.data(), activeH, nComp*sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread);
    cudaMemsetAsync(c.gIter.data(), 0, nComp*sizeof(int), cudaStreamPerThread);
    cudaMemcpyAsync(c.gFinal.data(), c.gInit.data(), nComp*sizeof(scalar), cudaMemcpyDeviceToDevice, cudaStreamPerThread);
    const int epoch = deviceReductionScratchEpoch();
    bool same = c.exec && c.nComp == nComp && c.tol == tol && c.relTol == relTol && c.maxIter == maxIter
             && c.minIter == minIter && c.sweepsPer == sweepsPer && c.symmetric == symmetric
             && c.scratchEpoch == epoch && c.owner == (const void*)A0.owner && c.nC == nC && c.nF == nF
             && c.addressingId == A0.addressingId && c.ops == &o;
    for (int k = 0; k < nComp; ++k) same = same && c.psiKey[k] == (const void*)comps[k].psi->data();
    if (same)
    {
        same = graphRelocate({c.graph, c.body}, c.exec, c.held, gsOperandsNamed(o, nComp, symmetric), "fused Gauss-Seidel")
            != GraphMove::recapture;
    }
    if (!same)
    {
        if (c.exec)
        {
            cudaGraphExecDestroy(c.exec);
            c.exec = nullptr;
        }
        if (c.graph)
        {
            cudaGraphDestroy(c.graph);
            c.graph = nullptr;
        }
        cudaCheck(cudaGraphCreate(&c.graph, 0), "gs fused graph create");
        cudaCheck(cudaGraphConditionalHandleCreate(&c.handle, c.graph, 1, cudaGraphCondAssignDefault), "gs fused cond handle");
        cudaGraphNodeParams cp = {};
        cp.type = cudaGraphNodeTypeConditional;
        cp.conditional.handle = c.handle;
        cp.conditional.type = cudaGraphCondTypeWhile;
        cp.conditional.size = 1;
        cudaGraphNode_t cnode;
        cudaCheck(cudaGraphAddNode(&cnode, c.graph, nullptr, nullptr, 0, &cp), "gs fused cond node");
        cudaGraph_t body = cp.conditional.phGraph_out[0];
        cudaCheck(cudaStreamBeginCaptureToGraph(cudaStreamPerThread, body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal), "gs fused capture begin");
        for (int sw = 0; sw < sweepsPer; ++sw) deviceSymGaussSeidelSweepExactFused(sA[0], ops, lv, symmetric, &o.lc, ccp);
        for (int k = 0; k < nComp; ++k)
        {
            if (deviceResidualAsAmul())
            {
                deviceAmul(sA[k], *comps[k].psi, o.Ax[k]);
                deviceCopy(o.r[k], o.gsB[k]);
                deviceAxpy(-1.0, o.Ax[k], o.r[k]);
            }
            else
            {
                deviceResidual(sA[k], *comps[k].psi, o.gsB[k], *rk[k]);
            }
            deviceSumMagInto(*rk[k], c.gRes.data() + k);
        }
        gsScaleInvNK<<<1, 32, 0, cudaStreamPerThread>>>(nComp, c.gRes.data(), c.gNormF.data());
        gsFusedCondK<<<1, 1, 0, cudaStreamPerThread>>>(c.handle, nComp, c.gRes.data(), tol, c.gInit.data(), relTol,
                                                       c.gIter.data(), maxIter, minIter, sweepsPer,
                                                       c.gActive.data(), c.gFinal.data());
        cudaGraph_t tmp;
        cudaCheck(cudaStreamEndCapture(cudaStreamPerThread, &tmp), "gs fused capture end");
        cudaCheck(cudaGraphInstantiate(&c.exec, c.graph, 0), "gs fused graph instantiate");
        c.nComp = nComp;
        for (int k = 0; k < nComp; ++k) c.psiKey[k] = comps[k].psi->data();
        c.owner = A0.owner; c.nC = nC; c.nF = nF; c.scratchEpoch = epoch; c.addressingId = A0.addressingId;
        c.tol = tol; c.relTol = relTol; c.maxIter = maxIter; c.minIter = minIter;
        c.sweepsPer = sweepsPer; c.symmetric = symmetric;
        c.ops = &o;
        c.body = body;
        c.held = gsOperandsNamed(o, nComp, symmetric);
    }
    cudaCheck(cudaGraphLaunch(c.exec, cudaStreamPerThread), "gs fused graph launch");
    scalar finH[GS_FUSED_MAX];
    int iterH[GS_FUSED_MAX];
    // read 2 of 2: every component's residual and sweep count in ONE wait -- the widest read in brae at
    // 2*GS_FUSED_MAX = 6 values, which is what sized DEVICE_READ_MAX_VALUES. Residuals first, then the
    // counts, the order the two copies had.
    DeviceReadValue repV[2*GS_FUSED_MAX];
    for (int k = 0; k < nComp; ++k)
    {
        repV[k] = {c.gFinal.data() + k, finH + k, false};
        repV[nComp + k] = {c.gIter.data() + k, iterH + k, true};
    }
    deviceReadValues(repV, 2*nComp);
    for (int k = 0; k < nComp; ++k)
        if (activeH[k]) perf[k] = {initH[k], finH[k], iterH[k]};
    gsOperandsPark(o);
}
#endif // CUDART_VERSION >= 13000

// ---------------------------------------------------------------------------------------------------
// THE HOST SMOOTHER (item 68). OpenFOAM's sweep is a recurrence; on the device it is level-scheduled and
// pays a dependent-load latency plus a barrier per level (~1.5 us on the composed flat plate's 929
// levels after items 60a/60b), while one CPU core walks the same cells in the same order at ~3 ns each.
// Measured by tests/gs_ladder (best of three): a symmetric sweep of the 209,825-cell flat plate is
// 2.98 ms on the device and 1.22 ms on the host; of T3A 0.88 against 0.33. And the host transcription's
// psi is the device walk's TO THE BIT (gs_ladder HOST-VS-DEVICE: 0 of 209,825 cells differ after ten
// sweeps) -- same terms, same order, both contracted to a fused multiply-add. So the sweeps run here,
// one thread per component, and EVERYTHING THAT DECIDES stays on the device: after each batch of
// sweeps the field is uploaded and the residual is the same amul/copy/axpy/sumMag the graph path runs,
// the stop test is gsSetCondK's on the same doubles, and the report is the same numbers. Byte-identical
// to the device loop (tests/gs_host_smoother_identity); BRAE_GS_HOST_SMOOTHER=1 selects it, and by default
// a matrix with a coupled pair or on a narrow mesh takes it (WHICH SWEEP RUNS, below, says why).
namespace
{
struct HostGSTopo
{
    int nC = 0, nF = 0;
    unsigned long long addressingId = 0;                  // DeviceLduView::addressingId it was read from
    std::vector<label> ownStart, nei;
};
const HostGSTopo& hostGsTopoFor(const DeviceLduView& A)
{
    static auto& cache = *new std::map<const void*, HostGSTopo>();
    cacheStat("host-gs-topo", cache.size());
    auto it = cache.find(A.owner);
    // pointer + sizes are not the addressing's identity (a recycled pool block, see gsLevelsFor): the id is
    if (it != cache.end()
     && (it->second.nC != A.nCells || it->second.nF != A.nInternalFaces
      || it->second.addressingId != A.addressingId))
    {
        cache.erase(it);
        it = cache.end();
    }
    if (it == cache.end())
    {
        HostGSTopo t;
        t.nC = A.nCells;
        t.nF = A.nInternalFaces;
        t.addressingId = A.addressingId;
        t.ownStart.resize((std::size_t)t.nC + 1);
        t.nei.resize((std::size_t)t.nF);
        cudaCheck(cudaMemcpy(t.ownStart.data(), A.ownerStart, ((std::size_t)t.nC + 1)*sizeof(label), cudaMemcpyDeviceToHost), "gs host ownerStart");
        cudaCheck(cudaMemcpy(t.nei.data(),      A.nei,       (std::size_t)t.nF*sizeof(label),        cudaMemcpyDeviceToHost), "gs host nei");
        it = cache.emplace(A.owner, std::move(t)).first;
    }
    return it->second;
}
struct HostGSCache
{
    int nC = 0, nF = 0;
    scalar* upper = nullptr;                              // pinned, nF
    scalar* lower = nullptr;
    scalar* diag[GS_FUSED_MAX] = {};                      // pinned, nC each
    scalar* b[GS_FUSED_MAX] = {};
    scalar* psi[GS_FUSED_MAX] = {};
    std::vector<scalar> bPrime[GS_FUSED_MAX];
    DeviceBuffer<scalar> Ax[GS_FUSED_MAX], r[GS_FUSED_MAX];
    DeviceBuffer<scalar> gRes, gNf;                       // sum|r| per component; the normFactors (device)
    scalar* hRes = nullptr;                               // pinned, GS_FUSED_MAX
    // the COUPLED INTERFACE, brought down with the matrix. Its coefficients change with every
    // assembly, so they come down per call like diag and b; the addressing comes with them because it
    // is a handful of faces and keying it would be one more cache to get wrong.
    std::vector<label>  cycOwn, cycNbr, amiOwn, amiOff, amiNbr;
    std::vector<scalar> cycCoeff[GS_FUSED_MAX], amiW, amiIfc[GS_FUSED_MAX];
    std::vector<scalar> cycJump[GS_FUSED_MAX];
    std::vector<scalar> amiJump[GS_FUSED_MAX];
};
__global__ void hostGsNormK(int n, const scalar* __restrict__ sum, const scalar* __restrict__ nf, scalar* __restrict__ out)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) out[i] = sum[i] / nf[i];
}
void pinnedResize(scalar*& p, std::size_t n)
{
    if (p) cudaFreeHost(p);
    p = nullptr;
    if (n) cudaCheck(cudaMallocHost(reinterpret_cast<void**>(&p), n*sizeof(scalar)), "gs host pinned");
}
// symGaussSeidelSmoother.C:143-198 / GaussSeidelSmoother.C:143-172, verbatim: bPrime = source, the
// ascending walk gathering the upper side and distributing the lower, the descending walk re-reading
// the bPrime the ascending one left. tests/gs_ladder LEG 1 holds this to OpenFOAM's residual ladder.
// ONE COUPLED INTERFACE, as the sweep sees it. OpenFOAM's Gauss-Seidel does not sweep the interface:
// every sweep starts `bPrime = source` and then calls updateMatrixInterfaces with the CURRENT psi
// (GaussSeidelSmoother.C:117-143), which moves the interface's contribution to the right-hand side --
// "the parallel boundary is treated as an effective jacobi interface in the boundary". Splitting
// A = A_internal + A_interface, the sweep solves A_internal*psi = b - A_interface*psi_old, and
// deviceAmul defines A_interface for this tree as Apsi[own] += coeff*psi[nbr] (device_ldu.cuh:28-33).
struct HostGSInterface
{
    int nCyc = 0;
    const label*  cycOwn = nullptr;
    const label*  cycNbr = nullptr;
    const scalar* cycCoeff = nullptr;
    const scalar* cycJump = nullptr;      // already signed; the sweep's operand IS the solution field
    int nAmi = 0;
    const label*  amiOwn = nullptr;
    const label*  amiOff = nullptr;
    const label*  amiNbr = nullptr;
    const scalar* amiW = nullptr;
    const scalar* amiIfc = nullptr;
    const scalar* amiJump = nullptr;      // already signed, per source face (DeviceLduView::amiJump); the operand is psi
};

void hostSweep(
    const HostGSTopo& t,
    const scalar* __restrict__ upper,
    const scalar* __restrict__ lower,
    const scalar* __restrict__ diag,
    const scalar* __restrict__ b,
    scalar* __restrict__ psi,
    scalar* __restrict__ bPrime,
    bool symmetric,
    const HostGSInterface* ifc = nullptr)
{
    const label nC = t.nC;
    const label* __restrict__ ownStart = t.ownStart.data();
    const label* __restrict__ nei      = t.nei.data();
    std::memcpy(bPrime, b, (std::size_t)nC*sizeof(scalar));
    // ...and the interface, on the field as it stands at the TOP of this sweep
    if (ifc)
    {
        for (int j = 0; j < ifc->nCyc; ++j)
        {
            // the sweep runs on psi itself, which is the one operand a jump cyclic subtracts its jump
            // from (jumpCyclicFvPatchField.C:169-177)
            const scalar pnf = ifc->cycJump ? (psi[ifc->cycNbr[j]] - ifc->cycJump[j])
                                            : psi[ifc->cycNbr[j]];
            bPrime[ifc->cycOwn[j]] -= ifc->cycCoeff[j]*pnf;
        }
        for (int i = 0; i < ifc->nAmi; ++i)
        {
            scalar acc = 0;
            for (label k = ifc->amiOff[i]; k < ifc->amiOff[i + 1]; ++k)
            {
                acc += ifc->amiW[k]*psi[ifc->amiNbr[k]];
            }
            // ...and a jump cyclicAMI's jump, subtracted from the interpolated value on psi itself
            // (jumpCyclicAMIFvPatchFields.C:63-86)
            if (ifc->amiJump)
            {
                acc -= ifc->amiJump[i];
            }
            bPrime[ifc->amiOwn[i]] -= ifc->amiIfc[i]*acc;
        }
    }
    for (label c = 0; c < nC; ++c)
    {
        scalar psii = bPrime[c];
        for (label f = ownStart[c]; f < ownStart[c + 1]; ++f) psii -= upper[f]*psi[nei[f]];
        psii /= diag[c];
        for (label f = ownStart[c]; f < ownStart[c + 1]; ++f) bPrime[nei[f]] -= lower[f]*psii;
        psi[c] = psii;
    }
    if (!symmetric) return;
    for (label c = nC - 1; c >= 0; --c)
    {
        scalar psii = bPrime[c];
        for (label f = ownStart[c]; f < ownStart[c + 1]; ++f) psii -= upper[f]*psi[nei[f]];
        psii /= diag[c];
        psi[c] = psii;
    }
}
// BRAE_SOLVE_TRACE=<file>: a diagnostic, off by default. Every host-smoother solve writes each component's initial
// residual and then its residual after each nSweeps block, at full precision ("trace <component> init <r>",
// "trace <component> <sweeps> <r>") -- the residual history OpenFOAM's log does not print, for a comparison with an
// instrumented copy of OpenFOAM's smoothSolver. It changes no arithmetic.
static std::FILE* hostSolveTraceFile()
{
    static std::FILE* f = []() -> std::FILE*
    {
        const char* p = std::getenv("BRAE_SOLVE_TRACE");
        return (p && *p) ? std::fopen(p, "w") : nullptr;
    }();
    return f;
}
// BRAE_GS_REPORT=<file>: a diagnostic, off by default. Every Gauss-Seidel solve, whichever path ran it (the host
// smoother, either graph, the host loop), writes one line per component at full precision -- its initial and final
// residual and its sweep count, OpenFOAM's report -- so two runs on different paths compare solve for solve where a
// driver prints no solve line (pimpleFoam). It changes no arithmetic.
static void gsReport(
    int nComp,
    const DeviceSolverPerf* perf)
{
    static std::FILE* f = []() -> std::FILE*
    {
        const char* p = std::getenv("BRAE_GS_REPORT");
        return (p && *p) ? std::fopen(p, "w") : nullptr;
    }();
    if (!f) return;
    for (int k = 0; k < nComp; ++k)
    {
        std::fprintf(f,
                     "gs %d/%d init %.17g final %.17g sweeps %d\n",
                     k,
                     nComp,
                     (double)perf[k].initialResidual,
                     (double)perf[k].finalResidual,
                     perf[k].nIterations);
    }
}
void hostSymGaussSeidelFused(
    int nComp,
    const GSFusedComponent* comps,
    scalar tol,
    scalar relTol,
    int maxIter,
    int minIter,
    int sweepsPer,
    bool symmetric,
    DeviceSolverPerf* perf)
{
    const DeviceLduView& A0 = *comps[0].A;
    const HostGSTopo& topo = hostGsTopoFor(A0);
    // BRAE_PHASE_TIME=1: this solve's wall time, its download and its sweeps, one line per call
    static const bool phaseTime = std::getenv("BRAE_PHASE_TIME") != nullptr;
    using PhaseClock = std::chrono::steady_clock;
    PhaseClock::time_point tCall, tDown;
    double sweepMs = 0.0;
    int nPasses = 0;
    if (phaseTime)
    {
        cudaDeviceSynchronize();
        tCall = PhaseClock::now();
    }
    // ONE SCRATCH, not a cache keyed on the field. Everything below is working storage for THIS call --
    // the matrix and field copied down, the sweep's bPrime, the residual vectors -- and nothing survives
    // it, so there is nothing to key. Keyed on psi.data() (which is what the GRAPH caches must do,
    // because a graph bakes pointers) it leaked: the legacy driver hands this a psi whose address moves
    // between iterations, so every iteration added an entry holding ~27 MB of PINNED host memory that is
    // never freed -- 29 MB/iteration measured on the composed flat plate, 6.2 GB by iteration 200, and
    // the tutorial gate's run reached 54 GB before it was stopped. Pinned memory makes it worse than an
    // ordinary leak: it is page-locked and comes out of the machine, not the process's swap.
    // NOT thread_local: the sweep below runs in worker threads, and a thread_local is never captured by
    // a lambda -- each thread performs its own TLS lookup, finds an uninitialised object and dereferences
    // it. That segfaulted on the first solve. One leaked instance, as the file's other caches are.
    static auto& c = *new HostGSCache();
    const int nC = A0.nCells, nF = A0.nInternalFaces;
    if (c.nC != nC || c.nF != nF)
    {
        pinnedResize(c.upper, nF);
        pinnedResize(c.lower, nF);
        for (int k = 0; k < GS_FUSED_MAX; ++k)
        {
            pinnedResize(c.diag[k], nC);
            pinnedResize(c.b[k], nC);
            pinnedResize(c.psi[k], nC);
            c.bPrime[k].resize((std::size_t)nC);
        }
        pinnedResize(c.hRes, GS_FUSED_MAX);
        c.gRes.resize(2*GS_FUSED_MAX);                   // [0,3): sum|r|; [3,6): sum|r|/nf, what the host reads
        c.gNf.resize(GS_FUSED_MAX);
        c.nC = nC;
        c.nF = nF;
    }
    // the normFactors, on the device: from the caller's device scalar, or uploaded from its host value
    for (int k = 0; k < nComp; ++k)
    {
        if (comps[k].dNormFactor)
            cudaMemcpyAsync(c.gNf.data() + k, comps[k].dNormFactor, sizeof(scalar), cudaMemcpyDeviceToDevice, cudaStreamPerThread);
        else
            cudaMemcpyAsync(c.gNf.data() + k, &comps[k].normFactor, sizeof(scalar), cudaMemcpyHostToDevice, cudaStreamPerThread);
    }
    // the folded system and the field, down (one sync); the initial residuals on the device meanwhile
    cudaMemcpyAsync(c.upper, A0.upper, (std::size_t)nF*sizeof(scalar), cudaMemcpyDeviceToHost, cudaStreamPerThread);
    cudaMemcpyAsync(c.lower, A0.lower, (std::size_t)nF*sizeof(scalar), cudaMemcpyDeviceToHost, cudaStreamPerThread);
    // ...and the interface, whose contribution every sweep moves to the right-hand side
    const int nCyc = A0.nCyc, nAmi = A0.nAmi;
    if (nCyc > 0)
    {
        c.cycOwn.resize((std::size_t)nCyc);
        c.cycNbr.resize((std::size_t)nCyc);
        cudaMemcpyAsync(c.cycOwn.data(), A0.cycOwn, (std::size_t)nCyc*sizeof(label), cudaMemcpyDeviceToHost, cudaStreamPerThread);
        cudaMemcpyAsync(c.cycNbr.data(), A0.cycNbr, (std::size_t)nCyc*sizeof(label), cudaMemcpyDeviceToHost, cudaStreamPerThread);
        for (int k = 0; k < nComp; ++k)
        {
            c.cycCoeff[k].resize((std::size_t)nCyc);
            cudaMemcpyAsync(c.cycCoeff[k].data(), comps[k].A->cycCoeff, (std::size_t)nCyc*sizeof(scalar),
                            cudaMemcpyDeviceToHost, cudaStreamPerThread);
            c.cycJump[k].clear();
            if (comps[k].A->cycJump)
            {
                c.cycJump[k].resize((std::size_t)nCyc);
                cudaMemcpyAsync(c.cycJump[k].data(), comps[k].A->cycJump, (std::size_t)nCyc*sizeof(scalar),
                                cudaMemcpyDeviceToHost, cudaStreamPerThread);
            }
        }
    }
    if (nAmi > 0)
    {
        c.amiOwn.resize((std::size_t)nAmi);
        c.amiOff.resize((std::size_t)nAmi + 1);
        cudaMemcpyAsync(c.amiOwn.data(), A0.amiOwn, (std::size_t)nAmi*sizeof(label), cudaMemcpyDeviceToHost, cudaStreamPerThread);
        cudaMemcpyAsync(c.amiOff.data(), A0.amiOff, ((std::size_t)nAmi + 1)*sizeof(label), cudaMemcpyDeviceToHost, cudaStreamPerThread);
        cudaStreamSynchronize(cudaStreamPerThread);       // amiOff sizes the stencil below
        const std::size_t nW = (std::size_t)c.amiOff[nAmi];
        c.amiNbr.resize(nW);
        c.amiW.resize(nW);
        cudaMemcpyAsync(c.amiNbr.data(), A0.amiNbr, nW*sizeof(label), cudaMemcpyDeviceToHost, cudaStreamPerThread);
        cudaMemcpyAsync(c.amiW.data(), A0.amiW, nW*sizeof(scalar), cudaMemcpyDeviceToHost, cudaStreamPerThread);
        for (int k = 0; k < nComp; ++k)
        {
            c.amiIfc[k].resize((std::size_t)nAmi);
            cudaMemcpyAsync(c.amiIfc[k].data(), comps[k].A->amiIfc, (std::size_t)nAmi*sizeof(scalar),
                            cudaMemcpyDeviceToHost, cudaStreamPerThread);
            c.amiJump[k].clear();
            if (comps[k].A->amiJump)
            {
                c.amiJump[k].resize((std::size_t)nAmi);
                cudaMemcpyAsync(c.amiJump[k].data(), comps[k].A->amiJump, (std::size_t)nAmi*sizeof(scalar),
                                cudaMemcpyDeviceToHost, cudaStreamPerThread);
            }
        }
    }
    scalar nf[GS_FUSED_MAX], init[GS_FUSED_MAX], fin[GS_FUSED_MAX];
    int iter[GS_FUSED_MAX], active[GS_FUSED_MAX], startedActive[GS_FUSED_MAX];
    for (int k = 0; k < nComp; ++k)
    {
        const DeviceLduView& Ak = *comps[k].A;
        cudaMemcpyAsync(c.diag[k], Ak.diag,               (std::size_t)nC*sizeof(scalar), cudaMemcpyDeviceToHost, cudaStreamPerThread);
        cudaMemcpyAsync(c.b[k],    comps[k].b->data(),    (std::size_t)nC*sizeof(scalar), cudaMemcpyDeviceToHost, cudaStreamPerThread);
        cudaMemcpyAsync(c.psi[k],  comps[k].psi->data(),  (std::size_t)nC*sizeof(scalar), cudaMemcpyDeviceToHost, cudaStreamPerThread);
        c.Ax[k].resize(nC);
        c.r[k].resize(nC);
        // onField: the operand IS the solution field, as in every sweep below (hostSweep subtracts a jump cyclic's
        // jump), so the residual takes the jump too: smoothSolver's Amul and residual run on psi itself, the one
        // operand jumpCyclicFvPatchFields.C:63-81 applies the jump to (smoothSolver.C:131-137, :186-194). Only a view
        // that carries cycJump sees the difference
        deviceAmul(Ak, *comps[k].psi, c.Ax[k], /*onField=*/true);
        deviceCopy(c.r[k], *comps[k].b);
        deviceAxpy(-1.0, c.Ax[k], c.r[k]);
        deviceSumMagInto(c.r[k], c.gRes.data() + k);
        nf[k] = comps[k].normFactor;
    }
    hostGsNormK<<<1, 32, 0, cudaStreamPerThread>>>(nComp, c.gRes.data(), c.gNf.data(), c.gRes.data() + GS_FUSED_MAX);
    cudaMemcpyAsync(c.hRes, c.gRes.data() + GS_FUSED_MAX, (std::size_t)nComp*sizeof(scalar), cudaMemcpyDeviceToHost, cudaStreamPerThread);
    // STILL A BLOCKING SYNC, deliberately, and the only read in this file that is. This sync does not
    // only deliver the residuals: it is also what makes the bulk D2H downloads above (upper, lower, and
    // each component's diag, b and psi) visible to the CPU sweeps below. A mailbox wait would tell us
    // only that a kernel enqueued behind those copies has finished; CUDA documents host visibility of a
    // D2H copy at a synchronisation, not at a later kernel's completion, so spinning here would rest the
    // CPU's view of the whole matrix on an ordering guarantee that is not written down. It is one sync
    // per solve; the per-sweep read inside the loop below, which is the one that pays, is the mailbox.
    cudaStreamSynchronize(cudaStreamPerThread);
    if (phaseTime) tDown = PhaseClock::now();
    int nActive = 0;
    for (int k = 0; k < nComp; ++k)
    {
        init[k] = c.hRes[k];                         // sum|r|/nf, divided on the device (the same division)
        fin[k]  = init[k];
        iter[k] = 0;
        active[k] = (init[k] < tol && minIter <= 0) ? 0 : 1;
        startedActive[k] = active[k];
        nActive += active[k];
        perf[k] = {init[k], init[k], 0};
    }
    std::FILE* const trace = hostSolveTraceFile();
    if (trace)
        for (int k = 0; k < nComp; ++k) std::fprintf(trace, "trace %d init %.17g\n", k, init[k]);
    // ONE ACTIVE COMPONENT SWEEPS ON THE CALLING THREAD. A thread made for the sweep is a new task, and the
    // scheduler starts it on whichever core is free. MEASURED 2026-10-06 on interFoam's angledDuct (28,000
    // cells, 720 sweeps): 653 of them ran on the 2.8 GHz cores while the caller sat on a 4.0 GHz one, and the
    // caller came back from join() on a 2.8 GHz core 446 times of 720. A symmetric sweep there: 0.55 ms on
    // its own thread, 0.27 on the caller's; at 2,268 cells 0.091 against 0.018, the thread's creation. The
    // step: angledDuct 28.3 -> 20.4 ms, waterChannel 15.2 -> 12.5, damBreak 6.4 -> 6.1, every solver line
    // the same bytes (181, 146 and 121 lines). Several active components keep a thread each, as before:
    // their sweeps run side by side and that was not measured again. BRAE_GS_SWEEP_THREAD=1 gives the one
    // its own thread back, for the comparison.
    static const bool sweepOwnThread = std::getenv("BRAE_GS_SWEEP_THREAD") != nullptr;
    // BRAE_CONTROL_HOST_GS_PAIR_DROPPED=1 is a gate's CONTROL, deliberately wrong: the sweep leaves a coupled pair
    // out, as the device walk does, while the residual and the stop still see it
    // (tests/interfoam_write/identity/gs_coupled_host_default.sh)
    static const bool pairDropped = std::getenv("BRAE_CONTROL_HOST_GS_PAIR_DROPPED") != nullptr;
    while (nActive > 0)
    {
        // the sweeps: pure CPU, nothing here touches the device
        std::vector<std::thread> pool;
        const PhaseClock::time_point tSweep = phaseTime ? PhaseClock::now() : PhaseClock::time_point();
        const scalar* up = c.upper;
        const scalar* lo = c.lower;
        for (int k = 0; k < nComp; ++k)
        {
            if (!active[k]) continue;
            const scalar* dg = c.diag[k];
            const scalar* bb = c.b[k];
            scalar* ps = c.psi[k];
            scalar* bp = c.bPrime[k].data();
            HostGSInterface ifc;
            ifc.nCyc = nCyc;
            ifc.cycOwn = c.cycOwn.data();
            ifc.cycNbr = c.cycNbr.data();
            ifc.cycCoeff = c.cycCoeff[k].data();
            ifc.cycJump = c.cycJump[k].empty() ? nullptr : c.cycJump[k].data();
            ifc.nAmi = nAmi;
            ifc.amiOwn = c.amiOwn.data();
            ifc.amiOff = c.amiOff.data();
            ifc.amiNbr = c.amiNbr.data();
            ifc.amiW = c.amiW.data();
            ifc.amiIfc = c.amiIfc[k].data();
            ifc.amiJump = c.amiJump[k].empty() ? nullptr : c.amiJump[k].data();
            const bool haveIfc = (nCyc > 0 || nAmi > 0) && !pairDropped;
            const auto sweeps = [=, &topo]()
            {
                for (int sw = 0; sw < sweepsPer; ++sw)
                {
                    hostSweep(topo, up, lo, dg, bb, ps, bp, symmetric, haveIfc ? &ifc : nullptr);
                }
            };
            if (nActive == 1 && !sweepOwnThread)
            {
                sweeps();
            }
            else
            {
                pool.emplace_back(sweeps);
            }
        }
        for (auto& th : pool) th.join();
        if (phaseTime)
        {
            sweepMs += std::chrono::duration<double, std::milli>(PhaseClock::now() - tSweep).count();
            ++nPasses;
        }
        // the residual, exactly as the graph evaluates it, on the uploaded field (onField: the solution field, with a
        // jump cyclic's jump, as the initial residual above)
        for (int k = 0; k < nComp; ++k)
        {
            if (!active[k]) continue;
            cudaMemcpyAsync(comps[k].psi->data(), c.psi[k], (std::size_t)nC*sizeof(scalar), cudaMemcpyHostToDevice, cudaStreamPerThread);
            if (deviceResidualAsAmul())
            {
                deviceAmul(*comps[k].A, *comps[k].psi, c.Ax[k], /*onField=*/true);
                deviceCopy(c.r[k], *comps[k].b);
                deviceAxpy(-1.0, c.Ax[k], c.r[k]);
            }
            else
            {
                deviceResidual(*comps[k].A, *comps[k].psi, *comps[k].b, c.r[k], /*onField=*/true);
            }
            deviceSumMagInto(c.r[k], c.gRes.data() + k);
        }
        hostGsNormK<<<1, 32, 0, cudaStreamPerThread>>>(nComp, c.gRes.data(), c.gNf.data(), c.gRes.data() + GS_FUSED_MAX);
        // The per-sweep read, and the one this loop pays for: nComp residuals in one publish and one wait
        // where the copy plus the sync drained the queue every pass. Nothing on the stream writes gRes
        // between the norm kernel above and this read, so it is the same snapshot the copy took, and the
        // only host memory it depends on is what the publish itself writes -- the H2D psi uploads above
        // are the device READING host memory, which stream order has already completed.
        DeviceReadValue resV[GS_FUSED_MAX];
        for (int k = 0; k < nComp; ++k)
        {
            resV[k] = {c.gRes.data() + GS_FUSED_MAX + k, c.hRes + k, false};
        }
        deviceReadValues(resV, nComp);
        // gsSetCondK / gsFusedCondK, on the host, on the same doubles
        for (int k = 0; k < nComp; ++k)
        {
            if (!active[k]) continue;
            const int it = (iter[k] += sweepsPer);
            const scalar r = c.hRes[k];
            fin[k] = r;
            if (trace) std::fprintf(trace, "trace %d %d %.17g\n", k, it, r);
            const bool converged = (r < tol) || (r < relTol * init[k]);
            const bool stop = (converged || (it >= maxIter)) && (it >= minIter);
            if (stop)
            {
                active[k] = 0;
                --nActive;
            }
        }
    }
    for (int k = 0; k < nComp; ++k)
        if (startedActive[k]) perf[k] = {init[k], fin[k], iter[k]};
    if (phaseTime)
    {
        cudaDeviceSynchronize();
        const PhaseClock::time_point t = PhaseClock::now();
        std::printf("  gs host solve: %d comp, %d cells, total %.1f ms, download+init %.1f ms, %d passes of sweeps %.1f ms\n",
                    nComp,
                    nC,
                    std::chrono::duration<double, std::milli>(t - tCall).count(),
                    std::chrono::duration<double, std::milli>(tDown - tCall).count(),
                    nPasses,
                    sweepMs);
    }
}
// WHICH SWEEP RUNS, by a rule on the matrix's shape (the user's decision of 2026-12-18: the GPU walk by default
// only where numerical identity, runtime and memory measurements justify it, and a deterministic fallback where it
// offers no benefit). BRAE_GS_HOST_SMOOTHER unset:
//  - a matrix with a coupled pair takes the host smoother above, which carries the pair as OpenFOAM does (below);
//  - any other takes the level-scheduled device loop when its mesh averages at least GS_DEVICE_MIN_CELLS_PER_LEVEL
//    cells a level -- nCells over the levels of its schedule (gsLevelShape: the levels and the widest level
//    buildDeviceGaussSeidelLevels makes) -- or GS_DEVICE_MIN_CELLS_PER_LEVEL_LAUNCHED when its widest level is too
//    wide for one block and the walk launches level by level; the host smoother below that.
// BRAE_GS_HOST_SMOOTHER=1 sends every matrix to the host smoother, =0 every matrix to the device loop.
// The levels are a function of the addressing alone, so the same mesh always takes the same path, on any GPU.
// WHY CELLS A LEVEL. The device walk pays per LEVEL, a dependent step each (a barrier of the single block, or a
// launch), whatever the level's width; the host sweep pays per cell. Their ratio is the cells a level, and the cell
// count does not decide: pitzDaily refined to 195,600 cells is 1.67x SLOWER on the device at 54 cells a level and
// 1.32x faster at 226. Measured per step on one GH200 against the host smoother on its Grace CPU, each mesh both
// ways twice, U, k and epsilon (or the case's GaussSeidel fields) on smoothSolver (Arrhenius 6918562, 6919195,
// 6906907; pp = pimpleFoam pitzDaily refined sx by sy, tj = pimpleFoam TJunction refined by x y z):
//   mesh                cells  levels  widest  cells/level  device/host
//   rhoCentral sod       1000    1000       1          1.0  5.3   (wall time)
//   movingCone           1900     114      35         16.7  1.08
//   damBreak             2268      95      46         23.9  1.13
//   TJunction            3875     113      50         34.3  1.52
//   pp 1x1              12225     261      57         46.8  1.16
//   pp 16x1            195600    3597      57         54.4  1.67
//   pp 12x2            293400    2735     114        107.3  1.12
//   pp 1x4              48900     432     223        113.2  1.00
//   pp 2x3              73350     580     171        126.5  0.95
//   tj 2x4x2            62000     465      80        133.3  1.04
//   tj 2x2x2            31000     228     200        136.0  1.12
//   pp 3x3             110025     785     171        140.2  0.91
//   pp 1x8              97800     660     223        148.2  0.81
//   tj 2x3x2            46500     283     250        164.3  1.04
//   tj 4x2x2            62000     338     400        183.4  0.96
//   pp 2x8             195600     865     446        226.1  0.76
//   tj 3x3x3           104625     343     450        305.0  0.79
//   pitzDaily 1M       990225    2357     513        420.1  0.60
//   TJunction 248k     248000     458     800        541.5  0.61
//   TJunction 3.9M    3875000    1148    5000       3375.4  0.19  (per-level launches)
//   TJunction 19M    19037875    1953   14450       9748.0  0.10  (per-level launches)
// Between about 110 and 180 cells a level the two are within 12 % of each other, 2-D pitzDaily crossing near 115
// and 3-D TJunction near 175. 138 sits between tj 2x2x2 (136.0, the device 12 % slower) and pp 3x3 (140.2, 9 %
// faster): of the 36 meshes timed per step, none under it would have been more than 5.6 % faster on the device
// (pp 2x3), none over it is more than 4.0 % slower there (tj 2x3x2), the smallest worst case of any threshold.
// The walk launched level by level costs more a level: forced on meshes the single block walks
// (BRAE_GS_PER_LEVEL=1), device/host was 1.57 at 140 cells a level, 1.39 at 187, 1.14 at 305, 0.97 at 420 and
// 0.80 at 541, so that walk takes the device from 400.
// Every written field and every solve's residuals and sweep count byte-identical between the two paths.
//
// WHY THE TWO GIVE THE SAME DOUBLES on a matrix with no coupled pair (nCyc == nAmi == 0):
//  ORDER. symGaussSeidelSmoother.C:147-172 walks celli ascending: psii = bPrime[celli], less upper[f]*psi[u[f]]
//   over the cell's own faces (its UPPER neighbours, not yet visited: old), divided by diag, then
//   bPrime[u[f]] -= lower[f]*psii hands the new value up; :176-198 walks descending from that bPrime, the upper
//   neighbours now new. GaussSeidelSmoother.C:147-172 is the ascending walk alone. hostSweep is that text. The
//   device walk levels the same recurrences: buildDeviceGaussSeidelLevels (device_sym_gauss_seidel.cu:415-434)
//   makes owner[f] a dependency of nei[f] going up and nei[f] one of owner[f] coming down, and schedule
//   (:350-370) puts a cell one level past its deepest dependency. With owner < neighbour on every internal
//   face, OpenFOAM's upper-triangular order (primitiveMeshCheck.C:922-1065; buildDeviceMesh keeps OpenFOAM's
//   internal faces, device_mesh.cuh:256-263), going up every LOWER neighbour of a cell sits in an earlier
//   level (it is the cell's dependency) and every UPPER one in a later level (the cell is its dependency);
//   coming down the reverse. Two cells of one level share no face. So every read sees what the sequential
//   walk sees: lower new and upper old going up; upper new coming down, lower still at its ascending value.
//  OPERATIONS. bPrime[c] at its visit is source[c] less lower[f]*psi[owner[f]] over the faces whose neighbour
//   is c, in increasing face index (the owner walk meets them so). The device subtracts the same terms in
//   losort order -- a stable counting sort by neighbour, ascending face index (device_mesh.cuh:283-297) --
//   then the cell's own face run as :157-160 does, then divides (gsCellUpdate :20-37; gsCellUpdateLv
//   :145-158 reads the same terms in the same order through buildEntries :317-346). Coming down it rebuilds
//   bPrime[c] from the same operands. Every subtraction is one fused multiply-add on both sides (nvcc
//   --fmad=true; GCC contracts C++ at -O3 on aarch64: fmsub/fnmsub in hostSweep's object code), the division
//   IEEE on both.
//  STOP. Both take the initial residual as amul/copy/axpy/sumMag on the device divided there by the
//   normFactor (hostGsNormK; gsScaleInvK, gsScaleInvNK), count sweeps by nSweeps, evaluate deviceResidual
//   after each block and stop on (r < tol || r < relTol*init || n >= maxIter) && n >= minIter
//   (smoothSolver.C:159-208): the host loop above, gsSetCondK and gsFusedCondK, on the same doubles.
// A COUPLED matrix is not that. OpenFOAM moves the pair's term to the right-hand side at the top of every
// sweep (symGaussSeidelSmoother.C:116-141, GaussSeidelSmoother.C:116-141), and hostSweep does it the same way.
// The graphed walk carries no pair; the host-driven device loop in deviceSymGaussSeidel carries it as the
// difference of two products, which is other arithmetic, launched sweep by sweep. On a 91,200-cell cyclicAMI
// pipe (U, k and epsilon on GaussSeidel, 200 iterations, Arrhenius 6898835) that loop took 9.69 s to the host
// smoother's 5.47 s, and its written fields were not the host smoother's. So a cyclic or cyclicAMI matrix keeps
// the host smoother unless BRAE_GS_HOST_SMOOTHER=0 asks for the device loop by name
// (tests/interfoam_write/identity/gs_coupled_host_default.sh).
constexpr double GS_DEVICE_MIN_CELLS_PER_LEVEL = 138.0;
constexpr double GS_DEVICE_MIN_CELLS_PER_LEVEL_LAUNCHED = 400.0;

// BRAE_GS_HOST_SMOOTHER, read once: -1 unset, 0 for "0" (the device loop for every matrix), 1 otherwise
// (the host smoother for every matrix).
int hostSmootherSetting()
{
    static const int s = []()
    {
        const char* e = std::getenv("BRAE_GS_HOST_SMOOTHER");
        if (e == nullptr) return -1;
        return (std::string(e) == "0") ? 0 : 1;
    }();
    return s;
}
bool viewCoupled(const DeviceLduView& A)
{
    return A.nCyc > 0 || A.nAmi > 0;
}

// A mesh's cells and levels, for the rule: counted once per addressing on the host from its owner and
// neighbour (one download each, as gsLevelsFor's first use pays), with nothing built or kept on the device.
// Keyed and invalidated as gsLevelsFor is: the pool recycles an owner pointer, the addressing id names the
// content.
struct GSShape
{
    int nCells = 0;
    int nInternalFaces = 0;
    unsigned long long addressingId = 0;
    int levels = 0;
    int widest = 0;
    double cellsPerLevel() const { return (levels > 0) ? static_cast<double>(nCells) / levels : 0.0; }
    // the walk the mesh's own schedule takes (gsSingleBlockWalk without the BRAE_GS_PER_LEVEL test arm)
    bool singleBlock() const { return widest <= gsSingleBlockMaxWidth(); }
    double threshold() const
    {
        return singleBlock() ? GS_DEVICE_MIN_CELLS_PER_LEVEL : GS_DEVICE_MIN_CELLS_PER_LEVEL_LAUNCHED;
    }
};
const GSShape& gsShapeFor(
    const DeviceLduView& A)
{
    static auto& cache = *new std::map<const label*, GSShape>();          // leaked, as the caches above
    cacheStat("gs-shape", cache.size());
    auto it = cache.find(A.owner);
    if (it != cache.end()
     && (it->second.nCells != A.nCells || it->second.nInternalFaces != A.nInternalFaces
      || it->second.addressingId != A.addressingId))
    {
        cache.erase(it);
        it = cache.end();
    }
    if (it == cache.end())
    {
        const int nF = A.nInternalFaces;
        std::vector<label> ownerH((std::size_t)nF), neiH((std::size_t)nF);
        cudaCheck(cudaMemcpy(ownerH.data(), A.owner, (std::size_t)nF*sizeof(label), cudaMemcpyDeviceToHost), "gs shape owner");
        cudaCheck(cudaMemcpy(neiH.data(), A.nei, (std::size_t)nF*sizeof(label), cudaMemcpyDeviceToHost), "gs shape neighbour");
        GSShape s;
        s.nCells = A.nCells;
        s.nInternalFaces = nF;
        s.addressingId = A.addressingId;
        const GSLevelShape ls = gsLevelShape(ownerH, neiH, A.nCells);
        s.levels = ls.levels;
        s.widest = ls.widest;
        it = cache.emplace(A.owner, s).first;
    }
    return it->second;
}

// Why a matrix takes the path it takes; the announce says it.
enum class GSWhy
{
    switchHost,         // BRAE_GS_HOST_SMOOTHER=1
    switchDevice,       // BRAE_GS_HOST_SMOOTHER=0
    coupled,            // unset: a coupled pair, which the host smoother carries as OpenFOAM does
    narrow,             // unset: under the threshold of its walk, in cells a level
    wide                // unset: at or over it
};
GSWhy gsWhyFor(
    const DeviceLduView& A,
    bool coupled)
{
    const int s = hostSmootherSetting();
    if (s == 1) return GSWhy::switchHost;
    if (s == 0) return GSWhy::switchDevice;
    if (coupled) return GSWhy::coupled;
    const GSShape& shape = gsShapeFor(A);
    return (shape.cellsPerLevel() >= shape.threshold()) ? GSWhy::wide : GSWhy::narrow;
}
bool gsWhyHost(
    GSWhy w)
{
    return w == GSWhy::switchHost || w == GSWhy::coupled || w == GSWhy::narrow;
}
bool hostSmootherFor(
    const DeviceLduView& A,
    bool coupled)
{
    return gsWhyHost(gsWhyFor(A, coupled));
}

// Once per field (its solution buffer; a vector's components solved together by their first), the path it
// takes and why, with the numbers the rule read. On the device path the schedule the walk runs is the one the
// rule counted: a different level count would be a defect in one of the two, and stops the run.
void announceGsPath(
    const void* field,
    const DeviceLduView& A,
    int nComp,
    GSWhy why,
    bool symmetric)
{
    static auto& seen = *new std::map<const void*, int>();
    if (seen.count(field)) return;
    const int ordinal = static_cast<int>(seen.size()) + 1;
    seen[field] = ordinal;
    const bool counted = (why == GSWhy::narrow || why == GSWhy::wide);
    char shape[200] = "";
    if (counted)
    {
        const GSShape& s = gsShapeFor(A);
        std::snprintf(shape, sizeof shape, "%d levels, widest %d, %.1f cells a level: %s the %.0f from which the %s walk is faster",
                      s.levels, s.widest, s.cellsPerLevel(), (why == GSWhy::wide) ? "at or over" : "under",
                      s.threshold(), s.singleBlock() ? "single-block" : "per-level-launch");
    }
    if (gsWhyHost(why))
    {
        const char* reason = "";
        if (why == GSWhy::switchHost)
            reason = "selected by BRAE_GS_HOST_SMOOTHER";
        else if (why == GSWhy::coupled)
            reason = "for a coupled pair, carried as OpenFOAM's sweep carries it; BRAE_GS_HOST_SMOOTHER=0 sweeps it on the GPU";
        else
            reason = "BRAE_GS_HOST_SMOOTHER=0 sweeps it on the GPU";
        std::printf("  smoothSolver: host smoother for field %d (%d component(s), %d cells%s%s): OpenFOAM's sweep on the CPU, "
                    "%d thread(s), residual, stop and report on the device; %s\n",
                    ordinal, nComp, A.nCells, counted ? ", " : "", shape, nComp, reason);
        return;
    }
    // what the solve reads next: asked for less, a symmetric solve's set was built twice, each time making both walks'
    // schedules on the host (5.3 s of a 20M-cell pimpleFoam's start-up)
    GSLevelParts least;
    least.backward = symmetric || !gsLeanLevels();
    const DeviceGaussSeidelLevels& lv = gsLevelsFor(A, least);
    if (counted && (lv.levels() != gsShapeFor(A).levels || lv.maxLevelWidth != gsShapeFor(A).widest))
        throw std::logic_error("deviceSymGaussSeidel: the path rule counted " + std::to_string(gsShapeFor(A).levels)
                               + " levels, widest " + std::to_string(gsShapeFor(A).widest) + ", and the device schedule holds "
                               + std::to_string(lv.levels()) + ", widest " + std::to_string(lv.maxLevelWidth));
    const char* reason = (why == GSWhy::wide) ? "BRAE_GS_HOST_SMOOTHER=1 sweeps it on the host"
                       : viewCoupled(A) ? "selected by BRAE_GS_HOST_SMOOTHER=0; the coupled pair on the right-hand side at "
                                          "the top of every sweep, sweep by sweep (the graph does not carry it)"
                                        : "selected by BRAE_GS_HOST_SMOOTHER=0";
    std::printf("  smoothSolver: device loop for field %d (%d component(s), %d cells%s%s): %s gather (%d levels, widest %d: %s); %s\n",
                ordinal, nComp, A.nCells, counted ? ", " : "", shape,
                gsLevelGatherEnabled(lv) ? "level-ordered" : "index", lv.levels(), lv.maxLevelWidth,
                gsSingleBlockWalk(lv) ? "single-block" : "per-level launches", reason);
}
}   // namespace

// For a gate that has to PROVE which sweep ran: the mode is fixed at first use from
// BRAE_GS_HOST_SMOOTHER, so a test that sets the variable and then asks gets the truth, where one that
// only sets it is trusting that nothing solved first.
bool deviceGaussSeidelUsesHostSmoother(
    const DeviceLduView& A)
{
    return hostSmootherFor(A, viewCoupled(A));
}
bool deviceGaussSeidelCoupledUsesHostSmoother()
{
    return hostSmootherSetting() != 0;
}

void deviceSymGaussSeidelFused(
    int nComp,
    const GSFusedComponent* comps,
    scalar tol,
    scalar relTol,
    int maxIter,
    int minIter,
    int nSweeps,
    bool symmetric,
    DeviceSolverPerf* perf)
{
    // BRAE_GS_FUSED=0 restores the per-component walks (the identity gate's other arm). The scalar
    // path's own opt-ins and its host loop are honoured by falling back to it.
    static const bool fusedOff = []()
    {
        const char* e = std::getenv("BRAE_GS_FUSED");
        return e && std::string(e) == "0";
    }();
    bool shared = nComp >= 2 && nComp <= GS_FUSED_MAX && !fusedOff;
    for (int k = 1; k < nComp && shared; ++k)
        shared = comps[k].A->upper == comps[0].A->upper && comps[k].A->lower == comps[0].A->lower
              && comps[k].A->owner == comps[0].A->owner && comps[k].A->nCells == comps[0].A->nCells;
    static const bool optIn = std::getenv("BRAE_TURB_FP32") != nullptr || std::getenv("BRAE_TURB_JACOBI") != nullptr;
    static const bool hostLoopArm = std::getenv("BRAE_GS_HOST_LOOP") != nullptr;
    bool coupled = false;
    for (int k = 0; k < nComp; ++k) coupled = coupled || viewCoupled(*comps[k].A);
    if (shared && !optIn && !hostLoopArm)
    {
        // the components share the addressing (`shared`), so the first one's shape is the matrix's
        const GSWhy why = gsWhyFor(*comps[0].A, coupled);
        announceGsPath(comps[0].psi->data(), *comps[0].A, nComp, why, symmetric);
        if (gsWhyHost(why))
        {
            hostSymGaussSeidelFused(nComp, comps, tol, relTol, maxIter, minIter, (nSweeps > 1) ? nSweeps : 1, symmetric, perf);
            gsReport(nComp, perf);
            return;
        }
    }
#ifdef BRAE_HAS_GS_DEVICE
    // the graphed fused loop does not carry a coupled pair: the per-component loop below does
    if (shared && !optIn && !hostLoopArm && !coupled)
    {
        static bool announced = false;
        if (!announced)
        {
            announced = true;
            // which walk the mesh takes (device_sym_gauss_seidel.cu: one block when no level outgrows it)
            const DeviceGaussSeidelLevels& lv = gsLevelsFor(*comps[0].A, gsSolveParts(symmetric));
            std::printf("  symGaussSeidel: fused walk (%d components per level, %d levels, widest %d: %s, %s gather); BRAE_GS_FUSED=0 restores one walk per component\n",
                        nComp, lv.levels(), lv.maxLevelWidth, gsSingleBlockWalk(lv) ? "single-block" : "per-level launches",
                        gsLevelGatherEnabled(lv) ? "level-ordered" : "index");
        }
        deviceSymGaussSeidelGraphFused(nComp, comps, tol, relTol, maxIter, minIter, (nSweeps > 1) ? nSweeps : 1, symmetric, perf);
        gsReport(nComp, perf);
        return;
    }
#endif
    for (int k = 0; k < nComp; ++k)
    {
        if (comps[k].dNormFactor)
            deviceSymGaussSeidel(*comps[k].A, *comps[k].b, *comps[k].psi, comps[k].dNormFactor, tol, relTol, maxIter,
                                 &perf[k], minIter, nSweeps, symmetric);
        else
            deviceSymGaussSeidel(*comps[k].A, *comps[k].b, *comps[k].psi, comps[k].normFactor, tol, relTol, maxIter,
                                 &perf[k], minIter, nSweeps, symmetric);
    }
}

// symGaussSeidel scalar solver. Each cell is updated psi[c] = (b[c] - sum_{j!=c} A[c][j]*psi[j]) / diag[c] (the
// gsColorT gather), forward then reverse, and the outer loop IS smoothSolver::solve (initial residual + normFactor,
// then {smooth; recompute r; finalRes = sumMag(r)/normFactor} until finalRes<tol || finalRes<relTol*initRes ||
// maxIter). What is NOT OpenFOAM's is the ORDER: symGaussSeidelSmoother.C walks cells in strict index order
// (:147 forward, :176 reverse) while this walks them in COLOUR order. That is the same algorithm under a
// permutation -- verified, a sequential transcription visiting cells in the colour permutation reproduces this
// sweep to 0.0 -- but Gauss-Seidel is order-dependent, so the ITERATE after n sweeps is not OpenFOAM's, and at
// the loose relTol a SIMPLE step asks for the two solvers stop in different places.
//
// The gap is not small. On validation/T3A (26820 cells; brae's greedy colouring gives 3 colours of
// 13390/13390/40, so the first colour is 49.93% of the mesh updated entirely from old values -- a Jacobi step)
// OpenFOAM cut Ux's residual 1.6186e-05 -> 6.940e-07 in ONE sweep against this solver's SEVEN to 1.278e-06,
// both stopping on the case's own relTol 0.1.
//
// The exact alternative is level scheduling -- device_dilu.cu already builds the identical DAG -- but T3A's
// schedule is 465 levels deep with a median of 74 cells per level, i.e. 930 kernel launches per sweep against
// the 6 here, so it is not run. One symGS sweep = gsSweep(forward) + gsSweep(reverse); the colouring depends
// only on the graph (owner/nei) and is built once per mesh and cached.
static scalar deviceSymGaussSeidelF32(
    const DeviceLduView&,
    const DeviceBuffer<scalar>&,
    DeviceBuffer<scalar>&,
    scalar,
    scalar,
    scalar,
    int);   // FP32 turbulence GS (defined below)
scalar deviceSymGaussSeidel(
    const DeviceLduView& A,
    const DeviceBuffer<scalar>& b,
    DeviceBuffer<scalar>& psi,
    scalar normFactor,
    scalar tol,
    scalar relTol,
    int maxIter,
    DeviceSolverPerf* perf,
    int minIter,
    int nSweeps,
    bool symmetric)
{
    // minIter (fvSolution solvers/<field>/minIter) is OF's floor on the sweep count: smoothSolver.C
    // enters the loop when minIter > 0 even if the initial residual already passes, and keeps sweeping
    // until nIterations >= minIter. The three opt-in fast paths below bake the stop test without it, so
    // a floor takes the host loop, which honours it exactly.
    const bool floored = minIter > 0;
    // nSweeps (fvSolution solvers/<field>/nSweeps, smoothSolver.C:78, default 1) is how many smoothing
    // sweeps run between residual EVALUATIONS: smoothSolver.C:186 smooths nSweeps_ times per pass of the
    // do-while and :205 then advances nIterations by nSweeps_, so the stop test is consulted only on a
    // multiple of it and the solve OVERSHOOTS its relTol by whatever the extra sweeps buy. Measured on
    // validation/simpleBoxIO (U smoothSolver/symGaussSeidel, tolerance 1e-10, relTol 0.1), first Ux
    // solve: OpenFOAM leaves at 9.04154904498e-04 with nSweeps 1 and at 1.40100300931e-06 with
    // nSweeps 2 -- 645x lower under the same relTol. brae read the entry nowhere, so validation/airFoil2D,
    // whose own fvSolution says `nSweeps 2` on U and nuTilda, ran one sweep per evaluation and reported
    // ODD counts where OpenFOAM's were even in all 600 of its solves.
    //
    // The three opt-in fast paths below bake a PER-SWEEP stop test, so a case asking for more than one
    // sweep takes the host loop.
    const int  sweepsPer = (nSweeps > 1) ? nSweeps : 1;
    const bool batched   = sweepsPer > 1;
    // a coupled pair (cyclic, cyclicAMI): the FP32 and Jacobi opt-ins and the graphed loop do not carry it, the host
    // smoother and the loop at the end do (gsInterfaceRhs)
    const bool coupled = A.nCyc > 0 || A.nAmi > 0;
    // BRAE_TURB_FP32: solve in FP32 (half the bytes on the BW-bound sweeps; loose turbulence tol >> FP32 eps).
    static const bool turbF32 = std::getenv("BRAE_TURB_FP32") != nullptr;
    if (turbF32 && !floored && !batched && symmetric && !coupled)
    {
        scalar r = deviceSymGaussSeidelF32(A, b, psi, normFactor, tol, relTol, maxIter);
        if (perf) *perf = {r, r, 1};
        return r;
    }   // opt-in path: report init only
    // BRAE_TURB_JACOBI: weighted-Jacobi solve (fully parallel, no colour sync). Experiment only -- Jacobi needs ~2x
    // the sweeps -> ~2x the bandwidth on this BW-bound path, so it is slower than the graphed GS. Same stop test as GS.
    static const bool turbJac = std::getenv("BRAE_TURB_JACOBI") != nullptr;
    if (turbJac && !floored && !batched && symmetric && !coupled)
    {
        DeviceBuffer<scalar> Ax, r;
        deviceAmul(A, psi, Ax);
        deviceCopy(r, b);
        deviceAxpy(-1.0, Ax, r);
        const scalar initRes = deviceSumMag(r) / normFactor;
        if (initRes >= tol)
        {
            int iter = 0;
            scalar finalRes = initRes;
            for (; iter < maxIter; ++iter)
            {
                deviceAmul(A, psi, Ax);                                                // Ax = A psi
                smoothT<scalar><<<nBlocks(A.nCells),TPB>>>(A.nCells, b.data(), Ax.data(), A.diag, psi.data());   // psi += w*(b-Ax)/diag
                deviceAmul(A, psi, Ax);
                deviceCopy(r, b);
                deviceAxpy(-1.0, Ax, r);
                finalRes = deviceSumMag(r) / normFactor;
                if (finalRes < tol || finalRes < relTol*initRes) break;
            }
            if (std::getenv("BRAE_GS_DEBUG")) std::printf("    JAC init=%.4e final=%.4e iters=%d\n", initRes, finalRes, iter+1);
        }
        if (perf) *perf = {initRes, initRes, 1};   // opt-in path: report init only
        return initRes;
    }
    // THE DEFAULT: the whole smoothSolver loop on the device (deviceSymGaussSeidelGraph above), which
    // syncs twice per solve where the host loop below syncs once per sweep. Same sweeps, same residual,
    // same stop -- tests/gs_device_loop_identity holds the two paths' logs byte-identical over 50 T3A
    // iterations. BRAE_GS_HOST_LOOP=1 forces the host loop (identity checks and measurement); a toolkit
    // without conditional graph nodes (CUDA < 13) takes it unconditionally.
    static const bool hostLoopArm = std::getenv("BRAE_GS_HOST_LOOP") != nullptr;   // the device graph's identity arm keeps its loop
    if (!hostLoopArm)
    {
        const GSWhy why = gsWhyFor(A, viewCoupled(A));
        announceGsPath(psi.data(), A, 1, why, symmetric);
        if (gsWhyHost(why))
        {
            GSFusedComponent one;
            one.A = &A; one.b = &b; one.psi = &psi; one.normFactor = normFactor;
            DeviceSolverPerf p;
            hostSymGaussSeidelFused(1, &one, tol, relTol, maxIter, minIter, sweepsPer, symmetric, &p);
            if (perf) *perf = p;
            gsReport(1, &p);
            return p.initialResidual;
        }
    }
#ifdef BRAE_HAS_GS_DEVICE
    static const bool hostLoop = std::getenv("BRAE_GS_HOST_LOOP") != nullptr;
    if (!hostLoop && !coupled)
    {
        DeviceSolverPerf p;
        static thread_local auto& dNf = *new DeviceBuffer<scalar>(1);
        cudaMemcpyAsync(dNf.data(), &normFactor, sizeof(scalar), cudaMemcpyHostToDevice, cudaStreamPerThread);
        deviceSymGaussSeidelGraph(A, b, psi, dNf.data(), tol, relTol, maxIter, minIter, sweepsPer, symmetric, p);
        if (perf) *perf = p;
        gsReport(1, &p);
        return p.initialResidual;
    }
#endif
    const GSLevelParts parts = gsSolveParts(symmetric);
    const DeviceGaussSeidelLevels& lv = gsLevelsFor(A, parts);
    // this solve's operands in walk order (item 60b), once here rather than once per sweep
    GSLevelCoefs lc;
    GSLevelCells cc;
    gsLevelCoefsRefresh(A, lv, lc, parts.backward);
    gsLevelCellsRefresh(A, b, lv, cc, parts.backward);
    DeviceBuffer<scalar> Ax, r;
    deviceAmul(A, psi, Ax);
    deviceCopy(r, b);
    deviceAxpy(-1.0, Ax, r);   // r = b - A*psi
    const scalar initRes = deviceSumMag(r) / normFactor;
    if (initRes < tol && !floored)
    {
        if (std::getenv("BRAE_GS_DEBUG")) std::printf("    GS init=%.4e (skip)\n", initRes);
        const DeviceSolverPerf skip = {initRes, initRes, 0};
        gsReport(1, &skip);
        if (perf) *perf = skip;
        return initRes;
    }
    // OpenFOAM counts SWEEPS, not residual evaluations -- `solverPerf.nIterations() += nSweeps_`
    // (smoothSolver.C:205) -- so every count it reports is a multiple of nSweeps, and maxIter bounds
    // that same accumulator rather than the number of evaluations.
    // smoothSolver.C's do-while: one block of sweeps before the first test, then on while
    // (n < maxIter && !converged) || n < minIter -- minIter outranks maxIter.
    int sweeps = 0;
    scalar finalRes = initRes;
    // the pair's own terms off the operator the sweep walks: its off-diagonal goes to the right-hand side
    DeviceLduView Ainternal = A;
    Ainternal.nCyc = 0;
    Ainternal.nAmi = 0;
    DeviceBuffer<scalar> bPrime;
    DeviceBuffer<scalar> Aint;
    for (;;)
    {
        // OpenFOAM's own sweep, level-scheduled: forward then reverse in strict cell-index order.
        // This used to be two multicolour half-sweeps, which is a DIFFERENT smoother wearing the same
        // name -- see device_sym_gauss_seidel.cuh, and tests/gs_ladder for the 1.36x-to-6.88x it cost.
        for (int s = 0; s < sweepsPer; ++s)
        {
            if (!coupled)
            {
                deviceSymGaussSeidelSweepExact(A, b, psi, lv, symmetric, &lc, &cc);
                continue;
            }
            // A COUPLED PAIR, as OpenFOAM's sweep carries it: at the top of every sweep bPrime = source and the
            // interface's contribution on psi as it stands is moved into it, the pair "treated as an effective jacobi
            // interface" (symGaussSeidelSmoother.C:116-132; GaussSeidelSmoother.C:117-143), and the walk solves the
            // internal faces against bPrime. A_interface is the full product less the internal one, on the field
            // itself (a jump pair subtracts its jump there, as hostSweep does). brae took Jacobi-BiCGStab on such a
            // mesh where the case named this smoother (rotatingFanInRoom: omega 7% off OpenFOAM's after one step in the
            // cells along AMI2, Arrhenius 6895528) -- the user's decision of 2026-12-18.
            deviceAmul(A, psi, Ax, /*onField*/true);
            deviceAmul(Ainternal, psi, Aint);
            deviceCopy(bPrime, b);
            deviceAxpy(-1.0, Ax, bPrime);
            deviceAxpy(1.0, Aint, bPrime);
            gsLevelCellsRefresh(Ainternal, bPrime, lv, cc, parts.backward);
            deviceSymGaussSeidelSweepExact(Ainternal, bPrime, psi, lv, symmetric, &lc, &cc);
        }
        sweeps += sweepsPer;
        if (deviceResidualAsAmul())
        {
            deviceAmul(A, psi, Ax);
            deviceCopy(r, b);
            deviceAxpy(-1.0, Ax, r);
        }
        else
        {
            deviceResidual(A, psi, b, r);
        }
        finalRes = deviceSumMag(r) / normFactor;
        const bool converged = finalRes < tol || finalRes < relTol*initRes;
        if ((converged || sweeps >= maxIter) && sweeps >= minIter) break;
    }
    if (std::getenv("BRAE_GS_DEBUG")) std::printf("    GS init=%.4e final=%.4e sweeps=%d (relTol=%.2g nSweeps=%d)\n", initRes, finalRes, sweeps, relTol, sweepsPer);
    const DeviceSolverPerf done = {initRes, finalRes, sweeps};
    gsReport(1, &done);
    if (perf) *perf = done;   // default path: full OF-style init/final/nIter
    return initRes;
}

// Turbulence FP32 Gauss-Seidel (BRAE_TURB_FP32). The k/eps/omega transport is solved to a loose tolerance, far above
// FP32 machine-epsilon, so running the GS in FP32 (half the matrix+vector bytes on the BW-bound sweeps) preserves the
// converged field. Matrix + b + field are cast to FP32 once per solve; FP32 multicolor GS sweeps; the residual norm
// is taken in FP64 for a clean convergence check; the field is cast back to FP64. The sweep is gsColorT<float>, the
// same templated smoother as the FP64 path (see gsSweep).
static void gsSweepF(
    const LduF& A,
    const float* b,
    const GridColoring& gc,
    float* x,
    bool forward)
{
    for (int ci = 0; ci < gc.nColors; ++ci)
    {
        const int col = forward ? ci : (gc.nColors-1-ci);
        const int lo = gc.startH[col], hi = gc.startH[col+1];
        const int nc = hi - lo;
        if (nc <= 0) continue;
        gsColorT<float><<<nBlocks(nc),TPB>>>(lo, hi, gc.cells.data(), b, A.diag, A.ownerStart, A.nei, A.upper,
                                       A.losortStart, A.losort, A.owner, A.lower, x);
    }
}
struct GSFP32Cache
{
    DeviceBuffer<float> dF, uF, lF, bF, xF, AxF, rF;
    DeviceBuffer<scalar> rD;
};
static scalar deviceSymGaussSeidelF32(
    const DeviceLduView& A,
    const DeviceBuffer<scalar>& b,
    DeviceBuffer<scalar>& psi,
    scalar normFactor,
    scalar tol,
    scalar relTol,
    int maxIter)
{
    const GridColoring& gc = gsColoringFor(A);
    static auto& cache = *new std::map<const void*, GSFP32Cache>();
    GSFP32Cache& c = cache[psi.data()];
    cacheStat("gs-fp32", cache.size());
    const int nC = A.nCells, nF = A.nInternalFaces;
    c.dF.resize(nC);
    c.uF.resize(nF);
    c.lF.resize(nF);
    c.bF.resize(nC);
    c.xF.resize(nC);
    c.AxF.resize(nC);
    c.rF.resize(nC);
    c.rD.resize(nC);
    cast_<scalar,float><<<nBlocks(nC),TPB>>>(nC, A.diag, c.dF.data());
    if (nF > 0)
    {
        cast_<scalar,float><<<nBlocks(nF),TPB>>>(nF, A.upper, c.uF.data());
        cast_<scalar,float><<<nBlocks(nF),TPB>>>(nF, A.lower, c.lF.data());
    }
    cast_<scalar,float><<<nBlocks(nC),TPB>>>(nC, b.data(),   c.bF.data());
    cast_<scalar,float><<<nBlocks(nC),TPB>>>(nC, psi.data(), c.xF.data());
    const LduF sA{ c.dF.data(), c.uF.data(), c.lF.data(), A.nei, A.owner, A.ownerStart, A.losort, A.losortStart, nC, nF };
    auto residNorm = [&]() -> scalar       // r = b - A x (FP32), |r|_1 in FP64
    {
        amulF(sA, c.xF.data(), c.AxF.data());
        residualT<float><<<nBlocks(nC),TPB>>>(nC, c.bF.data(), c.AxF.data(), c.rF.data());
        cast_<float,scalar><<<nBlocks(nC),TPB>>>(nC, c.rF.data(), c.rD.data());
        return deviceSumMag(c.rD) / normFactor;
    };
    const scalar initRes = residNorm();
    if (initRes >= tol)
    {
        int iter = 0;
        scalar finalRes = initRes;
        for (; iter < maxIter; ++iter)
        {
            gsSweepF(sA, c.bF.data(), gc, c.xF.data(), true);
            gsSweepF(sA, c.bF.data(), gc, c.xF.data(), false);
            finalRes = residNorm();
            if (finalRes < tol || finalRes < relTol*initRes) break;
        }
        if (std::getenv("BRAE_GS_DEBUG")) std::printf("    GS[fp32] init=%.4e final=%.4e iters=%d\n", initRes, finalRes, iter+1);
    }
    cast_<float,scalar><<<nBlocks(nC),TPB>>>(nC, c.xF.data(), psi.data());         // FP32 field -> FP64
    return initRes;
}


scalar deviceSymGaussSeidel(
    const DeviceLduView& A,
    const DeviceBuffer<scalar>& b,
    DeviceBuffer<scalar>& psi,
    const scalar* dNormFactor,
    scalar tol,
    scalar relTol,
    int maxIter,
    DeviceSolverPerf* perf,
    int minIter,
    int nSweeps,
    bool symmetric)
{
    announceNormFactorMode();
    if (normFactorOnHost())
        return deviceSymGaussSeidel(A, b, psi, deviceReadScalar(dNormFactor), tol, relTol, maxIter, perf, minIter, nSweeps, symmetric);
    const int  sweepsPer = (nSweeps > 1) ? nSweeps : 1;
    static const bool optIn = std::getenv("BRAE_TURB_FP32") != nullptr || std::getenv("BRAE_TURB_JACOBI") != nullptr;
    static const bool hostLoopArm = std::getenv("BRAE_GS_HOST_LOOP") != nullptr;
    if (!optIn && !hostLoopArm)
    {
        const GSWhy why = gsWhyFor(A, viewCoupled(A));
        announceGsPath(psi.data(), A, 1, why, symmetric);
        if (gsWhyHost(why))
        {
            GSFusedComponent one;
            one.A = &A; one.b = &b; one.psi = &psi; one.dNormFactor = dNormFactor;
            DeviceSolverPerf p;
            hostSymGaussSeidelFused(1, &one, tol, relTol, maxIter, minIter, sweepsPer, symmetric, &p);
            if (perf) *perf = p;
            gsReport(1, &p);
            return p.initialResidual;
        }
    }
#ifdef BRAE_HAS_GS_DEVICE
    // the graphed loop does not carry a coupled pair; the loop the call below ends in does
    if (!optIn && !hostLoopArm && A.nCyc == 0 && A.nAmi == 0)
    {
        DeviceSolverPerf p;
        deviceSymGaussSeidelGraph(A, b, psi, dNormFactor, tol, relTol, maxIter, minIter, sweepsPer, symmetric, p);
        if (perf) *perf = p;
        gsReport(1, &p);
        return p.initialResidual;
    }
#endif
    // the host loop and the opt-in paths need the number on the host: one read, on those paths only
    return deviceSymGaussSeidel(A, b, psi, deviceReadScalar(dNormFactor), tol, relTol, maxIter, perf, minIter, nSweeps, symmetric);
}

} // namespace brae
