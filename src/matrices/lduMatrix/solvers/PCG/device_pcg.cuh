#pragma once
// cf GPU offload (G2): device-resident Jacobi-preconditioned CG. Composes the G1 SpMV (deviceAmul) with
// the G0 BLAS-1 kernels; the whole Krylov loop runs on the GPU, only the scalar reductions (wArA, wApA,
// residual) return to the host each iteration. Same CG recurrence as cf's CPU pcg, with a Jacobi (diagonal)
// preconditioner in place of DIC (DIC's sweeps are sequential, a later phase). normFactor is the OF
// normalisation, passed from the host. Solves to the same converged solution as the CPU solver.
#include "cf_types.cuh"
#include "device_ldu.cuh"
#include "device_dilu.cuh"   // optional DILU preconditioner (nullptr -> Jacobi, the historical behaviour)
#include "device_buffer.cuh"
#include <cuda_runtime.h>
#include <functional>
#include <vector>

namespace brae {

struct DeviceSolverPerf { scalar initialResidual = 0, finalResidual = 0; int nIterations = 0; };

// Cached conditional-graph of the distributed momentum BiCGStab WHILE-body (BRAE_PARALLEL_GRAPH>=3). One cache
// per U-component, owned by the solver (Uk_[k]'s address is the stable key). The momentum matrix is REBUILT with
// fresh buffers every SIMPLE step (unlike the stable pressure matrix), so the graph body references PERSISTENT
// copies here (diagP/upperP/lowerP/ifaceP) that the caller memcpy-refreshes each step -> the graph is captured
// ONCE and replayed, no per-step re-instantiation. Holds the graph-referenced Krylov vectors + control scalars.
struct BiCGGraphCache {
    cudaGraphExec_t exec = nullptr; cudaGraph_t graph = nullptr;
    cudaGraphConditionalHandle handle{}; const void* key = nullptr;
    DeviceBuffer<scalar> rA, rA0, pA, yA, AyA, sA, zA, tA, Ax;      // persistent Krylov vectors
    DeviceBuffer<scalar> diagP, upperP, lowerP;                     // persistent matrix copies (refreshed per step)
    std::vector<DeviceBuffer<scalar>> ifaceP;                       // persistent interface-coeff copies
    DeviceBuffer<scalar> sNormF, sInit, sRes; DeviceBuffer<int> sIter;   // control scalars
    ~BiCGGraphCache();
};

// OpenFOAM's lduMatrix::solver::normFactor: sum(|A*psi - sumA*avg(psi)| + |b - sumA*avg(psi)|) + small,
// where sumA = rowSum(A) = A*ones. Pass this as the solver's normFactor so the reported initial residual
// (and the tolerance test) match OF's residualControl convention. ones is a cached unit vector (length nCells).
scalar deviceNormFactor(const DeviceLduView& A, const DeviceBuffer<scalar>& psi,
                        const DeviceBuffer<scalar>& b, const DeviceBuffer<scalar>& ones);
// THE NORMFACTOR STAYS ON THE DEVICE (item 66). Every solver divides by it on the device already (the graph
// loops upload it and scale there), so reading it to the host was a queue drain per solve for a number the
// host never used -- 15 of the ~36 drains per T3A iteration. This writes it into `dNf` (one scalar) and the
// pointer-taking solver entries below consume it in place. Same kernels, same operations: the value and every
// quotient are bit-identical to the host-read path, which BRAE_NORMFACTOR_HOST=1 restores for the gate.
void deviceNormFactorInto(const DeviceLduView& A, const DeviceBuffer<scalar>& psi,
                          const DeviceBuffer<scalar>& b, const DeviceBuffer<scalar>& ones,
                          DeviceBuffer<scalar>& dNf);
bool normFactorOnHost();                    // BRAE_NORMFACTOR_HOST=1: the pointer entries read it and take the scalar path
void announceNormFactorMode();              // once per process, from every pointer-taking solver entry


// `precon` non-null replaces the Jacobi step with diluApply, which the caller must have brought up to
// date with diluUpdate for THIS matrix. Prefer deviceDICPCG below, which does both.
// `apply` replaces the preconditioner step outright -- w = M^-1 r for a preconditioner this file knows
// nothing about. It exists for the GAMG one (device_gamg_solver.cu), which is nVcycles V-cycles from
// zero and needs the hierarchy; everything around it is the same recurrence, which is the point of
// passing a function rather than writing a second PCG. `precon` is ignored when it is set.
using DevicePreconApply = std::function<void(DeviceBuffer<scalar>& w, const DeviceBuffer<scalar>& r)>;

DeviceSolverPerf deviceJacobiPCG(const DeviceLduView& A, const DeviceBuffer<scalar>& b,
                                 DeviceBuffer<scalar>& psi, scalar normFactor,
                                 scalar tol, scalar relTol, int maxIter, int minIter = 0,
                                 const DeviceDilu* precon = nullptr,
                                 const DevicePreconApply* apply = nullptr);

// `solver PCG; preconditioner DIC;` -- OpenFOAM's own pair, and what every interFoam tutorial names for
// p_rgh. THE HEADER OF THIS FILE USED TO CALL DIC "a later phase" because its sweeps are sequential; the
// level-scheduled DILU in device_dilu.cuh already solved that, exactly, and DIC IS that DILU on a
// symmetric matrix. DICPreconditioner.C and DILUPreconditioner.C are the same two functions with
// `lower` replaced by `upper`: the same face order, the same multiplication order, the same divisions.
// tests/test_device_dic.cu holds the device sweep BIT-IDENTICAL to a transcription of DIC's loops.
//
// WHY IT IS NOT A TUNING KNOB. At a loose relTol the iterate depends on which preconditioner left it
// there. interFoam's p_rgh runs at relTol 0.05 on all but the last corrector, and with the device on
// its own solver it sat 9.2e-04 of |U| from OpenFOAM on capillaryRise at the case's tolerances while
// agreeing to 3.5e-08 with every solve tightened -- the whole gap was where the solve stopped.
//
// DIC READS ONLY `upper`, as OpenFOAM's does: a symmetric lduMatrix has no lower at all
// (lduMatrix::lower() returns upper). The view handed to the sweep and to Amul therefore aliases
// lower to upper, so a caller's stale or differently-rounded `lower` buffer cannot enter the solve.
// `dic` carries the level schedule (mesh-only, build once with buildDeviceDilu) and is updated here.
DeviceSolverPerf deviceDICPCG(
    const DeviceLduView& A,
    const DeviceBuffer<scalar>& b,
    DeviceBuffer<scalar>& psi,
    scalar normFactor,
    scalar tol,
    scalar relTol,
    int maxIter,
    int minIter,
    DeviceDilu& dic);

// Jacobi-preconditioned BiCGStab for the NON-symmetric momentum matrix (upwind convection -> upper!=lower).
// Same recurrence as brae::pbicgstab; device-resident.
//
// `precon` selects the preconditioner: nullptr keeps Jacobi (w = r/diag), a DeviceDilu runs OpenFOAM's
// DILU. That is not a tuning knob -- both reach the requested relTol, but they leave the residual error
// in different modes, and on a boundary-layer mesh Jacobi leaves it in the wall-normal direction where
// the PIMPLE outer loop amplifies it (see device_dilu.cuh).
// checkEvery: read the |s|/|r| convergence norms (the 2 of 4 D2H reads/iter that aren't breakdown guards) only every
// K iters -> batched convergence, like deviceAMGPCG's checkEvery. Breakdown guards (rA0rA, omega) stay per-iter for
// safety. K=1 = exact (bit-identical); K>1 overshoots convergence by < K iters. Default 1.
//
// `amg`: when non-null the preconditioner is one AMG V-cycle of that hierarchy, run with asymmetric = true --
// this solver exists for the asymmetric matrix, so an asymmetric-valid coarsest solve is the only correct one
// (device_amg.cuh's vcycleAt overload). `precon` and `amg` are mutually exclusive; passing both throws. This is
// OpenFOAM's `p { solver PBiCGStab; preconditioner GAMG; }`: GAMGPreconditioner registers itself in the
// ASYMMETRIC table as well as the symmetric one (GAMGPreconditioner.C:38-42). The hierarchy must be built
// (buildAMG) and current for this matrix (amgGalerkin), exactly as deviceAMGPCG requires.
//
// `polyDeg`: the TRUNCATED NEUMANN SERIES preconditioner, M^-1 = sum_{j<polyDeg} (I - D^-1 A)^j D^-1, in
// place of the plain Jacobi. polyDeg 1 IS plain Jacobi (the series' first term), so the default changes
// nothing. It costs polyDeg-1 sparse matrix-vector products per apply and NOTHING else -- no
// factorisation, no ordering, no dependency between cells -- which is why it exists: DILU is the
// preconditioner strong enough for the transported turbulence scalars and its apply is a sequential
// level walk, one kernel launch per dependency level (376 at 307k cells). The series converges iff
// rho(I - D^-1 A) < 1, i.e. iff the matrix is diagonally dominant, which the epsilon equation is
// strongly -- its Sp reaction term is exactly what guarantees it on the equation that needed it.
//
// Measured on the epsilon system brae solves at 112k (bench/rhoSimpleFoam/eps_precond_experiment.py,
// five consecutive outer iterations), the iterate where OpenFOAM's relTol 0.1 stops the solve:
//     Jacobi          min(epsilon) 73.9   -- and this is the collapse: it undershoots, and it compounds
//     red-black DILU              117.3   -- a two-colour reordering is too weak a factorisation
//     Neumann deg 10              180.5   -- 9 SpMV
//     DILU natural                182.6   -- 376 launches
// `precon`, `amg` and polyDeg > 1 are mutually exclusive preconditioners; the first one set wins in the
// order amg, precon, polynomial, Jacobi.
struct AMGData;   // fwd (device_amg.cuh); the hierarchy is passed by pointer so this header need not include it
DeviceSolverPerf deviceJacobiBiCGStab(const DeviceLduView& A, const DeviceBuffer<scalar>& b,
                                      DeviceBuffer<scalar>& psi, scalar normFactor,
                                      scalar tol, scalar relTol, int maxIter, int checkEvery = 1, int minIter = 0,
                                      const DeviceDilu* precon = nullptr, AMGData* amg = nullptr,
                                      int polyDeg = 1);
// THE NON-CONFORMING AMI FALLBACK's solve (the user's decision of 2026-12-18: the BiCGStab fallback validated on its TRUE
// final residual): Jacobi-BiCGStab, whose stopping test reads its recurrence residual, checked against the true one,
// sum|b - A psi| over the norm factor, recomputed from the matrix; while that misses the tolerance (and the relTol of the
// first leg's initial residual) and iterations remain of maxIter, the solve is restarted from the iterate it reached --
// a fresh shadow residual, which also restarts it past a breakdown. MEASURED where it was introduced (Arrhenius
// 6894616): on a rotor whose cells along the pair are 0.01 and 0.5 deep, interFoam's pcorr redos stopped on a recurrence
// below 1e-12 with the true residual up to 2.9e-12, the legacy driver's up to 1.0e-11, and one of its p solves broke
// down at 148 iterations at 1.5e-02. The perf returned carries the first leg's initial residual, the TRUE final residual
// and every leg's iterations; `legs` the number of legs.
DeviceSolverPerf deviceJacobiBiCGStabTrue(
    const DeviceLduView& A,
    const DeviceBuffer<scalar>& b,
    DeviceBuffer<scalar>& psi,
    scalar normFactor,
    scalar tol,
    scalar relTol,
    int maxIter,
    int checkEvery,
    int minIter,
    int* legs = nullptr);
// the same solve with the normFactor on the device (item 66)
DeviceSolverPerf deviceJacobiBiCGStab(const DeviceLduView& A, const DeviceBuffer<scalar>& b,
                                      DeviceBuffer<scalar>& psi, const scalar* dNormFactor,
                                      scalar tol, scalar relTol, int maxIter, int checkEvery = 1, int minIter = 0,
                                      const DeviceDilu* precon = nullptr, AMGData* amg = nullptr,
                                      int polyDeg = 1);


class DeviceHalo;   // forward (parallel/pstream/device_halo.cuh)

// Distributed (multi-GPU) counterparts of the two functions above: A*x via deviceParallelAmul (halo exchange +
// interface coupling), and every dot / sumMag becomes a GLOBAL reduction (tier-1: Pstream::allReduce on the
// host-side scalar). The Jacobi preconditioner stays LOCAL per rank (interfaces dropped), exactly as host
// parallelPCG. ifaceCoeffs[i] holds interface i's boundary coefficients, same order as `halo`'s interfaces.
scalar deviceParallelNormFactor(
    const DeviceLduView& A,
    DeviceHalo& halo,
    const std::vector<DeviceBuffer<scalar>>& ifaceCoeffs,
    const DeviceBuffer<scalar>& psi,
    const DeviceBuffer<scalar>& b,
    const DeviceBuffer<scalar>& ones,
    label globalNCells,
    const DistributedAMI* ami = nullptr);

DeviceSolverPerf deviceParallelJacobiPCG(
    const DeviceLduView& A,
    DeviceHalo& halo,
    const std::vector<DeviceBuffer<scalar>>& ifaceCoeffs,
    const DeviceBuffer<scalar>& b,
    DeviceBuffer<scalar>& psi,
    scalar normFactor,
    scalar tol,
    scalar relTol,
    int maxIter,
    const DistributedAMI* ami = nullptr);

// Distributed Jacobi-BiCGStab for the NON-symmetric momentum matrix (upwind convection -> upper != lower):
// the device counterpart of host parallelPBiCGStab, and the distributed twin of deviceJacobiBiCGStab. Same
// recurrence, with A*x via deviceParallelAmul and every dot / sumMag a GLOBAL reduction (tier-1).
DeviceSolverPerf deviceParallelJacobiBiCGStab(
    const DeviceLduView& A,
    DeviceHalo& halo,
    const std::vector<DeviceBuffer<scalar>>& ifaceCoeffs,
    const DeviceBuffer<scalar>& b,
    DeviceBuffer<scalar>& psi,
    scalar normFactor,
    scalar tol,
    scalar relTol,
    int maxIter,
    int checkEvery = 1,          // convergence-read cadence: read |r| to the host every K iters (1 = exact per-iter)
    BiCGGraphCache* gcache = nullptr,    // if BRAE_PARALLEL_GRAPH>=3 and non-null, use the whole-loop graph path
    const DistributedAMI* ami = nullptr);   // optional cyclicAMI: every matvec carries the AMI coupling (graph off)

// Whole-loop conditional-graph momentum BiCGStab (BRAE_PARALLEL_GRAPH=3): the entire steady-state BiCGStab WHILE
// body -- interface-coupled matvec + on-stream NVSHMEM reductions + the recurrence -- captured once into a
// cudaGraphCondTypeWhile graph and replayed on-device, removing the ~15 host kernel launches/Krylov-iter that the
// direct device-resident path still pays. Mirrors deviceParallelAMGPCGGraph. Requires CUDA >= 13 (WHILE nodes) and
// 1 PE/GPU (the on-stream reduce must be capturable); returns nIterations = -1 otherwise so the caller falls back.
DeviceSolverPerf deviceParallelJacobiBiCGStabGraph(
    const DeviceLduView& A,
    DeviceHalo& halo,
    const std::vector<DeviceBuffer<scalar>>& ifaceCoeffs,
    const DeviceBuffer<scalar>& b,
    DeviceBuffer<scalar>& psi,
    BiCGGraphCache& c,
    scalar normFactor,
    scalar tol,
    scalar relTol,
    int maxIter);

struct AMGData;   // fwd (device_amg.cuh); passed by ref so this header need not include the AMG hierarchy

// AMG-preconditioned distributed CG: identical recurrence to deviceParallelJacobiPCG (halo-coupled matvec +
// GLOBAL fused reductions), but the preconditioner z=M^-1 r is a per-rank LOCAL AMG V-cycle (amgVCycleApply)
// instead of point-Jacobi. This is the block-Jacobi/additive-Schwarz AMG preconditioner: it converges the
// pressure on stiff/graded meshes where point-Jacobi caps its iteration count and the SIMPLE loop diverges.
// `amg` must be built on A's LOCAL internal addressing (buildAMG) and current for this step (amgGalerkin).
DeviceSolverPerf deviceParallelAMGPCG(
    const DeviceLduView& A,
    DeviceHalo& halo,
    const std::vector<DeviceBuffer<scalar>>& ifaceCoeffs,
    const DeviceBuffer<scalar>& b,
    DeviceBuffer<scalar>& psi,
    AMGData& amg,
    scalar normFactor,
    scalar tol,
    scalar relTol,
    int maxIter);

} // namespace brae
