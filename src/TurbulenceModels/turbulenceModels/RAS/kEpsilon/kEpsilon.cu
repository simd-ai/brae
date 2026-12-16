// CUDA implementation of the compressible standard k-epsilon closure. See kEpsilon.cuh for the
// provenance, the contract and the refusal list.
//
// Transcribed from kEpsilon_cpp.cu IN THE ORDER THAT FILE PRODUCES ITS STAGES, which is the order
// kEpsilon.C produces them. Where a legacy kernel in src/cuda already computes a stage with the same
// arithmetic it is reused; where the legacy kernel groups the arithmetic differently, or encodes a
// substitution this module refuses, a new kernel is written and the reason is recorded above it.
#include "turbulence_transport.cuh"   // assembleScalarTransport: shared by every transported scalar
#include "kEpsilon.cuh"
#include "limitedSchemes_cpp.cuh"   // EqnDivScheme / EqnGradScheme, dereferenced below
#include <array>
#include <map>
#include <string>
#include <cstdlib>
#include <cstdio>
#include "device_fvoptions.cuh"   // deviceSetValues: fvMatrix::setValues, shared with the energy equation
#include "device_pcg.cuh"
#include "device_scalar_transport.cuh"   // boundStore: where the bounding report is recorded
#include "device_amg.cuh"      // deviceSymGaussSeidel: OpenFOAM's own sweep, when the case names a smoothSolver
#include "device_blas.cuh"      // deviceAxpy / deviceCopy / deviceHadamard
#include "device_simple.cuh"    // deviceRelaxDiag -- fvMatrix::relax, already gated
#include "nut_wall_function.cuh"    // nutkWallFunctionValue / yPlusWall are BRAE_HD -- one definition
#include <stdexcept>
#include <vector>
#include <cmath>

namespace brae {
namespace gpu {
namespace kEpsilonRAS {

namespace {

constexpr int TPB = 256;
inline int nBlk(int n) { return (n + TPB - 1) / TPB; }

// DeviceBuffer::resize takes from DevicePool::take, whose contract is explicit: "Returned memory is NOT
// zeroed." Every buffer this module ACCUMULATES into has to be memset first, and the trap is that a
// single-call test cannot see the omission -- the FIRST call is correct because the pool has no
// same-size block to hand back yet. It is the SECOND correct() that reads another stage's leavings.
void zeroed(DeviceBuffer<scalar>& b, int n)
{
    b.resize(n);
    cudaMemsetAsync(b.data(), 0, std::size_t(n) * sizeof(scalar), cudaStreamPerThread);
}

void zeroedL(DeviceBuffer<label>& b, int n)
{
    b.resize(n);
    cudaMemsetAsync(b.data(), 0, std::size_t(n) * sizeof(label), cudaStreamPerThread);
}


// OpenFOAM's wall overwrite, epsilonWallFunctionFvPatchScalarField: G[celli] = G0[celli] and
// epsilon[celli] = epsilon0[celli] on every cell with at least one wall-function face.
//
// The legacy overrideKernel in device_scalar_transport.cuh also applies the cyclicACMI `wallW` blend,
// which this module refuses along with every other coupled patch, and it lives in an anonymous namespace
// inside a header, so it cannot be linked to from another translation unit in any case.
__global__ void wallOverrideKernel(
    int           nC,
    const label*  isWallCell,
    const scalar* G0,
    const scalar* eps0,
    scalar*       G,
    scalar*       eps)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;
    if (!isWallCell[c]) return;
    G[c]   = G0[c];
    eps[c] = eps0[c];
}


// DkEff()/DepsilonEff() on CELLS: (nut/sigma + nu)*rho. The legacy depsKernel is `nut/sigma + nu` with a
// SCALAR nu and no rho -- the compressible lineage has neither, which is why the reference is handed
// /*nu=*/0.0 and reads a field instead.
//
// DEff is written out WITHOUT the rho, because that is OpenFOAM's own DepsilonEff() and it is what the
// gate compares against; D carries the rho the compressible form multiplies in.
__global__ void effDiffCellKernel(
    int           nC,
    const scalar* nut,
    const scalar* nu,
    const scalar* rho,
    scalar        sigma,
    scalar*       DEff,
    scalar*       D)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;
    const scalar d = nut[c] / sigma + nu[c];
    DEff[c] = d;
    D[c]    = d * rho[c];
}


// ...and on BOUNDARY faces, from nut's OWN boundary value rather than the owner cell's. DkEff is a
// volScalarField, so fvm::laplacian takes its patch value; at an inlet OF's nut_b is Cmu*k_b^2/eps_b,
// which is nowhere near the adjacent cell's.
__global__ void effDiffBndKernel(
    int           n,
    const scalar* nutB,
    const scalar* nuB,
    const scalar* rhoB,
    scalar        sigma,
    scalar*       DB)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    DB[i] = (nutB[i] / sigma + nuB[i]) * rhoB[i];
}


// The epsilon equation's reactions, grouped EXACTLY as kEpsilon_cpp.cu writes them -- the rho inside the
// fmax/fmin argument, not factored out of it. The legacy deviceEpsReaction computes the same terms with
// rho factored outside, which is mathematically identical and one ulp apart; that difference is enough
// to turn a 1e-16 stage comparison into a 1e-14 one and stop the gate pinning the arithmetic.
__global__ void epsReactionKernel(
    int           nC,
    const scalar* V,
    const scalar* rho,
    const scalar* gByNu,
    const scalar* k,
    const scalar* eps,
    const scalar* divU,
    const scalar* divPhi,
    scalar        C1,
    scalar        C2,
    scalar        C3,
    scalar        Cmu,
    int           bounded,
    scalar        rDeltaT,
    const scalar* rhoOld,
    const scalar* epsOld,
    // mesh().V0() on a moving mesh, null on a static one: the ddt SOURCE's volume
    const scalar* V0,
    scalar*       diag,
    scalar*       source)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;
    const scalar v = V[c];
    const scalar r = rho[c];

    // == C1*alpha*rho*GbyNu*Cmu*k. NOT C1*G/k: the two agree only where nut == Cmu k^2/eps, which is
    // exactly what a wall cell has just had overwritten.
    source[c] += C1 * r * gByNu[c] * Cmu * k[c] * v;

    // - fvm::SuSp(((2/3)*C1 - C3)*alpha*rho*divU, epsilon)
    const scalar sp = ((scalar(2.0) / scalar(3.0)) * C1 - C3) * r * divU[c];
    diag[c]   += v * fmax(sp, scalar(0.0));
    source[c] -= v * fmin(sp, scalar(0.0)) * eps[c];

    // - fvm::Sp(C2*alpha*rho*epsilon/k, epsilon)
    diag[c] += C2 * r * eps[c] / k[c] * v;

    // fvm::ddt(alpha, rho, epsilon_), kEpsilon.C:254 -- at the reference's position in the sum, so the
    // two arms' diagonals round the same way (the stage gate holds them to 1e-13).
    if (rDeltaT > scalar(0))
    {
        diag[c]   += rDeltaT * r * v;
        source[c] += rDeltaT * rhoOld[c] * epsOld[c] * (V0 ? V0[c] : v);
    }

    // `bounded`: - fvm::Sp(fvc::div(phi), epsilon), against the EQUATION's mass flux. It vanishes where
    // phi is conservative, so it cannot move a converged state -- which is why it needs its own
    // measurement rather than being assumed harmless.
    if (bounded) diag[c] -= divPhi[c] * v;
}


// The k equation's reactions. Same grouping argument as above.
__global__ void kReactionKernel(
    int           nC,
    const scalar* V,
    const scalar* rho,
    const scalar* G,
    const scalar* k,
    const scalar* eps,
    const scalar* divU,
    const scalar* divPhi,
    int           bounded,
    scalar        rDeltaT,
    const scalar* rhoOld,
    const scalar* kOld,
    // mesh().V0() on a moving mesh, null on a static one: the ddt SOURCE's volume
    const scalar* V0,
    scalar*       diag,
    scalar*       source)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;
    const scalar v = V[c];
    const scalar r = rho[c];

    // == alpha*rho*G, with G already carrying the wall override at wall cells.
    source[c] += r * G[c] * v;

    // - fvm::SuSp((2/3)*alpha*rho*divU, k)
    const scalar sp = (scalar(2.0) / scalar(3.0)) * r * divU[c];
    diag[c]   += v * fmax(sp, scalar(0.0));
    source[c] -= v * fmin(sp, scalar(0.0)) * k[c];

    // - fvm::Sp(alpha*rho*epsilon/k, k). The rho is NOT optional, and its absence is invisible in the
    // incompressible lineage where it is 1: at rho ~ 0.38 leaving it out made k's destruction 2.6x too
    // strong across the whole field while epsilon, solved first and correctly weighted, looked fine.
    diag[c] += r * eps[c] / k[c] * v;

    // fvm::ddt(alpha, rho, k_), kEpsilon.C:275
    if (rDeltaT > scalar(0))
    {
        diag[c]   += rDeltaT * r * v;
        source[c] += rDeltaT * rhoOld[c] * kOld[c] * (V0 ? V0[c] : v);
    }

    if (bounded) diag[c] -= divPhi[c] * v;
}


// fvMatrix::setValues, in four launches. The decomposition is forced by the read-then-write hazard: the
// gather has to read the ORIGINAL upper/lower, and one kernel cannot order "everyone reads" before
// "everyone zeroes".
//
// WHY GATHERING EVERYTHING BEFORE ZEROING ANYTHING IS STILL THE HOST'S ANSWER. The host zeroes each face
// inside its per-cell loop, so on a face shared by two constrained cells only the first cell processed
// transfers. This version transfers both. The difference lands ONLY in the source of a constrained cell,
// and the fourth kernel overwrites exactly those with value*diag -- so the two agree everywhere the
// result survives. Faces between a constrained and a free cell transfer once either way.
// The four setValues kernels moved to device_fvoptions.cu: the energy equation applies the same
// constraint, and one matrix manipulation this delicate should have one implementation.


// Foam::bound, area-weighted. OF's fvc::average is surfaceSum(magSf*ssf)/surfaceSum(magSf)
// (fvcAverage.C), and the host reference is the same with the PATCH value on a boundary face.
//
// The legacy deviceBoundField now delegates here. Its own gather took an unweighted face-count mean with the
// CELL value on boundary faces, kept only as the control of tests/simple_bound_vs_openfoam.sh. That difference
// lands in every bounded cell, and bound() fires exactly where the solve went negative -- which is where an
// error compounds rather than washes out.
__global__ void boundGatherKernel(
    int           nIf,
    const label*  own,
    const label*  nei,
    const scalar* w,
    const scalar* magSf,
    const scalar* x,
    scalar        floorV,
    scalar*       num,
    scalar*       den)
{
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= nIf) return;
    const scalar co = fmax(x[own[f]], floorV);
    const scalar cn = fmax(x[nei[f]], floorV);
    const scalar vf = w[f] * co + (scalar(1.0) - w[f]) * cn;
    const scalar a  = magSf[f];
    atomicAdd(&num[own[f]], a * vf);
    atomicAdd(&den[own[f]], a);
    atomicAdd(&num[nei[f]], a * vf);
    atomicAdd(&den[nei[f]], a);
}


__global__ void boundGatherBndKernel(
    int           nB,
    const label*  bndCell,
    const scalar* magSf,
    const scalar* bval,
    const label*  bndIsEmpty,
    scalar        floorV,
    scalar*       num,
    scalar*       den)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nB) return;
    if (bndIsEmpty && bndIsEmpty[i]) return;
    const label  c = bndCell[i];
    const scalar a = magSf[i];
    atomicAdd(&num[c], a * fmax(bval[i], floorV));
    atomicAdd(&den[c], a);
}


// D-1 (2026-09-12): the two scatter kernels above accumulate num/den with atomicAdd, and the order in
// which a cell's faces land is whatever the hardware scheduled -- so the average bound() clamps a cell
// to differed in its last bits from run to run, and squareBendLiq and gasMixing/injectorPipe were not
// bit-reproducible (two runs of one binary: identical through the epsilon solve of iteration 4, then
// epsOut apart, then everything downstream). This GATHER forms each cell's two sums in OpenFOAM's own
// order -- surfaceSum's face loop adds a face to its owner and then its neighbour as the face index
// increases (fvcSurfaceIntegrate.C:30-34), so a cell receives its contributions in increasing face
// index over BOTH sides, then its boundary faces patch by patch (:36-46) -- which is also the order the
// host reference (bound_cpp.cu) sums in. Deterministic, and bit-identical to that reference on the same
// capped field. The scatter stays under BRAE_BOUND_SCATTER=1 as the control tests/rho_run_to_run_identity.sh
// runs.
__global__ void boundGatherCellKernel(
    int           nC,
    const label*  __restrict__ ownerStart,
    const label*  __restrict__ nei,
    const label*  __restrict__ owner,
    const label*  __restrict__ losort,
    const label*  __restrict__ losortStart,
    const scalar* __restrict__ w,
    const scalar* __restrict__ magSf,
    const scalar* __restrict__ x,
    scalar        floorV,
    const label*  __restrict__ bndCellStart,   // null: no boundary faces
    const label*  __restrict__ bndPerm,
    const scalar* __restrict__ bndMagSf,
    const scalar* __restrict__ bval,
    const label*  __restrict__ bndIsEmpty,
    scalar*       __restrict__ num,
    scalar*       __restrict__ den)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;
    scalar n = 0.0, d = 0.0;
    label i = ownerStart[c], iEnd = ownerStart[c + 1];     // faces c owns, in increasing face index
    label k = losortStart[c], kEnd = losortStart[c + 1];   // faces c neighbours, losort[k] increasing
    while (i < iEnd || k < kEnd)
    {
        const label fo = (i < iEnd) ? i : INT_MAX;
        const label fn = (k < kEnd) ? losort[k] : INT_MAX;
        label f;
        if (fo < fn) { f = fo; ++i; }
        else         { f = fn; ++k; }
        const scalar co = fmax(x[owner[f]], floorV);
        const scalar cn = fmax(x[nei[f]], floorV);
        const scalar vf = w[f] * co + (scalar(1.0) - w[f]) * cn;
        const scalar a  = magSf[f];
        n += a * vf;
        d += a;
    }
    if (bndCellStart)
    {
        for (label q = bndCellStart[c]; q < bndCellStart[c + 1]; ++q)
        {
            const label b = bndPerm[q];
            // An `empty` patch has no faces to surfaceSum (emptyFvPatch::size() is 0). MEASURED (pitzDailySST cold, job 4844884): counting
            // its two faces left a 2-D inlet cell at 816.4 against OpenFOAM's 1059.2. Null is the control.
            if (bndIsEmpty && bndIsEmpty[b]) continue;
            const scalar a = bndMagSf[b];
            n += a * fmax(bval[b], floorV);
            d += a;
        }
    }
    num[c] = n;
    den[c] = d;
}

__global__ void boundApplyKernel(
    int           nC,
    const scalar* num,
    const scalar* den,
    scalar        floorV,
    scalar*       x)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;
    const scalar avg = (den[c] > scalar(0.0)) ? num[c] / den[c] : floorV;
    // pos0(-vsf) selects the neighbour average ONLY where the solve went non-positive; elsewhere the
    // floor alone applies. A hard clamp everywhere is a different operator and it is not what OF does.
    const scalar cand = (x[c] <= scalar(0.0)) ? avg : scalar(0.0);
    x[c] = fmax(fmax(x[c], cand), floorV);
}


// bound.C:59 -- vsf.boundaryFieldRef() = max(vsf.boundaryField(), lowerBound). That line is an ASSIGNMENT, so
// fvPatchField::operator= dispatches it: nothing on the fixedValue and mixed families, the patch's own evaluate on
// the transform family, and otherwise the value stored. A zeroGradient face beside a cell that solved negative was
// negative after the solve's evaluate, so it holds the FLOOR until the next evaluate while its cell holds the
// bounded average, and nut_ on a `calculated` patch and the next gradient read that floor. MEASURED (JUPITER job
// 2645639): k 1e-15 in OpenFOAM and 2.58 in brae on those faces, nut 7e12 on `calculated` faces, and every field
// apart from the second iteration (U 4e-04, p 1e-02) with the cells exact at the first. deviceBoundCap carries it.


// correctNut's BOUNDARY half. A turbulence-wall-function face takes nutkWallFunction; every other face
// takes Cmu*k_b^2/eps_b -- NOT the owner cell's nut. deviceBoundaryNut is close but keys its wall
// predicate on the CELL rather than the face, and falls back to the cell nut, which is exactly what a
// `.*`-matched `calculated` nut patch got wrong: OF had 0.6 to 2.5 there and brae held the initial 0.
__global__ void nutBoundaryKernel(
    int           nB,
    const label*  wfMask,
    const label*  bndCell,
    const scalar* y,
    const scalar* kCell,
    const scalar* kBnd,
    const scalar* epsBnd,
    const scalar* nuFace,
    scalar        Cmu,
    scalar        Cmu25D,
    scalar        kappaD,
    scalar        ED,
    scalar        yplLamD,
    const scalar* wfCmu25,    // the NUT patch's own coefficients per boundary face; null -> the scalars
    const scalar* wfKappa,
    const scalar* wfE,
    const scalar* wfYplLam,
    // WHICH member of the family this face carries (a NutWall code), and the velocity the U-based ones
    // read. Null -> every wall-function face is nutk, which is what this kernel computed
    // unconditionally. OpenFOAM dispatches per patch through nut's own virtual calcNut()
    // (nutWallFunctionFvPatchScalarField.C:182); brae captured the type at createFields, where the
    // dictionary still had it, and this is that dispatch.
    const label*  wfKind,
    const scalar* Ucx, const scalar* Ucy, const scalar* Ucz,
    const scalar* Ubx, const scalar* Uby, const scalar* Ubz,
    // nutkWallFunction / nutUWallFunction's blender and exponent per face; null when every face runs stepwise
    const label*  blendKind,
    const scalar* blendN,
    scalar*       nutBnd)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nB) return;
    if (wfMask[i])
    {
        // The wall function reads the NEAR-WALL CELL's k, and nu AT THE FACE.
        const scalar kc = kCell[bndCell[i]];
        const scalar Cmu25  = wfCmu25  ? wfCmu25[i]  : Cmu25D;
        const scalar kappa  = wfKappa  ? wfKappa[i]  : kappaD;
        const scalar E      = wfE      ? wfE[i]      : ED;
        const scalar yplLam = wfYplLam ? wfYplLam[i] : yplLamD;
        const int kind = wfKind ? static_cast<int>(wfKind[i]) : static_cast<int>(NutWall::Nutk);
        // the face's blender (nutUWallFunctionFvPatchScalarField.C:76-157, nutkWallFunctionFvPatchScalarField.C:86-167)
        WallBlender blend;
        if (blendKind)
        {
            blend.kind = static_cast<int>(blendKind[i]);
            blend.n = blendN[i];
        }
        if (kind == static_cast<int>(NutWall::LowRe))
        {
            // nutLowReWallFunction::calcNut() returns Zero unconditionally
            // (nutLowReWallFunctionFvPatchScalarField.C:38-42 is the whole function).
            nutBnd[i] = scalar(0);
            return;
        }
        if (kind == static_cast<int>(NutWall::NutU) && Ucx && Ubx)
        {
            // magUp = mag(Uw.patchInternalField() - Uw): the CELL value minus the wall's own, so a
            // moving wall is honoured. nutk never reads U at all -- these are different functions of
            // different inputs, not variants.
            const int c = bndCell[i];
            const scalar dx = Ucx[c] - Ubx[i], dy = Ucy[c] - Uby[i], dz = Ucz[c] - Ubz[i];
            const scalar magUp = sqrt(dx*dx + dy*dy + dz*dz);
            nutBnd[i] = nutUWallBlendedValue(blend, magUp, y[i], nuFace[i], kappa, E, yplLam);
            return;
        }
        const scalar yp = yPlusWall(Cmu25, y[i], kc, nuFace[i]);
        nutBnd[i] = nutkWallBlendedValue(blend, yp, nuFace[i], yplLam, kappa, E);
        return;
    }
    nutBnd[i] = Cmu * kBnd[i] * kBnd[i] / epsBnd[i];
}


// EddyDiffusivity::correctNut -- alphat = rho*nut/Prt, unconditional and whole-field. A deviceHadamard
// plus a scale helper would need a scratch buffer and a scale entry point that does not exist.
__global__ void alphatKernel(
    int           nC,
    const scalar* rho,
    const scalar* nut,
    scalar        Prt,
    scalar*       alphat)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;
    alphat[c] = rho[c] * nut[c] / Prt;
}


// The wall-cell mask, from the per-wall-face cell list DeviceWallData already carries. isWallCell in
// that struct answers "is this cell's epsilon fixed by a wall function", which is the same question --
// it is copied rather than recomputed so the two cannot drift.
// iC[f] += gamma_b*deltaCoeffs*magSf on the wall-function faces: the laplacian's fixedValue
// internalCoeff, which OpenFOAM's epsilonWallFunction patch carries into relax()
__global__ void wallLaplacianCoeffKernel(
    int nB,
    const label* __restrict__ wfMask,
    const scalar* __restrict__ gammaBnd,
    const scalar* __restrict__ deltaCoeffs,
    const scalar* __restrict__ magSf,
    scalar* __restrict__ iC)
{
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= nB) return;
    if (!wfMask[f]) return;
    iC[f] += gammaBnd[f] * deltaCoeffs[f] * magSf[f];
}

// `+ fvOptions(epsilon)` / `+ fvOptions(k)` for an option whose addSup is -fvm::Sp(coeff, field): on the
// right of the equation, so the matrix takes diag += V*coeff (fvOptions_cpp.cu, the scalar addSup)
__global__ void fvOptionsSpKernel(
    int nC,
    const scalar* V,
    const scalar* coeff,
    scalar* diag)
{
    const int c = blockDim.x*blockIdx.x + threadIdx.x;
    if (c >= nC) return;
    diag[c] += V[c]*coeff[c];
}

__global__ void copyMaskKernel(int nC, const label* src, label* dst)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;
    dst[c] = src[c] ? 1 : 0;
}


// The refusals, in one place so the module's scope is stated once.
void refuseUnported(const KEpsilonInput& in)
{
    if (in.co.realizable || in.co.rng)
    {
        throw std::runtime_error(
            "kEpsilon(cuda): the case selects realizableKE or RNGkEpsilon, which this module does not "
            "implement. Refusing rather than running the standard model: by the time the coefficients "
            "reach here turbulence_setup has already substituted that model's constants, so the result "
            "would be standard-kEpsilon arithmetic on another model's coefficients -- a closure that "
            "exists in no source and that a brae-vs-brae gate could not detect, because both sides "
            "would run it.");
    }
    if (in.hasCoupledPatches)
    {
        throw std::runtime_error(
            "kEpsilon(cuda): the mesh has cyclic/AMI/processor patches. buildDeviceMesh keeps those "
            "faces out of the LDU, so they would contribute nothing to the convection or the diffusion "
            "of k and epsilon -- silently. correctNut's boundary assignment is also wrong on a coupled "
            "patch, where OpenFOAM's correctBoundaryConditions() overwrites it with the interpolated "
            "value and Cmu*k_b^2/eps_b != interpolate(Cmu*k^2/eps).");
    }
    if (in.hasUnportedFvOption)
    {
        throw std::runtime_error(
            "kEpsilon(cuda): the case declares an fvOption this path does not implement"
            + (in.fvOptionUnsupported.empty() ? std::string()
                                              : std::string(" (") + in.fvOptionUnsupported + ")")
            + ". kEpsilon.C applies fvOptions to both the k and the epsilon equation.");
    }
    if (in.hasNonUpwindDivScheme)
    {
        throw std::runtime_error(
            "kEpsilon(cuda): div(phi,k)/div(phi,epsilon) asks for a scheme this module does not "
            "assemble"
            + (in.divSchemeUnsupported.empty() ? std::string()
                                               : std::string(" (") + in.divSchemeUnsupported + ")")
            + ". Gauss upwind and Gauss limitedLinear <k> are ported, with or without `bounded`. The "
              "message here used to add \"which is what the host reference assembles\" -- that was "
              "stale: the host closure has assembled limitedLinear since divWithScheme existed, so the "
              "sentence described a restriction only this arm had. Running upwind where the case said "
              "otherwise is the substitution this project keeps finding.");
    }
    if (in.hasNonWallTurbWallFunc)
    {
        throw std::runtime_error(
            "kEpsilon(cuda): a turbulence wall function sits on a patch that is not of type `wall`. "
            "nearWallDist only fills y on `wall` patches, so the wall treatment would divide by an "
            "unset distance.");
    }
    // THE `bounded` SPLIT IS STILL REFUSED, and the reason it used to give was WRONG rather than the
    // refusal being wrong. It said "the host reference carries ONE `bounded` flag for both": the host has
    // honoured it per equation since the convection split (kEpsilon_cpp.cu:563/:615 read eDiv.bounded,
    // :834 k's), and these kernels have taken it per equation all along (:811 passes boundedEps, :864
    // boundedK). So the code on both sides is ready and this throw guards nothing real.
    //
    // IT STAYS until its own unit, because lifting it is not free: tests/test_rho_kepsilon_cuda.cu's
    // refusal table asserts it, and that arm has to become a NUMBERS arm -- bound one equation, not the
    // other, and show the answer differs from both `bounded` and neither -- before the throw comes out.
    // Removing the throw and leaving that arm expecting it turns a green gate red for no measured reason.
    if (in.boundedK != in.boundedEps)
    {
        throw std::runtime_error(
            "kEpsilon(cuda): the case bounds one of div(phi,k) / div(phi,epsilon) and not the other. The "
            "kernels and the host reference both carry it per equation; this throw is waiting for the gate "
            "arm that would hold the split, not for the code.");
    }
    if (!in.phiInt || !in.phiBnd || !in.phiByRhoInt || !in.phiByRhoBnd)
    {
        throw std::runtime_error(
            "kEpsilon(cuda): both fluxes are required, on internal AND boundary faces. The MASS flux "
            "convects; the VOLUMETRIC flux is the dilatation divU. They differ by rho and using one for "
            "the other is invisible in the incompressible lineage.");
    }
    if (!in.rhoCell || !in.rhoBndFace || !in.nuCell || !in.nuBndFace || !in.nuWallFace)
    {
        throw std::runtime_error(
            "kEpsilon(cuda): rho and nu are required on cells, boundary faces AND wall faces. There is "
            "no case-constant nu on the compressible path -- the reference is handed 0.0 for exactly "
            "that reason -- and the wall functions are written in terms of nu at the WALL FACE.");
    }
    if (!in.nutBndFace)
    {
        throw std::runtime_error(
            "kEpsilon(cuda): nut's boundary field is required. DkEff()/DepsilonEff() are volScalarFields "
            "and fvm::laplacian takes their PATCH values, which are not the owner cells'.");
    }
    if (!in.Ux || !in.Uy || !in.Uz)
    {
        throw std::runtime_error(
            "kEpsilon(cuda): the velocity is required -- the production term is built from fvc::grad(U).");
    }
    if (!in.wfBndMask || !in.wallYBndFace)
    {
        throw std::runtime_error(
            "kEpsilon(cuda): the wall-function FACE mask and the near-wall distance per boundary face are "
            "required. correctNut rewrites nut on EVERY boundary face -- `nut_ = Cmu*sqr(k_)/epsilon_` is "
            "a GeometricField assignment -- and without the mask this module could not tell a wall face "
            "from an inlet one, so it would leave nut's boundary at the previous iteration's values with "
            "nothing to report it.");
    }
}

} // namespace


void production(
    KEpsilonStages&             st,
    const DeviceMesh&           dm,
    const DeviceVectorBoundary& dbU,
    const DeviceBuffer<scalar>& nut,
    const KEpsilonInput&        in)
{
    refuseUnported(in);
    const int nC = dm.nCells;

    // fvc::grad(U), then GbyNu = gradU && devTwoSymm(gradU). Both reused: the legacy kernels compute
    // exactly these and are already gated.
    // ...through the case's grad(U) scheme (kEpsilon.C:237): leastSquares where it resolves so, then
    // cellLimited where fvSchemes says so (kEpsilon_cpp.cu:260-262 is the reference).
    // ...WITH THE PAIR. fvc::grad sums a coupled face like any other patch's (fvc.cu's gaussGrad), and
    // the production term reads this gradient in every cell -- including the pair's own, where a
    // gradient built without it is the gradient of a field with a wall there.
    if (in.co.gradULeastSq)
    {
        if (in.cyc && in.cyc->n > 0)
        {
            throw std::runtime_error(
                "kEpsilon(cuda): the case asks for a leastSquares grad(U) and the mesh has a periodic "
                "pair. deviceLeastSquaresGradU does not carry an interface, so the pair's cells would "
                "get a gradient fitted without it. The Gauss form does; the host closure carries both.");
        }
        deviceLeastSquaresGradU(dm, dbU, *in.Ux, *in.Uy, *in.Uz, st.gradU);
    }
    else
    {
        deviceGradU(dm, dbU, *in.Ux, *in.Uy, *in.Uz, st.gradU, /*ami=*/nullptr, in.cyc);
    }
    if (in.co.gradULimitK > scalar(0))
        deviceCellLimitGradU(dm, dbU, *in.Ux, *in.Uy, *in.Uz, st.gradU, in.co.gradULimitK, in.cyc);
    deviceGByNuFromGradU(st.gradU, nC, st.gByNu);

    // divU is the DILATATION and comes from the VOLUMETRIC flux; divPhi is the EQUATION's own mass-flux
    // divergence and is only read by `bounded`. In the incompressible lineage these are one field.
    deviceDiv(dm, *in.phiByRhoInt, *in.phiByRhoBnd, st.divU);
    deviceDiv(dm, *in.phiInt, *in.phiBnd, st.divPhi);
    // ...and on a MOVING mesh divU is the divergence of the ABSOLUTE flux, div(phi + mesh.phi())
    // (kEpsilon.C:232-235; the host reference adds meshPhi face by face, kEpsilon_cpp.cu). The volumetric
    // flux's divergence only: `bounded`'s divPhi is the equation's own flux, which OpenFOAM leaves relative.
    if ((in.meshPhiInt != nullptr) != (in.meshPhiBnd != nullptr))
        throw std::runtime_error(
            "brae kEpsilon (device): the mesh flux's internal and boundary halves come together or not at all.");
    if (in.meshPhiInt && in.meshPhiBnd)
    {
        DeviceBuffer<scalar> absInt;
        DeviceBuffer<scalar> absBnd;
        deviceCopy(absInt, *in.phiByRhoInt);
        deviceCopy(absBnd, *in.phiByRhoBnd);
        deviceAxpy(scalar(1), *in.meshPhiInt, absInt);
        deviceAxpy(scalar(1), *in.meshPhiBnd, absBnd);
        deviceDiv(dm, absInt, absBnd, st.divU);
    }
    // ...and the PAIR's faces, which fvc::div sums into their own cell like any other patch's
    // (fvc.cu:548-550). Each divergence takes ITS OWN flux there: divU the volumetric one and divPhi
    // the equation's, which are one field only in the incompressible lineage.
    if (in.cyc && in.cyc->n > 0)
    {
        if (!in.cycPhi || !in.cycPhiByRho)
        {
            throw std::runtime_error(
                "kEpsilon(cuda): the mesh has a periodic pair and the caller gave no flux for it. "
                "divU takes the VOLUMETRIC flux on those faces and divPhi the equation's own; the "
                "internal-face arrays cannot stand in for either.");
        }
        // ...the ABSOLUTE one on a moving mesh, as on the internal faces above
        if (in.meshPhiInt && in.meshPhiBnd)
        {
            if (!in.meshPhiIf || static_cast<int>(in.meshPhiIf->size()) != in.cyc->n)
            {
                throw std::runtime_error(
                    "kEpsilon(cuda): a moving mesh with a coupled pair and no mesh flux on the pair's "
                    "faces. divU is the divergence of the absolute flux there too.");
            }
            DeviceBuffer<scalar> absIf;
            deviceCopy(absIf, *in.cycPhiByRho);
            deviceAxpy(scalar(1), *in.meshPhiIf, absIf);
            deviceCyclicAddDivFlux(*in.cyc, absIf, dm.V, st.divU);
        }
        else
        {
            deviceCyclicAddDivFlux(*in.cyc, *in.cycPhiByRho, dm.V, st.divU);
        }
        deviceCyclicAddDivFlux(*in.cyc, *in.cycPhi, dm.V, st.divPhi);
    }

    // G = nut*GbyNu, captured BEFORE the wall replacement -- which is where OpenFOAM writes it too.
    deviceHadamard(st.G, nut, st.gByNu);
}


void wallTreatment(
    KEpsilonStages&             st,
    DeviceBuffer<scalar>&       epsilon,
    const DeviceMesh&           dm,
    const DeviceWallData&       wall,
    const DeviceBuffer<scalar>& k,
    const KEpsilonInput&        in)
{
    const int nC = dm.nCells;

    // epsilonWallFunction's near-wall values. Reused: deviceWallEpsG0 already carries the STEPWISE
    // log/viscous branch and the lowRe production guard -- and the guard is on the G0 ACCUMULATION, not
    // on the replacement, so a wall-adjacent cell whose only wall face is viscous-resolved has its
    // volume G overwritten with 0 rather than left alone. That asymmetry is OpenFOAM's.
    zeroed(st.eps0, nC);
    zeroed(st.G0, nC);
    deviceWallEpsG0(wall, k, *in.Ux, *in.Uy, *in.Uz, /*nu=*/scalar(0.0), st.eps0, st.G0, in.co,
                    /*nutWall=*/0, /*atm=*/AtmNutkWall{}, in.nuWallFace,
                    in.nutWallFace);

    zeroedL(st.isWallCell, nC);
    copyMaskKernel<<<nBlk(nC), TPB>>>(nC, wall.isWallCell.data(), st.isWallCell.data());
    cudaCheck(cudaGetLastError(), "kEpsilon wall mask");

    wallOverrideKernel<<<nBlk(nC), TPB>>>(nC, st.isWallCell.data(), st.G0.data(), st.eps0.data(),
                                          st.G.data(), epsilon.data());
    cudaCheck(cudaGetLastError(), "kEpsilon wall override");
    st.wallCells = wall.nWC;
}


namespace {

// The diffusion + convection half, shared by the two equations because they differ only in sigma and in
// which field they transport. Writing it once is what keeps the two from drifting.
void assembleTransport(
    PressureMatrix&             M,
    DeviceBuffer<scalar>&       DEffOut,
    DeviceBuffer<scalar>&       gammaFace,
    DeviceBuffer<scalar>&       gammaBnd,
    const DeviceMesh&           dm,
    const DeviceBoundary&       db,
    const DeviceBuffer<scalar>& field,
    const DeviceBuffer<scalar>& nut,
    scalar                      sigma,
    const KEpsilonInput&        in,
    const DeviceBuffer<scalar>* bndValues = nullptr,
    const char*                 stageTag  = nullptr,
    // THIS EQUATION'S OWN entries, or null for "take k's" -- see KEpsilonInput::epsDiv. Last and
    // defaulted, so the k call below is unchanged and reads k's as it always did.
    const cpu::EqnDivScheme*    eqnDiv    = nullptr,
    const cpu::EqnGradScheme*   eqnGrad   = nullptr)
{
    const int nC = dm.nCells;
    const int nB = db.n;

    // DEff on cells, then interpolated to internal faces; the BOUNDARY coefficient is built from nut's
    // own patch value instead.
    DeviceBuffer<scalar> Dcell;
    DEffOut.resize(nC);
    Dcell.resize(nC);
    effDiffCellKernel<<<nBlk(nC), TPB>>>(nC, nut.data(), in.nuCell->data(), in.rhoCell->data(), sigma,
                                         DEffOut.data(), Dcell.data());
    cudaCheck(cudaGetLastError(), "kEpsilon DEff cells");
    deviceInterpolate(dm, Dcell, gammaFace);

    gammaBnd.resize(nB);
    effDiffBndKernel<<<nBlk(nB), TPB>>>(nB, in.nutBndFace->data(), in.nuBndFace->data(),
                                        in.rhoBndFace->data(), sigma, gammaBnd.data());
    cudaCheck(cudaGetLastError(), "kEpsilon DEff boundary");

    // The convection and diffusion half, in ONE place for every transported turbulence scalar --
    // see turbulence_transport.cuh. What stays here is the DIFFUSIVITY, which is kEpsilon's own.
    turbulence::TransportScheme sc;
    sc.phiInt             = in.phiInt;
    sc.phiBnd             = in.phiBnd;
    sc.limitedLinear      = eqnDiv ? eqnDiv->limitedLinear : in.limitedLinear;
    sc.limiterCoeff       = eqnDiv ? eqnDiv->limiterCoeff  : in.limiterCoeff;
    // the LIMITER's gradient: the case's grad(<field>) entry, which lives in `co` and only there.
    // It used to be a second pair of fields on this input struct, and interFoam's site filled
    // neither -- so a case naming `grad(k) cellLimited` limited nothing (1.9e-01 off OpenFOAM's
    // assembled system on RAS/damBreak). Same entry as gradFieldLimitK below: OpenFOAM resolves the
    // limiter's gradient (LimitedScheme.C:56-59) and correctedSnGrad's (correctedSnGrad.C:52-55)
    // through the same gradSchemes lookup.
    sc.limGradK           = eqnGrad ? eqnGrad->cellLimitK   : in.co.gradKLimitK;
    sc.limGradLeastSq     = eqnGrad ? eqnGrad->leastSquares  : in.co.gradKLeastSq;
    sc.linearUpwind       = eqnDiv  ? eqnDiv->linearUpwind   : in.linearUpwind;
    sc.luGradK            = eqnDiv  ? eqnDiv->luGradK        : in.luGradK;
    sc.correctedLaplacian = in.correctedLaplacian;
    sc.nonOrthCoeffs = in.nonOrthCoeffs;
    sc.gradFieldLimitK    = eqnGrad ? eqnGrad->cellLimitK  : in.co.gradKLimitK;
    sc.gradFieldLeastSq   = eqnGrad ? eqnGrad->leastSquares : in.co.gradKLeastSq;
    sc.snGradLimitCoeff   = in.snGradLimitCoeff;
    sc.bndValues          = bndValues;
    sc.stageTag           = stageTag;
    // THE PAIR, with the diffusivity as a CELL field: a coupled face takes fvc::interpolate's value,
    // the two cells' (kEpsilon_cpp.cu:152-158), and gammaBnd above is built from nut's PATCH values,
    // which is a different number there.
    sc.cyc       = in.cyc;
    sc.gammaCell = in.cyc ? &Dcell : nullptr;
    sc.cycPhi    = in.cycPhi;
    turbulence::assembleScalarTransport(M, dm, db, field, gammaFace, gammaBnd, sc);
}

} // namespace


void assembleEpsEqn(
    PressureMatrix&             E,
    KEpsilonStages&             st,
    const DeviceMesh&           dm,
    DeviceBoundary&             dbEps,
    const DeviceBoundary&       dbK,
    const DeviceBuffer<scalar>& epsilon,
    const DeviceBuffer<scalar>& k,
    const DeviceBuffer<scalar>& nut,
    const KEpsilonInput&        in,
    const DeviceBuffer<scalar>* epsBndValues,
    const DeviceBuffer<scalar>* epsOld,
    const DeviceBuffer<scalar>* kBndStored)
{
    const int nC = dm.nCells;
    if (in.rDeltaT > scalar(0) && !(epsOld && epsOld->size() == static_cast<std::size_t>(nC)))
    {
        throw std::runtime_error(
            "kEpsilon(cuda): fvm::ddt under Euler needs epsilon.oldTime() -- the field as correct() was "
            "entered -- and none was supplied. Refusing rather than assembling the term from the "
            "wall-overridden field.");
    }
    const scalar* rhoOldP = (in.rhoOldCell && in.rhoOldCell->size()) ? in.rhoOldCell->data()
                                                                       : in.rhoCell->data();
    // mesh().V0(), the ddt source's volume on a moving mesh. Under CrankNicolson the scheme's moving
    // branch takes V0 AND V00 (deviceCnFvmDdt below), so the two come together.
    if (in.V0 && in.V0->size() != static_cast<std::size_t>(nC))
        throw std::runtime_error("brae kEpsilon (device): V0 is not one value per cell.");
    if (in.V0 && in.cn && (!in.V00 || in.V00->size() != static_cast<std::size_t>(nC)))
        throw std::runtime_error(
            "brae kEpsilon (device): CrankNicolson's fvm::ddt on a moving mesh is the scheme's moving branch "
            "(CrankNicolsonDdtScheme.C:862-893), which weights the old-old level by V00; the caller gave V0 alone.");
    const scalar* v0P = in.V0 ? in.V0->data() : nullptr;
    // the scheme's moving branch, unless the gate's control puts the static one in its place
    const bool cnMoving = in.V0 && std::getenv("BRAE_CONTROL_DEVICE_CN_CLOSURE_STATIC") == nullptr;
    if (in.V0 && in.cn && !cnMoving)
    {
        static bool said = false;
        if (!said)
        {
            std::printf("  *** CONTROL MODE: the device kEpsilon's CrankNicolson ddt takes the static branch on a "
                        "moving mesh. This run is deliberately wrong. ***\n");
            said = true;
        }
    }

    // epsilon_.boundaryFieldRef().updateCoeffs(). turbulentMixingLengthDissipationRateInlet recomputes
    // its refValue from k's CURRENT patch values here, and the flux switch resolves inletOutlet -- both
    // BEFORE the matrix is built, because fvMatrix's constructor is where OpenFOAM does it.
    // ORDER: the turbulent inlet recomputes refValue FIRST, then the flux switch resolves which faces
    // are fixedValue at all. Reversed, the switch would act on the previous iteration's refValue.
    // The Cmu is the MODEL's, and that is OpenFOAM's: the inlet's :149 takes coeffDict().getOrDefault
    // ("Cmu", <patch Cmu>) and kEpsilon's constructor has written Cmu into that dict whether or not the
    // case named one (kEpsilon.C:102-108 getOrAddToDict; dimensionedType.C:389), so the patch's own
    // entry never reaches the inlet under this model -- measured on rhoKE with a patch `Cmu 0.12;`:
    // OpenFOAM's output is bit-identical to the run without it (rho_turbinlet_cmu_vs_openfoam).
    // k is the PATCH FIELD the inlet looks up (`lookupPatchField(kName_)`,
    // turbulentMixingLengthDissipationRateInletFvPatchScalarField.C:153-154): the values k's last evaluate left,
    // which correct() captured before anything moved (kBndStored). k's refValue is that number only on a face
    // that was an inflow at that evaluate. BRAE_CONTROL_TURB_INLET_REFVALUE=1: the refValue, as before.
    if (in.turbInletEpsMask && in.turbInletEpsLen && kBndStored && !turbInletRefValueControl())
    {
        deviceUpdateTurbulentInletSecond(*kBndStored, *in.turbInletEpsMask, *in.turbInletEpsLen,
                                         in.co.Cmu, dbEps);
    }
    else if (in.turbInletEpsMask && in.turbInletEpsLen)
    {
        deviceUpdateTurbulentInletSecond(dbK, *in.turbInletEpsMask, *in.turbInletEpsLen,
                                         in.co.Cmu, dbEps);
    }
    deviceUpdateInletOutlet(dbEps, in.bcPhiBnd ? *in.bcPhiBnd : *in.phiBnd);

    // EPSILON'S OWN entries reach the assembly here; k's call below passes none and so reads k's.
    assembleTransport(E, st.DepsilonEff, st.gammaEpsFace, st.gammaEpsBnd, dm, dbEps, epsilon, nut,
                      in.co.sigmaEps, in, epsBndValues, /*stageTag=*/"eps", in.epsDiv, in.epsGrad);

    epsReactionKernel<<<nBlk(nC), TPB>>>(nC, dm.V.data(), in.rhoCell->data(), st.gByNu.data(), k.data(),
                                         epsilon.data(), st.divU.data(), st.divPhi.data(),
                                         in.co.C1, in.co.C2, in.co.C3, in.co.Cmu,
                                         in.boundedEps ? 1 : 0,
                                         // the Euler ddt term, unless the scheme is CrankNicolson's
                                         in.cn ? scalar(0) : in.rDeltaT, rhoOldP, epsOld ? epsOld->data() : nullptr,
                                         v0P,
                                         E.diag.data(), E.source.data());
    cudaCheck(cudaGetLastError(), "kEpsilon eps reaction");
    if (in.cn)
    {
        // fvm::ddt(alpha, rho, epsilon_) under CrankNicolson, "ddt0(rho,epsilon)"
        if (!in.cnDdt0Eps || !in.epsOO || !epsOld || !in.rhoOOCell)
            throw std::runtime_error("brae kEpsilon (device): CrankNicolson needs epsilon's ddt0 field, its old-old level and rho's.");
        const DeviceBuffer<scalar>* old[1] = {epsOld};
        const DeviceBuffer<scalar>* oo[1] = {in.epsOO};
        DeviceBuffer<scalar>* src[1] = {&E.source};
        deviceCnFvmDdt(*in.cn, *in.cnDdt0Eps, in.rhoCell, in.rhoOldCell ? in.rhoOldCell : in.rhoCell, in.rhoOOCell,
                       1, old, oo, dm.V, E.diag, src, cnMoving ? in.V0 : nullptr, cnMoving ? in.V00 : nullptr,
                       in.cnPatchEps);
    }
}


void assembleKEqn(
    PressureMatrix&             K,
    KEpsilonStages&             st,
    const DeviceMesh&           dm,
    DeviceBoundary&             dbK,
    const DeviceVectorBoundary& dbU,
    const DeviceBuffer<scalar>& k,
    const DeviceBuffer<scalar>& epsilon,
    const DeviceBuffer<scalar>& nut,
    const KEpsilonInput&        in,
    const DeviceBuffer<scalar>* kBndValues,
    const DeviceBuffer<scalar>* kOld)
{
    const int nC = dm.nCells;
    if (in.rDeltaT > scalar(0) && !(kOld && kOld->size() == static_cast<std::size_t>(nC)))
    {
        throw std::runtime_error(
            "kEpsilon(cuda): fvm::ddt under Euler needs k.oldTime() and none was supplied.");
    }
    const scalar* rhoOldP = (in.rhoOldCell && in.rhoOldCell->size()) ? in.rhoOldCell->data()
                                                                       : in.rhoCell->data();
    // mesh().V0(), the ddt source's volume on a moving mesh. Under CrankNicolson the scheme's moving
    // branch takes V0 AND V00 (deviceCnFvmDdt below), so the two come together.
    if (in.V0 && in.V0->size() != static_cast<std::size_t>(nC))
        throw std::runtime_error("brae kEpsilon (device): V0 is not one value per cell.");
    if (in.V0 && in.cn && (!in.V00 || in.V00->size() != static_cast<std::size_t>(nC)))
        throw std::runtime_error(
            "brae kEpsilon (device): CrankNicolson's fvm::ddt on a moving mesh is the scheme's moving branch "
            "(CrankNicolsonDdtScheme.C:862-893), which weights the old-old level by V00; the caller gave V0 alone.");
    const scalar* v0P = in.V0 ? in.V0->data() : nullptr;
    // the scheme's moving branch, unless the gate's control puts the static one in its place
    const bool cnMoving = in.V0 && std::getenv("BRAE_CONTROL_DEVICE_CN_CLOSURE_STATIC") == nullptr;

    // k_'s own boundary refresh: turbulentIntensityKineticEnergyInlet reads U's PATCH FIELD
    // (`lookupPatchField(UName_)`, turbulentIntensityKineticEnergyInletFvPatchScalarField.C:136-137), the values
    // U's last evaluate left, rebuilt here from U's coefficients and cells. U's refValue is that number only on a
    // fixedValue face: on a pressureInletOutletVelocity inflow face it is the tangential velocity, zero, where the
    // patch value carries the normal component. BRAE_CONTROL_TURB_INLET_REFVALUE=1: the refValue, as before.
    if (in.turbInletKMask && in.turbInletKInt && in.Ux && in.Uy && in.Uz && !turbInletRefValueControl())
    {
        DeviceBuffer<scalar> ub[3];
        deviceBCValue(dbU.comp[0], *in.Ux, ub[0]);
        deviceBCValue(dbU.comp[1], *in.Uy, ub[1]);
        deviceBCValue(dbU.comp[2], *in.Uz, ub[2]);
        deviceUpdateTurbulentInletK(ub[0], ub[1], ub[2], *in.turbInletKMask, *in.turbInletKInt, dbK);
    }
    else if (in.turbInletKMask && in.turbInletKInt)
    {
        deviceUpdateTurbulentInletK(dbU, *in.turbInletKMask, *in.turbInletKInt, dbK);
    }
    deviceUpdateInletOutlet(dbK, in.bcPhiBnd ? *in.bcPhiBnd : *in.phiBnd);

    assembleTransport(K, st.DkEff, st.gammaKFace, st.gammaKBnd, dm, dbK, k, nut, in.co.sigmaK, in, kBndValues,
                      /*stageTag=*/"k");

    kReactionKernel<<<nBlk(nC), TPB>>>(nC, dm.V.data(), in.rhoCell->data(), st.G.data(), k.data(),
                                       epsilon.data(), st.divU.data(), st.divPhi.data(),
                                       in.boundedK ? 1 : 0,
                                       in.cn ? scalar(0) : in.rDeltaT, rhoOldP, kOld ? kOld->data() : nullptr,
                                       v0P,
                                       K.diag.data(), K.source.data());
    cudaCheck(cudaGetLastError(), "kEpsilon k reaction");
    if (in.cn)
    {
        // fvm::ddt(alpha, rho, k_) under CrankNicolson, "ddt0(rho,k)"
        if (!in.cnDdt0K || !in.kOO || !kOld || !in.rhoOOCell)
            throw std::runtime_error("brae kEpsilon (device): CrankNicolson needs k's ddt0 field, its old-old level and rho's.");
        const DeviceBuffer<scalar>* old[1] = {kOld};
        const DeviceBuffer<scalar>* oo[1] = {in.kOO};
        DeviceBuffer<scalar>* src[1] = {&K.source};
        deviceCnFvmDdt(*in.cn, *in.cnDdt0K, in.rhoCell, in.rhoOldCell ? in.rhoOldCell : in.rhoCell, in.rhoOOCell,
                       1, old, oo, dm.V, K.diag, src, cnMoving ? in.V0 : nullptr, cnMoving ? in.V00 : nullptr,
                       in.cnPatchK);
    }
}


// `fieldName` is not decoration: OpenFOAM's bound() prints the field's name, its pre-bound min, max and
// average whenever the guard fires (bound.C:38-46), and brae printed nothing on either arm. The report
// is recorded in boundStore rather than printed here, because OpenFOAM emits it
// immediately after that field's own "Solving for" line and this driver batches its per-iteration
// output -- see ScalarSolveEntry.
void boundField(
    DeviceBuffer<scalar>& x,
    const DeviceMesh&     dm,
    const DeviceBoundary& db,
    scalar                floorV,
    const char*           fieldName)
{
    const int nC = dm.nCells;
    // BEFORE the clamp, as OpenFOAM does: printing afterwards would report min == floorV every time.
    // The patch values are folded into min/max (but not the average) -- deviceBoundingReport has why.
    // The solve just evaluated this field's patches, so an earlier bound's floor is gone. The constructor's has no solve
    // before it and nothing to clear.
    deviceBoundCapClear(db);
    bool fired = false;
    {
        DeviceBuffer<scalar> bvalReport;
        if (db.n) deviceBCValue(db, x, bvalReport);
        scalar bMin = 0;
        scalar bMax = 0;
        scalar bAvg = 0;
        if (deviceBoundingReport(x, db.n ? &bvalReport : nullptr, floorV, bMin, bMax, bAvg))
        {
            boundStore().push_back({fieldName, bMin, bMax, bAvg});
            fired = true;
        }
    }
    DeviceBuffer<scalar> num, den;
    zeroed(num, nC);
    zeroed(den, nC);
    // The BOUNDARY faces are part of the same average, and they contribute the PATCH value rather than
    // the cell's. Omitting them is not a small error: on a wall-adjacent cell the wall face is a large
    // part of the total area, and bound() fires exactly there.
    DeviceBuffer<scalar> bval;
    if (db.n) deviceBCValue(db, x, bval);
    // D-1: the per-cell gather in OpenFOAM's face order is the default; BRAE_BOUND_SCATTER=1 restores
    // the atomic scatter, which is the control tests/rho_run_to_run_identity.sh runs.
    static const bool scatter = std::getenv("BRAE_BOUND_SCATTER") != nullptr;
    static const bool emptyFaces = std::getenv("BRAE_CONTROL_BOUND_EMPTY") != nullptr;
    if (!scatter)
    {
        boundGatherCellKernel<<<nBlk(nC), TPB>>>(
            nC, dm.ownerStart.data(), dm.nei.data(), dm.owner.data(), dm.losort.data(), dm.losortStart.data(),
            dm.w.data(), dm.magSf.data(), x.data(), floorV,
            db.n ? dm.bndCellStart.data() : nullptr, db.n ? dm.bndPerm.data() : nullptr,
            db.n ? db.magSf.data() : nullptr, db.n ? bval.data() : nullptr,
            db.n && !emptyFaces ? dm.bndIsEmpty.data() : nullptr,
            num.data(), den.data());
        cudaCheck(cudaGetLastError(), "kEpsilon bound gather (cell)");
    }
    else
    {
        boundGatherKernel<<<nBlk(dm.nInternalFaces), TPB>>>(dm.nInternalFaces, dm.owner.data(), dm.nei.data(),
                                                            dm.w.data(), dm.magSf.data(), x.data(), floorV,
                                                            num.data(), den.data());
        cudaCheck(cudaGetLastError(), "kEpsilon bound gather");
        if (db.n)
        {
            boundGatherBndKernel<<<nBlk(db.n), TPB>>>(db.n, dm.bndCell.data(), db.magSf.data(), bval.data(),
                                                      emptyFaces ? nullptr : dm.bndIsEmpty.data(),
                                                      floorV, num.data(), den.data());
            cudaCheck(cudaGetLastError(), "kEpsilon bound gather boundary");
        }
    }

    boundApplyKernel<<<nBlk(nC), TPB>>>(nC, num.data(), den.data(), floorV, x.data());
    cudaCheck(cudaGetLastError(), "kEpsilon bound apply");
    static const bool patchLive = std::getenv("BRAE_CONTROL_BOUND_PATCH_LIVE") != nullptr;
    if (fired && !patchLive) deviceBoundCap(db, bval, floorV);
}


// alphat's boundary after EddyDiffusivity::correctNut: rho_b*nut_b/Prt on every face the caller's mask
// marks -- the wall-function faces with the PATCH's own Prt_ (alphatWallFunctionFvPatchScalarField.C:125,
// operator==(rhow*tnutw/Prt_)) and the assignable (calculated) faces with the model's, which is what
// OpenFOAM's whole-field `alphat_ = rho*nut/Prt_` (EddyDiffusivity.C:38) lands on them. An unmasked face
// (fixedValue) keeps whatever its own condition left there. The mask is built in rhoCreateFields.cu.
__global__ void alphatBndKernel(
    int           nB,
    const label*  __restrict__ mask,
    const scalar* __restrict__ rhoB,
    const scalar* __restrict__ nutB,
    const scalar* __restrict__ prt,
    scalar*       __restrict__ alphatB)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nB || !mask[i]) return;
    const scalar p = prt[i] > scalar(0) ? prt[i] : scalar(0.85);
    alphatB[i] = rhoB[i] * nutB[i] / p;
}


// EddyDiffusivity::correctNut's BOUNDARY half, as a named entry point so the kOmegaSST closure applies
// the SAME mask and the SAME per-face Prt rather than carrying a second copy of the rule.
void alphatBoundary(
    DeviceBuffer<scalar>&       alphatBnd,
    int                         nB,
    const DeviceBuffer<label>&  wallMask,
    const DeviceBuffer<scalar>& rhoBnd,
    const DeviceBuffer<scalar>& nutBnd,
    const DeviceBuffer<scalar>& prtFace)
{
    if (nB <= 0) return;
    alphatBnd.resize(static_cast<std::size_t>(nB));
    alphatBndKernel<<<nBlk(nB), TPB>>>(nB, wallMask.data(), rhoBnd.data(), nutBnd.data(),
                                       prtFace.data(), alphatBnd.data());
    cudaCheck(cudaGetLastError(), "alphat boundary");
}



void correctNut(
    DeviceBuffer<scalar>&       nut,
    DeviceBuffer<scalar>&       nutBnd,
    DeviceBuffer<scalar>*       alphat,
    DeviceBuffer<scalar>*       alphatBnd,
    const DeviceMesh&           dm,
    const DeviceBoundary&       dbK,
    const DeviceBoundary&       dbEps,
    const DeviceWallData&       wall,
    const DeviceBuffer<scalar>& k,
    const DeviceBuffer<scalar>& epsilon,
    const KEpsilonInput&        in,
    const DeviceVectorBoundary* dbU)
{
    const int nC = dm.nCells;

    // nut_ = Cmu*sqr(k_)/epsilon_ on cells.
    deviceNut(k, epsilon, nut, in.co);

    // ...and on the boundary, which OpenFOAM's GeometricField assignment also writes. Reached through
    // the caller's wall-function FACE mask, because the predicate is per face and not per cell.
    {
        const int nB = dbEps.n;
        DeviceBuffer<scalar> kB, eB;
        deviceBCValue(dbK, k, kB);
        deviceBCValue(dbEps, epsilon, eB);
        nutBnd.resize(nB);
        // The WALL FUNCTION's Cmu (nutkWallFunction's y+), not the model's -- the model's Cmu below is for
        // the calculated patches' Cmu*k^2/epsilon, which IS the model's. See KEpsilonCoeffs::CmuWall.
        const scalar Cmu25  = std::pow(in.co.CmuWall, scalar(0.25));
        const scalar yplLam = brae::yPlusLam(in.co.kappa, in.co.E);
        // U at each boundary FACE, for the U-based members of the nut family. Built only when a face
        // actually asks for one -- nutk never reads U, so an all-nutk case pays nothing.
        DeviceBuffer<scalar> uBx, uBy, uBz;
        if (in.nutWfKindBnd && dbU && in.Ux)
        {
            deviceBCValue(dbU->comp[0], *in.Ux, uBx);
            deviceBCValue(dbU->comp[1], *in.Uy, uBy);
            deviceBCValue(dbU->comp[2], *in.Uz, uBz);
        }
        nutBoundaryKernel<<<nBlk(nB), TPB>>>(nB, in.wfBndMask->data(), dm.bndCell.data(),
                                             in.wallYBndFace ? in.wallYBndFace->data() : nullptr,
                                             k.data(), kB.data(), eB.data(), in.nuBndFace->data(),
                                             in.co.Cmu, Cmu25, in.co.kappa, in.co.E, yplLam,
                                             in.nutWfCmu25Bnd  ? in.nutWfCmu25Bnd->data()  : nullptr,
                                             in.nutWfKappaBnd  ? in.nutWfKappaBnd->data()  : nullptr,
                                             in.nutWfEBnd      ? in.nutWfEBnd->data()      : nullptr,
                                             in.nutWfYplLamBnd ? in.nutWfYplLamBnd->data() : nullptr,
                                             in.nutWfKindBnd ? in.nutWfKindBnd->data() : nullptr,
                                             in.Ux ? in.Ux->data() : nullptr,
                                             in.Uy ? in.Uy->data() : nullptr,
                                             in.Uz ? in.Uz->data() : nullptr,
                                             uBx.size() ? uBx.data() : nullptr,
                                             uBy.size() ? uBy.data() : nullptr,
                                             uBz.size() ? uBz.data() : nullptr,
                                             in.nutWfBlendBnd ? in.nutWfBlendBnd->data() : nullptr,
                                             in.nutWfBlendBnd ? in.nutWfBlendNBnd->data() : nullptr,
                                             nutBnd.data());
        cudaCheck(cudaGetLastError(), "kEpsilon nut boundary");
    }

    // EddyDiffusivity::correctNut. Unconditional and whole-field -- NOT inside the wall-patch loop,
    // which is where the host reference used to have it, so that a case with no wall function left the
    // energy equation on a stale alphat with nothing to catch it.
    if (alphat)
    {
        alphat->resize(nC);
        alphatKernel<<<nBlk(nC), TPB>>>(nC, in.rhoCell->data(), nut.data(), in.Prt, alphat->data());
        cudaCheck(cudaGetLastError(), "kEpsilon alphat");
    }

    // ...and the BOUNDARY, which OF writes in the same call (EddyDiffusivity.C:38). Left out until now,
    // so a device-resident alphaEff read whatever 0/alphat shipped -- `value uniform 0` at the walls on
    // both compressible fixtures -- for the whole run, and the wall lost its entire turbulent
    // diffusivity. The HOST path was fixed first (rhoSimpleFoam_cpp.cu, measured 1.0 -> 2.25e-04 against
    // OpenFOAM's own written field); this is its device counterpart.
    if (alphatBnd && in.alphatWallMask && in.alphatPrtFace && in.rhoBndFace)
        alphatBoundary(*alphatBnd, dbEps.n, *in.alphatWallMask, *in.rhoBndFace, nutBnd,
                       *in.alphatPrtFace);
    (void)wall;
}


namespace {

// relax() -> fvOptions.constrain() -> setValues(wall), in OpenFOAM's order (kEpsilon.C:265-267). The k
// equation passes a null wall mask, because kEpsilon.C:286-288 has no boundaryManipulate for it --
// kqRWallFunction is zeroGradient, and constraining k in wall cells the way epsilon is constrained is a
// different equation.
// relax() -> fvOptions.constrain() -> setValues(wall) -> solve, in OpenFOAM's order. The body is
// shared with every other transported scalar (turbulence_transport.cuh); what stays here is reading
// this closure's own solver settings out of KEpsilonInput.
void finishAndSolve(
    PressureMatrix&             M,
    DeviceBuffer<scalar>&       field,
    const DeviceMesh&           dm,
    bool                        relaxEquation,
    scalar                      alpha,
    const DeviceBuffer<label>*  fvoMask,
    const DeviceBuffer<scalar>* fvoVal,
    const DeviceBuffer<label>*  wallMask,
    const DeviceBuffer<scalar>* wallVal,
    const KEpsilonInput&        in,
    scalar&                     residualOut,
    const std::string&          dumpPrefix,
    bool gs,
    DeviceSolverPerf* perfOut,
    // THIS EQUATION'S OWN SOLVER SETTING, or null for k's. `fvMatrix::solve()` looks the dictionary up by
    // FIELD name (fvMatrix.C:1536-1542), so epsilonFinal need not match kFinal -- kEpsilon.C:268 solves
    // epsilon and :288 solves k, each selecting its own entry. ONE builder below still fills `sv` from
    // `in`; the override replaces it wholesale rather than field by field, so the two cannot half-mix.
    const turbulence::SolveControls* ovr = nullptr)
{
    turbulence::SolveControls sv;
    sv.tol         = in.tol;
    sv.relTol      = in.relTol;
    sv.maxIter     = in.maxIter;
    sv.minIter     = in.minIter;
    sv.nSweeps     = in.nSweepsKE;
    sv.gsSymmetric = in.gsSymmetric;
    sv.precon      = in.precon;
    sv.polyDeg     = in.polyDeg;
    sv.gsColour    = in.gsColour;
    sv.colouring   = in.colouring;
    sv.pbicg       = in.pbicgKE;
    turbulence::solveScalarEqn(M, field, dm, relaxEquation, alpha, fvoMask, fvoVal, wallMask, wallVal,
                               ovr ? *ovr : sv, residualOut, dumpPrefix, gs, perfOut, in.cyc);
}

} // namespace


// FP-10: the turbulence pair's two matrices, kept per mesh. Slot 0 is epsilon's (or omega's), slot 1
// k's. They were locals, so their diag/upper/lower came from the device pool on every correct() and the
// Krylov solve had to copy them into its own buffers before capturing a graph against them.
PressureMatrix& turbulenceMatrix(const DeviceMesh& dm, int slot)
{
    static auto& cache = *new std::map<const void*, std::array<PressureMatrix, 2>>();
    return cache[dm.owner.data()][slot];
}

void correct(
    DeviceBuffer<scalar>&       k,
    DeviceBuffer<scalar>&       epsilon,
    DeviceBuffer<scalar>&       nut,
    DeviceBuffer<scalar>&       nutBnd,
    DeviceBuffer<scalar>*       alphat,
    DeviceBuffer<scalar>*       alphatBnd,
    KEpsilonStages&             st,
    const DeviceMesh&           dm,
    const DeviceVectorBoundary& dbU,
    DeviceBoundary&             dbK,
    DeviceBoundary&             dbEps,
    const DeviceWallData&       wall,
    const KEpsilonInput&        in)
{
    // Instrument: BRAE_STAGE_DUMP_DIR=<dir> (+ BRAE_STAGE_DUMP_ITER=n, default 1) writes this call's
    // as-solved epsilon and k systems as plain columns (finishAndSolve), the device twin of the host's
    // captureStages dump in rhoSimpleFoam_cpp.cu. Off unless the variable is set.
    std::string dumpDir;
    if (const char* dd = std::getenv("BRAE_STAGE_DUMP_DIR"))
    {
        static int calls = 0;
        const char* it = std::getenv("BRAE_STAGE_DUMP_ITER");
        if (++calls == (it ? std::atoi(it) : 1)) dumpDir = std::string(dd) + "/";
    }

    // epsilon's PATCH VALUES as OpenFOAM's assembly will read them. A patch field stores its value, and
    // what the gradients in the epsilon assembly see is the value of its LAST evaluate -- the previous
    // solve's correctBoundaryConditions -- except where updateCoeffs assigns one in between, which
    // epsilonWallFunction does on its own faces only (`epf == scalarField(epsilon0, faceCells)`,
    // epsilonWallFunctionFvPatchScalarField.C:168-175). The inlet and outlet keep theirs. This arm
    // holds no stored patch values -- DeviceBoundary evaluates from the cells and its coefficients --
    // so the stored state is reconstructed here, at entry, before this call moves a cell (the wall
    // override) or a coefficient (the turbulent inlet and the flux switch, in assembleEpsEqn): with
    // the previous assembly's coefficients on the cells as that solve left them, it IS the last
    // evaluate. The one thing it cannot reproduce is Foam::bound's boundary pass, which max()es an
    // assignable patch's stored value against the floor instead of re-evaluating it; the two differ
    // only where a boundary-adjacent cell solved below epsilonMin (PORT.md, stage H3.5).
    //
    // Before this the assembly evaluated dbEps live, after the wall override and the coefficient
    // refresh, which is what the host reference did too until stage H3.5 measured it: the
    // limited gradient at squareBendLiq's outlet-layer cells read the corner wall cells' NEW value on
    // the outlet faces, epsilon 1.9e-06 off OpenFOAM at iteration 2.
    DeviceBuffer<scalar> epsBndLast;
    if (dbEps.n) deviceBCValue(dbEps, epsilon, epsBndLast);
    // ...and k's, as the HOST REFERENCE reads them. kEpsilon_cpp.cu refreshes the k patches with
    // updateTurbulentInlet (:620, which only calls setRefValues) and updateFromFlux (:621, the
    // valueFraction), and its gradients then read k.boundary[pi]->value() (divWithScheme, :637) -- the
    // value its k.evaluateBoundary() after the PREVIOUS solve left (:679). This arm stores no patch
    // values, so that value is rebuilt here from the cells and the previous assembly's coefficients,
    // the same reconstruction as epsilon's above (with the same Foam::bound caveat). It evaluated dbK
    // live after the refresh instead, which is the same number only while the inlet's refValue never
    // moves. Measured on squareBendLiq's geometry with a coded massFlowRate 5*(1 + 0.05*t): k 3.2e-08 off
    // OpenFOAM at iteration 2 in the inlet-layer corner cells, 1.2e-04 by iteration 3; the host 4.7e-13.
    DeviceBuffer<scalar> kBndLast;
    if (dbK.n) deviceBCValue(dbK, k, kBndLast);
    // psi.oldTime() for fvm::ddt under Euler: the fields as this call was entered, taken BEFORE the
    // wall override rewrites epsilon's wall cells -- the same point kEpsilon_cpp.cu takes its kOld /
    // epsOld. (OpenFOAM stores the old time at the first non-const access of the new time index,
    // epsilon_.boundaryFieldRef() at kEpsilon.C:246, which precedes the wall function's write.)
    DeviceBuffer<scalar> kOld, epsOld;
    if (in.rDeltaT > scalar(0))
    {
        deviceCopy(kOld, in.kOldIn ? *in.kOldIn : k);
        deviceCopy(epsOld, in.epsOldIn ? *in.epsOldIn : epsilon);
    }

    production(st, dm, dbU, nut, in);
    deviceRefreshWallVelocity(wall, dbU, *in.Ux, *in.Uy, *in.Uz);
    wallTreatment(st, epsilon, dm, wall, k, in);
    if (dbEps.n && in.wfBndMask && in.wfBndMask->size() == static_cast<std::size_t>(dbEps.n))
    {
        turbulence::wallFacesTakeCell(dm, *in.wfBndMask, epsilon, epsBndLast);
    }
    // a cold start's epsilon.oldTime(), created HERE -- after the wall function's write to the wall cells
    // and its patches (KEpsilonInput::epsOldCreated; kEpsilon_cpp.cu does it at the same point)
    if (in.epsOldCreated)
    {
        deviceCopy(*in.epsOldCreated, epsilon);
        if (epsOld.size())
        {
            deviceCopy(epsOld, epsilon);
        }
        if (in.epsOldBndCreated && dbEps.n)
        {
            deviceCopy(*in.epsOldBndCreated, epsBndLast);
        }
    }

    // ---- the epsilon equation ----------------------------------------------------------------
    // Solved FIRST, and the k equation below then reads the epsilon this solve produced. That lag is
    // OpenFOAM's and reversing it is a different algorithm that still converges to something plausible.
    {
        // FP-10: PERSISTENT, so the Krylov solve can point its captured graph at this matrix instead of
        // copying it. At 896,000 cells that copy is the iteration's largest -- upper and lower are 21 MB
        // apiece at 180 us, three per solve -- and the solver takes the direct path only while the
        // addresses it was captured against stay put (device_pcg.cu). Every field here is resized and
        // overwritten by the assembly, as it was when the object was a local.
        PressureMatrix& E = turbulenceMatrix(dm, 0);
        assembleEpsEqn(E, st, dm, dbEps, dbK, epsilon, k, nut, in, dbEps.n ? &epsBndLast : nullptr,
                       epsOld.size() ? &epsOld : nullptr, dbK.n ? &kBndLast : nullptr);
        // + fvOptions(alpha, rho, epsilon_), kEpsilon.C:258: the last term on the right, ahead of relax()
        // ONE PASS PER OPTION, in the list's order: the sum over the list, added the way the host's
        // loop adds it (one diag += V*coeff per option, never V*(sum of coeffs))
        for (const DeviceBuffer<scalar>* sp : in.fvoSpEps)
        {
            if (!sp || sp->size() != static_cast<std::size_t>(dm.nCells))
                throw std::runtime_error("brae kEpsilon (device): fvoSpEps must be one coefficient per cell.");
            fvOptionsSpKernel<<<nBlk(dm.nCells), TPB>>>(dm.nCells, dm.V.data(), sp->data(),
                                                        E.diag.data());
            cudaCheck(cudaGetLastError(), "kEpsilon fvOptions(epsilon)");
        }

        // The wall constraint's VALUE IS THE CURRENT FIELD, not the eps0 array -- OpenFOAM's
        // epsilonWallFunction::manipulateMatrix is
        // `matrix.setValues(patch().faceCells(), patchInternalField())`
        // (epsilonWallFunctionFvPatchScalarField.C:616), and patchInternalField() is epsilon as it
        // stands when the wall pass runs. That matters exactly where an fvOptions constraint has just
        // pinned the same cell: fvMatrix::setValues writes psi as well as the matrix, so OpenFOAM's
        // wall pass READS BACK the constrained value and re-pins the cell to it. Passing the frozen
        // eps0 instead overwrote the constraint -- measured on OpenFOAM's own angledDuct tutorial,
        // whose porous zone pins epsilon to 150 on 8000 cells: OpenFOAM ends with 8000 cells at 150
        // and brae with 6480, the 1520 wall-adjacent ones sitting at the wall value 320.618 instead.
        //
        // wallTreatment has already written eps0 into epsilon for every wall cell, so on a case with no
        // constraint this reads exactly what it read before.
        // epsilonWallFunction IS A fixedValue PATCH in OpenFOAM, so at relax() its faces still carry
        // the laplacian's fixedValue coefficient and the relaxed diagonal is
        // max(|D0 + ic|, sumOff)/alpha - ic, not D0/alpha. See kEpsilon_cpp.cu, where it was found and
        // measured (interFoam RAS/damBreak at relaxation 0.7: epsilon equal to 1e-13 while every
        // residual of its solve sat 1.1e-04 from OpenFOAM's). The rows are the ones setValues pins
        // next, so only normFactor -- and so where the solve stops -- can see it.
        if (in.relaxEquationEps && in.relaxEps > scalar(0) && dbEps.n && in.wfBndMask)
        {
            wallLaplacianCoeffKernel<<<nBlk(dbEps.n), TPB>>>(dbEps.n, in.wfBndMask->data(),
                                                             st.gammaEpsBnd.data(),
                                                             dbEps.deltaCoeffs.data(),
                                                             dbEps.magSf.data(), E.iC.data());
            cudaCheck(cudaGetLastError(), "kEpsilon wall laplacian coefficient");
        }
        finishAndSolve(E, epsilon, dm, in.relaxEquationEps, in.relaxEps,
                       in.fvoEpsMask, in.fvoEpsVal,
                       &st.isWallCell, &epsilon, in, st.epsResidual,
                       dumpDir.empty() ? std::string() : dumpDir + "eps", in.gsEps, &st.epsPerf,
                       in.epsSolve);

        boundField(epsilon, dm, dbEps, in.co.epsilonMin, "epsilon");
    }

    // ---- the k equation ----------------------------------------------------------------------
    {
        PressureMatrix& K = turbulenceMatrix(dm, 1);      // FP-10: persistent, see the epsilon equation
        assembleKEqn(K, st, dm, dbK, dbU, k, epsilon, nut, in, dbK.n ? &kBndLast : nullptr,
                     kOld.size() ? &kOld : nullptr);
        // + fvOptions(alpha, rho, k_), kEpsilon.C:279
        for (const DeviceBuffer<scalar>* sp : in.fvoSpK)   // one pass per option, as for epsilon
        {
            if (!sp || sp->size() != static_cast<std::size_t>(dm.nCells))
                throw std::runtime_error("brae kEpsilon (device): fvoSpK must be one coefficient per cell.");
            fvOptionsSpKernel<<<nBlk(dm.nCells), TPB>>>(dm.nCells, dm.V.data(), sp->data(),
                                                        K.diag.data());
            cudaCheck(cudaGetLastError(), "kEpsilon fvOptions(k)");
        }

        // No wall mask: see finishAndSolve.
        finishAndSolve(K, k, dm, in.relaxEquationK, in.relaxK,
                       in.fvoKMask, in.fvoKVal,
                       nullptr, nullptr, in, st.kResidual,
                       dumpDir.empty() ? std::string() : dumpDir + "k", in.gsK, &st.kPerf,
                       /*ovr=*/nullptr);   // k always takes kFinal, which `in` carries

        boundField(k, dm, dbK, in.co.kMin, "k");
    }

    correctNut(nut, nutBnd, alphat, alphatBnd, dm, dbK, dbEps, wall, k, epsilon, in, &dbU);
}

} // namespace kEpsilonRAS
} // namespace gpu
} // namespace brae
