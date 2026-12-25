#pragma once
// device_scalar_transport.cuh -- the GENERIC scalar-transport solve scaffold, templated on the model Reaction
// functor. Assembles div(phi,f) [+ -Sp(div(phi),f) if bounded] + laplacian(D,f) with the deferred limited/
// linearUpwind/non-orth corrections, adds the model reaction (diag+source), relaxes, applies the eps near-wall
// setValues, couples cyclic/AMI interfaces, solves (BiCGStab or symGaussSeidel), and bounds. Shared by k/epsilon/
// omega/nuTilda today and by energy/species/compressible transport later. Extracted verbatim from device_kepsilon.cu.
#include "device_kepsilon.cuh"    // deviceBoundField + DeviceMesh/DeviceBoundary/DeviceWallData
#include "device_ldu.cuh"
#include "device_dilu.cuh"      // OF DILU preconditioner (null -> Jacobi)
#include "device_pcg.cuh"         // deviceJacobiBiCGStab
#include "device_simple.cuh"      // deviceFold/deviceRelaxDiag/deviceDiv*Coeffs/deviceLinearUpwindCorr/...
#include "device_blas.cuh"
#include <map>
#include <string>
#include <utility>
#include "device_ami.cuh"
#include "device_cyclic.cuh"
#include "device_interface.cuh"   // interfaceAssembleMomentum/OffDiagSum/ZeroWallIfCoeff
#include "device_amg.cuh"         // deviceSymGaussSeidel
#include "device_colour_gauss_seidel.cuh"   // the colour rule's sweep (turbColourRule)
#include "stage_dump.cuh"      // Phase 0 stage harness
#include "device_ddt.cuh"         // ScalarDdt + deviceFvmDdtDiag/Source (transient turbulence)
#include <cuda_runtime.h>
#include <vector>
#include <fstream>
#include <filesystem>
#include <cstdlib>
#include <cstdio>

namespace brae {

// --- scaffold-local helpers (moved from device_kepsilon.cu so the template above sees them) ---
constexpr int TPB = 256;
inline int nBlocks(int n) { return (n + TPB - 1) / TPB; }

// BRAE_MEMX_TURB_RELEASE and _ASM: whether the switch is on, and its line the first time it acts. Both hand a temporary back
// to the pool at its last read; no kernel, argument or sum changes
inline bool memxTurbOn(
    const char* name,
    const char* what)
{
    if (!memx::on(name))
    {
        return false;
    }
    if (memx::announce(name) && memx::state().told.insert(std::string(name) + " acts").second)
    {
        std::printf("brae: memx: %s%s: %s\n",
                    name,
                    memx::how(name),
                    what);
        std::fflush(stdout);
    }
    return true;
}
// OF-style turbulence residual report store; clearTurbulenceReport/turbulenceReport (device_kepsilon.cu) wrap this.
inline std::vector<ScalarSolveEntry>& turbStore() { static std::vector<ScalarSolveEntry> s; return s; }
// ...and the same idiom for Foam::bound's message; see BoundingReport in device_kepsilon.cuh.
inline std::vector<BoundingReport>& boundStore() { static std::vector<BoundingReport> s; return s; }

// The DILU preconditioner every turbulence solve uses, or null for Jacobi. Held here, in the same
// file-scope idiom as turbStore above, rather than threaded through deviceKEpsilonCorrect,
// deviceKOmegaSSTCorrect, deviceSpalartCorrect and deviceEnergyCorrect: it is one object shared by all of
// them (the level schedule depends only on the mesh, and diluUpdate recomputes rD from whichever matrix
// is being solved), so a parameter on four signatures would carry the same pointer four times.
//
// The solver sets it once at construction and it stays put; nothing else writes it.
inline const DeviceDilu*& turbPrecon() { static const DeviceDilu* p = nullptr; return p; }
// ...and the Neumann series' degree when there is no factorisation to carry, set by the same driver at
// the same point (device_pcg.cuh has what it is and why). 1 is plain Jacobi, so an unset driver is
// unchanged. Process-wide for the same reason turbPrecon is: this scaffold is called from closures that
// do not carry the solver controls.
inline int& turbPolyDeg() { static int d = 1; return d; }
// ...and simpleFoam's COLOUR RULE for the transported scalars, set by the same solver at the same point
// (device_simple_foam.cu, colourTurb_): with a colouring here, a smoothSolver solve below sweeps in colour
// order on the GPU (deviceColourGaussSeidelFused) under the field's own stop rule, the call's: its
// tolerance, relTol, maxIter and minIter (ScalarStopRule), nSweeps and smoother. Null is OpenFOAM's own
// order, so an unset driver is unchanged. The rule held ONE maxIter and minIter here for every field it
// took, the tighter maxIter and the larger minIter of k's and omega's entries.
//
// oneSweep is the rule's gate's CONTROL (BRAE_CONTROL_SIMPLE_COLOUR_ONE_SWEEP): every solve the rule
// takes stops after its first block of nSweeps sweeps.
struct TurbColourRule
{
    const DeviceCellColouring* colouring = nullptr;
    bool oneSweep = false;
};
// BRAE_CONTROL_SCALAR_FIXED_CAP=1, the stop-rule gate's CONTROL (tests/simple_turbulence_stop_rule_vs_openfoam.sh):
// OpenFOAM's order and the Krylov solve stop at kUnreadEntryMaxIter with no minIter, whatever the field's entry
// says, as every scalar transport solve did before each field's own maxIter and minIter were handed down.
inline bool scalarFixedCapControl()
{
    static const bool on = std::getenv("BRAE_CONTROL_SCALAR_FIXED_CAP") != nullptr;
    return on;
}
inline TurbColourRule& turbColourRule() { static TurbColourRule r; return r; }
// The folded system of each transported scalar, per mesh and field (deviceSolveScalarTransport has why it
// persists), and whether its last solve was the colour-order sweep -- which gathers the system into scratch
// of its own, where a Krylov solve captures a graph pinned to these addresses (FP-10 there). One store for
// every model's instantiation, so that a driver can hand the swept ones back.
struct ScalarTransportFold
{
    DeviceBuffer<scalar> diag;
    DeviceBuffer<scalar> B;
    bool colourSwept = false;
};
inline std::map<std::pair<const void*, std::string>, ScalarTransportFold>& scalarTransportFolds()
{
    static auto& store = *new std::map<std::pair<const void*, std::string>, ScalarTransportFold>();
    return store;
}
// Hands the mesh's colour-swept folded systems back to the pool until the next solve re-takes them; a system
// a Krylov solve read keeps its addresses for that solve's graph.
inline void deviceScalarTransportFoldRelease(const DeviceMesh& dm)
{
    auto& store = scalarTransportFolds();
    for (auto it = store.begin(); it != store.end();)
    {
        if (it->first.first == dm.owner.data() && it->second.colourSwept) it = store.erase(it);
        else ++it;
    }
}

namespace {
// setValues (eps wall constraint): zero wall-cell off-diagonals + move the known eps0 to the neighbour RHS.
//
// DETERMINISM. This was one kernel, one thread per internal FACE, moving the contribution with
//     if (ow) atomicAdd(&source[n], -lower[f]*eps0[o]);
//     if (nw) atomicAdd(&source[o], -upper[f]*eps0[n]);
// A cell receives one such contribution per constrained face it touches, so the summation order followed
// face scheduling. It is rare -- it only bites a cell in the near-wall band with more than one constrained
// face -- which is exactly what made it hard to see: pitzDaily/kEpsilon came out bit-identical at 1, 5, 8,
// 10 and 15 iterations and differed at 12.
//
// Split into a GATHER over cells (fixed order, no atomics) and a separate zeroing pass over faces. The
// split is required, not cosmetic: the gather must read the ORIGINAL upper/lower, and a single kernel
// cannot order "everyone reads" before "everyone zeroes". Two launches give that ordering for free.
//
// Per cell c the contributions are, in this order:
//   faces where c is OWNER      f in [ownerStart[c], ownerStart[c+1])   ->  -upper[f]*eps0[nei[f]]
//   faces where c is NEIGHBOUR  f = losort[k], k in [losortStart[c], losortStart[c+1])
//                                                                      ->  -lower[f]*eps0[own[f]]
// which is the same set of terms the scatter produced, just accumulated in a fixed sequence.
static __global__
void svGatherKernel(
    int nC,
    const label* __restrict__ own,
    const label* __restrict__ nei,
    const label* __restrict__ ownerStart,
    const label* __restrict__ losort,
    const label* __restrict__ losortStart,
    const label* __restrict__ isW,
    const scalar* __restrict__ eps0,
    const scalar* __restrict__ upper,
    const scalar* __restrict__ lower,
    scalar* __restrict__ source)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC) return;
    scalar s = 0.0;
    for (label f = ownerStart[c]; f < ownerStart[c+1]; ++f)
    {
        const int n = nei[f];
        if (isW[n]) s -= upper[f] * eps0[n];
    }
    for (label k = losortStart[c]; k < losortStart[c+1]; ++k)
    {
        const label f = losort[k];
        const int o = own[f];
        if (isW[o]) s -= lower[f] * eps0[o];
    }
    if (s != 0.0) source[c] += s;
}
// Zeroing pass: independent per face, no accumulation, so it needs no ordering guarantee of its own.
static __global__
void svZeroFaceKernel(
    int nIf,
    const label* __restrict__ own,
    const label* __restrict__ nei,
    const label* __restrict__ isW,
    scalar* __restrict__ upper,
    scalar* __restrict__ lower)
{
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= nIf) return;
    if (isW[own[f]] || isW[nei[f]]) { upper[f] = 0.0; lower[f] = 0.0; }
}


static __global__
void svBndKernel(
    int nB,
    const label* __restrict__ faceCell,
    const label* __restrict__ isW,
    scalar* __restrict__ iC,
    scalar* __restrict__ bC)
{
    const int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi < nB && isW[faceCell[bi]]) { iC[bi] = 0.0; bC[bi] = 0.0; }
}


// useImplicit's faces out of the boundary coefficients the fold adds (implicitOut below)
static __global__
void implicitOutKernel(
    int nB,
    const label* __restrict__ out,
    scalar* __restrict__ iC,
    scalar* __restrict__ bC)
{
    const int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= nB || !out[bi]) return;
    iC[bi] = 0.0;
    bC[bi] = 0.0;
}


static __global__
void wfRelaxICKernel(
    int nB,
    const label* __restrict__ wallFunction,
    const scalar* __restrict__ gamma,
    const scalar* __restrict__ magSf,
    const scalar* __restrict__ deltaCoeffs,
    scalar* __restrict__ iC)
{
    const int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi < nB && wallFunction[bi]) { iC[bi] += gamma[bi] * magSf[bi] * deltaCoeffs[bi]; }
}


static __global__
void svCellKernel(
    int nC,
    const label* __restrict__ isW,
    const scalar* __restrict__ relaxedDiag,
    const scalar* __restrict__ eps0,
    scalar* __restrict__ source)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < nC && isW[c]) source[c] = relaxedDiag[c] * eps0[c];
}
// STATIC, like the two below and every kernel this header defines: twenty-four objects include it, and a
// __global__ without internal linkage is a strong definition in each of them -- a duplicate the moment
// two are linked together. tools/header_odr_audit.py asks this of every function defined in a .cuh.
// shared turbulence-common kernels (effective diffusivity D + OF bound override); used by k/eps + k-omega.
static __global__
void depsKernel(int nC, const scalar* __restrict__ nut, scalar sigma, scalar nu, scalar* __restrict__ D)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < nC) D[c] = nut[c] / sigma + nu;
}


static __global__
// OF epsilonWallFunctionFvPatchScalarField::updateCoeffs(weights), epsilonWallFunction.C:586 --
//     G[celli]       = (1 - w)*G[celli]       + w*G0[celli];
//     epsilon[celli] = (1 - w)*epsilon[celli] + w*epsilon0[celli];
// applied only where w > tolerance_. w is the non-overlap patch's weight, (1 - ACMI mask), and is 1 on
// every ordinary wall -- so this reduces to the plain override everywhere except a partially covered
// cyclicACMI face, which is the only place a wall is a fraction of a wall. `wallW` may be null for a
// caller with no such patches, in which case isW alone decides, exactly as before.
void overrideKernel(
    int nC,
    const label* __restrict__ isW,
    const scalar* __restrict__ G0,
    scalar* __restrict__ eps0,
    scalar* __restrict__ G,
    scalar* __restrict__ eps,
    const scalar* __restrict__ wallW = nullptr)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nC || !isW[c]) return;
    const scalar w = wallW ? wallW[c] : scalar(1);
    const scalar e = (scalar(1) - w)*eps[c] + w*eps0[c];
    G[c]   = (scalar(1) - w)*G[c]   + w*G0[c];
    eps[c] = e;
    // ...AND THE MATRIX CONSTRAINT TAKES THE BLENDED VALUE, not the raw near-wall one.
    // epsilonWallFunctionFvPatchScalarField::manipulateMatrix appends `epsilon[celli]` -- the field
    // updateCoeffs(weights) has just blended -- and hands that to matrix.setValues. brae blended the
    // field but then constrained the matrix to eps0, the UNBLENDED wall value. Identical on an ordinary
    // wall, where w = 1 and the blend is the identity; different on exactly the cells a cyclicACMI
    // partially covers. Measured on oscillatingInletACMI2D: epsilon on those cells was 0.72x OpenFOAM's
    // while the median ACMI cell was already right to 1.7e-07.
    eps0[c] = e;
}
} // anon (scaffold setValues kernels)


// One scalar-transport sub-step of a two-equation RAS correct(): assemble div(phi,f) - laplacian(D,f)
// [- Sp(div(phi),f) if bounded], add the model reaction (diag+source via `reaction`), relax, optionally
// apply the eps near-wall setValues constraint, fold, BiCGStab (loose relTol), bound. Reused by k-omega SST.
template <class Reaction>
void deviceSolveScalarTransport(
    const DeviceMesh& dm,
    const DeviceBoundary& db,
    DeviceBuffer<scalar>& field,
    const char* fieldName,
    const DeviceBuffer<scalar>& D,
    const DeviceBuffer<scalar>& phiInt,
    const DeviceBuffer<scalar>& phiBnd,
    const DeviceBuffer<scalar>& divU,
    bool bounded,
    bool limited,
    bool linearUpwind,
    bool nonOrth,
    scalar twoByk,
    scalar relax,
    const ScalarStopRule& stop,   // the field's own entry: tolerance, relTol, maxIter, minIter
    int keCheckEvery,
    bool useGS,
    Reaction&& reaction,
    const DeviceWallData* wall = nullptr,
    const DeviceBuffer<scalar>* eps0 = nullptr,
    DeviceAMI* ami = nullptr,
    DeviceCyclic* cyc = nullptr,
    const ScalarDdt& ddt = ScalarDdt{},   // transient fvm::ddt(f); default (steady) -> no-op
    const DeviceBuffer<scalar>* DBnd = nullptr,   // per-FACE boundary diffusivity; null -> adjacent-cell value
    // OF `grad(<field>) cellLimited Gauss linear <k>`. 0 = unlimited. The gradient feeds the limitedLinear
    // weight, the linearUpwind deferred correction and the non-orthogonal laplacian correction, so an
    // unlimited gradient on a field the case asked to limit is a different discretisation, not a detail.
    // Only grad(U) was ever honoured; grad(k)/grad(omega)/grad(e) lines were parsed by nothing.
    scalar gradLimitK = 0.0,
    // OF's bound(f, fMin) exists for POSITIVE-DEFINITE quantities: k, epsilon, omega, nuTilda. Every
    // turbulence caller here is one of those, so the default is true. The ENERGY is not: EEqn.H never
    // bounds he, and OF's sensible energy is legitimately NEGATIVE below the reference temperature
    // (air at 298 K has he = -8.59e4 J/kg). Bounding it there replaces the whole field with ~0 and
    // pins T at Cp*Tref/Cv = 417.7 K, which is exactly what NACA0012 did once he was given OF's
    // reference point. Harmless while brae used he = Cv*T > 0 -- which is why it survived this long.
    bool boundPositive = true,
    // fvOptions scalarFixedValueConstraint: OF FixedValueConstraint::constrain -> eqn.setValues(cells, value).
    // Applied BEFORE the wall block, because kEpsilon.C runs fvOptions.constrain(epsEqn) at line 266 and
    // boundaryManipulate (the epsilon wall function's own setValues) at 267 -- so on a cell claimed by both,
    // the WALL FUNCTION wins. Same three kernels; only the mask and the values differ.
    const DeviceBuffer<label>* fvoSetMask = nullptr,
    const DeviceBuffer<scalar>* fvoSetVal = nullptr,
    // OF limitFuncs: a limited scheme on a NON-SCALAR field builds its limiter from one derived scalar
    // (magSqr of the tensor), so every component shares a single per-face limiter -- it is not six
    // independent limiters. Pass that scalar and its gradient here; null means "build it from `field`
    // itself", which is what every scalar caller wants and leaves them byte-for-byte unchanged.
    const DeviceBuffer<scalar>* limField = nullptr,
    const DeviceBuffer<scalar>* limGradX = nullptr,
    const DeviceBuffer<scalar>* limGradY = nullptr,
    const DeviceBuffer<scalar>* limGradZ = nullptr,
    // OF DILU preconditioner for this field's BiCGStab; null keeps Jacobi. LAST in the list so every
    // existing positional call is untouched. The level schedule depends only on the mesh, so ONE
    // instance serves every field -- diluUpdate recomputes rD from the current matrix per solve.
    const DeviceDilu* precon = nullptr,
    // fvSolution solvers/<field>/nSweeps (smoothSolver.C:78, default 1): smoothing sweeps between
    // residual EVALUATIONS, so the stop test is consulted only on a multiple of it and the solve
    // overshoots its relTol by whatever the extra sweeps buy. Trailing, like `precon`, so every existing
    // positional call keeps its behaviour exactly. Meaningful only on the smoothSolver path -- the
    // BiCGStab branch below has no such control, which is OpenFOAM's rule too (nSweeps lives on
    // smoothSolver alone).
    int nSweeps = 1,
    // WHICH GaussSeidel smoother the case named. true = symGaussSeidel (ascending then descending);
    // false = GaussSeidel, whose sweep loop in GaussSeidelSmoother.C is the ascending walk ONLY. They
    // are different smoothers, so the same relTol stops in a different place. Trailing, like nSweeps.
    bool gsSymmetric = true,
    // OpenFOAM's lower bound for THIS field, used by the clamp AND by Foam::bound's message.
    scalar boundFloor = 1e-15,
    // The cellLimited coefficient of gradSchemes `grad(<field>)`, the field's OWN entry, falling back to `default`
    // only when there is none. Two consumers take it: the non-orthogonal laplacian correction (correctedSnGrad.C:
    // 52-55, mesh.gradScheme("grad(" + vf.name() + ')')) and limitedLinear's limiter (LimitedScheme.C:56,
    // fvc::grad(lPhi), and lPhi is the field itself for a scalar). The limiter took the plain Gauss gradient here
    // whatever the entry said. 0 = unlimited. Trailing, so every existing call is unchanged.
    scalar fieldGradLimitK = 0.0,
    // The field's patch values as OpenFOAM's gradient reads them, when they are not this equation's own evaluate:
    // null is deviceBCValue. Trailing, so every existing call is unchanged. See deviceKOmegaSSTCorrect's obv.
    const DeviceBuffer<scalar>* storedBnd = nullptr,
    // laplacianSchemes `limited corrected <psi>`: the non-orthogonal correction capped face by face against the
    // uncorrected snGrad (limitedSnGrad.C:48-58), 0 <= psi < 1, psi = 0 being no correction at all. 1 is `corrected`,
    // the whole correction. Trailing, so every existing call is unchanged; the caller passes its case's lapLimit().
    scalar lapLimit = 1,
    // `grad(<field>)` as the CALLER computed it under the case's own entry (deviceGradOf: leastSquares and/or
    // cellLimited), for its two consumers here, limitedLinear's limiter and the non-orthogonal correction. Null: this
    // function's Gauss gradient, limited by fieldGradLimitK. linearUpwind's correction keeps the gradient its entry
    // names (gx/lgx). Trailing, so every existing call is unchanged.
    const DeviceBuffer<scalar>* fieldGradX = nullptr,
    const DeviceBuffer<scalar>* fieldGradY = nullptr,
    const DeviceBuffer<scalar>* fieldGradZ = nullptr,
    // The BASE scheme of the two gradients above when their entry resolves to leastSquares (leastSquaresGrad.C):
    // luLeastSquares for the gradient linearUpwind names (gradLimitK's), fieldLeastSquares for grad(<field>)
    // (fieldGradLimitK's). Each cellLimited pass then limits the least-squares gradient, as cellLimitedGrad limits
    // what its base scheme returns (cellLimitedGrad.C:86). No coupled interface is carried by the fit, so either is
    // refused beside one. Trailing, so every existing call is unchanged (both Gauss).
    bool luLeastSquares = false,
    bool fieldLeastSquares = false,
    // boundaryManipulate's other patches (fvMatrix.C:1267-1276): the cells of the field's fixedInternalValue patches, held
    // at the field's own values (fixedInternalValueFvPatchField.C:93-101, setValues(faceCells, patchInternalField())). Null:
    // none. Trailing, so every existing call is unchanged.
    const DeviceBuffer<label>* manipMask = nullptr,
    // The boundary faces of the patches whose useImplicit leaves them out of the matrix's boundary diagonal and source at
    // the solve (1 on each, over db's faces): on a single-region solver OpenFOAM's assembly adds no face for them and
    // addBoundaryDiag and addBoundarySource skip them (global patch id -1, fvScalarMatrix.C:189-214, fvMatrix.C:122-221),
    // where fvMatrix::relax, on the matrix as built, still read their internal coefficients (fvMatrix.C:1102-1246).
    // Null: none. Trailing, so every existing call is unchanged.
    const DeviceBuffer<label>* implicitOut = nullptr)
{
    const int nC = dm.nCells;
    static const bool asmRelease = memxTurbOn("BRAE_MEMX_TURB_ASM",
                                              "the scalar transport's temporaries go back to the pool at their last read, "
                                              "before the solve");
    DeviceBuffer<scalar> Df;
    deviceInterpolate(dm, D, Df);
    DeviceBuffer<scalar> aD, aU, aL, lD, lU, lL, luCorr, lapCorr;   // luCorr/lapCorr = linearUpwind / non-orth deferred sources (empty otherwise)
    DeviceBuffer<scalar> gx, gy, gz;         // plain Gauss linear
    DeviceBuffer<scalar> lgx, lgy, lgz;      // the gradient linearUpwind NAMES (limited when that name is cellLimited)
    // ONE GRADIENT CANNOT SERVE ALL THREE. linearUpwind takes the gradient its div entry NAMES
    // (linearUpwind.C: mesh.gradScheme(gradSchemeName_)); the non-orthogonal laplacian correction and
    // limitedLinear's limiter take `grad(<field>)` (fieldGradLimitK below), so on squareBendLiq --
    // linearUpwind naming a limited scheme, no grad(k) entry -- those two are plain Gauss linear. Limiting
    // the shared buffer in place therefore over-limited the other two -- measured on squareBendLiq as a
    // transient nut excursion to 1.5e+01 against OF's 1.4e-03.
    const bool limitLU = (gradLimitK > 0.0) && linearUpwind;
    // ...and `grad(<field>)` itself, which a case can limit as well (the boxy5 UAV: `grad(nuTilda) cellLimited
    // Gauss linear 1`, also what its linearUpwind names). The same limited buffer when the two coefficients
    // agree, a separate one when they do not.
    const bool limitField = (fieldGradLimitK > 0.0) && (nonOrth || limited);
    // the consumers whose entry is leastSquares; the same limited buffer serves both only when their bases agree too
    const bool luLsq = luLeastSquares && linearUpwind;
    const bool fieldLsq = fieldLeastSquares && (nonOrth || limited);
    const bool fieldSharesLU = limitField && limitLU && fieldGradLimitK == gradLimitK && luLsq == fieldLsq;
    // Gauss is built where a consumer takes it, which is every call that names no leastSquares
    const bool gaussTaken = (linearUpwind && !luLsq) || ((nonOrth || limited) && !fieldLsq);
    DeviceBuffer<scalar> ngx, ngy, ngz;      // grad(<field>), when it is limited apart
    DeviceBuffer<scalar> sgx, sgy, sgz;      // the leastSquares gradient, when an entry resolves to it
    if (limited || linearUpwind || nonOrth)
    {
        DeviceBuffer<scalar> bv;
        if (storedBnd) deviceCopy(bv, *storedBnd);
        else           deviceBCValue(db, field, bv);
        if (gaussTaken)
        {
            deviceGaussGrad(dm, field, bv, gx, gy, gz);
            // THE COUPLED FACES, which this gradient never had. deviceGaussGrad sums over the internal and
            // non-coupled boundary faces; a cyclic/AMI/ACMI face is in neither list, so the gradient of k,
            // epsilon, omega, nuTilda and he simply stopped at the interface -- while the MOMENTUM predictor
            // has added them all along. All three consumers below read this buffer: limitedLinear's weight,
            // linearUpwind's deferred correction and the non-orthogonal laplacian correction.
            if (cyc && cyc->n > 0) interfaceAddGrad(*cyc, field, dm.V, gx, gy, gz);
            if (ami && ami->n > 0) interfaceAddGrad(*ami, field, dm.V, gx, gy, gz);
        }
        if (luLsq || fieldLsq)
        {
            if ((cyc && cyc->n > 0) || (ami && ami->n > 0))
            {
                throw std::runtime_error(std::string("brae: grad(") + fieldName + ") or the gradient its linearUpwind names "
                                         "resolves to `leastSquares` on a mesh with a cyclic or cyclicAMI interface, which "
                                         "this transport's least-squares fit does not carry.");
            }
            deviceLeastSquaresGrad(dm, field, bv, sgx, sgy, sgz);
        }
        if (limitLU)
        {
            deviceCopy(lgx, luLsq ? sgx : gx);
            deviceCopy(lgy, luLsq ? sgy : gy);
            deviceCopy(lgz, luLsq ? sgz : gz);
            // ...and the limiter has to see them too: OF's cellLimitedGrad folds a coupled patch's
            // patchNeighbourField into its range and clips the extrapolation to that face. A SCALAR is
            // never rotated across the interface, so the neighbour value is the raw (AMI-interpolated)
            // cell value. See CellLimitInterface and test_cell_limit_interface.
            CellLimitInterface ifs[2];
            int nIfs = 0;
            DeviceBuffer<scalar> cycNbr, amiNbr, empty;
            if (cyc && cyc->n > 0)
            {
                deviceCyclicNbrValue(*cyc, field, empty, empty, empty, 0, cycNbr);
                ifs[nIfs++] = { cyc->n, cyc->ownCell.data(), cycNbr.data(),
                                cyc->dOwnX.data(), cyc->dOwnY.data(), cyc->dOwnZ.data() };
            }
            if (ami && ami->n > 0)
            {
                deviceAmiInterpolate(*ami, field, amiNbr);
                ifs[nIfs++] = { ami->n, ami->ownCell.data(), amiNbr.data(),
                                ami->dOwnX.data(), ami->dOwnY.data(), ami->dOwnZ.data() };
            }
            deviceCellLimitGrad(dm, field, bv, lgx, lgy, lgz, gradLimitK, ifs, nIfs);
        }
        if (limitField && !fieldSharesLU)
        {
            deviceCopy(ngx, fieldLsq ? sgx : gx);
            deviceCopy(ngy, fieldLsq ? sgy : gy);
            deviceCopy(ngz, fieldLsq ? sgz : gz);
            CellLimitInterface ifs[2];
            int nIfs = 0;
            DeviceBuffer<scalar> cycNbr, amiNbr, empty;
            if (cyc && cyc->n > 0)
            {
                deviceCyclicNbrValue(*cyc, field, empty, empty, empty, 0, cycNbr);
                ifs[nIfs++] = { cyc->n, cyc->ownCell.data(), cycNbr.data(),
                                cyc->dOwnX.data(), cyc->dOwnY.data(), cyc->dOwnZ.data() };
            }
            if (ami && ami->n > 0)
            {
                deviceAmiInterpolate(*ami, field, amiNbr);
                ifs[nIfs++] = { ami->n, ami->ownCell.data(), amiNbr.data(),
                                ami->dOwnX.data(), ami->dOwnY.data(), ami->dOwnZ.data() };
            }
            deviceCellLimitGrad(dm, field, bv, ngx, ngy, ngz, fieldGradLimitK, ifs, nIfs);
        }
    }
    const bool fieldGradGiven = fieldGradX && fieldGradY && fieldGradZ;
    if (fieldGradGiven && fieldGradLimitK > scalar(0))
    {
        throw std::runtime_error(std::string("deviceSolveScalarTransport(") + fieldName + "): the caller gave grad(<field>) "
                                 "and a cellLimited coefficient for this function to apply to its own; one or the other.");
    }
    const DeviceBuffer<scalar>& fieldBx = fieldLsq ? sgx : gx;
    const DeviceBuffer<scalar>& fieldBy = fieldLsq ? sgy : gy;
    const DeviceBuffer<scalar>& fieldBz = fieldLsq ? sgz : gz;
    const DeviceBuffer<scalar>& fieldGx = fieldGradGiven ? *fieldGradX : (!limitField ? fieldBx : (fieldSharesLU ? lgx : ngx));
    const DeviceBuffer<scalar>& fieldGy = fieldGradGiven ? *fieldGradY : (!limitField ? fieldBy : (fieldSharesLU ? lgy : ngy));
    const DeviceBuffer<scalar>& fieldGz = fieldGradGiven ? *fieldGradZ : (!limitField ? fieldBz : (fieldSharesLU ? lgz : ngz));
    const bool sharedLim = limField && limGradX && limGradY && limGradZ;
    if (limited)
    {
        deviceDivLimitedCoeffs(dm, phiInt,
                               sharedLim ? *limField  : field,
                               sharedLim ? *limGradX  : fieldGx,
                               sharedLim ? *limGradY  : fieldGy,
                               sharedLim ? *limGradZ  : fieldGz,
                               twoByk, aD, aU, aL);   // Gauss limitedLinear/vanAlbada: implicit limited weight
    }
    else
    {
        deviceDivUpwindCoeffs(dm, phiInt, aD, aU, aL);
        if (linearUpwind)
        {
            // the gradient linearUpwind names: limited, else its base (leastSquares where its entry says so)
            const DeviceBuffer<scalar>& lx = limitLU ? lgx : (luLsq ? sgx : gx);
            const DeviceBuffer<scalar>& ly = limitLU ? lgy : (luLsq ? sgy : gy);
            const DeviceBuffer<scalar>& lz = limitLU ? lgz : (luLsq ? sgz : gz);
            deviceLinearUpwindCorr(dm, phiInt, lx, ly, lz, luCorr);   // Gauss linearUpwind: upwind matrix + deferred corr
            // ...and at the interface, which OF's linearUpwind::correction() reaches through its
            // `if (pSfCorr.coupled())` boundary loop. The momentum predictor has done this since the
            // interface work; the scalar path never did. rotate=false: a scalar is not transformed.
            if (cyc && cyc->n > 0) interfaceAddLinUpwindCorr(*cyc, lx, ly, lz, luCorr);
            if (ami && ami->n > 0) interfaceAddLinUpwindCorr(*ami, lx, ly, lz, luCorr);
        }
    }
    // laplacian "corrected": nonOrthDeltaCoeffs implicit (in deviceLaplacianCoeffs) + corrVec.grad(field) explicit (deviceLaplacianCorr).
    // ...and `uncorrected` takes those coefficients with no correction. MEASURED on pitzDailyTurb from one state, two tight
    // iterations (JUPITER job 2637170): orthogonal's coefficients left epsilon 1.0e-04, k 1.8e-05, nut 2.2e-05 from OpenFOAM
    deviceLaplacianCoeffs(dm, Df, lD, lU, lL, nonOrth || dm.scalarNonOrthCoeffs);
    // CONTROL BRAE_CONTROL_TURB_ASM_EARLY=1: the laplacian's diagonal released before its last read
    static const bool asmEarly = std::getenv("BRAE_CONTROL_TURB_ASM_EARLY") != nullptr;
    if (asmRelease && asmEarly)
    {
        lD.release();
    }
    deviceAxpy(-1.0, lD, aD); deviceAxpy(-1.0, lU, aU); deviceAxpy(-1.0, lL, aL);
    if (asmRelease)
    {
        lD.release();
        lU.release();
        lL.release();
    }
    if (nonOrth && lapLimit < scalar(1))
    {
        // `limited corrected <psi>`, the correction capped face by face, a cyclic face's as a coupled face's
        // (limitedSnGrad.C:48-58). MEASURED: from the Ahmed body's uniform start (snappyHexMesh, 311,172 cells,
        // non-orthogonality 55.5) the unlimited correction under `limited corrected 0.33` put U 1.1e-3 and p 6.7e-4 from
        // OpenFOAM serial after one iteration, 4.4e-13 and 2.6e-12 with the cap (Arrhenius job 5042510).
        if (ami && ami->n > 0)
            throw std::runtime_error(std::string("brae: laplacianSchemes `limited corrected ") + std::to_string(lapLimit)
                                     + "` on " + fieldName + " across a cyclicAMI: the capped correction is not carried on "
                                       "an AMI face; refused rather than run the unlimited one");
        DeviceBuffer<scalar> ffc;
        deviceLaplacianCorrFluxLimited(dm, Df, field, fieldGx, fieldGy, fieldGz, lapLimit, ffc);
        deviceFaceDivSource(dm, ffc, lapCorr);
        // ...a cyclic face's too, but for psi = 0, whose cap is zero there as everywhere: deviceCyclicLapCorrFlux reads 0 as
        // `corrected`, the whole correction
        if (cyc && cyc->n > 0 && lapLimit > scalar(0))
        {
            DeviceBuffer<scalar> ffcIf;
            deviceCyclicLapCorrFlux(*cyc, D, field, fieldGx, fieldGy, fieldGz, lapLimit, nullptr, ffcIf);
            deviceCyclicAddToOwner(*cyc, ffcIf, -1.0, lapCorr);
        }
    }
    else if (nonOrth)
    {
        deviceLaplacianCorr(dm, Df, fieldGx, fieldGy, fieldGz, lapCorr);
        // The interface's own non-orthogonal correction. An AMI face is non-conformal by construction, so
        // its corrVec is NOT small even on a mesh that is orthogonal everywhere else -- the one place a
        // "corrected" laplacian actually has work to do on this fixture.
        if (cyc && cyc->n > 0) interfaceAddLapCorr(*cyc, D, fieldGx, fieldGy, fieldGz, lapCorr);
        if (ami && ami->n > 0) interfaceAddLapCorr(*ami, D, fieldGx, fieldGy, fieldGz, lapCorr);
    }
    if (asmRelease)
    {
        Df.release();
    }
    if (bounded) { DeviceBuffer<scalar> bt; deviceHadamard(bt, divU, dm.V); deviceAxpy(-1.0, bt, aD); }   // -Sp(div(phi),f)
    DeviceBuffer<scalar> src(static_cast<std::size_t>(nC));
    cudaCheck(cudaMemsetAsync(src.data(), 0, nC*sizeof(scalar), cudaStreamPerThread), "src zero");
    // BRAE_DUMP_TERMS=<dir>: every contribution to this field's equation, separately, per cell, per call.
    // A global norm cannot say WHICH term drives a localised excursion -- the deferred linearUpwind source
    // and the reaction production are added to the same RHS and are indistinguishable afterwards. Captured
    // here, before they are folded together.
    DeviceBuffer<scalar> dgConv, dgReact, srcReact;
    const char* termDir = std::getenv("BRAE_DUMP_TERMS");
    if (termDir) { deviceCopy(dgConv, aD); }
    reaction(aD, src);                                            // model reaction: adds to diag + source
    if (termDir)
    {
        deviceCopy(dgReact, aD); deviceCopy(srcReact, src);
        static int callNo = 0;
        const int myCall = callNo++;
        std::error_code tec;
        std::filesystem::create_directories(termDir, tec);
        char fn[512];
        std::snprintf(fn, sizeof fn, "%s/%s_%04d", termDir, fieldName, myCall);
        std::ofstream o(fn);
        o.precision(10);
        const std::vector<scalar> hF = field.host(), hDc = dgConv.host(), hDr = dgReact.host(), hSr = srcReact.host();
        const std::vector<scalar> hLU = luCorr.size()  ? luCorr.host()  : std::vector<scalar>(nC, 0.0);
        const std::vector<scalar> hLC = lapCorr.size() ? lapCorr.host() : std::vector<scalar>(nC, 0.0);
        o << "# cell field diagConvLap diagAfterReact srcReact luCorr lapCorr\n";
        for (int c = 0; c < nC; ++c)
            o << c << ' ' << hF[c] << ' ' << hDc[c] << ' ' << hDr[c] << ' '
              << hSr[c] << ' ' << hLU[c] << ' ' << hLC[c] << '\n';
    }
    if (luCorr.size())  deviceAxpy(-1.0, luCorr, src);           // linearUpwind deferred correction (explicit RHS)
    if (lapCorr.size()) deviceAxpy(-1.0, lapCorr, src);          // non-orth laplacian correction (explicit RHS, mirrors momentum)
    if (asmRelease)
    {
        luCorr.release();
        lapCorr.release();
    }
    DeviceBuffer<scalar> aIC, aBC, lIC, lBC; deviceBCDivCoeffs(db, phiBnd, aIC, aBC);
    // OF evaluates the laplacian coefficient with the PATCH diffusivity (gamma.boundaryField()), not the
    // adjacent cell's. They coincide for a zeroGradient wall (no flux anyway) but not at a fixedValue one,
    // which is where a wall function puts its whole effect -- so the energy equation supplies DBnd.
    if (DBnd && DBnd->size()) deviceBCLaplacianCoeffsFace(db, *DBnd, lIC, lBC);
    else                      deviceBCLaplacianCoeffs(db, D, lIC, lBC);
    deviceAxpy(-1.0, lIC, aIC); deviceAxpy(-1.0, lBC, aBC);
    if (asmRelease)
    {
        lIC.release();
        lBC.release();
    }
    // ...and the OFF-DIAGONALS and BOUNDARY coefficients, which the per-cell columns do not carry.
    // internalCoeffs never enters the diagonal here -- it is folded in at solve time -- so a wrong
    // boundary diffusivity leaves every column above intact. Added when the mirror SST closure
    // matched this one on all of them and still solved to a different omega.
    // ON REQUEST ONLY (BRAE_TURB_COEFF_NORMS=1): the norms are taken on the host from a pageable copy of
    // both off-diagonals, every solve. On the boxy5 UAV's 4.94 M cells (25.96 M internal faces, H100)
    // that was a 415 MB download and a single-core pass per iteration, inside a 720 ms turbulence phase;
    // no test reads the line.
    static const bool coeffNorms = std::getenv("BRAE_TURB_COEFF_NORMS") != nullptr;
    if (coeffNorms)
    {
        auto l2 = [](const DeviceBuffer<scalar>& b)
        {
            if (!b.size()) return double(0);
            const std::vector<scalar> h = b.host();
            double s2 = 0; for (scalar v : h) s2 += double(v) * double(v);
            return std::sqrt(s2);
        };
        std::printf("  [legacy] %-5s |upper| %.10g  |lower| %.10g  |iC| %.10g  |bC| %.10g\n",
                    fieldName, l2(aU), l2(aL), l2(aIC), l2(aBC));
    }

    // interface (cyclic/cyclicAMI) coupling: fold div(phi,f) - laplacian(D,f) at the interface into the diagonal and
    // set the off-diagonal ifCoeff. A scalar is invariant under the cyclic transform (no rotation of the value), so the
    // translational momentum assembly + a plain weighted off-diagonal apply even for a ROTATIONAL interface.
    //
    // ...WITH THE SCHEME'S OWN FACE WEIGHT, not upwind's. `limited` means the case named a TVD scheme for
    // div(phi,f) -- the SST and pipeCyclic tutorials all say `bounded Gauss limitedLinear 1` on k,
    // epsilon, omega and nuTilda -- and OpenFOAM limits a coupled face exactly as it limits an internal
    // one. Assembling the interface upwind regardless is the same defect the momentum predictor carried,
    // reaching every turbulence scalar through this one call. Null for upwind and linearUpwind, whose
    // matrix IS upwind's.
    DeviceBuffer<scalar> ifWsch;
    // A MESH WITH BOTH A CYCLIC AND AN AMI (a cyclicPeriodicAMI's periodicPatch is a cyclic) assembles, relaxes and solves
    // across both, as OpenFOAM's matrix carries every coupled patch: the AMI's alone were taken and the cyclic's faces had
    // no coefficient at all. CONTROL BRAE_CONTROL_CYCLIC_AMI_ONE_INTERFACE=1: the AMI's alone, as before.
    static const bool oneInterface = std::getenv("BRAE_CONTROL_CYCLIC_AMI_ONE_INTERFACE") != nullptr;
    const bool bothIf = ami && ami->n && cyc && cyc->n && !oneInterface;
    DeviceBuffer<scalar> cycWsch;
    if (limited)
    {
        const DeviceBuffer<scalar>& lf = sharedLim ? *limField : field;
        const DeviceBuffer<scalar>& lx = sharedLim ? *limGradX : gx;
        const DeviceBuffer<scalar>& ly = sharedLim ? *limGradY : gy;
        const DeviceBuffer<scalar>& lz = sharedLim ? *limGradZ : gz;
        if (ami && ami->n)      deviceAmiLimitedWeights(*ami, lf, lx, ly, lz, twoByk, ifWsch);
        else if (cyc && cyc->n) deviceCyclicLimitedWeights(*cyc, lf, lx, ly, lz, twoByk, ifWsch);
        if (bothIf)
        {
            deviceCyclicLimitedWeights(*cyc, lf, lx, ly, lz, twoByk, cycWsch);
        }
    }
    // no gradient is read past the interface weights
    if (asmRelease)
    {
        for (DeviceBuffer<scalar>* g : {&gx, &gy, &gz, &lgx, &lgy, &lgz, &ngx, &ngy, &ngz, &sgx, &sgy, &sgz})
        {
            g->release();
        }
    }
    const DeviceBuffer<scalar>* ifW = ifWsch.size() ? &ifWsch : nullptr;
    DeviceBuffer<scalar> ifSumOff;
    if (ami && ami->n) { interfaceAssembleMomentum(*ami, D, aD, ifW);
        ifSumOff.copyFrom(std::vector<scalar>(nC, 0.0)); interfaceOffDiagSum(*ami, ifSumOff); }
    else if (cyc && cyc->n) { interfaceAssembleMomentum(*cyc, D, aD, ifW);
        ifSumOff.copyFrom(std::vector<scalar>(nC, 0.0)); interfaceOffDiagSum(*cyc, ifSumOff); }
    if (bothIf)
    {
        interfaceAssembleMomentum(*cyc, D, aD, cycWsch.size() ? &cycWsch : nullptr);
        interfaceOffDiagSum(*cyc, ifSumOff);
    }
    if (asmRelease)
    {
        ifWsch.release();
        cycWsch.release();
    }
    // implicit fvm::ddt(f) (URANS transient turbulence): the diagonal into the assembled aD (BEFORE relax = OF assembles
    // ddt into the eqn then relaxes), the source (old-time) into src. steady (ddt.c.active==false) -> exact no-op, so this
    // stays byte-for-byte the steady scalar transport. rho=1 (incompressible). Matches the momentum ddt wiring.
    deviceFvmDdtDiag(dm.V, ddt.c, 1.0, aD);
    if (ddt.old) { DeviceBuffer<scalar> e2; deviceFvmDdtSource(ddt.V0 ? *ddt.V0 : dm.V, ddt.c, 1.0, *ddt.old, ddt.old2 ? *ddt.old2 : e2, src, ddt.ddt0, ddt.V00); }
    // implicitOut's faces leave aIC and aBC after the relaxation, which reads them as OpenFOAM's does (before the fold,
    // below). CONTROL BRAE_CONTROL_USE_IMPLICIT_BEFORE_RELAX=1: they leave before it, so the relaxation never sees them
    static const bool implicitBeforeRelax = std::getenv("BRAE_CONTROL_USE_IMPLICIT_BEFORE_RELAX") != nullptr;
    const bool implicitGiven = implicitOut && implicitOut->size();
    if (implicitGiven && (implicitOut->size() != static_cast<std::size_t>(db.n) || aIC.size() != implicitOut->size()))
    {
        throw std::runtime_error(std::string("deviceSolveScalarTransport(") + fieldName + "): the useImplicit faces cover "
                                 + std::to_string(implicitOut->size()) + " boundary faces, the field's boundary "
                                 + std::to_string(db.n) + ".");
    }
    if (implicitGiven && implicitBeforeRelax)
    {
        implicitOutKernel<<<nBlocks(db.n), TPB>>>(
            db.n,
            implicitOut->data(),
            aIC.data(),
            aBC.data());
        cudaCheck(cudaGetLastError(), "useImplicit faces out (before the relaxation)");
    }
    DeviceBuffer<scalar> aRD, aDelta;
    if (relax > scalar(0))
    {
        // A wall function's face is a fixedValue in OpenFOAM (omegaWallFunctionFvPatchScalarField.H) and carries zeroGradient's slots here, so its laplacian
        // coefficient is missing from aIC. setValues cuts it from the cell below, so nothing but this relax reads it: fvMatrix::relax adds it and takes
        // it off around the division, which leaves the wall row's diagonal, and so the normalised residual, 0.16 to 0.42% from OpenFOAM's with the fields exact.
        // MEASURED (pitzDailySST, jobs 4845099, 4845295): row 1 7.2845e-06 against 7.2951e-06, all 472 wall rows, no other row.
        DeviceBuffer<scalar> wfIC, wfICmag;
        static const bool wfNorm = std::getenv("BRAE_CONTROL_WALL_ROW_NORM") == nullptr;
        if (wall && eps0 && wfNorm && db.n)
        {
            deviceCopy(wfIC, aIC);
            const DeviceBuffer<scalar>* gammaB = (DBnd && DBnd->size()) ? DBnd : nullptr;
            DeviceBuffer<scalar> gammaCell;
            if (!gammaB)
            {
                deviceOwnerGather(dm, D, gammaCell);
            }
            wfRelaxICKernel<<<nBlocks(db.n), TPB>>>(db.n, db.wallFunctionMask.data(), gammaB ? gammaB->data() : gammaCell.data(), db.magSf.data(), db.deltaCoeffs.data(), wfIC.data());
            cudaCheck(cudaGetLastError(), "wall function relax coefficient");
            deviceCmptMaxMag3(wfIC, wfIC, wfIC, wfICmag);
        }
        deviceRelaxDiag(deviceLduView(dm, aD, aU, aL), dm, aIC, relax, aRD, aDelta,
                        ifSumOff.size() ? ifSumOff.data() : nullptr,
                        wfICmag.size() ? wfICmag.data() : nullptr,
                        wfIC.size() ? wfIC.data() : nullptr);
        DeviceBuffer<scalar> t;
        deviceHadamard(t, aDelta, field);
        deviceAxpy(1.0, t, src);
    }
    else
    {
        // fvMatrix::relax(alpha) returns without touching the matrix for alpha <= 0 (fvMatrix.C:
        // `if (alpha <= 0) return;`) -- the case named no factor for this equation, which is what
        // scalarTransport's relaxEquation() yields for an unnamed tracer. relaxKernel divides by
        // alpha, so it must not run at all; the diagonal is used as assembled (item 15c). No caller
        // passed alpha <= 0 before this branch existed, so nothing else moves.
        deviceCopy(aRD, aD);
    }
    if (asmRelease)
    {
        aD.release();
        aDelta.release();
        ifSumOff.release();
    }
    if (fvoSetMask && fvoSetVal)   // fvOptions scalarFixedValueConstraint (OF: before boundaryManipulate)
    {
        svGatherKernel<<<nBlocks(nC), TPB>>>(nC, dm.owner.data(), dm.nei.data(), dm.ownerStart.data(),
                                            dm.losort.data(), dm.losortStart.data(), fvoSetMask->data(), fvoSetVal->data(),
                                            aU.data(), aL.data(), src.data());
        svZeroFaceKernel<<<nBlocks(dm.nInternalFaces), TPB>>>(dm.nInternalFaces, dm.owner.data(), dm.nei.data(), fvoSetMask->data(), aU.data(), aL.data());
        svBndKernel<<<nBlocks(dm.nBndFaces), TPB>>>(dm.nBndFaces, dm.bndCell.data(), fvoSetMask->data(), aIC.data(), aBC.data());
        svCellKernel<<<nBlocks(nC), TPB>>>(nC, fvoSetMask->data(), aRD.data(), fvoSetVal->data(), src.data());
        cudaCheck(cudaGetLastError(), "fvOptionsSetValues");
    }
        if (wall && eps0)   // eps near-wall setValues constraint (k has none)
    {
        svGatherKernel<<<nBlocks(nC), TPB>>>(nC, dm.owner.data(), dm.nei.data(), dm.ownerStart.data(),
                                            dm.losort.data(), dm.losortStart.data(), wall->isWallCell.data(), eps0->data(),
                                            aU.data(), aL.data(), src.data());
        svZeroFaceKernel<<<nBlocks(dm.nInternalFaces), TPB>>>(dm.nInternalFaces, dm.owner.data(), dm.nei.data(), wall->isWallCell.data(), aU.data(), aL.data());
        svBndKernel<<<nBlocks(dm.nBndFaces), TPB>>>(dm.nBndFaces, dm.bndCell.data(), wall->isWallCell.data(), aIC.data(), aBC.data());
        svCellKernel<<<nBlocks(nC), TPB>>>(nC, wall->isWallCell.data(), aRD.data(), eps0->data(), src.data());
        if (ami && ami->n) interfaceZeroWallIfCoeff(*ami, wall->isWallCell);   // wall/interface cells: don't perturb the fixed eps
        if (cyc && cyc->n) interfaceZeroWallIfCoeff(*cyc, wall->isWallCell);
        cudaCheck(cudaGetLastError(), "setValues");
    }
    // fixedInternalValue's setValues, after the wall block. On a cell both claim the two values are one: the wall function
    // wrote its value into the field before the assembly (the override above this function), and this takes the field.
    if (manipMask && manipMask->size() == static_cast<std::size_t>(nC))
    {
        svGatherKernel<<<nBlocks(nC), TPB>>>(nC, dm.owner.data(), dm.nei.data(), dm.ownerStart.data(),
                                            dm.losort.data(), dm.losortStart.data(), manipMask->data(), field.data(),
                                            aU.data(), aL.data(), src.data());
        svZeroFaceKernel<<<nBlocks(dm.nInternalFaces), TPB>>>(dm.nInternalFaces, dm.owner.data(), dm.nei.data(),
                                                              manipMask->data(), aU.data(), aL.data());
        svBndKernel<<<nBlocks(dm.nBndFaces), TPB>>>(dm.nBndFaces, dm.bndCell.data(), manipMask->data(), aIC.data(),
                                                    aBC.data());
        svCellKernel<<<nBlocks(nC), TPB>>>(nC, manipMask->data(), aRD.data(), field.data(), src.data());
        if (ami && ami->n)
        {
            interfaceZeroWallIfCoeff(*ami, *manipMask);
        }
        if (cyc && cyc->n)
        {
            interfaceZeroWallIfCoeff(*cyc, *manipMask);
        }
        cudaCheck(cudaGetLastError(), "fixedInternalValue setValues");
    }
    // useImplicit: the patches out of the boundary diagonal and source the fold adds, as addBoundaryDiag and
    // addBoundarySource leave them at the solve (fvScalarMatrix.C:210-214, fvMatrix.C:122-221: global patch id -1), after
    // the relaxation above has read their internal coefficients. So such a cell's solved diagonal is the relaxed one
    // less its ic (fvMatrix.C:1150, :1215, :1238, nothing adds it back) and its source carries that in (D - D0)*psi
    // (:1245): aRD and aDelta as deviceRelaxDiag left them, the fold adding 0 on these faces
    if (implicitGiven && !implicitBeforeRelax)
    {
        implicitOutKernel<<<nBlocks(db.n), TPB>>>(
            db.n,
            implicitOut->data(),
            aIC.data(),
            aBC.data());
        cudaCheck(cudaGetLastError(), "useImplicit faces out");
    }
    // FP-10: THE FOLDED SYSTEM IS PERSISTENT, per mesh and per field. It was two locals, so the view the
    // Krylov solve is handed carried a fresh diagonal and right-hand side on every call, and the solve
    // had to copy the matrix into its own buffers before capturing a graph against them -- at 896,000
    // cells the largest copy in the iteration. With these stable the solver takes its direct path
    // (device_pcg.cu) and the copy does not happen. deviceFold resizes and overwrites both.
    ScalarTransportFold& folded = scalarTransportFolds()[{dm.owner.data(), std::string(fieldName)}];
    DeviceBuffer<scalar>& diagC = folded.diag;
    DeviceBuffer<scalar>& B = folded.B;
    deviceFold(dm, aRD, src, aIC, aBC, diagC, B);
    // past the fold the solve reads the folded system and the off-diagonals alone
    if (asmRelease)
    {
        aRD.release();
        src.release();
        aIC.release();
        aBC.release();
    }
    // Stage harness: the assembled system for this transported scalar, at its first assembly only.
    if (stageDumpActive() && stageDumpFirstOnly((std::string("xport-") + fieldName).c_str()))
    {
        stageDump(std::string("stage_") + fieldName + "D",   diagC);
        stageDump(std::string("stage_") + fieldName + "Src", B);
        stageDump(std::string("stage_") + fieldName + "Diff", D);
        stageDump(std::string("stage_") + fieldName + "Psi",  field);
    }
    const DeviceLduView sv = bothIf
        ? deviceLduViewCyclicAmi(dm, diagC, aU, aL, cyc->n, cyc->ownCell.data(), cyc->nbrCell.data(), cyc->ifCoeff.data(),
                                 ami->n, ami->ownCell.data(), ami->off.data(), ami->nbrCell.data(), ami->weight.data(),
                                 ami->ifCoeff.data())
        : (ami && ami->n)
        ? deviceLduViewAmi(dm, diagC, aU, aL, ami->n, ami->ownCell.data(), ami->off.data(), ami->nbrCell.data(), ami->weight.data(), ami->ifCoeff.data())
        : (cyc && cyc->n)
          ? deviceLduViewCyclic(dm, diagC, aU, aL, cyc->n, cyc->ownCell.data(), cyc->nbrCell.data(), cyc->ifCoeff.data())
          : deviceLduView(dm, diagC, aU, aL);
    // Linear solver SELECTED FROM fvSolution like OF (solvers.<field>: solver smoothSolver; smoother symGaussSeidel
    // -> useGS, set by the caller from the dict). BRAE_SCALAR_GS overrides for debugging (=0 force off, !=0 force on).
    // A coupled pair (cyclic, cyclicAMI) is carried by OpenFOAM's sweep, its term on the right-hand side at the top of
    // every sweep (deviceSymGaussSeidel); the colour sweep does not carry it, so a coupled mesh sweeps in OpenFOAM's
    // order. This took BiCGStab on such a mesh, the case's smoother substituted: rotatingFanInRoom's omega was 7% off
    // OpenFOAM's after one step in the cells along AMI2 (Arrhenius 6895528). CONTROL BRAE_CONTROL_INTERFACE_GS_
    // BICGSTAB=1: BiCGStab on a coupled mesh, as before.
    bool wantGS = useGS;
    if (const char* e = std::getenv("BRAE_SCALAR_GS")) wantGS = (std::atoi(e) != 0);
    const bool coupledPair = (ami && ami->n) || (cyc && cyc->n);
    static const bool interfaceBicgstab = std::getenv("BRAE_CONTROL_INTERFACE_GS_BICGSTAB") != nullptr;
    const bool gs = wantGS && !(coupledPair && interfaceBicgstab);
    // OF lduMatrix::solver::normFactor, NOT sum|b|.
    //
    //     sumA   = row sums of A            (matrix_.sumA(...))
    //     xRef   = average(psi)             (gAverage(psi))
    //     normF  = sum(|A.psi - sumA*xRef| + |b - sumA*xRef|) + small
    //
    // This scales EVERY residual the solver reports and tests, so getting it wrong changes what the
    // absolute `tolerance` means (relTol is a ratio and cancels it, but `tol` does not) and makes brae's
    // "Solving for epsilon" lines incomparable with OF's. brae already had the correct formula in
    // pcg.cu, gamg.cu and parallel_pbicgstab.cuh -- this path alone used sum|b|, which for the epsilon
    // equation is dominated by the production source and the near-wall setValues rows and so runs far
    // larger than OF's, making the normalised residual look converged sooner than it is.
    //
    // sumA comes from A applied to a field of ones, which is the row sum by definition, so the interface
    // off-diagonals are included exactly as deviceAmul accounts for them -- no second traversal to keep
    // in step with the LDU layout.
    // Item 66: the same three reductions and the same operations (the divide by n, the sumA*xRef scale,
    // the two sums, (n1 + n2) + 1e-20) stay on the device in deviceNormFactorInto, and the solvers
    // divide by the result there; the host never reads it. BRAE_NORMFACTOR_HOST=1 keeps the previous
    // host arithmetic below, the identity gate's other arm.
    DeviceBuffer<scalar> dnf;
    scalar normF = scalar(1);
    if (stop.noNorm)
    {
        // `norm none` on the field's entry: normFactor 1 (lduMatrixSolver.C:246-249)
        dnf.copyFrom(std::vector<scalar>{normF});
    }
    else if (normFactorOnHost())
    {
        normF = [&]{
            const int n = static_cast<int>(field.size());
            if (n == 0) return scalar(1);
            DeviceBuffer<scalar> sumA, Apsi, t, w;
            const DeviceBuffer<scalar>& ones = deviceOnes(n);
            deviceAmul(sv, ones, sumA);                     // sumA = A * 1 = row sums
            deviceAmul(sv, field, Apsi);                    // A.psi
            const scalar xRef = deviceDot(field, ones) / static_cast<scalar>(n);
            deviceCopy(t, sumA);
            deviceScale(t, xRef);                           // t = sumA*xRef
            deviceCopy(w, Apsi); deviceAxpy(-1.0, t, w);    // w = A.psi - t
            scalar nf = deviceSumMag(w);
            deviceCopy(w, B);    deviceAxpy(-1.0, t, w);    // w = b - t
            nf += deviceSumMag(w);                          // sum|..| + sum|..| == sum(|..|+|..|)
            return nf + scalar(1e-20);                      // solverPerformance::small_
        }();
        dnf.resize(1);
        cudaMemcpyAsync(dnf.data(), &normF, sizeof(scalar), cudaMemcpyHostToDevice, cudaStreamPerThread);
    }
    else
    {
        deviceNormFactorInto(sv, field, B, deviceOnes(static_cast<int>(field.size())), dnf);
    }
    DeviceSolverPerf perf;                                        // OF-style report: init/final/nIter for this scalar
    // The PER-CELL residual of this transport equation, r = B - A*psi, before the solve moves anything.
    // Same instrument as the momentum one: a global initial residual says a scalar equation disagrees
    // with OpenFOAM's converged state but never WHERE, and every defect found in this port was found by
    // splitting a residual by region. Named by field so k, epsilon, omega, nuTilda, ReThetat and
    // gammaInt each get their own.
    if (stageDumpActive() && stageDumpFirstOnly((std::string("resid_") + fieldName).c_str()))
    {
        DeviceBuffer<scalar> Apsi, r;
        deviceAmul(sv, field, Apsi);
        deviceCopy(r, B);
        deviceAxpy(-1.0, Apsi, r);
        stageDump(std::string("stage_resid_") + fieldName, r);
        stageDump(std::string("stage_resid_") + fieldName + "_normFactor",
                  std::vector<scalar>(1, normFactorOnHost() ? normF : deviceReadScalar(dnf.data())));
    }
    // The smoothSolver the case asked for, algorithm included: OpenFOAM's own sweep, level-scheduled
    // (device_sym_gauss_seidel.cuh), symmetric or ascending-only as the `smoother` entry names.
    const TurbColourRule& colourRule = turbColourRule();
    folded.colourSwept = gs && colourRule.colouring && !coupledPair;
    const bool fixedCap = scalarFixedCapControl();
    const int maxIter = fixedCap ? kUnreadEntryMaxIter : stop.maxIter;
    const int minIter = fixedCap ? 0 : stop.minIter;
    if (gs && colourRule.colouring && !coupledPair)
    {
        GSFusedComponent one;
        one.A = &sv;
        one.b = &B;
        one.psi = &field;
        one.normFactor = 1.0;
        one.dNormFactor = dnf.data();
        deviceColourGaussSeidelFused(1,
                                     &one,
                                     *colourRule.colouring,
                                     stop.tol,
                                     stop.relTol,
                                     colourRule.oneSweep ? 1 : stop.maxIter,
                                     stop.minIter,
                                     nSweeps,
                                     gsSymmetric,
                                     &perf);
    }
    else if (gs) deviceSymGaussSeidel(sv, B, field, dnf.data(), stop.tol, stop.relTol, maxIter, &perf, minIter, nSweeps,
                                      gsSymmetric);
    // DILU when the case asks for it, Jacobi otherwise. NOT a cost choice: both reach the requested
    // relTol, but they stop in different places -- on turbulentFlatPlate:kEpsilon OpenFOAM's DILU solve
    // lands at a median 0.0064 of the initial residual against brae's Jacobi 0.0726, and that gap leaves
    // k and epsilon mutually inconsistent enough to diverge. See DeviceSimpleControls::diluKE.
    else
    {
        const DeviceDilu* pc = precon ? precon : turbPrecon();
        perf = deviceJacobiBiCGStab(sv, B, field, dnf.data(), stop.tol, stop.relTol, maxIter, keCheckEvery, minIter,
                                    (pc && pc->valid) ? pc : nullptr, /*amg=*/nullptr,
                                    (pc && pc->valid) ? 1 : turbPolyDeg());
    }
    turbStore().push_back({fieldName, perf});                    // record for the "Solving for <field>" line
    // This IS the per-iteration bound on the incompressible path -- the models' own deviceBoundField
    // calls there are the validate()-time ones -- so it is where Foam::bound's message comes from, and
    // it needs the floor OpenFOAM uses for THIS field. That is 1e-15 for k, epsilon and omega but ZERO
    // for nuTilda, ReThetat and gammaInt (SpalartAllmarasBase.C:487, kOmegaSSTLM.C:548 and :585); the
    // floor was hardcoded here, which bounded those three against 1e-15 instead of 0 and would now also
    // print a line OpenFOAM does not. A false diagnostic is worse than a missing one.
    if (boundPositive) deviceBoundField(dm, field, boundFloor, fieldName, &db);
}

} // namespace brae
