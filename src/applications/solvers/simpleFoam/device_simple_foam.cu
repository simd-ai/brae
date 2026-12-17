// Out-of-line definitions of brae::DeviceSimpleSolver, moved from device_simple_foam.cuh so brae_core compiles the
// SIMPLE solver bodies ONCE (every consumer TU used to re-parse ~1000 lines of inline CUDA). Bodies are verbatim;
// the class declaration (members + method signatures) stays in the header. Prerequisite for the PIMPLE solver,
// which reuses solveMomentumPredictor / correctPressureVelocity / correctTurbulence under a transient loop.
#include <functional>
#include "les_delta_cpp.cuh"   // cubeRootVol (3-D and 2-D) for the device LES width
#include "device_simple_foam.cuh"
#include "swept_volume.cuh"   // meshPhi + makeRelative (OF fvcMeshPhi)
#include "device_scalar_transport.cuh"   // deviceSolveScalarTransport: shared with k/epsilon/omega/energy
#include "device_deshybrid.cuh"   // DEShybrid: per-face blend of linear and linearUpwind (DES sensor)
#include "device_maxwell.cuh"   // Maxwell viscoelastic stress (laminar { model Maxwell; })
#include "fan_pressure.cuh"   // applyFixedMean: OF fixedMeanFvPatchField, shared with its test
#include "mapped_patch_sampling.cuh"   // the mapped family's samplers and laws, shared with rhoCentralFoam
#include "transport_model.cuh"   // transportAlpha: alpha_w of alphat's thermal conditions, as deviceAlphaEffBoundary forms it
#include "liquid_thermo.cuh"   // thermoCpOf: Cp(p_w, T_w) of convectiveHeatTransfer
#include "brae_notice.cuh"   // never drop an input silently (the ddtCorr scheme gate)
#include "stage_dump.cuh"   // Phase 0 stage harness (cudafoam/rhosimplefoam-restage-plan.md)
#include "linear_solver_setup.cuh"   // noticeNuTildaCaseOrder: the colour rule owns nuTilda's line when asked
#include "foam_dict.cuh"   // compileFoamRegex: PIMPLE residualControl's patterns
#include <chrono>
#include <cstring>   // std::strcmp: the limited laplacian control's site
#include <algorithm>
#include <regex>
#include <sstream>   // setAdvectiveDdtScheme: the first token of a ddt entry
#include <iomanip>   // pressureFamilyStateEntries: the state at 17 digits

namespace brae {

namespace {
// kLowReWallFunction's updateCoeffs on each of its faces (kLowReWallFunctionFvPatchScalarField.C:156-192, kLowReWallValue):
// k's patch value from the face cell's k, y and nu_w, written where the fixedValue's value lives (refValue) and, when the
// closure reads stored patch values for its gradients, there too (kEqn's gradients read the new value)
__global__
void kLowReWallKernel(
    int n,
    const label* __restrict__ face,
    const KLowReWallCase* __restrict__ co,
    const scalar* __restrict__ y,
    const label* __restrict__ faceCell,
    const scalar* __restrict__ k,
    scalar nu,
    const scalar* __restrict__ nuBnd,
    scalar* __restrict__ refValue,
    scalar* __restrict__ stored)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const label f = face[i];
    const scalar nuw = nuBnd ? nuBnd[f] : nu;
    const scalar kw = kLowReWallValue(co[i], k[faceCell[f]], y[i], nuw);
    refValue[f] = kw;
    if (stored)
    {
        stored[f] = kw;
    }
}

// nutkRoughWallValue on each nutkRoughWallFunction face (applyNutkRoughWall): k in the face's cell, the face's y and nu_w,
// and the patch's previous nut
__global__
void nutkRoughWallKernel(
    int n,
    const label* __restrict__ face,
    const NutkRoughFaceCase* __restrict__ co,
    const scalar* __restrict__ y,
    const label* __restrict__ faceCell,
    const scalar* __restrict__ k,
    scalar nu,
    const scalar* __restrict__ nuBnd,
    const scalar* __restrict__ prev,
    scalar* __restrict__ nutBnd)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const label f = face[i];
    const NutkRoughFaceCase c = co[i];
    const scalar nuw = nuBnd ? nuBnd[f] : nu;
    nutBnd[f] = nutkRoughWallValue(c.Cmu25, k[faceCell[f]], y[f], nuw, prev[f], c.Ks, c.Cs, c.kappa, c.E);
}

// out[i] = f[cells[i]]: a mapped inlet's sampled cell values
__global__
void gatherCellsK(
    int n,
    const label* __restrict__ cells,
    const scalar* __restrict__ f,
    scalar* __restrict__ out)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n)
    {
        out[i] = f[cells[i]];
    }
}

void deviceGatherCells(
    const DeviceBuffer<scalar>& f,
    const DeviceBuffer<label>& cells,
    DeviceBuffer<scalar>& out)
{
    const int n = static_cast<int>(cells.size());
    out.resize(static_cast<std::size_t>(n));
    if (n == 0)
    {
        return;
    }
    gatherCellsK<<<(n + 255)/256, 256>>>(n, cells.data(), f.data(), out.data());
    cudaCheck(cudaGetLastError(), "mapped inlet gather");
}

namespace {
// f[cells[i]] = v[i]: the internal-value types' write into their patch's cells (cells distinct, so no two threads meet)
__global__
void scatterCellsK(
    int n,
    const label* __restrict__ cells,
    const scalar* __restrict__ v,
    scalar* __restrict__ f)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n)
    {
        f[cells[i]] = v[i];
    }
}
} // namespace

void deviceScatterCells(
    const DeviceBuffer<scalar>& v,
    const DeviceBuffer<label>& cells,
    DeviceBuffer<scalar>& f)
{
    const int n = static_cast<int>(cells.size());
    if (n == 0)
    {
        return;
    }
    scatterCellsK<<<(n + 255)/256, 256>>>(n, cells.data(), v.data(), f.data());
    cudaCheck(cudaGetLastError(), "mapped internal-value write");
}

// The closures whose k and second-field flux switches pimpleStep makes at the turbulence correction, with the stored patch
// values handed to their gradients: kEpsilon (kEpsilon.C:247, 273), the kOmegaSST family, whose DES, DDES and IDDES
// variants run kOmegaSSTBase::correct as it is (kOmegaSSTBase.C:541, 600; kOmegaSSTDES overrides correctNut only), and the
// SpalartAllmaras family, whose nuTilda switches in nuTildaEqn's first fvMatrix (fvMatrix.C:396; SpalartAllmarasBase.C:466;
// its DES, DDES and IDDES variants override dTilda only). See tests/pimple_tjunction_sa_vs_openfoam.sh for the measurement.
// RNGkEpsilon, realizableKE and kOmegaSSTLM keep the momentum assembly's switch, unmeasured with this one.
bool switchesAtTurbulenceCorrection(const DeviceSimpleControls& c)
{
    return c.turbulent && !c.les && (c.modelName == "kEpsilon" || (c.sst && !c.lm) || c.sa);
}

// The Cmu of the mixing-length inlets. turbulentMixingLengthFrequencyInlet takes turbModel.coeffDict().getOrDefault("Cmu",
// 0.09) (turbulentMixingLengthFrequencyInletFvPatchScalarField.C:137-138): kOmegaSST's coeffDict carries a Cmu only when
// the case writes one, and betaStar, which this driver handed the inlet, is a key the inlet never reads. Equal at the
// defaults; see tests/pimple_tjunction_sst_vs_openfoam.sh for the measurement. kEpsilon's coeffDict carries the model's
// own Cmu, which keCoeffs holds. CONTROL BRAE_CONTROL_SST_INLET_CMU_BETASTAR=1: betaStar, as before.
scalar mixingLengthInletCmu(const DeviceSimpleControls& c)
{
    static const bool betaStar = std::getenv("BRAE_CONTROL_SST_INLET_CMU_BETASTAR") != nullptr;
    if (c.sst)
    {
        return betaStar ? c.ksstCoeffs.betaStar : c.ksstCoeffs.Cmu;
    }
    return c.keCoeffs.Cmu;
}

// The level-0 fine coefficients over the EXTENDED edge list the AMG hierarchy was built from:
// [internal faces | cyclic entries | AMI stencil entries].
//
// THE SIGN, and it is the whole subtlety. brae's lduMatrix edge means
//     Ax[nei] += lower*x[own] ;  Ax[own] += upper*x[nei]
// while an interface entry means only  Apsi[own] += ifCoeff*psi[nbr]  -- ONE direction. The reverse
// direction is a SEPARATE appended edge, contributed by the matching entry on the other patch. So each
// edge carries upper = ifCoeff and lower = ZERO; writing ifCoeff into both would count every periodic
// connection twice.
//
// It still comes out symmetric on the coarse grid, which is what the V-cycle needs: the two edges (A,B)
// and (B,A) agglomerate to the same coarse face with opposite orientation, and agglomerate()'s faceFlip
// sends the reversed one's upper into cLower. Where both cells land in the same aggregate the pair goes
// into the coarse diagonal instead, which is equally right.
__global__
void amgFineCoeffKernel(
    int nIf, int nCyc, int nAmi,
    const scalar* __restrict__ pU,
    const scalar* __restrict__ pL,
    const scalar* __restrict__ cycIf,
    const scalar* __restrict__ amiIf,
    const label*  __restrict__ amiSrc,
    const scalar* __restrict__ amiW,
    scalar* __restrict__ up,
    scalar* __restrict__ lo)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nIf + nCyc + nAmi) return;
    if (i < nIf)              { up[i] = pU[i];  lo[i] = pL[i]; return; }
    if (i < nIf + nCyc)       { up[i] = cycIf[i - nIf];                    lo[i] = 0; return; }
    const int j = i - nIf - nCyc;
    up[i] = amiIf[amiSrc[j]] * amiW[j];
    lo[i] = 0;
}
// vanDriestDelta::calcDelta (vanDriestDelta.C:39-135), its two halves. On each wall face: ystar = nu/sqrt((nu + nuSgs_w)*
// |snGrad(U)_w| + VSMALL), snGrad of the wall's fixed value (U_b - U_P)*deltaCoeffs. On each cell: the ystar of the wall face
// wallDistAddressing maps onto it, yPlus = y/ystar, GREAT where y is unvisited or yPlus > 500, and
// delta = min(geometric, (kappa/Cdelta)*((1 + SMALL) - exp(-yPlus/Aplus))*y).
__global__
void vanDriestYstarKernel(
    int nWall,
    const label* __restrict__ wallBnd,
    const label* __restrict__ faceCell,
    const scalar* __restrict__ dc,
    const scalar* __restrict__ ubx,
    const scalar* __restrict__ uby,
    const scalar* __restrict__ ubz,
    const scalar* __restrict__ Ux,
    const scalar* __restrict__ Uy,
    const scalar* __restrict__ Uz,
    const scalar* __restrict__ nutB,
    scalar nu,
    scalar* __restrict__ ystar)
{
    const int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= nWall) return;
    const label b = wallBnd[w];
    const label c = faceCell[b];
    const scalar gx = dc[b]*(ubx[b] - Ux[c]);
    const scalar gy = dc[b]*(uby[b] - Uy[c]);
    const scalar gz = dc[b]*(ubz[b] - Uz[c]);
    const scalar magSnGrad = sqrt(gx*gx + gy*gy + gz*gz);
    ystar[w] = nu/sqrt((nu + nutB[b])*magSnGrad + scalar(1e-300));   // VSMALL
}

__global__
void vanDriestDeltaKernel(
    int nCells,
    const label* __restrict__ cellWall,
    const scalar* __restrict__ ystarW,
    const scalar* __restrict__ y,
    const scalar* __restrict__ geom,
    scalar kappa,
    scalar Cdelta,
    scalar Aplus,
    scalar* __restrict__ delta)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nCells) return;
    const scalar great = scalar(1e15);        // GREAT
    const scalar fuzzyGreat = scalar(0.5)*great;
    const label w = cellWall[c];
    const scalar ystar = (w >= 0) ? ystarW[w] : great;   // unvisited: the GREAT the ystar field starts at
    const scalar yPlus = y[c]/ystar;
    const scalar yp = (y[c] > fuzzyGreat || yPlus > scalar(500)) ? great : yPlus;
    const scalar vd = (kappa/Cdelta)*((scalar(1) + scalar(1e-15)) - exp(-yp/Aplus))*y[c];
    delta[c] = fmin(geom[c], vd);
}

// THE COLOUR RULE's mesh floor. On a small mesh OpenFOAM's sweep on one core is microseconds and the colour
// order's launches cost more; interFoam's rule measured the crossover between 2,268 and 9,072 cells
// (device_inter_turbulence.cu) and this driver starts from its number. BRAE_SIMPLE_COLOUR_MIN_CELLS sets it.
label simpleColourMinCells()
{
    static const label n = std::getenv("BRAE_SIMPLE_COLOUR_MIN_CELLS")
        ? static_cast<label>(std::max(0L, std::atol(std::getenv("BRAE_SIMPLE_COLOUR_MIN_CELLS"))))
        : label(4000);
    return n;
}
// BRAE_CONTROL_SIMPLE_COLOUR_ONE_SWEEP=1 is the rule's gate's CONTROL, deliberately wrong: every solve the
// rule takes stops after its first block of nSweeps sweeps, so the fields are nowhere near converged.
bool simpleColourOneSweep()
{
    static const bool on = std::getenv("BRAE_CONTROL_SIMPLE_COLOUR_ONE_SWEEP") != nullptr;
    return on;
}
int simpleColourMaxIter(
    int maxIter)
{
    return simpleColourOneSweep() ? 1 : maxIter;
}
// Each transported field's OWN stop rule, as the reader filled it (linear_solver_setup.cuh): the k slot
// (nuTilda's entry under Spalart-Allmaras) and the second field's (epsilon or omega), the Final entries on
// the last outer corrector.
ScalarStopRule kStopRule(
    const DeviceSimpleControls& ctl)
{
    return ScalarStopRule{ctl.kTol(), ctl.kRelTol(), ctl.kMaxIter(), ctl.kMinIter()};
}
ScalarStopRule epsStopRule(
    const DeviceSimpleControls& ctl)
{
    return ScalarStopRule{ctl.epsTol(), ctl.epsRelTol(), ctl.epsMaxIter(), ctl.epsMinIter()};
}
// BRAE_CONTROL_SA_GRAD_UNLIMITED=1 is the Spalart-Allmaras limiter gate's CONTROL: the case's grad(U) and
// grad(nuTilda) limiters dropped again, as this driver ran before 2026-10-16 (the boxy5 UAV blew up at -3 to
// -9 degrees on its four highly skewed faces' cells that way).
scalar saGradLimit(
    scalar k)
{
    static const bool off = std::getenv("BRAE_CONTROL_SA_GRAD_UNLIMITED") != nullptr;
    return off ? scalar(0) : k;
}
// BRAE_CONTROL_SIMPLE_COLOUR_SWAP=1, the colour gate's other CONTROL and the one a steady case can see: the
// fused U solve writes the first solved component's solution into the second's field and back. Fewer sweeps
// only slow a SIMPLE loop down on the way to the same fixed point; a solve into the wrong field moves it.
bool simpleColourSwapControl()
{
    static const bool on = std::getenv("BRAE_CONTROL_SIMPLE_COLOUR_SWAP") != nullptr;
    return on;
}
// BRAE_CONTROL_U_FIXED_CAP=1 is the U stop rule gate's CONTROL (tests/simple_u_stop_rule_vs_openfoam.sh), deliberately
// wrong: the sweep in OpenFOAM's order stops at 5000 sweeps with no minIter, whatever the U entry says, as it did before
// 2026-11-08. With `minIter 1` OpenFOAM sweeps U once in every solve; this driver skipped the solve once the initial
// residual was under the tolerance. The same call on the multi-GPU driver grew a mode at the tyre contact patches of
// a 123.4 M-cell DrivAer DDES (|U| 1,397 m/s at step 20, 683,000 m/s at step 40) where OpenFOAM's run stayed flat.
bool uFixedCapControl()
{
    static const bool on = std::getenv("BRAE_CONTROL_U_FIXED_CAP") != nullptr;
    return on;
}
// BRAE_CONTROL_LAP_UNLIMITED is the limited laplacian gate's CONTROL (tests/simple_ahmed_limited_vs_openfoam.sh), deliberately
// wrong: under `limited corrected <psi>` the correction is taken whole where this driver took it whole before 2026-11-09. `1`:
// everywhere but the pressure's internal faces, as before; `u`, `closure`, `simplec` or `coupled`: the momentum laplacian, the
// closures' (k, epsilon, omega, nuTilda, ReThetat, gammaInt), the SIMPLEC flux's snGrad(p), or the pressure's cyclic faces alone.
bool lapUnlimitedControl(
    const char* site)
{
    static const char* v = std::getenv("BRAE_CONTROL_LAP_UNLIMITED");
    return v && (std::strcmp(v, "1") == 0 || std::strcmp(v, site) == 0);
}
// The cap of laplacianSchemes `limited corrected <psi>` on the momentum laplacian and the closures' (limitedSnGrad.C:48-58),
// 0 <= psi < 1, psi = 0 being no correction at all; 1 is `corrected`, the whole correction. This driver took the cap on p
// only. MEASURED: from the Ahmed body's uniform start (snappyHexMesh, 311,172 cells, non-orthogonality 55.5) the multi-GPU
// driver's copy of this step, taking the same unlimited correction, was U 1.1e-3 and p 6.7e-4 from OpenFOAM serial after one
// iteration, 4.4e-13 and 2.6e-12 with the cap (Arrhenius job 5042510); on a 259.7 M-cell DrivAer from rest it put U 5.94
// m/s (16%) below OpenFOAM's in prism cells on the mirror at the first iteration and omega's assembled source up to 9x
// OpenFOAM's beside the walls, and the run diverged at iteration 28. From rest OpenFOAM's cap is zero across every face
// whose two cells hold one value.
scalar lapLimit(
    const DeviceSimpleControls& c,
    const char* site)
{
    if (!c.nonOrth || lapUnlimitedControl(site)) return scalar(1);
    return c.nonOrthLimit < scalar(1) ? c.nonOrthLimit : scalar(1);
}
// SIMPLEC's fvc::snGrad(p) (pEqn.H: phiHbyA += interpolate(rAtU - rAU)*snGrad(p)*magSf) is the snGradSchemes entry's, not the
// laplacian's: its coefficients (deltaCoeffs for `orthogonal`, nonOrthDeltaCoeffs for every other), whether it takes a correction
// (`corrected`, `limited`) and the cap of `limited corrected <psi>` (limitedSnGrad.C:48-58). This driver keyed all three on
// laplacianSchemes: validation/rhoCtl's `corrected` laplacian beside an `orthogonal` snGrad ran the corrected snGrad there.
// BRAE_CONTROL_SIMPLEC_LAPLACIAN_SNGRAD=1 keys them on the laplacian again (the control); `simplec` of
// BRAE_CONTROL_LAP_UNLIMITED takes the correction whole.
bool simplecLaplacianControl()
{
    static const bool on = std::getenv("BRAE_CONTROL_SIMPLEC_LAPLACIAN_SNGRAD") != nullptr;
    return on;
}
struct SimplecSnGrad
{
    bool nonOrthCoeffs;   // nonOrthDeltaCoeffs, not deltaCoeffs
    bool corrected;       // a non-orthogonal correction
    scalar cap;           // its cap, 1 for the whole correction
};
SimplecSnGrad simplecSnGrad(
    const DeviceSimpleControls& c)
{
    SimplecSnGrad s{c.snGradNonOrthCoeffs, c.snGradCorrected, c.snGradLimit < scalar(1) ? c.snGradLimit : scalar(1)};
    if (simplecLaplacianControl())
        s = SimplecSnGrad{c.nonOrth || c.nonOrthCoeffs, c.nonOrth, c.nonOrthLimit < scalar(1) ? c.nonOrthLimit : scalar(1)};
    if (lapUnlimitedControl("simplec")) s.cap = scalar(1);
    return s;
}
}   // namespace



    // BRAE_SETUP_TIMING: same milestone trace as the driver, inside the constructor. The ctor is the
    // longest silent stretch of set-up (mesh upload, AMG hierarchy, wall distance, validate) and a hang
    // in it looks identical to a hang in the driver from the outside.
    static inline void ctorMark(const char* what)
    {
        static const bool on = (std::getenv("BRAE_SETUP_TIMING") != nullptr);
        if (!on) return;
        static const auto t0 = std::chrono::steady_clock::now();
        std::fprintf(stderr, "  [ctor  %7.2fs] %s\n",
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), what);
    }

    namespace
    {
    // the device boundary faces (uncoupled patches in order, the device boundary's layout) of `f`'s patches that start
    // from the file's value (fvPatchField::startFromValue: timeVaryingMappedFixedValue, uniformNormalFixedValue,
    // rotatingWallVelocity), and the values their first update gives, per component
    template <typename T>
    bool collectMappedStart(
        const GeometricField<T>& f,
        const std::vector<FvPatch>& fvp,
        std::vector<label>& idx,
        std::vector<scalar> (&vals)[3])
    {
        label off = 0;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type))
            {
                continue;
            }
            const fvPatchField<T>& pf = *f.boundary[pi];
            // a patch whose first update moves only its coefficients is held by holdStartFaces instead
            if (pf.startPending() && !pf.startHeldToEvaluate())
            {
                const std::vector<T>& mv = pf.firstUpdateValues();
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    idx.push_back(off + i);
                    for (int c = 0; c < (std::is_same<T, vector>::value ? 3 : 1); ++c)
                    {
                        vals[c].push_back(component(mv[static_cast<std::size_t>(i)], c));
                    }
                }
            }
            off += fvp[pi].size;
        }
        return !idx.empty();
    }

    // the device boundary faces (collectMappedStart's layout) of `f`'s patches that hold the file's value until the
    // field's first evaluate (fvPatchField::startHeldToEvaluate: uniformFixedGradient, uniformMixed). On the device their
    // value is stored (ioStored, returned by deviceBCValue while ioFresh is set) and their coefficients are zero, as the
    // base constructors OpenFOAM's dictionary constructors take leave them (fixedGradientFvPatchField.C:68-76,
    // mixedFvPatchField.C:97-110); the coefficients the case gives are kept per component for the first update
    template <typename T>
    bool holdStartFaces(
        const GeometricField<T>& f,
        const std::vector<FvPatch>& fvp,
        DeviceBoundary* const* comps,
        std::vector<label>& idx,
        std::vector<scalar> (&grad)[3],
        std::vector<scalar> (&ref)[3],
        std::vector<scalar> (&frac)[3])
    {
        constexpr int nComp = std::is_same<T, vector>::value ? 3 : 1;
        std::vector<scalar> held[3];
        label off = 0;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type))
            {
                continue;
            }
            const fvPatchField<T>& pf = *f.boundary[pi];
            if (pf.startHeldToEvaluate())
            {
                const std::vector<T>& v = pf.value();
                if (v.size() != static_cast<std::size_t>(fvp[pi].size))
                {
                    throw std::runtime_error("brae: patch " + fvp[pi].name + " holds its file value with "
                                             + std::to_string(v.size()) + " values for "
                                             + std::to_string(fvp[pi].size) + " faces");
                }
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    idx.push_back(off + i);
                    for (int c = 0; c < nComp; ++c)
                    {
                        held[c].push_back(component(v[static_cast<std::size_t>(i)], c));
                    }
                }
            }
            off += fvp[pi].size;
        }
        if (idx.empty())
        {
            return false;
        }
        for (int c = 0; c < nComp; ++c)
        {
            DeviceBoundary& db = *comps[c];
            const std::size_t n = static_cast<std::size_t>(db.n);
            if (static_cast<std::size_t>(off) != n || db.refGrad.size() != n || db.refValue.size() != n
             || db.valueFraction.size() != n || db.ioStored.size() != n || db.ioFresh.size() != n)
            {
                throw std::runtime_error("brae: a held start value does not span the device boundary");
            }
            std::vector<scalar> g = db.refGrad.host();
            std::vector<scalar> r = db.refValue.host();
            std::vector<scalar> vf = db.valueFraction.host();
            std::vector<scalar> st = db.ioStored.host();
            std::vector<label> fr = db.ioFresh.host();
            for (std::size_t i = 0; i < idx.size(); ++i)
            {
                const std::size_t j = static_cast<std::size_t>(idx[i]);
                grad[c].push_back(g[j]);
                ref[c].push_back(r[j]);
                frac[c].push_back(vf[j]);
                g[j] = 0;
                r[j] = 0;
                vf[j] = 0;
                st[j] = held[c][i];
                fr[j] = 1;
            }
            db.refGrad.copyFrom(g);
            db.refValue.copyFrom(r);
            db.valueFraction.copyFrom(vf);
            db.ioStored.copyFrom(st);
            db.ioFresh.copyFrom(fr);
        }
        return true;
    }

    // a held start (fvPatchField::startHeldToEvaluate) on a field holdStartFaces is not run for: refused by name, rather
    // than evaluated from the start where OpenFOAM keeps the file's value
    template <typename T>
    void refuseHeldStart(
        const GeometricField<T>& f,
        const std::vector<FvPatch>& fvp,
        const std::string& field)
    {
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (f.boundary[pi]->startHeldToEvaluate())
            {
                throw std::runtime_error("brae: patch " + fvp[pi].name + " of " + field + " is uniformFixedGradient or "
                                         "uniformMixed with a `value`, which OpenFOAM keeps until " + field + "'s first "
                                         "evaluate (uniformFixedGradientFvPatchField.C:74-81, uniformMixedFvPatchField.C"
                                         ":111-118). This driver holds it on U and p only; refused rather than evaluated "
                                         "from the start. Leave the `value` entry out to start from the evaluate.");
            }
        }
    }
    }   // namespace

    DeviceSimpleSolver::DeviceSimpleSolver(
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<FvPatch>& fvp,
        const GeometricField<vector>& U,
        const GeometricField<scalar>& p,
        const SurfaceScalarField& phi,
        const DeviceSimpleControls& ctl,
        const GeometricField<scalar>* k,
        const GeometricField<scalar>* eps,
        const GeometricField<scalar>* nut,
        const GeometricField<scalar>* ReThetat,
        const GeometricField<scalar>* gammaInt,
    bool                          phiWasRead)
        : fvp_(fvp), ctl_(ctl), nC_(m.nCells()), nIf_(m.nInternalFaces())
    {
        // Which momentum components OpenFOAM solves on this mesh. polyMesh::calcDirections knocks out
        // only the directions normal to a non-empty EMPTY patch (polyMesh.C:75-118); a wedge knocks out
        // geometricD_ alone, so an axisymmetric case still solves all three.
        sd_ = solutionDirections(fvp);
        if (!sd_.valid(0) || !sd_.valid(1) || !sd_.valid(2))
            std::printf("  empty patches knock out a solution direction: U is solved in (%s%s%s) only, "
                        "as fvMatrix<vector>::solveSegregated does\n",
                        sd_.valid(0) ? "x" : "", sd_.valid(1) ? "y" : "", sd_.valid(2) ? "z" : "");
        // cyclic (periodic) interfaces: a SEPARATE lduInterface (OF cyclicFvPatchField::updateInterfaceMatrix),
        // NOT merged into the owner-sorted LDU. Both sides of each pair are stored (symmetric coupling).
        const std::vector<CyclicInterface> cyclics = buildCyclicInterfaces(m, g, fvp);
        hasCyclic_ = !cyclics.empty();
        // cyclicAMI: non-conforming interface, an area-weighted lduInterface (OF cyclicAMIFvPatchField). Built as a
        // weighted CSR stencil (device_ami); the assembly mirrors the cyclic path with the AMI interpolation.
        // A cyclicPeriodicAMI whose periodic patch is TRANSLATIONAL takes OpenFOAM's weights, its tiling transcribed on
        // the port of faceAreaWeightAMI (periodicAMIWeights, ami_interface.cuh). A ROTATIONAL one is refused: its weights
        // would be ami_interface.cuh's projected-polygon overlap, not OpenFOAM's faceAreaWeightAMI (on
        // pimpleFoam/RAS/rotatingFanInRoom's AMI that overlap was up to 3.0e-02 off OpenFOAM's weights), and each image's
        // rotation of the neighbour's vectors is not carried. CONTROL BRAE_CONTROL_AMI_PROJECTED_WEIGHTS=1 takes the
        // projected tiling for every periodic AMI, as before the port.
        for (const FvPatch& q : fvp)
        {
            if (q.type != "cyclicPeriodicAMI")
            {
                continue;
            }
            const std::string& period = m.patches()[static_cast<std::size_t>(&q - fvp.data())].periodicPatch;
            bool rotational = false;
            for (const PatchInfo& pq : m.patches())
            {
                rotational = rotational || (pq.name == period && pq.transform == "rotational");
            }
            if (rotational && !std::getenv("BRAE_CONTROL_AMI_PROJECTED_WEIGHTS"))
            {
                throw std::runtime_error(
                    "brae: patch '" + q.name + "' is a cyclicPeriodicAMI whose periodicPatch '" + period + "' is "
                    "rotational. Its coupling weights would be brae's projected-polygon overlap, not OpenFOAM's AMI "
                    "weights, and each periodic image's rotation is not carried, so it is not supported; a translational "
                    "periodic patch is.");
            }
        }
        const std::vector<AMIInterface> amis = buildAMIInterfaces(m, g, fvp);
        hasAMI_ = !amis.empty();
        // IS THE INTERFACE CONFORMING? -- i.e. does every source face have exactly ONE partner?
        //
        // This decides the pressure SOLVER, because it decides whether the pressure operator is
        // self-adjoint. The interface contributes ifCoeff_i*w_ij to A[c_i][c_j] and the reverse entry
        // comes from the other direction as ifCoeff_j*w_ji; with w_ij = overlap/|Sf_i| those agree only
        // when deltaCoeffs_i == deltaCoeffs_j. deltaCoeffs is 1/(nf & delta) with
        // delta = patchD - Sum_j w_ij*nbrD_j, so the moment a face has more than one partner its delta
        // is a WEIGHTED AVERAGE over a different set of partners than the reverse direction averages,
        // and the two no longer match. Measured (test_interface_invariants_real): a conforming pair
        // comes out at 4e-16 and 4e-15, a non-conforming one at 1.3e-01 -- fourteen orders apart, so
        // this is structural and not round-off.
        //
        // This is NOT a brae defect to be normalised away: OpenFOAM computes cyclicAMI deltaCoeffs per
        // side by the same formula and inherits the same asymmetry, which is why its AMI tutorials ship
        // GAMG or PBiCGStab for p and none of them ship PCG. The defect was solving it with Jacobi-PCG
        // regardless -- and CG does not merely lose efficiency on a non-symmetric operator, it fails to
        // converge: on pimpleFoam/RAS/oscillatingInletPeriodicAMI2D every solve ran to the 50-iteration
        // cap with the residual GROWING (1.00 -> 1.32) where OF's GAMG converged in 12. Same failure and
        // same remedy as the transonic pressure matrix below.
        // The test is amiSideNonConforming (cyclic_interface.cuh), the one interFoam's device loop reads too.
        for (const AMIInterface& a : amis)
        {
            if (amiSideNonConforming(a.ownCell.size(), a.nbrCell.size()))
            {
                amiNonConforming_ = true;
                break;
            }
        }
        if (std::getenv("BRAE_AMI_PCG")) amiNonConforming_ = false;   // attribution escape hatch
        if (hasCyclic_ || hasAMI_) ctl_.useGraph = false;   // V-cycle graph replay not interface-safe; minor perf only.
        // A leastSquares gradient of the step beside a coupled interface: no least-squares fit here carries a cyclic,
        // cyclicAMI or cyclicACMI face (leastSquaresGrad.C:108-119 folds the neighbour in). The drivers refuse it by name
        // at start-up (refuseDeviceDriverLeastSquares); this stops any other caller. grad(pcorr): correctPhi's own.
        const bool anyLeastSq = ctl_.gradPLeastSq || ctl_.gradULeastSq || ctl_.gradULULeastSq || ctl_.gradKLeastSq
                             || ctl_.gradEpsLeastSq || ctl_.gradKLULeastSq || ctl_.gradEpsLULeastSq;
        if ((hasCyclic_ || hasAMI_) && anyLeastSq)
        {
            throw std::runtime_error("brae: a gradient of this step resolves to `leastSquares` on a mesh with a cyclic, "
                                     "cyclicAMI or cyclicACMI interface, which no least-squares fit here carries.");
        }
        decideColourRule(m);
        // The DILU level schedule: mesh addressing only, so once per solver. Skipped entirely when the
        // case did not ask for DILU, so no case pays for it unasked.
        // ONE level schedule for every DILU-preconditioned solve on this mesh -- momentum and the
        // turbulence pair alike. The schedule is a property of the addressing, not of the matrix, and
        // diluUpdate recomputes rD from whichever matrix is being solved, so building it twice would
        // duplicate the DAG for nothing.
        if (ctl_.diluU || ctl_.diluKE) dilu_ = buildDeviceDilu(m.owner(), m.neighbour(), nC_);
        turbPrecon() = (ctl_.diluKE && dilu_.valid) ? &dilu_ : nullptr;
        ctorMark("enter");
        dm_   = buildDeviceMesh(m, g, fvp);
        dm_.scalarNonOrthCoeffs = ctl_.nonOrthCoeffs && !std::getenv("BRAE_CONTROL_SCALAR_ORTHOGONAL_DELTA");
        ctorMark("deviceMesh built");
        cyc_  = buildDeviceCyclic(cyclics, g, fvp);
        ami_  = buildDeviceAMI(amis);
        setAmiDdtMask(amis);
        for (const auto& c : cyclics) cycRuns_.push_back({c.patch, (label)c.faceCells.size()});
        for (const auto& a : amis)    amiRuns_.push_back({a.patch, (label)a.ownCell.size()});
        // fan pairs (FanPatchField on p): the owner patch, both sides' runs in cyc_'s face order, the two sides' cells and
        // weights, and the file's jump, which stands until the first pressure assembly. BRAE_CONTROL_FAN_JUMP_IGNORED=1:
        // no jump anywhere, the plain cyclic (tests/pimple_fan_vs_openfoam.sh's control).
        {
            std::vector<label> start(fvp.size(), -1);
            std::vector<const CyclicInterface*> byPatch(fvp.size(), nullptr);
            label off = 0;
            for (const auto& c : cyclics)
            {
                start[static_cast<std::size_t>(c.patch)] = off;
                byPatch[static_cast<std::size_t>(c.patch)] = &c;
                off += static_cast<label>(c.faceCells.size());
            }
            for (const auto& c : cyclics)
            {
                const std::size_t pi = static_cast<std::size_t>(c.patch);
                const std::size_t ni = static_cast<std::size_t>(c.nbrPatch);
                // a fan, or fixedJump, uniformJump or porousBafflePressure (jumpSpec): the jump cyclics this pair carries
                const JumpCyclicSpec* specHere = p.boundary[pi]->jumpSpec();
                const JumpCyclicSpec* specThere = p.boundary[ni]->jumpSpec();
                const bool fanHere = p.boundary[pi]->fanCurve() != nullptr || specHere != nullptr;
                const bool fanThere = p.boundary[ni]->fanCurve() != nullptr || specThere != nullptr;
                // fixedJumpAMI and uniformJumpAMI refCast the patch to a cyclicAMIFvPatch (jumpCyclicAMIFvPatchField.H,
                // cyclicAMIPatch()), which a cyclic is not: OpenFOAM stops at construction
                for (const JumpCyclicSpec* sp : {specHere, specThere})
                {
                    if (sp && sp->ami)
                    {
                        throw std::runtime_error(
                            "brae: " + std::string(sp->typeName()) + " on the cyclic pair '" + fvp[pi].name + "' / '"
                            + fvp[ni].name + "' of p. It is a jump over a cyclicAMI pair, and OpenFOAM's patch field "
                            "refuses any other patch type at construction. Refused.");
                    }
                }
                if (fanHere != fanThere)
                {
                    throw std::runtime_error(
                        "brae: patch '" + fvp[fanHere ? pi : ni].name + "' of p is a jump cyclic and its cyclic neighbour '"
                        + fvp[fanHere ? ni : pi].name + "' is not. A jump cyclic carries its jump on both sides "
                        "(jumpCyclicFvPatchField.C:104-108); refused rather than apply it to one.");
                }
                // the other side reads the owner's jump through its own class (fixedJumpFvPatchField.C:156-170 refCasts
                // the neighbour): one kind on both sides
                if (fanHere && ((specHere == nullptr) != (specThere == nullptr)
                                || (specHere && specHere->kind != specThere->kind)))
                {
                    throw std::runtime_error(
                        "brae: the cyclic pair '" + fvp[pi].name + "' / '" + fvp[ni].name + "' of p carries two different "
                        "jump conditions; each side reads the owner's jump through its own class "
                        "(fixedJumpFvPatchField.C:156-170), which brae does not mix. Refused.");
                }
                // the OWNER side, as cyclicPolyPatch::owner(): index() < neighbPatchID(). This driver does not couple its
                // host patches (FvPatch::owner stays unset), so it is read off the pair
                if (!fanHere || c.patch > c.nbrPatch)
                {
                    continue;
                }
                if (!specHere && !p.boundary[pi]->fanCurve()->hasTable)
                {
                    throw std::runtime_error("brae: fan on patch '" + fvp[pi].name + "' has no `jumpTable`, which OpenFOAM's "
                                             "uniformJump reads on the owner side.");
                }
                // the entries only the owner reads (fixedJumpFvPatchField.C:83-91, uniformJumpFvPatchField.C:71-76)
                if (specHere && specHere->kind == JumpCyclicSpec::Kind::Fixed && !specHere->hasJump)
                {
                    throw std::runtime_error("brae: fixedJump on patch '" + fvp[pi].name + "' has no `jump`, which OpenFOAM "
                                             "reads MUST_READ on the owner side (fixedJumpFvPatchField.C:87).");
                }
                if (specHere && specHere->kind == JumpCyclicSpec::Kind::Uniform && !specHere->hasTable)
                {
                    throw std::runtime_error("brae: uniformJump on patch '" + fvp[pi].name + "' has no `jumpTable`, which "
                                             "OpenFOAM reads on the owner side (uniformJumpFvPatchField.C:75).");
                }
                // porousBafflePressure's laminar nu on the patch is the viscosity model's (turbModel.nu(patchi),
                // porousBafflePressureFvPatchField.C:152-169): the constant nu of a Newtonian fluid is what this solver
                // carries; a generalized-Newtonian nu varies with the strain rate on the patch
                if (specHere && specHere->kind == JumpCyclicSpec::Kind::Porous && ctl_.gnPowerLaw)
                {
                    throw std::runtime_error("brae: porousBafflePressure on patch '" + fvp[pi].name + "' reads the laminar "
                                             "nu on the patch, which a generalized-Newtonian viscosity makes the strain "
                                             "rate's; not carried. Refused.");
                }
                const CyclicInterface* nc = byPatch[ni];
                if (!nc || nc->faceCells.size() != c.faceCells.size() || c.ami || !c.amiOffsets.empty())
                {
                    throw std::runtime_error(
                        "brae: fan on patch '" + fvp[pi].name + "': its neighbour is not a one-to-one cyclic of the same "
                        "size, and the device carries a jump across a one-to-one pair only.");
                }
                FanPair f;
                if (specHere)
                {
                    f.isFan = false;
                    f.spec = *specHere;
                }
                else
                {
                    f.curve = *p.boundary[pi]->fanCurve();
                }
                f.ownPatch = static_cast<label>(pi);
                f.nbrPatch = static_cast<label>(ni);
                f.ownStart = start[pi];
                f.nbrStart = start[ni];
                f.n = static_cast<label>(c.faceCells.size());
                f.ownCells = c.faceCells;
                f.nbrCells = c.nbrFaceCells;
                f.ownW = c.weights;
                f.nbrW = nc->weights;
                fanPairs_.push_back(std::move(f));
            }
            if (!fanPairs_.empty())
            {
                if (!amis.empty())
                {
                    throw std::runtime_error(
                        "brae: a fan on a mesh that also carries a cyclicAMI pair. The pressure operator built for both "
                        "(deviceLduViewCyclicAmi) carries no jump; refused rather than solve the plain cyclic.");
                }
                // zero until the first pressure assembly: OpenFOAM's fan never reads the file's `jump` (FanPatchField).
                // CONTROL BRAE_CONTROL_FAN_FILE_JUMP=1: the file's jump instead
                pJumpHost_.assign(static_cast<std::size_t>(off), scalar(0));
                if (std::getenv("BRAE_CONTROL_FAN_FILE_JUMP") != nullptr)
                {
                    for (const FanPair& f : fanPairs_)
                    {
                        if (!f.isFan)
                        {
                            continue;
                        }
                        for (label i = 0; i < f.n; ++i)
                        {
                            const scalar J = f.curve.fileJump[static_cast<std::size_t>(i)];
                            pJumpHost_[static_cast<std::size_t>(f.ownStart + i)] = J;
                            pJumpHost_[static_cast<std::size_t>(f.nbrStart + i)] = -J;
                        }
                    }
                    std::printf("  *** CONTROL MODE (BRAE_CONTROL_FAN_FILE_JUMP): the fan starts from the file's jump. "
                                "This run is deliberately wrong. ***\n");
                }
                // fixedJump: the owner's `jump` from the field's construction (fixedJumpFvPatchField.C:83-88), so the first
                // momentum predictor's grad(p) reads it; uniformJump and porousBafflePressure start at zero, as the fan,
                // but for a uniformJump with no `value`, which its constructor evaluated (the factory's fileJump)
                for (const FanPair& f : fanPairs_)
                {
                    if (f.isFan || f.spec.kind == JumpCyclicSpec::Kind::Porous || !f.spec.hasJump)
                    {
                        continue;
                    }
                    for (label i = 0; i < f.n; ++i)
                    {
                        const scalar J = f.spec.fileJump[static_cast<std::size_t>(i)];
                        pJumpHost_[static_cast<std::size_t>(f.ownStart + i)] = J;
                        pJumpHost_[static_cast<std::size_t>(f.nbrStart + i)] = -J;
                    }
                }
                pJumpPending_ = pJumpHost_;
                // CONTROL BRAE_CONTROL_JUMP_IGNORED=1: no fixedJump, uniformJump or porousBafflePressure jump anywhere, the
                // plain cyclic (the bc rows' fail-proof)
                static const bool jumpIgnored = std::getenv("BRAE_CONTROL_JUMP_IGNORED") != nullptr;
                bool anyJump = false;
                for (const FanPair& f : fanPairs_)
                {
                    anyJump = anyJump || !f.isFan;
                }
                if (jumpIgnored && anyJump)
                {
                    std::printf("  *** CONTROL MODE (BRAE_CONTROL_JUMP_IGNORED): the jump cyclics' jump is never applied. "
                                "This run is deliberately wrong. ***\n");
                }
                else if (std::getenv("BRAE_CONTROL_FAN_JUMP_IGNORED") == nullptr)
                {
                    pJump_.copyFrom(pJumpHost_);
                }
                else
                {
                    std::printf("  *** CONTROL MODE (BRAE_CONTROL_FAN_JUMP_IGNORED): the fan's jump is never applied. "
                                "This run is deliberately wrong. ***\n");
                }
            }
        }
        // fixedJumpAMI and uniformJumpAMI on p (the placeholder's JumpCyclicSpec with `ami`): the pair, its two runs in ami_'s
        // source-face order, and the neighbour side's stencil onto the owner's faces (AmiJumpPair). CONTROL
        // BRAE_CONTROL_JUMP_IGNORED=1, the cyclic jumps' fail-proof: no jump on any cyclicAMI pair either, the plain
        // cyclicAMI.
        {
            std::vector<label> amiStart(fvp.size(), -1);
            std::vector<const AMIInterface*> amiBy(fvp.size(), nullptr);
            label aoff = 0;
            for (const auto& a : amis)
            {
                amiStart[static_cast<std::size_t>(a.patch)] = aoff;
                amiBy[static_cast<std::size_t>(a.patch)] = &a;
                aoff += static_cast<label>(a.ownCell.size());
            }
            for (const auto& a : amis)
            {
                const std::size_t pi = static_cast<std::size_t>(a.patch);
                const std::size_t ni = static_cast<std::size_t>(a.nbrPatch);
                const JumpCyclicSpec* specHere = p.boundary[pi]->jumpSpec();
                const JumpCyclicSpec* specThere = p.boundary[ni]->jumpSpec();
                if (p.boundary[pi]->fanCurve() || p.boundary[ni]->fanCurve())
                {
                    throw std::runtime_error(
                        "brae: a fan on the cyclicAMI pair '" + fvp[pi].name + "' / '" + fvp[ni].name + "' of p. fan is a "
                        "jump CYCLIC (fanFvPatchField derives from uniformJumpFvPatchField), which OpenFOAM refuses on a "
                        "cyclicAMI patch at construction. Refused.");
                }
                if ((specHere == nullptr) != (specThere == nullptr))
                {
                    throw std::runtime_error(
                        "brae: patch '" + fvp[specHere ? pi : ni].name + "' of p is a jump cyclicAMI and its neighbour '"
                        + fvp[specHere ? ni : pi].name + "' is not. A jump cyclicAMI's neighbour reads the owner's jump "
                        "through its own class (fixedJumpAMIFvPatchField.C:115-119 refCasts it); refused rather than "
                        "apply it to one side.");
                }
                if (!specHere)
                {
                    continue;
                }
                // fixedJump, uniformJump and porousBafflePressure refCast the patch to a cyclicFvPatch, which a cyclicAMI
                // is not: OpenFOAM stops at construction
                if (!specHere->ami || !specThere->ami)
                {
                    throw std::runtime_error(
                        "brae: " + std::string((!specHere->ami ? specHere : specThere)->typeName()) + " on the cyclicAMI "
                        "pair '" + fvp[pi].name + "' / '" + fvp[ni].name + "' of p. It is a jump over a cyclic pair, and "
                        "OpenFOAM's patch field refuses a cyclicAMI patch at construction. Refused.");
                }
                if (specHere->kind != specThere->kind)
                {
                    throw std::runtime_error(
                        "brae: the cyclicAMI pair '" + fvp[pi].name + "' / '" + fvp[ni].name + "' of p carries "
                        + specHere->typeName() + " on one side and " + specThere->typeName() + " on the other; the "
                        "neighbour reads the owner's jump through its own class (fixedJumpAMIFvPatchField.C:115-119). "
                        "Refused.");
                }
                // the OWNER side, cyclicAMIPolyPatch::owner(): index() < neighbPatchID()
                if (a.patch > a.nbrPatch)
                {
                    continue;
                }
                if (specHere->kind == JumpCyclicSpec::Kind::Fixed && !specHere->hasJump)
                {
                    throw std::runtime_error("brae: fixedJumpAMI on patch '" + fvp[pi].name + "' has no `jump`, which "
                                             "OpenFOAM reads MUST_READ on the owner side (fixedJumpAMIFvPatchField.C:71).");
                }
                if (specHere->kind == JumpCyclicSpec::Kind::Uniform && !specHere->hasTable)
                {
                    throw std::runtime_error("brae: uniformJumpAMI on patch '" + fvp[pi].name + "' has no `jumpTable`, "
                                             "which OpenFOAM reads on the owner side (uniformJumpAMIFvPatchField.C:70-73).");
                }
                // a cyclicACMI patch is a coupledFvPatch, not a cyclicAMIFvPatch (cyclicACMIFvPatch.H), so the jump
                // cyclicAMI's refCast fails on it
                if (a.acmi)
                {
                    throw std::runtime_error("brae: " + std::string(specHere->typeName()) + " on the cyclicACMI patch '"
                                             + fvp[pi].name + "', which OpenFOAM's jump cyclicAMI refuses. Refused.");
                }
                // OpenFOAM's interpolate with low-weight correction blends in the patch's own values where the AMI
                // weight sum is below lowWeightCorrection (jumpCyclicAMIFvPatchField.C:107-119); brae's AMI applies none
                const AMIInterface* nb = amiBy[ni];
                if (!nb || nb->nbrFace.size() != nb->nbrCell.size() || nb->srcOffset.size() != nb->ownCell.size() + 1)
                {
                    throw std::runtime_error("brae: " + std::string(specHere->typeName()) + " on patch '" + fvp[pi].name
                                             + "': the neighbour side's AMI stencil carries no face addressing, which "
                                             "its interpolation of the owner's jump reads. Refused.");
                }
                AmiJumpPair f;
                f.spec = *specHere;
                f.ownPatch = static_cast<label>(pi);
                f.nbrPatch = static_cast<label>(ni);
                f.ownStart = amiStart[pi];
                f.nbrStart = amiStart[ni];
                f.nOwn = static_cast<label>(a.ownCell.size());
                f.nNbr = static_cast<label>(nb->ownCell.size());
                f.nbrOff = nb->srcOffset;
                f.nbrFace = nb->nbrFace;
                f.nbrW = nb->weight;
                amiJumpPairs_.push_back(std::move(f));
            }
            if (!amiJumpPairs_.empty())
            {
                // fixedJumpAMI: the owner's `jump` from construction; uniformJumpAMI: zero, or the table at the start time
                // without a `value` (the factory's fileJump)
                pAmiJumpHost_.assign(static_cast<std::size_t>(aoff), scalar(0));
                for (const AmiJumpPair& f : amiJumpPairs_)
                {
                    if (f.spec.hasJump)
                    {
                        setAmiJumpPair(f, f.spec.fileJump, pAmiJumpHost_);
                    }
                }
                pAmiJumpPending_ = pAmiJumpHost_;
                static const bool amiJumpIgnored = std::getenv("BRAE_CONTROL_JUMP_IGNORED") != nullptr;
                if (amiJumpIgnored)
                {
                    std::printf("  *** CONTROL MODE (BRAE_CONTROL_JUMP_IGNORED): the jump cyclicAMIs' jump is never "
                                "applied. This run is deliberately wrong. ***\n");
                }
                else
                {
                    pAmiJump_.copyFrom(pAmiJumpHost_);
                }
            }
        }
        dbU_  = buildDeviceVectorBoundary(U, fvp, g);
        dbP_  = buildDeviceBoundary(p, fvp, g);
        mappedStartPending_[0] = collectMappedStart(U, fvp, mappedStartIdx_[0], mappedStartVal_[0]);
        mappedStartPending_[1] = collectMappedStart(p, fvp, mappedStartIdx_[1], mappedStartVal_[1]);
        // uniformFixedGradient and uniformMixed with a `value` on U or p: the file's value until the field's first evaluate,
        // the coefficients zero until its first update (holdStartUpdate, releaseHeldStart). OpenFOAM's createPhi flux,
        // validate()'s grad(U), the first momentum assembly's grad(p) and SIMPLEC's snGrad(p) read that state
        {
            DeviceBoundary* uc[3] = {&dbU_.comp[0], &dbU_.comp[1], &dbU_.comp[2]};
            DeviceBoundary* pc[3] = {&dbP_, nullptr, nullptr};
            heldStartUpdatePending_[0] = holdStartFaces(U, fvp, uc, heldStartIdx_[0], heldStartGrad_[0], heldStartRef_[0],
                                                        heldStartFrac_[0]);
            heldStartUpdatePending_[1] = holdStartFaces(p, fvp, pc, heldStartIdx_[1], heldStartGrad_[1], heldStartRef_[1],
                                                        heldStartFrac_[1]);
            heldStartValuePending_[0] = heldStartUpdatePending_[0];
            heldStartValuePending_[1] = heldStartUpdatePending_[1];
        }
        // swirlFanVelocity on U (SwirlFanSpec): the pair, its two runs in cyc_'s face order, the geometry calcFanJump reads,
        // and p's patch values on the pair as p was constructed. CONTROL BRAE_CONTROL_SWIRL_JUMP_IGNORED=1: the jump never
        // formed, the file's held throughout (the swirl rows' fail-proof).
        {
            std::vector<label> start(fvp.size(), -1);
            std::vector<const CyclicInterface*> byPatch(fvp.size(), nullptr);
            label off = 0;
            for (const auto& c : cyclics)
            {
                start[static_cast<std::size_t>(c.patch)] = off;
                byPatch[static_cast<std::size_t>(c.patch)] = &c;
                off += static_cast<label>(c.faceCells.size());
            }
            for (const auto& c : cyclics)
            {
                const std::size_t pi = static_cast<std::size_t>(c.patch);
                const std::size_t ni = static_cast<std::size_t>(c.nbrPatch);
                const SwirlFanSpec* here = U.boundary[pi]->swirlFanSpec();
                const SwirlFanSpec* there = U.boundary[ni]->swirlFanSpec();
                if ((here == nullptr) != (there == nullptr))
                {
                    throw std::runtime_error(
                        "brae: patch '" + fvp[here ? pi : ni].name + "' of U is a swirlFanVelocity and its cyclic neighbour '"
                        + fvp[here ? ni : pi].name + "' is not. The other side reads the owner's jump through its own "
                        "class (fixedJumpFvPatchField.C:156-170 refCasts the neighbour); refused rather than apply it to "
                        "one side.");
                }
                // the OWNER side, cyclicPolyPatch::owner(): index() < neighbPatchID()
                if (!here || c.patch > c.nbrPatch)
                {
                    continue;
                }
                const std::string who = "brae: swirlFanVelocity on patch '" + fvp[pi].name + "'";
                const CyclicInterface* nc = byPatch[ni];
                if (!nc || nc->faceCells.size() != c.faceCells.size() || c.ami || !c.amiOffsets.empty())
                {
                    throw std::runtime_error(who + ": its neighbour is not a one-to-one cyclic of the same size, and the "
                                             "device carries a jump on U across a one-to-one pair only.");
                }
                if (!c.translational || cyc_.rotational)
                {
                    throw std::runtime_error(who + " sits on a rotational cyclic, whose neighbour velocity turns "
                                             "(transform(forwardT, ...) in jumpCyclicFvPatchField.C:110-118); the jump "
                                             "on U is carried across a translational pair only. Refused.");
                }
                // the field calcFanJump reads by name (patch().lookupPatchField, swirlFanVelocityFvPatchField.C:43-53):
                // this solver's pressure is `p` and its flux `phi`, a volumetric one (no division by rho, :55-58), or
                // rhoSimpleFoam's mass flux, divided by rho's patch value (setCompressible checks `rho`)
                if (here->pName != "p")
                {
                    throw std::runtime_error(who + " names `p " + here->pName + "`; this solver's pressure is `p`, the "
                                             "only one ported here.");
                }
                if (here->phiName != "phi")
                {
                    throw std::runtime_error(who + " names `phi " + here->phiName + "`; this solver's flux is `phi`, the "
                                             "only one ported here.");
                }
                // p.relax() runs whenever relaxationFactors/fields names p (a factor of 1 included), and its blend is
                // field arithmetic, whose result re-evaluates every coupled patch from the cells (GeometricField.C:1094,
                // GeometricFieldFunctions.C:99, coupledFvPatchField.H:198-204): the operator== then leaves p's two
                // sides of the pair the plain cyclic's interpolation, without the fan's jump, and pEqn.H's
                // U.correctBoundaryConditions() reads a deltaP of zero or an ulp there. MEASURED (local OpenFOAM v2412,
                // the bc_rows swirl baffle): simpleFoam with `fields { p 1; }` writes a jump of exactly 0 (2.0 without
                // the entry) and its premise against a plain cyclic U is 0; rhoSimpleFoam's under SIMPLEC with `p 1` is
                // 2.0e-12 (1.281e-01 without). This path carries the unrelaxed pair only. Refused.
                if (ctl_.pRelax() < 1 || ctl_.relaxFieldPNamed)
                {
                    throw std::runtime_error(who + " reads p's patch values on the pair after p.relax(), which "
                                             "relaxationFactors/fields runs on p here (factor "
                                             + std::to_string(ctl_.pRelax()) + "): the relaxed field's pair is the plain "
                                             "cyclic's interpolation without the fan's jump (GeometricField.C:1094, "
                                             "GeometricFieldFunctions.C:99), which this path does not form. Refused.");
                }
                SwirlPair s;
                s.spec = *here;
                s.ownPatch = static_cast<label>(pi);
                s.nbrPatch = static_cast<label>(ni);
                s.ownStart = start[pi];
                s.nbrStart = start[ni];
                s.n = static_cast<label>(c.faceCells.size());
                s.ownCells = c.faceCells;
                s.nbrCells = c.nbrFaceCells;
                s.ownW = c.weights;
                s.nbrW = nc->weights;
                swirlFanGeometry(s.spec, fvp[pi], s.tanDir, s.rMag);
                // THE JUMP REACHES grad(U) AND U's PATCH VALUE HERE, NOT THE MOMENTUM SOURCES. OpenFOAM's H and the
                // predictor's source take the neighbour less the jump (fvMatrix::addBoundarySource reads
                // patchNeighbourField, fvMatrix.C:176-220); brae's do not. That is exact for a component U is not solved
                // in (fvMatrix::H zeroes it, fvMatrix.C:1363-1378; solveSegregated skips it), so the swirl's direction
                // has to be the mesh's empty one: a 2-D case with the fan's axis and origin in its plane. The bound is
                // round-off on a unit vector (1e-16 in-plane on the bc_rows fixture).
                for (label i = 0; i < s.n; ++i)
                {
                    const vector& t = s.tanDir[static_cast<std::size_t>(i)];
                    const scalar cmpt[3] = {t.x, t.y, t.z};
                    for (int k = 0; k < 3; ++k)
                    {
                        if (sd_.valid(k) && std::abs(cmpt[k]) > scalar(1e-12))
                        {
                            throw std::runtime_error(
                                who + ": its swirl has a component along a direction U is solved in (face " + std::to_string(i)
                                + ", component " + std::to_string(k) + ", " + std::to_string(cmpt[k]) + " of the unit "
                                "direction). That component reaches the momentum predictor's and H's boundary sources "
                                "(fvMatrix::addBoundarySource, fvMatrix.C:176-220), which brae does not carry; only a swirl "
                                "along a 2-D mesh's empty direction is ported. Refused.");
                        }
                    }
                }
                // p as constructed on the two sides: a plain cyclic evaluates from p's cells (cyclicFvPatchField.C:71-74,
                // coupledFvPatchField::evaluate); a jump cyclic that reads a `value` keeps it (setSwirlStartPressure)
                s.pOwn.resize(static_cast<std::size_t>(s.n));
                s.pNbr.resize(static_cast<std::size_t>(s.n));
                for (label i = 0; i < s.n; ++i)
                {
                    const std::size_t k = static_cast<std::size_t>(i);
                    const scalar po = p.internal[static_cast<std::size_t>(s.ownCells[k])];
                    const scalar pn = p.internal[static_cast<std::size_t>(s.nbrCells[k])];
                    s.pOwn[k] = s.ownW[k]*po + (scalar(1) - s.ownW[k])*pn;
                    s.pNbr[k] = s.nbrW[k]*pn + (scalar(1) - s.nbrW[k])*po;
                }
                // fixedJump's jump from the field's construction (fixedJumpFvPatchField.C:83-88): what fvc::grad(U) reads
                // until U's first updateCoeffs, at the first momentum assembly (validate()'s nut included)
                s.jump = s.spec.fileJump;
                swirlPairs_.push_back(std::move(s));
            }
            if (!swirlPairs_.empty())
            {
                if (!amis.empty())
                {
                    throw std::runtime_error(
                        "brae: a swirlFanVelocity on a mesh that also carries a cyclicAMI pair. The jump on U is carried "
                        "on the cyclic interface only; refused rather than leave the AMI's gradient without it.");
                }
                for (int k = 0; k < 3; ++k)
                {
                    cyc_.uJump[k] = DeviceBuffer<scalar>(static_cast<std::size_t>(cyc_.n));
                }
                cyc_.uJumpOn = true;
                uploadSwirlJump();
                if (std::getenv("BRAE_CONTROL_SWIRL_JUMP_IGNORED") != nullptr)
                {
                    std::printf("  *** CONTROL MODE (BRAE_CONTROL_SWIRL_JUMP_IGNORED): swirlFanVelocity's jump is never "
                                "formed, the file's held. This run is deliberately wrong. ***\n");
                }
            }
        }
        // fixedFluxPressure: the pressure corrector runs constrainPressure on every assembly (constrainPressure.C:60-77),
        // rho-weighted under rhoSimpleFoam (constrainPressureGradients).
        // nSnGradFaces counts exactly the updateable-snGrad faces, so a plain fixedGradient (legitimately
        // construction-frozen) is not one.
        // pcorr's boundary, for CorrectPhi. OF builds it as zeroGradient EVERYWHERE except the patches
        // where p itself fixes a value, which become fixedValue 0 (CorrectPhi.C:56-70). It is p's
        // geometry with p's types thrown away, so it is built here beside dbP_ rather than derived at
        // the call site -- the two must see the same patch order or the flux correction lands on the
        // wrong faces.
        {
            GeometricField<scalar> pc;
            pc.internal.assign(static_cast<std::size_t>(m.nCells()), scalar(0));
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (p.boundary[pi]->fixesValue())
                    pc.boundary.push_back(std::make_unique<FixedValuePatchField<scalar>>(
                        fvp[pi], true, scalar(0), std::vector<scalar>{}));
                else
                    pc.boundary.push_back(std::make_unique<ZeroGradientPatchField<scalar>>(fvp[pi]));
            }
            pc.evaluateBoundary();
            dbPcorr_ = buildDeviceBoundary(pc, fvp, g);
        }
        wall_ = buildDeviceWallData(m, g, fvp, U, ctl_.turbWallPatch);
        wall_.refreshUw = wallVelocityMovesWithCells(U, fvp);
        applyEpsilonWallCoeffs();
        // a patch whose nut carries a wall function: a `wall` whose 0/nut condition is one (DeviceSimpleControls::nutWallFnPatch;
        // the patch type alone when the caller gave no mask). Every other patch's nut takes its own condition, a wall's included:
        // pimpleFoam/RAS/pitzDaily with upperWall a slip ground (U slip, k and epsilon zeroGradient, nut calculated) had its nut
        // there from nutkWallFunction where OpenFOAM's is Cmu k^2/epsilon of the patch values.
        // CONTROL BRAE_CONTROL_WALL_NUT_BY_PATCH_TYPE=1: every `wall` patch's nut from the wall function, as before
        static const bool wallNutByType = std::getenv("BRAE_CONTROL_WALL_NUT_BY_PATCH_TYPE") != nullptr;
        const auto nutWallPatch = [&](std::size_t pi)
        {
            if (fvp[pi].type != "wall")
            {
                return false;
            }
            return wallNutByType || ctl_.nutWallFnPatch.empty()
                || (pi < ctl_.nutWallFnPatch.size() && ctl_.nutWallFnPatch[pi]);
        };
        {   // DeviceBoundary face offset of each patch, for setPatchVelocity
            label st = 0;
            patchStart_.assign(fvp.size(), 0);
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                patchStart_[pi] = st;
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                st += fvp[pi].size;
            }
        }
        if (nut)
        {
            std::vector<label> cm, cs, fx;
            // nut's OWN boundaryField, in DeviceBoundary face order. OF evaluates a non-wall patch's
            // nut from this, never from the adjacent cell -- extrapolating is 607x wrong at a
            // `calculated` inlet (rhosimplefoam-ground-truth-port.md section 3).
            std::vector<scalar> nb;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                const int nutCat = nut->boundary[pi]->bcCategory();
                const bool calc = !nutWallPatch(pi) && (nutCat == 2);
                // A non-wall `fixedValue` nut patch is NOT a `calculated` one and must not be lumped in
                // with it: `calculated` means "correctNut filled this in", so Cmu*k_b^2/eps_b is right
                // there, while `fixedValue` means the case PINNED it -- conventionally to 0 -- and the
                // read value is the only correct answer. brae used the adjacent CELL nut at such a patch.
                // Traced against the OF oracle on pimpleFoam/RAS/oscillatingInletPeriodicAMI2D: nu is
                // 1e-06 but Cmu*k^2/eps is 7.03e-04 in the first cell, so the inlet's momentum
                // internalCoeffs came out 704x OpenFOAM's (predicted 704.1, measured 703.1) -- which is
                // where that case's H(), and everything downstream of it, went wrong.
                const bool nutFixed = !nutWallPatch(pi) && (nutCat == 1);
                if (nutFixed) hasNutFixed_ = true;
                if (calc) hasNutCalc_ = true;
                const std::vector<scalar>& pv = nut->boundary[pi]->value();
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    cm.push_back(calc ? 1 : 0);
                    // ...and its complement, because deviceSelectFixedFlux copies where the mask is ZERO.
                    cs.push_back(calc ? 0 : 1);
                    // 0 marks "take nut's own read value here" -- the sense deviceSelectFixedFlux uses.
                    fx.push_back(nutFixed ? 0 : 1);
                    nb.push_back(pv[i]);
                }
            }
            if (hasNutCalc_) { nutCalcMask_.copyFrom(cm); nutCalcSel_.copyFrom(cs); }
            if (hasNutFixed_) nutFixedMask_.copyFrom(fx);
            nutBndFile_.copyFrom(nb);
            // nutkRoughWallFunction's faces (selectNutWall chose it for the walls): each face's index among the boundary
            // faces, its patch's wall coefficients and its own Ks and Cs (applyNutkRoughWall)
            if (ctl_.nutWall == NutWall::NutkRough)
            {
                std::vector<label> face;
                std::vector<NutkRoughFaceCase> co;
                for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                {
                    if (isCoupledInterfaceType(fvp[pi].type) || !nutWallPatch(pi))
                    {
                        continue;
                    }
                    const fvPatchField<scalar>& pf = *nut->boundary[pi];
                    const std::vector<scalar>* Ks = pf.nutkRoughKs();
                    const std::vector<scalar>* Cs = pf.nutkRoughCs();
                    if (!Ks || !Cs)
                    {
                        throw std::runtime_error("brae: nutkRoughWallFunction on the walls, and wall patch " + fvp[pi].name
                                                 + " carries another nut condition.");
                    }
                    const WallFunctionCoeffs& wc = pf.wallCoeffs();
                    for (label i = 0; i < fvp[pi].size; ++i)
                    {
                        NutkRoughFaceCase c;
                        c.Cmu25 = std::sqrt(std::sqrt(wc.Cmu));
                        c.kappa = wc.kappa;
                        c.E = wc.E;
                        c.Ks = (*Ks)[i];
                        c.Cs = (*Cs)[i];
                        face.push_back(patchStart_[pi] + i);
                        co.push_back(c);
                    }
                }
                nutkRoughFace_.copyFrom(face);
                nutkRoughCo_.copyFrom(co);
            }
            // nut's own condition on each face of a patch that is not a wall, for nonWallNutPatches. The reader has refused
            // every other type there by name (turbulence_setup.cuh, guardNonWallNut) and a nut wall function there
            // (guardWallFn), as OpenFOAM's nutWallFunctionFvPatchScalarField::checkType does. A wall's faces stay with its
            // wall function
            std::vector<label> kind;
            std::vector<scalar> ref;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                const fvPatchField<scalar>* pf = nut->boundary[pi].get();
                label kd = NutPatchUntouched;
                std::vector<scalar> rv = pf->value();
                if (!nutWallPatch(pi))
                {
                    if (dynamic_cast<const TurbulentInletPatchField<scalar>*>(pf))
                    {
                        kd = NutPatchUntouched;
                    }
                    else if (dynamic_cast<const OutletInletPatchField<scalar>*>(pf))
                    {
                        kd = NutPatchOutletInlet;
                        rv = pf->refValues();
                    }
                    else if (dynamic_cast<const InletOutletPatchField<scalar>*>(pf))   // inletOutlet and freestream
                    {
                        kd = NutPatchInletOutlet;
                        rv = pf->refValues();
                    }
                    else if (pf->bcCategory() == 1)
                    {
                        kd = NutPatchFixed;
                    }
                    else if (dynamic_cast<const CalculatedPatchField<scalar>*>(pf))
                    {
                        kd = NutPatchCalculated;
                    }
                    else if (dynamic_cast<const ZeroGradientPatchField<scalar>*>(pf)
                             || dynamic_cast<const SymmetryPlanePatchField<scalar>*>(pf)
                             || dynamic_cast<const WedgePatchField<scalar>*>(pf)
                             || dynamic_cast<const EmptyPatchField<scalar>*>(pf))
                    {
                        kd = NutPatchCell;
                    }
                }
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    kind.push_back(kd);
                    ref.push_back(static_cast<std::size_t>(i) < rv.size() ? rv[i] : scalar(0));
                }
            }
            nutPatchKind_.copyFrom(kind);
            nutPatchRef_.copyFrom(ref);
            spaldingControls_ = spaldingFaceControls(*nut, fvp);
        }
        {
            // Wall-face -> boundary-face index. buildDeviceWallData walks fvp keeping the TURBULENCE WALL
            // patches (isTurbWallPatch: type=="wall" AND named by the epsilon/omega BC); DeviceBoundary
            // walks the same fvp skipping cyclic/cyclicAMI (a wall is neither), so the wall faces are a
            // subsequence of the boundary faces and this map is just the running count. The two MUST use
            // the same predicate or the map silently points at the wrong faces.
            std::vector<label> wfb;
            label bi = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                for (label i = 0; i < fvp[pi].size; ++i, ++bi)
                    if (isTurbWallPatch(fvp, pi, ctl_.turbWallPatch)) wfb.push_back(bi);
            }
            if (!wfb.empty()) wfBndIdx_.copyFrom(wfb);
        }
        // all-extrapolated boundary -> gathers a cell field to boundary faces (nuEff_bnd = adjacent cell value)
        {
            std::vector<label> ty, fc;
            std::vector<scalar> ref, dc, ms;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    ty.push_back(0);
                    fc.push_back(fvp[pi].faceCells[i]);
                    ref.push_back(0.0);
                    dc.push_back(fvp[pi].deltaCoeffs[i]);
                    ms.push_back(g.magSf()[fvp[pi].start + i]);
                }
            }
            dbExtrap_.n = (int)ty.size();
            dbExtrap_.bcType.copyFrom(ty);
            dbExtrap_.refValue.copyFrom(ref);
            dbExtrap_.deltaCoeffs.copyFrom(dc);
            dbExtrap_.magSf.copyFrom(ms);
            dbExtrap_.faceCell.copyFrom(fc);
            dbExtrap_.valueFraction.copyFrom(std::vector<scalar>(ty.size(), 0.0));
            dbExtrap_.mixedMask.copyFrom(std::vector<label>(ty.size(), 0));
        }
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            if (U.boundary[pi]->wedgeFaceT())   // axisymmetric wedge: the value is the ROTATED cell value
            {
                hasWedge_ = true;
                break;
            }
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            if (U.boundary[pi]->bcCategory() == 3)   // inletOutlet
            {
                hasInletOutletU_ = true;
                break;
            }
        // U's fixedGradient faces, where HbyA keeps its own extrapolated value (see fgHbyAMaskU_)
        {
            std::vector<label> fg;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                const bool isFg = dynamic_cast<const FixedGradientPatchField<vector>*>(U.boundary[pi].get()) != nullptr
                               && U.boundary[pi]->assignable();
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    fg.push_back(isFg ? 1 : 0);
                }
                hasFixedGradientU_ = hasFixedGradientU_ || (isFg && fvp[pi].size > 0);
            }
            if (hasFixedGradientU_)
            {
                fgHbyAMaskU_.copyFrom(fg);
            }
        }
        // U's permeableAlphaPressureInletOutletVelocity faces (see updatePermeableU). With `alpha` named its updateCoeffs
        // looks the phase fraction's patch field up (.C:160-163), which no field of these drivers is.
        {
            std::vector<label> pm;
            std::vector<scalar> nx;
            std::vector<scalar> ny;
            std::vector<scalar> nz;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                const auto* pa =
                    dynamic_cast<const PermeableAlphaPressureInletOutletVelocityPatchField*>(U.boundary[pi].get());
                if (pa && pa->alphaFieldName() != "none")
                {
                    throw std::runtime_error("brae: permeableAlphaPressureInletOutletVelocity on patch '" + fvp[pi].name +
                                             "' names `alpha " + pa->alphaFieldName() + "`, a phase fraction this "
                                             "single-phase solver does not have; OpenFOAM's lookup of it fails the same way");
                }
                // ...and its pressureInletOutletParSlipVelocity faces (2), the same update with the cells' tangential
                // velocity in the refValue (deviceUpdateParSlipPiov)
                const auto* ps =
                    dynamic_cast<const PressureInletOutletParSlipVelocityPatchField*>(U.boundary[pi].get());
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    pm.push_back(pa ? 1 : (ps ? 2 : 0));
                    nx.push_back(fvp[pi].nf[i].x);
                    ny.push_back(fvp[pi].nf[i].y);
                    nz.push_back(fvp[pi].nf[i].z);
                }
                hasPermeableU_ = hasPermeableU_ || ((pa || ps) && fvp[pi].size > 0);
                hasParSlipU_ = hasParSlipU_ || (ps && fvp[pi].size > 0);
            }
            if (hasPermeableU_)
            {
                permMaskU_.copyFrom(pm);
                permNx_.copyFrom(nx);
                permNy_.copyFrom(ny);
                permNz_.copyFrom(nz);
            }
        }
        // U's pressure-driven velocity inlets (see updatePressureFluxU)
        {
            std::vector<label> kind;
            std::vector<label> mask;
            std::vector<scalar> nk[3];
            std::vector<scalar> dk[3];
            std::vector<label> uStart;
            std::vector<label> uCount;
            label offset = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                const auto* pf = dynamic_cast<const PressureFluxVelocityPatchField*>(U.boundary[pi].get());
                const label k = pf ? static_cast<label>(pf->kind()) : 0;
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    kind.push_back(k);
                    mask.push_back(pf ? 1 : 0);
                    nk[0].push_back(fvp[pi].nf[i].x);
                    nk[1].push_back(fvp[pi].nf[i].y);
                    nk[2].push_back(fvp[pi].nf[i].z);
                    const vector d = (pf && !pf->direction().empty()) ? pf->direction()[i] : vector{0, 0, 0};
                    dk[0].push_back(d.x);
                    dk[1].push_back(d.y);
                    dk[2].push_back(d.z);
                }
                if (pf && pf->kind() == PressureFluxKind::InletUniform && fvp[pi].size > 0)
                {
                    uStart.push_back(offset);
                    uCount.push_back(fvp[pi].size);
                }
                hasPressureFluxU_ = hasPressureFluxU_ || (pf && fvp[pi].size > 0);
                offset += fvp[pi].size;
            }
            if (hasPressureFluxU_)
            {
                pfKindU_.copyFrom(kind);
                pfMaskU_.copyFrom(mask);
                std::vector<label> fixedKind(kind.size(), 0);
                for (std::size_t i = 0; i < kind.size(); ++i)
                {
                    const bool fixedValueKind = kind[i] == static_cast<label>(PressureFluxKind::Inlet)
                                             || kind[i] == static_cast<label>(PressureFluxKind::InletUniform)
                                             || kind[i] == static_cast<label>(PressureFluxKind::Directed);
                    fixedKind[i] = fixedValueKind ? 1 : 0;
                    pfHasFixedKind_ = pfHasFixedKind_ || fixedValueKind;
                }
                pfFixedU_.copyFrom(fixedKind);
                for (int c = 0; c < 3; ++c)
                {
                    pfN_[c].copyFrom(nk[c]);
                    pfDir_[c].copyFrom(dk[c]);
                }
                pfUniformStart_.copyFrom(uStart);
                pfUniformCount_.copyFrom(uCount);
            }
        }
        // p's fixedFluxExtrapolatedPressure faces where U fixes its value: HbyA keeps its cell's value there
        // (constrainHbyATakesU), where U's descriptor gave U_b
        {
            std::vector<label> mask;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                const bool cell = !U.boundary[pi]->assignable()
                               && !constrainHbyATakesU(*U.boundary[pi], *p.boundary[pi]);
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    mask.push_back(cell ? 1 : 0);
                }
                hasFfepP_ = hasFfepP_ || (cell && fvp[pi].size > 0);
            }
            if (hasFfepP_)
            {
                ffepMaskP_.copyFrom(mask);
            }
        }
        // p's uniformDensityHydrostaticPressure patches (updateHydrostaticP)
        {
            label off = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                if (const auto* h = dynamic_cast<const UniformDensityHydrostaticPressurePatchField*>(p.boundary[pi].get()))
                {
                    const std::vector<scalar> v = h->hydrostaticValues();
                    for (label i = 0; i < fvp[pi].size; ++i)
                    {
                        uhFacesP_.push_back(off + i);
                        uhValueP_.push_back(v[static_cast<std::size_t>(i)]);
                        relaxFacesP_.push_back(off + i);
                    }
                }
                off += fvp[pi].size;
            }
        }
        // p's syringePressure and plenumPressure patches (updatePressureFamilyState). plenumPressure's mass flow rate is
        // -gSum(rho*phi) of a volumetric flux, which needs its `rho`, and -gSum(phi) of a mass flux, which must not have one:
        // OpenFOAM stops at the first updateCoeffs otherwise (plenumPressureFvPatchScalarField.C:213-243)
        {
            label off = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                if (const auto* sp = dynamic_cast<const SyringePressurePatchField*>(p.boundary[pi].get()))
                {
                    syringeP_.push_back(SyringeP{fvp[pi].name, off, fvp[pi].size, sp->state()});
                }
                if (const auto* pp = dynamic_cast<const PlenumPressurePatchField*>(p.boundary[pi].get()))
                {
                    plenumP_.push_back(PlenumP{fvp[pi].name, off, fvp[pi].size, pp->state()});
                }
                if (dynamic_cast<const SyringePressurePatchField*>(p.boundary[pi].get())
                    || dynamic_cast<const PlenumPressurePatchField*>(p.boundary[pi].get()))
                {
                    for (label i = 0; i < fvp[pi].size; ++i)
                    {
                        relaxFacesP_.push_back(off + i);
                    }
                }
                off += fvp[pi].size;
            }
        }
        // p's outletMachNumberPressure patches (updateOutletMachP): a fixedValue whose value pEqn.H's matrix construction
        // sets, which p.relax() then blends with prevIter as it does the hydrostatic and plenum faces (relaxFacesP_)
        {
            label off = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                if (const auto* om = dynamic_cast<const OutletMachNumberPressurePatchField*>(p.boundary[pi].get()))
                {
                    OutletMachP e;
                    e.name = fvp[pi].name;
                    e.start = off;
                    e.count = fvp[pi].size;
                    e.c = om->coeffs();
                    e.magSf.assign(fvp[pi].magSf.begin(), fvp[pi].magSf.begin() + fvp[pi].size);
                    outletMachP_.push_back(std::move(e));
                    for (label i = 0; i < fvp[pi].size; ++i)
                    {
                        relaxFacesP_.push_back(off + i);
                    }
                }
                off += fvp[pi].size;
            }
        }
        // U's supersonicFreestream patches (updateSupersonicFreestreamU): mixed faces (mixedMask), whose stored values the
        // assembly's fvc::grad(U) reads (UbStored_, as every mixed U face's)
        {
            label off = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                if (const auto* ss = dynamic_cast<const SupersonicFreestreamPatchField*>(U.boundary[pi].get()))
                {
                    SupersonicU e;
                    e.name = fvp[pi].name;
                    e.start = off;
                    e.count = fvp[pi].size;
                    e.c = ss->coeffs();
                    e.nf.assign(fvp[pi].nf.begin(), fvp[pi].nf.begin() + fvp[pi].size);
                    e.faceCells.assign(fvp[pi].faceCells.begin(), fvp[pi].faceCells.begin() + fvp[pi].size);
                    supersonicU_.push_back(std::move(e));
                }
                off += fvp[pi].size;
            }
        }
        // p's rotatingTotalPressure patches (updateTotalPressure)
        {
            label off = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                if (const auto* r = dynamic_cast<const RotatingTotalPressurePatchField*>(p.boundary[pi].get()))
                {
                    RotatingTotalP e;
                    e.start = off;
                    e.Cf.assign(fvp[pi].Cf.begin(), fvp[pi].Cf.begin() + fvp[pi].size);
                    e.omega = r->omega();
                    rotTotalP_.push_back(std::move(e));
                }
                off += fvp[pi].size;
            }
        }
        // U's swirlFlowRateInletVelocity patches (see updateSwirlFlowRateMassU)
        {
            std::vector<label> mask;
            std::vector<scalar> tk[3];
            std::vector<scalar> nk[3];
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                const auto* gi = dynamic_cast<const GeometricInletVelocityPatchField*>(U.boundary[pi].get());
                const bool swirl = gi && gi->kind() == GeometricInletKind::SwirlFlowRate;
                std::vector<vector> tang;
                std::vector<vector> normal;
                if (swirl)
                {
                    gi->swirlFlowRateTerms(tang, normal);
                }
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    const std::size_t f = static_cast<std::size_t>(i);
                    const vector t = swirl ? tang[f] : vector{0, 0, 0};
                    const vector nn = swirl ? normal[f] : vector{0, 0, 0};
                    mask.push_back(swirl ? 1 : 0);
                    tk[0].push_back(t.x);
                    tk[1].push_back(t.y);
                    tk[2].push_back(t.z);
                    nk[0].push_back(nn.x);
                    nk[1].push_back(nn.y);
                    nk[2].push_back(nn.z);
                }
                hasSwirlFlowRateU_ = hasSwirlFlowRateU_ || (swirl && fvp[pi].size > 0);
            }
            if (hasSwirlFlowRateU_)
            {
                swMask_.copyFrom(mask);
                for (int c = 0; c < 3; ++c)
                {
                    swTang_[c].copyFrom(tk[c]);
                    swNormal_[c].copyFrom(nk[c]);
                }
            }
        }
        // U's flow-rate outlets and extrapolated flowRateInletVelocity patches (see updateScaledProfileU)
        {
            std::vector<label> pStart;
            std::vector<label> pCount;
            std::vector<scalar> pSign;
            std::vector<scalar> pRate;
            std::vector<label> pInStart;
            std::vector<label> pInCount;
            std::vector<scalar> nk[3];
            std::vector<label> offsetOf(fvp.size(), -1);
            label offset = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                offsetOf[pi] = offset;
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    nk[0].push_back(fvp[pi].nf[i].x);
                    nk[1].push_back(fvp[pi].nf[i].y);
                    nk[2].push_back(fvp[pi].nf[i].z);
                }
                offset += fvp[pi].size;
            }
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                const auto* sp = dynamic_cast<const ScaledProfileVelocityPatchField*>(U.boundary[pi].get());
                if (!sp || offsetOf[pi] < 0)
                {
                    continue;
                }
                label inStart = -1;
                label inCount = 0;
                if (sp->kind() == ScaledProfileKind::MatchedOutlet)
                {
                    std::size_t qi = fvp.size();
                    for (std::size_t q = 0; q < fvp.size(); ++q)
                    {
                        if (fvp[q].name == sp->inletPatch())
                        {
                            qi = q;
                        }
                    }
                    if (qi == fvp.size() || offsetOf[qi] < 0)
                    {
                        throw std::runtime_error("brae: matchedFlowRateOutletVelocity on patch " + fvp[pi].name
                                                 + " names inletPatch '" + sp->inletPatch() + "', which is not an "
                                                 "uncoupled patch of this mesh (OpenFOAM stops on a missing one, "
                                                 "matchedFlowRateOutletVelocityFvPatchVectorField.C:199-204)");
                    }
                    // the rate is read off the inlet's patch value, which the device holds in refValue for a fixedValue
                    // face and a valueFraction-1 mixed one
                    const int cat = U.boundary[qi]->bcCategory();
                    const bool readable = cat == 1 || cat == 9
                                       || dynamic_cast<const ScaledProfileVelocityPatchField*>(U.boundary[qi].get());
                    if (!readable)
                    {
                        throw std::runtime_error("brae: matchedFlowRateOutletVelocity on patch " + fvp[pi].name
                                                 + " matches inletPatch '" + sp->inletPatch() + "', whose condition "
                                                 "keeps its value where this driver does not read it; brae matches a "
                                                 "fixedValue-family inlet only");
                    }
                    inStart = offsetOf[qi];
                    inCount = fvp[qi].size;
                }
                pStart.push_back(offsetOf[pi]);
                pCount.push_back(fvp[pi].size);
                pSign.push_back(sp->sign());
                pRate.push_back(sp->rate());
                pInStart.push_back(inStart);
                pInCount.push_back(inCount);
                spName_.push_back(fvp[pi].name);
                spMass_.push_back(sp->mass() ? 1 : 0);
                spRhoFallback_.push_back(sp->rhoFallback());
                spMatched_.push_back(inStart >= 0 ? 1 : 0);
                if (sp->mass() && sp->densityField() == "thermo:rho")
                {
                    spThermoRho_.emplace_back(offsetOf[pi], fvp[pi].size);
                }
            }
            hasScaledProfileU_ = !pStart.empty();
            if (hasScaledProfileU_)
            {
                std::vector<label> faces(static_cast<std::size_t>(offset), 0);
                for (std::size_t k = 0; k < pStart.size(); ++k)
                {
                    for (label j = 0; j < pCount[k]; ++j)
                    {
                        faces[static_cast<std::size_t>(pStart[k] + j)] = 1;
                    }
                }
                spFaceU_.copyFrom(faces);
                spStart_.copyFrom(pStart);
                spCount_.copyFrom(pCount);
                spSign_.copyFrom(pSign);
                spRate_.copyFrom(pRate);
                spMassD_.copyFrom(spMass_);
                spRhoFallbackD_.copyFrom(spRhoFallback_);
                spInStart_.copyFrom(pInStart);
                spInCount_.copyFrom(pInCount);
                for (int c = 0; c < 3; ++c)
                {
                    spN_[c].copyFrom(nk[c]);
                }
            }
        }
        // fixedMean, fixedMeanOutletInlet, copiedFixedValue and directionMixed (setGenericUpdates)
        setGenericUpdates(fvp, U, p, k);
        // ...and pressurePIDControlInletVelocity (setPidControlU)
        setPidControlU(m, g, fvp, U);
        // ...and the opening baffles (setActiveBaffles)
        setActiveBaffles(g, fvp, U, cyclics);
        // any freestreamVelocity/Pressure (mixed) far-field patch present -> run the per-step valueFraction update.
        // A wedge also reports category 5 and must NOT count: its valueFraction is geometry, not a flux sign
        // (see the mixedMask comment in buildDeviceVectorBoundary), so a purely axisymmetric case has no
        // per-step valueFraction to update at all. Nor does directionMixed, whose valueFraction is the file's, and
        // whose HbyA constraint is taken by its own mask (dmixFaceU_)
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            if ((U.boundary[pi]->bcCategory() == 5 && !U.boundary[pi]->wedgeFaceT()
                 && !dynamic_cast<const DirectionMixedPatchField*>(U.boundary[pi].get()))
             || p.boundary[pi]->bcCategory() == 5)
            {
                hasMixed_ = true;
                break;
            }
        // the freestream family's stored Up, as read: OpenFOAM's mixed constructor keeps the file's `value`
        // (freestreamVelocityFvPatchVectorField.C:55-58) and so does the host field (MixedPatchField), so a
        // start from a written state -- potentialFoam's, or a restart -- begins with OpenFOAM's own Up
        static const bool reevaluateFreestream = std::getenv("BRAE_CONTROL_FREESTREAM_REEVALUATE") != nullptr;
        if (hasMixed_ && !reevaluateFreestream)
        {
            std::vector<scalar> ub[3];
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                const std::vector<vector>& v = U.boundary[pi]->value();
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    // an `empty` patch holds no values; its faces are never in the freestream mask
                    const vector u = static_cast<std::size_t>(i) < v.size() ? v[static_cast<std::size_t>(i)] : vector{0, 0, 0};
                    ub[0].push_back(u.x);
                    ub[1].push_back(u.y);
                    ub[2].push_back(u.z);
                }
            }
            if (static_cast<int>(ub[0].size()) != dbU_.comp[0].n)
                throw std::runtime_error("brae: U's stored patch values do not span the device boundary ("
                                         + std::to_string(ub[0].size()) + " faces against "
                                         + std::to_string(dbU_.comp[0].n) + ")");
            for (int k = 0; k < 3; ++k) UbStored_[k].copyFrom(ub[k]);
            std::vector<scalar> pb;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                const std::vector<scalar>& v = p.boundary[pi]->value();
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    // an `empty` patch holds no values; its faces are never in the freestream mask
                    pb.push_back(static_cast<std::size_t>(i) < v.size() ? v[static_cast<std::size_t>(i)] : scalar(0));
                }
            }
            if (static_cast<int>(pb.size()) != dbP_.n)
                throw std::runtime_error("brae: p's stored patch values do not span the device boundary");
            pbStored_.copyFrom(pb);
        }
        // ADVECTIVE U patches: which faces, and each patch's lInf and fieldInf, on the layout of the stored values above. Their
        // refValue and valueFraction are rebuilt by updateAdvective at every updateCoeffs OpenFOAM runs (the momentum
        // assembly and the evaluates after it); the construction state the device builder took from the host field is
        // the dictionary constructor's (AdvectivePatchField).
        {
            std::vector<label> am;
            std::vector<scalar> al;
            std::vector<scalar> as;
            std::vector<scalar> af[3];
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                const auto* adv = dynamic_cast<const AdvectivePatchField<vector>*>(U.boundary[pi].get());
                if (adv)
                {
                    hasAdvective_ = true;
                }
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    // 2: acousticWaveTransmissive, its speed the constant advectiveSpeed (advectiveUpdateKernel)
                    am.push_back(adv ? (adv->constantSpeed() ? 2 : 1) : 0);
                    al.push_back(adv ? adv->lInf() : scalar(0));
                    as.push_back(adv ? adv->advectiveSpeed() : scalar(0));
                    af[0].push_back(adv ? adv->fieldInf().x : scalar(0));
                    af[1].push_back(adv ? adv->fieldInf().y : scalar(0));
                    af[2].push_back(adv ? adv->fieldInf().z : scalar(0));
                }
            }
            if (hasAdvective_)
            {
                if (static_cast<int>(am.size()) != dbU_.comp[0].n)
                {
                    throw std::runtime_error("brae: U's advective faces do not span the device boundary");
                }
                // the old-time patch values come from the stored ones, which the control below turns off
                if (!freestreamStored())
                {
                    throw std::runtime_error(
                        "brae: an advective U patch needs U's stored patch values, which BRAE_CONTROL_FREESTREAM_REEVALUATE "
                        "turns off. Refusing the combination.");
                }
                advMask_.copyFrom(am);
                advLInf_.copyFrom(al);
                advSpeed_.copyFrom(as);
                for (int k = 0; k < 3; ++k)
                {
                    advFInf_[k].copyFrom(af[k]);
                }
            }
        }
        // DIGITAL-FILTER INLETS: each patch's faces on the mesh points (the AMI's source), the points they use (the box's
        // bounding box), and its normals and areas, on the layout of dbU_
        {
            label offset = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                const auto* dfm = dynamic_cast<const TurbulentDigitalFilterInletPatchField*>(U.boundary[pi].get());
                if (dfm)
                {
                    DfmInlet in;
                    in.gen = dfm->generator();
                    in.offset = offset;
                    in.count = fvp[pi].size;
                    in.data.faces.points = &m.points();
                    std::vector<char> used(m.points().size(), 0);
                    for (label i = 0; i < fvp[pi].size; ++i)
                    {
                        const label f = fvp[pi].start + i;
                        std::vector<label> face(static_cast<std::size_t>(m.faceSize(f)));
                        for (label k = 0; k < m.faceSize(f); ++k)
                        {
                            face[static_cast<std::size_t>(k)] = m.faceVert(f, k);
                            if (!used[static_cast<std::size_t>(face[static_cast<std::size_t>(k)])])
                            {
                                used[static_cast<std::size_t>(face[static_cast<std::size_t>(k)])] = 1;
                                in.data.points.push_back(m.points()[static_cast<std::size_t>(face[static_cast<std::size_t>(k)])]);
                            }
                        }
                        in.data.faces.faces.push_back(std::move(face));
                        in.data.nf.push_back(fvp[pi].nf[i]);
                        in.data.Sf.push_back(g.Sf()[f]);
                        in.data.magSf.push_back(g.magSf()[f]);
                    }
                    dfm_.push_back(std::move(in));
                }
                const auto* dfsem = dynamic_cast<const TurbulentDFSEMInletPatchField*>(U.boundary[pi].get());
                if (dfsem)
                {
                    DfsemInlet in;
                    in.gen = dfsem->generator();
                    in.offset = offset;
                    in.count = fvp[pi].size;
                    in.data.faces.points = &m.points();
                    for (label i = 0; i < fvp[pi].size; ++i)
                    {
                        const label f = fvp[pi].start + i;
                        std::vector<label> face(static_cast<std::size_t>(m.faceSize(f)));
                        for (label k = 0; k < m.faceSize(f); ++k)
                        {
                            face[static_cast<std::size_t>(k)] = m.faceVert(f, k);
                        }
                        in.data.faces.faces.push_back(std::move(face));
                        in.data.nf.push_back(fvp[pi].nf[i]);
                        in.data.Sf.push_back(g.Sf()[f]);
                        in.data.magSf.push_back(g.magSf()[f]);
                        in.data.Cf.push_back(fvp[pi].Cf[i]);
                        in.data.deltaCoeffs.push_back(fvp[pi].deltaCoeffs[i]);
                    }
                    dfsem_.push_back(std::move(in));
                }
                const auto* ti = dynamic_cast<const TurbulentFluctuationInletPatchField*>(U.boundary[pi].get());
                if (ti)
                {
                    TurbInlet in;
                    in.state = ti->state();
                    in.offset = offset;
                    in.count = fvp[pi].size;
                    in.value = U.boundary[pi]->value();
                    turbInlet_.push_back(std::move(in));
                }
                const auto* mp = dynamic_cast<const MappedFixedValuePatchField*>(U.boundary[pi].get());
                // ...but not the two internal-value types, which derive from it and are sampled with their writes below
                // (unit MAP2)
                if (mp && !dynamic_cast<const MappedInternalValuePatchField*>(mp))
                {
                    // mappedField: the sampling its own dictionary gives, in place of the mesh patch's
                    // (mappedFieldFvPatchField.C:47-58). A nearestPatchFace sampler is a Mapped2U (kind Field) below
                    PatchInfo info = m.patches()[pi];
                    if (const auto* mf = dynamic_cast<const MappedFieldPatchField*>(mp))
                    {
                        info = mapped::ownSampling(info, mf->sampling());
                    }
                    if (!(info.type == "mappedPatch" && info.mappedSampleMode == "nearestPatchFace"))
                    {
                        mapped_.push_back(mappedInletOf(m, g, fvp[pi], info, *mp, offset));
                    }
                }
                offset += fvp[pi].size;
            }
            if ((!dfm_.empty() || !dfsem_.empty() || !turbInlet_.empty() || !mapped_.empty()) && offset != dbU_.comp[0].n)
            {
                throw std::runtime_error("brae: the digital-filter inlets' faces do not span the device boundary");
            }
        }
        // THE REST OF THE MAPPED FAMILY ON U (unit U04): timeVaryingMappedFixedValue's time table, outletMappedUniformInlet
        // and mappedFlowRate, each on the uncoupled boundary layout of dbU_ (the coupled patches skipped, as above)
        {
            std::vector<label> start(fvp.size(), -1);
            label offset = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                start[pi] = offset;
                offset += fvp[pi].size;
            }
            auto patchIndex = [&](const std::string& name) -> label
            {
                for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                {
                    if (fvp[pi].name == name)
                    {
                        return static_cast<label>(pi);
                    }
                }
                return -1;
            };
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (start[pi] < 0)
                {
                    continue;
                }
                const auto* tv = dynamic_cast<const TimeVaryingMappedPatchField<vector>*>(U.boundary[pi].get());
                // ...and a freestream whose freestreamBC is one: OpenFOAM evaluates it into the refValue at every update
                // of U (freestreamFvPatchField.C:178-182), which is the refValue slot this writes
                const auto* fs = dynamic_cast<const FreestreamBCPatchField<vector>*>(U.boundary[pi].get());
                if (fs && fs->subEvaluated())
                {
                    tv = dynamic_cast<const TimeVaryingMappedPatchField<vector>*>(&fs->freestreamBC());
                }
                if (tv && tv->hasTimeTable())
                {
                    TimeVaryingMappedU e;
                    e.offset = start[pi];
                    e.count = fvp[pi].size;
                    e.field = std::make_shared<const TimeVaryingMappedPatchField<vector>>(*tv);
                    tvMappedU_.push_back(e);
                }
                const auto* om = dynamic_cast<const OutletMappedUniformInletPatchField*>(U.boundary[pi].get());
                if (om)
                {
                    OutletMappedU e;
                    e.offset = start[pi];
                    e.count = fvp[pi].size;
                    for (const OutletMappedUniformInletPatchField::Outlet& o : om->outlets())
                    {
                        const label oi = patchIndex(o.name);
                        // .C:315-323: an outlet that is no patch of the mesh is a fatal error
                        if (oi < 0)
                        {
                            throw std::runtime_error("brae: outletMappedUniformInlet patch '" + fvp[pi].name
                                                     + "': unable to find outlet patch " + o.name + ".");
                        }
                        if (start[static_cast<std::size_t>(oi)] < 0)
                        {
                            throw std::runtime_error("brae: outletMappedUniformInlet patch '" + fvp[pi].name
                                                     + "': its outlet '" + o.name + "' is a coupled patch, whose values "
                                                     "this solver does not keep on the uncoupled layout; refused.");
                        }
                        const FvPatch& op = fvp[static_cast<std::size_t>(oi)];
                        e.outletStart.push_back(start[static_cast<std::size_t>(oi)]);
                        e.outletCount.push_back(op.size);
                        std::vector<scalar> a;
                        for (label i = 0; i < op.size; ++i)
                        {
                            a.push_back(g.magSf()[op.start + i]);
                        }
                        e.outletMagSf.push_back(std::move(a));
                        e.fraction.push_back(o.fraction);
                        e.shift.push_back(o.offset);
                        e.timeDelay.push_back(o.timeDelay);
                        e.historyKey.push_back(outletMapKey(fvp[pi].name, o.name));
                    }
                    e.name = fvp[pi].name;
                    outletMappedU_.push_back(std::move(e));
                }
                if (dynamic_cast<const MappedFlowRatePatchField*>(U.boundary[pi].get()))
                {
                    const PatchInfo& info = m.patches()[pi];
                    const std::vector<label> sampled = nearestPatchFaces(m, g, fvp[pi], info, fvp);
                    const label si = patchIndex(info.mappedSamplePatch);
                    if (si < 0 || start[static_cast<std::size_t>(si)] < 0)
                    {
                        throw std::runtime_error("brae: mappedFlowRate patch '" + fvp[pi].name + "': its samplePatch '"
                                                 + info.mappedSamplePatch + "' is not an uncoupled patch of this mesh.");
                    }
                    MappedFlowRateU e;
                    e.offset = start[pi];
                    e.count = fvp[pi].size;
                    for (label i = 0; i < fvp[pi].size; ++i)
                    {
                        e.sampled.push_back(start[static_cast<std::size_t>(si)] + sampled[static_cast<std::size_t>(i)]);
                        e.nf.push_back(fvp[pi].nf[i]);
                        e.magSf.push_back(g.magSf()[fvp[pi].start + i]);
                    }
                    mappedFlowRateU_.push_back(std::move(e));
                }
            }
        }
        // THE REST OF THE MAPPED FAMILY ON U (unit MAP2): mappedMixed, mappedMixedField, mappedFixedInternalValue,
        // mappedFixedPushedInternalValue and mappedVelocityFlux, on the uncoupled boundary layout of dbU_ as above. Each
        // samples by nearestPatchFace (nearestPatchFaces: a collocated face of samplePatch), the pushed type by nearestCell
        // too (mappedInletOf); every other mode, region and offset form is refused by name there
        {
            std::vector<label> start(fvp.size(), -1);
            label offset = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                start[pi] = offset;
                offset += fvp[pi].size;
            }
            auto patchIndex = [&](const std::string& name) -> label
            {
                for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                {
                    if (fvp[pi].name == name)
                    {
                        return static_cast<label>(pi);
                    }
                }
                return -1;
            };
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                const fvPatchField<vector>* b = U.boundary[pi].get();
                const auto* mm = dynamic_cast<const MappedMixedPatchField*>(b);
                const auto* iv = dynamic_cast<const MappedInternalValuePatchField*>(b);
                const auto* fx = dynamic_cast<const MappedVelocityFluxPatchField*>(b);
                // mapped and mappedField sampling by nearestPatchFace: mappedFixedValueFvPatchField::updateCoeffs
                // (.C:114-135), the sampled patch's values (mappedPatchFieldBase.C:696-724) and setAverage, which is the
                // pushed type's update without its write (kind Field)
                const auto* fv = iv ? nullptr : dynamic_cast<const MappedFixedValuePatchField*>(b);
                const auto* fvField = fv ? dynamic_cast<const MappedFieldPatchField*>(fv) : nullptr;
                bool fvFace = false;
                if (fv)
                {
                    PatchInfo fi = m.patches()[pi];
                    if (fvField)
                    {
                        fi = mapped::ownSampling(fi, fvField->sampling());
                    }
                    fvFace = fi.type == "mappedPatch" && fi.mappedSampleMode == "nearestPatchFace";
                }
                if (!mm && !iv && !fx && !fvFace)
                {
                    continue;
                }
                const std::string who = "brae: " + std::string(mm ? (mm->ownSampling() ? "mappedMixedField" : "mappedMixed")
                                                               : (fx ? "mappedVelocityFlux"
                                                                     : (fvFace ? (fvField ? "mappedField" : "mapped")
                                                                               : (iv->pushed()
                                                                                  ? "mappedFixedPushedInternalValue"
                                                                                  : "mappedFixedInternalValue"))))
                                        + " patch '" + fvp[pi].name + "': ";
                if (start[pi] < 0)
                {
                    throw std::runtime_error(who + "a coupled patch cannot carry it.");
                }
                Mapped2U e;
                e.name = fvp[pi].name;
                e.offset = start[pi];
                e.count = fvp[pi].size;
                e.kind = mm ? Mapped2U::Mixed
                            : (fx ? Mapped2U::VelocityFlux
                                  : (fvFace ? Mapped2U::Field
                                            : (iv->pushed() ? Mapped2U::Pushed : Mapped2U::InternalValue)));
                // mappedMixedField and mappedField: the sampling their own dictionary gives, in place of the mesh patch's
                // (mappedMixedFieldFvPatchField.C:54-64, mappedFieldFvPatchField.C:47-58)
                PatchInfo info = m.patches()[pi];
                if (mm && mm->ownSampling())
                {
                    info = mapped::ownSampling(info, mm->sampling());
                }
                if (fvField)
                {
                    info = mapped::ownSampling(info, fvField->sampling());
                }
                if (iv)
                {
                    e.setAverage = iv->setAverage();
                    e.average = iv->average();
                }
                if (fvFace)
                {
                    e.setAverage = fv->setAverage();
                    e.average = fv->average();
                }
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    e.magSf.push_back(g.magSf()[fvp[pi].start + i]);
                }
                const bool nearestCell = info.type == "mappedPatch" && info.mappedSampleMode == "nearestCell";
                if (nearestCell && e.kind == Mapped2U::Pushed)
                {
                    // mapped's sampling, the pushed type's own (mappedFixedPushedInternalValueFvPatchField.C:104-105)
                    MappedInlet in = mappedInletOf(m, g, fvp[pi], info, *iv, start[pi]);
                    e.sampleCells = std::move(in.cells);
                    e.cellSampling = true;
                }
                else
                {
                    if (nearestCell && e.kind == Mapped2U::InternalValue)
                    {
                        throw std::runtime_error(who + "Cannot apply nearestCell mapping mode (OpenFOAM stops on it, "
                                                 "mappedFixedInternalValueFvPatchField.C:123-134).");
                    }
                    if (nearestCell && e.kind == Mapped2U::VelocityFlux)
                    {
                        throw std::runtime_error(who + "it can not be used in 'nearestCell' mode (OpenFOAM stops on it, "
                                                 "mappedVelocityFluxFixedValueFvPatchField.C:110-120).");
                    }
                    if (nearestCell && e.kind == Mapped2U::Mixed)
                    {
                        throw std::runtime_error(who + "sampleMode nearestCell: its update takes the sampled patch's cells "
                                                 "through samplePolyPatch() and a map built over cells "
                                                 "(mappedPatchFieldBase.C:819-850), which OpenFOAM does not define for "
                                                 "that mode; only nearestPatchFace is ported. Refused.");
                    }
                    const std::vector<label> sampled = nearestPatchFaces(m, g, fvp[pi], info, fvp);
                    const label si = patchIndex(info.mappedSamplePatch);
                    if (si < 0 || start[static_cast<std::size_t>(si)] < 0)
                    {
                        throw std::runtime_error(who + "its samplePatch '" + info.mappedSamplePatch + "' is not an uncoupled "
                                                 "patch of this mesh.");
                    }
                    const FvPatch& sp = fvp[static_cast<std::size_t>(si)];
                    e.nbrLater = si > static_cast<label>(pi);
                    std::vector<label> nc;
                    for (label i = 0; i < fvp[pi].size; ++i)
                    {
                        const label j = sampled[static_cast<std::size_t>(i)];
                        e.nbrFaces.push_back(start[static_cast<std::size_t>(si)] + j);
                        nc.push_back(sp.faceCells[static_cast<std::size_t>(j)]);
                        e.myDelta.push_back(fvp[pi].deltaCoeffs[static_cast<std::size_t>(i)]);
                        e.nbrDelta.push_back(sp.deltaCoeffs[static_cast<std::size_t>(j)]);
                        e.nbrNf.push_back(sp.nf[static_cast<std::size_t>(j)]);
                    }
                    e.nbrCells.copyFrom(nc);
                    // the kinds that read the sampled patch's VALUES (mappedField's NEARESTPATCHFACE, mappedPatchFieldBase.C:
                    // 696-724; mappedVelocityFlux's newUValues, .C:197-206) read what the patch's last evaluate or assignment
                    // left. A zeroGradient patch holds its cells after an evaluate and `HbyA - rAtU*grad(p)`'s boundary
                    // value after the corrector's assignment, which this solver forms (captureMapped2Assigned); another type
                    // is refused by name
                    if (e.kind != Mapped2U::Mixed
                        && typeid(*U.boundary[static_cast<std::size_t>(si)]) != typeid(ZeroGradientPatchField<vector>))
                    {
                        throw std::runtime_error(who + "its samplePatch '" + sp.name + "' is not zeroGradient on U: the value "
                                                 "its update reads there is what that patch's last evaluate or the "
                                                 "corrector's assignment through its operator= left, which this solver "
                                                 "forms for a zeroGradient patch only. Refused.");
                    }
                }
                std::vector<label> mc(fvp[pi].faceCells.begin(), fvp[pi].faceCells.end());
                e.myCells.copyFrom(mc);
                // mappedPatchFieldBase::mappedWeightField (.C:889-940): the weight field's cells on each side, looked up by
                // name at the update. k, which a k-closure solves once an iteration after the pressure corrector, is the
                // same at both update points; any other field is refused by name
                if (mm && !mm->weightField().empty())
                {
                    const std::string& w = mm->weightField();
                    if (w != "k" || !ctl_.turbulent || ctl_.les || ctl_.sa)
                    {
                        throw std::runtime_error(who + "`weightField " + w + "` is not ported: only k under a RAS "
                                                 "k-closure.");
                    }
                    e.weight = 2;
                }
                // the internal-value kinds write their cells inside U's updateCoeffs (mappedFixedInternalValue
                // FvPatchField.C:181-183, mappedFixedPushedInternalValueFvPatchField.C:108-110): a patch evaluated before
                // this one in a correctBoundaryConditions reads its cells before that write, a later one after it, and
                // this solver evaluates every patch after its updates. Carried where no earlier patch has one of these
                // cells; refused otherwise
                if (e.kind == Mapped2U::InternalValue || e.kind == Mapped2U::Pushed)
                {
                    std::vector<char> mine(static_cast<std::size_t>(m.nCells()), 0);
                    std::vector<label> wc;
                    std::vector<label> wf;
                    // two faces on one cell: UIndirectList's assignment, in face order, leaves the last face's value
                    for (label i = fvp[pi].size - 1; i >= 0; --i)
                    {
                        const label c = mc[static_cast<std::size_t>(i)];
                        if (!mine[static_cast<std::size_t>(c)])
                        {
                            wc.push_back(c);
                            wf.push_back(i);
                        }
                        mine[static_cast<std::size_t>(c)] = 1;
                    }
                    e.writeCells.copyFrom(wc);
                    e.writeFaces.copyFrom(wf);
                    for (std::size_t pj = 0; pj < pi; ++pj)
                    {
                        if (fvp[pj].type == "empty")
                        {
                            continue;
                        }
                        for (const label c : fvp[pj].faceCells)
                        {
                            if (mine[static_cast<std::size_t>(c)])
                            {
                                throw std::runtime_error(who + "patch '" + fvp[pj].name + "', evaluated before it, has one "
                                                         "of its cells, which OpenFOAM's evaluate reads before this "
                                                         "patch's write and this solver after it. Refused.");
                            }
                        }
                    }
                }
                mapped2U_.push_back(std::move(e));
            }
            // The mixed pair's stored values (mappedMixed keeps the file's value, readValueEntry and no evaluate,
            // mappedMixedFvPatchField.C:75-87; mappedMixedField the evaluate of its file coefficients,
            // mixedFvPatchField.C:129-136), which the assembly's fvc::grad(U) and constrainHbyA read after updateMapped2U
            // has rebuilt the coefficients, are those of every mixed U face: UbStored_, seeded from the field as read
            // and refreshed where U is evaluated. CONTROL BRAE_CONTROL_FREESTREAM_REEVALUATE=1 re-derives them
        }
        // U's inletOutlet faces as read (InletOutletPatchField keeps the file's value until a flux reaches it): what the first
        // momentum assembly's fvc::grad(U) reads. CONTROL BRAE_CONTROL_IO_GRAD_REDERIVED=1: no stored copy, the faces
        // re-derived from the valueFraction the assembly has just switched, as before.
        if (hasInletOutletU_ && std::getenv("BRAE_CONTROL_IO_GRAD_REDERIVED") == nullptr)
        {
            std::vector<scalar> ub[3];
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                const std::vector<vector>& v = U.boundary[pi]->value();
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    const vector u = static_cast<std::size_t>(i) < v.size() ? v[static_cast<std::size_t>(i)] : vector{0, 0, 0};
                    ub[0].push_back(u.x);
                    ub[1].push_back(u.y);
                    ub[2].push_back(u.z);
                }
            }
            if (static_cast<int>(ub[0].size()) != dbU_.comp[0].n)
            {
                throw std::runtime_error("brae: U's inletOutlet stored values do not span the device boundary");
            }
            for (int k = 0; k < 3; ++k)
            {
                UbIo_[k].copyFrom(ub[k]);
            }
        }
        // kOmegaSST's first correctNut reads fvc::grad(U) with U's patch values as read, what kOmegaSST::validate() finds: nothing has evaluated them yet. deviceBCValue
        // does not give those on an inletOutlet patch before the first deviceUpdateInletOutlet: its faces are still at their inletValue. MEASURED on the 3-D duct from
        // OpenFOAM's iteration 50, outlet inletOutlet with inletValue 0: nut in the outlet column 19x low for iteration 1, reproduced from OpenFOAM's own grad(U) with the
        // outlet at 0 to 6.9e-16, U 3.8e-04 from corrected OpenFOAM after one iteration against 7.2e-15 with the outlet zeroGradient. Released at the first iteration.
        // BRAE_CONTROL_SST_START_EVALUATE=1 takes the old value, the gate's control.
        // Pure LES's validate() is the same correctNut on fvc::grad(U) (eddyViscosity.C:119-122, Smagorinsky.C/WALE.C correctNut),
        // so it reads the same values. It took the inletValue: on LES/vortexShed under Smagorinsky, its outlet `inletOutlet` with
        // value (0.025 0 0) and inletValue (0 0 0), nut 1.0e-05 in the outlet cells where OpenFOAM's is 1.8e-22, and the whole
        // of the gate's 3.0e-06 (1.2e-11 with the outlet zeroGradient, Arrhenius 5905184). BRAE_CONTROL_LES_START_EVALUATE=1
        // takes the old value.
        static const bool sstStartEvaluate = std::getenv("BRAE_CONTROL_SST_START_EVALUATE") != nullptr;
        static const bool lesStartEvaluate = std::getenv("BRAE_CONTROL_LES_START_EVALUATE") != nullptr;
        if (ctl_.turbulent && ((ctl_.sst && !sstStartEvaluate) || (ctl_.les && !lesStartEvaluate)))
        {
            std::vector<scalar> ub[3];
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                const std::vector<vector>& v = U.boundary[pi]->value();
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    const vector u = static_cast<std::size_t>(i) < v.size() ? v[static_cast<std::size_t>(i)] : vector{0, 0, 0};
                    ub[0].push_back(u.x);
                    ub[1].push_back(u.y);
                    ub[2].push_back(u.z);
                }
            }
            if (static_cast<int>(ub[0].size()) != dbU_.comp[0].n)
                throw std::runtime_error("brae: U's patch values as read do not span the device boundary ("
                                         + std::to_string(ub[0].size()) + " faces against "
                                         + std::to_string(dbU_.comp[0].n) + ")");
            for (int k = 0; k < 3; ++k) UbRead_[k].copyFrom(ub[k]);
            // ...and the value whose (v - U_c)*deltaCoeffs is each face's snGrad() as its dictionary constructor leaves the
            // coefficients, for the patch half of validate()'s fvc::grad(U): gaussGrad::correctBoundaryConditions takes the
            // patch's snGrad() (gaussGrad.C:157-167), which a mixed patch forms from valueFraction, refValue and refGrad
            // (mixedFvPatchField.C:255-263, directionMixedFvPatchField.C:139-153), not from the stored value. The constructors
            // of inletOutlet (inletOutletFvPatchField.C:77-79), outletInlet (outletInletFvPatchField.C:77-79) and
            // pressureInletOutletVelocity (pressureInletOutletVelocityFvPatchVectorField.C:95-96) leave valueFraction 0 and
            // refGrad 0, so the snGrad is 0 until the first updateCoeffs whatever value was read: the cell's value here. Every
            // other face keeps its value as read (fixedValue's snGrad is value-based, fvPatchField.C; atmBoundaryLayerInlet's
            // valueFraction 1 with value = refValue under initABL). MEASURED on the bc_rows simpleFoam/uniformTotalPressure
            // restart from iteration 10: OpenFOAM's own restart left its continuous run by p 3.1e-06 at iteration 11 (a local
            // v2412 run), brae's restart equalled brae's continuous one exactly, 2.3e-08 off OpenFOAM's restart at step 20
            // (Arrhenius 6700032). CONTROL BRAE_CONTROL_VALIDATE_SNGRAD_AS_READ=1: the value as read, as before.
            static const bool snAsRead = std::getenv("BRAE_CONTROL_VALIDATE_SNGRAD_AS_READ") != nullptr;
            std::vector<scalar> sn[3] = {ub[0], ub[1], ub[2]};
            label bi = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                const fvPatchField<vector>& pf = *U.boundary[pi];
                const int cat = pf.bcCategory();
                // ...and a held uniformFixedGradient or uniformMixed face, whose coefficients are zero until the first
                // update (fvPatchField::startHeldToEvaluate): fixedGradient's snGrad is gradient_ (fixedGradientFvPatchField.H:204-207)
                const bool zeroCoeffs = (cat == 6) || ((cat == 3 || cat == 4) && !pf.constructedFullyFixed())
                                     || pf.startHeldToEvaluate();
                // ...and a freestreamVelocity face: mixed, its snGrad vf*(refValue - U_c)*deltaCoeffs (refGrad 0) at the
                // constructor's valueFraction, 1 (freestreamVelocityFvPatchVectorField.C:55), so the value whose
                // (v - U_c)*deltaCoeffs that is, vf*refValue + (1 - vf)*U_c: freestreamValue, where the value as read is the
                // last evaluate's blend on a restart. MEASURED on the VFUV restart rows (Arrhenius 6842232): with the value as
                // read, simpleFoam/freestreamVelocity-restart 6.932e-04 off OpenFOAM's restart and rhoSimpleFoam's 2.984e-04,
                // which is OpenFOAM's own restart against its straight run there (a local v2412 run): brae's restart carried
                // what OpenFOAM's loses; with this, 1.883e-11 and 6.668e-13 (6843172; rhoSimpleFoam's with pBoundaryHeld
                // too). BRAE_CONTROL_VALIDATE_SNGRAD_AS_READ=1 takes the value as read here too; CONTROL
                // BRAE_CONTROL_VALIDATE_FREESTREAM_SNGRAD_AS_READ=1 on these faces only
                static const bool fsSnAsRead = std::getenv("BRAE_CONTROL_VALIDATE_FREESTREAM_SNGRAD_AS_READ") != nullptr;
                const std::vector<scalar>* fsVf =
                    (cat == 5 && pf.freestreamValueFraction() && !fsSnAsRead) ? pf.valueFractionPtr() : nullptr;
                const std::vector<vector> fsRef = fsVf ? pf.refValues() : std::vector<vector>();
                for (label i = 0; i < fvp[pi].size; ++i, ++bi)
                {
                    if (zeroCoeffs && !snAsRead)
                    {
                        const vector& uc = U.internal[fvp[pi].faceCells[i]];
                        sn[0][bi] = uc.x;
                        sn[1][bi] = uc.y;
                        sn[2][bi] = uc.z;
                    }
                    else if (fsVf && !snAsRead)
                    {
                        const vector& uc = U.internal[fvp[pi].faceCells[i]];
                        const scalar f = (*fsVf)[static_cast<std::size_t>(i)];
                        const vector& r = fsRef[static_cast<std::size_t>(i)];
                        sn[0][bi] = f * r.x + (scalar(1) - f) * uc.x;
                        sn[1][bi] = f * r.y + (scalar(1) - f) * uc.y;
                        sn[2][bi] = f * r.z + (scalar(1) - f) * uc.z;
                    }
                }
            }
            for (int k = 0; k < 3; ++k)
            {
                UbReadSn_[k].copyFrom(sn[k]);
            }
        }
        // any pressureInletOutletVelocity (directionMixed) U patch present -> run its per-step updateCoeffs.
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            if (U.boundary[pi]->bcCategory() == 6)
            {
                hasPiov_ = true;
                break;
            }
        // any slip/symmetry U patch -> run its per-step updateCoeffs (general non-axis-aligned normal).
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            if (U.boundary[pi]->isSymmetry())
            {
                hasSym_ = true;
                break;
            }
        // ...and the SHARED DIAGONAL's question, which is a different one: does any patch give the
        // three components DIFFERENT boundary coefficients? See DeviceSimpleSolver::hasCmptBC_.
        // A directionMixed's are too: its fixed components take a fixedValue's and its free ones a fixedGradient's (the
        // transform diagonal sqrt|vf_kk|, directionMixedFvPatchField.C:178-199), and fvMatrix::relax adds cmptMax(cmptMag)
        // of them and removes cmptMin (fvMatrix.C:1145-1150, 1218-1238). MEASURED on the bc rows' inlet (x fixed, y and z
        // zero-gradient) with iC[0] folded alone: p 1.2e-02 (simpleFoam), 1.7e-02 (pimpleFoam), U 1.1e-03 (rhoSimpleFoam)
        // from OpenFOAM at step 20 (Arrhenius 6740246). CONTROL BRAE_CONTROL_DIRECTION_MIXED_SHARED_DIAG=1: iC[0] alone
        static const bool dmixSharedDiag = std::getenv("BRAE_CONTROL_DIRECTION_MIXED_SHARED_DIAG") != nullptr;
        hasCmptBC_ = hasSym_ || hasWedge_ || hasPiov_ || (hasDirectionMixedU_ && !dmixSharedDiag);
        // flowRateInletVelocity, EITHER form: one masked-magSf buffer per such patch, plus the outward
        // normals over all boundary faces. Both are geometric and built once.
        {
            std::vector<scalar> nx, ny, nz;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    nx.push_back(fvp[pi].nf[i].x);
                    ny.push_back(fvp[pi].nf[i].y);
                    nz.push_back(fvp[pi].nf[i].z);
                }
            }
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                // isFlowRateInlet(), not bcCategory() == 9. bcCategory reports 9 for the MASS form and a
                // plain fixedValue 1 for the VOLUMETRIC one, so keying on 9 built no mask for a
                // volumetricFlowRate inlet and it was never updated at all: measured on
                // validation/rhoFRvol as an inlet frozen at the file's seed 5 against OpenFOAM's 5.166,
                // U 1.10e-02 at iteration 1 and 3.27e-02 at 20 -- it locks in rather than washing out,
                // because the case simply runs at the wrong flow rate forever.
                if (!U.boundary[pi]->isFlowRateInlet()) continue;
                hasFlowRate_ = true;
                std::vector<scalar> mask(nx.size(), 0.0);
                label bi = 0;
                for (std::size_t pj = 0; pj < fvp.size(); ++pj)
                {
                    if (isCoupledInterfaceType(fvp[pj].type)) continue;
                    for (label i = 0; i < fvp[pj].size; ++i, ++bi)
                        if (pj == pi) mask[bi] = fvp[pj].magSf[i];
                }
                frMagSf_.emplace_back();
                frMagSf_.back().copyFrom(mask);
                // OF re-reads flowRate_->value(t) each call; steady + constant -> the seeded value. It is
                // recovered from the seeded BC rather than re-parsed: avgU*sum(rho_seed*magSf) = -mdot.
                frPatches_.push_back(FlowRatePatch{U.boundary[pi]->flowRateValue(),
                                                   U.boundary[pi]->flowRateIsMass(),
                                                   U.boundary[pi]->flowRateRhoInlet(),
                                                   U.boundary[pi]->patchName()});
                const auto* fr = dynamic_cast<const FlowRateInletVelocityPatchField*>(U.boundary[pi].get());
                frPatches_.back().thermoRho = fr && fr->flowRateIsMass() && fr->densityField() == "thermo:rho";
            }
            if (hasFlowRate_) { frNx_.copyFrom(nx); frNy_.copyFrom(ny); frNz_.copyFrom(nz); }
        }
        // any totalPressure p patch -> recompute its fixedValue refValue each step from the patch velocity + flux.
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            if (p.boundary[pi]->bcCategory() == 7)
            {
                hasTotalP_ = true;
                break;
            }
        // per-boundary-face wall mask + nearWallDist y (for the true boundary nut = nutkWallFunction at walls).
        {
            const std::vector<std::vector<scalar>> yW = nearWallDist(m, g, fvp);
            std::vector<label> isW;
            std::vector<scalar> yv;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                const bool wall = nutWallPatch(pi);   // the faces the nut wall function writes
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    isW.push_back(wall ? 1 : 0);
                    yv.push_back(wall ? yW[pi][i] : 0.0);
                }
            }
            bndIsWall_.copyFrom(isW);
            bndY_.copyFrom(yv);
        }
        // kLowReWallFunction on k: which faces, with what coefficients (the patch's wall coefficients and its own entries,
        // kLowReWallFunctionFvPatchScalarField.C:91-102, :164-166), and their wall distance (setKLowReWallY)
        if (k && ctl.turbulent && !ctl.sa && !ctl.les)
        {
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                const KLowReSpec* spec = k->boundary[pi]->kLowReWall();
                if (!spec || fvp[pi].size == 0)
                {
                    continue;
                }
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    throw std::runtime_error("brae: kLowReWallFunction on the coupled patch " + fvp[pi].name + ".");
                }
                // kOmegaSSTLM updates k's patches before F1, not at kEqn (correctTurbulence's kUpdateAtKEqn), which the
                // low-Re value would then miss by one omega solve
                if (ctl.lm)
                {
                    throw std::runtime_error("brae: kLowReWallFunction on patch " + fvp[pi].name + " under kOmegaSSTLM, "
                                             "whose closure here updates k's patches before F1 rather than at kEqn "
                                             "(kOmegaSSTBase.C:600). Refusing rather than set the wall k one omega solve "
                                             "early.");
                }
                const WallFunctionCoeffs& wc = k->boundary[pi]->wallCoeffs();
                KLowReWallCase co;
                co.Cmu25 = std::sqrt(std::sqrt(wc.Cmu));
                co.kappa = wc.kappa;
                co.yPlusLam = wc.yPlusLam();
                co.Ceps2 = spec->Ceps2;
                co.Ck = spec->Ck;
                co.Bk = spec->Bk;
                co.C = spec->C;
                kLowRePatches_.emplace_back(pi, co);
            }
            if (!kLowRePatches_.empty())
            {
                std::vector<label> face;
                std::vector<KLowReWallCase> co;
                for (const auto& e : kLowRePatches_)
                {
                    for (label i = 0; i < fvp[e.first].size; ++i)
                    {
                        face.push_back(patchStart_[e.first] + i);
                        co.push_back(e.second);
                    }
                }
                kLowReFace_.copyFrom(face);
                kLowReCo_.copyFrom(co);
                setKLowReWallY(m, g, fvp);
                std::printf("  kLowReWallFunction on %zu patch(es): k's wall value set at every kEqn\n",
                            kLowRePatches_.size());
            }
        }
        // flat boundary face centres (patch order, cyclic/cyclicAMI excluded) -- the absolute-position Cf indexing used
        // by the NVRTC coded-BC kernels (aligned to the DeviceBoundary refValue/faceCell order). Built once at setup.
        {
            std::vector<scalar> bx, by, bz;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    const vector& cf = g.Cf()[fvp[pi].start + i];
                    bx.push_back(cf.x); by.push_back(cf.y); bz.push_back(cf.z);
                }
            }
            bndCfX_.copyFrom(bx); bndCfY_.copyFrom(by); bndCfZ_.copyFrom(bz);
        }
        // adjustPhi adjustable mask (patch order = phiBnd_ order): a face is adjustable iff its U patch does NOT
        // fix the flux (zeroGradient/inletOutlet/calculated) -> OF "!fixesValue || isA<inletOutlet>".
        {
            std::vector<label> adj;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                const bool fixed = U.boundary[pi]->fixesValue();
                for (label i = 0; i < fvp[pi].size; ++i)
                    adj.push_back(fixed ? 0 : 1);
            }
            adjustMask_.copyFrom(adj);
        }
        // fvc::ddtCorr's per-boundary-face coefficient mask. OF's ddtScheme::fvcDdtPhiCoeff zeroes the
        // coupling coefficient on exactly two kinds of patch:
        //     if (U.boundaryField()[patchi].fixesValue() || isA<cyclicAMIFvPatch>(...)) ccbf[patchi] = 0
        // The cyclicAMI half is why the missing ddtCorr was never an INTERFACE defect -- OF puts nothing
        // there either. Coupled patches are not in this array at all (phiBnd_ skips them), so they get
        // no correction for free; the mask only has to carry the fixesValue half.
        {
            std::vector<scalar> mask;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                const scalar m01 = U.boundary[pi]->fixesValue() ? scalar(0) : scalar(1);
                for (label i = 0; i < fvp[pi].size; ++i) mask.push_back(m01);
            }
            ddtCorrBndMask_.copyFrom(mask);
        }
        nuBndConst_.copyFrom(std::vector<scalar>(dbExtrap_.n, ctl.nu));
        // AMG hierarchy for the pressure Laplacian (static: faceWeights = |Sf|), built from the mesh internal faces
        // PLUS the coupled-interface edges.
        //
        // The interface edges used to be left out, and the whole AMG with them: a cyclic or AMI mesh fell back to
        // Jacobi-PCG over the interface-coupled fine operator. That is a diagonal preconditioner on a Poisson
        // problem, and it costs what one costs -- measured on pipeCyclic, 1250 cells with a periodic pair, brae
        // took 153/118/130 pressure iterations where OpenFOAM's GAMG took 5/5/2, while brae on the 10x LARGER
        // interface-free pitzDaily took 18. A mesh ten times smaller needing eight times the iterations is the
        // O(sqrt(N)) signature of losing the multigrid, not a property of the mesh.
        //
        // Nothing about a periodic edge actually resists agglomeration: buildAMG takes a plain edge list, and an
        // interface entry IS an edge -- (ownCell, nbrCell) for a conformal 1:1 pair, and (ownCell[i], nbrCell[k])
        // per stencil entry with the AMI weight folded into the face weight for a non-conformal one. The
        // agglomeration is symmetric in owner/nei and carries a faceFlip per fine face, so an edge whose coarse
        // orientation comes out reversed scatters into cLower instead of cUpper by itself.
        //
        // Each physical periodic connection appears TWICE, once from each side's own patch entry, and that is
        // exactly right: the two carry the two directions of one lduMatrix edge. Coarsening sees the pair as one
        // strong connection, which is what it is.
        //
        // OpenFOAM does the same thing by a different route -- a dedicated cyclicGAMGInterface agglomerated at
        // every level -- and the point of both is the same: the coarse grid has to be able to move the periodic
        // mode, or the outer Krylov has to do it one iteration at a time.
        std::vector<label> ownerInt(m.owner().begin(), m.owner().begin() + nIf_), neiInt(m.neighbour());
        std::vector<scalar> fwAMG(g.magSf().begin(), g.magSf().begin() + nIf_);   // default: geometric face area (bit-identical)
        if (std::getenv("BRAE_AMG_SOC"))   // SoC ON: weight = LAPLACIAN coupling magSf*deltaCoeffs (the real matrix strength,
        {
            const auto& dcg = g.deltaCoeffs();                                    // up to ~constant rAU) so agglomerate()'s
            for (label f = 0; f < nIf_; ++f)
                fwAMG[f] *= dcg[f];                  // strong-face filter sees the true anisotropy
        }
        // The interface edges, appended after the internal faces so a fine coefficient array is simply
        // [internal faces | interface entries] and level-0 Galerkin reads them with no extra addressing.
        // nAmgIfEdges_ records how many were added; zero on a mesh without interfaces, which leaves the
        // hierarchy and every existing case bit-identical.
        nAmgIfEdges_ = 0;
        amgIfOwn_.clear();
        amgIfNbr_.clear();
        if (hasCyclic_ || hasAMI_)
        {
            const std::vector<AMIInterface> amis = buildAMIInterfaces(m, g, fvp);
            for (const CyclicInterface& c : cyclics)
                for (std::size_t i = 0; i < c.faceCells.size(); ++i)
                {
                    amgIfOwn_.push_back(c.faceCells[i]);
                    amgIfNbr_.push_back(c.nbrFaceCells[i]);
                    // |Sf| of this patch face, the same geometric weight the internal faces carry.
                    fwAMG.push_back(fvp[c.patch].magSf[i]);
                }
            for (const AMIInterface& a : amis)
                for (std::size_t i = 0; i < a.ownCell.size(); ++i)
                    for (label k = a.srcOffset[i]; k < a.srcOffset[i+1]; ++k)
                    {
                        amgIfOwn_.push_back(a.ownCell[i]);
                        amgIfNbr_.push_back(a.nbrCell[k]);
                        fwAMG.push_back(a.magSf[i] * a.weight[k]);   // the AMI weight IS the edge's share
                    }
            {
                std::vector<label>  aSrc;
                std::vector<scalar> aW;
                for (const AMIInterface& a : amis)
                    for (std::size_t i = 0; i < a.ownCell.size(); ++i)
                        for (label k = a.srcOffset[i]; k < a.srcOffset[i+1]; ++k)
                        {
                            aSrc.push_back(static_cast<label>(i));
                            aW.push_back(a.weight[k]);
                        }
                nAmgAmiEdges_ = static_cast<label>(aSrc.size());
                if (nAmgAmiEdges_) { amgIfAmiSrc_.copyFrom(aSrc); amgIfAmiW_.copyFrom(aW); }
            }
            ownerInt.insert(ownerInt.end(), amgIfOwn_.begin(), amgIfOwn_.end());
            neiInt.insert(neiInt.end(), amgIfNbr_.begin(), amgIfNbr_.end());
            nAmgIfEdges_  = static_cast<label>(amgIfOwn_.size());
            nAmgCycEdges_ = nAmgIfEdges_ - nAmgAmiEdges_;
            std::printf("  AMG: %d interface edge(s) agglomerated alongside %d internal faces\n",
                        (int)nAmgIfEdges_, (int)nIf_);
        }
        ctorMark("pre-AMG");
        // The hierarchy CACHE keys on the mesh only, so a run that adds interface edges must not reload a
        // hierarchy built without them (or vice versa). Interface meshes therefore build fresh.
        // BRAE_AMG_CACHE=0 builds it here and touches no file, read or write (interFoam's switch, the same word).
        static const bool amgCacheOff = []()
        {
            const char* e = std::getenv("BRAE_AMG_CACHE");
            return e && std::atoi(e) == 0;
        }();
        if (nAmgIfEdges_ || amgCacheOff)
        {
            amg_ = buildAMG(ownerInt, neiInt, fwAMG, nC_);
        }
        else
        {
            const std::string dir = ctl_.caseDir + "/constant/polyMesh";
            AMGCacheRead how = AMGCacheRead::absent;
            amg_ = buildOrLoadAMG(ownerInt, neiInt, fwAMG, nC_, dir, ctl_.writeCache, nullptr, &how);
            if (how == AMGCacheRead::loaded)
                std::printf("  AMG hierarchy: read from the cache in %s (this mesh's, written by this build); "
                            "BRAE_AMG_CACHE=0 builds it\n", dir.c_str());
            else if (ctl_.writeCache)
                std::printf("  AMG hierarchy: built and written to the cache in %s for the next run%s; "
                            "BRAE_AMG_CACHE=0 writes none\n", dir.c_str(),
                            how == AMGCacheRead::absent ? "" : " (the file there was another mesh's or build's, or unreadable)");
        }
        // ...and with its interface edges in the agglomeration this hierarchy's coarse matrices hold the pair:
        // the pressure solver must not carry it on the grids a second time (AMGData::pairInCoarseMatrices)
        amg_.pairInCoarseMatrices = nAmgIfEdges_ > 0;

        // initial device state.
        {
            std::vector<scalar> ux(nC_), uy(nC_), uz(nC_);
            for (label c = 0; c < nC_; ++c)
            {
                ux[c]=U.internal[c].x;
                uy[c]=U.internal[c].y;
                uz[c]=U.internal[c].z;
            }
            Uk_[0].copyFrom(ux);
            Uk_[1].copyFrom(uy);
            Uk_[2].copyFrom(uz);
        }
        // a wedge's value as its constructor leaves it: wedgeFvPatchField's dictionary constructor never reads `value` (NO_READ)
        // and evaluates the rotated cell (wedgeFvPatchField.C). The descriptor comes with refValue the value read, whose blend
        // with the cell is not that, and every reader before the first momentum assembly's update took the blend: the start's
        // Uf, fvc::interpolate(U) (enableUf), and the old level the first step stores (advanceTime), both of which fvc::ddtCorr
        // reads. MEASURED on movingCone restarted at index 3 (Arrhenius 6179748): the first step's U 7.4e-8 from OpenFOAM's
        // restart on the blend. CONTROL BRAE_CONTROL_WEDGE_START_BLEND=1: the blend
        static const bool wedgeStartBlend = std::getenv("BRAE_CONTROL_WEDGE_START_BLEND") != nullptr;
        if (hasWedge_ && !wedgeStartBlend)
        {
            deviceUpdateWedge(dbU_, Uk_[0], Uk_[1], Uk_[2]);
        }
        dp_.copyFrom(p.internal);
        phiInt_.copyFrom(phi.internal);             // internal-face flux (cyclic flux is held separately in cyc_.phi)
        // initialise the persistent cyclic-face flux. The host phi was built with the cyclic patch as a zeroGradient
        // PLACEHOLDER (makePatchField), so its cyclic boundary flux is the un-coupled, un-rotated own-cell value (and
        // for rotational it is NOT conservative). Recompute it on the device from U_init with the proper coupled +
        // rotated interpolation (deviceCyclicFlux[Rot] is conservative) so the first momentum convection + continuity
        // see the correct periodic flux. (For a rest start U=0 this is 0 either way; it matters for a swirling init.)
        if (hasCyclic_)
        {
            if (cyc_.rotational) deviceCyclicFluxRot(cyc_, Uk_[0], Uk_[1], Uk_[2]);
            else                 interfaceFlux(cyc_, Uk_[0], Uk_[1], Uk_[2]);
        }
        // The AMI interface flux. Rebuilding it from U is right for a COLD start -- the host phi carries a
        // zeroGradient placeholder on a coupled patch, so its boundary value is neither coupled nor
        // rotated -- but it is wrong on a RESTART, and wrong in a way that hides.
        //
        // A written phi DOES carry the interface flux: OpenFOAM writes it per patch (pipeCyclic's
        // side1/side2 hold 400 and 250 values), and createFields copies those straight into
        // phi.boundary, past the patch-field layer that would otherwise have replaced them. That flux is
        // the CONSERVATIVE one the previous run ended with; fvc::flux(U) is not, because U alone does not
        // know what the pressure correction did. Measured on pipeCyclic restarted from OpenFOAM's own
        // converged state, the two differ by 4.98e-03 relative on side1.
        //
        // It matters most for the residual ORACLE this port leans on. Restart brae at OpenFOAM's
        // converged fields and every internal face gets OpenFOAM's phi (read from file) while every
        // interface face got a rebuilt one -- so the momentum residual came out exactly zero in the
        // interior and enormous on the interface cells, which reads exactly like an interface
        // discretisation defect and is not one.
        if (hasAMI_)
        {
            bool loaded = false;
            if (phiWasRead)
            {
                std::vector<scalar> ifPhi;
                ifPhi.reserve(ami_.n);
                for (const auto& r : amiRuns_)
                {
                    const label pi = r.first;
                    if (pi < 0 || (std::size_t)pi >= phi.boundary.size()
                        || (label)phi.boundary[pi].size() != r.second) { ifPhi.clear(); break; }
                    ifPhi.insert(ifPhi.end(), phi.boundary[pi].begin(), phi.boundary[pi].end());
                }
                if ((label)ifPhi.size() == ami_.n)
                {
                    ami_.phi.copyFrom(ifPhi);
                    loaded = true;
                    amiPhiFromFile_ = true;
                    std::printf("  AMI: interface flux restored from the written phi (%d faces); "
                                "fvc::flux(U) would not be the conservative one\n", (int)ami_.n);
                }
            }
            if (!loaded) interfaceFlux(ami_, Uk_[0], Uk_[1], Uk_[2]);   // cold start: rebuild from U_init
        // Stage harness: fvc::flux(U) ON the interface, from the U just read off disk. The one interface
        // quantity that can be compared against OpenFOAM with NO circularity -- restart both codes from
        // the same time directory and this is the same function of the same input on both sides, before
        // either has taken a step. Everything downstream (HbyA, p) is contaminated by the other's answer.
        }
        if (hasAMI_ && stageDumpActive()) stageDump("stage_ami_fluxU_init", ami_.phi);
        {
            std::vector<scalar> o;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                o.insert(o.end(), phi.boundary[pi].begin(), phi.boundary[pi].end());
            }
            phiBnd_.copyFrom(o);
        }
        std::vector<scalar> nv(nC_, 0.0);
        // The case's `delta`, for every model that reads one -- the sub-grid models (Smagorinsky, WALE), the DES length
        // scale and DEShybrid -- computed once (a static mesh). An empty lesDelta_ is cbrt(V), which IS cubeRootVol only
        // at deltaCoeff 1 on a 3-D mesh: OpenFOAM's takes deltaCoeff*cbrt(V), and on a 2-D mesh deltaCoeff*sqrt(V/thickness)
        // (cubeRootVolDelta.C:48-75), so either is the host port's (les_delta_cpp). maxDeltaxyz is read by the SA and SST
        // families (and refused under Smagorinsky and WALE, turbulence_setup). CONTROL BRAE_CONTROL_LES_DELTA_CBRT=1: cbrt(V)
        // under cubeRootVol whatever the coefficient and the mesh, as before.
        if (ctl_.turbulent && ctl_.lesVanDriest)
        {
            // the geometric delta it wraps, whatever its coefficient and the mesh (lesDelta_ is that until the first
            // turbulence correction: vanDriestDelta's constructor sets delta_ = geometricDelta_(), :129)
            vdGeom_.copyFrom(lesGeometricWidth(m, g, fvp));
            deviceCopy(lesDelta_, vdGeom_);
            // wallDistAddressing::New(mesh): every wall patch, meshWave with correctWalls on, the map it keeps
            std::vector<label> cellWall;
            vdY_.copyFrom(cellWallDist(m, g, fvp, nullptr, nullptr, true, nullptr, nullptr, &cellWall));
            vdCellWall_.copyFrom(cellWall);
            std::vector<label> wallBnd;
            label off = 0;
            for (const FvPatch& p : fvp)
            {
                if (isCoupledInterfaceType(p.type))
                {
                    continue;
                }
                if (p.type == "wall")
                {
                    for (label i = 0; i < p.size; ++i)
                    {
                        wallBnd.push_back(off + i);
                    }
                }
                off += p.size;
            }
            vdWallBnd_.copyFrom(wallBnd);
        }
        else if (ctl_.turbulent && (ctl_.les || ctl_.des))
        {
            const std::vector<scalar> width = lesGeometricWidth(m, g, fvp);
            if (!width.empty())
            {
                lesDelta_.copyFrom(width);
            }
        }
        if (ctl_.turbulent)
        {
            nv = nut->internal;   // nut is the ONLY turbulence field for pure LES (Smagorinsky); read it for every model.
            if (!ctl_.les)        // RAS/DES transport scalars: pure-LES Smagorinsky is ALGEBRAIC (no k/epsilon/omega/nuTilda, no wall distance).
            {
                refuseHeldStart(*k, fvp, ctl_.sa ? "nuTilda" : "k");
                if (!ctl_.sa)
                {
                    refuseHeldStart(*eps, fvp, ctl_.sst ? "omega" : "epsilon");
                }
                dbK_   = buildDeviceBoundary(*k, fvp, g);        // SA: the "k" slot holds nuTilda
                dk_.copyFrom(k->internal);
                ioFreshCtor_[0] = ioFreshAtConstruction(*k, fvp);
                mappedStartPending_[2] = collectMappedStart(*k, fvp, mappedStartIdx_[2], mappedStartVal_[2]);
                if (!ctl_.sa)
                {
                    // fixedInternalValue on omega: the kOmegaSST family's omega equation holds the patch's cells
                    // (deviceKOmegaSSTCorrect, omegaManipMask). The epsilon equations and kOmegaSSTLM's do not here.
                    const std::vector<label> fiv = fixedInternalValueCells<scalar>(eps->boundary, fvp, nC_);
                    if (!fiv.empty() && (!ctl_.sst || ctl_.lm))
                    {
                        refuseFixedInternalValue<scalar>(eps->boundary, fvp, ctl_.sst ? "omega" : "epsilon",
                                                         std::string("This driver's ")
                                                         + (ctl_.lm ? "kOmegaSSTLM" : "epsilon") + " equation");
                    }
                    if (!fiv.empty())
                    {
                        omegaFivMask_.copyFrom(fiv);
                    }
                    dbEps_ = buildDeviceBoundary(*eps, fvp, g);
                    de_.copyFrom(eps->internal);   // 2nd scalar (omega/eps); SA has none
                    ioFreshCtor_[1] = ioFreshAtConstruction(*eps, fvp);
                    mappedStartPending_[3] = collectMappedStart(*eps, fvp, mappedStartIdx_[3], mappedStartVal_[3]);
                }
                if (ctl_.sst || ctl_.sa)
                {
                    ctorMark("pre-wallDist");
                    computeWallDistance(m, g, fvp);
                }
                if (ctl_.lm && ReThetat && gammaInt)   // kOmegaSSTLM transition fields
                {
                    dbReThetat_ = buildDeviceBoundary(*ReThetat, fvp, g);
                    ReThetat_.copyFrom(ReThetat->internal);
                    dbGammaInt_ = buildDeviceBoundary(*gammaInt, fvp, g);
                    gammaInt_.copyFrom(gammaInt->internal);
                    gammaIntEff_.copyFrom(std::vector<scalar>(nC_, 0.0));   // OF kOmegaSSTLM ctor: gammaIntEff_ = Zero (no Pk on iter 1, before correctReThetatGammaInt updates it)
                }
            }
        }
        dnut_.copyFrom(nv);
        nuConst_.copyFrom(std::vector<scalar>(nC_, ctl_.nu));
        zeroSrc_.copyFrom(std::vector<scalar>(nC_, 0.0));
        zeroBndU_.copyFrom(std::vector<scalar>(dbU_.n, 0.0));
        ones_.copyFrom(std::vector<scalar>(nC_, 1.0));            // unit vector for the OF normFactor
        if (stageDumpActive() && y_.size()) stageDump("stage_y", y_);   // wall distance (SST F1/F2)
        validateTurbulence();                                    // OF turbulenceModel ctor bound() + simpleFoam.C:92 validate()
    }

    void DeviceSimpleSolver::addCodedBC(const std::string& name, const std::string& code, int offset, int count, int target, bool mixed)
    {
        SolverCodedBC cbc;
        const bool vec = (target == 0);   // U is vector; p/k/second are scalar
        cbc.kernel = mixed ? (vec ? compileCodedMixedVectorBc(name, code) : compileCodedMixedScalarBc(name, code))
                           : (vec ? compileCodedVectorBc(name, code)      : compileCodedScalarBc(name, code));
        cbc.offset = offset;
        cbc.count  = count;
        cbc.target = target;
        cbc.mixed  = mixed;
        // the redirect starts from the coded patch's own state, written and read back (codedFixedValueFvPatchField.C:
        // 249-260, codedMixedFvPatchField.C:238-250), which is the file's until the first update
        if (vec)
        {
            for (int k = 0; k < 3; ++k)
            {
                deviceCopy(cbc.rRef[k], dbU_.comp[k].refValue);
                deviceCopy(cbc.rGrad[k], dbU_.comp[k].refGrad);
                deviceCopy(cbc.rFrac[k], dbU_.comp[k].valueFraction);
            }
        }
        else if (target == 1)
        {
            deviceCopy(cbc.rRef[0], dbP_.refValue);
            deviceCopy(cbc.rGrad[0], dbP_.refGrad);
            deviceCopy(cbc.rFrac[0], dbP_.valueFraction);
        }
        // a codedFixedValue p face is blended by p.relax() like the other p faces whose value an update moves
        // (relaxFacesP_; GeometricField::relax, operator==), and the coded patch carries the blend while its redirect keeps
        // the snippet's value. MEASURED on the bc_rows rhoSimpleFoam codedFixedValue p_outlet_time arm (p relaxation 0.3,
        // which U = HbyA - rAU*grad(p) reads before the pressure limit's evaluate): the snippet's value kept, nut 5.2e-08
        // from OpenFOAM at step 20 and 1.6e-05 restarted (Arrhenius 6738707); blended, 2.9e-12 (6738230). CONTROL
        // BRAE_CONTROL_CODED_P_UNRELAXED=1: the snippet's value kept through p.relax()
        static const bool pUnrelaxed = std::getenv("BRAE_CONTROL_CODED_P_UNRELAXED") != nullptr;
        if (target == 1 && !mixed && !pUnrelaxed)
        {
            for (int i = 0; i < count; ++i)
            {
                relaxFacesP_.push_back(static_cast<label>(offset + i));
            }
        }
        codedBCs_.push_back(std::move(cbc));
    }

    void DeviceSimpleSolver::setLastCodedPatch(const std::string& patch)
    {
        if (codedBCs_.empty())
        {
            throw std::runtime_error("brae: setLastCodedPatch('" + patch + "') with no coded condition registered");
        }
        codedBCs_.back().patch = patch;
    }

    void DeviceSimpleSolver::addExprBC(ExprPatchBC bc)
    {
        // an exprFixedValue p face is blended by p.relax() like the other p faces whose value an update moves
        // (relaxFacesP_; GeometricField::relax, operator==)
        if (bc.target == 1 && !bc.mixed)
        {
            for (int i = 0; i < bc.count; ++i)
            {
                relaxFacesP_.push_back(static_cast<label>(bc.offset + i));
            }
        }
        exprBCs_.push_back(std::move(bc));
    }

    // The registry an expression condition reads here: time() and deltaT(), no field. A field the expression names is
    // refused by name at its first evaluation (PatchExprFunction1): at this update point its value is not the one
    // OpenFOAM's updateCoeffs reads at each assembly of the condition's field.
    class ExprBCTimeContext : public PatchExprContext
    {
    public:
        ExprBCTimeContext(
            scalar time,
            scalar deltaT)
            : time_(time),
              deltaT_(deltaT)
        {}
        scalar timeValue() const override { return time_; }
        scalar deltaT() const override { return deltaT_; }
        bool scalarPatchValue(
            const std::string&,
            std::vector<scalar>&) const override
        {
            return false;
        }
        bool scalarPatchInternal(
            const std::string&,
            std::vector<scalar>&) const override
        {
            return false;
        }
        bool scalarPatchSnGrad(
            const std::string&,
            std::vector<scalar>&) const override
        {
            return false;
        }
        bool vectorPatchValue(
            const std::string&,
            std::vector<vector>&) const override
        {
            return false;
        }
        bool vectorPatchInternal(
            const std::string&,
            std::vector<vector>&) const override
        {
            return false;
        }
        std::string registeredNames() const override
        {
            return "no field: brae's exprFixedValue and exprMixed read time(), deltaT(), constants and their variables";
        }
    private:
        scalar time_;
        scalar deltaT_;
    };

    void DeviceSimpleSolver::evaluateExprBCs(unsigned targetMask)
    {
        // exprFixedValueFvPatchField.C:187-223 and exprMixedFvPatchField.C:285-383 (driver_.clearVariables, then each
        // expression): time() is Time::value() and deltaT() Time::deltaTValue() (exprDriver.C:266-294), the iteration's
        static const bool frozen = std::getenv("BRAE_CONTROL_EXPR_BC_FROZEN") != nullptr;
        if (frozen)
        {
            return;
        }
        const ExprBCTimeContext ctx(time_, pfDeltaT_);
        for (const ExprPatchBC& e : exprBCs_)
        {
            if (e.count == 0 || (targetMask & (1u << e.target)) == 0)
            {
                continue;
            }
            DeviceBoundary& db = (e.target == 1) ? dbP_ : (e.target == 2) ? dbK_ : dbEps_;
            const std::size_t n = static_cast<std::size_t>(e.count);
            auto put = [&](DeviceBuffer<scalar>& buf,
                           const std::shared_ptr<const PatchExprFunction1>& fn,
                           scalar otherwise,
                           const char* what)
            {
                std::vector<scalar> v(n, otherwise);
                if (fn)
                {
                    v = fn->value(time_, ctx, static_cast<label>(e.count));
                }
                if (v.size() != n || static_cast<std::size_t>(e.offset) + n > buf.size())
                {
                    throw std::runtime_error("brae: expression patch '" + e.patch + "': " + what + " does not fit the "
                                             "patch's slice of the device boundary");
                }
                cudaCheck(cudaMemcpy(buf.data() + e.offset,
                                     v.data(),
                                     n * sizeof(scalar),
                                     cudaMemcpyHostToDevice),
                          "expression patch H2D");
            };
            put(db.refValue, e.value, scalar(0), "refValue");
            if (e.mixed)
            {
                put(db.refGrad, e.gradient, scalar(0), "refGrad");
                put(db.valueFraction, e.fraction, e.fractionConstant, "valueFraction");
            }
        }
    }

    // OpenFOAM's coded U and p patches: updateCoeffs copies the redirect's state after the redirect's own updateCoeffs,
    // which runs the snippet only where the redirect is not updated() (codedFixedValueFvPatchField.C:277-296,
    // codedMixedFvPatchField.C:272-291, the templates' updateCoeffs); evaluate evaluates the redirect, clearing its flag,
    // then runs fvPatchField's, which calls updateCoeffs where the coded patch is not updated() and clears that flag
    // (codedFixedValueFvPatchField.C:300-313, fvPatchField.C:336-345). Two evaluates between two updates leave the
    // redirect updated(), so the next update copies the state the snippet set at the second evaluate. A SIMPLE iteration
    // evaluates U twice (the momentum solve, pEqn.H's U.correctBoundaryConditions()): the next momentum assembly copies
    // the state the snippet set at the previous iteration's time, and the flux phiHbyA carries it. MEASURED on the bc_rows
    // codedFixedValue time arm, simpleFoam: OpenFOAM's inlet phi at iterations 1, 2, 3 is the snippet's at times 1, 1, 2,
    // and brae, running it fresh at each assembly, was 1, 2, 3, p 82 % apart at iteration 2 (Arrhenius 6730220); with
    // this, 2.0e-11 at step 20 (6730351). p is evaluated twice where rhoSimpleFoam's pressure limit re-evaluates it after
    // the solve (pEqn.H:90-103), once a construction elsewhere: on the rhoSimpleFoam codedFixedValue p_outlet_time arm the
    // snippet run fresh at each pEqn constructor was 6.0e-03 from OpenFOAM in U (6738231), 2.9e-12 with this (6738230).
    // CONTROLS BRAE_CONTROL_CODED_U_NO_REDIRECT=1 and
    // BRAE_CONTROL_CODED_P_NO_REDIRECT=1: the snippet run fresh at each update, as before.
    bool DeviceSimpleSolver::codedNoRedirect(int target)
    {
        static const bool uNoRedirect = std::getenv("BRAE_CONTROL_CODED_U_NO_REDIRECT") != nullptr;
        static const bool pNoRedirect = std::getenv("BRAE_CONTROL_CODED_P_NO_REDIRECT") != nullptr;
        return (target == 0) ? uNoRedirect : pNoRedirect;
    }

    void DeviceSimpleSolver::codedRedirectUpdate(SolverCodedBC& cbc)
    {
        if (cbc.rUpdated)
        {
            return;
        }
        if (cbc.target == 0 && cbc.mixed)
        {
            launchCodedMixedVectorBc(cbc.kernel,
                                     cbc.offset,
                                     cbc.count,
                                     time_,
                                     pfDeltaT_,
                                     bndCfX_,
                                     bndCfY_,
                                     bndCfZ_,
                                     Uk_[0],
                                     Uk_[1],
                                     Uk_[2],
                                     dbU_.comp[0].faceCell,
                                     cbc.rRef[0],
                                     cbc.rRef[1],
                                     cbc.rRef[2],
                                     cbc.rGrad[0],
                                     cbc.rGrad[1],
                                     cbc.rGrad[2],
                                     cbc.rFrac[0],
                                     cbc.rFrac[1],
                                     cbc.rFrac[2]);
        }
        else if (cbc.target == 0)
        {
            launchCodedVectorBc(cbc.kernel,
                                cbc.offset,
                                cbc.count,
                                time_,
                                pfDeltaT_,
                                bndCfX_,
                                bndCfY_,
                                bndCfZ_,
                                Uk_[0],
                                Uk_[1],
                                Uk_[2],
                                dbU_.comp[0].faceCell,
                                cbc.rRef[0],
                                cbc.rRef[1],
                                cbc.rRef[2]);
        }
        else if (cbc.mixed)
        {
            launchCodedMixedScalarBc(cbc.kernel,
                                     cbc.offset,
                                     cbc.count,
                                     time_,
                                     pfDeltaT_,
                                     bndCfX_,
                                     bndCfY_,
                                     bndCfZ_,
                                     dp_,
                                     dbP_.faceCell,
                                     cbc.rRef[0],
                                     cbc.rGrad[0],
                                     cbc.rFrac[0]);
        }
        else
        {
            launchCodedScalarBc(cbc.kernel,
                                cbc.offset,
                                cbc.count,
                                time_,
                                pfDeltaT_,
                                bndCfX_,
                                bndCfY_,
                                bndCfZ_,
                                dp_,
                                dbP_.faceCell,
                                cbc.rRef[0]);
        }
        cbc.rUpdated = true;
    }

    void DeviceSimpleSolver::codedUpdate(SolverCodedBC& cbc)
    {
        const int nComp = (cbc.target == 0) ? 3 : 1;
        auto boundaryOf = [&](int k) -> DeviceBoundary&
        {
            return (cbc.target == 0) ? dbU_.comp[k] : dbP_;
        };
        if (codedNoRedirect(cbc.target))
        {
            // the snippet on the coded patch's own state, at once
            cbc.rUpdated = false;
            for (int k = 0; k < nComp; ++k)
            {
                deviceCopy(cbc.rRef[k], boundaryOf(k).refValue);
                deviceCopy(cbc.rGrad[k], boundaryOf(k).refGrad);
                deviceCopy(cbc.rFrac[k], boundaryOf(k).valueFraction);
            }
        }
        else if (cbc.cUpdated)
        {
            return;
        }
        codedRedirectUpdate(cbc);
        const std::size_t off = static_cast<std::size_t>(cbc.offset);
        const std::size_t bytes = static_cast<std::size_t>(cbc.count) * sizeof(scalar);
        auto copySlice = [&](DeviceBuffer<scalar>& to, const DeviceBuffer<scalar>& from)
        {
            if (bytes == 0)
            {
                return;
            }
            cudaCheck(cudaMemcpy(to.data() + off,
                                 from.data() + off,
                                 bytes,
                                 cudaMemcpyDeviceToDevice),
                      "coded redirect copy");
        };
        for (int k = 0; k < nComp; ++k)
        {
            copySlice(boundaryOf(k).refValue, cbc.rRef[k]);
            if (cbc.mixed)
            {
                copySlice(boundaryOf(k).refGrad, cbc.rGrad[k]);
                copySlice(boundaryOf(k).valueFraction, cbc.rFrac[k]);
            }
        }
        cbc.cUpdated = !codedNoRedirect(cbc.target);
    }

    void DeviceSimpleSolver::codedEvaluate(int target)
    {
        if (codedNoRedirect(target))
        {
            return;
        }
        for (SolverCodedBC& cbc : codedBCs_)
        {
            if (cbc.target != target)
            {
                continue;
            }
            // the redirect's evaluate, then fvPatchField's on the coded patch
            if (!cbc.rUpdated)
            {
                codedRedirectUpdate(cbc);
            }
            cbc.rUpdated = false;
            if (!cbc.cUpdated)
            {
                codedUpdate(cbc);
            }
            cbc.cUpdated = false;
        }
    }

    void DeviceSimpleSolver::launchCodedScalar(const SolverCodedBC& cbc)
    {
        DeviceBoundary& db = (cbc.target == 1) ? dbP_ : (cbc.target == 2) ? dbK_ : dbEps_;
        const DeviceBuffer<scalar>& fld = (cbc.target == 1) ? dp_ : (cbc.target == 2) ? dk_ : de_;
        if (cbc.mixed)
        {
            launchCodedMixedScalarBc(cbc.kernel,
                                     cbc.offset,
                                     cbc.count,
                                     time_,
                                     pfDeltaT_,
                                     bndCfX_,
                                     bndCfY_,
                                     bndCfZ_,
                                     fld,
                                     db.faceCell,
                                     db.refValue,
                                     db.refGrad,
                                     db.valueFraction);
        }
        else
        {
            launchCodedScalarBc(cbc.kernel,
                                cbc.offset,
                                cbc.count,
                                time_,
                                pfDeltaT_,
                                bndCfX_,
                                bndCfY_,
                                bndCfZ_,
                                fld,
                                db.faceCell,
                                db.refValue);
        }
    }

    // OpenFOAM updates p's patches in the pEqn constructor (fvMatrix.C:396), after the momentum predictor, whose grad(p)
    // reads them as the last p.relax() left them. The paths that take OpenFOAM's update points (ofUpdatePoints_) run p's
    // coded and expression conditions there, as totalPressure's. CONTROL BRAE_CONTROL_CODED_P_AT_MOMENTUM=1: at the
    // momentum assembly, as before.
    bool DeviceSimpleSolver::codedPAtPressure() const
    {
        static const bool atMomentum = std::getenv("BRAE_CONTROL_CODED_P_AT_MOMENTUM") != nullptr;
        return ofUpdatePoints_ && !atMomentum;
    }

    bool DeviceSimpleSolver::updateCodedAndExprP()
    {
        bool any = false;
        for (SolverCodedBC& cbc : codedBCs_)
        {
            if (cbc.target == 1)
            {
                codedUpdate(cbc);
                any = true;
            }
        }
        for (const ExprPatchBC& e : exprBCs_)
        {
            if (e.target == 1)
            {
                any = true;
            }
        }
        if (any)
        {
            evaluateExprBCs(1u << 1);
        }
        return any;
    }

    // OpenFOAM updates k's and epsilon's or omega's patches in the turbulence correction, not at the momentum assembly:
    // epsilon_ or omega_.boundaryFieldRef().updateCoeffs() at its top (kEpsilon.C:247, kOmegaSSTBase.C:541), k in kEqn's
    // constructor (kEpsilon.C:273, kOmegaSSTBase.C:600). Until then the closure's gradients read the values the last
    // evaluate left, kOmegaSST's CDkOmega fvc::grad(k_) among them (kOmegaSSTBase.C:557), which correctTurbulence hands
    // them (kStored, epsStored) taken before these updates. MEASURED on the bc_rows exprFixedValue k_inlet_time arm,
    // simpleFoam under kOmegaSST: run at the momentum assembly, k 1.348e-07 from OpenFOAM at step 20, the exprMixed arms
    // whose valueFraction is below 1 7.0e-07 to 8.1e-07, and pimpleFoam's k_inlet 9.0e-06 in nut (Arrhenius 6730351,
    // 6738231); here, every arm of the six expression rows within 1.7e-11 (6738230). CONTROL
    // BRAE_CONTROL_CODED_TURB_AT_MOMENTUM=1: at the momentum assembly, as before.
    bool DeviceSimpleSolver::codedTurbulenceAtClosure() const
    {
        static const bool atMomentum = std::getenv("BRAE_CONTROL_CODED_TURB_AT_MOMENTUM") != nullptr;
        return ofUpdatePoints_ && !atMomentum;
    }

    // A fixedValue kind's updateCoeffs assigns the patch value (fixedValueFvPatchField's operator==, which codedFixedValue
    // and exprFixedValue take: codedFixedValueFvPatchField.C:277-296, exprFixedValueFvPatchField.C:187-223), so the
    // gradients after it read the new value: CDkOmega's fvc::grad(omega) after omega_.boundaryFieldRef().updateCoeffs()
    // (kOmegaSSTBase.C:541-557), kEqn's after its constructor. A mixed kind moves only its coefficients until evaluate.
    void DeviceSimpleSolver::storeCodedAndExprFixedFaces(
        int target,
        DeviceBuffer<scalar>& stored)
    {
        const DeviceBoundary& db = (target == 2) ? dbK_ : dbEps_;
        if (stored.size() != db.refValue.size())
        {
            return;
        }
        auto copySlice = [&](int offset, int count)
        {
            if (count <= 0)
            {
                return;
            }
            cudaCheck(cudaMemcpy(stored.data() + offset,
                                 db.refValue.data() + offset,
                                 static_cast<std::size_t>(count) * sizeof(scalar),
                                 cudaMemcpyDeviceToDevice),
                      "coded or expression stored value");
        };
        for (const SolverCodedBC& cbc : codedBCs_)
        {
            if (cbc.target == target && !cbc.mixed)
            {
                copySlice(cbc.offset, cbc.count);
            }
        }
        for (const ExprPatchBC& e : exprBCs_)
        {
            if (e.target == target && !e.mixed)
            {
                copySlice(e.offset, e.count);
            }
        }
    }

    void DeviceSimpleSolver::updateCodedAndExprTurbulence(int target)
    {
        for (const SolverCodedBC& cbc : codedBCs_)
        {
            if (cbc.target == target)
            {
                launchCodedScalar(cbc);
            }
        }
        evaluateExprBCs(1u << target);
    }

    std::vector<DeviceSimpleSolver::CodedMixedState> DeviceSimpleSolver::codedMixedState(int target) const
    {
        std::vector<CodedMixedState> out;
        for (const SolverCodedBC& cbc : codedBCs_)
        {
            if (!cbc.mixed || cbc.target != target)
            {
                continue;
            }
            CodedMixedState st;
            st.patch = cbc.patch;
            const std::size_t a = static_cast<std::size_t>(cbc.offset);
            const std::size_t n = static_cast<std::size_t>(cbc.count);
            auto slice = [&](const DeviceBuffer<scalar>& b)
            {
                const std::vector<scalar> h = b.host();
                if (a + n > h.size())
                {
                    throw std::runtime_error("brae: codedMixed patch '" + cbc.patch + "' lies outside its device boundary");
                }
                return std::vector<scalar>(h.begin() + static_cast<std::ptrdiff_t>(a),
                                           h.begin() + static_cast<std::ptrdiff_t>(a + n));
            };
            if (target == 0)
            {
                st.comps = 3;
                std::vector<scalar> rv[3], rg[3];
                for (int k = 0; k < 3; ++k)
                {
                    rv[k] = slice(dbU_.comp[k].refValue);
                    rg[k] = slice(dbU_.comp[k].refGrad);
                }
                for (std::size_t i = 0; i < n; ++i)
                {
                    for (int k = 0; k < 3; ++k)
                    {
                        st.refValue.push_back(rv[k][i]);
                        st.refGrad.push_back(rg[k][i]);
                    }
                }
                st.valueFraction = slice(dbU_.comp[0].valueFraction);
            }
            else
            {
                const DeviceBoundary& db = (target == 1) ? dbP_ : (target == 2) ? dbK_ : dbEps_;
                st.refValue = slice(db.refValue);
                st.refGrad = slice(db.refGrad);
                st.valueFraction = slice(db.valueFraction);
            }
            out.push_back(std::move(st));
        }
        // ...and an exprMixed patch's, whose state the last evaluateExprBCs set (exprMixedFvPatchField.C:385-391 writes
        // mixed's entries first)
        for (const ExprPatchBC& e : exprBCs_)
        {
            if (!e.mixed || e.target != target || target == 0)
            {
                continue;
            }
            const DeviceBoundary& db = (target == 1) ? dbP_ : (target == 2) ? dbK_ : dbEps_;
            const std::size_t a = static_cast<std::size_t>(e.offset);
            const std::size_t n = static_cast<std::size_t>(e.count);
            auto slice = [&](const DeviceBuffer<scalar>& b)
            {
                const std::vector<scalar> h = b.host();
                if (a + n > h.size())
                {
                    throw std::runtime_error("brae: exprMixed patch '" + e.patch + "' lies outside its device boundary");
                }
                return std::vector<scalar>(h.begin() + static_cast<std::ptrdiff_t>(a),
                                           h.begin() + static_cast<std::ptrdiff_t>(a + n));
            };
            CodedMixedState st;
            st.patch = e.patch;
            st.refValue = slice(db.refValue);
            st.refGrad = slice(db.refGrad);
            st.valueFraction = slice(db.valueFraction);
            out.push_back(std::move(st));
        }
        // ...and the mapped mixed pair's on U (unit MAP2), as the last updateMapped2U set them: mappedMixedFvPatchField.C:
        // 234-239 and mappedMixedFieldFvPatchField.C:192-198 end in mixedFvPatchField::write
        if (target == 0)
        {
            std::vector<scalar> rv[3];
            std::vector<scalar> rg[3];
            std::vector<scalar> vf;
            for (const Mapped2U& e : mapped2U_)
            {
                if (e.kind != Mapped2U::Mixed)
                {
                    continue;
                }
                if (vf.empty())
                {
                    for (int k = 0; k < 3; ++k)
                    {
                        rv[k] = dbU_.comp[k].refValue.host();
                        rg[k] = dbU_.comp[k].refGrad.host();
                    }
                    vf = dbU_.comp[0].valueFraction.host();
                }
                const std::size_t a = static_cast<std::size_t>(e.offset);
                const std::size_t n = static_cast<std::size_t>(e.count);
                if (a + n > vf.size() || a + n > rg[0].size())
                {
                    throw std::runtime_error("brae: mapped mixed patch '" + e.name + "' lies outside its device boundary");
                }
                CodedMixedState st;
                st.patch = e.name;
                st.comps = 3;
                for (std::size_t i = a; i < a + n; ++i)
                {
                    for (int k = 0; k < 3; ++k)
                    {
                        st.refValue.push_back(rv[k][i]);
                        st.refGrad.push_back(rg[k][i]);
                    }
                    st.valueFraction.push_back(vf[i]);
                }
                out.push_back(std::move(st));
            }
        }
        return out;
    }

    // p's patch values as the field holds them: the blend of its coefficients, but on the freestream faces the stored
    // values (pbStored_: the file's until the first evaluate, then what each evaluate or relaxation left). OpenFOAM's thermo
    // (heRhoThermo::calculate's rho_b, psiThermo's psi_b*p_b) and EEqn's Ekp (EEqn.H:9, p/rho) read p.boundaryField(),
    // which before p's first update is the file's value, while the coefficients are the dictionary constructor's
    // (valueFraction 0, freestreamPressureFvPatchScalarField.C:61), so their blend there is the cell's value. From an
    // evaluate on the two agree. MEASURED on the VFUV rhoSimpleFoam freestreamBC rows restarted at iteration 10 (top with
    // inflow, heRhoThermo; Arrhenius 6842232): 5.818e-07 (U_top_fixed) and 4.170e-07 (U_top_table) off OpenFOAM's
    // restart with the blend; 7.208e-08 on the table with the seed 0.5 (6842762), and OpenFOAM run from brae's
    // iteration-10 write equals OpenFOAM's own restart (a local v2412 run); with Ekp's p alone held, 6.821e-07 and
    // 5.150e-07 (6842758); with every read here held, 3.279e-13 and 4.252e-13, freestreamVelocity-restart 4.723e-08 ->
    // 6.668e-13 (6843172, 6843177). CONTROL BRAE_CONTROL_RHO_FREESTREAM_P_COEFFS=1: the blend, as before
    void DeviceSimpleSolver::pBoundaryHeld(DeviceBuffer<scalar>& pb)
    {
        deviceBCValue(dbP_, dp_, pb);
        static const bool coeffs = std::getenv("BRAE_CONTROL_RHO_FREESTREAM_P_COEFFS") != nullptr;
        if (freestreamStored() && !coeffs && pbStored_.size() == pb.size())
        {
            deviceStoredFreestreamValues(dbP_, pbStored_, pb);
        }
    }

    void DeviceSimpleSolver::revalidateAfterThermo(const std::vector<scalar>* rhoBndSeed)
    {
        if (!compressible_) return;
        // The pair's start flux. OF's compressibleCreatePhi.H builds phi = linearInterpolate(rho*U) & mesh.Sf() on every
        // face, the pair's the coupled interpolation (surfaceInterpolationScheme.C:284-292); the constructor built the
        // pair's from U alone (interfaceFlux there), before there was a rho, so the first momentum assembly convected
        // a volumetric flux across the pair beside a mass flux everywhere else. MEASURED on the rhoSimpleFoam/cyclic row's
        // case started from U (20 1 0), so the start flux crosses the pair: U 1.1e-04 from OpenFOAM's after iteration 1
        // under this control, 1.5e-12 without it (Arrhenius 6708649, 6708648; the row itself starts with none crossing).
        // CONTROL BRAE_CONTROL_RHO_CYCLIC_START_VOLUMETRIC=1: the volumetric flux, as before.
        static const bool rhoCycStartVol = std::getenv("BRAE_CONTROL_RHO_CYCLIC_START_VOLUMETRIC") != nullptr;
        // Not over a pair's flux the driver restored from the written phi: phi is READ_IF_PRESENT
        // (compressibleCreatePhi.H:38-49), so a restart's pair keeps the conservative flux the previous run ended with, and
        // linearInterpolate(rho*U) & Sf is only the absent file's fallback. This rebuilt the pair's flux over the restore.
        // MEASURED on the bc rows' rhoSimpleFoam baffles restarted at step 10, the pair's flux at the top of step 11 against
        // the run straight through (relative L2): fixedJump 2.9e-04, uniformJump 7.6e-03, fixedJumpAMI 3.7e-04 and
        // uniformJumpAMI 7.7e-03 rebuilt, below 1e-13 restored (Arrhenius 6798411). CONTROL
        // BRAE_CONTROL_RHO_RESTART_PAIR_FLUX_REBUILT=1: the cyclic and AMI pairs' flux rebuilt from rho*U over the restore,
        // as before
        static const bool restartPairFluxRebuilt = std::getenv("BRAE_CONTROL_RHO_RESTART_PAIR_FLUX_REBUILT") != nullptr;
        if (hasCyclic_ && !rhoCycStartVol && (!cycPhiFromFile_ || restartPairFluxRebuilt))
        {
            DeviceBuffer<scalar> rhoU[3];
            for (int k = 0; k < 3; ++k)
            {
                deviceHadamard(rhoU[k], th_.rho, Uk_[k]);
            }
            if (cyc_.rotational)
            {
                deviceCyclicFluxRot(cyc_, rhoU[0], rhoU[1], rhoU[2]);
            }
            else
            {
                interfaceFlux(cyc_, rhoU[0], rhoU[1], rhoU[2]);
            }
        }
        // ...and the AMI pair's: the same linearInterpolate(rho*U) & Sf, its coupled interpolation the AMI's
        // (w*(rho U)_own + (1-w)*sum_k w_k (rho U)_nbr_k, cyclicAMIFvPatchField::patchNeighbourField), where the constructor
        // took fvc::flux(U). Not over a flux the constructor restored from the written phi (READ_IF_PRESENT,
        // compressibleCreatePhi.H). CONTROL BRAE_CONTROL_RHO_AMI_START_VOLUMETRIC=1: the volumetric flux, as before.
        static const bool rhoAmiStartVol = std::getenv("BRAE_CONTROL_RHO_AMI_START_VOLUMETRIC") != nullptr;
        if (hasAMI_ && (!amiPhiFromFile_ || restartPairFluxRebuilt) && !rhoAmiStartVol)
        {
            DeviceBuffer<scalar> rhoU[3];
            for (int k = 0; k < 3; ++k)
            {
                deviceHadamard(rhoU[k], th_.rho, Uk_[k]);
            }
            interfaceFlux(ami_, rhoU[0], rhoU[1], rhoU[2]);
        }
        // Same three steps the outer iteration runs, in the same order, so this is OF's validate() with
        // the state OF has at that point -- not a special startup path that could drift from the real one.
        deviceThermoTBoundary(dbP_, dp_, dbHe_, th_.he, tc_, &th_.T, &TFixMask_, &TFixBnd_, TBnd_);
        {
            // the thermo's constructor's rho_b, on p's patch values as read (pBoundaryHeld)
            DeviceBuffer<scalar> pbHeld;
            pBoundaryHeld(pbHeld);
            deviceThermoRhoBoundaryFromValues(pbHeld, TBnd_, tc_, rhoBnd_);
        }
        // Seed the solver rho field's BOUNDARY half, and its prevIter, so the first rho.relax() blends
        // toward the same state OF's does. Seeding prevIter lazily on first use instead makes the first
        // relaxation a no-op and leaves the unrelaxed density in place for the whole run.
        //
        // OF: `volScalarField rho(IOobject("rho", ..., READ_IF_PRESENT, AUTO_WRITE), thermo.rho())`.
        // Present on disk -> the stored field wins, boundary included; absent -> thermo.rho().
        // A seed of another size is a driver's defect, not an absent file: it used to fall to thermo.rho() here unseen
        if (rhoBndSeed && rhoBndSeed->size() != static_cast<std::size_t>(dbP_.n))
        {
            throw std::runtime_error("brae: the registered rho's boundary read from the rho file carries "
                                     + std::to_string(rhoBndSeed->size()) + " values for "
                                     + std::to_string(dbP_.n) + " non-coupled boundary faces");
        }
        if (rhoBndSeed)
        {
            rhoBndP_.copyFrom(*rhoBndSeed);
            rhoBndPPrev_.copyFrom(*rhoBndSeed);
        }
        else
        {
            deviceCopy(rhoBndP_, rhoBnd_);
            deviceCopy(rhoBndPPrev_, rhoBnd_);
        }
        // ...and rho on a fan's or porousBafflePressure's pair, which their jump reads (jumpPairRho), on a start with no rho
        // file: createFields' copy of thermo.rho() (createFields.H:12-23), which heRhoThermo::calculate forms there as
        // rho(p_b, T_b) (heRhoThermo.C:102-140), p_b the owner patch's `value` (setJumpPairStartPressure) and T_b T's cyclic
        // evaluate of the cells (cyclicFvPatchField.C:75-78), he_b = HE(p_b, T_b) there (heThermo.C:75-85) inverting to the
        // same T_b. A rho file's cyclic patch evaluates on construction instead, the coupled interpolation jumpPairRho takes
        // from the cells
        if (compressible_ && !rhoBndSeed)
        {
            const std::vector<scalar> Tc = th_.T.host();
            for (FanPair& f : fanPairs_)
            {
                if (!f.isFan && f.spec.kind != JumpCyclicSpec::Kind::Porous)
                {
                    continue;
                }
                // without a `value` the constructor evaluates, and its updateCoeffs looks the flux up before
                // compressibleCreatePhi.H has registered it (fanFvPatchField.C:121-124, porousBafflePressureFvPatchField.C:
                // 78-84, 136): OpenFOAM stops there
                if (f.pStart.size() != static_cast<std::size_t>(f.n))
                {
                    throw std::runtime_error("brae: rhoSimpleFoam: " + std::string(f.isFan ? "fan" : "porousBafflePressure")
                                             + " on patch '" + fvp_[static_cast<std::size_t>(f.ownPatch)].name
                                             + "' has no `value` on a start without a rho file; rho's start on the pair "
                                             "is thermo's rho(p_b, T_b) at that value. Refused.");
                }
                const std::size_t n = static_cast<std::size_t>(f.n);
                f.rhoStart.resize(n);
                for (std::size_t i = 0; i < n; ++i)
                {
                    const std::size_t o = static_cast<std::size_t>(f.ownCells[i]);
                    const std::size_t nb = static_cast<std::size_t>(f.nbrCells[i]);
                    const scalar Tb = f.ownW[i]*Tc[o] + (scalar(1) - f.ownW[i])*Tc[nb];
                    f.rhoStart[i] = f.pStart[i]/(tc_.R*Tb);
                }
            }
            // ...and on a swirlFanVelocity pair, whose first calcFanJump divides by it (swirlPairRho): p_b the owner's p
            // as constructed (setSwirlStartPressure), T_b the same evaluate
            for (SwirlPair& s : swirlPairs_)
            {
                const std::size_t n = static_cast<std::size_t>(s.n);
                s.rhoStart.resize(n);
                for (std::size_t i = 0; i < n; ++i)
                {
                    const std::size_t o = static_cast<std::size_t>(s.ownCells[i]);
                    const std::size_t nb = static_cast<std::size_t>(s.nbrCells[i]);
                    const scalar Tb = s.ownW[i]*Tc[o] + (scalar(1) - s.ownW[i])*Tc[nb];
                    s.rhoStart[i] = s.pOwn[i]/(tc_.R*Tb);
                }
            }
        }
        // Same density rule as the per-iteration update in rhoSimpleStep (see the long note there): OF's
        // flowRateInletVelocity looks up the REGISTERED rho, which createFields.H has already built by the
        // time U's patches evaluate, so seed avgU from the solver rho -- rhoBndP_, just set above.
        updateFlowRateInlets();
        validateTurbulence();
    }

    // THE COLOUR RULE (the user's decision, 2026-10-16, on the boxy5 UAV case). A Gauss-Seidel smoothSolver
    // on U or on a transported turbulence field is swept in COLOUR order on the GPU: what the case-order path
    // runs -- its smoother and sweep count (see THE SWEEP COUNT below) under the entry's tolerance, relTol,
    // maxIter and minIter -- over another order of the cells, so another iterate after n sweeps, and under a
    // relTol another stopping point. Unlike
    // interFoam's rule (CLAUDE.md) it takes an entry that stops at a relative tolerance: that is every SIMPLE
    // case's U and turbulence entry, and the steady answer is the fixed point, which the sweep order does
    // not move. WHY: OpenFOAM's sweep is one core's recurrence. On the boxy5 UAV (4.94 M cells, 25.96 M
    // internal faces, H100, BRAE_PHASE_TIME=1) the case-order sweeps were 1,670 of a 1,769 ms momentum phase
    // and 437 of a 720 ms turbulence phase per iteration, about 133 ms a sweep.
    // NOT on a mesh with a cyclic or cyclicAMI interface (this driver's colour sweep carries none), NOT under
    // BRAE_SIMPLE_COLOUR_MIN_CELLS cells, NOT on kOmegaSSTLM (its transition scalars are not wired), and only
    // when the driver asked (ctl_.colourWhereGaussSeidel: simpleFoam, unless BRAE_SIMPLE_CASE_SOLVER=1, which
    // CMakeLists.txt sets for every test so the exact gates keep OpenFOAM's order). The rule's own gate is
    // tests/simple_colour_vs_openfoam.sh.
    void DeviceSimpleSolver::decideColourRule(const PrimitiveMesh& m)
    {
        const bool asked = ctl_.colourWhereGaussSeidel;
        const bool anyGs = ctl_.gsU || ctl_.gsK || ctl_.gsEps;
        bool meshTakes = asked;
        if (meshTakes && anyGs && (hasCyclic_ || hasAMI_))
        {
            std::printf("  colour rule: this mesh has a %s interface, which this driver's colour sweep does not "
                        "carry; U and the turbulence fields keep OpenFOAM's order (one CPU core)\n",
                        hasAMI_ ? "cyclicAMI" : "cyclic");
            meshTakes = false;
        }
        if (meshTakes && anyGs && nC_ < simpleColourMinCells())
        {
            std::printf("  colour rule: %ld cells keep OpenFOAM's order on U and the turbulence fields; the colour "
                        "order on the GPU pays from %ld cells up (BRAE_SIMPLE_COLOUR_MIN_CELLS)\n",
                        static_cast<long>(nC_),
                        static_cast<long>(simpleColourMinCells()));
            meshTakes = false;
        }
        colourU_ = meshTakes && ctl_.gsU;
        colourTurb_ = meshTakes && ctl_.turbulent && !ctl_.les && !ctl_.lm && (ctl_.gsK || ctl_.gsEps);
        const std::string secondName = ctl_.sst ? "omega" : "epsilon";
        std::string fields;
        auto smootherWord = [](bool symmetric)
        {
            return std::string(symmetric ? "symGaussSeidel" : "GaussSeidel");
        };
        auto colourNotice = [&](const std::string& field, bool caseSymmetric, bool runSymmetric)
        {
            noticeApproximated("solvers/" + field + " smoother",
                               "case asks '" + smootherWord(caseSymmetric) + "' in OpenFOAM's index order; brae "
                               "sweeps " + smootherWord(runSymmetric) + " in COLOUR order on the GPU, under the "
                               "case's tolerance, relTol, maxIter and minIter with this driver's sweep count -- "
                               "another cell order, so another iterate after n sweeps and another stopping point "
                               "under a relTol. BRAE_SIMPLE_CASE_SOLVER=1 runs OpenFOAM's order");
            fields += (fields.empty() ? "" : ", ") + field;
        };
        // THE SWEEP COUNT this driver runs on a smoothSolver, in either order: one sweep between residual
        // evaluations, whatever the case's nSweeps says -- the U and turbulence solves pass 1. OpenFOAM
        // smooths nSweeps times before it looks at the residual again (smoothSolver.C:186-205), so a case
        // asking 2 stops its solves elsewhere: on the boxy5 UAV case (4.94 M cells) brae's first Ux solve
        // left at 0.0224 where OpenFOAM's left at 0.0024. Kept, not ported -- user decision 2026-10-15,
        // brae keeps its own smoother path where it has one -- and said here, because a silent difference
        // is the defect. The colour rule keeps it too, and that was MEASURED rather than assumed: boxy5 in
        // OpenFOAM-13's freestream form with the case's own nSweeps 2 and GaussSeidel nuTilda, colour order,
        // Ux grew 2.5e-04 -> 9.7e-04 over iterations 500-1000 (OpenFOAM-13 -np 13 sat flat at 2.76e-04 on
        // the same entries); with this driver's count and symGaussSeidel nuTilda Ux reached 3.6e-06 by
        // iteration 400, as OpenFOAM's order with the same settings did (2.0e-06). The rebuilt driver
        // (BRAE_SIMPLEFOAM_V2=1) and the rhoSimpleFoam mirror honour the entry.
        if (colourU_)
        {
            colourNotice("U", ctl_.gsUSym, ctl_.gsUSym);
        }
        if (ctl_.gsU && ctl_.nSweepsU != 1)
        {
            noticeApproximated("solvers/U nSweeps",
                               std::to_string(ctl_.nSweepsU) + " in the case; this driver evaluates the residual "
                               "after every sweep (nSweeps 1), so its U solves stop where OpenFOAM's do not. "
                               "BRAE_SIMPLEFOAM_V2=1 honours the entry.");
        }
        if (colourTurb_)
        {
            if (ctl_.sa)
            {
                colourNotice("nuTilda", ctl_.gsNuTildaSym, ctl_.gsKESym);
            }
            else
            {
                if (ctl_.gsK) colourNotice("k", ctl_.gsKESym, ctl_.gsKESym);
                if (ctl_.gsEps) colourNotice(secondName, ctl_.gsKESym, ctl_.gsKESym);
            }
        }
        if (ctl_.gsK && !ctl_.sa && ctl_.nSweepsKE != 1)
        {
            noticeApproximated("solvers/k nSweeps",
                               std::to_string(ctl_.nSweepsKE) + " in the case; this driver evaluates the "
                               "residual of the turbulence solves after every sweep (nSweeps 1), so they stop "
                               "where OpenFOAM's do not. BRAE_SIMPLEFOAM_V2=1 honours the entry.");
        }
        // the reader left nuTilda's line to this driver when the rule was asked for; under the rule the colour
        // notice already names the smoother, so only the sweep count is said
        if (ctl_.sa && ctl_.gsK && asked)
        {
            noticeNuTildaCaseOrder(ctl_, /*smoother*/!colourTurb_);
        }
        if (colourU_ || colourTurb_)
        {
            // PrimitiveMesh::owner() spans the boundary faces as well, neighbour() stops at the internal ones,
            // so owner is cut to neighbour().size() before the two are paired (rhoSimpleFoamDriver.cu does the same)
            const std::vector<label>& ownerAll = m.owner();
            const std::vector<label>& nei = m.neighbour();
            const std::vector<label> ownerInternal(
                ownerAll.begin(),
                ownerAll.begin() + static_cast<std::ptrdiff_t>(nei.size()));
            colouring_ = buildDeviceCellColouring(ownerInternal, nei, static_cast<int>(nC_));
            if (!colouring_.valid)
                throw std::runtime_error(
                    "brae simpleFoam: the colour rule needs a cell colouring and it could not be built; refusing "
                    "rather than running the order the notice denied. BRAE_SIMPLE_CASE_SOLVER=1 runs OpenFOAM's "
                    "order.");
            std::string sizes;
            for (int c = 0; c + 1 < static_cast<int>(colouring_.startH.size()); ++c)
            {
                if (!sizes.empty()) sizes += ' ';
                sizes += std::to_string(colouring_.startH[static_cast<std::size_t>(c) + 1]
                                      - colouring_.startH[static_cast<std::size_t>(c)]);
            }
            std::printf("  colour rule: %s swept in colour order on the GPU, %d colours (sizes %s)\n",
                        fields.c_str(),
                        colouring_.nColours,
                        sizes.c_str());
        }
        // process-wide like turbPrecon(), so written either way: an earlier solver's setting must not leak
        TurbColourRule& rule = turbColourRule();
        rule.colouring = colourTurb_ ? &colouring_ : nullptr;
        rule.oneSweep = simpleColourOneSweep();
    }

    std::string DeviceSimpleSolver::momentumSolverName() const
    {
        if (colourU_)
        {
            return ctl_.gsUSym ? "smoothSolver[colourSymGaussSeidel]" : "smoothSolver[colourGaussSeidel]";
        }
        if (ctl_.gsU && !hasCyclic_ && !hasAMI_)
        {
            return ctl_.gsUSym ? "smoothSolver[symGaussSeidel]" : "smoothSolver[GaussSeidel]";
        }
        return (ctl_.diluU && dilu_.valid) ? "DILUPBiCGStab" : "Jacobi-BiCGStab";
    }

    void DeviceSimpleSolver::validateTurbulence()
    {
        if (!ctl_.turbulent) return;
        const DeviceMesh& dm = dm_;
        if (ctl_.les)   // pure LES Smagorinsky: nut is algebraic (no bound(k)/bound(omega)); seed it from the initial U.
        {
            // ...with U's patch values as read (UbRead_), what validate()'s fvc::grad(U) finds
            const DeviceBuffer<scalar>* read[3] = {&UbRead_[0], &UbRead_[1], &UbRead_[2]};
            const DeviceBuffer<scalar>* const* asRead = UbRead_[0].size() ? read : nullptr;
            DeviceBuffer<scalar> gradU;
            deviceGradU(dm, dbU_, Uk_[0], Uk_[1], Uk_[2], gradU, hasAMI_ ? &ami_ : nullptr, hasCyclic_ ? &cyc_ : nullptr, asRead, ctl_.gradULeastSq);
            if (ctl_.wale) deviceWaleNut(nC_, gradU, dm.V, ctl_.waleCoeffs, dnut_, &lesDelta_);
            else           deviceSmagorinskyNut(nC_, gradU, dm.V, ctl_.smagCoeffs, dnut_, &lesDelta_);   // nut = Ck*delta*sqrt(k_sgs)
            lesCalculatedNut(gradU, asRead);   // ...and its calculated patches (lesNutCalcB_)
            deviceAlphat(th_, dnut_, tc_);                                    // EddyDiffusivity::correctNut() tail
            return;
        }
        // The names are what let Foam::bound's message name the right field: the "k" slot holds nuTilda
        // under Spalart-Allmaras (see the dbK_ construction), and the second slot is omega or epsilon by
        // model, so a fixed string here would print a line about a field the case does not have.
        // BRAE_CTOR_BOUND=0 skips the pair -- the fail-proof for
        // tests/bound_at_construction_vs_openfoam.sh, which needs every arm to be switchable off.
        // SpalartAllmaras bounds nuTilda in correct() only (SpalartAllmarasBase.C:487): its constructor has no bound, unlike
        // kEpsilon's, RNGkEpsilon's, realizableKE's and kOmegaSST's (kEpsilon.C:182-183, kOmegaSSTBase.C:438-439). A start
        // below 0 is solved from as read. CONTROL BRAE_CONTROL_SA_CTOR_BOUND=1: bound(nuTilda, 0) here, as before
        static const bool saCtorBound = std::getenv("BRAE_CONTROL_SA_CTOR_BOUND") != nullptr;
        const char* ctorBoundEnv = std::getenv("BRAE_CTOR_BOUND");
        if (!(ctorBoundEnv && std::string(ctorBoundEnv) == "0") && (!ctl_.sa || saCtorBound))
        {
            deviceBoundField(dm, dk_,
                             ctl_.sa ? scalar(0.0) : (ctl_.sst ? ctl_.ksstCoeffs.kMin : ctl_.keCoeffs.kMin),
                             ctl_.sa ? "nuTilda" : "k",
                             &dbK_);                                   // bound(k_, kMin_)
            if (!ctl_.sa)
            {
                deviceBoundField(dm, de_,
                                 ctl_.sst ? ctl_.ksstCoeffs.omegaMin : ctl_.keCoeffs.epsilonMin,
                                 ctl_.sst ? "omega" : "epsilon",
                                 &dbEps_);                             // bound(omega_|epsilon_, ...Min_)
            }
        }
        // validate() -> correctNut(): recompute internal nut from the bounded fields + the initial U.
        if (ctl_.sa)
        {
            deviceNutSA(dk_, ctl_.nu, ctl_.saCoeffs.Cv1, dnut_);     // nut = nuTilda*fv1(nuTilda)
        }
        else if (ctl_.sst)
        {
            const DeviceBuffer<scalar>* read[3] = {&UbRead_[0], &UbRead_[1], &UbRead_[2]};
            const DeviceBuffer<scalar>* const* asRead = UbRead_[0].size() ? read : nullptr;
            DeviceBuffer<scalar> gradU;
            deviceGradU(dm, dbU_, Uk_[0], Uk_[1], Uk_[2], gradU,
                        hasAMI_ ? &ami_ : nullptr, hasCyclic_ ? &cyc_ : nullptr, asRead, ctl_.gradULeastSq);
            if (ctl_.gradULimitK > 0.0) deviceCellLimitGradU(dm, dbU_, Uk_[0], Uk_[1], Uk_[2], gradU, ctl_.gradULimitK,
                                                          hasCyclic_ ? &cyc_ : nullptr, hasAMI_ ? &ami_ : nullptr, asRead);   // OF grad(U) cellLimited (validate correctNut)
            DeviceBuffer<scalar> S2;
            deviceS2(gradU, nC_, S2);
            DeviceBuffer<scalar> F2;
            deviceF2(dk_, de_, y_, ctl_.nu, ctl_.ksstCoeffs, F2);
            deviceNutSST(dk_, de_, F2, S2, ctl_.ksstCoeffs, dnut_);   // nut = a1*k/max(a1*omega, b1*F2*sqrt(S2))
        }
        else if (ctl_.keCoeffs.realizable && std::getenv("BRAE_CONTROL_REALIZABLE_CTOR_CONSTANT_CMU") == nullptr)
        {
            // realizableKE's correctNut(): nut = rCmu*k^2/eps, rCmu from grad(U) and the bounded k and epsilon
            // (realizableKE.C:92-98, 83) -- not kEpsilon's constant Cmu, which this took. A restart's first momentum solve,
            // and a cold start's, read it. CONTROL BRAE_CONTROL_REALIZABLE_CTOR_CONSTANT_CMU=1: Cmu*k^2/eps, as before.
            const DeviceBuffer<scalar>* read[3] = {&UbRead_[0], &UbRead_[1], &UbRead_[2]};
            const DeviceBuffer<scalar>* const* asRead = UbRead_[0].size() ? read : nullptr;
            DeviceBuffer<scalar> gradU;
            deviceGradU(dm, dbU_, Uk_[0], Uk_[1], Uk_[2], gradU,
                        hasAMI_ ? &ami_ : nullptr, hasCyclic_ ? &cyc_ : nullptr, asRead, ctl_.gradULeastSq);
            if (ctl_.gradULimitK > 0.0) deviceCellLimitGradU(dm, dbU_, Uk_[0], Uk_[1], Uk_[2], gradU, ctl_.gradULimitK,
                                                          hasCyclic_ ? &cyc_ : nullptr, hasAMI_ ? &ami_ : nullptr, asRead);
            DeviceBuffer<scalar> rCmu, magS;
            deviceRealizableStrain(gradU, dk_, de_, ctl_.keCoeffs.A0, nC_, rCmu, magS);
            deviceRealizableNut(rCmu, dk_, de_, dnut_);
        }
        else
        {
            deviceNut(dk_, de_, dnut_, ctl_.keCoeffs);               // nut = Cmu*k^2/eps
        }
        // The tail of OF's correctNut() for a COMPRESSIBLE model: EddyDiffusivity::correctNut() sets
        // alphat_ = rho*nut/Prt right after nut, so alphat is already turbulent before the FIRST energy
        // equation -- rhoSimpleFoam.C:64 calls turbulence->validate() before the time loop.
        //
        // brae used to update alphat only at the END of the outer iteration, so iteration 1 solved the
        // energy equation with alphat = 0, i.e. alphaEff = laminar alpha alone. On a slow case that is a
        // small error that the next iteration repairs. On NACA0012 the turbulent part is 65x the laminar
        // one (alphaEff 1.67e-03 vs 3.59e-05): the first energy solve had 1/46th of the real thermal
        // diffusivity, T fell 68 K in the first cell off the aerofoil, and the run diverged from there.
        deviceAlphat(th_, dnut_, tc_);
    }

    void DeviceSimpleSolver::setMaxwellSigma(const std::vector<GeometricField<scalar>>& sigma,
                                            const std::vector<FvPatch>& fvp,
                                            const FvGeometry& g)
    {
        if (sigma.size() != 6)
            throw std::runtime_error("brae: setMaxwellSigma needs the six components of sigma.");
        for (int k = 0; k < 6; ++k)
        {
            sig_[k].copyFrom(sigma[k].internal);
            dbSig_[k] = buildDeviceBoundary(sigma[k], fvp, g);
        }
    }

    // OF laminarModels::Maxwell::correct():
    //
    //   P = twoSymm(sigma & gradU) - nuM/lambda*twoSymm(gradU)
    //   ddt(sigma) + div(phi, sigma) + Sp(1/lambda, sigma) == P
    //
    // Six scalar transports sharing one convection matrix and coupled only through the explicit P --
    // OF's fvSymmTensorMatrix is segregated in exactly the same way, so this is the same solve, not an
    // approximation of it. No laplacian: the stress equation has no diffusion term at all.
    void DeviceSimpleSolver::correctMaxwell()
    {
        const DeviceMesh& dm = dm_;
        if (!sig_[0].size())
            throw std::runtime_error(
                "brae: laminar model Maxwell selected but the sigma field was never handed to the solver. "
                "The viscoelastic stress is a TRANSPORTED field with its own initial condition; running "
                "without it would silently solve a Newtonian fluid.");

        DeviceBuffer<scalar> gradU;
        deviceGradU(dm, dbU_, Uk_[0], Uk_[1], Uk_[2], gradU, hasAMI_ ? &ami_ : nullptr, hasCyclic_ ? &cyc_ : nullptr, nullptr, ctl_.gradULeastSq);
        if (ctl_.gradULimitK > 0.0)
            deviceCellLimitGradU(dm, dbU_, Uk_[0], Uk_[1], Uk_[2], gradU, ctl_.gradULimitK,
                                 hasCyclic_ ? &cyc_ : nullptr, hasAMI_ ? &ami_ : nullptr);

        const scalar rLambda = scalar(1)/ctl_.maxwellLambda;
        DeviceBuffer<scalar> P[6];
        deviceMaxwellP(nC_, sig_, gradU, ctl_.maxwellNuM, rLambda, P);

        // div(phi,sigma) is `Gauss vanAlbada` in both tutorials: the NVDTVD ratio built from
        // magSqr(sigma) (OF's limitFuncs::magSqr for a non-scalar type), so ONE limiter per face serves
        // all six components -- which is also why the limiter field is built once, out here.
        DeviceBuffer<scalar> magSig, mgx, mgy, mgz, magBnd;
        const bool vanAlbada = ctl_.divSigmaVanAlbada;
        if (vanAlbada)
        {
            deviceSymmMagSqr(nC_, sig_, magSig);
            deviceBCValue(dbExtrap_, magSig, magBnd);
            deviceGaussGrad(dm, magSig, magBnd, mgx, mgy, mgz);
        }
        const DdtCoeffs ddtc = ddtCoeffs(ddtScheme_, deltaT_, deltaT0_, ocCoeff_, cnWarm_);
        DeviceBuffer<scalar> zeroD(std::vector<scalar>(static_cast<std::size_t>(nC_), scalar(0)));
        DeviceBuffer<scalar> divU;
        deviceDiv(dm, phiInt_, phiBnd_, divU);
        // sigma solves under the turbulence slot's tolerance and relTol, not its own entry's, and at the old
        // cap (kUnreadEntryMaxIter): a known gap
        const ScalarStopRule sigmaStop{ctl_.keTol(), ctl_.keRelTol(), kUnreadEntryMaxIter, 0};
        for (int k = 0; k < 6; ++k)
        {
            const ScalarDdt sDdt{ ddtc, &sigOld_[k],
                                  sigOld2_[k].size() ? &sigOld2_[k] : nullptr,
                                  ddtc.cn ? &sigddt0_[k] : nullptr,
                                  oldVolumes(), oldOldVolumes() };
            deviceSolveScalarTransport(
                dm, dbSig_[k], sig_[k], "sigma", zeroD, phiInt_, phiBnd_, divU,
                /*bounded=*/false, /*limited=*/vanAlbada, /*linearUpwind=*/false, /*nonOrth=*/false,
                /*twoByk=*/scalar(0),   // 0 selects vanAlbada in the shared limiter kernel
                ctl_.relaxSigma, sigmaStop, ctl_.bicgCheckEvery, /*useGS=*/ctl_.gsSigma,
                [&](DeviceBuffer<scalar>& diag, DeviceBuffer<scalar>& src)
                { deviceMaxwellReaction(dm.V, rLambda, P[k], diag, src); },
                nullptr, nullptr, hasAMI_ ? &ami_ : nullptr, hasCyclic_ ? &cyc_ : nullptr, sDdt,
                nullptr, scalar(0), /*boundPositive=*/false,   // sigma is NOT positive-definite: it has negative components
                /*fvoSetMask=*/nullptr, /*fvoSetVal=*/nullptr,
                // the shared magSqr(sigma) limiter -- one per face for all six components (OF limitFuncs)
                vanAlbada ? &magSig : nullptr, vanAlbada ? &mgx : nullptr,
                vanAlbada ? &mgy : nullptr, vanAlbada ? &mgz : nullptr);
        }
    }

    // BRAE_SYM_CHECK=1: print the no-penetration oracle on the boundary velocity correctTurbulence
    // hands the closures. Off by default; it reads three boundary arrays back to the host per call.
    static bool symCheckOn()
    {
        static const bool on = std::getenv("BRAE_SYM_CHECK") != nullptr;
        return on;
    }

    void DeviceSimpleSolver::correctTurbulence(bool releaseGradUMemo)
    {
        const DeviceMesh& dm = dm_;
        // OF calls turbulence->correct() every outer corrector whatever the model is, and for a laminar
        // Maxwell fluid THAT is the stress transport -- there is no nut and no k. It runs before the
        // turbulenceOn gate below, which is a RAS/LES switch and has nothing to say about a material law.
        if (ctl_.maxwell) { correctMaxwell(); return; }
        clearTurbulenceReport();   // OF-style report: collect this step's turbulence solves (Solving for k/omega/...)
        // OF RASModel `turbulence off` -> correct() returns before anything is solved or updated, so k,
        // epsilon/omega and nut stay at the values they were read with and momentum keeps using them
        // (kEpsilon.C:216, and every other model does the same). The report stays empty, which is also
        // what OF prints: no "Solving for k" lines.
        if (!ctl_.turbulenceOn) return;
        // a mapped k|nuTilda or epsilon|omega patch takes its mapped values at its own equation's first assembly
        applyMappedStart(2);
        applyMappedStart(3);
        // TURBULENT INLETS, refreshed HERE and not in the momentum predictor.
        //
        // OF's rule is structural, not per-case: a boundary condition updates when ITS OWN equation is
        // assembled. `turbulentIntensityKineticEnergyInlet` and `turbulentMixingLengthDissipationRateInlet`
        // are k/epsilon BCs, so their updateCoeffs() fires inside kEqn/epsEqn -- which live in
        // kEpsilon::correct() (kEpsilon.C:252,273), called LAST in the outer iteration
        // (rhoSimpleFoam.C:86, after UEqn/EEqn/pEqn). Momentum therefore always sees the PREVIOUS
        // iteration's k, epsilon and nut boundary values.
        //
        // brae refreshed them at the top of solveMomentumPredictor, one phase early. Measured cost on
        // squareBend at iteration 1: the inlet `calculated` nut is built as Cmu*k_b^2/eps_b, so an inlet
        // k already recomputed from THIS iteration's U (1026, = 1.5*(0.05*523.087)^2) made the inlet
        // boundary diffusivity 3.36e-02 against OF's 2.14e-04 -- 157x. That fed the inlet's momentum
        // internalCoeffs (157x), hence Upred (4.76e-02), hence HbyA, phiHbyA, phid, p and U. The 22400
        // WALL faces and the outlet matched OF exactly throughout; only the 400 inlet faces were wrong.
        //
        // A3 fixed these inlets being FROZEN at set-up. This is that fix landing one phase too early.
        //
        // pimpleStep reads what OpenFOAM's updateCoeffs read, in OpenFOAM's order. kEpsilon::correct updates
        // epsilon's boundary first (kEpsilon.C:247), so the mixing-length inlet takes k's patch value as k's
        // LAST evaluate left it, the previous step's (on the first step, the value read from 0/k); k's own
        // boundary moves later, in kEqn's constructor (:273), from U's patch value after the last pressure
        // corrector. kOmegaSSTBase::correct has the same order (kOmegaSSTBase.C:541, 600). The refValue
        // arrays are those values only on a fixedValue face: on RAS/TJunction's pressureInletOutletVelocity
        // inlet U's refValue is the tangential velocity, 0, so the inlet k was EXACTLY 0 from step 2 (and
        // epsilon with it), where OpenFOAM's is 1.5 (I |U_b|)^2 = 4.03e-6 at step 2 on the middle face.
        // rhoSimpleStep takes them here too (enterOpenFoamUpdatePoints). CONTROL BRAE_CONTROL_TURB_INLET_REFVALUE=1: the
        // refValue form on every step, as before.
        //
        // THE FLUX SWITCHES of the two fields (inletOutlet, and the inlets above, which derive from it) move
        // here on pimpleStep and step() as well: valueFraction = neg(phi) is set in the same updateCoeffs, from the flux
        // the LAST pressure corrector made. At the momentum assembly they read the flux from before the
        // step, which on RAS/TJunction is zero at step 1: there the inlet and outlet1 stayed zeroGradient
        // through step 1, where OpenFOAM's had switched to inflow (outlet1's k and epsilon written at their
        // inletValues 0.2 and 200 by OpenFOAM, at the cells' values by brae). kEpsilon and the kOmegaSST family
        // (switchesAtTurbulenceCorrection): the switched boundary is also what the closures' gradients would then
        // read, and these two are handed the stored values below. kOmegaSSTBase::correct switches omega first, in
        // omega_.boundaryFieldRef().updateCoeffs() at the top (kOmegaSSTBase.C:541), and k in kEqn's constructor
        // after omega is solved (:600), from the same flux; see tests/pimple_tjunction_sst_vs_openfoam.sh for the
        // measurement. CONTROL BRAE_CONTROL_TURB_SWITCH_AT_MOMENTUM=1: the momentum assembly's switch, as before.
        static const bool inletRefValue = std::getenv("BRAE_CONTROL_TURB_INLET_REFVALUE") != nullptr;
        static const bool switchAtMomentum = std::getenv("BRAE_CONTROL_TURB_SWITCH_AT_MOMENTUM") != nullptr;
        const bool switchHere = ofUpdatePoints_ && !switchAtMomentum && switchesAtTurbulenceCorrection(ctl_);
        const bool patchValues = hasTurbInlet_ && ofUpdatePoints_ && !inletRefValue;
        DeviceBuffer<scalar> kb;
        if (patchValues) deviceBCValue(dbK_, dk_, kb);   // before either field's boundary moves
        // ...and the STORED patch values of both fields, for the gradients the two equations take. OpenFOAM's
        // updateCoeffs above moves refValue and valueFraction, never the stored value, so the limitedLinear
        // limiter's fvc::grad(k) and fvc::grad(epsilon) (LimitedScheme.C:56) still read what the last evaluate
        // left: 0.2 on the TJunction inlet at step 1, the file's value, where the switched boundary now gives
        // 1.5 (I |U_b|)^2 = 1.0e-6. Taken after the switches, k was 1.28e-5 off OpenFOAM in the three cell
        // columns behind the inlet at step 1 (tight solves, every boundary value equal). The kOmegaSST family reads
        // them in more places: CDkOmega's fvc::grad(k) and fvc::grad(omega) and F1's patch half (kOmegaSSTBase.C:557-562)
        // as well as the two equations' limiters and non-orthogonal corrections. omegaWallFunction's own faces are the
        // exception: its updateCoeffs sets them (omegaWallFunctionFvPatchScalarField.C:167-177), and the closure keeps
        // that. RNGkEpsilon and realizableKE share kEpsilon's closure, unmeasured with this. CONTROL
        // BRAE_CONTROL_TURB_GRAD_AFTER_UPDATE=1: the closure's own values, as before.
        static const bool gradAfterUpdate = std::getenv("BRAE_CONTROL_TURB_GRAD_AFTER_UPDATE") != nullptr;
        const bool storedGrad = switchHere && !gradAfterUpdate;
        DeviceBuffer<scalar> kStored;
        DeviceBuffer<scalar> epsStored;
        if (storedGrad)
        {
            deviceBCValue(dbK_, dk_, kStored);   // SpalartAllmaras: the k slot holds nuTilda, and there is no second field
            if (!ctl_.sa)
            {
                deviceBCValue(dbEps_, de_, epsStored);
            }
        }
        if (switchHere) deviceUpdateInletOutlet(dbEps_, phiBnd_);
        if (patchValues)
            deviceUpdateTurbulentInletSecond(kb, mlMask_, mlLength_,
                                             mixingLengthInletCmu(ctl_), dbEps_);
        // ...and epsilon's or omega's coded and expression conditions, in the same updateCoeffs (codedTurbulenceAtClosure)
        if (codedTurbulenceAtClosure() && !ctl_.sa)
        {
            updateCodedAndExprTurbulence(3);
            if (storedGrad)
            {
                storeCodedAndExprFixedFaces(3, epsStored);
            }
        }
        // k's own updateCoeffs: its flux switch and its turbulentIntensityKineticEnergyInlet, from U's patch values (which the
        // turbulence correction does not move). The kOmegaSST family runs them where kEqn is constructed, after omega is solved
        // (kOmegaSSTBase.C:600), handing them to the closure: CDkOmega and F1 are taken before that (:556-560), and F1's patch
        // half reads k's snGrad under the coefficients the LAST updateCoeffs left -- on the first iteration the constructor's,
        // valueFraction 0, so snGrad 0 on an intensity inlet. Switched first, it read (refValue - k_c)*deltaCoeffs there. MEASURED
        // (incompressible/simpleFoam/squareBend under kOmegaSST from rest, tight solves, iteration 1): F1 on the inlet faces
        // 0.033 where OpenFOAM's is 0.996, k 2.1e-04 from OpenFOAM through the two equations' boundary diffusivities; see
        // tests/simple_sst_inlet_order_vs_openfoam.sh. The other closures read nothing of k's boundary before their k (or
        // nuTilda) equation and keep the switch here. CONTROL BRAE_CONTROL_SST_K_UPDATE_BEFORE_F1=1: the switch here, as before.
        static const bool kUpdateBeforeF1 = std::getenv("BRAE_CONTROL_SST_K_UPDATE_BEFORE_F1") != nullptr;
        const std::function<void()> kUpdate = [&]()
        {
            updateCopiedK();
            // kLowReWallFunction's updateCoeffs, from k's cells as they stand at kEqn
            updateKLowReWall(storedGrad ? &kStored : nullptr);
            if (switchHere)
            {
                deviceUpdateInletOutlet(dbK_, phiBnd_);
            }
            if (patchValues)
            {
                DeviceBuffer<scalar> ub[3];
                for (int k = 0; k < 3; ++k)
                {
                    deviceBCValue(dbU_.comp[k], Uk_[k], ub[k]);
                }
                deviceUpdateTurbulentInletK(ub[0], ub[1], ub[2], tiMask_, tiIntensity_, dbK_);
            }
            // ...and k's (or nuTilda's) coded and expression conditions (codedTurbulenceAtClosure)
            if (codedTurbulenceAtClosure())
            {
                updateCodedAndExprTurbulence(2);
                if (storedGrad)
                {
                    storeCodedAndExprFixedFaces(2, kStored);
                }
            }
        };
        // (not under BRAE_CONTROL_TURB_INLET_REFVALUE, whose refValue form below updates k's inlet and reads it at once)
        const bool kUpdateAtKEqn = ctl_.turbulent && !ctl_.les && ctl_.sst && !ctl_.lm && !kUpdateBeforeF1
                                   && (patchValues || !hasTurbInlet_);
        if (!kUpdateAtKEqn)
        {
            kUpdate();
        }
        if (!patchValues && hasTurbInlet_)
        {
            deviceUpdateTurbulentInletK(dbU_, tiMask_, tiIntensity_, dbK_);
            deviceUpdateTurbulentInletSecond(dbK_, mlMask_, mlLength_,
                                             mixingLengthInletCmu(ctl_), dbEps_);
        }
        // The no-penetration oracle on the boundary velocity THIS function hands the closures.
        // OpenFOAM's basicSymmetry evaluate() gives U_b = U_c - n(n.U_c), so n.U_b == 0 at every call.
        // brae holds a symmetry patch as a mixed refValue rebuilt from U_c (symUpdateKernel), and a
        // refValue built before the momentum solve, blended with the corrected U_c, is a value for the
        // wrong velocity on any plane whose normal is not an axis -- an axis-aligned plane's normal
        // refValue is identically zero and cannot go stale. Printed, not asserted:
        // tests/legacy_symmetry_refresh.sh reads it. Before the refreshes below the momentum solve
        // and the corrector existed it printed 1.01e-01 against |U_b| = 0.266 at iteration 1 of
        // validation/slipTurb from rest (38% penetration), 2.3e-02 at iteration 8; with them, 1e-16.
        if (hasSym_ && symCheckOn())
        {
            DeviceBuffer<scalar> ub[3];
            for (int k = 0; k < 3; ++k) deviceBCValue(dbU_.comp[k], Uk_[k], ub[k]);
            const std::vector<scalar> bx = ub[0].host(), by = ub[1].host(), bz = ub[2].host();
            const std::vector<scalar> nx = dbU_.nx.host(), ny = dbU_.ny.host(), nz = dbU_.nz.host();
            const std::vector<label> sym = dbU_.comp[0].symMask.host();
            scalar maxPen = 0.0, maxU = 0.0;
            int nSym = 0;
            for (int i = 0; i < dbU_.n; ++i)
            {
                if (!sym[i]) continue;
                ++nSym;
                maxPen = std::fmax(maxPen, std::fabs(nx[i] * bx[i] + ny[i] * by[i] + nz[i] * bz[i]));
                maxU   = std::fmax(maxU, std::sqrt(bx[i] * bx[i] + by[i] * by[i] + bz[i] * bz[i]));
            }
            std::printf("symmetry closure check: max|n.U_b| = %.6e  max|U_b| = %.6e  (%d symmetry faces)\n",
                        maxPen, maxU, nSym);
        }
        if (ctl_.les)   // pure LES Smagorinsky: algebraic sub-grid nut = Ck*delta*sqrt(k_sgs) from the current U. No
        {              // transport solve (report stays empty -> no "Solving for k/omega" lines), so no ddt(k/omega) either.
            DeviceBuffer<scalar> gradU;
            // LESModel::correct() corrects the delta first (vanDriestDelta::correct), then the model's correctNut reads it
            takeLesWidthAfterMove();
            if (ctl_.lesVanDriest)
            {
                updateVanDriestDelta();
            }
            deviceGradU(dm, dbU_, Uk_[0], Uk_[1], Uk_[2], gradU, hasAMI_ ? &ami_ : nullptr, hasCyclic_ ? &cyc_ : nullptr, nullptr, ctl_.gradULeastSq);
            if (ctl_.wale) deviceWaleNut(nC_, gradU, dm.V, ctl_.waleCoeffs, dnut_, &lesDelta_);
            else           deviceSmagorinskyNut(nC_, gradU, dm.V, ctl_.smagCoeffs, dnut_, &lesDelta_);
            lesCalculatedNut(gradU);   // ...and its calculated patches (lesNutCalcB_)
            return;
        }
        if (ctl_.turbulent)
        {
            // transient URANS fvm::ddt(k/eps/omega/nuTilda): a per-scalar bundle (steady -> active==false -> no-op, so
            // the steady SIMPLE turbulence stays byte-for-byte). dk_=k|nuTilda (kOld_), de_=epsilon|omega (e2Old_).
            // ...or, on the steady step, the turbulence equations' own Euler derivative (setSteadyTurbulenceDdt), whose old
            // levels step() took at the start of the iteration
            const bool steadyDdt = (ddtScheme_ == DdtScheme::steadyState) && steadyTurbulenceDdtActive();
            const DdtCoeffs ddtc = steadyDdt ? ddtCoeffs(steadyTurbDdt_, steadyTurbDeltaT_, scalar(0))
                                             : ddtCoeffs(ddtScheme_, deltaT_, deltaT0_, ocCoeff_, cnWarm_);
            const ScalarDdt kDdt{ ddtc, &kOld_,  kOld2_.size()  ? &kOld2_  : nullptr, ddtc.cn ? &kddt0_ : nullptr, oldVolumes(), oldOldVolumes() };
            DeviceBuffer<scalar> divUAbs;   // kEpsilon's and kOmegaSST's divU on a moving mesh (absoluteDivU)
            const ScalarDdt sDdt{ ddtc, &e2Old_, e2Old2_.size() ? &e2Old2_ : nullptr, ddtc.cn ? &e2ddt0_ : nullptr, oldVolumes(), oldOldVolumes() };
            const ScalarDdt reDdt{ ddtc, &ReThetatOld_, ReThetatOld2_.size() ? &ReThetatOld2_ : nullptr, ddtc.cn ? &ReThetatddt0_ : nullptr, oldVolumes(), oldOldVolumes() };   // kOmegaSSTLM
            const ScalarDdt giDdt{ ddtc, &gammaIntOld_, gammaIntOld2_.size() ? &gammaIntOld2_ : nullptr, ddtc.cn ? &gammaIntddt0_ : nullptr, oldVolumes(), oldOldVolumes() };
            // The two-equation closures' gradients, each from its own fvSchemes entry (scheme_parse.cuh). A grad(k) or
            // grad(epsilon|omega) these closures do not compute is refused here, where the gradient is taken.
            if (!ctl_.sa && !ctl_.gradTurbUncomputed.empty())
                throw std::runtime_error("brae: " + ctl_.gradTurbUncomputed);
            TurbScalarGradLimits turbGradLim;
            turbGradLim.kField = ctl_.gradKLimitK;
            turbGradLim.eField = ctl_.gradEpsLimitK;
            turbGradLim.kLU    = ctl_.gradKLULimitK;
            turbGradLim.eLU    = ctl_.gradEpsLULimitK;
            // ...each one's base scheme, and grad(U)'s (scheme_parse.cuh resolves them where it resolves the limits)
            turbGradLim.kFieldLeastSq = ctl_.gradKLeastSq;
            turbGradLim.eFieldLeastSq = ctl_.gradEpsLeastSq;
            turbGradLim.kLULeastSq    = ctl_.gradKLULeastSq;
            turbGradLim.eLULeastSq    = ctl_.gradEpsLULeastSq;
            turbGradLim.uLeastSq      = ctl_.gradULeastSq;
            // LESModel::correct() runs delta_().correct() FIRST (vanDriestDelta::correct: every calcInterval-th time index)
            takeLesWidthAfterMove();
            if (ctl_.lesVanDriest)
            {
                updateVanDriestDelta();
            }
            if (ctl_.sa)    // one-equation: dk_ slot holds nuTilda; relaxK/limitedK/twoBykK carry the nuTilda settings
                deviceSpalartAllmarasCorrect(dm, dbU_, dbK_, Uk_[0], Uk_[1], Uk_[2], dk_, dnut_, y_, phiInt_, phiBnd_,
                                             ctl_.nu, ctl_.kRelaxEqn(), kStopRule(ctl_), ctl_.boundedK, ctl_.limitedK, ctl_.twoBykK,
                                             ctl_.saCoeffs, ctl_.bicgCheckEvery, ctl_.luK, ctl_.nonOrth,
                                             ctl_.gsK, hasAMI_ ? &ami_ : nullptr, hasCyclic_ ? &cyc_ : nullptr, kDdt,   // nuTilda ddt (kOld_)
                                             ctl_.des, ctl_.iddes, ctl_.iddes ? &hmax_ : nullptr, ctl_.iddes ? &hwn_ : nullptr, &lesDelta_,
                                             wallN_.size() ? &wallN_ : nullptr,   // SA-DDES/IDDES length-scale limiter (no-op for plain SA-RANS)
                                             // grad(U)'s own limiter for Omega and Stilda: SpalartAllmarasBase.C:461
                                             // takes fvc::grad(U), the gradSchemes entry. It was 0, unlimited.
                                             saGradLimit(ctl_.gradULimitK),
                                             /*nSweeps*/1, ctl_.gsKESym,   // ...and WHICH GaussSeidel the case named: OF has two in that family and
                                             // GaussSeidelSmoother.C sweeps ascending ONLY. Passing this is what
                                             // keeps the legacy arm from answering a `GaussSeidel` case with the
                                             // symmetric sweep in silence, now that the substitution notice is gone.
                                             saGradLimit(ctl_.gradKLULimitK),   // linearUpwind's named grad(nuTilda): ran unlimited
                                             saGradLimit(ctl_.gradKLimitK),     // gradSchemes grad(nuTilda), the non-orth correction's
                                             releaseGradUMemo,
                                             lapLimit(ctl_, "closure"),   // `limited corrected <psi>` on nuTilda
                                             storedGrad ? &kStored : nullptr,   // nuTilda's stored patch values (above)
                                             ctl_.gradULeastSq,     // the base schemes of grad(U), linearUpwind's named
                                             ctl_.gradKLULeastSq,   // grad(nuTilda) and gradSchemes grad(nuTilda)
                                             ctl_.gradKLeastSq);
            else if (ctl_.sst)   // de_ slot holds omega; relaxEps/limitedEps/twoBykEps carry the omega-equation settings
            {
                deviceKOmegaSSTCorrect(dm, wall_, dbEps_, dbK_, dbU_, Uk_[0], Uk_[1], Uk_[2], dk_, de_, dnut_, y_,
                                       phiInt_, phiBnd_, ctl_.nu, ctl_.epsRelaxEqn(), ctl_.kRelaxEqn(), kStopRule(ctl_), epsStopRule(ctl_), ctl_.boundedK, ctl_.boundedEps,
                                       ctl_.limitedK, ctl_.limitedEps, ctl_.twoBykK, ctl_.twoBykEps, ctl_.ksstCoeffs, ctl_.bicgCheckEvery,
                                       ctl_.luK, ctl_.luEps, ctl_.nonOrth, ctl_.gradULimitK, ctl_.gsK, ctl_.gsEps, hasAMI_ ? &ami_ : nullptr, hasCyclic_ ? &cyc_ : nullptr,
                                       ctl_.lm ? gammaIntEff_.data() : nullptr,   // LM: scale k Pk/epsilonByk by the lagged gammaIntEff
                                       static_cast<int>(ctl_.nutWall),   // near-wall G0 uses the same BC-chosen wall nut as the momentum shear
                                       ctl_.atmNutk,   // atmNutkWallFunction on the walls, for the near-wall G0
                                       kDdt, sDdt, ctl_.des, ctl_.iddes, ctl_.iddes ? &hmax_ : nullptr, ctl_.iddes ? &hwn_ : nullptr,   // ddt(k)/ddt(omega) + kOmegaSSTDDES/IDDES DES limiter (no-op for RANS)
                                       compressible_ ? &th_.rho : nullptr,   // rho-weight every k/omega term, as OF's alpha*rho* does
                                       compressible_ ? &th_.mu : nullptr,   // laminar dynamic mu; F1/F2 get nu = mu/rho from it
                                       (compressible_ && wfNu_.size()) ? &wfNu_ : nullptr,   // nu at WALL faces for omegaWallFunction/G0
                                       compressible_ ? &turbulenceRhoBnd() : nullptr,   // rho_b: divU is div of the VOLUMETRIC flux, not the mass flux
                                       // Order matters: with an EXTRAPOLATED nut_b this made omega worse
                                       // (3.1e-5 -> 3.2e-3). Enabled only now that nut_b is evaluated.
                                       nutBndAll_.size() ? &nutBndAll_ : nullptr,
                                       compressible_ ? &muBnd_ : nullptr,
                                       turbGradLim,   // grad(k), grad(omega) and each linearUpwind's named gradient
                                       // fvOptions scalarFixedValueConstraint (k / omega)
                                       fixScaK_ ? &fixScaMask_ : nullptr, fixScaK_ ? &fixScaKVal_ : nullptr,
                                       fixScaE_ ? &fixScaMask_ : nullptr, fixScaE_ ? &fixScaEVal_ : nullptr,
                                       &lesDelta_,   // the case's `delta` for the DDES length scale (empty -> cubeRootVol)
                                       /*nSweeps*/1, ctl_.gsKESym,   // ...and WHICH GaussSeidel the case named
                                       lapLimit(ctl_, "closure"),   // `limited corrected <psi>` on k and omega
                                       storedGrad ? &kStored : nullptr,     // k's and omega's patch values before the switches above
                                       storedGrad ? &epsStored : nullptr,
                                       kUpdateAtKEqn ? &kUpdate : nullptr,   // k's updateCoeffs at kEqn (above)
                                       absoluteDivU(divUAbs) ? &divUAbs : nullptr,
                                       omegaFivMask_.size() ? &omegaFivMask_ : nullptr);
                if (ctl_.lm)   // Langtry-Menter: transport ReThetat + gammaInt, update gammaIntEff for next iter
                    deviceKOmegaSSTLMCorrect(dm, dbU_, dbReThetat_, dbGammaInt_, Uk_[0], Uk_[1], Uk_[2], dk_, de_, dnut_, y_,
                                             ReThetat_, gammaInt_, gammaIntEff_, phiInt_, phiBnd_, ctl_.nu, ctl_.epsRelax(),
                                             ctl_.keTol(), ctl_.keRelTol(), ctl_.bicgCheckEvery, ctl_.bounded, ctl_.nonOrth,
                                             ctl_.gsEps, hasAMI_ ? &ami_ : nullptr, hasCyclic_ ? &cyc_ : nullptr, reDdt, giDdt,   // LM transition ddt
                                             // limitedLinear/linearUpwind were already defaulting off on
                                             // this arm -- passing them explicitly changes nothing and is
                                             // only here to reach gsSymmetric. That the LEGACY driver does
                                             // not forward the case's div scheme to the two transition
                                             // scalars is a separate gap, not one this line introduces.
                                             /*limitedLinear*/false, /*linearUpwind*/false, ctl_.gsKESym,
                                             lapLimit(ctl_, "closure"),   // `limited corrected <psi>` on the two transition scalars
                                             ctl_.gradULeastSq);          // grad(U)'s base scheme
            }
            else
                deviceKEpsilonCorrect(dm, wall_, dbEps_, dbK_, dbU_, Uk_[0], Uk_[1], Uk_[2], dk_, de_, dnut_,
                                      phiInt_, phiBnd_, ctl_.nu, ctl_.epsRelaxEqn(), ctl_.kRelaxEqn(), kStopRule(ctl_), epsStopRule(ctl_), ctl_.boundedK, ctl_.boundedEps,
                                      ctl_.limitedK, ctl_.limitedEps, ctl_.twoBykK, ctl_.twoBykEps, ctl_.keCoeffs, ctl_.bicgCheckEvery,
                                      ctl_.luK, ctl_.luEps, ctl_.nonOrth, ctl_.gsK, ctl_.gsEps, hasAMI_ ? &ami_ : nullptr, hasCyclic_ ? &cyc_ : nullptr,
                                      static_cast<int>(ctl_.nutWall),   // near-wall G0 uses the same BC-chosen wall nut as the momentum shear
                                      ctl_.atmNutk,   // atmNutkWallFunction on the walls, for the near-wall G0
                                      kDdt, sDdt,   // transient fvm::ddt(k)/ddt(epsilon)  (sDdt = the 2nd-scalar bundle)
                                      compressible_ ? &th_.rho : nullptr,   // alpha*rho on every k/eps RHS term + diffusivity
                                      compressible_ ? &th_.mu : nullptr,    // laminar dynamic mu
                                      compressible_ ? &turbulenceRhoBnd() : nullptr,   // rho_b: divU from the VOLUMETRIC flux
                                      (compressible_ && wfNu_.size()) ? &wfNu_ : nullptr,   // nu at wall faces (OF nu(patchi))
                                      nutBndAll_.size() ? &nutBndAll_ : nullptr,   // nut_b -> DkEff/DepsEff(patchi)
                                      compressible_ ? &muBnd_ : nullptr,
                                      turbGradLim,          // grad(k), grad(epsilon) and each linearUpwind's named gradient
                                      ctl_.gradULimitK,     // kEpsilon::correct()'s own fvc::grad(U) -> gradSchemes grad(U)
                                      // fvOptions scalarFixedValueConstraint (OF eqn.setValues per field)
                                      fixScaK_ ? &fixScaMask_ : nullptr, fixScaK_ ? &fixScaKVal_ : nullptr,
                                      fixScaE_ ? &fixScaMask_ : nullptr, fixScaE_ ? &fixScaEVal_ : nullptr,
                                      /*nSweeps*/1, ctl_.gsKESym,   // ...and WHICH GaussSeidel the case named
                                      lapLimit(ctl_, "closure"),    // `limited corrected <psi>` on k and epsilon
                                      storedGrad ? &kStored : nullptr,
                                      storedGrad ? &epsStored : nullptr,
                                      absoluteDivU(divUAbs) ? &divUAbs : nullptr);
        }
    }

    // flowRateInletVelocity's updateCoeffs. OpenFOAM runs it inside the momentum matrix constructor
    // (fvMatrix.C:396 -> flowRateInletVelocityFvPatchVectorField.C:201-238), where it ASSIGNS the patch
    // value outright -- `operator==(avgU*n)` at .C:195-196 -- so the case file's `value` survives only
    // until the first assembly. This lives here, in the one method all three steps enter
    // (step / rhoSimpleStep / pimpleStep), beside the other updateCoeffs equivalents.
    //
    // It used to be called ONLY from rhoSimpleStep and from revalidateAfterThermo, both compressible: on
    // the incompressible and PIMPLE lineages frMagSf_ was built and never read, so a flowRateInletVelocity
    // inlet of EITHER form stayed at the file's seed for the whole run. Measured on a laminar duct against
    // real simpleFoam, seed (5 0 0) against OpenFOAM's 5.166: U 1.10e-02 at iteration 1 growing to
    // 3.28e-02, and 7.02e-01 on a mass-form case whose rhoInlet is not 1.
    void DeviceSimpleSolver::updateFlowRateInlets()
    {
        if (frPatches_.empty()) return;
        // The registered rho, when there is one. rhoBndP_ is the solver's RELAXED boundary density and is
        // what OF's lookupPatchField returns; rhoBnd_ is the thermo one. Feeding the thermo density where
        // the flux uses the relaxed one is the angledDuct defect -- see the note in rhoSimpleStep.
        const DeviceBuffer<scalar>& frRho =
            (rhoBndP_.size() == static_cast<std::size_t>(dbP_.n)) ? rhoBndP_ : rhoBnd_;
        const bool rhoRegistered = compressible_ && frRho.size() == static_cast<std::size_t>(dbP_.n);
        for (std::size_t k = 0; k < frPatches_.size(); ++k)
        {
            const FlowRatePatch& fp = frPatches_[k];
            scalar sumRhoA = 0.0;
            if (!fp.isMass)
            {
                // The volumetric branch: rho is literally one{} (.C:208-210), so the divisor is pure area.
                // deviceSumMag and a plain sum coincide -- the mask is magSf on the patch, 0 elsewhere.
                sumRhoA = deviceSumMag(frMagSf_[k]);
            }
            else if (rhoRegistered)
            {
                // `rho thermo:rho`: that registered field's patch values (.C:215-221), heRhoThermo's
                const DeviceBuffer<scalar>& rho = fp.thermoRho ? thermoRhoBoundary(fp.name) : frRho;
                sumRhoA = deviceDot(rho, frMagSf_[k]);              // .C:215-220
            }
            else if (fp.thermoRho)
            {
                thermoRhoBoundary(fp.name);
            }
            else if (fp.rhoInlet > 0.0)
            {
                sumRhoA = fp.rhoInlet * deviceSumMag(frMagSf_[k]);    // .C:233
            }
            else
            {
                // No usable density: OpenFOAM FatalErrors when `rhoInlet` is absent (.C:225-231), and
                // with `rhoInlet 0` it passes that guard, divides by zero and writes inf/nan while
                // exiting 0 -- checked on validation/incFR. Neither is a run worth producing, and
                // silently taking rho = 1 instead would be a wrong inlet velocity with no message.
                throw std::runtime_error(
                    "brae: flowRateInletVelocity on patch '" + fp.name + "' gives a massFlowRate, and "
                    "this solver registers no density field to divide it by. OpenFOAM needs a positive "
                    "`rhoInlet` here and fails without one (flowRateInletVelocityFvPatchVectorField.C:"
                    "225-231); with `rhoInlet 0` it divides by zero and writes inf. Supply a positive "
                    "rhoInlet, or use volumetricFlowRate.");
            }
            if (sumRhoA <= 0.0) continue;
            deviceUpdateFlowRateInlet(dbU_, frMagSf_[k], -fp.mdot / sumRhoA, frNx_, frNy_, frNz_);
        }
    }

    // nuEff at the boundary faces from the current fields, and the boundary nut with it (nutBndAll_, dnutBndWall_): moved here
    // unchanged from solveMomentumPredictor, which calls it at the start of every assembly, so that the step can make the same
    // values again after its turbulence correction (refreshNutBoundary), as the multi-GPU driver's transient step does
    void DeviceSimpleSolver::boundaryNuEff(
        const DeviceBuffer<scalar>& nuEff,
        DeviceBuffer<scalar>& nuEffBnd)
    {
        // nuEff at boundary FACES: turbulent uses the TRUE wall nut (nutkWallFunction), not the cell value, so the
        // wall shear matches OpenFOAM; laminar/non-wall faces use the adjacent cell value.
        // Boundary turbulent viscosity into muEff_b. OF: mut(patchi) = rho.boundaryField()[patchi]*nut(patchi),
        // so the wall nut -- which every wall function returns KINEMATIC -- is rho_b-weighted here, exactly as
        // the cell value is above. Incompressible keeps the plain sum.
        auto addWallNutToMuEff =
            [&](const DeviceBuffer<scalar>& nutB,
                DeviceBuffer<scalar>& muEffB)
            {
                deviceCopy(nutBndAll_, nutB);   // same nut: alphat_b (compressible) + DkEff/DepsEff(patchi)
                if (!compressible_)
                {
                    deviceAxpy(1.0, nutB, muEffB);
                    return;
                }
                DeviceBuffer<scalar> mutB;
                deviceHadamard(mutB, turbulenceRhoBnd(), nutB);
                deviceAxpy(1.0, mutB, muEffB);
            };

        if (ctl_.turbulent && ctl_.les)
        {
            // pure LES Smagorinsky: NO k-based wall function (there is no k field). Honour a velocity-based nut wall
            // function (nutUSpaldingWallFunction) if the 0/nut BC selects it; otherwise extrapolate the cell nuEff
            // (nu+nut) to the boundary (calculated/zeroGradient/fixedValue nut -> adjacent-cell sub-grid nut), exactly
            // as the laminar path does.
            // ...and every other patch by its nut type, as the RAS closures do (nonWallNutPatches): a `calculated` one
            // holds the model's expression, ~1e-35 (lesNutCalcB_), so its nuEff is nu. Extrapolating the cells' nuEff there
            // put nu + nut_P on LES/vortexShed's fixed-value inlet under Smagorinsky, 2.4e-05 off OpenFOAM by step 3
            // (Arrhenius 5899516). CONTROL BRAE_CONTROL_LES_PATCH_NUT_EXTRAPOLATED=1: the cells' nuEff on every patch
            // but the Spalding wall, as before.
            static const bool lesExtrapolated = std::getenv("BRAE_CONTROL_LES_PATCH_NUT_EXTRAPOLATED") != nullptr;
            if (ctl_.nutWall == NutWall::Spalding)
            {
                deviceCopy(nuEffBnd, nuBndConst_);
                // The first Newton starts from the patch's nut as read (nutUSpaldingWallFunction calcUTau: `nutw = *this`),
                // as the RAS branch's does. It started from zero: under the case's default tolerance 0.01 that stops at
                // another uTau, U 4.6e-08 off OpenFOAM at LES/vortexShed's first step where starting both from zero gives
                // 3.3e-08 (Arrhenius 5904933). Seeded here rather than by passing the file to the kernel, which would also
                // put the file's nut on the non-wall faces the control below reads. CONTROL BRAE_CONTROL_WALL_NUT_ZERO_SEED=1.
                static const bool zeroSeed = std::getenv("BRAE_CONTROL_WALL_NUT_ZERO_SEED") != nullptr;
                if (dnutBndWall_.size() != nuBndConst_.size() && nutBndFile_.size() == nuBndConst_.size() && !zeroSeed)
                {
                    deviceCopy(dnutBndWall_, nutBndFile_);
                }
                deviceBoundaryNutSpalding(dbU_, bndIsWall_, bndY_, Uk_[0], Uk_[1], Uk_[2], dnut_, ctl_.nu, ctl_.saCoeffs, dnutBndWall_, spaldingControls_,
                                          compressible_ ? &nuWallBnd_ : nullptr);
                if (lesExtrapolated)
                {
                    deviceAxpy(1.0, dnutBndWall_, nuEffBnd);
                }
                else
                {
                    DeviceBuffer<scalar> nutB;
                    deviceCopy(nutB, dnutBndWall_);
                    nonWallNutPatches(nutB, /*calculatedDone=*/false);
                    deviceAxpy(1.0, nutB, nuEffBnd);
                    deviceCopy(nutBndAll_, nutB);
                }
            }
            else if (lesExtrapolated)
            {
                deviceBCValue(dbExtrap_, nuEff, nuEffBnd);
            }
            else
            {
                DeviceBuffer<scalar> nutB;
                deviceBCValue(dbExtrap_, dnut_, nutB);
                nonWallNutPatches(nutB, /*calculatedDone=*/false);
                deviceCopy(nuEffBnd, nuBndConst_);
                deviceAxpy(1.0, nutB, nuEffBnd);
                deviceCopy(nutBndAll_, nutB);
            }
        }
        else if (ctl_.turbulent)
        {
            deviceCopy(nuEffBnd, nuBndConst_);
            // Wall nut chosen by the 0/nut BC TYPE (ctl_.nutWall), matching OpenFOAM, NOT the model.
            if (ctl_.sa && ctl_.nutWall == NutWall::LowRe)
            {
                // nutLowReWallFunction on SA: calcNut() returns Zero UNCONDITIONALLY on every model
                // (nutLowReWallFunctionFvPatchScalarField.C:38-42), so the wall faces carry NO
                // turbulent viscosity and the wall shear is molecular -- the low-Re treatment
                // bump2D:SpalartAllmaras asks for. This branch used to be unreachable: the `ctl_.sa ||`
                // hard-force below ran Spalding's Newton uTau under this BC's name (audit finding #15).
                // The SA `calculated` patches still carry nuTilda_b*fv1(chi_b), the same rescue as the
                // Spalding branch runs.
                const std::size_t nb = bndIsWall_.size();
                if (dnutBndWall_.size() != nb) dnutBndWall_.resize(nb);
                cudaCheck(cudaMemsetAsync(dnutBndWall_.data(), 0, nb * sizeof(scalar),
                                          cudaStreamPerThread), "sa lowRe wall nut");
                if (hasNutCalc_)
                {
                    DeviceBuffer<scalar> ntB, saNutB;
                    deviceBCValue(dbK_, dk_, ntB);            // nuTilda's own patch values (dk_ is nuTilda for SA)
                    deviceNutSABoundary(ntB, compressible_ ? &nuWallBnd_ : nullptr,
                                        ctl_.nu, ctl_.saCoeffs.Cv1, saNutB);
                    deviceSelectFixedFlux(nutCalcSel_, saNutB, dnutBndWall_);
                }
                nonWallNutPatches(dnutBndWall_, true);
                addWallNutToMuEff(dnutBndWall_, nuEffBnd);
            }
            else if (ctl_.sa || ctl_.nutWall == NutWall::Spalding)   // nutUSpaldingWallFunction (velocity-based Newton uTau): SA when the BC selects it (or names none), or the BC on any model
            {
                // nu_w per face, turbulenceModel::nu(patchi) = mu_b/rho_b (nutUSpaldingWallFunctionFvPatchScalarField.C:55, :129),
                // as the LES branch above and the nutU and nutUBlended branches below pass it. It was null here, so a
                // compressible case ran Spalding's law on ctl_.nu: rhoSimpleFoam's nutUSpaldingWallFunction row 2.169e-02
                // (k top) off OpenFOAM (Arrhenius 6727374).
                deviceBoundaryNutSpalding(dbU_, bndIsWall_, bndY_, Uk_[0], Uk_[1], Uk_[2], dnut_, ctl_.nu, ctl_.saCoeffs, dnutBndWall_, spaldingControls_,
                                          compressible_ ? &nuWallBnd_ : nullptr, nutBndFile_.size() ? &nutBndFile_ : nullptr);
                // SPALART-ALLMARAS: the `calculated` patches carry nuTilda_b*fv1(chi_b), which is what OF's
                // correctNut leaves there -- `nut_ = nuTilda_*fv1` is a GeometricField assignment, so the
                // patch value comes from nuTilda's PATCH value. brae had no SA branch here at all (the
                // guard on the kEpsilon path reads `!ctl_.sa`), so those faces kept whatever 0/nut held.
                //
                // That is not a small error when 0/nut is a placeholder. On pimpleFoam/LES/vortexShed
                // `internalField uniform 1.0e-05` with nu = 1e-05, while the physical value is
                // nuTilda*fv1 = 1e-05*2.786e-03 = 2.79e-08 -- 360x smaller. brae's boundary nuEff came out
                // 2.000e-05 against OpenFOAM's 1.0028e-05, so every non-wall patch's momentum
                // internalCoeffs was 2x: predicted 1.9944, measured 1.9944 against the OF stage oracle.
                // Same defect class as the 704x `fixedValue` inlet above, one turbulence model along.
                if (hasNutCalc_ && ctl_.sa)
                {
                    DeviceBuffer<scalar> ntB, saNutB;
                    deviceBCValue(dbK_, dk_, ntB);            // nuTilda's own patch values (dk_ is nuTilda for SA)
                    deviceNutSABoundary(ntB, compressible_ ? &nuWallBnd_ : nullptr,
                                        ctl_.nu, ctl_.saCoeffs.Cv1, saNutB);
                    deviceSelectFixedFlux(nutCalcSel_, saNutB, dnutBndWall_);   // calc faces only; wall faces keep Spalding
                }
                nonWallNutPatches(dnutBndWall_, ctl_.sa);
                addWallNutToMuEff(dnutBndWall_, nuEffBnd);
            }
            else if (ctl_.nutWall == NutWall::NutU)   // nutUWallFunction (log-law yPlus, stepwise blend)
            {
                deviceBoundaryNutU(dbU_, bndIsWall_, bndY_, Uk_[0], Uk_[1], Uk_[2], dnut_, ctl_.nu,
                                   ctl_.keCoeffs.kappa, ctl_.keCoeffs.E, dnutBndWall_,
                                   compressible_ ? &nuWallBnd_ : nullptr,
                                   nutBndFile_.size() ? &nutBndFile_ : nullptr,
                                   ctl_.nutBlend);
                nonWallNutPatches(dnutBndWall_, false);
                addWallNutToMuEff(dnutBndWall_, nuEffBnd);
            }
            else if (ctl_.nutWall == NutWall::Blended)   // nutUBlendedWallFunction (velocity-based binomial n=4 blend) on kEps/kOmegaSST
            {
                deviceBoundaryNutBlended(dbU_, bndIsWall_, bndY_, Uk_[0], Uk_[1], Uk_[2], dnut_, ctl_.nu, ctl_.keCoeffs.kappa, ctl_.keCoeffs.E, dnutBndWall_,
                                         compressible_ ? &nuWallBnd_ : nullptr,
                                   nutBndFile_.size() ? &nutBndFile_ : nullptr);
                nonWallNutPatches(dnutBndWall_, false);
                addWallNutToMuEff(dnutBndWall_, nuEffBnd);
            }
            else if (ctl_.nutWall == NutWall::Tabulated)
            {
                // nutTabulatedWallFunction: u+ from the walls' table at Re = |U_p - U_w| y/nu_w
                // (nutUTabulatedWallFunctionFvPatchScalarField.C:37-86), computed where the other velocity laws are
                if (nutTableData_.size() != ctl_.nutTableData.size())
                {
                    nutTableData_.copyFrom(ctl_.nutTableData);
                }
                // CONTROL BRAE_CONTROL_NUT_TABULATED_SHIFTED=1: the table's abscissa one interval late (x0 + dx), so u+ is
                // read one interval early -- deliberately wrong. (Reading it without its log10 switch, the row's own wrong
                // form, sends Re past the table's top, which brae refuses: see uPlusTableValue.)
                static const bool tableShifted = std::getenv("BRAE_CONTROL_NUT_TABULATED_SHIFTED") != nullptr;
                UPlusTableCase table = ctl_.nutTable;
                if (tableShifted)
                {
                    static bool said = false;
                    if (!said)
                    {
                        std::printf("  *** CONTROL MODE: nutTabulatedWallFunction reads its table one interval early. This "
                                    "run is deliberately wrong. ***\n");
                        said = true;
                    }
                    table.x0 = table.x0 + table.dx;
                }
                deviceBoundaryNutTabulated(dbU_,
                                           bndIsWall_,
                                           bndY_,
                                           Uk_[0],
                                           Uk_[1],
                                           Uk_[2],
                                           dnut_,
                                           ctl_.nu,
                                           table,
                                           nutTableData_,
                                           ctl_.nutTableName,
                                           dnutBndWall_,
                                           compressible_ ? &nuWallBnd_ : nullptr,
                                           nutBndFile_.size() ? &nutBndFile_ : nullptr);
                nonWallNutPatches(dnutBndWall_, false);
                addWallNutToMuEff(dnutBndWall_, nuEffBnd);
            }
            else if (ctl_.nutWall == NutWall::NutURough || ctl_.nutWall == NutWall::AtmNut
                     || ctl_.nutWall == NutWall::AtmNutU)
            {
                // nutURoughWallFunction / atmNutWallFunction / atmNutUWallFunction: each a velocity law of the patch's
                // own entries (ctl_.nutLaw, selectNutWall), computed where the other wall nuts are, from the same U and k
                // (nutURoughWallFunctionFvPatchScalarField.C:38-80, atmNutWallFunctionFvPatchScalarField.C:88-109,
                // atmNutUWallFunctionFvPatchScalarField.C:57-96)
                deviceBoundaryNutLaw(dbU_,
                                     bndIsWall_,
                                     bndY_,
                                     Uk_[0],
                                     Uk_[1],
                                     Uk_[2],
                                     dk_,
                                     dnut_,
                                     ctl_.nu,
                                     ctl_.nutLaw,
                                     dnutBndWall_,
                                     compressible_ ? &nuWallBnd_ : nullptr,
                                     nutBndFile_.size() ? &nutBndFile_ : nullptr);
                nonWallNutPatches(dnutBndWall_, false);
                addWallNutToMuEff(dnutBndWall_, nuEffBnd);
            }
            else   // k-based wall nut: nutkWallFunction (smooth), or atmNutkWallFunction (rough) on its walls (ctl_.atmNutk)
            {
                DeviceBuffer<scalar> nutBnd;
                // kEpsilon only: the 'calculated' nut patches carry Cmu*k_b^2/eps_b. The SST's nut has a
                // different expression (a1*k/max(a1*omega, b1*F2*sqrt(S2))) that needs boundary F2 and S2,
                // so it keeps the extrapolated value until that is measured and built.
                DeviceBuffer<scalar> kB, eB;
                const bool keNut = hasNutCalc_ && !ctl_.sst && !ctl_.sa && !ctl_.keCoeffs.realizable;
                if (keNut) { deviceBCValue(dbK_, dk_, kB); deviceBCValue(dbEps_, de_, eB); }
                deviceBoundaryNut(dbU_.comp[0], bndIsWall_, bndY_, dk_, dnut_, ctl_.nu, nutBnd, ctl_.keCoeffs, ctl_.atmNutk,
                                  compressible_ ? &nuWallBnd_ : nullptr,
                                  keNut ? &nutCalcMask_ : nullptr,
                                  keNut ? &kB : nullptr,
                                  keNut ? &eB : nullptr,
                                  ctl_.nutBlend);
                // SST: the 'calculated' patches carry a1*k_b/max(a1*om_b, b1*F2_b*sqrt(S2_b)) -- a different
                // expression from kEpsilon's, needing boundary F2 and S2. Overwrites those faces only.
                if (hasNutCalc_ && ctl_.sst)
                    sstCalculatedNut(nutBnd);
                // realizableKE: the 'calculated' patches carry rCmu*k_b^2/eps_b, rCmu from the patch's own grad(U), k and
                // epsilon (realizableKE.C:46-71, 83: correctNut's nut_ assignment is field arithmetic). They were left at the
                // cell's value: MEASURED on validation/pitzDailyRKE, nut on the inlet 2.2 from OpenFOAM's after two iterations
                // with the cells' nut fixed (Arrhenius 6099961). CONTROL BRAE_CONTROL_REALIZABLE_CALC_NUT_CELL=1: as before.
                static const bool rkeCalcNutCell = std::getenv("BRAE_CONTROL_REALIZABLE_CALC_NUT_CELL") != nullptr;
                if (hasNutCalc_ && !ctl_.sst && !ctl_.sa && ctl_.keCoeffs.realizable && !rkeCalcNutCell)
                {
                    const DeviceMesh& dmR = dm_;
                    DeviceBuffer<scalar> kBr, eBr, gradUr;
                    deviceBCValue(dbK_, dk_, kBr);
                    deviceBCValue(dbEps_, de_, eBr);
                    deviceGradU(dmR, dbU_, Uk_[0], Uk_[1], Uk_[2], gradUr,
                                hasAMI_ ? &ami_ : nullptr, hasCyclic_ ? &cyc_ : nullptr, nullptr, ctl_.gradULeastSq);
                    if (ctl_.gradULimitK > 0.0)
                    {
                        deviceCellLimitGradU(dmR, dbU_, Uk_[0], Uk_[1], Uk_[2], gradUr, ctl_.gradULimitK,
                                             hasCyclic_ ? &cyc_ : nullptr, hasAMI_ ? &ami_ : nullptr);
                    }
                    // a fluxCorrectedVelocity face's snGrad is zero, as in sstCalculatedNut
                    DeviceBuffer<scalar> fcUb[3];
                    const DeviceBuffer<scalar>* fcRead[3] = {&fcUb[0], &fcUb[1], &fcUb[2]};
                    if (hasFluxCorrectedU_)
                    {
                        fluxCorrectedSnGradValuesU(fcUb);
                    }
                    deviceRealizableNutBoundary(dbU_, kBr, eBr, gradUr, nC_, Uk_[0], Uk_[1], Uk_[2], nutCalcMask_,
                                                ctl_.keCoeffs.A0, nutBnd, hasFluxCorrectedU_ ? fcRead : nullptr);
                }
                // nutLowReWallFunction: calcNut() is Zero UNCONDITIONALLY
                // (nutLowReWallFunctionFvPatchScalarField.C:38-42 is the whole function). It differs from
                // the k-based branch ONLY in the wall value, so the branch above runs in full -- the
                // 'calculated' faces, the SST expression, all of it -- and the WALL faces alone are then
                // zeroed. Writing zeros over the entire boundary array instead cost bump2D:kOmegaSST
                // U 1.781e-03 against a 1.5e-03 bound and nut 2.444e-01 against 2.2e-01, because it
                // destroyed the calculated inlet/outlet values this branch had just computed.
                if (ctl_.nutWall == NutWall::LowRe && bndIsWall_.size() == nutBnd.size())
                {
                    DeviceBuffer<scalar> keep;
                    deviceCopy(keep, nutBnd);
                    cudaCheck(cudaMemsetAsync(nutBnd.data(), 0,
                                              nutBnd.size() * sizeof(scalar), cudaStreamPerThread),
                              "nutLowRe wall nut");
                    // writes `keep` where the mask is 0, i.e. every NON-wall face keeps what the branch
                    // above computed; wall faces stay at the zero OpenFOAM gives them.
                    deviceSelectFixedFlux(bndIsWall_, keep, nutBnd);
                }
                if (ctl_.nutWall == NutWall::NutkRough)
                {
                    applyNutkRoughWall(nutBnd);
                }
                // ...then pin the faces whose nut BC fixes a value to that value. Last, so it overrides
                // whatever the wall/calculated evaluation left there.
                if (hasNutFixed_ && nutBndFile_.size() == nutBnd.size())
                    deviceSelectFixedFlux(nutFixedMask_, nutBndFile_, nutBnd);
                // the calculated faces are made above (kEpsilon, kOmegaSST and realizableKE each by its own expression)
                nonWallNutPatches(nutBnd, true);
                deviceCopy(dnutBndWall_, nutBnd);   // materialised: gpuSimpleFoam reads it for wallForces
                addWallNutToMuEff(nutBnd, nuEffBnd);
            }
        }
        else if (compressible_ && ctl_.gnPowerLaw)
            // generalizedNewtonian: OF's nuEff(patchi) is nu_.boundaryField()[patchi] -- the SAME
            // strain-rate viscosity as the interior, NOT the molecular mu. Taking mu_b = thermo mu here put
            // 1100x too little viscosity on every wall face (interior 0.9945 Pa.s vs thermo 8.9e-4), and the
            // wall shear is where a duct's entire pressure drop comes from: the profile came out flat
            // (U min 1.26 against OF's 0.031), the pressure drop 5x low, and the dissipation heating with it.
            // The face value is the adjacent cell's, as the incompressible laminar branch below does.
            deviceBCValue(dbExtrap_, nuEff, nuEffBnd);
        else if (compressible_)
            deviceCopy(nuEffBnd, muBnd_);   // laminar compressible: mu_b = Sutherland(T_b), OF transport_.mu(patchi)
        else
            deviceBCValue(dbExtrap_, nuEff, nuEffBnd);   // laminar: adjacent-cell value
    }

    // kOmegaSST's correctNut on its calculated patches, a1 k_b/max(a1 omega_b, b1 F2_b sqrt(S2_b)) (kOmegaSSTBase.C:123): written
    // on the faces nutCalcMask_ marks, the rest of nutBnd as it was
    void DeviceSimpleSolver::sstCalculatedNut(DeviceBuffer<scalar>& nutBnd)
    {
        const DeviceMesh& dm = dm_;
        DeviceBuffer<scalar> kBs, omBs, gradUs;
        deviceBCValue(dbK_, dk_, kBs);
        deviceBCValue(dbEps_, de_, omBs);
        // Before the first momentum assembly (pimpleFoam's validateNutBoundary) this is validate()'s correctNut, whose
        // fvc::grad(U) and snGrad read U's patch values as read (UbRead_, as validateTurbulence's internal half does):
        // an inletOutlet face's stored value, where the construction seed is inletValue, and a
        // pressureInletOutletVelocity face's, where the seed is the cell's. UbRead_ is cleared at that assembly, so
        // every later call evaluates as before. MEASURED (Arrhenius 6230287), with the seed:
        // pimple_des_step_vs_openfoam's kOmegaSST arms 4.7e-04 off OpenFOAM, pimple_tjunction_sst_vs_openfoam's
        // restart 4.9e-06 off its continuous run. CONTROL BRAE_CONTROL_SST_PATCH_NUT_U_SEED=1: the seed, as before
        static const bool uSeed = std::getenv("BRAE_CONTROL_SST_PATCH_NUT_U_SEED") != nullptr;
        const DeviceBuffer<scalar>* read[3] = {&UbRead_[0], &UbRead_[1], &UbRead_[2]};
        const DeviceBuffer<scalar>* const* asRead = (UbRead_[0].size() && !uSeed) ? read : nullptr;
        deviceGradU(dm, dbU_, Uk_[0], Uk_[1], Uk_[2], gradUs,
                    hasAMI_ ? &ami_ : nullptr, hasCyclic_ ? &cyc_ : nullptr, asRead, ctl_.gradULeastSq);
        // correctNut's S2 on these faces is the model's own fvc::grad(U), so gradSchemes grad(U) here too
        // (kOmegaSSTBase.C correct(), then the patch half of nut_'s assignment). MEASURED: nuEff 4.7e-02 off
        // on a slip patch beside a wall with cellLimited (JUPITER job 2641827), and exact without it.
        static const bool sstNutUnlimited = std::getenv("BRAE_CONTROL_SST_NUT_UNLIMITED") != nullptr;
        if (ctl_.gradULimitK > 0.0 && !sstNutUnlimited)
            deviceCellLimitGradU(dm, dbU_, Uk_[0], Uk_[1], Uk_[2], gradUs, ctl_.gradULimitK,
                                 hasCyclic_ ? &cyc_ : nullptr, hasAMI_ ? &ami_ : nullptr, asRead);
        // the patch snGrad from the constructor's coefficients while U's values are as read (UbReadSn_, set beside UbRead_)
        const DeviceBuffer<scalar>* readSn[3] = {&UbReadSn_[0], &UbReadSn_[1], &UbReadSn_[2]};
        const DeviceBuffer<scalar>* const* asReadSn = (asRead && UbReadSn_[0].size()) ? readSn : asRead;
        // ...and a fluxCorrectedVelocity face's snGrad is zeroGradient's zero (zeroGradientFvPatchField.H:136-139, which
        // fluxCorrectedVelocityFvPatchVectorField.H does not override), where (U_b - U_c)*deltaCoeffs would read the flux's
        // normal component (gaussGrad::correctBoundaryConditions takes the patch's snGrad()). MEASURED with it
        // read: U 1.7e-05 (simpleFoam), 2.2e-08 (pimpleFoam), 3.5e-05 (rhoSimpleFoam) from OpenFOAM at step 20 in the inlet
        // cells, through nut on the inlet (bc rows, Arrhenius 6794041)
        DeviceBuffer<scalar> fcUb[3];
        const DeviceBuffer<scalar>* fcRead[3] = {&fcUb[0], &fcUb[1], &fcUb[2]};
        if (hasFluxCorrectedU_ && !asReadSn)
        {
            fluxCorrectedSnGradValuesU(fcUb);
            asReadSn = fcRead;
        }
        deviceSSTNutBoundary(dbU_, kBs, omBs, y_,   // CELL wall distance (bndY_ is 0 off-wall)
                             compressible_ ? &nuWallBnd_ : nullptr, ctl_.nu,
                             gradUs, nC_, Uk_[0], Uk_[1], Uk_[2],
                             nutCalcMask_, ctl_.ksstCoeffs, dnut_, nutBnd, asReadSn);
    }

    // correctNut's nut_.correctBoundaryConditions() on the faces of every patch that is not a wall: each face takes what its
    // own nut condition evaluates (deviceNutPatchEvaluate; the kinds were read at set-up). boundaryNuEff's wall-function
    // branch has made the wall faces, and a calculated patch's faces when calculatedDone; it left the others at the file's
    // value (under the velocity-based wall functions), at zero (SpalartAllmaras under nutLowReWallFunction) or at the cell's
    // value (the k-based one, an inletOutlet's inflow faces included). The inletOutlet family switches on phiBnd_ as it stands:
    // the last corrector's flux after the turbulence correction (refreshNutBoundary), as correctNut's own evaluate does.
    // realizableKE's calculated faces are the branch's own too (deviceRealizableNutBoundary).
    // MEASURED (pimpleFoam/RAS/TJunction, every entry against OpenFOAM v2412 serial at steps 1-3, Arrhenius 5845340, before):
    // kEpsilon under nutkWallFunction with an inletOutlet outlet 9.0e-01 (nut), under nutUSpaldingWallFunction 1.0 (the
    // calculated inlet held at the file's 0), kOmegaSST the same 9.2e-01 and 1.0, SpalartAllmaras with a zeroGradient outlet
    // 2.3e-04 (U). CONTROL BRAE_CONTROL_NUT_PATCH_TYPES_IGNORED=1: the faces as the branch left them, as before
    void DeviceSimpleSolver::nonWallNutPatches(DeviceBuffer<scalar>& nutBnd, bool calculatedDone)
    {
        static const bool ignored = std::getenv("BRAE_CONTROL_NUT_PATCH_TYPES_IGNORED") != nullptr;
        if (ignored || !nutPatchKind_.size()) return;
        DeviceBuffer<scalar> calc;
        bool haveCalc = false;
        if (hasNutCalc_ && !calculatedDone)
        {
            if (ctl_.les)
            {
                if (lesNutCalcB_.size())
                {
                    deviceCopy(calc, lesNutCalcB_);
                    haveCalc = true;
                }
            }
            else if (ctl_.sa)
            {
                DeviceBuffer<scalar> ntB;
                deviceBCValue(dbK_, dk_, ntB);   // nuTilda's own patch values (dk_ is nuTilda for SA)
                deviceNutSABoundary(ntB, compressible_ ? &nuWallBnd_ : nullptr, ctl_.nu, ctl_.saCoeffs.Cv1, calc);
                haveCalc = true;
            }
            else if (ctl_.sst)
            {
                deviceCopy(calc, nutBnd);
                sstCalculatedNut(calc);
                haveCalc = true;
            }
            else if (!ctl_.keCoeffs.realizable)
            {
                DeviceBuffer<scalar> kB, eB;
                deviceBCValue(dbK_, dk_, kB);
                deviceBCValue(dbEps_, de_, eB);
                deviceNutKEpsilonBoundary(kB, eB, ctl_.keCoeffs.Cmu, dbU_.comp[0].faceCell, dnut_, calc);
                haveCalc = true;
            }
        }
        deviceNutPatchEvaluate(nutPatchKind_, nutPatchRef_, dbU_.comp[0].faceCell, phiBnd_, dnut_,
                               haveCalc ? &calc : nullptr, nutBnd);
    }

    // correctNut's boundary half (kOmegaSST.C correctNut -> nut_.correctBoundaryConditions(), and every closure's): the patch nut
    // of the fields the closure just solved, which is what OpenFOAM writes and what its next momentum assembly reads. This
    // driver kept the patch nut its momentum assembly had made from the fields before the closure, so the written patches were
    // one correction behind: on snappyHexMesh's Ahmed body brae's iteration n was OpenFOAM's n - 1 to 5e-17, on all five patches
    // (outlet 3.3e-2 from OpenFOAM's n; Arrhenius jobs 5042510, 5042627). Nothing read them within a run: the next assembly
    // makes these same values again before any reader. The next assembly takes these (nuEffBndHeld_) in place of making them
    // again: the same inputs (no field moves between the closure and that assembly), and the same number of evaluations, which
    // the iterative wall functions (nutUSpalding, nutU, nutUBlended start their Newton from the last value) need to stay byte
    // for byte what they were. Incompressible only: a compressible step's rho_b moves between the two. CONTROL
    // BRAE_CONTROL_NUT_BOUNDARY_LAG=1: the assembly's, as before
    // Each epsilonWallFunction patch's own Cmu, kappa and E onto the wall data's per-face arrays, which the epsilon wall
    // function (deviceWallEpsG0) reads for epsilon0 and G0 in place of the model's (epsilonWallFunctionFvPatchScalarField.C
    // :192-195). Called after every buildDeviceWallData, which leaves those arrays empty.
    // CONTROL BRAE_CONTROL_EPS_WALL_COEFFS_MODEL=1: the model-wide values on every wall, as before. WRONG where a patch
    // writes its own.
    void DeviceSimpleSolver::applyEpsilonWallCoeffs()
    {
        // atmEpsilonWallFunction / atmOmegaWallFunction on the wall faces (their z0), whichever closure the case runs.
        // CONTROL BRAE_CONTROL_ATM_WALL_SMOOTH=1: none, so the smooth wall functions run there -- deliberately wrong
        static const bool atmSmooth = std::getenv("BRAE_CONTROL_ATM_WALL_SMOOTH") != nullptr;
        if (atmSmooth && !ctl_.atmWallZ0.empty())
        {
            static bool said = false;
            if (!said)
            {
                std::printf("  *** CONTROL MODE: atmEpsilonWallFunction / atmOmegaWallFunction run as the smooth wall "
                            "functions, z0 left out. This run is deliberately wrong. ***\n");
                said = true;
            }
        }
        fillAtmWallZ0(wall_, fvp_, ctl_.turbWallPatch, atmSmooth ? std::vector<std::vector<scalar>>{} : ctl_.atmWallZ0);
        // each wall's epsilon (omega) blender and lowReCorrection, per face (fillWallBlend): the kernels took
        // omegaWallFunction's binomial and epsilonWallFunction's stepwise on every face, and one lowReCorrection for every
        // wall, on when any epsilon patch set it
        fillWallBlend(wall_, fvp_, ctl_.turbWallPatch, ctl_.turbWallOmega, ctl_.turbWallBlend, ctl_.turbWallLowRe);
        static const bool modelWide = std::getenv("BRAE_CONTROL_EPS_WALL_COEFFS_MODEL") != nullptr;
        if (modelWide)
        {
            static bool told = false;
            if (!told)
            {
                std::printf("  *** CONTROL MODE: epsilonWallFunction takes the model's Cmu, kappa and E on every wall, "
                            "not its patch's. This run is deliberately wrong. ***\n");
                told = true;
            }
            return;
        }
        fillEpsilonWallCoeffs(wall_, fvp_, ctl_.turbWallPatch, ctl_.epsWallCmu, ctl_.epsWallKappa, ctl_.epsWallE);
    }

    // rhoSimpleStep holds nut's patch values from one correctNut to the next, as OpenFOAM does: they move only where correctNut
    // evaluates them, validate() before the first iteration and the end of every turbulence correction, and each momentum
    // assembly's muEff() = mu() + rho*nut reads them with mu's and the registered rho's patch values of the moment. brae made
    // them again at every assembly, and at the first one after U's patch values as read were released: validate()'s
    // fvc::grad(U) reads those, and kOmegaSST's calculated nut, a1 k_b/max(a1 omega_b, b1 F2_b sqrt(S2_b)), takes S2_b from
    // it. MEASURED on validation/rhoTI from 0 (S2 of tests/rho_update_points_vs_openfoam.sh), every solve pinned, against
    // OpenFOAM's instrumented rhoSimpleFoam (tools/dumpPEqn) at iteration 1: muEff on the inlet faces 1.179e-03 in
    // OpenFOAM, a1 k/(a1 omega) of the file's k 0.1 and omega 100, and 4.805e-04 in brae, its b1 F2 sqrt(S2) branch on the
    // flowRateInletVelocity's evaluated U_b; the outlet's and both walls' equal (Arrhenius 6301685). The RAS models' sum
    // only; a laminar, LES or Maxwell step evaluates as before. CONTROL BRAE_CONTROL_RHO_NUT_BOUNDARY_ONE_USE=1: made at
    // every assembly, as before.
    bool DeviceSimpleSolver::holdRhoNutBnd() const
    {
        static const bool oneUse = std::getenv("BRAE_CONTROL_RHO_NUT_BOUNDARY_ONE_USE") != nullptr;
        static const bool lag = std::getenv("BRAE_CONTROL_NUT_BOUNDARY_LAG") != nullptr;
        return compressible_ && ofUpdatePoints_ && ctl_.turbulent && !ctl_.les && !ctl_.maxwell && !ctl_.gnPowerLaw && !oneUse
               && !lag;
    }

    void DeviceSimpleSolver::refreshNutBoundary()
    {
        static const bool lag = std::getenv("BRAE_CONTROL_NUT_BOUNDARY_LAG") != nullptr;
        // `turbulence off`: correct() returns before correctNut (Smagorinsky.C:145, kOmegaSSTBase.C:502, ...), so nut's patch
        // values stay what validate() made, which the first assembly holds (nuEffBndHeld_). Evaluated again here, a wall
        // function that depends on U moved every step: LES/vortexShed's cylinder under Smagorinsky had its Spalding nut
        // 2.8e-13 where OpenFOAM's stays 0, 6.3e-08 on nut's scale (Arrhenius 5905712). CONTROL
        // BRAE_CONTROL_FROZEN_NUT_BOUNDARY_REFRESHED=1: evaluated again, as before.
        static const bool frozenRefreshed = std::getenv("BRAE_CONTROL_FROZEN_NUT_BOUNDARY_REFRESHED") != nullptr;
        if (!ctl_.turbulenceOn && nuEffBndHeldValid_ && !frozenRefreshed)
        {
            return;
        }
        nuEffBndHeldValid_ = false;
        // rhoSimpleStep: nut's patch values as correctNut leaves them (nutBndAll_, what the writer writes and alphat_w
        // reads). They were the last momentum assembly's, one correction behind: OpenFOAM's iteration-1 inlet nut 2883.3 on
        // squareBend was brae's at iteration 2 (Arrhenius 6291525). CONTROL BRAE_CONTROL_NUT_BOUNDARY_LAG=1: as before.
        if (compressible_ && ctl_.turbulent && ofUpdatePoints_ && !lag)
        {
            DeviceBuffer<scalar> muEff;
            deviceHadamard(muEff, th_.rho, dnut_);
            deviceAxpy(1.0, th_.mu, muEff);
            DeviceBuffer<scalar> muEffBnd;
            boundaryNuEff(muEff, muEffBnd);
            if (holdRhoNutBnd())
            {
                deviceCopy(rhoNutBndHeld_, nutBndAll_);
                rhoNutBndHeldValid_ = true;
            }
            return;
        }
        if (!ctl_.turbulent || compressible_ || ctl_.maxwell || lag) return;
        DeviceBuffer<scalar> nuEff;
        deviceCopy(nuEff, dnut_);
        deviceAxpy(1.0, nuConst_, nuEff);
        boundaryNuEff(nuEff, nuEffBndHeld_);
        nuEffBndHeldValid_ = true;
    }

    namespace
    {
    // dst[i] = src[i] wherever mask[i]
    __global__ void takeMaskedK(
        int n,
        const label* __restrict__ mask,
        const scalar* __restrict__ src,
        scalar* __restrict__ dst)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n)
        {
            return;
        }
        if (mask[i])
        {
            dst[i] = src[i];
        }
    }

    // An inletOutlet T's patch value as Tw.evaluate() makes it (inletOutletFvPatchField::updateCoeffs, mixedFvPatchField::evaluate):
    // the inletValue where the flux is inflow, the cell's T where it is outflow. inletValue is null when the caller has none, and
    // those faces keep what they hold
    __global__ void inletOutletTK(
        int n,
        const label* __restrict__ ioMask,
        const label* __restrict__ bcType,
        const label* __restrict__ faceCell,
        const scalar* __restrict__ Tcell,
        const scalar* __restrict__ inletValue,
        scalar* __restrict__ TBnd)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n)
        {
            return;
        }
        if (!ioMask[i])
        {
            return;
        }
        if (bcType[i] == 1)
        {
            if (inletValue)
            {
                TBnd[i] = inletValue[i];
            }
            return;
        }
        TBnd[i] = Tcell[faceCell[i]];
    }

    // psi_b/rho_b for a perfect gas: psi = 1/(R T) (perfectGas.H), over the boundary rho that weighted phiHbyA
    __global__ void psiOverRhoBoundaryK(
        int n,
        scalar R,
        const scalar* __restrict__ TBnd,
        const scalar* __restrict__ rhoBnd,
        scalar* __restrict__ out)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n)
        {
            return;
        }
        out[i] = scalar(1) / (R * TBnd[i] * rhoBnd[i]);
    }
    } // namespace

    // A mixed T patch fixes its value (mixedFvPatchField.H:197), so thermo's calculate() keeps T_b there and makes he, psi,
    // rho, mu and alpha from it (hePsiThermo.C:73-85; heRhoThermo.C the same): an inletOutlet T keeps what the EEqn's assembly
    // evaluated (mixedEnergyFvPatchScalarField::updateCoeffs -> Tw.evaluate(): the inletValue on inflow, the PRE-solve cell on
    // outflow) until the next EEqn. brae made T_b from the solved energy, one iteration ahead on every outflow face, and the
    // outlet's rho, psi and written T with it.
    void DeviceSimpleSolver::holdInletOutletT(DeviceBuffer<scalar>& TBnd) const
    {
        if (TBnd.size() == 0 || TioHeld_.size() != TBnd.size() || dbHe_.ioMask.size() != TBnd.size())
        {
            return;
        }
        const int n = static_cast<int>(TBnd.size());
        takeMaskedK<<<nBlocks(n), TPB>>>(
            n,
            dbHe_.ioMask.data(),
            TioHeld_.data(),
            TBnd.data());
        cudaCheck(cudaGetLastError(), "holdInletOutletT");
        // ...and a plain mixed T the same way: its Tw.evaluate() inside the same updateCoeffs blends refValue with the
        // PRE-solve cell (vf Tref + (1 - vf)(T_c + refGrad/deltaCoeffs)), and thermo keeps that until the next EEqn. TioHeld_
        // holds it there: deviceThermoTBoundary before the solve, which inletOutletTK leaves alone off the ioMask. MEASURED
        // on the bc_rows rho fixture's mixed row (valueFraction 0.3, refValue 350, the walls' T 300 at the start), every
        // iteration written: iteration 1 T internal within 9.4e-13 of OpenFOAM, T on the patch 2.6e-04 off (OpenFOAM's 315
        // = 0.3 x 350 + 0.7 x 300, brae's from the solved cells), rho there the same, nut on it 2.3e-05 (Arrhenius 6704680).
        // CONTROL BRAE_CONTROL_RHO_T_MIXED_POST_SOLVE=1: the mixed faces' T_b from the solved energy, as before.
        static const bool mixedPostSolve = std::getenv("BRAE_CONTROL_RHO_T_MIXED_POST_SOLVE") != nullptr;
        if (!mixedPostSolve && dbHe_.mixedMask.size() == TBnd.size())
        {
            // mixedHoldMask_: the mixed faces less externalWallHeatFluxTemperature's (setThermalPatches)
            const DeviceBuffer<label>& hold = mixedHoldMask_.size() == TBnd.size() ? mixedHoldMask_ : dbHe_.mixedMask;
            takeMaskedK<<<nBlocks(n), TPB>>>(
                n,
                hold.data(),
                TioHeld_.data(),
                TBnd.data());
            cudaCheck(cudaGetLastError(), "holdMixedT");
        }
    }

    // A flowRateInletVelocity or flowRateOutletVelocity naming `rho thermo:rho` (flowRateDensity) divides by that registered
    // field's patch values (flowRateInletVelocityFvPatchVectorField.C:215-221, flowRateOutletVelocity...C:199-205).
    // heRhoThermo's rho_ is thermo:rho (rhoThermo.C:50), set at the thermo's construction and at each thermo.correct()
    // (heRhoThermo.C calculate) only, so at the momentum assembly it is the last EEqn's and at pEqn.H's
    // U.correctBoundaryConditions() this iteration's EEqn's, where the registered rho is still the last tail's (pEqn.H:105
    // comes after). brae keeps both: rhoBndEEqn_ from each EEqn, and before the first the step top's rhoBnd_, the thermo
    // of the start's p and T (also what a construction's evaluate reads). MEASURED (local OpenFOAM v2412,
    // tests/bc_rows/rows_vfuv.py): `rho thermo:rho` against `rho rho`, U inlet 3.9e-03 with rho relaxed 0.5 and the outlet
    // 8.6e-04 with rho relaxed 0.1. psiThermo registers no thermo:rho (OpenFOAM takes the constant there): refused.
    const DeviceBuffer<scalar>& DeviceSimpleSolver::thermoRhoBoundary(const std::string& patch) const
    {
        const std::size_t n = static_cast<std::size_t>(dbP_.n);
        if (!compressible_ || !tc_.rhoThermoType)
        {
            throw std::runtime_error("brae: the flow-rate velocity patch '" + patch + "' names `rho thermo:rho`, which only "
                                     "a heRhoThermo registers (rhoThermo.C:50), and this run has none (OpenFOAM then takes "
                                     "the constant rhoInlet|rhoOutlet). Refused.");
        }
        if (rhoBndEEqn_.size() == n)
        {
            return rhoBndEEqn_;
        }
        if (rhoBnd_.size() != n)
        {
            throw std::runtime_error("brae: the flow-rate velocity patch '" + patch + "' (rho thermo:rho) reached its update "
                                     "before thermo's boundary rho was formed");
        }
        return rhoBnd_;
    }

    // CompressibleTurbulenceModel reads the solver's rho through rho_: nu(patchi) = mu_b/rho_b (CompressibleTurbulenceModel.H),
    // mut = rho*nut, and phi()/interpolate(rho_) for divU -- the registered field pEqn.H relaxed, not thermo's.
    // CONTROL BRAE_CONTROL_RHO_TURB_THERMO_STATE=1: thermo's boundary rho, as before.
    const DeviceBuffer<scalar>& DeviceSimpleSolver::turbulenceRhoBnd() const
    {
        static const bool thermoState = std::getenv("BRAE_CONTROL_RHO_TURB_THERMO_STATE") != nullptr;
        if (ofUpdatePoints_ && compressible_ && !thermoState && rhoBndP_.size() == rhoBnd_.size())
        {
            return rhoBndP_;
        }
        return rhoBnd_;
    }

    // See the header. enterOpenFoamUpdatePoints is what pimpleStep calls before its first assembly, and the only readers of what
    // it sets (solveMomentumPredictor, correctTurbulence) run after that call either way. Without it, the evaluation took an
    // inletOutlet face's construction coefficients (fixedValue(inletValue)) where validate() reads the stored value: restarts
    // and starts from a developed field moved, pimple_tjunction_sst_vs_openfoam's restart by 5.6e-03 and
    // pimple_des_step_vs_openfoam by 1.1e-03 (Arrhenius 6230035). CONTROL BRAE_CONTROL_NUT_VALIDATE_CONSTRUCTION_COEFFS=1: the
    // evaluation without it, as at 80b5e86b.
    void DeviceSimpleSolver::validateNutBoundary()
    {
        static const bool constructionCoeffs = std::getenv("BRAE_CONTROL_NUT_VALIDATE_CONSTRUCTION_COEFFS") != nullptr;
        if (!constructionCoeffs)
        {
            enterOpenFoamUpdatePoints();
        }
        refreshNutBoundary();
    }

    void DeviceSimpleSolver::boundaryStressFields(
        const char* who,
        const std::function<void(DeviceForceFields&)>& use)
    {
        if (compressible_) throw std::runtime_error(std::string("functionObjects ") + who + ": not carried on a compressible driver");
        // fvc::grad(U) under the case's grad(U) scheme, the same two forms the turbulence model takes it in
        DeviceBuffer<scalar> gradU;
        deviceGradU(dm_, dbU_, Uk_[0], Uk_[1], Uk_[2], gradU, hasAMI_ ? &ami_ : nullptr, hasCyclic_ ? &cyc_ : nullptr, nullptr, ctl_.gradULeastSq);
        if (ctl_.gradULimitK > 0.0)
            deviceCellLimitGradU(dm_, dbU_, Uk_[0], Uk_[1], Uk_[2], gradU, ctl_.gradULimitK, hasCyclic_ ? &cyc_ : nullptr,
                                 hasAMI_ ? &ami_ : nullptr);
        DeviceBuffer<scalar> UB[3];
        for (int k = 0; k < 3; ++k) deviceBCValue(dbU_.comp[k], Uk_[k], UB[k]);
        DeviceBuffer<scalar> pB;
        deviceBCValue(dbP_, dp_, pB);
        // nuEff at the boundary faces: nu + the boundary nut the step made last (refreshNutBoundary: correctNut's, after the
        // turbulence correction), boundaryNuEff's own sum. NOT boundaryNuEff called again: the iterative wall functions
        // (nutUSpalding, nutU, nutUBlended) start their Newton from the last value, so a second evaluation here would change
        // the run a functionObject only measures. Laminar: nu
        DeviceBuffer<scalar> nuEffB;
        deviceCopy(nuEffB, nuBndConst_);
        if (ctl_.turbulent && ctl_.les)
        {
            // boundaryNuEff's LES branch, its inputs as the step left them: the patch nut it last made (nutBndAll_: the Spalding
            // wall's and every other patch's by its type), else -- under its control -- the Spalding wall nut, else the cells'
            // nuEff extrapolated to the faces
            if (nutBndAll_.size() == nuBndConst_.size())
            {
                deviceAxpy(1.0, nutBndAll_, nuEffB);
            }
            else if (ctl_.nutWall == NutWall::Spalding && dnutBndWall_.size() == nuBndConst_.size())
            {
                deviceAxpy(1.0, dnutBndWall_, nuEffB);
            }
            else
            {
                DeviceBuffer<scalar> nuEff;
                deviceCopy(nuEff, dnut_);
                deviceAxpy(1.0, nuConst_, nuEff);
                deviceBCValue(dbExtrap_, nuEff, nuEffB);
            }
        }
        else if (ctl_.turbulent)
        {
            if (nutBndAll_.size() != nuBndConst_.size())
                throw std::logic_error(std::string("functionObjects ") + who + ": the boundary nut has not been made (no step has run)");
            deviceAxpy(1.0, nutBndAll_, nuEffB);
        }
        DeviceForceFields fl;
        fl.faceCellB = dm_.bndCell.data();
        fl.dcB = dbU_.comp[0].deltaCoeffs.data();
        fl.pB = pB.data();
        for (int k = 0; k < 3; ++k)
        {
            fl.UB[k] = UB[k].data();
            fl.U[k] = Uk_[k].data();
        }
        fl.gradU = gradU.data();
        fl.nCells = nC_;
        fl.nuEffB = nuEffB.data();
        static const bool cellGrad = std::getenv("BRAE_CONTROL_FORCES_GRAD_CELL") != nullptr;
        if (cellGrad)
        {
            static bool said = false;
            if (!said) std::printf("  *** CONTROL BRAE_CONTROL_FORCES_GRAD_CELL: forces take the cell gradient at the wall. This run is deliberately wrong. ***\n");
            said = true;
            fl.correctGrad = false;
        }
        use(fl);
    }

    std::vector<double> DeviceSimpleSolver::forcePatchSums(
        const DeviceForceFaces& faces,
        scalar rhoP,
        scalar rhoV,
        scalar pRef,
        const vector& origin)
    {
        std::vector<double> sums;
        boundaryStressFields(
            "forces",
            [&](DeviceForceFields& fl)
            {
                fl.rhoP = rhoP;
                fl.rhoV = rhoV;
                fl.pRef = pRef;
                fl.origin = origin;
                sums = deviceForcePatchSums(faces, fl);
            });
        return sums;
    }

    // CONTROL BRAE_CONTROL_WSS_NU_ONLY=1: nu alone at the wall, nut left out of nuEff (the gate's witness that the turbulent
    // viscosity reaches the values)
    std::vector<double> DeviceSimpleSolver::wallShearStress(const DeviceForceFaces& faces)
    {
        static const bool nuOnly = std::getenv("BRAE_CONTROL_WSS_NU_ONLY") != nullptr;
        std::vector<double> values;
        boundaryStressFields(
            "wallShearStress",
            [&](DeviceForceFields& fl)
            {
                if (nuOnly)
                {
                    static bool said = false;
                    if (!said)
                    {
                        std::printf("  *** CONTROL BRAE_CONTROL_WSS_NU_ONLY: wallShearStress takes nu alone at the wall. This run is deliberately wrong. ***\n");
                    }
                    said = true;
                    fl.nuEffB = nuBndConst_.data();
                }
                values = deviceWallShearStress(faces, fl);
            });
        return values;
    }

    // a held patch's first update (fvPatchField::startHeldToEvaluate): updateCoeffs sets refGrad, refValue and
    // valueFraction from the case's constants (uniformFixedGradientFvPatchField.C:131-151, uniformMixedFvPatchField.C
    // :174-216); the value stays the file's until releaseHeldStart. CONTROL BRAE_CONTROL_START_VALUE_EVALUATED=1 holds
    // nothing (the patches' startFromValue does not start)
    void DeviceSimpleSolver::holdStartUpdate(int field)
    {
        if (field > 1 || !heldStartUpdatePending_[field])
        {
            return;
        }
        heldStartUpdatePending_[field] = false;
        const std::vector<label>& idx = heldStartIdx_[field];
        auto put = [&idx](DeviceBuffer<scalar>& buf, const std::vector<scalar>& v)
        {
            std::vector<scalar> h = buf.host();
            for (std::size_t i = 0; i < idx.size(); ++i)
            {
                h[static_cast<std::size_t>(idx[i])] = v[i];
            }
            buf.copyFrom(h);
        };
        const int nComp = field == 0 ? 3 : 1;
        for (int c = 0; c < nComp; ++c)
        {
            DeviceBoundary& db = field == 0 ? dbU_.comp[c] : dbP_;
            put(db.refGrad, heldStartGrad_[field][c]);
            put(db.refValue, heldStartRef_[field][c]);
            put(db.valueFraction, heldStartFrac_[field][c]);
        }
    }

    // ...and its first evaluate, the field's correctBoundaryConditions after its solve (fvMatrix::solve) or, with no
    // momentum predictor, U's after the velocity correction: from here deviceBCValue evaluates the faces from the cells
    void DeviceSimpleSolver::releaseHeldStart(int field)
    {
        if (field > 1 || !heldStartValuePending_[field])
        {
            return;
        }
        holdStartUpdate(field);
        heldStartValuePending_[field] = false;
        const std::vector<label>& idx = heldStartIdx_[field];
        const int nComp = field == 0 ? 3 : 1;
        for (int c = 0; c < nComp; ++c)
        {
            DeviceBoundary& db = field == 0 ? dbU_.comp[c] : dbP_;
            std::vector<label> fr = db.ioFresh.host();
            for (const label j : idx)
            {
                fr[static_cast<std::size_t>(j)] = 0;
            }
            db.ioFresh.copyFrom(fr);
        }
    }

    void DeviceSimpleSolver::applyMappedStart(int field)
    {
        holdStartUpdate(field);
        if (!mappedStartPending_[field])
        {
            return;
        }
        mappedStartPending_[field] = false;
        const std::vector<label>& idx = mappedStartIdx_[field];
        auto put = [&idx](DeviceBuffer<scalar>& buf, const std::vector<scalar>& v)
        {
            if (buf.size() == 0)
            {
                return;
            }
            std::vector<scalar> h = buf.host();
            for (std::size_t i = 0; i < idx.size(); ++i)
            {
                h[static_cast<std::size_t>(idx[i])] = v[i];
            }
            buf.copyFrom(h);
        };
        if (field == 0)
        {
            for (int c = 0; c < 3; ++c)
            {
                put(dbU_.comp[c].refValue, mappedStartVal_[0][c]);
                put(UbStored_[c], mappedStartVal_[0][c]);
            }
        }
        else if (field == 1)
        {
            put(dbP_.refValue, mappedStartVal_[1][0]);
            put(pbStored_, mappedStartVal_[1][0]);
        }
        else
        {
            put(field == 2 ? dbK_.refValue : dbEps_.refValue, mappedStartVal_[field][0]);
        }
    }

    // fixedMean: the face values ARE the adjacent cell values, shifted (or scaled) so their area-weighted mean hits the
    // prescribed one (fixedMeanFvPatchField.C:99-126). That is a patch-wide reduction, so the small per-boundary-face
    // gather comes back to the host and the sum is done there -- the whole cell field never moves.
    void DeviceSimpleSolver::updateFixedMean()
    {
        DeviceBuffer<scalar> pin;
        deviceGatherPatchInternal(dbP_, dp_, pin);
        const std::vector<scalar> psi = pin.host();
        const std::vector<scalar> aSf = dbP_.magSf.host();
        std::vector<scalar> rv = dbP_.refValue.host();
        for (const auto& e : fixedMean_)
        {
            if (e.start < 0 || e.start + e.count > (label)psi.size())
            {
                continue;
            }
            applyFixedMean(e.meanValue, aSf.data() + e.start, psi.data() + e.start, e.count, rv.data() + e.start);
        }
        dbP_.refValue.copyFrom(rv);
    }

    // surfaceNormalFixedValue's updateCoeffs: tvalues = refValue*nf, then tvalues *= ramp(t) (.C:155-166), on the
    // patch's faces of U's three refValue arrays. CONTROL BRAE_CONTROL_NORMAL_RAMP_FROZEN=1: held at the start time's
    // value, which is what the patch would be if nothing maintained it.
    void DeviceSimpleSolver::updateNormalRamps()
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_NORMAL_RAMP_FROZEN") != nullptr;
        if (frozen)
        {
            return;
        }
        std::vector<scalar> rx = dbU_.comp[0].refValue.host();
        std::vector<scalar> ry = dbU_.comp[1].refValue.host();
        std::vector<scalar> rz = dbU_.comp[2].refValue.host();
        for (const NormalRamp& e : normalRamps_)
        {
            const scalar r = e.f.value(time_);
            for (label i = 0; i < e.count; ++i)
            {
                const label f = e.start + i;
                if (f < 0 || f >= static_cast<label>(rx.size()) || i >= static_cast<label>(e.base.size()))
                {
                    continue;
                }
                const vector v = e.base[i] * r;
                rx[f] = v.x;
                ry[f] = v.y;
                rz[f] = v.z;
            }
        }
        dbU_.comp[0].refValue.copyFrom(rx);
        dbU_.comp[1].refValue.copyFrom(ry);
        dbU_.comp[2].refValue.copyFrom(rz);
    }

    namespace
    {
    // totalPressureFvPatchScalarField.C:175-197, the high-speed branch, face by face: psi_b = 1/(R T_b) (perfectGas.H), and
    // each field product rounded alone as OpenFOAM's field operations round them (no contraction into an FMA)
    __global__ void totalPressurePsiSimpleK(
        int n,
        const label* __restrict__ faces,
        const scalar* __restrict__ gamma,
        scalar R,
        const scalar* __restrict__ TBnd,
        const scalar* __restrict__ p0,
        const scalar* __restrict__ phi,
        const scalar* __restrict__ ux,
        const scalar* __restrict__ uy,
        const scalar* __restrict__ uz,
        scalar* __restrict__ ref)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n)
        {
            return;
        }
        const label k = faces[i];
        const scalar psi = scalar(1) / __dmul_rn(R, TBnd[k]);
        const scalar ng = (phi[k] < 0) ? scalar(1) : scalar(0);   // Foam::neg
        const scalar m = __dadd_rn(__dadd_rn(__dmul_rn(ux[k], ux[k]), __dmul_rn(uy[k], uy[k])), __dmul_rn(uz[k], uz[k]));
        const scalar g = gamma[i];
        if (g > 1)
        {
            const scalar gM1ByG = (g - 1) / g;
            const scalar head = __dmul_rn(__dmul_rn(__dmul_rn(__dmul_rn(scalar(0.5), psi), gM1ByG), ng), m);
            ref[k] = p0[k] / pow(scalar(1.0) + head, scalar(1.0) / gM1ByG);
        }
        else
        {
            const scalar head = __dmul_rn(__dmul_rn(__dmul_rn(scalar(0.5), psi), ng), m);
            ref[k] = p0[k] / (scalar(1.0) + head);
        }
    }
    } // namespace

    namespace
    {
    // u[k] += r[i] on a list of boundary faces, a component at a time
    __global__ void addAtFacesK(
        int n,
        const label* __restrict__ faces,
        const scalar* __restrict__ rx,
        const scalar* __restrict__ ry,
        const scalar* __restrict__ rz,
        scalar* __restrict__ ux,
        scalar* __restrict__ uy,
        scalar* __restrict__ uz)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n)
        {
            return;
        }
        const label k = faces[i];
        ux[k] = ux[k] + rx[i];
        uy[k] = uy[k] + ry[i];
        uz[k] = uz[k] + rz[i];
    }
    } // namespace

    void DeviceSimpleSolver::setTotalPressurePsi(const std::vector<TotalPressurePsi>& v)
    {
        if (v.empty())
        {
            return;
        }
        // the branch is taken where p is a pressure (:163); rhoSimpleFoam's is, and its psi is the perfect gas's
        if (!compressible_ || tc_.model != ThermoModel::perfectGas)
        {
            throw std::runtime_error("brae: totalPressure's psi branch is carried on a perfect-gas rhoSimpleFoam p only "
                                     "(psi = 1/(R T), perfectGas.H).");
        }
        std::vector<label> faces;
        std::vector<scalar> gamma;
        for (const TotalPressurePsi& e : v)
        {
            for (label i = 0; i < e.count; ++i)
            {
                faces.push_back(e.start + i);
                gamma.push_back(e.gamma);
            }
        }
        tpPsiFaces_.copyFrom(faces);
        tpPsiGamma_.copyFrom(gamma);
    }

    void DeviceSimpleSolver::updatePressureFamilyState()
    {
        // CONTROL BRAE_CONTROL_PRESSURE_FAMILY_STATE_FROZEN=1: the values the patches start from, held
        static const bool frozen = std::getenv("BRAE_CONTROL_PRESSURE_FAMILY_STATE_FROZEN") != nullptr;
        if ((syringeP_.empty() && plenumP_.empty()) || frozen)
        {
            return;
        }
        // what each face holds (*this), phi on the patch as it stands, and U's patch values (plenumPressure's
        // lookupPatchField(U)), as the last evaluate left them
        std::vector<scalar> rv = dbP_.refValue.host();
        const std::vector<scalar> phi = phiBnd_.host();
        std::vector<scalar> ub[3];
        if (!plenumP_.empty())
        {
            for (int c = 0; c < 3; ++c)
            {
                DeviceBuffer<scalar> b;
                deviceBCValue(dbU_.comp[c], Uk_[c], b);
                ub[c] = b.host();
            }
        }
        for (SyringeP& e : syringeP_)
        {
            // syringePressureFvPatchScalarField.C:201-219: sum((*this*psi)*phi) of a volumetric flux, sum(phi) of a mass one
            scalar fluxTerm = 0;
            for (label i = 0; i < e.count; ++i)
            {
                const std::size_t f = static_cast<std::size_t>(e.start + i);
                fluxTerm += compressible_ ? phi[f] : (rv[f]*e.st.psi)*phi[f];
            }
            const scalar ps = e.st.update(pfTimeIndex_, time_, pfDeltaT_, fluxTerm);
            for (label i = 0; i < e.count; ++i)
            {
                rv[static_cast<std::size_t>(e.start + i)] = ps;
            }
        }
        for (PlenumP& e : plenumP_)
        {
            // plenumPressureFvPatchScalarField.C:212-243: -gSum(rho*phi) of a volumetric flux, -gSum(phi) of a mass one, and
            // OpenFOAM's FatalError on a volumetric flux without `rho` and on a mass flux with it
            if (compressible_ == e.st.hasRho)
            {
                throw std::runtime_error("brae: plenumPressure patch '" + e.name + "': " + (compressible_
                    ? std::string("The density must be not specified when using a mass flux.")
                    : std::string("The density must be specified when using a volumetric flux."))
                    + " (plenumPressureFvPatchScalarField.C:213-243)");
            }
            // CONTROL BRAE_CONTROL_PLENUM_RHO_ONE=1: the volumetric flux weighted by 1, not by `rho` (unit VTP)
            static const bool rhoOne = std::getenv("BRAE_CONTROL_PLENUM_RHO_ONE") != nullptr;
            const scalar rho = rhoOne ? scalar(1) : e.st.rho;
            scalar sum = 0;
            for (label i = 0; i < e.count; ++i)
            {
                const std::size_t f = static_cast<std::size_t>(e.start + i);
                sum += compressible_ ? phi[f] : rho*phi[f];
            }
            const scalar plenumPressure = e.st.advance(pfTimeIndex_, pfDeltaT_, -sum);
            for (label i = 0; i < e.count; ++i)
            {
                const std::size_t f = static_cast<std::size_t>(e.start + i);
                rv[f] = e.st.faceValue(plenumPressure, vector{ub[0][f], ub[1][f], ub[2][f]}, rv[f], phi[f]);
            }
        }
        dbP_.refValue.copyFrom(rv);
    }

    std::map<std::string, std::string> DeviceSimpleSolver::pressureFamilyStateEntries() const
    {
        std::map<std::string, std::string> out;
        for (const SyringeP& e : syringeP_)
        {
            std::ostringstream os;
            os << std::setprecision(17);
            os << "        ams             " << e.st.ams << ";\n";
            out[e.name] = os.str();
        }
        for (const PlenumP& e : plenumP_)
        {
            std::ostringstream os;
            os << std::setprecision(17);
            os << "        plenumDensity   " << e.st.plenumDensity << ";\n";
            os << "        plenumTemperature " << e.st.plenumTemperature << ";\n";
            out[e.name] = os.str();
        }
        return out;
    }

    void DeviceSimpleSolver::updateHydrostaticP()
    {
        if (uhFacesP_.empty())
        {
            return;
        }
        std::vector<scalar> rv = dbP_.refValue.host();
        for (std::size_t i = 0; i < uhFacesP_.size(); ++i)
        {
            rv[static_cast<std::size_t>(uhFacesP_[i])] = uhValueP_[i];
        }
        dbP_.refValue.copyFrom(rv);
    }

    // uniformFixedValue's updateCoeffs on a p table, operator==(refValueFunc_->value(t)) at timeOutputValue()
    // (uniformFixedValueFvPatchField.C:171-182). CONTROL BRAE_CONTROL_P_TABLE_FROZEN=1: the start value throughout
    void DeviceSimpleSolver::updatePTables()
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_P_TABLE_FROZEN") != nullptr;
        if (pTables_.empty() || frozen)
        {
            return;
        }
        std::vector<scalar> rv = dbP_.refValue.host();
        for (const PTable& e : pTables_)
        {
            if (e.start < 0 || e.start + e.count > static_cast<label>(rv.size()))
            {
                throw std::runtime_error("brae: a `table` uniformValue on p: its faces fall outside the device boundary arrays.");
            }
            const scalar v = e.fn.value(time_);
            for (label i = e.start; i < e.start + e.count; ++i)
            {
                rv[static_cast<std::size_t>(i)] = v;
            }
        }
        dbP_.refValue.copyFrom(rv);
    }

    void DeviceSimpleSolver::updateTotalPressure()
    {
        // p0(t) BEFORE p_b, as uniformTotalPressure's updateCoeffs samples it (uniformTotalPressureFvPatchScalarField.C:151)
        if (!tvP0_.empty())
        {
            std::vector<scalar> p0h = dbP_.p0.host();
            for (const auto& e : tvP0_)
            {
                const scalar v = e.f.value(time_);
                for (label i = 0; i < e.count; ++i)
                {
                    const label f = e.start + i;
                    if (f >= 0 && f < (label)p0h.size()) p0h[f] = v;
                }
            }
            dbP_.p0.copyFrom(p0h);
        }
        // fanPressure: the fan's operating point depends on the flow it is currently passing, so p0
        // has to be re-derived from THIS step's boundary flux before the total-pressure update runs.
        // OF does the same inside fanPressureFvPatchScalarField::updateCoeffs, which then defers to
        // totalPressure with the shifted p0.
        // CONTROL BRAE_CONTROL_FAN_PRESSURE_UNSHIFTED=1: p0 never shifted, totalPressure at the file's p0
        static const bool fanUnshifted = std::getenv("BRAE_CONTROL_FAN_PRESSURE_UNSHIFTED") != nullptr;
        // On a mass flux the volumetric rate is gSum(phip/rhop) (fanPressureFvPatchScalarField.C:170-174), rhop the patch's
        // `rho` -- totalPressure's rhoName_, the rho its dynamic head below reads (tpRho). CONTROL
        // BRAE_CONTROL_FAN_PRESSURE_MASS_FLUX=1: the mass flux summed as if it were the volumetric rate
        static const bool fanMassFlux = std::getenv("BRAE_CONTROL_FAN_PRESSURE_MASS_FLUX") != nullptr;
        if (!fanP0_.empty() && !fanUnshifted)
        {
            const std::vector<scalar> phih = phiBnd_.host();
            std::vector<scalar> rhoh;
            if (compressible_ && !fanMassFlux)
            {
                static const bool rhoThermoBnd = std::getenv("BRAE_CONTROL_RHO_THERMO_BOUNDARY") != nullptr;
                const bool registered = ofUpdatePoints_ && !rhoThermoBnd && rhoBndP_.size() == rhoBnd_.size();
                rhoh = registered ? rhoBndP_.host() : rhoBnd_.host();
            }
            std::vector<scalar> p0h = dbP_.p0.host();
            for (const auto& e : fanP0_)
            {
                scalar sum = 0;
                for (label i = 0; i < e.count; ++i)
                {
                    const label f = e.start + i;
                    if (f >= 0 && f < (label)phih.size())
                    {
                        sum += rhoh.empty() ? phih[f] : phih[f]/rhoh[f];
                    }
                }
                // fanPressureFvPatchScalarField.C:184-218: nonDimensional scales the rate before the curve and the
                // rise after it, rpm and dm at the step's time (FanNonDimensional)
                scalar volFlowRate = e.dir * sum;
                scalar rpm = 0;
                scalar meanDiam = 0;
                const bool scaled = e.nonDimensional && !FanNonDimensional::unscaled();
                if (scaled)
                {
                    rpm = e.nd.rpm.value(time_);
                    meanDiam = e.nd.dm.value(time_);
                    volFlowRate = 120.0*volFlowRate/FanNonDimensional::stabilised(rpm, meanDiam);
                }
                scalar pdFan = e.dp(std::max(volFlowRate, scalar(0)));
                if (scaled)
                {
                    pdFan = FanNonDimensional::rise(pdFan, rpm, meanDiam);
                }
                const scalar v = e.p0 - e.dir * pdFan;
                for (label i = 0; i < e.count; ++i)
                {
                    const label f = e.start + i;
                    if (f >= 0 && f < (label)p0h.size()) p0h[f] = v;
                }
            }
            dbP_.p0.copyFrom(p0h);
        }
        DeviceBuffer<scalar> ubx, uby, ubz;
        deviceBCValue(dbU_.comp[0], Uk_[0], ubx);
        deviceBCValue(dbU_.comp[1], Uk_[1], uby);
        deviceBCValue(dbU_.comp[2], Uk_[2], ubz);
        // rotatingTotalPressure: Up = U_b + om ^ (Cf - axisHat*(axisHat & Cf)), om = omega(t), on its faces
        // (rotatingTotalPressureFvPatchScalarField.C:108-119). CONTROL BRAE_CONTROL_ROTATING_TOTAL_PRESSURE_NO_ROTATION=1:
        // U_b alone, totalPressure's
        static const bool noRotation = std::getenv("BRAE_CONTROL_ROTATING_TOTAL_PRESSURE_NO_ROTATION") != nullptr;
        if (!rotTotalP_.empty() && !noRotation)
        {
            std::vector<label> faces;
            std::vector<scalar> rx;
            std::vector<scalar> ry;
            std::vector<scalar> rz;
            for (const RotatingTotalP& e : rotTotalP_)
            {
                const std::vector<vector> rot = RotatingTotalPressurePatchField::rotationVelocity(
                    e.Cf,
                    static_cast<label>(e.Cf.size()),
                    e.omega.value(time_));
                for (std::size_t i = 0; i < rot.size(); ++i)
                {
                    faces.push_back(e.start + static_cast<label>(i));
                    rx.push_back(rot[i].x);
                    ry.push_back(rot[i].y);
                    rz.push_back(rot[i].z);
                }
            }
            DeviceBuffer<label> fd;
            DeviceBuffer<scalar> rxd;
            DeviceBuffer<scalar> ryd;
            DeviceBuffer<scalar> rzd;
            fd.copyFrom(faces);
            rxd.copyFrom(rx);
            ryd.copyFrom(ry);
            rzd.copyFrom(rz);
            const int n = static_cast<int>(faces.size());
            addAtFacesK<<<nBlocks(n), TPB>>>(
                n,
                fd.data(),
                rxd.data(),
                ryd.data(),
                rzd.data(),
                ubx.data(),
                uby.data(),
                ubz.data());
            cudaCheck(cudaGetLastError(), "rotatingTotalPressure");
        }
        // p in Pa: the rho-weighted dynamic head, rho the patch's `rho` entry (totalPressureFvPatchScalarField.C, rhoName_
        // "rho"), the solver's registered and relaxed rho (rhoBndP_). On the momentum assembly's points (and under
        // BRAE_CONTROL_RHO_THERMO_BOUNDARY=1) thermo's boundary rho, as before.
        static const bool rhoThermoBoundary = std::getenv("BRAE_CONTROL_RHO_THERMO_BOUNDARY") != nullptr;
        const DeviceBuffer<scalar>* tpRho = nullptr;
        if (compressible_)
        {
            tpRho = (ofUpdatePoints_ && !rhoThermoBoundary && rhoBndP_.size() == rhoBnd_.size()) ? &rhoBndP_ : &rhoBnd_;
        }
        deviceUpdateTotalPressure(dbP_, phiBnd_, ubx, uby, ubz, tpRho);
        // ...and a psi-named patch's high-speed branch in place of that low-speed value (setTotalPressurePsi). Before it the
        // factory refused psi on every driver: bc rows rhoSimpleFoam/totalPressure_psi and uniformTotalPressure_psi
        // (Arrhenius 6724051). CONTROL BRAE_CONTROL_TOTAL_PRESSURE_PSI_LOW_SPEED=1: the low-speed value kept
        static const bool psiLowSpeed = std::getenv("BRAE_CONTROL_TOTAL_PRESSURE_PSI_LOW_SPEED") != nullptr;
        if (tpPsiFaces_.size() && !psiLowSpeed)
        {
            const int n = static_cast<int>(tpPsiFaces_.size());
            totalPressurePsiSimpleK<<<nBlocks(n), TPB>>>(
                n,
                tpPsiFaces_.data(),
                tpPsiGamma_.data(),
                tc_.R,
                TBnd_.data(),
                dbP_.p0.data(),
                phiBnd_.data(),
                ubx.data(),
                uby.data(),
                ubz.data(),
                dbP_.refValue.data());
            cudaCheck(cudaGetLastError(), "totalPressure (psi)");
        }
    }

    void DeviceSimpleSolver::solveMomentumPredictor(DeviceSimpleResidual& res)
    {
        // Which components this step ACTUALLY SOLVED, so the driver prints OpenFOAM's lines and no
        // others and takes its residualControl max over the same set OpenFOAM's cmptMax sees. Set where
        // the solve happens rather than copied from solutionD here, so that the log is a witness of the
        // solve and not a second opinion about it: a report mask fed from the same flag as the skip
        // cannot tell a skipped solve from an unreported one, which is precisely what this gate's
        // fail-proof has to be able to see. It also matches OpenFOAM when the momentum predictor is off
        // -- solve() is never called, so there are no `Solving for U` lines at all.
        for (int kk = 0; kk < 3; ++kk) res.solvedU[kk] = 0;
        // outletMachNumberPressure's old levels from the second iteration of the process on: p and U as the last iteration
        // left them, which UEqn's matrix (U) and constrainPressure (p) store before anything changes either (updateOutletMachP)
        updateOutletMachP(0);
        // the opening baffles' update, which that same updateCoeffs makes and which moves the areas every term below
        // reads (updateActiveBaffles)
        updateActiveBaffles();
        // a mapped U patch's first update: UEqn's first fvm term constructs an fvMatrix, whose constructor runs U's
        // updateCoeffs before anything here reads U's patch values (timeVaryingMappedFixedValue: the file's value until here)
        applyMappedStart(0);
        // ...and swirlFanVelocity's: calcFanJump from p's patch values as they stand -- the last corrector's evaluate, or
        // the start's -- at this time (swirlFanVelocityFvPatchField.C:242-250)
        updateSwirlJump(time_, false);
        // The flux this outer iteration INHERITS. OF's dumpPEqn writes the same quantity at the top of
        // pEqn.H, and the momentum predictor does not touch phi, so the two are directly comparable.
        if (stageDumpActive() && stageDumpFirstOnly("phiIn")) stageDump("stage_phiIn", phiInt_);
        if (stageDumpActive() && stageDumpFirstOnly("phiInB")) stageDump("stage_phiInB", phiBnd_);
        const DeviceMesh& dm = dm_;
        const scalar tol = ctl_.uTol();
        // Transient fvm::ddt(U): the ONE term steady SIMPLE lacks. steadyState (SIMPLE) -> ddtc.active==false -> the two
        // deviceFvmDdt* calls below are exact no-ops (this method stays byte-for-byte SIMPLE). pimpleStep() sets the
        // scheme + rotates the old-time fields, so the transient (PIMPLE) path folds ddt into the SAME predictor.
        const DdtCoeffs ddtc = ddtCoeffs(ddtScheme_, deltaT_, deltaT0_, ocCoeff_, cnWarm_);
        // nonOrthLimitP (the pressure non-orth limiter) is declared in step() -- it is read only by the pressure phase.
        const scalar nonOrthRelaxU = std::getenv("BRAE_NONORTH_RELAX_U") ? std::atof(std::getenv("BRAE_NONORTH_RELAX_U")) : 1.0;

        // validate() is behind us -- but rhoSimpleStep makes validate()'s boundary nut at its first assembly, below, from
        // these values, and releases them there (holdRhoNutBnd)
        const bool rhoHoldNut = holdRhoNutBnd();
        if (!rhoHoldNut)
        {
            for (int k = 0; k < 3; ++k)
            {
                UbRead_[k] = DeviceBuffer<scalar>();
                UbReadSn_[k] = DeviceBuffer<scalar>();
            }
        }
        // inletOutlet BCs: resolve each IO face to fixedValue|zeroGradient from the PREVIOUS step's boundary flux
        // (OF updateCoeffs uses the prior corrector's phi). No-op when a boundary has no inletOutlet faces.
        deviceUpdateInletOutlet(dbU_, phiBnd_);
        // p's inletOutlet: pimpleStep and step() switch it at every pressure assembly instead, where OpenFOAM does (see
        // the pressure corrector), rhoSimpleStep too; the legacy points keep this one
        static const bool pIOAtMomentum = std::getenv("BRAE_CONTROL_P_IO_AT_MOMENTUM") != nullptr;
        if (!ofUpdatePoints_ || pIOAtMomentum)
        {
            deviceUpdateInletOutlet(dbP_, phiBnd_);
        }
        // flowRateInletVelocity, at OpenFOAM's own point for it -- see updateFlowRateInlets.
        updateFlowRateInlets();
        // The ENERGY boundary too. dbHe_ inherits T's BC types, so an `inletOutlet` T outlet -- which
        // every stock rhoSimpleFoam tutorial has -- arrives here masked as inletOutlet and MUST be
        // resolved per iteration like the others. It was omitted: the mask was set at build time and
        // never consulted, so the outlet enthalpy stayed clamped at fixedValue(inletValue) with full
        // convection AND laplacian coupling, where OF switches to zeroGradient on outflow. It propagated
        // straight into rhoBnd_ (built from dbHe_), hence the outlet density, the outlet mass flux and
        // the pressure field.
        if (compressible_ && dbHe_.n) deviceUpdateInletOutlet(dbHe_, phiBnd_);
        // NOTE: the turbulent-inlet refresh does NOT belong here. It moved into correctTurbulence(),
        // which is where OF updates it -- see the comment there.
        // pimpleStep switches kEpsilon's, the kOmegaSST family's and the SpalartAllmaras family's k and epsilon|omega
        // (nuTilda) at the turbulence correction
        // instead (correctTurbulence)
        static const bool turbSwitchAtMomentum = std::getenv("BRAE_CONTROL_TURB_SWITCH_AT_MOMENTUM") != nullptr;
        if (ctl_.turbulent && !ctl_.les)   // pure LES has no k/epsilon/omega boundaries (algebraic nut)
        {
            if (!ofUpdatePoints_ || turbSwitchAtMomentum || !switchesAtTurbulenceCorrection(ctl_))
            {
                deviceUpdateInletOutlet(dbK_, phiBnd_);
                deviceUpdateInletOutlet(dbEps_, phiBnd_);
            }
            if (ctl_.lm)
            {
                deviceUpdateInletOutlet(dbReThetat_, phiBnd_);
                deviceUpdateInletOutlet(dbGammaInt_, phiBnd_);
            }
        }
        // simple.loop()'s storePrevIterFields: p's prevIter, boundary included (pimpleControl.C:243, 259: once an outer
        // iteration, before the momentum predictor)
        deviceCopy(pPrevIter_, dp_);
        if (freestreamStored()) deviceCopy(pbPrev_, pbStored_);
        if (hasTotalP_) deviceCopy(tpPrev_, dbP_.refValue);
        if (!fixedMean_.empty()) deviceCopy(fmPrev_, dbP_.refValue);
        if (!relaxFacesP_.empty()) deviceCopy(uhPrev_, dbP_.refValue);
        if (!pTables_.empty()) deviceCopy(ptPrev_, dbP_.refValue);
        // ...and a fixedFluxPressure face's: p_c + gradient/deltaCoeffs, the last evaluate's
        if (dbP_.nSnGradFaces > 0) deviceBCValue(dbP_, dp_, ffpPrev_);
        // mixed freestreamVelocity: updateCoeffs inside the momentum fvMatrix constructor rebuilds its
        // valueFraction from the STORED patch velocity (UbStored_, what the last evaluate left). Its pressure
        // partner moves at the pressure assembly instead (correctPressureVelocity). The control re-derives
        // Up from the cells and moves both here, once an iteration, as this driver did before: on the boxy5
        // UAV that left iteration 1's Ux at 0.534657 against OpenFOAM's 0.553727.
        if (hasMixed_)
        {
            if (freestreamStored())
                deviceUpdateMixedFreestream(dbU_, dbP_, phiBnd_, Uk_[0], Uk_[1], Uk_[2],
                                            compressible_ ? &rhoBnd_ : nullptr, /*which=*/1,
                                            &UbStored_[0], &UbStored_[1], &UbStored_[2]);
            else
                deviceUpdateMixedFreestream(dbU_, dbP_, phiBnd_, Uk_[0], Uk_[1], Uk_[2],
                                            compressible_ ? &rhoBnd_ : nullptr);   // phiBnd_ is a MASS flux
        }
        // turbulentDigitalFilterInlet: updateCoeffs inside this assembly's fvMatrix constructor draws the step's value, once a
        // time index; fvc::grad(U) and the flux the correctors build read it from here on
        if (!dfm_.empty() || !dfsem_.empty() || !turbInlet_.empty())
        {
            updateDfmInlets();
        }
        // mapped: its updateCoeffs inside this assembly's fvMatrix constructor samples the U the iteration starts from
        if (!mapped_.empty())
        {
            updateMappedInlets();
        }
        // ...and the rest of the family (unit MAP2), in the same constructor: the mixed pair's coefficients, the internal-value
        // kinds' values and their cells, which this assembly then reads, mappedVelocityFlux's values and its flux, which the
        // convection term reads (the constructor runs before any term reads phi's patch: fvOptions(U) builds an fvMatrix too)
        updateMapped2U(/*atAssembly=*/true);
        // U.oldTime() exists from here to the end of the time step (updateMapped2U wrote it where it is created)
        UOldCreationPending_ = false;
        // the rest of the mapped family on U, in the same constructor: mappedFlowRate from the flux the last corrector left,
        // outletMappedUniformInlet from it and the outlets' values (the first update of the time index), the
        // timeVaryingMappedFixedValue table at the iteration's time
        updateMappedFlowRateU();
        updateOutletMappedU();
        updateTimeVaryingMappedU();
        // advective: its updateCoeffs runs inside this assembly's fvMatrix constructor, on the flux the last corrector left and
        // this step's old-time patch values (advectiveFvPatchField.C:171-319). The assembly's fvc::grad(U) then reads the
        // stored values on its faces (they are in the mixed mask), not the new blend
        if (hasAdvective_)
        {
            updateAdvective();
        }
        if (hasPiov_)  deviceUpdatePressureInletOutletVelocity(dbU_, phiBnd_, Uk_[0], Uk_[1], Uk_[2], /*directionMixed=*/true);
        updatePermeableU();   // its updateCoeffs inside this assembly's fvMatrix constructor (fvMatrix.C:396)
        updatePressureFluxU();   // the same, for the pressure-driven velocity inlets
        updateSwirlFlowRateMassU();   // ...and a swirlFlowRateInletVelocity under a mass flux
        updateScaledProfileU();   // ...and for the flow-rate outlets, from the cells as the iteration starts
        updateFixedMeanU();   // ...and fixedMean / fixedMeanOutletInlet on U, the same
        updatePIDControlU();   // ...and pressurePIDControlInletVelocity, on the p this assembly reads
        updateMaxwellSlipU();   // ...and maxwellSlipU's valueFraction, before the symmetry update blends it
        // ...and supersonicFreestream's refValue and valueFraction, on p's patch values as the last iteration left them
        if (!supersonicU_.empty())
        {
            DeviceBuffer<scalar> pbNow;
            deviceBCValue(dbP_, dp_, pbNow);
            if (freestreamStored())
            {
                deviceStoredFreestreamValues(dbP_, pbStored_, pbNow);
            }
            updateSupersonicFreestreamU(pbNow);
        }
        if (hasSym_)   deviceUpdateSymmetry(dbU_, Uk_[0], Uk_[1], Uk_[2]);
        if (hasWedge_) deviceUpdateWedge(dbU_, Uk_[0], Uk_[1], Uk_[2]);   // axisymmetric: the rotated cell velocity
        // totalPressure p, on rhoSimpleStep: here, from U's patch values as the start of the iteration left them.
        // pimpleStep and step() move it to the pressure assembly (ofUpdatePoints_), where OpenFOAM's pEqn.H constructs
        // fvm::laplacian(rAtU, p) and the patch's updateCoeffs reads U_b and phi.
        static const bool totalPAtMomentumCtl = std::getenv("BRAE_CONTROL_TOTAL_PRESSURE_AT_MOMENTUM") != nullptr;
        if (hasTotalP_ && (!ofUpdatePoints_ || totalPAtMomentumCtl)) updateTotalPressure();
        // fixedMean p: pimpleStep and step() move it to the pressure assembly (ofUpdatePoints_), as totalPressure above
        static const bool fixedMeanAtMomentumCtl = std::getenv("BRAE_CONTROL_FIXED_MEAN_AT_MOMENTUM") != nullptr;
        if (!fixedMean_.empty() && (!ofUpdatePoints_ || fixedMeanAtMomentumCtl))
        {
            updateFixedMean();
        }
        // a p table, on the same points
        if (!pTables_.empty() && !ofUpdatePoints_)
        {
            updatePTables();
        }
        // surfaceNormalFixedValue's ramp(t), in U's fvMatrix constructor, as the coded BCs below
        if (!normalRamps_.empty())
        {
            updateNormalRamps();
        }
        // NVRTC device-coded BCs (codedFixedValue, codedMixed): run each compiled snippet over its patch faces at this
        // updateCoeffs point, from the stored state (device_coded_bc.cu), with the iteration's time and time step (the
        // driver's setTime and setPressureFamilyClock: OpenFOAM's runTime++ precedes the assembly, so the snippet's
        // this->db().time() is the new time). codedMixed writes refValue, refGrad and valueFraction, which the device
        // mixed blend and coefficients read (device_boundary_assembly.cu, type 5). Where the path takes OpenFOAM's update
        // points, p's are set at the pressure assembly (codedPAtPressure) and k's and epsilon's or omega's in the turbulence
        // correction (codedTurbulenceAtClosure); elsewhere here, persisting into the turbulence phase of this corrector.
        for (SolverCodedBC& cbc : codedBCs_)
        {
            if (cbc.target == 0)         // U (vector): the coded patch's updateCoeffs, in U's fvMatrix constructor
            {
                codedUpdate(cbc);
            }
            else                         // scalar: p (1), k/nuTilda (2), second omega|epsilon (3)
            {
                if (cbc.target == 1 && codedPAtPressure())
                {
                    continue;
                }
                if (cbc.target != 1 && codedTurbulenceAtClosure())
                {
                    continue;
                }
                launchCodedScalar(cbc);
            }
        }
        // ...and the expression conditions (exprFixedValue, exprMixed), by the same rule
        if (!exprBCs_.empty())
        {
            const unsigned pMask = codedPAtPressure() ? 0u : (1u << 1);
            const unsigned turbMask = codedTurbulenceAtClosure() ? 0u : ((1u << 2) | (1u << 3));
            evaluateExprBCs(pMask | turbMask);
        }

        DeviceBuffer<scalar> nuEff;
        if (compressible_)
            // muEff = mu + rho*nut. OF assembles the stress as rho*nuEff() (linearViscousStress.C), and for a
            // compressible model nuEff() = nut() + mu/rho, so rho*nuEff() = rho*nut + mu = mut + mu
            // (CompressibleTurbulenceModel::muEff). dnut_ stays KINEMATIC -- the SST solves for it, every wall
            // function compares it against nu, and alphat = rho*nut/Prt reads it -- so the rho belongs here.
            deviceHadamard(nuEff, th_.rho, dnut_);
        else
            deviceCopy(nuEff, dnut_);
        deviceAxpy(1.0, nuConst_, nuEff);   // + nu (incompressible) / + mu (compressible, nuConst_ = th_.mu)
        // Maxwell: the implicit laplacian coefficient is nu0 = nu + nuM (Maxwell.H:98). nut is identically
        // zero here -- it is a laminar model -- so this is the whole of the difference.
        if (ctl_.maxwell)
        {
            DeviceBuffer<scalar> ones1(std::vector<scalar>(static_cast<std::size_t>(nC_), scalar(1)));
            deviceAxpy(ctl_.maxwellNuM, ones1, nuEff);
        }
        // Stage harness: the ASSEMBLED momentum diffusivity, which is what OF's turbulence->muEff() returns.
        // Dumped here rather than at the predictor because this is where it exists; comparing nuConst_
        // (the laminar part alone) against OF's muEff is not a comparison, it is two different quantities.
        if (compressible_ && stageDumpActive() && stageDumpFirstOnly("muEff")) stageDump("stage_muEff", nuEff);
        DeviceBuffer<scalar> nuEff_f;
        deviceInterpolate(dm, nuEff, nuEff_f);
        // nuEff at boundary FACES, and the boundary nut with it (nutBndAll_, dnutBndWall_): boundaryNuEff, or the values the
        // last turbulence correction made of these same fields (refreshNutBoundary), once
        DeviceBuffer<scalar> nuEffBnd;
        // pimpleStep holds them until the next correctNut, as OpenFOAM holds nut's patch values: its momentum assembly reads
        // them (divDevSigma's nuEff) at every outer corrector, and only correctNut evaluates them again. Evaluated once more at
        // the second outer corrector, a wall function that depends on U (nutUSpaldingWallFunction) moved with the corrected U
        // and restarted its next Newton from there: the 3-D step under SpalartAllmaras with nOuterCorrectors 2 had nut on the
        // walls 2.2e-04 from OpenFOAM at step 1 (see tests/pimple_des_step_vs_openfoam.sh). nutkWallFunction depends on k
        // alone, which does not move between the two, so the kEpsilon and kOmegaSST cases could not show it. The first
        // evaluation of a run is held the same way (OpenFOAM's validate()). CONTROL BRAE_CONTROL_NUT_BOUNDARY_ONE_USE=1: used
        // once and evaluated again at the next assembly, as before.
        static const bool nutBndOneUse = std::getenv("BRAE_CONTROL_NUT_BOUNDARY_ONE_USE") != nullptr;
        const bool holdNutBnd = ofUpdatePoints_ && !compressible_ && !nutBndOneUse;
        if (rhoHoldNut && rhoNutBndHeldValid_ && rhoNutBndHeld_.size() == nuBndConst_.size())
        {
            // rhoSimpleStep: nut's patch values from the last correctNut, mu's and the registered rho's as they stand at this
            // assembly -- muEff() = mu() + rho*nut, boundaryNuEff's own sum
            deviceCopy(nuEffBnd, nuBndConst_);
            DeviceBuffer<scalar> mutB;
            deviceHadamard(mutB, turbulenceRhoBnd(), rhoNutBndHeld_);
            deviceAxpy(1.0, mutB, nuEffBnd);
            deviceCopy(nutBndAll_, rhoNutBndHeld_);
        }
        else if (nuEffBndHeldValid_)
            deviceCopy(nuEffBnd, nuEffBndHeld_);
        else
        {
            // validate()'s boundary nut and alphat thermal update, made here for rhoSimpleStep (rhoHoldNut), from the cells
            // as read: the cells the first assembly's internal-value kinds rewrote are put back around both (cellsAsRead_;
            // the thermal update reads them through alphatJayatillekeWallFunction's magUp). MEASURED on the bc_rows
            // rhoSimpleFoam channel, its inlet mappedFixedPushedInternalValue scaled to 0.9 of the inflow: alphat on the
            // inlet 6.560e-05 from OpenFOAM at iteration 20 (Arrhenius 6832568); the inlet's muEff 0.02722 against
            // OpenFOAM's 0.00478 at iteration 1 with the first write moving the cells from 22 to 20 (Arrhenius 6844615,
            // OpenFOAM's tools/dumpPEqn)
            std::vector<DeviceBuffer<scalar>> written;
            if (rhoHoldNut)
            {
                for (const CellsAsRead& r : cellsAsRead_)
                {
                    for (int k = 0; k < 3; ++k)
                    {
                        written.emplace_back();
                        deviceGatherCells(Uk_[k], r.cells, written.back());
                        deviceScatterCells(r.values[k], r.cells, Uk_[k]);
                    }
                }
            }
            boundaryNuEff(nuEff, nuEffBnd);
            if (holdNutBnd)
            {
                deviceCopy(nuEffBndHeld_, nuEffBnd);
                nuEffBndHeldValid_ = true;
            }
            if (rhoHoldNut)
            {
                // validate()'s correctNut, from U's patch values as read; the turbulence correction's replaces it
                deviceCopy(rhoNutBndHeld_, nutBndAll_);
                rhoNutBndHeldValid_ = true;
                // ...and its alphat_.correctBoundaryConditions() on the thermal conditions, which lag alphat's file value
                if (anyAlphatThermal_ && !alphatThermalValidated_)
                {
                    updateAlphatThermal();
                    alphatThermalValidated_ = true;
                }
                for (int k = 0; k < 3; ++k)
                {
                    UbRead_[k] = DeviceBuffer<scalar>();
                    UbReadSn_[k] = DeviceBuffer<scalar>();
                }
            }
            if (!written.empty())
            {
                std::size_t w = 0;
                for (const CellsAsRead& r : cellsAsRead_)
                {
                    for (int k = 0; k < 3; ++k)
                    {
                        deviceScatterCells(written[w], r.cells, Uk_[k]);
                        ++w;
                    }
                }
            }
            cellsAsRead_.clear();
        }
        if (!holdNutBnd)
        {
            nuEffBndHeldValid_ = false;
        }
        // fixedShearStress's updateCoeffs in U's fvMatrix constructor, before divDevReff's fvc::grad(U) reads the value it
        // sets: nuEff(patchi) from nut's patch values as they now stand (fixedShearStressFvPatchVectorField.C:99-126)
        updateFixedShearStressU();
        // BRAE_POOL_STATS: the momentum phase in four parts, for the census's per-part peaks
        detail::devicePool().phase("mom:stress");
        // explicit divDevReff stress (uses the incoming U; coupled across the 3 components)
        DeviceBuffer<scalar> ddrX, ddrY, ddrZ;
        // ...with the case's NAMED grad(U) scheme, not a bare Gauss one: OF's divDevReff calls
        // fvc::grad(U) and gets whatever gradSchemes says. See the note on the parameter.
        // MAXWELL splits the coefficient in two. OF's Maxwell::divDevRhoReff is
        //     div(nuM*grad(U)) + div(sigma) - div(nu*dev2(T(grad(U)))) - laplacian(nu + nuM, U)
        // so the dev2 transpose term carries the MOLECULAR nu while the implicit laplacian carries
        // nu0 = nu + nuM. Every other model has one nuEff for both, which is why this is the one place
        // the two are told apart.
        const DeviceBuffer<scalar>& ddrNuCell = ctl_.maxwell ? nuConst_ : nuEff;
        DeviceBuffer<scalar> ddrNuBnd;
        if (ctl_.maxwell) deviceBCValue(dbExtrap_, nuConst_, ddrNuBnd);
        // fvc::grad(U) at this assembly reads U's patch values as the last evaluate left them. Re-deriving
        // them is the same number everywhere but on the freestream faces, whose valueFraction the assembly
        // has just rebuilt (above), so those faces take their stored value (gradUBnd).
        // ...and so are the inletOutlet faces, whose valueFraction the assembly switched at the top of this function: they
        // take the value the last evaluate left (UbIo_). MEASURED on incompressible/pimpleFoam/LES/vortexShed laminar,
        // nOuterCorrectors 1, its outlet `inletOutlet` with value (0 0 0) over cells at 0.025: U 3.7e-03 from OpenFOAM's
        // after one step, 1.2e-12 with that value set to the cells' or the patch zeroGradient (Arrhenius 5899218, 5899286).
        // ...and so are the maxwellSlipU faces, whose valueFraction this assembly has just recomputed from rho_b, which
        // pEqn.H's tail moved since the last evaluate; at the first iteration they hold the read value (setMaxwellSlip).
        // CONTROL BRAE_CONTROL_MAXWELL_SLIP_GRAD_FRESH=1: the blend under the new valueFraction
        static const bool maxwellGradFresh = std::getenv("BRAE_CONTROL_MAXWELL_SLIP_GRAD_FRESH") != nullptr;
        const bool maxwellStored = !maxwell_.empty() && !maxwellGradFresh;
        DeviceBuffer<scalar> gradUBnd[3];
        const DeviceBuffer<scalar>* gradUBndP[3] = {nullptr, nullptr, nullptr};
        const bool gradUStored = freestreamStored() || ioStoredU() || maxwellStored;
        if (gradUStored)
        {
            for (int k = 0; k < 3; ++k)
            {
                deviceBCValue(dbU_.comp[k], Uk_[k], gradUBnd[k]);
                gradUBndP[k] = &gradUBnd[k];
            }
            if (maxwellStored)
            {
                const DeviceBuffer<scalar>* stored[3] = {&UbMaxwell_[0], &UbMaxwell_[1], &UbMaxwell_[2]};
                deviceStoredMaskedValues(maxwellMask_, stored, gradUBnd);
            }
            if (freestreamStored())
            {
                const DeviceBuffer<scalar>* stored[3] = {&UbStored_[0], &UbStored_[1], &UbStored_[2]};
                deviceStoredFreestreamValues(dbU_, stored, gradUBnd);
            }
            if (ioStoredU())
            {
                const DeviceBuffer<scalar>* io[3] = {&UbIo_[0], &UbIo_[1], &UbIo_[2]};
                deviceStoredInletOutletValues(dbU_, io, gradUBnd);
            }
        }
        deviceDivDevReff(dm, dbU_, Uk_[0], Uk_[1], Uk_[2], ddrNuCell, ctl_.maxwell ? ddrNuBnd : nuEffBnd,
                         ddrX, ddrY, ddrZ,
                         hasCyclic_ ? &cyc_ : nullptr, hasAMI_ ? &ami_ : nullptr, nullptr,
                         // null without a freestream patch: this driver evaluates U's boundary before the
                         // assembly, so re-deriving it here is the same number. See the header (item 30).
                         gradUStored ? gradUBndP : nullptr, ctl_.gradULimitK, ctl_.gradULeastSq);
        // The stress term's workspace is dead from here to the next assembly, and this driver captures no
        // phase in a graph. Its nine gradient blocks are of the cell-field class, which peaks in mom:sources:
        // back in the pool they serve that part's own temporaries (the lifetime audit, 2026-10-17: dead at
        // mom:matrix under both poisons; the class census, boxy5 at 4.94 M cells: 104 of that class alive at
        // the peak). Its two nine-component tensors are a class only this term takes, so they lower the
        // bytes in use but not the footprint.
        deviceDivDevReffRelease(dm);
        // ...and the two terms only Maxwell has. Both are V*fvc::div of a tensor, added to the same
        // source the dev2 term feeds, with the same sign OF gives them (divDevRhoReff is subtracted from
        // the momentum equation, and brae's ddr carries that sign already -- see the loop below).
        if (ctl_.maxwell)
        {
            DeviceBuffer<scalar> gU;
            deviceGradU(dm, dbU_, Uk_[0], Uk_[1], Uk_[2], gU, hasAMI_ ? &ami_ : nullptr, hasCyclic_ ? &cyc_ : nullptr, nullptr, ctl_.gradULeastSq);
            if (ctl_.gradULimitK > 0.0)
                deviceCellLimitGradU(dm, dbU_, Uk_[0], Uk_[1], Uk_[2], gU, ctl_.gradULimitK,
                                     hasCyclic_ ? &cyc_ : nullptr, hasAMI_ ? &ami_ : nullptr);
            DeviceBuffer<scalar> mX, mY, mZ;
            deviceDivNuMGradU(dm, dbU_, Uk_[0], Uk_[1], Uk_[2], gU, ctl_.maxwellNuM, mX, mY, mZ);
            deviceAxpy(-1.0, mX, ddrX);   // ddr holds -divDevReff's dev2 half; div(nuM*grad U) enters with the opposite sign
            deviceAxpy(-1.0, mY, ddrY);
            deviceAxpy(-1.0, mZ, ddrZ);
            DeviceBuffer<scalar> sBnd[6];
            for (int q = 0; q < 6; ++q) deviceBCValue(dbSig_[q], sig_[q], sBnd[q]);
            DeviceBuffer<scalar> sX, sY, sZ;
            deviceDivSymmTensor(dm, sig_, sBnd, sX, sY, sZ);
            deviceAxpy(-1.0, sX, ddrX);
            deviceAxpy(-1.0, sY, ddrY);
            deviceAxpy(-1.0, sZ, ddrZ);
        }
        DeviceBuffer<scalar>* ddr[3] = { &ddrX, &ddrY, &ddrZ };
        if (stageDumpActive() && stageDumpFirstOnly("ddr")) stageDump3("stage_divDevReff", ddrX, ddrY, ddrZ);

        DeviceBuffer<scalar> pbv;
        deviceBCValue(dbP_, dp_, pbv);
        // fvc::grad(p) reads p's patch values as they stand: on the freestream faces the stored, relaxed ones
        if (freestreamStored()) deviceStoredFreestreamValues(dbP_, pbStored_, pbv);
        // gx/gy/gz are members (shared with the pressure phase). fvc::grad(p) under gradSchemes grad(p) at every site of
        // the step: leastSquares where it resolves so (leastSquaresGrad.C), else Gauss linear; no limiter follows it here
        deviceGradOf(dm, dp_, pbv, ctl_.gradPLeastSq, scalar(0), gx, gy, gz);
        if (hasCyclic_) deviceCyclicAddGrad(cyc_, dp_, dm.V, gx, gy, gz, pJumpPtr());   // cyclic-face contribution to grad(p) in the momentum source
        if (hasAMI_)    interfaceAddGrad(ami_, dp_, dm.V, gx, gy, gz, pAmiJumpPtr());       // AMI-face contribution to grad(p)
        // DEShybrid's blend as OpenFOAM assembles it (DEShybrid.H): weights() = (1 - bf)*linear + bf*upwind, IMPLICIT, on
        // the internal faces and on a coupled interface's; correction() = bf*linearUpwind's correction, explicit. brae
        // assembled an upwind matrix and carried the whole blend explicitly -- LUST's old defect (see its branch below): the
        // face value is the same once the outer loop converges, the matrix and so rAU and HbyA are not. MEASURED
        // (pimpleFoam/laminar/movingCone on a static mesh, SpalartAllmarasDES, cubeRootVol 2, six steps against OpenFOAM
        // v2412 serial, Arrhenius 6230309): with the factor held at 1 (sigmaMin = sigmaMax = 1, all linearUpwind) U 4.2e-09,
        // at 0.5 7.3e-03, at 0 1.0e-02 -- where the same case under plain `Gauss linear` is 3.7e-09; the case's own
        // sensor 1.0e-02. CONTROL BRAE_CONTROL_DESHYBRID_DEFERRED=1: the upwind matrix and the deferred blend, as before.
        static const bool desDeferred = std::getenv("BRAE_CONTROL_DESHYBRID_DEFERRED") != nullptr;
        const bool desLinearInMatrix = ctl_.desHybrid && !desDeferred;
        // ...and on a coupled interface's faces, which took upwind weights and the whole linearUpwind correction, i.e. bf = 1.
        // CONTROL BRAE_CONTROL_DESHYBRID_INTERFACE_LINEARUPWIND=1: those faces as before, the internal ones blended.
        static const bool desIfaceLU = std::getenv("BRAE_CONTROL_DESHYBRID_INTERFACE_LINEARUPWIND") != nullptr;
        const bool desIfaceBlend = desLinearInMatrix && !desIfaceLU;
        // DEShybrid: the DES sensor is a function of the CURRENT velocity gradient, nut and the filter
        // width, so sigma is rebuilt once per assembly and shared by the three components. Its gradient is
        // OF's fvc::grad(U), i.e. the gradSchemes `grad(U)` entry -- the same one kEpsilon's production
        // takes, and limited when that entry says cellLimited. Made before the matrix, whose weights it sets
        // (desLinearInMatrix below); nothing between here and the explicit correction changes what it reads.
        DeviceBuffer<scalar> desSigma;
        if (ctl_.desHybrid)
        {
            DeviceBuffer<scalar> gradU;
            deviceGradU(dm, dbU_, Uk_[0], Uk_[1], Uk_[2], gradU, hasAMI_ ? &ami_ : nullptr, hasCyclic_ ? &cyc_ : nullptr, nullptr, ctl_.gradULeastSq);
            if (ctl_.gradULimitK > 0.0)
                deviceCellLimitGradU(dm, dbU_, Uk_[0], Uk_[1], Uk_[2], gradU, ctl_.gradULimitK,
                                     hasCyclic_ ? &cyc_ : nullptr, hasAMI_ ? &ami_ : nullptr);
            // delta = the LES filter width the turbulence model itself uses (desHybridDelta); on a moving mesh the one
            // its last correction left (holdDesHybridWidth)
            const DeviceBuffer<scalar>* dd = desHybridDelta();
            const DeviceBuffer<scalar>* desV = &dm.V;
            if (desWidthHeld_.size() > 0)
            {
                if (desWidthIsVolume_)
                {
                    desV = &desWidthHeld_;
                }
                else
                {
                    dd = &desWidthHeld_;
                }
            }
            deviceDesHybridSigma(nC_, gradU, *desV, dnut_, ctl_.nu, ctl_.desCoeffs, desSigma, dd);
        }
        // bf on a coupled interface's faces, fvc::interpolate(sigma) across the pair: its implicit weights and its share of
        // the linearUpwind correction
        DeviceBuffer<scalar> desCycBf;
        DeviceBuffer<scalar> desAmiBf;
        if (desIfaceBlend && hasCyclic_)
        {
            deviceCyclicFaceValue(cyc_, desSigma, desCycBf);
        }
        if (desIfaceBlend && hasAMI_)
        {
            deviceAmiFaceValue(ami_, desSigma, desAmiBf);
        }
        detail::devicePool().phase("mom:matrix");
        DeviceBuffer<scalar> mDiag, lD, lU, lL;   // mUp/mLo are now members (shared with the pressure phase)
        // div(phi,U): central differencing when the case asks for a bare `Gauss linear`, otherwise the
        // upwind matrix (with linearUpwind's deferred correction added separately below). Same
        // coefficients either way -- only the interpolation weight differs, exactly as OF's
        // gaussConvectionScheme::fvmDiv takes weights from whichever scheme was named.
        //
        // `Gauss limitedLinearV k` is the third case and the only one that needs a field: OF's
        // LimitedScheme builds a per-face limiter from fvc::grad(U) and blends the central and upwind
        // weights IMPLICITLY (limitedSurfaceInterpolationScheme::weights), so the blend belongs in the
        // matrix, not in a deferred source. The gradient is the one gradSchemes `grad(U)` names --
        // fvc::grad(lPhi) inside calcLimiter -- hence the same cellLimited treatment the other
        // grad(U) consumers get. Uk_ still holds the old velocity here (nothing is solved until the kk
        // loop below), which is what OF interpolates too.
        // Hoisted out of the branch below: the interface assembly further down needs the SAME gradient
        // to build its own limiter, because a coupled face is limited by OF exactly as an internal one is
        // (LimitedScheme::calcLimiter has a coupled() branch; only an UNCOUPLED patch gets limiter 1).
        DeviceBuffer<scalar> gradUlv;
        if (ctl_.divULinear) deviceDivCentralCoeffs(dm, phiInt_, mDiag, mUp, mLo);
        else if (ctl_.divULimitedV)
        {
            deviceGradU(dm, dbU_, Uk_[0], Uk_[1], Uk_[2], gradUlv, hasAMI_ ? &ami_ : nullptr, hasCyclic_ ? &cyc_ : nullptr, nullptr, ctl_.gradULeastSq);
            if (ctl_.gradULimitK > 0.0)
                deviceCellLimitGradU(dm, dbU_, Uk_[0], Uk_[1], Uk_[2], gradUlv, ctl_.gradULimitK,
                                     hasCyclic_ ? &cyc_ : nullptr, hasAMI_ ? &ami_ : nullptr);
            deviceDivLimitedVCoeffs(dm, phiInt_, Uk_, gradUlv, ctl_.divUTwoBykV, mDiag, mUp, mLo);
        }
        else if (ctl_.lust)
        {
            // LUST's blend belongs in the MATRIX, not in a deferred source. OF LUST.H:
            //     weights()    = 0.75*linear.weights() + 0.25*linearUpwind::weights()
            //     correction() = 0.25*linearUpwind::correction()
            // so three quarters of the central weighting is implicit and only a quarter of the
            // gradient term is explicit. brae assembled a PURE UPWIND matrix and carried the whole
            // blend explicitly. The face value is the same either way, and the matrix is not: upwind
            // puts more on the diagonal, so rAU came out too small -- and rAU is what sets the
            // pressure-Laplacian coefficient and HbyA, so the entire pressure-velocity coupling was
            // scaled wrong.
            //
            // Measured against the OF stage oracle on pimpleFoam/LES/vortexShed, ONE momentum assembly
            // from identical inputs: brae's far-field diagonal was 1.1118x OpenFOAM's over the 112640
            // cells that touch no boundary, and mDiag/V was 131.5 against 118.25 with 1/dt = 100 --
            // i.e. the convection+diffusion part was ~1.7x. The same case run with `Gauss linear`,
            // where brae's implicit weights already matched, gave a ratio of 1.0000. Downstream that
            // 11% seeded an alternating-sign pressure mode in the second cell layer off the cylinder
            // which grew 3-4x per step until |U| reached 1e+10 against OpenFOAM's 0.0435.
            //
            // fvm::div's coefficients are LINEAR in the face weight, so the blend is exact as a
            // combination of the two schemes brae already builds -- no third kernel, and no chance of
            // the blended form drifting from the central and upwind ones it is defined against.
            DeviceBuffer<scalar> cD, cU, cL;
            deviceDivCentralCoeffs(dm, phiInt_, cD, cU, cL);
            deviceDivUpwindCoeffs(dm, phiInt_, mDiag, mUp, mLo);
            deviceScale(mDiag, DeviceSimpleControls::lustUpwindFrac);  deviceAxpy(DeviceSimpleControls::lustCentralFrac, cD, mDiag);
            deviceScale(mUp,   DeviceSimpleControls::lustUpwindFrac);  deviceAxpy(DeviceSimpleControls::lustCentralFrac, cU, mUp);
            deviceScale(mLo,   DeviceSimpleControls::lustUpwindFrac);  deviceAxpy(DeviceSimpleControls::lustCentralFrac, cL, mLo);
        }
        else if (desLinearInMatrix)
        {
            DeviceBuffer<scalar> desW;
            deviceDesHybridWeights(dm, phiInt_, desSigma, desW);
            deviceDivWeightedCoeffs(dm, phiInt_, desW, mDiag, mUp, mLo);
        }
        else                 deviceDivUpwindCoeffs(dm, phiInt_, mDiag, mUp, mLo);
        deviceLaplacianCoeffs(dm, nuEff_f, lD, lU, lL, ctl_.nonOrth || ctl_.nonOrthCoeffs);
        deviceAxpy(-1.0,lD,mDiag);
        deviceAxpy(-1.0,lU,mUp);
        deviceAxpy(-1.0,lL,mLo);
        // folded in: the Laplacian's own coefficients are dead (the lifetime audit: dead at mom:sources). lD is
        // of the cell-field class that peaks there; lU/lL are face-sized, a class whose most is matched in the
        // pressure and turbulence phases, so they lower the bytes in use only.
        lD.resize(0);
        lU.resize(0);
        lL.resize(0);
        // bounded Gauss upwind: - fvm::Sp(fvc::div(phi), U). mDiag -= V*div(phi). Stabilises the rest-start
        // transient (vanishes at convergence); matches OF's bounded scheme + the CPU simpleStep.
        // div(phi) MUST include the cyclic-face flux (OF's fvc::div sums ALL faces). Without it the cyclic cells
        // see the un-cancelled cyclic flux -/+phi/V as a spurious divergence, so the bounded term injects -/+phi into the
        // diagonal, asymmetric by 2phi between the inflow/outflow cyclic sides -> asymmetric rAU/HbyA -> non-axisym p.
        if (ctl_.bounded)
        {
            DeviceBuffer<scalar> dphiM;
            deviceDiv(dm, phiInt_, phiBnd_, dphiM);
            if (hasCyclic_) interfaceAddDiv(cyc_, dm.V, dphiM);
            if (hasAMI_)    interfaceAddDiv(ami_, dm.V, dphiM);
            DeviceBuffer<scalar> bM;
            deviceHadamard(bM, dphiM, dm.V);
            deviceAxpy(-1.0, bM, mDiag);
        }
        // cyclic (periodic) momentum coupling M = div(phi,U) - laplacian(nuEff,U): folds the interface diagonal into
        // mDiag + builds cyc_.ifCoeff (off-diag) from the current cyclic flux; cycSumOff feeds the relax dominance.
        //
        // THE INTERFACE'S OWN DIV-SCHEME WEIGHT. Both assemblies below used to split the convective term
        // upwind -- ifCoeff = -lap + min(phi,0), diag += lap + max(phi,0) -- for EVERY case, because
        // that is what w = pos0(phi) is. OpenFOAM instead builds a coupled patch with the weights of the
        // scheme the case NAMED, so on pipeCyclic (`bounded Gauss limitedLinearV 1`) brae's interface
        // off-diagonal never changed sign where OpenFOAM's did: L2 6.86e-01 against OF's own
        // boundaryCoeffs, with the gap equal to phi*(1-w) face by face.
        //
        // LUST is the one blend still assembled upwind at a coupled face (w = 0.75*cd + 0.25*pos0). No
        // simpleFoam tutorial names it -- the fourteen that do are fireFoam and pimpleFoam LES -- so it
        // has no case to be gated on here; see the manifest entry.
        DeviceBuffer<scalar> cycWsch, amiWsch;
        if (ctl_.divULimitedV)
        {
            if (hasCyclic_)
                deviceCyclicLimitedVWeights(cyc_, Uk_[0], Uk_[1], Uk_[2], gradUlv, nC_, ctl_.divUTwoBykV, cycWsch);
            if (hasAMI_)
                deviceAmiLimitedVWeights(ami_, Uk_[0], Uk_[1], Uk_[2], gradUlv, nC_, ctl_.divUTwoBykV, amiWsch);
        }
        // `Gauss linear` -- CENTRAL differencing, and at a coupled face there is nothing to compute: OF's
        // linear scheme returns mesh.surfaceInterpolation::weights() (linear.H:106), whose boundary field
        // on a coupled patch IS the patch's own interpolation weight, which both interface structs already
        // carry and already use for every face value they form. So the weight is a pointer, not a kernel.
        //
        // This is the widest of the three gaps in absolute terms: w = wCD is ~0.5, the furthest a weight
        // can get from upwind's 0 or 1, so a case that asks for `Gauss linear` and is given upwind at its
        // interface is not slightly off there, it is running a different scheme at half strength.
        else if (ctl_.divULinear)
        {
            if (hasCyclic_) deviceCopy(cycWsch, cyc_.weights);
            if (hasAMI_)    deviceCopy(amiWsch, ami_.weights);
        }
        // DEShybrid: (1 - bf)*w + bf*pos0(phi) on the interface's faces, as on the internal ones
        else if (desIfaceBlend)
        {
            if (hasCyclic_) deviceDesHybridInterfaceWeights(desCycBf, cyc_.weights, cyc_.phi, cycWsch);
            if (hasAMI_)    deviceDesHybridInterfaceWeights(desAmiBf, ami_.weights, ami_.phi, amiWsch);
        }
        DeviceBuffer<scalar> cycSumOff;
        if (hasCyclic_)
        {
            interfaceAssembleMomentum(cyc_, nuEff, mDiag, cycWsch.size() ? &cycWsch : nullptr);
            cycSumOff.copyFrom(std::vector<scalar>(nC_, 0.0));
            interfaceOffDiagSum(cyc_, cycSumOff);
            if (cyc_.rotational) interfaceScaleImplicit(cyc_);   // per-component ifCoeffC[kk] = ifCoeff*forwardT[kk][kk]
            // The cyclic MOMENTUM off-diagonal, dumped so a conformal cyclicAMI run can be diffed
            // against a cyclic run of the same mesh face for face -- at weight 1 and a 1:1 stencil the
            // two must agree exactly, so any difference localises which path is wrong.
            if (stageDumpActive() && stageDumpFirstOnly("cycIfCoeffMom"))
                stageDump("stage_cyc_ifCoeffMom", cyc_.ifCoeff);
        }
        DeviceBuffer<scalar> amiSumOff;                              // cyclicAMI momentum coupling (translational)
        if (hasAMI_)
        {
            interfaceAssembleMomentum(ami_, nuEff, mDiag, amiWsch.size() ? &amiWsch : nullptr);
            if (stageDumpActive() && stageDumpFirstOnly("amiNuEff"))
            {   // the interface diffusivity the momentum laplacian uses: fvc::interpolate(nuEff) there
                DeviceBuffer<scalar> tmpF, tmpN;
                deviceAmiFaceValue(ami_, nuEff, tmpF);
                deviceAmiInterpolate(ami_, nuEff, tmpN);
                stageDump("stage_ami_nuEffFace", tmpF);
                stageDump("stage_ami_nuEffNbr", tmpN);
                stageDump("stage_ami_nuEffCell", nuEff);
                stageDump("stage_ami_ifCoeffMom", ami_.ifCoeff);   // the MOMENTUM off-diagonal
                stageDump("stage_ami_phiMom", ami_.phi);           // the flux its upwinding reads
            }
            amiSumOff.copyFrom(std::vector<scalar>(nC_, 0.0));
            interfaceOffDiagSum(ami_, amiSumOff);
            if (ami_.rotational) interfaceScaleImplicit(ami_);   // per-component ifCoeffC[kk] = ifCoeff*forwardT[kk][kk]
        }
        // KEEP THE MOMENTUM INTERFACE COEFFICIENT. cyc_/ami_.ifCoeff is ONE buffer written by two different
        // assemblies: interfaceAssembleMomentum here, and interfaceAssembleLaplacian for the pressure in
        // correctPressureVelocity. UEqn.H() needs the MOMENTUM one (interfaceAddH), and on the first
        // pressure corrector it still holds it -- H is built before the pressure is assembled. On the
        // SECOND corrector it does not: the first corrector's pressure assembly has overwritten it, so H
        // picks up gammaFace*deltaCoeffs*magSf instead of -(nuFace*dc*magSf) + min(phi,0). On
        // pimpleFoam/RAS/oscillatingInletACMI2D that is 4.7e-05 in place of -5.3e-08, a factor of ~900,
        // and it lands on H at exactly the interface cells.
        //
        // The symptom is specific enough to name: with nCorrectors 1 brae matched OpenFOAM to 7.6e-08 in
        // U from an identical start; with nCorrectors 2 the same step came out 2.6e-03, as a UNIFORM
        // pressure offset on the whole upstream block (a uniform shift has no gradient, so the bulk
        // velocity stayed exact and only the interface-adjacent columns moved).
        if (hasCyclic_) deviceCopy(cycIfCoeffMom_, cyc_.ifCoeff);
        if (hasAMI_)    deviceCopy(amiIfCoeffMom_, ami_.ifCoeff);
        if (fvoMomSp_.size()) deviceAxpy(-1.0, fvoMomSp_, mDiag);   // fvOptions implicit momentum Sp: diag -= Sp*V (== fvm::Sp)
        // explicitPorositySource (DarcyForchheimer): isotropic resistance into the diagonal (mDiag += V*tr(Cd)); the
        // anisotropic remainder is added to relaxSrc per component below. Uses the LAMINAR nu (OF mu/rho, not nuEff).
        if (por_.active) deviceFvoPorosityDiag(por_, ctl_.nu, dm.V, Uk_[0], Uk_[1], Uk_[2], mDiag);
        DeviceBuffer<scalar>* gg[3] = { &gx, &gy, &gz };
        DeviceBuffer<scalar> r0IC,r0BC,r0lIC,r0lBC;
        deviceBCDivCoeffs(dbU_.comp[0], phiBnd_, r0IC, r0BC);
        deviceBCLaplacianCoeffsFace(dbU_.comp[0], nuEffBnd, r0lIC, r0lBC);
        deviceAxpy(-1.0,r0lIC,r0IC);
        // slip/symmetry: the boundary diagonal differs per component (vf_k=|n_k|), so the SHARED relax/rAU diagonal
        // must use OF's cmptMax(cmptMag(iC0,iC1,iC2)), not comp[0] alone (== comp[0] when components are equal, so
        // every other BC is unaffected). Compute the per-component boundary iC and the per-face max magnitude.
        DeviceBuffer<scalar> iCmaxMag, iCmin;
        if (hasCmptBC_)
        {
            DeviceBuffer<scalar> r1IC,r1BC,r1lIC,r1lBC, r2IC,r2BC,r2lIC,r2lBC;
            deviceBCDivCoeffs(dbU_.comp[1], phiBnd_, r1IC, r1BC);
            deviceBCLaplacianCoeffsFace(dbU_.comp[1], nuEffBnd, r1lIC, r1lBC);
            deviceAxpy(-1.0,r1lIC,r1IC);
            deviceBCDivCoeffs(dbU_.comp[2], phiBnd_, r2IC, r2BC);
            deviceBCLaplacianCoeffsFace(dbU_.comp[2], nuEffBnd, r2lIC, r2lBC);
            deviceAxpy(-1.0,r2lIC,r2IC);
            deviceCmptMaxMag3(r0IC, r1IC, r2IC, iCmaxMag);   // OF fvMatrix::relax adds cmptMax(cmptMag(iC)) to the diagonal
            deviceCmptMin3(r0IC, r1IC, r2IC, iCmin);         // ... and REMOVES cmptMin(iC), a different quantity
        }
        // + implicit fvm::ddt(U) DIAGONAL (rho=1 incompressible): coefft*rDeltaT*V, shared by all 3 components, added
        // to the assembled diagonal BEFORE relax -- OF assembles fvm::ddt into UEqn, then UEqn.relax(). No-op for SIMPLE.
        deviceFvmDdtDiag(dm.V, ddtc, 1.0, mDiag);
        DeviceBuffer<scalar> delta;   // mDiagR is now a member
        // A MESH WITH BOTH A CYCLIC AND AN AMI (a cyclicPeriodicAMI's periodicPatch is a cyclic) relaxes on the off-diagonal
        // magnitudes of both, as fvMatrix::relax sums every coupled patch's boundaryCoeffs (fvMatrix.C:1132-1142); the cyclic's
        // alone were read, and the momentum solve below dropped the AMI's off-diagonal while its diagonal stayed folded in.
        // MEASURED on the tests/bc_rows cyclicPeriodicAMI fixture with the two sides fully overlapping (no tiling), whose
        // walls are the cyclic pair: simpleFoam's p 6.8e+02 and pimpleFoam's 1.1e-01 from OpenFOAM, the largest U gap just
        // downstream of the pair (Arrhenius 6725020). CONTROL BRAE_CONTROL_CYCLIC_AMI_ONE_INTERFACE=1: the cyclic's alone,
        // as before.
        static const bool cycAmiOneInterface = std::getenv("BRAE_CONTROL_CYCLIC_AMI_ONE_INTERFACE") != nullptr;
        const bool cycAndAmi = hasCyclic_ && hasAMI_ && !cycAmiOneInterface;
        if (cycAndAmi && ctl_.uRelaxed())
        {
            deviceAxpy(1.0, amiSumOff, cycSumOff);
        }
        if (ctl_.uRelaxed())
        {
            deviceRelaxDiag(deviceLduView(dm,mDiag,mUp,mLo), dm, r0IC, ctl_.uRelax(), mDiagR, delta,
                            hasCyclic_ ? cycSumOff.data() : (hasAMI_ ? amiSumOff.data() : nullptr),
                            hasCmptBC_ ? iCmaxMag.data() : nullptr,
                            hasCmptBC_ ? iCmin.data() : nullptr);
        }
        else
        {
            // UEqn.relax() with no factor named for U (or UFinal on the last outer corrector) does not
            // call relax(alpha) (fvMatrix.C:1250-1263): the diagonal stays as assembled and nothing is
            // added to the source. See DeviceSimpleControls::relaxEquationU for what relax(1) would move.
            deviceCopy(mDiagR, mDiag);
            delta.resize(nC_);
            cudaCheck(cudaMemsetAsync(delta.data(), 0, static_cast<std::size_t>(nC_) * sizeof(scalar),
                                      cudaStreamPerThread),
                      "unrelaxed momentum delta");
        }
        if (stageDumpActive() && stageDumpFirstOnly("mommat"))
        {
            stageDump("stage_mDiag0", mDiag);     // assembled momentum diagonal BEFORE relax (OF D0)
            stageDump("stage_mDiagR", mDiagR);    // ... and AFTER relax (OF D)
        }
        // velocityDampingConstraint: OF fvOptions.constrain(UEqn) runs AFTER UEqn.relax() and adds an implicit diagonal
        // sink (no source) where |U|>UMax. Add to the relaxed diagonal so it feeds the predictor AND rAU/HbyA (= OF A()).
        if (vdcActive_) deviceFvoVelocityDamping(vdcCells_, vdcUMax_, vdcC_, dm.V, Uk_[0], Uk_[1], Uk_[2], mDiagR);
        const DeviceLduView Uview = deviceLduView(dm, mDiagR, mUp, mLo);
        // rotational cyclic: snapshot U_old so the deferred rotation MIXING is built from ONE consistent field for
        // all three components. OF evaluates the cyclic patchNeighbourField (forwardT.U[nbr]) ONCE at UEqn assembly,
        // from U_old, for the whole vector. cf solves the 3 components SEQUENTIALLY in place (Uk_[kk] is the solution
        // vector), so reading the live Uk_ inside the loop would feed component kk the freshly-solved earlier
        // components -> the x<->y rotation mixing becomes asymmetric -> spurious cross-component coupling that breaks
        // the rotational (axi)symmetry and drifts the converged field. The snapshot makes it order-independent.
        DeviceBuffer<scalar> Usnap[3];
        if ((hasCyclic_ && cyc_.rotational) || (hasAMI_ && ami_.rotational))
            for (int kk = 0; kk < 3; ++kk)
                deviceCopy(Usnap[kk], Uk_[kk]);
        // rotational AMI deferred: the UN-rotated AMI-interpolated neighbour of the U_old snapshot (per src face),
        // consistent across components (the deferred mixing reads it, not the live Uk_).
        DeviceBuffer<scalar> Uint[3];
        if (hasAMI_ && ami_.rotational)
            for (int l = 0; l < 3; ++l)
                deviceAmiInterpolate(ami_, Usnap[l], Uint[l]);
        // linearUpwind / non-orth need grad(U). Precompute ALL 3 component gradients HERE (Uk_ is still all-old at this
        // point, none solved yet), cyclic-inclusive: the cyclic linearUpwind reconstruction rotates gradU[nbr], so it
        // needs every component from a consistent field (computing per-kk inside the loop would read freshly-solved
        // earlier components -> the same sequencing leak as the deferred mixing).
        // gU* = the bare Gauss gradient.
        // gLU* = the gradient the linearUpwind div statement names, limited when that name resolves to a
        // cellLimited scheme. LUx/LUy/LUz below select between them so the unlimited path costs nothing.
        // gNO* = gradSchemes `grad(U)` where that is limited and gLU* is not the same gradient, for the
        // non-orthogonal laplacian correction: correctedSnGrad<vector>::correction is fullGradCorrection(U), which
        // takes mesh.gradScheme("grad(U)") (correctedSnGrad.C:50-55), the case's entry when it has one.
        DeviceBuffer<scalar> gUx[3], gUy[3], gUz[3];
        DeviceBuffer<scalar> gLUx[3], gLUy[3], gLUz[3];
        DeviceBuffer<scalar> gNOx[3], gNOy[3], gNOz[3];
        // gS* = the leastSquares gradient (leastSquaresGrad.C), the base of each consumer whose entry resolves to it:
        // the gradient linearUpwind names (luLsq) and grad(U) for the non-orthogonal correction (noLsq). The limited
        // copies above then start from it, as cellLimitedGrad limits what its base scheme returns (cellLimitedGrad.C:86).
        DeviceBuffer<scalar> gSx[3], gSy[3], gSz[3];
        DeviceBuffer<scalar> cycNbr[3], amiNbr[3];   // interface neighbour value per face, for the limiter
        const bool limitLU = (ctl_.gradULULimitK > 0.0);
        static const bool lapCorrDefault = std::getenv("BRAE_CONTROL_LAP_CORR_DEFAULT_GRAD") != nullptr;
        const bool limitNO = ctl_.nonOrth && ctl_.gradULimitK > 0.0 && !lapCorrDefault;
        const bool luLsq = ctl_.gradULULeastSq && (ctl_.linearUpwind || ctl_.lust);
        const bool noLsq = ctl_.gradULeastSq && ctl_.nonOrth;
        const bool sharedNO = limitNO && limitLU && ctl_.gradULULimitK == ctl_.gradULimitK && luLsq == noLsq;
        const bool ownNO = limitNO && !sharedNO;
        // the Gauss gradient where a consumer takes it, which is every case that names no leastSquares
        const bool gaussU = ((ctl_.linearUpwind || ctl_.lust) && !luLsq) || (ctl_.nonOrth && !noLsq);
        DeviceBuffer<scalar> amiURot[3];   // rotated AMI-interp of the CURRENT U (gradient face value + linearUpwind/non-orth nbr)
        if ((ctl_.linearUpwind || ctl_.lust || ctl_.nonOrth) && hasAMI_ && ami_.rotational)
            deviceAmiInterpolateVec(ami_, Uk_[0], Uk_[1], Uk_[2], amiURot[0], amiURot[1], amiURot[2]);
        if (ctl_.linearUpwind || ctl_.lust || ctl_.nonOrth)
            for (int l = 0; l < 3; ++l)
            {
                DeviceBuffer<scalar> ubv;
                if (gradUStored) deviceCopy(ubv, gradUBnd[l]);   // the stored freestream and inletOutlet values, as above
                else                    deviceBCValue(dbU_.comp[l], Uk_[l], ubv);
                if (gaussU)
                {
                    deviceGaussGrad(dm, Uk_[l], ubv, gUx[l], gUy[l], gUz[l]);
                    if (hasCyclic_)
                    {
                        // less a jump on U (swirlFanVelocity), jumpCyclicFvPatchField.C:95-128
                        if (cyc_.rotational) deviceCyclicAddGradRot(cyc_, Uk_[0], Uk_[1], Uk_[2], l, dm.V, gUx[l], gUy[l], gUz[l]);
                        else deviceCyclicAddGrad(cyc_, Uk_[l], dm.V, gUx[l], gUy[l], gUz[l], cyc_.uJumpCmpt(l));
                    }
                    if (hasAMI_)
                    {
                        if (ami_.rotational) deviceAmiAddGradRot(ami_, Uk_[l], amiURot[l], dm.V, gUx[l], gUy[l], gUz[l]);
                        else interfaceAddGrad(ami_, Uk_[l], dm.V, gUx[l], gUy[l], gUz[l]);
                    }
                }
                // the same boundary values; no coupled interface here (the constructor refuses one beside a leastSquares
                // entry)
                if (luLsq || noLsq)
                {
                    deviceLeastSquaresGrad(dm, Uk_[l], ubv, gSx[l], gSy[l], gSz[l]);
                }
                // grad(U) cellLimited Gauss linear <k>, into a SEPARATE buffer.
                //
                // TWO CONSUMERS, TWO SCHEMES. OF does not have "the" grad(U) here: linearUpwind takes the
                // gradient its own div statement NAMES (`linearUpwind limited` -> cellLimited Gauss linear 1,
                // via mesh.gradScheme(gradSchemeName_) in linearUpwind.C), while the non-orthogonal laplacian
                // correction takes the gradSchemes entry grad(U) (correctedSnGrad.C:50-55), or `default` when
                // there is none, which in this case is plain Gauss linear. Limiting
                // one buffer in place gave BOTH the same gradient and so had to be wrong for one of them:
                // unlimited was wrong for linearUpwind (the converged squareBendLiq U was 24x off), and
                // limiting it in place then fed an over-limited gradient into the non-orth correction and
                // produced a transient nut excursion. Keeping them apart is the only way both match OF.
                if (limitLU || ownNO)
                {
                    // ...and the limiter has to SEE the interface. A coupled face is invisible to brae's
                    // boundary addressing but internal to OF's cellLimitedGrad, so without this an
                    // interface cell is limited as if its interface neighbour did not exist. Measured on
                    // oscillatingInletACMI2D, laminar + linearUpwind, 10 free steps: 1.9e-03 against
                    // OpenFOAM with the interface omitted here and 2.0e-09 with the same case run on an
                    // UNLIMITED grad(U) -- which is how the limiter, not the linearUpwind correction,
                    // was identified. 91% of the squared error sat on the 136 interface cells.
                    CellLimitInterface ifs[2];
                    int nIfs = 0;
                    if (hasCyclic_ && cyc_.n > 0)
                    {
                        deviceCyclicNbrValue(cyc_, Uk_[l], Usnap[0], Usnap[1], Usnap[2], l, cycNbr[l]);
                        // ...less a jump on U (swirlFanVelocity): cellLimitedGrad.C:132-134 reads patchNeighbourField
                        if (cyc_.uJumpCmpt(l))
                        {
                            deviceAxpy(scalar(-1), *cyc_.uJumpCmpt(l), cycNbr[l]);
                        }
                        ifs[nIfs++] = { cyc_.n, cyc_.ownCell.data(), cycNbr[l].data(),
                                        cyc_.dOwnX.data(), cyc_.dOwnY.data(), cyc_.dOwnZ.data() };
                    }
                    if (hasAMI_ && ami_.n > 0)
                    {
                        if (ami_.rotational) deviceCopy(amiNbr[l], amiURot[l]);
                        else                 deviceAmiInterpolate(ami_, Uk_[l], amiNbr[l]);
                        ifs[nIfs++] = { ami_.n, ami_.ownCell.data(), amiNbr[l].data(),
                                        ami_.dOwnX.data(), ami_.dOwnY.data(), ami_.dOwnZ.data() };
                    }
                    if (limitLU)
                    {
                        deviceCopy(gLUx[l], luLsq ? gSx[l] : gUx[l]);
                        deviceCopy(gLUy[l], luLsq ? gSy[l] : gUy[l]);
                        deviceCopy(gLUz[l], luLsq ? gSz[l] : gUz[l]);
                        deviceCellLimitGrad(dm, Uk_[l], ubv, gLUx[l], gLUy[l], gLUz[l], ctl_.gradULULimitK,
                                            ifs, nIfs);
                    }
                    if (ownNO)
                    {
                        deviceCopy(gNOx[l], noLsq ? gSx[l] : gUx[l]);
                        deviceCopy(gNOy[l], noLsq ? gSy[l] : gUy[l]);
                        deviceCopy(gNOz[l], noLsq ? gSz[l] : gUz[l]);
                        deviceCellLimitGrad(dm, Uk_[l], ubv, gNOx[l], gNOy[l], gNOz[l], ctl_.gradULimitK,
                                            ifs, nIfs);
                    }
                }
            }
        // actuationDiskSource (Froude): T = 2*rho*A*(Uref.diskDir)^2*a*(1-a), Uref = mean U over the monitor cells
        // (lagged). Computed once per iter; distributed over the disk cells (V[c]/Vtot) into relaxSrc below.
        std::vector<scalar> adT(adDisks_.size(), 0.0);
        for (std::size_t di = 0; di < adDisks_.size(); ++di)
        {
            const auto& d = adDisks_[di];
            const scalar ud = (deviceDot(Uk_[0], d.monMask01)*d.diskDir.x + deviceDot(Uk_[1], d.monMask01)*d.diskDir.y
                             + deviceDot(Uk_[2], d.monMask01)*d.diskDir.z) / d.nmon;   // this disk's Uref . diskDir
            adT[di] = 2.0 * d.area * ud*ud * d.a * (1.0 - d.a);
        }
        // rotorDiskSource (BEM): per-cell body force from the current U (lagged), recomputed each iter.
        if (rotor_.active) deviceRotorForce(rotor_, nC_, Uk_[0], Uk_[1], Uk_[2], rotorFx_, rotorFy_, rotorFz_);
        DeviceBuffer<scalar>* rotorF[3] = { &rotorFx_, &rotorFy_, &rotorFz_ };
        // linearUpwindV: the V-limiter couples the 3 velocity components, so compute all 3 correction sources once
        // here (the plain per-component linearUpwind path stays inside the kk loop below).
        DeviceBuffer<scalar> corrV[3];
        // The linearUpwind family reads the NAMED (possibly limited) gradient; the non-orth laplacian
        // correction below keeps gU* (gradSchemes `default`). See the split at the gradient build above.
        const DeviceBuffer<scalar>* LUx = limitLU ? gLUx : (luLsq ? gSx : gUx);
        const DeviceBuffer<scalar>* LUy = limitLU ? gLUy : (luLsq ? gSy : gUy);
        const DeviceBuffer<scalar>* LUz = limitLU ? gLUz : (luLsq ? gSz : gUz);
        // ...and the non-orthogonal correction's: the limited buffer it shares or owns, else grad(U)'s base
        DeviceBuffer<scalar>* NOx = sharedNO ? gLUx : ownNO ? gNOx : (noLsq ? gSx : gUx);
        DeviceBuffer<scalar>* NOy = sharedNO ? gLUy : ownNO ? gNOy : (noLsq ? gSy : gUy);
        DeviceBuffer<scalar>* NOz = sharedNO ? gLUz : ownNO ? gNOz : (noLsq ? gSz : gUz);
        if (ctl_.linearUpwindV) deviceLinearUpwindVCorr(dm, phiInt_, LUx, LUy, LUz, Uk_[0], Uk_[1], Uk_[2], corrV[0], corrV[1], corrV[2]);
        // THE COLOUR RULE's systems (colourU_): each solved component's folded diagonal, source, view and
        // normFactor, kept until the loop has assembled all three and then solved in ONE fused colour sweep
        // after it (the components share upper, lower and the addressing). OpenFOAM assembles UEqn whole
        // before solveSegregated solves it, so no component's assembly reads another's solved field there
        // either.
        DeviceBuffer<scalar> colourDiag[3];
        DeviceBuffer<scalar> colourB[3];
        DeviceBuffer<scalar> colourNf[3];
        DeviceLduView colourView[3];
        int colourComp[3];
        int nColour = 0;
        // `limited corrected <psi>` on the momentum laplacian: limitedSnGrad<vector>::correction's ONE limiter a face from
        // mag of the whole snGrad and the whole correction (limitedSnGrad.C:48-58), made once here over U as the assembly
        // finds it, as OpenFOAM assembles UEqn whole before it solves; a cyclic face's with its own cap, as limitedSnGrad
        // caps a coupled face. This driver took the cap on p only and ran U's correction unlimited, on either step
        // (lapLimit has the measurement).
        DeviceBuffer<scalar> lapFfcU[3];
        DeviceBuffer<scalar> lapFfcCycU[3];
        const scalar lapLimitU = lapLimit(ctl_, "u");
        const bool lapLimitedU = ctl_.nonOrth && lapLimitU < scalar(1);
        if (lapLimitedU)
        {
            if (hasAMI_)
                throw std::runtime_error("brae: laplacianSchemes `limited corrected " + std::to_string(lapLimitU)
                                         + "` on the momentum laplacian across a cyclicAMI: the capped correction is not "
                                           "carried on an AMI face; refused rather than run the unlimited one");
            deviceLaplacianCorrFluxLimitedVec(dm, nuEff_f, Uk_[0], Uk_[1], Uk_[2], NOx, NOy, NOz, lapLimitU, lapFfcU);
            // ...but for psi = 0, whose cap is zero on a cyclic face as everywhere: deviceCyclicLapCorrFluxVec reads 0 as
            // `corrected`, the whole correction
            if (hasCyclic_ && lapLimitU > scalar(0))
            {
                const DeviceBuffer<scalar>* Up[3] = {&Uk_[0], &Uk_[1], &Uk_[2]};
                deviceCyclicLapCorrFluxVec(cyc_, nuEff, Up, NOx, NOy, NOz, lapLimitU, lapFfcCycU);
            }
        }
        detail::devicePool().phase("mom:sources");
        for (int kk = 0; kk < 3; ++kk)   // (#5 OpenMP-parallel momentum was tried + benchmarked -> 136x SLOWER, reverted)
        {
            DeviceBuffer<scalar> dIC,dBC,lIC,lBC;
            deviceBCDivCoeffs(dbU_.comp[kk],phiBnd_,dIC,dBC);
            deviceBCLaplacianCoeffsFace(dbU_.comp[kk],nuEffBnd,lIC,lBC);
            // ...and the wedge's OWN gradientBoundaryCoeffs on its faces, 0.5*deltaCoeffs*((cellT & U_c)_k - cellT_kk*U_c,k)
            // (transformFvPatchField.C, wedgeFvPatchField.C snGrad), which the mixed slot's refValue cannot carry: it is
            // spent on the wedge's VALUE, faceT & U_c. The SIMPLE mirror's UEqn and rhoCentralFoam's viscous term call it;
            // this assembly did not, so the explicit half of laplacian(nuEff, U) on the wedge planes was the mixed form,
            // equal to OpenFOAM's to first order in the wedge angle. It reads U as it stands, so a first outer corrector
            // from rest cannot see it. MEASURED (pimpleFoam/laminar/movingCone on a static mesh, the far end fixed, one
            // step, nOuterCorrectors 2): U 2.1e-04 from OpenFOAM, 4.1e-09 with symmetry planes for the wedge, 4.5e-08 with
            // one outer corrector (Arrhenius 6034831); see tests/pimple_wedge_laplacian_vs_openfoam.sh.
            // CONTROL BRAE_CONTROL_WEDGE_LAPLACIAN_MIXED=1: the mixed form, as before.
            static const bool wedgeMixed = std::getenv("BRAE_CONTROL_WEDGE_LAPLACIAN_MIXED") != nullptr;
            if (hasWedge_ && !wedgeMixed)
            {
                deviceWedgeLaplacianBC(dbU_, kk, nuEffBnd, Uk_[0], Uk_[1], Uk_[2], lBC);
            }
            if (kk == 0 && stageDumpActive() && stageDumpFirstOnly("nuEffBnd")) stageDump("stage_nuEffBnd", nuEffBnd);
            deviceAxpy(-1.0,lIC,dIC);
            deviceAxpy(-1.0,lBC,dBC);
            iC[kk]=std::move(dIC);
            bCb[kk]=std::move(dBC);
            // Stage harness: the MOMENTUM boundary coefficients, at the same point OF's UEqn has them
            // (after div + laplacian, before the solve). Per component, flattened in patch order -- the
            // comparison tool sums them per patch against OF's stage_UIC/stage_UBC.
            if (stageDumpActive() && stageDumpFirstOnly(kk == 0 ? "mombc0" : (kk == 1 ? "mombc1" : "mombc2")))
            {
                stageDump(std::string("stage_UIC") + char('0' + kk), iC[kk]);
                stageDump(std::string("stage_UBC") + char('0' + kk), bCb[kk]);
                // ...and U's evaluated boundary values, the quantity bC is built FROM. Without it a bC
                // mismatch cannot be attributed: a wrong wall velocity and a wrong coefficient formed
                // from a right one look identical downstream.
                { DeviceBuffer<scalar> ubv; deviceBCValue(dbU_.comp[kk], Uk_[kk], ubv);
                  stageDump(std::string("stage_Ubnd") + char('0' + kk), ubv); }
            }
            deviceHadamard(relaxSrc[kk], delta, Uk_[kk]);
            deviceAxpy(1.0, *ddr[kk], relaxSrc[kk]);                                  // += explicit divDevReff stress
            // + fvm::ddt(U) SOURCE for this component: rDeltaT*V*(coefft0*Uold - coefft00*Uold2). Into relaxSrc so it
            // feeds BOTH the predictor solve AND H()/HbyA (OF's UEqn.H() includes the ddt source). No-op for SIMPLE.
            // V^{n-1} on the SOURCE, V^n on the diagonal (OF EulerDdtScheme.C:383-388). That pairing
            // is the discrete SCL; one volume for both leaks continuity every step on a moving mesh.
            // CrankNicolson: + ocCoeff*ddt0; backward on a moving mesh: V00 on the old-old level
            deviceFvmDdtSource(Vold_.size() ? Vold_ : dm.V,
                               ddtc,
                               1.0,
                               Uold_[kk],
                               Uold2_[kk],
                               relaxSrc[kk],
                               ddtc.cn ? &Uddt0_[kk] : nullptr,
                               oldOldVolumes());
            if (stageDumpActive() && kk == 0)
            {
                // the momentum source with the time derivative's part in, named by the time index (see moveMesh); the last
                // outer corrector's remains
                stageDump("stage_mom_srcx_t" + std::to_string(timeIndex_), relaxSrc[kk]);
            }
            if (mrf_.active) deviceMrfCoriolis(mrf_, dm.V, Uk_[0], Uk_[1], Uk_[2], kk, relaxSrc[kk]);   // MRF Coriolis: -V*(Omega x U)_kk on zone cells
            // Explicit momentum corrections (linearUpwind deferred + non-orth laplacian) go into relaxSrc so they
            // feed BOTH the predictor solve AND H()/HbyA, OF's UEqn.H() includes them. Adding them only to the
            // predictor source leaves the corrector inconsistent and the U residual plateaus (does NOT reach 1e-6).
            if (ctl_.linearUpwind || ctl_.lust)   // deferred correction: source -= div(phi * grad(U_kk)_upwind.(Cf-C_up))
            {
                DeviceBuffer<scalar> corr;
                if (ctl_.desHybrid)     deviceDesHybridCorr(dm, phiInt_, desSigma, Uk_[kk], LUx[kk], LUy[kk], LUz[kk], corr,
                                                            desLinearInMatrix);
                else if (ctl_.linearUpwindV) corr = std::move(corrV[kk]);                     // vector-limited (computed once above)
                else                    deviceLinearUpwindCorr(dm, phiInt_, LUx[kk], LUy[kk], LUz[kk], corr);
                // + the interface faces' linearUpwind (rotated nbr), DEShybrid's bf share of it there
                if (hasCyclic_) interfaceAddLinUpwindCorr(cyc_, kk, LUx, LUy, LUz, corr, desIfaceBlend ? &desCycBf : nullptr);
                if (hasAMI_)    interfaceAddLinUpwindCorr(ami_, kk, LUx, LUy, LUz, corr, desIfaceBlend ? &desAmiBf : nullptr);
                // OF LUST.H correction() = 0.25*linearUpwind::correction(), and NOTHING else: the
                // 0.75*linear part is carried by the implicit weights above, not here. Adding a linear
                // deferred correction on top of the blended matrix would apply that share twice.
                if (ctl_.lust) deviceScale(corr, DeviceSimpleControls::lustUpwindFrac);
                deviceAxpy(-1.0, corr, relaxSrc[kk]);
            }
            if (ctl_.nonOrth)   // -fvm::laplacian source correction: -= lapCorr(nuEff, grad(U_kk))
            {
                DeviceBuffer<scalar> lc;
                // MEASURED: this took the unlimited gradient under `grad(U) cellLimited`, and the source then differed in
                // 84,098 of 307,645 interior cells of the tutorial's coarse motorBike (JUPITER job 2641827). The gradient
                // is NOx/NOy/NOz, chosen before the loop.
                if (lapLimitedU)
                {
                    // the capped face fluxes made before the loop, a cyclic face's one-sided as interfaceAddLapCorr's
                    deviceFaceDivSource(dm, lapFfcU[kk], lc);
                    if (hasCyclic_ && lapFfcCycU[kk].size()) deviceCyclicAddToOwner(cyc_, lapFfcCycU[kk], -1.0, lc);
                }
                else
                {
                    deviceLaplacianCorr(dm, nuEff_f, NOx[kk], NOy[kk], NOz[kk], lc);
                    if (hasCyclic_) interfaceAddLapCorr(cyc_, kk, nuEff, NOx, NOy, NOz, lc);   // + cyclic-face non-orth (rotated tensor)
                    if (hasAMI_)    interfaceAddLapCorr(ami_, kk, nuEff, NOx, NOy, NOz, lc);       // + AMI-face non-orth (rotated tensor stencil)
                }
                deviceAxpy(-nonOrthRelaxU, lc, relaxSrc[kk]);
            }
            // Component kk's gradients have no reader past its two corrections above unless an interface term reads
            // every component's (cyclic, AMI). Back in the pool here, they serve the next components' assembly, and
            // the cell-field class peaks inside this loop: on boxy5 at 4.94 M cells its blocks alive in mom:sources
            // went 83 -> 71 and in mom:solve 78 -> 60, the footprint 13.869 -> 13.400 GiB (BRAE_POOL_STATS census).
            if (!hasCyclic_ && !hasAMI_)
            {
                gUx[kk].resize(0);
                gUy[kk].resize(0);
                gUz[kk].resize(0);
                gLUx[kk].resize(0);
                gLUy[kk].resize(0);
                gLUz[kk].resize(0);
                gNOx[kk].resize(0);
                gNOy[kk].resize(0);
                gNOz[kk].resize(0);
                gSx[kk].resize(0);
                gSy[kk].resize(0);
                gSz[kk].resize(0);
            }
            // constant body force (drives periodic channels) is an explicit momentum SOURCE: it must go into relaxSrc
            // so it feeds BOTH the predictor AND H()/HbyA (OF UEqn.H() includes fvOptions sources). Adding it only to
            // the predictor leaves HbyA short by rAU*g -> the corrector U = HbyA - rAU*grad(p) converges ~(1-relax) low.
            const scalar bf = (kk==0)?ctl_.bodyForce.x:(kk==1)?ctl_.bodyForce.y:ctl_.bodyForce.z;
            if (bf != 0.0) deviceAxpy(bf, dm.V, relaxSrc[kk]);   // += V*g
            if (hasFvoMom_) deviceAxpy(1.0, fvoMomSu_[kk], relaxSrc[kk]);   // == fvOptions(U): explicit momentum source Su*V
            if (por_.active) deviceFvoPorositySource(por_, kk, ctl_.nu, dm.V, Uk_[0], Uk_[1], Uk_[2], relaxSrc[kk]);  // porosity anisotropic remainder
            if (mvfActive_) deviceAxpy((kk==0?mvfFlowDir_.x:kk==1?mvfFlowDir_.y:mvfFlowDir_.z)*(mvfGradP0_ + mvfDGradP_), mvfMaskV_, relaxSrc[kk]);  // meanVelocityForce body force (OF addSup: flowDir*(gradP0+dGradP)*V)
            // actuationDisk: OF adds T*diskDir DIRECTLY to eqn.source() (= eqn -= ., opposite cf's relaxSrc convention,
            // which mirrors meanVelocityForce's eqn += Su) -> relaxSrc -= (V/Vtot)*T*diskDir (a momentum sink/turbine).
            for (std::size_t di = 0; di < adDisks_.size(); ++di)   // turbines superpose into relaxSrc
            {
                const auto& d = adDisks_[di];
                deviceAxpy(-adT[di]*(kk==0?d.diskDir.x:kk==1?d.diskDir.y:d.diskDir.z)/d.vtot, d.maskVDisk, relaxSrc[kk]);
            }
            if (rotor_.active) deviceAxpy(-1.0, *rotorF[kk], relaxSrc[kk]);   // rotorDiskSource: relaxSrc -= force (OF eqn -= force)
            if (stageDumpActive() && stageDumpFirstOnly(kk==0?"msrc0":(kk==1?"msrc1":"msrc2")))
                stageDump(std::string("stage_mSrc") + char('0'+kk), relaxSrc[kk]);   // OF UEqn.source() minus -V*grad(p)
            DeviceBuffer<scalar> s;
            deviceHadamard(s, dm.V, *gg[kk]);
            deviceScale(s,-1.0);
            deviceAxpy(1.0,relaxSrc[kk],s);   // s = -V*grad(p) + relaxSrc (incl. body force)
            // rotational cyclic deferred split (PREDICTOR only): the diag-implicit off-diagonal (ifCoeffC = ifCoeff.
            // forwardT[kk][kk]) plus this off-diagonal MIXING term reconstructs the full-rotation coupling -ifCoeff.
            // (forwardT.U[nbr])[kk] in the predictor RHS, but with a consistent (diagonal-dominant) matrix that
            // converges where OF's full-implicit limit-cycles in cf's segregated SIMPLE. Built from the U_old snapshot
            // (order-independent). H() below uses the FULL rotation on the post-solve U (OF-faithful), NOT this term.
            if (hasCyclic_ && cyc_.rotational) interfaceAddDeferredRot(cyc_, Usnap[0], Usnap[1], Usnap[2], kk, s);
            if (hasAMI_ && ami_.rotational)    interfaceAddDeferredRot(ami_, Uint[0], Uint[1], Uint[2], kk, s);
            DeviceBuffer<scalar> diagC,b;
            deviceFold(dm, mDiagR, s, iC[kk], bCb[kk], diagC, b);
            // The diagonal AFTER folding in the boundary internal coefficients -- the only form
            // comparable to OpenFOAM's fvMatrix::D(), which is diag() + addCmptAvBoundaryDiag(). The
            // pre-fold dump (stage_mDiagR) omits them, so near-wall cells could not be compared against
            // the oracle at all: every boundary-adjacent cell showed a difference that was the missing
            // term rather than a defect. Dumped per component because brae keeps the boundary diagonal
            // per component (slip/symmetry give vf_k = |n_k|, so the three differ); OF's D() is their
            // component average, which is what the comparison has to form.
            const char* mdfTag = (kk == 0) ? "mDiagFold0" : (kk == 1) ? "mDiagFold1" : "mDiagFold2";
            if (stageDumpActive() && stageDumpFirstOnly(mdfTag))
                stageDump(std::string("stage_") + mdfTag, diagC);
            // ...and the matching RHS. deviceFold produces both halves together (diagC gets the boundary
            // internalCoeffs, b gets the boundaryCoeffs), so dumping only the diagonal leaves the other
            // half of the boundary treatment unmeasurable. OF's counterpart is
            // UEqn.source() + addBoundarySource(), which the oracle dumps as stage_mSrc + stage_mBndSrc.
            const char* mbfTag = (kk == 0) ? "mRhsFold0" : (kk == 1) ? "mRhsFold1" : "mRhsFold2";
            if (stageDumpActive() && stageDumpFirstOnly(mbfTag))
                stageDump(std::string("stage_") + mbfTag, b);
            // rotational: the implicit off-diagonal for component kk is scaled by forwardT[kk][kk] (OF transformCoupleField).
            const scalar* mIfc = !hasCyclic_ ? nullptr : (cyc_.rotational ? cyc_.ifCoeffC[kk].data() : cyc_.ifCoeff.data());
            // both interfaces' off-diagonals on a mesh with both (cycAndAmi, above)
            const scalar* aIfc = !hasAMI_ ? nullptr : (ami_.rotational ? ami_.ifCoeffC[kk].data() : ami_.ifCoeff.data());
            const DeviceLduView mv = cycAndAmi
                ? deviceLduViewCyclicAmi(dm, diagC, mUp, mLo, cyc_.n, cyc_.ownCell.data(), cyc_.nbrCell.data(), mIfc,
                                         ami_.n, ami_.ownCell.data(), ami_.off.data(), ami_.nbrCell.data(), ami_.weight.data(),
                                         aIfc)
                : hasCyclic_
                ? deviceLduViewCyclic(dm,diagC,mUp,mLo, cyc_.n, cyc_.ownCell.data(), cyc_.nbrCell.data(), mIfc)
                : hasAMI_
                ? deviceLduViewAmi(dm,diagC,mUp,mLo, ami_.n, ami_.ownCell.data(), ami_.off.data(), ami_.nbrCell.data(), ami_.weight.data(),
                                   ami_.rotational ? ami_.ifCoeffC[kk].data() : ami_.ifCoeff.data())
                : deviceLduView(dm,diagC,mUp,mLo);
            // OF UEqn.H: `if (pimple.momentumPredictor()) { solve(UEqn == -fvc::grad(p)); }`. Everything
            // above this point is the matrix ASSEMBLY, which rAU/HbyA need either way; only the solve is
            // conditional. Skipping it leaves U exactly as the previous corrector left it, which is what
            // the case asked for.
            if (!ctl_.momentumPredictor) continue;
            // solve(UEqn == -grad(p)) resolves its entry by U.select(isFinalIteration()) (fvMatrix.C:1536-1541)
            ctl_.requireFinalEntry(ctl_.finalIter, ctl_.UFinalMissing, "UFinal");
            // ...and neither is a component polyMesh::solutionD() knocked out: fvMatrix<vector>::
            // solveSegregated `continue`s on every validComponents == -1 (fvMatrixSolve.C:157-164). The
            // ASSEMBLY above still runs for it, exactly as OpenFOAM's does -- H() and rAU are built from
            // the whole matrix -- and only the solve, the report line and the residual are skipped. The
            // skipped system's residual is meaningless anyway: its source and its field are both ~0, so
            // the normFactor-scaled number never leaves O(0.1) (T3A read 6.83e-01 for Uz every single
            // iteration, against 5.7e-07 for Ux at convergence).
            if (!sd_.valid(kk)) continue;
            // OF residualControl normalisation. The colour rule keeps its own on the device (below) and needs
            // this host copy only for the stage dump's residual.
            const scalar nf = (colourU_ && !stageDumpActive()) ? scalar(0) : deviceNormFactor(mv, Uk_[kk], b, ones_);
            // The PER-CELL momentum residual, r = b - A*psi, before the solve moves anything.
            //
            // The global initial residual is one number for the whole field, so it can say that brae's
            // momentum equation disagrees with OpenFOAM's converged state but never WHERE. Every defect
            // found in this port was found by splitting a residual by region -- the pitzDaily inlet, the
            // Spalding wall, turbineSiting's ground -- and on pipeCyclic the disagreement is 777x on Uy
            // against 17x on Ux, which is a shape worth being able to look at rather than infer.
            {
                const char* mrTag = (kk == 0) ? "mResid0" : (kk == 1) ? "mResid1" : "mResid2";
                if (stageDumpActive() && stageDumpFirstOnly(mrTag))
                {
                    DeviceBuffer<scalar> Apsi, r;
                    deviceAmul(mv, Uk_[kk], Apsi);
                    deviceCopy(r, b);
                    deviceAxpy(-1.0, Apsi, r);
                    stageDump(std::string("stage_") + mrTag, r);
                    stageDump(std::string("stage_") + mrTag + "_normFactor", std::vector<scalar>(1, nf));
                }
            }
            if (colourU_)
            {
                colourDiag[kk] = std::move(diagC);
                colourB[kk] = std::move(b);
                colourView[kk] = deviceLduView(dm, colourDiag[kk], mUp, mLo);
                deviceNormFactorInto(colourView[kk], Uk_[kk], colourB[kk], ones_, colourNf[kk]);
                colourComp[nColour++] = kk;
                continue;
            }
            // OF fvVectorMatrix::solveSegregated solves each U component with the `U` lduMatrix solver
            // (smoothSolver/GaussSeidel for motorBike). Route through deviceSymGaussSeidel when
            // fvSolution asks for it -- that honours the SELECTION and the stopping rule, and
            // substitutes the SWEEP: brae's is multicolour where symGaussSeidelSmoother.C is index
            // order (see device_amg.cuh for the measurement; announced by linear_solver_setup.cuh).
            // Robust on anisotropic snappy cells where Jacobi-BiCGStab under-solves the loose relTol;
            // interface LDUs keep BiCGStab.
            // The stop rule is the U entry's: its maxIter and minIter (UFinal's on the final outer corrector), as the
            // Krylov branch below and the colour rule take them. minIter is OpenFOAM's floor on the sweeps, taken even
            // when the initial residual is already under the tolerance (smoothSolver.C:159-208).
            scalar ur;
            DeviceSolverPerf uperf;
            if (ctl_.gsU && !hasCyclic_ && !hasAMI_)
            {
                const bool fixedCap = uFixedCapControl();
                ur = deviceSymGaussSeidel(mv,
                                          b,
                                          Uk_[kk],
                                          nf,
                                          tol,
                                          ctl_.uRelTol(),
                                          fixedCap ? 5000 : ctl_.uMaxIter(),
                                          &uperf,
                                          fixedCap ? 0 : ctl_.uMinIter(),
                                          /*nSweeps*/1,
                                          ctl_.gsUSym);
            }
            else
            {
                // DILU when the case asked for it. It matters most exactly where Jacobi is weakest: on a
                // boundary-layer mesh the momentum matrix is dominated by the wall-normal coupling, and a
                // diagonal preconditioner leaves the residual error in that direction for the PIMPLE
                // outer loop to amplify (see device_dilu.cuh).
                uperf = deviceJacobiBiCGStab(mv, b, Uk_[kk], nf, tol, ctl_.uRelTol(), ctl_.uMaxIter(), ctl_.bicgCheckEvery, ctl_.uMinIter(),
                                             (ctl_.diluU && dilu_.valid) ? &dilu_ : nullptr);
                ur = uperf.initialResidual;
            }
            // keep all 3 components + their final residual / nIter (OF prints Solving for Ux/Uy/Uz each iteration)
            if (kk == 0)      { res.Ux = ur; res.UxFinal = uperf.finalResidual; res.UxIters = uperf.nIterations; }
            else if (kk == 1) { res.Uy = ur; res.UyFinal = uperf.finalResidual; res.UyIters = uperf.nIterations; }
            else              { res.Uz = ur; res.UzFinal = uperf.finalResidual; res.UzIters = uperf.nIterations; }
            res.solvedU[kk] = 1;
        }
        // ...and with an interface, every component's after the loop: nothing past it reads them (the solve, the
        // boundary correction and the pressure phase read grad(p)), and they were alive through the solve for nothing.
        for (int l = 0; l < 3; ++l)
        {
            gUx[l].resize(0);
            gUy[l].resize(0);
            gUz[l].resize(0);
            gLUx[l].resize(0);
            gLUy[l].resize(0);
            gLUz[l].resize(0);
            gNOx[l].resize(0);
            gNOy[l].resize(0);
            gNOz[l].resize(0);
            gSx[l].resize(0);
            gSy[l].resize(0);
            gSz[l].resize(0);
        }
        if (nColour > 0)
        {
            // THE COLOUR RULE: the U entry's smoother under its own stop rule (tolerance, relTol, maxIter,
            // minIter, nSweeps), swept in colour order on the GPU -- announced at construction.
            detail::devicePool().phase("mom:solve");
            GSFusedComponent comps[3];
            DeviceSolverPerf fp[3];
            for (int i = 0; i < nColour; ++i)
            {
                const int k = colourComp[i];
                comps[i].A = &colourView[k];
                comps[i].b = &colourB[k];
                comps[i].psi = &Uk_[k];
                comps[i].normFactor = 1.0;
                comps[i].dNormFactor = colourNf[k].data();
            }
            if (simpleColourSwapControl() && nColour >= 2) std::swap(comps[0].psi, comps[1].psi);
            deviceColourGaussSeidelFused(nColour,
                                         comps,
                                         colouring_,
                                         tol,
                                         ctl_.uRelTol(),
                                         simpleColourMaxIter(ctl_.uMaxIter()),
                                         ctl_.uMinIter(),
                                         /*nSweeps*/1,   // the case-order path's count (decideColourRule)
                                         ctl_.gsUSym,
                                         fp);
            for (int i = 0; i < nColour; ++i)
            {
                const int k = colourComp[i];
                if (k == 0)      { res.Ux = fp[i].initialResidual; res.UxFinal = fp[i].finalResidual; res.UxIters = fp[i].nIterations; }
                else if (k == 1) { res.Uy = fp[i].initialResidual; res.UyFinal = fp[i].finalResidual; res.UyIters = fp[i].nIterations; }
                else             { res.Uz = fp[i].initialResidual; res.UzFinal = fp[i].finalResidual; res.UzIters = fp[i].nIterations; }
                res.solvedU[k] = 1;
            }
        }
        // fluxCorrectedVelocity's evaluate, the solved cells' value with the flux's normal component
        // (fluxCorrectedVelocityFvPatchVectorField.C:90-121), first: it is part of the same U.correctBoundaryConditions()
        // whose stored copies follow. fixedShearStress is still updated() and keeps the assembly's value
        if (ctl_.momentumPredictor)
        {
            updateFluxCorrectedU();
        }
        // the momentum solve's U.correctBoundaryConditions(): the freestream faces' stored value is now the
        // blend of the solved cells under the valueFraction this assembly built
        if (freestreamStored() && ctl_.momentumPredictor)
        {
            for (int k = 0; k < 3; ++k) deviceBCValue(dbU_.comp[k], Uk_[k], UbStored_[k]);
        }
        // ...and the inletOutlet faces': the blend under the valueFraction this assembly switched
        if (ioStoredU() && ctl_.momentumPredictor)
        {
            for (int k = 0; k < 3; ++k)
            {
                deviceBCValue(dbU_.comp[k], Uk_[k], UbIo_[k]);
            }
        }
        // ...and a held uniformFixedGradient or uniformMixed face, whose file value that evaluate replaces
        if (ctl_.momentumPredictor)
        {
            releaseHeldStart(0);
        }
        // ...and a coded U patch's evaluate (codedUpdate)
        if (ctl_.momentumPredictor)
        {
            codedEvaluate(0);
        }
        // meanVelocityForce CONSTRAIN -- OF meanVelocityForce::constrain (meanVelocityForce.C:246-247):
        //     gradP0_ += dGradP_;  dGradP_ = 0.0;
        // once per momentum-matrix build, AFTER addSup has already used gradP0_ + dGradP_ above (OF adds
        // the source while constructing UEqn and constrains it immediately afterwards, so the two agree).
        //
        // This is what bounds the accumulation. correct() may run several times against one matrix -- OF
        // calls it after the momentum predictor and again after U = HbyA - rAU*grad(p) -- and each call
        // OVERWRITES dGradP_, so only the last increment before this line is ever banked. Without it the
        // driving gradient compounds every corrector and the channel diverges rather than holding Ubar.
        if (mvfActive_) { mvfGradP0_ += mvfDGradP_; mvfDGradP_ = 0; }
    }

    // constrainPressure (constrainPressure.C:37-78): each fixedFluxPressure face's gradient becomes
    //     (phiHbyA_b - rho_b (Sf_b & U_b)) / (magSf_b * den_b)
    // rAtU_b the owner cell's (rAtU is calculated, from 1/A's extrapolatedCalculated). Incompressible (simpleFoam's and
    // pimpleFoam's pEqn.H, the geometricOneField overload): rho_b = 1, den_b = rAtU_b. rhoSimpleFoam (pEqn.H:12
    // constrainPressure(p, rho, U, phiHbyA, rhorAUf, MRF), pcEqn.H:16 with rhorAtU): rho_b the registered rho's patch value
    // that weighted phiHbyA (rhoBndP_), den_b = rho_b rAtU_b, since fvc::interpolate(rho*rAU) on a patch face and rhorAtU's
    // patch value are both the product's patch value. The driver refused the patch before: run without this it would keep
    // its construction-time gradient, zeroGradient under the boundary's name. Where U fixes the value the two fluxes are the
    // same number (constrainHbyA puts U_b in HbyA_b, ddtCorr is zero there), so the gradient is zero and only another U
    // condition moves it. U's patch values are the stored ones, as U.boundaryField() holds them. CONTROL
    // BRAE_CONTROL_FIXED_FLUX_PRESSURE_FROZEN=1: the file's gradient, never updated.
    void DeviceSimpleSolver::constrainPressureGradients(
        const DeviceMesh& dm,
        const DeviceBuffer<scalar>& phiHb,
        const DeviceBuffer<scalar>& rAtU)
    {
        if (dbP_.nSnGradFaces == 0)
        {
            return;
        }
        static const bool fixedFluxFrozen = std::getenv("BRAE_CONTROL_FIXED_FLUX_PRESSURE_FROZEN") != nullptr;
        // MRF.relative belongs inside constrainPressure (constrainPressure.C:70) and is not in the kernel: on a
        // rotating zone the relative flux at a wall does not cancel
        if (mrf_.active)
        {
            throw std::runtime_error(
                "brae: fixedFluxPressure together with MRF needs MRF.relative inside constrainPressure "
                "(constrainPressure.C:70), which is not ported. Refusing rather than setting the gradient from the "
                "absolute flux.");
        }
        if (compressible_ && rhoBndP_.size() != static_cast<std::size_t>(dbP_.n))
        {
            throw std::logic_error("brae: the compressible constrainPressure has no registered boundary rho (rhoBndP_)");
        }
        if (fixedFluxFrozen)
        {
            return;
        }
        DeviceBuffer<scalar> ub[3];
        for (int k = 0; k < 3; ++k)
        {
            deviceBCValue(dbU_.comp[k], Uk_[k], ub[k]);
        }
        if (freestreamStored())
        {
            const DeviceBuffer<scalar>* stored[3] = {&UbStored_[0], &UbStored_[1], &UbStored_[2]};
            deviceStoredFreestreamValues(dbU_, stored, ub);
        }
        if (ioStoredU())
        {
            const DeviceBuffer<scalar>* io[3] = {&UbIo_[0], &UbIo_[1], &UbIo_[2]};
            deviceStoredInletOutletValues(dbU_, io, ub);
        }
        DeviceBuffer<scalar> sfUBnd;
        DeviceBuffer<scalar> rAtUBnd;
        deviceBoundaryFlux(dm, ub[0], ub[1], ub[2], sfUBnd);
        deviceOwnerGather(dm, rAtU, rAtUBnd);
        if (compressible_)
        {
            DeviceBuffer<scalar> den;
            deviceHadamard(den, rhoBndP_, rAtUBnd);
            deviceConstrainPressure(dbP_, phiHb, sfUBnd, rhoBndP_.data(), den);
        }
        else
        {
            deviceConstrainPressure(dbP_, phiHb, sfUBnd, nullptr, rAtUBnd);
        }
    }

    void DeviceSimpleSolver::correctPressureVelocity(
        DeviceSimpleResidual& res,
        bool releaseMomentumMatrix)
    {
        // Put the momentum interface coefficient back before H() is built: a previous corrector's pressure
        // assembly leaves the LAPLACIAN coefficient in the same buffer (see solveMomentumPredictor).
        if (hasCyclic_ && cycIfCoeffMom_.size() == cyc_.ifCoeff.size()) deviceCopy(cyc_.ifCoeff, cycIfCoeffMom_);
        if (hasAMI_    && amiIfCoeffMom_.size() == ami_.ifCoeff.size()) deviceCopy(ami_.ifCoeff, amiIfCoeffMom_);
        // the fan's jump, as p's updateCoeffs at this corrector's assembly will compute it: from `phi` as the corrector
        // finds it (the previous corrector's, or the previous step's), before phiHbyA takes the pair's flux below
        computeFanJump();
        // CONTROL BRAE_CONTROL_FAN_JUMP_AT_TOP=1: applied here, so the SIMPLEC snGrad(p) reads it too
        static const bool fanJumpAtTop = std::getenv("BRAE_CONTROL_FAN_JUMP_AT_TOP") != nullptr;
        if (fanJumpAtTop)
        {
            applyFanJump();
        }
        const DeviceMesh& dm = dm_;
        // P0 of the pressure stage trace (BRAE_PTRACE): p as it ENTERS the pressure correction. The
        // counter advances once per SIMPLE iteration here and is read (not advanced) by the pre-limit
        // dump in rhoSimpleStep, so every stage of one iteration carries the same index.
        if (pTraceActive())
        {
            ++pTraceIt_;
            pTraceDump("P0_pEnter", pTraceIt_, dp_);
            DeviceBuffer<scalar> pb0;
            deviceBCValue(dbP_, dp_, pb0);
            pTraceDump("P0_pEnterB", pTraceIt_, pb0);
        }
        // Non-orth pressure-correction limiter (OF fv::limitedSnGrad), read by the pressure phase below: per-face caps the
        // lagged corrVec.grad(p) correction to (psi/(1-psi))*|orthogonal snGrad| on pathological high-non-orth meshes
        // (T3A: AR 3232, 43.8deg), where the once-lagged correction outruns the over-relaxed diagonal and diverges. Only
        // the pathological faces (|corr|>|orth|) are limited; well-behaved faces keep limiter==1 (full "corrected",
        // OF-accurate). psi=1.0 -> unlimited (bit-identical to the validated cases). The momentum laplacian and the closures'
        // take the same cap (lapLimit): OpenFOAM caps every laplacian the scheme names, not only the one that destabilises.
        const scalar nonOrthLimitP = std::getenv("BRAE_NONORTH_LIMIT") ? std::atof(std::getenv("BRAE_NONORTH_LIMIT")) : ctl_.nonOrthLimit;
        // The predictor's LDU view + grad-pointer array, rebuilt over the (now member) relaxed-matrix + gradient buffers
        // for the pressure-velocity phase below (H() at deviceMatrixH, and the HbyA non-orth grad term). The predictor
        // does not modify mUp/mLo/gx/gy/gz after filling them, so these are identical pointers -> identical results.
        const DeviceLduView Uview = deviceLduView(dm, mDiagR, mUp, mLo);
        DeviceBuffer<scalar>* gg[3] = { &gx, &gy, &gz };
        // OF A() = (relaxed_diag + cmptAv(internalCoeffs))/V  (fvMatrix::D() -> addCmptAvBoundaryDiag, fvMatrix::A()).
        // For component-INDEPENDENT BCs cmptAv(iC) == iC[0] (bit-identical to before). For slip/symmetry the boundary
        // diagonal is PER-COMPONENT (vf_k=|n_k|), so the SHARED rAU must use the component-AVERAGE, NOT iC[0]: iC[0]
        // misses the constrained-component diagonal (bottom symmetry iC=(0,iC_v,0): iC[0]=0 but cmptAv=iC_v/3), which
        // on high-AR cells made rAU wildly too large -> catastrophic slip blowup. Reused below as the H() cmptAv term.
        DeviceBuffer<scalar> cmptAvIC;
        if (hasCmptBC_)
        {
            deviceCopy(cmptAvIC, iC[0]);
            deviceAxpy(1.0, iC[1], cmptAvIC);
            deviceAxpy(1.0, iC[2], cmptAvIC);
            deviceScale(cmptAvIC, 1.0/3.0);
        }
        DeviceBuffer<scalar> diagA,dumb,rAU;
        deviceFold(dm,mDiagR,zeroSrc_, hasCmptBC_ ? cmptAvIC : iC[0], zeroBndU_,diagA,dumb);
        deviceReciprocalV(dm,diagA,rAU);
        // SIMPLEC: rAtU = 1/(1/rAU - H1) = V/max(A*1, 0.1*diagA) (A*1 = row sum = deviceAmul with ones). drAtU = rAtU - rAU.
        // The pressure's boundary diffusivities take rho's PATCH value, as OpenFOAM's do: `fvm::laplacian(rhorAtU, p)` with
        // rhorAtU = rho*rAtU (pcEqn.H:13), pEqn.H's fvc::interpolate(rho*rAU) and the SIMPLEC flux's
        // fvc::interpolate(rho*(rAtU - rAU)) are each rho_b times the cell's rAtU or rAU on a patch face (fvMatrix::A() and
        // H1() are extrapolatedCalculated, fvMatrix.C:1321, 1340), rho the registered rho (rhoBndP_). brae took the cell's
        // rho_c. MEASURED on squareBend (S1 of tests/rho_update_points_vs_openfoam.sh, fixedValue p outlet), every solve
        // pinned, against OpenFOAM's instrumented rhoSimpleFoam (tools/dumpPEqn) at iteration 2: the outlet's internal and
        // boundary coefficients 7.1e-04 off on every face, OpenFOAM's over brae's rho_b/rho_c within 8.5e-11 on all 400,
        // the momentum and the energy before them within 2.5e-08 (Arrhenius 6304580). CONTROL
        // BRAE_CONTROL_P_BOUNDARY_CELL_RHO=1: the cell's rho, as before.
        static const bool pBoundaryCellRho = std::getenv("BRAE_CONTROL_P_BOUNDARY_CELL_RHO") != nullptr;
        const bool pBndRegisteredRho = compressible_ && ofUpdatePoints_ && !pBoundaryCellRho
                             && rhoBndP_.size() == static_cast<std::size_t>(dbP_.n);
        DeviceBuffer<scalar> rAtU, drAtU;
        if (ctl_.consistent)
        {
            DeviceBuffer<scalar> rowSum;
            deviceAmul(hasCyclic_
                ? deviceLduViewCyclic(dm, diagA, mUp, mLo, cyc_.n, cyc_.ownCell.data(), cyc_.nbrCell.data(), cyc_.ifCoeff.data())
                : deviceLduView(dm, diagA, mUp, mLo), ones_, rowSum);
            // ...AND THE cyclicAMI INTERFACE. OF fvMatrix::H1() adds boundaryCoeffs for EVERY coupled patch:
            //     H1_ = lduMatrix::H1();  forAll(psi_.boundaryField(), patchi)
            //         if (ptf.coupled() && ptf.size()) addToInternalField(..., boundaryCoeffs_[patchi].component(0), H1_);
            // so an AMI face belongs in the row sum exactly as a cyclic face does. The line above took the
            // cyclic interface and stopped there, so on a mesh coupled ONLY by an AMI the row sum was the
            // internal faces alone and rAtU = V/max(A*1, 0.1*diagA) came out too large at every interface
            // cell -- and rAtU sets both the pressure Laplacian coefficient and the SIMPLEC flux correction,
            // so the error lands on the pressure equation, not the momentum one.
            //
            // MEASURED on the basic/simpleFoam/implicitAMI tutorial, brae seeded with OpenFOAM's own
            // converged fields: the momentum residual was 2.8e-07 -- brae's UEqn agrees, and its interface
            // off-diagonal matches OpenFOAM's boundaryCoeffs to every digit -- while the pressure residual
            // was 3.4e-02 with a continuity error of 0.128. Converged, U was 8.3e-02 from OpenFOAM with
            // SIMPLEC on and 1.8e-03 with it off, which is what named the term.
            //
            // ifCoeff, not ifCoeffC: OF takes boundaryCoeffs.component(0), and a rotational interface
            // carries its transform in updateInterfaceMatrix rather than in the coefficient, so the scalar
            // coefficient is the one H1 sums. deviceAmiAmul contributes ifCoeff[i]*sum_k w_k -- the
            // coverage-weighted row sum, which is the AMI's `1` -- matching the cyclic view's ifCoeff*1.
            if (hasAMI_) deviceAmiAmul(ami_, ones_, rowSum);
            deviceSimplecRAtU(dm, rowSum, diagA, rAtU);
            deviceCopy(drAtU, rAtU);
            deviceAxpy(-1.0, rAU, drAtU);
            // OF rhoSimpleFoam/pcEqn.H weights the SIMPLEC flux correction by density:
            //     phiHbyA += fvc::interpolate(rho*(rAtU - rAU))*fvc::snGrad(p)*magSf
            // (incompressible simpleFoam/pEqn.H has no rho and is the expression below without this).
            // The HbyA correction on the other hand is NOT weighted in either: HbyA -= (rAU - rAtU)*grad(p),
            // so only drAtU used for the FLUX is scaled -- keep an unscaled copy for that.
            if (compressible_)
            {
                DeviceBuffer<scalar> t;
                deviceHadamard(t, th_.rho, drAtU);
                deviceCopy(drAtUFlux_, t);
            }
            else deviceCopy(drAtUFlux_, drAtU);
        }
        else
            deviceCopy(rAtU, rAU);
        if (limUActive_) deviceFvoLimitVelocity(limUCells_, limUMax_, Uk_[0], Uk_[1], Uk_[2]);   // limitVelocity on the predictor U (OF fvOptions.correct) -> feeds H()/HbyA
        // slip/symmetry H() consistency term: OF UEqn.H() adds (cmptAv(iC) - iC_cmpt)*psi_cmpt per component, where
        // cmptAv = mean of the 3 boundary internalCoeffs (fvMatrix::H + addCmptAvBoundaryDiag). Zero for every
        // component-independent BC (iC_cmpt == cmptAv), nonzero ONLY for slip (per-component vf=|n_k|), it supplies
        // the HbyA<->rAU consistency that a single scalar rAU otherwise breaks at a non-axis-aligned wall.
        DeviceBuffer<scalar>& cmptAvH = cmptAvIC;   // same cmptAv(iC) already computed for the rAU diagonal above
        DeviceBuffer<scalar> HbyA[3];
        {
            DeviceBuffer<scalar> Hk[3];
            // cyclicAMI H: precompute the AMI-interpolated (rotated) neighbour U once for the vector, then H[own] -=
            // ifCoeff*UNbr[kk]/V per component (= OF UEqn.H() with the AMI weighted stencil).
            DeviceBuffer<scalar> UNx, UNy, UNz;
            if (hasAMI_) deviceAmiInterpolateVec(ami_, Uk_[0], Uk_[1], Uk_[2], UNx, UNy, UNz);
            DeviceBuffer<scalar>* UN[3] = { &UNx, &UNy, &UNz };
            for (int kk = 0; kk < 3; ++kk)
            {
                // OF's H() carries the SAME per-component correction as A(): bdDiag = cmptAv(iC) -
                // iC[kk], zero only while the three agree. Keyed on hasCmptBC_ with the fold above --
                // a wedge or a directionMixed piov needs it exactly as a slip patch does.
                DeviceBuffer<scalar> bdH;
                if (hasCmptBC_)
                {
                    deviceCopy(bdH, cmptAvH);
                    deviceAxpy(-1.0, iC[kk], bdH);
                }
                deviceMatrixH(Uview, dm, Uk_[kk], relaxSrc[kk], hasCmptBC_ ? bdH : zeroBndU_, bCb[kk], Hk[kk]);
                if (hasCyclic_ && !cyc_.rotational) interfaceAddH(cyc_, Uk_[kk], dm.V, Hk[kk]);   // translational off-diag
                if (hasAMI_) interfaceAddH(ami_, *UN[kk], dm.V, Hk[kk]);
            }
            // rotational cyclic H: the FULL rotation -ifCoeff.(forwardT.U[nbr])[kk] on the POST-solve U, evaluated once
            // for the whole vector (matches OF UEqn.H(), which re-evaluates patchNeighbourField from the new U). The
            // deferred mixing fed only the PREDICTOR; H is the exact full-rotation explicit coupling, consistent across
            // components, so HbyA/phiHbyA carry the true rotated neighbour momentum, not a per-component-stale value.
            if (hasCyclic_ && cyc_.rotational) deviceCyclicAddHRot(cyc_, Uk_[0], Uk_[1], Uk_[2], dm.V, Hk[0], Hk[1], Hk[2]);
            // fvMatrix<Type>::H() ends by replacing every knocked-out component with Zero (fvMatrix.C,
            // the validComponents loop) -- AFTER lduMatrix::H, the boundary source and
            // correctBoundaryConditions. Here that means after the coupled-interface contributions too:
            // a 2D case may carry cyclic or AMI patches, and zeroing inside deviceMatrixH (which is
            // where the V2 step does it, having no interfaces) would let interfaceAddH put the
            // component back. Without this HbyA_z is round-off nonzero and, once the z solve stops
            // holding it down, the z map amplifies it ~1.15 per iteration.
            for (int kk = 0; kk < 3; ++kk)
                if (!sd_.valid(kk))
                    cudaCheck(cudaMemsetAsync(Hk[kk].data(), 0, static_cast<std::size_t>(nC_) * sizeof(scalar),
                                              cudaStreamPerThread),
                              "H knocked-out component");
            for (int kk = 0; kk < 3; ++kk)
                deviceHadamard(HbyA[kk], rAU, Hk[kk]);
        }
        DeviceBuffer<scalar> phiHi;
        deviceVectorFlux(dm, HbyA[0], HbyA[1], HbyA[2], phiHi);   // flux of the ORIGINAL HbyA
        // The momentum matrix's off-diagonals and its source have no reader from here to the next assembly: H() and
        // SIMPLEC's row sum, above, were the last (Uview names them and is not read below). Back in the pool before
        // the pressure solve, they serve its temporaries instead of the next phase's. Only a caller that assembles
        // again before its next H() asks: pimpleStep's next corrector re-reads them.
        if (releaseMomentumMatrix)
        {
            mUp.resize(0);
            mLo.resize(0);
            for (int kk = 0; kk < 3; ++kk)
            {
                relaxSrc[kk].resize(0);
            }
        }
        // Phase 0 stage harness: the MOMENTUM stage's outputs, at the same point OF's pcEqn.H writes them
        // (rAU/rAtU/HbyA constructed, flux taken, nothing from the pressure step applied yet).
        if (stageDumpActive() && stageDumpFirstOnly("momentum"))
        {
            stageDump("stage_rAU", rAU);
            stageDump("stage_rAtU", ctl_.consistent ? rAtU : rAU);
            stageDump3("stage_HbyA", HbyA[0], HbyA[1], HbyA[2]);
            stageDump("stage_fluxHbyA", phiHi);   // fvc::flux(HbyA), BEFORE the interpolate(rho) weighting
        }
        if (hasCyclic_)
        {
            if (cyc_.rotational) deviceCyclicFluxRot(cyc_, HbyA[0], HbyA[1], HbyA[2]);   // rotate the neighbour HbyA
            else interfaceFlux(cyc_, HbyA[0], HbyA[1], HbyA[2]);   // cyclic-face phiHbyA = interp(HbyA).Sf -> cyc_.phi
        }
        if (hasAMI_) interfaceFlux(ami_, HbyA[0], HbyA[1], HbyA[2]);   // AMI-face phiHbyA = (w*HbyA[own]+(1-w)*interp(HbyA[nbr])).Sf
        // Stage harness: phiHbyA ON the interface. This is the one quantity neither code writes per face, and
        // it is where a coupling defect shows up as a number rather than as a downstream symptom.
        if ((hasAMI_ || hasCyclic_) && stageDumpActive() && stageDumpFirstOnly("amiPhiHbyA"))
        {
            if (hasAMI_)
            {
                stageDump("stage_ami_phiHbyA", ami_.phi);
                stageDump("stage_ami_ifCoeffP", ami_.ifCoeff);   // the PRESSURE (laplacian) off-diagonal
            }
            if (hasCyclic_) stageDump("stage_cyc_ifCoeffP", cyc_.ifCoeff);
            // ...and the CYCLIC faces. These live outside both the internal-face array and the
            // DeviceBoundary, so neither existing dump sees them -- which is exactly why a stage
            // comparison showed div(phiHbyA) wrong on the interface cells while every dumped input
            // looked fine. An undumped quantity is an untested one.
            if (hasCyclic_) stageDump("stage_cyc_phiHbyA", cyc_.phi);
            stageDump("stage_ami_HbyAx", HbyA[0]);
            stageDump("stage_ami_HbyAy", HbyA[1]);
            stageDump("stage_ami_rAU", rAU);
            if (hasCyclic_) stageDump("stage_cyc_phi", cyc_.phi);
        }
        // OF's U.correctBoundaryConditions() -- which solve() runs at the end of the momentum predictor
        // and pEqn.H runs again after the velocity correction. It matters for a WEDGE because its value
        // is the ROTATED cell velocity: brae holds that as a mixed refValue computed from U, so a
        // refValue left over from before the predictor is a value for the wrong U. The error is
        // d*(U_old - U_new) with d = 0.5*(1 - cos 2th) ~ 1.9e-3, which on movingCone's first step (U
        // starting from zero) put a spurious 4e-11 through every one of the 1900 wedge faces -- summing
        // to a leak the pressure equation answered with an equal, entirely fictitious inflow at `left`.
        if (hasWedge_) deviceUpdateWedge(dbU_, Uk_[0], Uk_[1], Uk_[2]);
        // ...and a SYMMETRY patch for the same reason: its mixed refValue is the slip projection of
        // the cell velocity at the time it was built, and it was built at the top of the momentum
        // predictor. On a plane whose normal is not an axis the blend with the solved U_c is a value
        // for the wrong velocity: n.U_b = sum_k n_k(1-|n_k|) dU_k instead of OpenFOAM's exact zero.
        // Nothing in the pressure stage reads it (HbyA_b is projected afresh below), but the closures
        // do, after the corrector -- item 13; tests/legacy_symmetry_refresh.sh.
        if (hasSym_) deviceUpdateSymmetry(dbU_, Uk_[0], Uk_[1], Uk_[2]);
        // ...and pressureInletOutletVelocity, on pimpleStep and step(): that evaluate re-runs the patch's updateCoeffs
        // (pressureInletOutletVelocityFvPatchVectorField.C:170-183) on the flux as it stands and the SOLVED cells, so an
        // inflow face holds n(n.U_c) of the new U. brae's mixed refValue still held n(n.U_c) of the cells before the
        // solve. On an axis-aligned inlet the normal component is zeroGradient and the value comes out right anyway; on a
        // tilted one every component blends the old cells with the new, and the total pressure assembled next reads it.
        // Only where that solve ran, i.e. before the FIRST pressure corrector: OpenFOAM's later correctors start from the
        // U.correctBoundaryConditions() of the corrector before them (pEqn.H), which pimpleStep already runs after each
        // corrector. Re-evaluating at every corrector gives the same values there but hid that later call from its gate:
        // BRAE_CONTROL_PIOV_ASSEMBLY_ONLY read 1.1e-10 instead of 6.7e-05 (Arrhenius 5796581).
        //   BRAE_CONTROL_PIOV_NO_SOLVE_EVAL=1  a gate's control, deliberately wrong: not re-evaluated here
        static const bool piovNoSolveEval = std::getenv("BRAE_CONTROL_PIOV_NO_SOLVE_EVAL") != nullptr;
        if (hasPiov_ && ofUpdatePoints_ && !piovNoSolveEval && ctl_.innerCorrector == 0 && ctl_.momentumPredictor)
        {
            deviceUpdatePressureInletOutletVelocity(dbU_, phiBnd_, Uk_[0], Uk_[1], Uk_[2], /*directionMixed=*/true);
        }
        DeviceBuffer<scalar> hxb,hyb,hzb;
        deviceBCValue(dbU_.comp[0],HbyA[0],hxb);
        deviceBCValue(dbU_.comp[1],HbyA[1],hyb);
        deviceBCValue(dbU_.comp[2],HbyA[2],hzb);
        // ...and on a wedge the value is HbyA's OWN rotated cell value: the blend above went through a
        // refValue built from U, which is a different field. OF's H() inherits psi's BC types and rotates
        // itself, so this is what pEqn.H's fvc::flux(HbyA) sees on the wedge planes -- and it makes that
        // flux identically zero, as the constraint requires.
        if (hasWedge_) deviceWedgeFaceValue(dbU_, HbyA[0], HbyA[1], HbyA[2], hxb, hyb, hzb);
        // constrainHbyA at mixed velocity faces (OF resets phiHbyA_b = U_b.Sf at fixesValue patches): use U_b not HbyA_b.
        if (hasMixed_) deviceConstrainMixedHbyA(dbU_, Uk_[0], Uk_[1], Uk_[2], hxb, hyb, hzb);
        // ...and those are U's STORED patch values (constrainHbyA.C:58-69, HbyAbf[patchi] = U.boundaryField()[patchi]), what
        // the last evaluate left, not the cells re-blended with the valueFraction the momentum assembly has just rebuilt.
        // The two agree once a momentum solve has evaluated U; with momentumPredictor off nothing has at the first corrector,
        // so OpenFOAM's HbyA_b is the previous step's evaluate (at step 1 the file's value) while the re-blend used the new
        // valueFraction: airFoil2D under pimpleFoam, 6.9e-05 (p) at step 1 and 2.7e-04 at step 2; 2.2e-06 with the stored
        // values, as with the predictor (Arrhenius 5855633). CONTROL BRAE_CONTROL_FREESTREAM_HBYA_REBLEND=1: the re-blend
        static const bool hbyaReblend = std::getenv("BRAE_CONTROL_FREESTREAM_HBYA_REBLEND") != nullptr;
        if (hasMixed_ && freestreamStored() && !hbyaReblend)
        {
            const DeviceBuffer<scalar>* stored[3] = {&UbStored_[0], &UbStored_[1], &UbStored_[2]};
            DeviceBuffer<scalar> hb3[3];
            deviceCopy(hb3[0], hxb);
            deviceCopy(hb3[1], hyb);
            deviceCopy(hb3[2], hzb);
            deviceStoredFreestreamValues(dbU_, stored, hb3);
            deviceCopy(hxb, hb3[0]);
            deviceCopy(hyb, hb3[1]);
            deviceCopy(hzb, hb3[2]);
        }
        // ...and the reverse at inletOutlet, which OF marks assignable and therefore does NOT constrain:
        // HbyA_b there is the zero-gradient value it was born with, NOT the clamped inlet velocity. The
        // evaluation above went through U's descriptor, which on a BACKFLOW face returns inletValue (0),
        // so phiHbyA_b would be zero on exactly the faces where OF lets the flux through. Measured on
        // pimpleFoam/RAS/TJunction, whose outlet1 reverses at step 2: p in the boundary-adjacent cell was
        // 0.54 low and the backflow velocity 3x OF's (U L2 1.0e-01).
        if (hasInletOutletU_)
        {
            DeviceBuffer<scalar> ex, ey, ez;
            deviceBCValue(dbExtrap_, HbyA[0], ex);
            deviceBCValue(dbExtrap_, HbyA[1], ey);
            deviceBCValue(dbExtrap_, HbyA[2], ez);
            deviceExtrapolateIOHbyA(dbU_, ex, ey, ez, hxb, hyb, hzb);
        }
        // ...and at pressureInletOutletVelocity, assignable as well (pressureInletOutletVelocityFvPatchVectorField.H:162):
        // HbyA_b is rAU*UEqn.H()'s own, extrapolatedCalculated (fvMatrix.C H() and A()), i.e. the CELL value. Through U's
        // per-component descriptor it was d_k*ref_k + (1 - d_k)*HbyA_c: on an axis-aligned face that differs only in the
        // tangential components, which carry no flux; on a tilted face phiHbyA_b differs. pimpleStep and step() only.
        //   BRAE_CONTROL_PIOV_HBYA_DESCRIPTOR=1  a gate's control, deliberately wrong: HbyA_b through U's descriptor
        static const bool piovHbyADescriptor = std::getenv("BRAE_CONTROL_PIOV_HBYA_DESCRIPTOR") != nullptr;
        if (hasPiov_ && ofUpdatePoints_ && !piovHbyADescriptor)
        {
            DeviceBuffer<scalar> cx;
            DeviceBuffer<scalar> cy;
            DeviceBuffer<scalar> cz;
            deviceGatherPatchInternal(dbU_.comp[0], HbyA[0], cx);
            deviceGatherPatchInternal(dbU_.comp[0], HbyA[1], cy);
            deviceGatherPatchInternal(dbU_.comp[0], HbyA[2], cz);
            deviceSelectPiovHbyA(dbU_, cx, cy, cz, hxb, hyb, hzb);
        }
        // slip/symmetry: OF constrainHbyA sets HbyA_b = U_b (= U.boundaryField, the slipped velocity) at every
        // non-assignable patch, NOT the projected HbyA. Project the cell U (HbyA_b = U_c - n(n.U_c) = U_b), matching
        // OF byte-for-byte and the mixed path above (both use U_b). Wall flux is still exactly 0 (normal removed).
        if (hasSym_) deviceConstrainSymmetryHbyA(dbU_, Uk_[0], Uk_[1], Uk_[2], hxb, hyb, hzb);
        // ...and at fixedGradient, assignable too (fvPatchField.H:193, which fixedGradientFvPatchField.H does not
        // override, so constrainHbyA.C:56-69 leaves it): HbyA_b is rAU*UEqn.H()'s own extrapolated cell value
        // (fvMatrix.C:1321, :1335-1340), not the cell plus gradient/deltaCoeffs U's descriptor gave above, which put
        // g/deltaCoeffs*Sf more on every face of phiHbyA. MEASURED on the bc_rows channel's outlet (U fixedGradient
        // (2 0 0), 0.05 m cells, p fixedValue 0): p 0.205 (simpleFoam) and 0.397 (pimpleFoam) from OpenFOAM at step 20, a
        // near-uniform 0.25 offset set at the outlet column (Arrhenius 6698956); on rhoSimpleFoam's (gradient (4 0 0))
        // iteration 1 was U 1.2e-04 and the outlet flux 8.7e-05 from OpenFOAM (Arrhenius 6704680). Every driver on this
        // solver takes it, rhoSimpleFoam included.
        // CONTROL BRAE_CONTROL_FIXED_GRADIENT_HBYA_DESCRIPTOR=1: through U's descriptor, as before.
        static const bool fgHbyADescriptor = std::getenv("BRAE_CONTROL_FIXED_GRADIENT_HBYA_DESCRIPTOR") != nullptr;
        if (hasFixedGradientU_ && !fgHbyADescriptor)
        {
            DeviceBuffer<scalar>* hb[3] = {&hxb, &hyb, &hzb};
            for (int k = 0; k < 3; ++k)
            {
                DeviceBuffer<scalar> c;
                deviceGatherPatchInternal(dbU_.comp[k], HbyA[k], c);
                const int n = static_cast<int>(hb[k]->size());
                takeMaskedK<<<nBlocks(n), TPB>>>(
                    n,
                    fgHbyAMaskU_.data(),
                    c.data(),
                    hb[k]->data());
                cudaCheck(cudaGetLastError(), "fixedGradient HbyA");
            }
        }
        // ...and at directionMixed, which is not assignable (directionMixedFvPatchField.H:133), so constrainHbyA.C:56-69 takes
        // U_b on every component: on a component the descriptor gave HbyA_c + refGrad/deltaCoeffs for, U_c + refGrad/deltaCoeffs.
        // U_b is what the last evaluate left, which on this solver's points is the cells' blend as they stand. MEASURED on the
        // bc rows' outlet arm (y held, x free) through the descriptor: p 9.8e-03 (simpleFoam), 8.3e-03 (pimpleFoam), U 8.4e-05
        // (rhoSimpleFoam) from OpenFOAM at step 20; the inlet arm, whose free components carry no flux, cannot see it
        // (Arrhenius 6740599). CONTROL BRAE_CONTROL_DIRECTION_MIXED_HBYA_DESCRIPTOR=1: through U's descriptor
        static const bool dmixHbyADescriptor = std::getenv("BRAE_CONTROL_DIRECTION_MIXED_HBYA_DESCRIPTOR") != nullptr;
        if (hasDirectionMixedU_ && !dmixHbyADescriptor)
        {
            DeviceBuffer<scalar>* hb[3] = {&hxb, &hyb, &hzb};
            for (int k = 0; k < 3; ++k)
            {
                DeviceBuffer<scalar> ub;
                deviceBCValue(dbU_.comp[k], Uk_[k], ub);
                const int n = static_cast<int>(hb[k]->size());
                takeMaskedK<<<nBlocks(n), TPB>>>(
                    n,
                    dmixFaceU_.data(),
                    ub.data(),
                    hb[k]->data());
                cudaCheck(cudaGetLastError(), "directionMixed HbyA");
            }
        }
        // ...and at permeableAlphaPressureInletOutletVelocity, assignable as well (its .H:185 overrides mixed's false, so
        // constrainHbyA.C:56-69 leaves it): HbyA_b is rAU*UEqn.H()'s extrapolated cell value, not the U_b the mixed rule
        // above took. MEASURED on the bc_rows permeable rows at step 20, under this control: simpleFoam 3.6, pimpleFoam
        // 1.5e-02, rhoSimpleFoam 0.72 from OpenFOAM (Arrhenius 6710996; see updatePermeableU for the rows without it).
        // CONTROL BRAE_CONTROL_PERMEABLE_U_HBYA_U=1: U_b, as before.
        static const bool permHbyAU = std::getenv("BRAE_CONTROL_PERMEABLE_U_HBYA_U") != nullptr;
        if (hasPermeableU_ && !permHbyAU)
        {
            DeviceBuffer<scalar>* hb[3] = {&hxb, &hyb, &hzb};
            for (int k = 0; k < 3; ++k)
            {
                DeviceBuffer<scalar> c;
                deviceGatherPatchInternal(dbU_.comp[k], HbyA[k], c);
                const int n = static_cast<int>(hb[k]->size());
                takeMaskedK<<<nBlocks(n), TPB>>>(
                    n,
                    permMaskU_.data(),
                    c.data(),
                    hb[k]->data());
                cudaCheck(cudaGetLastError(), "permeable HbyA");
            }
        }
        // ...and at the pressure-driven velocity inlets, every kind assignable (pressureInletVelocityFvPatchVectorField.H:155
        // and the others'), so constrainHbyA.C:56-69 leaves rAU*UEqn.H()'s extrapolated cell value there too.
        // CONTROL BRAE_CONTROL_PRESSURE_FLUX_U_HBYA_U=1: U_b, as the mixed rule above leaves it.
        static const bool pfHbyAU = std::getenv("BRAE_CONTROL_PRESSURE_FLUX_U_HBYA_U") != nullptr;
        if (hasPressureFluxU_ && !pfHbyAU)
        {
            DeviceBuffer<scalar>* hb[3] = {&hxb, &hyb, &hzb};
            for (int k = 0; k < 3; ++k)
            {
                DeviceBuffer<scalar> c;
                deviceGatherPatchInternal(dbU_.comp[k], HbyA[k], c);
                const int n = static_cast<int>(hb[k]->size());
                takeMaskedK<<<nBlocks(n), TPB>>>(
                    n,
                    pfMaskU_.data(),
                    c.data(),
                    hb[k]->data());
                cudaCheck(cudaGetLastError(), "pressure-flux HbyA");
            }
        }
        // ...and at fluxCorrectedVelocity, a zeroGradient and assignable (fvPatchField.H's default), so constrainHbyA.C:56-69
        // leaves rAU*UEqn.H()'s extrapolated cell value there; the descriptor would hand U's stored value (ioFresh).
        if (hasFluxCorrectedU_)
        {
            DeviceBuffer<scalar>* hb[3] = {&hxb, &hyb, &hzb};
            for (int k = 0; k < 3; ++k)
            {
                DeviceBuffer<scalar> c;
                deviceGatherPatchInternal(dbU_.comp[k], HbyA[k], c);
                const int n = static_cast<int>(hb[k]->size());
                takeMaskedK<<<nBlocks(n), TPB>>>(
                    n,
                    fcMaskU_.data(),
                    c.data(),
                    hb[k]->data());
                cudaCheck(cudaGetLastError(), "fluxCorrectedVelocity HbyA");
            }
        }
        // ...and at fixedFluxExtrapolatedPressure on p where U fixes its value: constrainHbyA asks for that type and leaves
        // rAU*UEqn.H()'s extrapolated cell value (constrainHbyA.C:56-67), so constrainPressure's gradient carries the cells'
        // HbyA flux through the face where fixedFluxPressure's carries U_b's. MEASURED by the bc_rows premise (OpenFOAM
        // against itself with fixedFluxPressure on the channel's walls): p 9.4e-03 simpleFoam, 1.1e-02 pimpleFoam, U 4.3e-04
        // rhoSimpleFoam apart at step 20 (local, 2026-12-15). CONTROL BRAE_CONTROL_FFEP_HBYA_U=1 (constrainHbyATakesU)
        if (hasFfepP_)
        {
            DeviceBuffer<scalar>* hb[3] = {&hxb, &hyb, &hzb};
            for (int k = 0; k < 3; ++k)
            {
                DeviceBuffer<scalar> c;
                deviceGatherPatchInternal(dbU_.comp[k], HbyA[k], c);
                const int n = static_cast<int>(hb[k]->size());
                takeMaskedK<<<nBlocks(n), TPB>>>(
                    n,
                    ffepMaskP_.data(),
                    c.data(),
                    hb[k]->data());
                cudaCheck(cudaGetLastError(), "fixedFluxExtrapolatedPressure HbyA");
            }
        }
        if (stageDumpActive() && stageDumpFirstOnly("HbyAb")) stageDump3("stage_HbyAb", hxb, hyb, hzb);
        DeviceBuffer<scalar> phiHb;
        deviceBoundaryFlux(dm,hxb,hyb,hzb,phiHb);
        // ---- fvc::ddtCorr, pEqn.H line 2 ----------------------------------------------------------
        //     if (pimple.ddtCorr()) phiHbyA += MRF.zeroFilter(fvc::interpolate(rAU)*fvc::ddtCorr(U, phi, Uf));
        //
        // brae had no ddtCorr at all. It is a ~1% correction on almost every internal face (measured on
        // pimpleFoam/RAS/oscillatingInletACMI2D: 3.5% of the peak flux, 0.31% rms, on 20924 of 21464
        // faces), and it was the entire difference between agreeing with OpenFOAM to 1.5e-03 and to
        // 1.1e-02 on that case once the cyclicACMI defects were out of the way.
        //
        // IT IS NOT AN INTERFACE TERM. OF zeroes its coefficient on every cyclicAMI patch, so a coupled
        // face gets nothing from it in either code -- which is why chasing the ACMI flux profile kept
        // landing on the inlet instead of the interface.
        //
        // Uf: IMPLEMENTED, and not here. pimpleFoam passes fvc::ddtCorr(U, phi, Uf), which dispatches to
        // the Uf form on a dynamic mesh -- phiCorr uses (Sf & Uf.oldTime()), the CURRENT face areas
        // against the OLD face velocity, in place of the stored phi.oldTime(). brae supplies that by
        // BUILDING phiOldInt_/phiOldBnd_ from Uf.oldTime() whenever Uf is active (see the ufActive_
        // block in moveMesh's old-field aging), so the kernel below needs no Uf argument and this term
        // is already the moving-mesh form. Leaving the old "deliberately not implemented" note here sent
        // a later audit hunting a defect that had already been fixed a thousand lines away.
        if (ddtCorr_ && ddtScheme_ != DdtScheme::steadyState && deltaT_ > 0
            && phiOldInt_.size() == phiHi.size())
        {
            // backward's fvc::ddtCorr. Transcribed from backwardDdtScheme::fvcDdtPhiCorr and
            // ::fvcDdtUfCorr, which are algebraically the same term -- they differ only in whether the
            // old flux is phi.oldTime() or (Sf & Uf.oldTime()), and brae already builds phiOld from Uf
            // on a moving mesh, so one code path serves both. 13 of OpenFOAM's 35 pimpleFoam tutorials
            // select `backward`, and brae omitted this term for every one of them.
            const bool backwardCorr = (ddtScheme_ == DdtScheme::backward)
                                   && ddtCoeffs(ddtScheme_, deltaT_, deltaT0_, ocCoeff_, cnWarm_).coefft00 > scalar(0)
                                   && phiOld2Int_.size() == phiOldInt_.size()
                                   && Uold2_[0].size() == Uold_[0].size();
            // backward on its first step takes EULER's correction, as OpenFOAM computes it: backwardDdtScheme::deltaT0_(vf)
            // is GREAT while runTime.timeIndex() < 2 (backwardDdtScheme.C:62-71), so fvcDdtPhiCorr's coefft0 is 1 and its
            // coefft00 about 1e-36, and the term is ddtCouplingCoeff*rDeltaT*(phi.oldTime() - (Sf & interpolate(U.oldTime())))
            // (.C:738-776). It vanishes from a start whose phi is flux(U) and is the whole first-step correction from one
            // whose phi is not: a 3-D step started from simpleFoam's flux at iteration 50, p 1.2 at step 1 with none
            // applied, 2.3e-07 under Euler (Arrhenius 5829990). The time index is the run's global one (uniform/time's index
            // plus the steps taken), so a restart's first step keeps backward's own form (the branch below).
            // CONTROL BRAE_CONTROL_BACKWARD_FIRST_NO_DDTCORR=1: no correction on that step, as before
            static const bool backwardFirstNoCorr = std::getenv("BRAE_CONTROL_BACKWARD_FIRST_NO_DDTCORR") != nullptr;
            const auto backwardEulerCorr = [this](bool control)
            {
                if (control)
                {
                    return false;
                }
                if (timeIndex_ < 0)
                {
                    throw std::runtime_error("brae: backward's fvc::ddtCorr on a step without a second old level depends on "
                                             "the run's time index, which the driver did not set (setTimeIndex)");
                }
                return timeIndex_ < 2;
            };
            // CONTROL BRAE_CONTROL_CN_NO_DDTCORR=1: CrankNicolson's correction omitted, as before
            static const bool cnNoCorr = std::getenv("BRAE_CONTROL_CN_NO_DDTCORR") != nullptr;
            // CONTROL BRAE_CONTROL_CN_UF_DDTCORR_OMITTED=1: CrankNicolson's correction omitted on a moving mesh, as before
            static const bool cnUfOmitted = std::getenv("BRAE_CONTROL_CN_UF_DDTCORR_OMITTED") != nullptr;
            // On a mesh with a coupled pair the correction runs on every face, as OpenFOAM's: fvcDdtPhiCoeff zeroes the coupling
            // coefficient where U fixes its value and on isA<cyclicAMIFvPatch> (ddtScheme.C:174-185), which a plain cyclicAMI
            // and a cyclicPeriodicAMI are (cyclicAMIFvPatch.C:42-48) and a cyclic is not. brae omitted it on EVERY face of
            // such a mesh, the internal ones included. CONTROL BRAE_CONTROL_CN_PAIR_OMITTED=1: omitted so, as before.
            // On a moving mesh a plain cyclicAMI's term is zero as on a static one (ddtCouplingCoeff zeroes every cyclicAMI
            // patch, moving or not), so a rotor inside one runs (tests/pimple_solid_body_ddt_vs_openfoam.sh, RS). A rotational
            // cyclic takes it with the neighbour's vectors turned (tests/pimple_rotational_cyclic_ddtcorr_vs_openfoam.sh), and
            // a moving mesh with a cyclic takes fvcDdtUfCorr's form there with the pair's own ddtCorrDdt0(Uf) (below;
            // tests/pimple_moving_cyclic_vs_openfoam.sh). Still refused by name: a cyclicACMI (its coefficient is not
            // zeroed, cyclicACMIFvPatch.H:55-58, and its masked areas are not ported here).
            static const bool cnPairOmitted = std::getenv("BRAE_CONTROL_CN_PAIR_OMITTED") != nullptr;
            const bool cnPair = hasCyclic_ || hasAMI_;
            if (ddtScheme_ == DdtScheme::CrankNicolson && cnPair && !cnPairOmitted && !cnNoCorr)
            {
                // CONTROLS BRAE_CONTROL_CN_MOVING_AMI_REFUSED=1: a moving mesh with a cyclicAMI refused, as before;
                // BRAE_CONTROL_CN_MOVING_CYCLIC_REFUSED=1: with a cyclic, as before
                static const bool cnMovingAmiRefused = std::getenv("BRAE_CONTROL_CN_MOVING_AMI_REFUSED") != nullptr;
                static const bool cnMovingCycRefused = std::getenv("BRAE_CONTROL_CN_MOVING_CYCLIC_REFUSED") != nullptr;
                if (ufActive_ && ((hasCyclic_ && cnMovingCycRefused) || (hasAMI_ && cnMovingAmiRefused)))
                {
                    throw std::runtime_error(
                        "brae: PIMPLE/ddtCorr under CrankNicolson on a moving mesh with a cyclic pair. Its correction "
                        "(CrankNicolsonDdtScheme::fvcDdtUfCorr) reads the pair's face velocity two time levels back, which "
                        "brae does not carry; refused rather than apply another form.");
                }
                if (amiHasAcmi_)
                {
                    throw std::runtime_error(
                        "brae: PIMPLE/ddtCorr under CrankNicolson across a cyclicACMI. OpenFOAM applies it on the "
                        "cyclicACMI's faces (ddtScheme.C:174-185 zeroes a cyclicAMI's only), which is not ported; refused "
                        "rather than apply another form.");
                }
            }
            if (ddtScheme_ == DdtScheme::CrankNicolson && ((ufActive_ && cnUfOmitted) || (cnPair && cnPairOmitted) || cnNoCorr))
            {
                if (!ddtCorrNoticed_)
                {
                    ddtCorrNoticed_ = true;
                    noticeIgnored("PIMPLE/ddtCorr",
                                  "CrankNicolson's fvc::ddtCorr is omitted on every face (a CONTROL is set)");
                }
            }
            else if (ddtScheme_ == DdtScheme::CrankNicolson)
            {
                // CrankNicolson's fvc::ddtCorr, CrankNicolsonDdtScheme::fvcDdtPhiCorr (.C:1262-1320): with ddt0 =
                // ddtCorrDdt0(U) and dphidt0 = ddtCorrDdt0(phi), two DDt0Fields of its own,
                //     ddtCouplingCoeff*((rDtCoef*phi_o + offCentre(dphidt0)) - (Sf & interpolate(rDtCoef*U_o + offCentre(ddt0))))
                // Each field is created zero on the first step that asks (ddt0_, .C:102-165, startTimeIndex that step) and
                // evaluated once a step after it (evaluate, .C:170-180): ddt0 = rDtCoef0*(old - oldOld) - offCentre(ddt0),
                // rDtCoef = coef/deltaT and rDtCoef0 = coef0/deltaT0, coef 1 + ocCoeff after the start step and coef0 after
                // the one following it, else 1 (.C:184-226); offCentre multiplies by ocCoeff below 1 (.C:249-260). U's old-old
                // level exists from the first step (fvmDdt asks for it unconditionally), phi's is created at the first
                // evaluation as a copy of phi.oldTime() -- so dphidt0 starts from (phi_o - phi_o). brae omitted the term:
                // pimpleFoam/RAS/pitzDaily at CrankNicolson 0.9, p 2.3 from OpenFOAM at step 2, 31 by step 4; 5e-11 with
                // ddtCorr off in both codes (Arrhenius 5865234).
                if (timeIndex_ < 0)
                {
                    throw std::runtime_error("brae: CrankNicolson's fvc::ddtCorr depends on the run's time index, which the "
                                             "driver did not set (setTimeIndex)");
                }
                const long n = timeIndex_;
                const scalar oc = ocCoeff_;
                const scalar w0 = (oc < scalar(1)) ? oc : scalar(1);   // offCentre_
                // U.oldTime()'s and U.oldTime().oldTime()'s patch values are the STORED ones, as under Euler and backward
                // (below): ddt0's boundary is rDtCoef0*(U_0 - U_0_0) - offCentre(ddt0) on the fields' own patch values
                // (GeometricField arithmetic), and interpolate(rDtCoef*U_0 + offCentre(ddt0)) takes the sum's patch values
                // as they are. Re-blended through U's descriptor as it stands, a wedge's took a refValue rebuilt from the NEW
                // U. CONTROL BRAE_CONTROL_DDTCORR_OLD_BOUNDARY_REDERIVED=1: both levels re-blended, as before;
                // BRAE_CONTROL_DDTCORR_OLDOLD_BOUNDARY_REDERIVED=1: the old-old level alone
                static const bool cnOldRederived = std::getenv("BRAE_CONTROL_DDTCORR_OLD_BOUNDARY_REDERIVED") != nullptr;
                static const bool cnOldOldRederived =
                    std::getenv("BRAE_CONTROL_DDTCORR_OLDOLD_BOUNDARY_REDERIVED") != nullptr;
                const auto stored = [this](DeviceBuffer<scalar>& out, const DeviceBuffer<scalar>& level,
                                           const DeviceBuffer<scalar>& cells, int k, bool rederived, const char* what)
                {
                    if (rederived)
                    {
                        deviceBCValue(dbU_.comp[k], cells, out);
                    }
                    else if (level.size() == static_cast<std::size_t>(dbU_.comp[k].n))
                    {
                        deviceCopy(out, level);
                    }
                    else
                    {
                        throw std::runtime_error(std::string("brae: CrankNicolson's fvc::ddtCorr reached before the ") + what
                                                 + " patch values of U were taken (advanceTime)");
                    }
                };
                DeviceBuffer<scalar> ub[3];
                for (int k = 0; k < 3; ++k)
                {
                    stored(ub[k], UbOld_[k], Uold_[k], k, cnOldRederived, "old-time");
                }
                const auto zeros = [](DeviceBuffer<scalar>& b, std::size_t size)
                {
                    b.copyFrom(std::vector<scalar>(size, scalar(0)));
                };
                // ddt0 = rDtCoef0*(o - oo) - offCentre(ddt0), the difference taken first as OpenFOAM does: scaling o and oo apart
                // left 3e-17 on an inlet whose flux does not change, where OpenFOAM's is 0
                const auto update = [w0](DeviceBuffer<scalar>& d0, scalar rDtCoef0, const DeviceBuffer<scalar>& o,
                                         const DeviceBuffer<scalar>& oo)
                {
                    DeviceBuffer<scalar> diff;
                    deviceCopy(diff, o);
                    deviceAxpy(scalar(-1), oo, diff);
                    deviceScale(d0, -w0);
                    deviceAxpy(rDtCoef0, diff, d0);
                };
                // On a moving mesh pimpleFoam's fvc::ddtCorr(U, phi, Uf) takes CrankNicolsonDdtScheme::fvcDdtUfCorr
                // (.C:1199-1258): the face velocity's own DDt0Field, ddtCorrDdt0(Uf) = rDtCoef0*(Uf_0 - Uf_0_0) -
                // offCentre(ddtCorrDdt0(Uf)), in place of phi's, and Sf & (rDtCoef*Uf_0 + offCentre(ddtCorrDdt0(Uf))) on the
                // CURRENT areas in place of rDtCoef*phi_0 + offCentre(ddtCorrDdt0(phi)). Uf's old-old level is created at the
                // first evaluation as a copy of Uf_0, as phi's is (or read with Uf_0 at a restart). brae omitted the term on
                // a moving mesh, with a notice.
                if (cnCorrStart_ == -1)   // not created (a restart that read them holds -2)
                {
                    for (int k = 0; k < 3; ++k)
                    {
                        zeros(cnCorrDdt0U_[k], Uold_[k].size());
                        zeros(cnCorrDdt0Ub_[k], ub[k].size());
                    }
                    cnCorrUf_ = ufActive_;
                    if (cnCorrUf_)
                    {
                        for (int k = 0; k < 3; ++k)
                        {
                            zeros(cnCorrDUfdt0Int_[k], UfOldInt_[k].size());
                            zeros(cnCorrDUfdt0Bnd_[k], UfOldBnd_[k].size());
                            // ...and its cyclic patch values, created zero with the rest
                            if (hasCyclic_)
                            {
                                zeros(cnCorrDUfdt0Cyc_[k], UfOldCyc_[k].size());
                            }
                        }
                        // CONTROL BRAE_CONTROL_CN_AMI_PAIR_APPLIED=1 on a moving mesh: the cyclicAMI's term applied (below)
                        // with its ddtCorrDdt0(phi) held zero, where OpenFOAM's coefficient zeroes it
                        if (std::getenv("BRAE_CONTROL_CN_AMI_PAIR_APPLIED") != nullptr)
                        {
                            zeros(cnCorrDphidt0Ami_, amiPhiOld_.size());
                        }
                    }
                    else
                    {
                        zeros(cnCorrDphidt0Int_, phiOldInt_.size());
                        zeros(cnCorrDphidt0Bnd_, phiOldBnd_.size());
                        // ...and on the pair's faces, which the boundary layout skips: ddtCorrDdt0(phi)'s cyclic and cyclicAMI
                        // patch values, created zero with the rest
                        zeros(cnCorrDphidt0Cyc_, cycPhiOld_.size());
                        zeros(cnCorrDphidt0Ami_, amiPhiOld_.size());
                    }
                    cnCorrStart_ = n;
                    cnCorrEvaluated_ = n;
                }
                else if (cnCorrEvaluated_ != n)
                {
                    const scalar rDtCoef0 = ((n > cnCorrStart_ + 1) ? scalar(1) + oc : scalar(1)) / deltaT0_;
                    for (int k = 0; k < 3; ++k)
                    {
                        DeviceBuffer<scalar> ub2;
                        stored(ub2, UbOld2_[k], Uold2_[k], k, cnOldRederived || cnOldOldRederived, "old-old");
                        update(cnCorrDdt0U_[k], rDtCoef0, Uold_[k], Uold2_[k]);
                        update(cnCorrDdt0Ub_[k], rDtCoef0, ub[k], ub2);
                    }
                    if (cnCorrUf_)
                    {
                        // Uf's old-old level does not exist yet (no Uf_0 read, no evaluation before): created now as a copy
                        const bool firstEvaluation = (cnUfOld2At_ < 0) && !cnUfOldReadKept();
                        if (cnUfOld2At_ < 0)
                        {
                            cnUfOld2At_ = n;
                        }
                        // the pair's faces on the same clock, from the pair's Uf_0 and Uf_0_0 (UfOldCyc_, UfOld2Cyc_, aged in
                        // advanceTime as the internal faces' are). CONTROL BRAE_CONTROL_CN_MOVING_PAIR_DUFDT0_ZERO=1: held at
                        // its creation's zero
                        static const bool pairDUfZero = std::getenv("BRAE_CONTROL_CN_MOVING_PAIR_DUFDT0_ZERO") != nullptr;
                        for (int k = 0; k < 3; ++k)
                        {
                            update(cnCorrDUfdt0Int_[k], rDtCoef0, UfOldInt_[k], firstEvaluation ? UfOldInt_[k] : UfOld2Int_[k]);
                            update(cnCorrDUfdt0Bnd_[k], rDtCoef0, UfOldBnd_[k], firstEvaluation ? UfOldBnd_[k] : UfOld2Bnd_[k]);
                            if (hasCyclic_ && !pairDUfZero)
                            {
                                if (cnCorrDUfdt0Cyc_[k].size() != UfOldCyc_[k].size()
                                    || (!firstEvaluation && UfOld2Cyc_[k].size() != UfOldCyc_[k].size()))
                                {
                                    throw std::runtime_error("brae: CrankNicolson's fvc::ddtCorr on a moving cyclic pair whose "
                                                             "face velocity levels were not taken (advanceTime)");
                                }
                                update(cnCorrDUfdt0Cyc_[k], rDtCoef0, UfOldCyc_[k],
                                       firstEvaluation ? UfOldCyc_[k] : UfOld2Cyc_[k]);
                            }
                        }
                    }
                    else
                    {
                        // phi's old-old level does not exist yet (no phi_0 read, no evaluation before): created now as a copy
                        const bool firstEvaluation = (cnPhiOld2At_ < 0);
                        if (firstEvaluation)
                        {
                            cnPhiOld2At_ = n;
                        }
                        update(cnCorrDphidt0Int_, rDtCoef0, phiOldInt_, firstEvaluation ? phiOldInt_ : phiOld2Int_);
                        update(cnCorrDphidt0Bnd_, rDtCoef0, phiOldBnd_, firstEvaluation ? phiOldBnd_ : phiOld2Bnd_);
                        // the pair's faces on the same clock. cycPhiOld2_ and amiPhiOld2_ are aged in advanceTime from the
                        // first step on, so at the first evaluation they hold the step before phi's old-old level existed:
                        // the old level is the copy OpenFOAM makes (GeometricField::oldTime). CONTROL
                        // BRAE_CONTROL_CN_PAIR_AGED_OLDOLD=1: the aged level at the first evaluation too
                        static const bool pairAged = std::getenv("BRAE_CONTROL_CN_PAIR_AGED_OLDOLD") != nullptr;
                        const bool pairFirst = firstEvaluation && !pairAged;
                        // CONTROL BRAE_CONTROL_CN_PAIR_PHI0_UNREAD=1 (setOldLevelsRestart): a restart that left the start's
                        // phi_0 pair values unread has no old-old flux on the pair at its first evaluation and takes the old
                        // one, where it would otherwise refuse
                        static const bool pairPhi0Unread = std::getenv("BRAE_CONTROL_CN_PAIR_PHI0_UNREAD") != nullptr;
                        if (cnCorrDphidt0Cyc_.size() && cnCorrDphidt0Cyc_.size() == cycPhiOld_.size())
                        {
                            const bool cycOld2 = cycPhiOld2_.size() == cycPhiOld_.size();
                            if (!pairFirst && !cycOld2 && !pairPhi0Unread)
                            {
                                throw std::runtime_error("brae: CrankNicolson's fvc::ddtCorr on a cyclic pair with no old-old "
                                                         "flux on the pair");
                            }
                            update(cnCorrDphidt0Cyc_, rDtCoef0, cycPhiOld_, (pairFirst || !cycOld2) ? cycPhiOld_ : cycPhiOld2_);
                        }
                        if (cnCorrDphidt0Ami_.size() && cnCorrDphidt0Ami_.size() == amiPhiOld_.size())
                        {
                            const bool amiOld2 = amiPhiOld2_.size() == amiPhiOld_.size();
                            if (!pairFirst && !amiOld2 && !pairPhi0Unread)
                            {
                                throw std::runtime_error("brae: CrankNicolson's fvc::ddtCorr on a cyclicAMI with no old-old "
                                                         "flux on the pair");
                            }
                            update(cnCorrDphidt0Ami_, rDtCoef0, amiPhiOld_, (pairFirst || !amiOld2) ? amiPhiOld_ : amiPhiOld2_);
                        }
                    }
                    cnCorrEvaluated_ = n;
                }
                if (cnCorrUf_ != ufActive_)
                {
                    throw std::runtime_error("brae: CrankNicolson's fvc::ddtCorr was created on a static mesh that has since moved "
                                             "(or the reverse): its DDt0Fields are phi's where OpenFOAM's are Uf's, which is not "
                                             "ported");
                }
                // the face velocity's ddt0 on the CURRENT areas (Sf & offCentre(ddtCorrDdt0(Uf))), formed at each call as
                // phi_0 = Sf & Uf_0 is (oldFluxesFromFaceVelocity)
                DeviceBuffer<scalar> dUfInt, dUfBnd;
                if (cnCorrUf_)
                {
                    deviceDotSf(dm.nInternalFaces, nullptr, dm.Sfx, dm.Sfy, dm.Sfz,
                                cnCorrDUfdt0Int_[0], cnCorrDUfdt0Int_[1], cnCorrDUfdt0Int_[2], dUfInt);
                    deviceDotSf(dm.nBndFaces, dm.bndGFace.data(), dm.Sfx, dm.Sfy, dm.Sfz,
                                cnCorrDUfdt0Bnd_[0], cnCorrDUfdt0Bnd_[1], cnCorrDUfdt0Bnd_[2], dUfBnd);
                }
                const DeviceBuffer<scalar>& dphiInt = cnCorrUf_ ? dUfInt : cnCorrDphidt0Int_;
                const DeviceBuffer<scalar>& dphiBnd = cnCorrUf_ ? dUfBnd : cnCorrDphidt0Bnd_;
                const scalar rDtCoef = ((n > cnCorrStart_) ? scalar(1) + oc : scalar(1)) / deltaT_;
                DeviceBuffer<scalar> fUoInt, fUoBnd, f0Int, f0Bnd, rAUfDdt, rAUbDdt;
                deviceVectorFlux(dm, Uold_[0], Uold_[1], Uold_[2], fUoInt);
                deviceBoundaryFlux(dm, ub[0], ub[1], ub[2], fUoBnd);
                deviceVectorFlux(dm, cnCorrDdt0U_[0], cnCorrDdt0U_[1], cnCorrDdt0U_[2], f0Int);
                deviceBoundaryFlux(dm, cnCorrDdt0Ub_[0], cnCorrDdt0Ub_[1], cnCorrDdt0Ub_[2], f0Bnd);
                deviceInterpolate(dm, rAU, rAUfDdt);
                deviceBCValue(dbExtrap_, rAU, rAUbDdt);
                // the corrected quantity, rDtCoef included, so the kernel's own factor is 1
                DeviceBuffer<scalar> effInt, effBnd;
                deviceCopy(effInt, phiOldInt_);
                deviceScale(effInt, rDtCoef);
                deviceAxpy(w0, dphiInt, effInt);
                deviceAxpy(-rDtCoef, fUoInt, effInt);
                deviceAxpy(-w0, f0Int, effInt);
                deviceCopy(effBnd, phiOldBnd_);
                deviceScale(effBnd, rDtCoef);
                deviceAxpy(w0, dphiBnd, effBnd);
                deviceAxpy(-rDtCoef, fUoBnd, effBnd);
                deviceAxpy(-w0, f0Bnd, effBnd);
                deviceDdtCorrFlux(dm.nInternalFaces, phiOldInt_, phiOldBnd_, fUoInt, fUoBnd, rAUfDdt, rAUbDdt,
                                  ddtCorrBndMask_, scalar(1), phiHi, phiHb, &effInt, &effBnd);
                // ...and across a cyclic pair, the same form on the pair's own levels: phi.oldTime() and flux(U.oldTime())
                // (cycPhiOld_, cycFluxUold_, advanceTime), ddtCorrDdt0(phi)'s pair values, and the flux of ddtCorrDdt0(U) across
                // the pair, which takes the neighbour's cells as dotInterpolate's patchNeighbourField does
                // (surfaceInterpolationScheme.C:284-292), turned by forwardT on a rotational pair (cyclicFvPatchField.C:131-160)
                // as flux(U.oldTime()) is; interpolate(rAU) is the pair's weighted value. A plain cyclicAMI takes none (its
                // coefficient is zero). CONTROLS BRAE_CONTROL_CN_CYCLIC_PAIR_OMITTED=1: the pair's term omitted, the internal
                // faces' kept; BRAE_CONTROL_CN_CYCLIC_EULER_FORM=1: Euler's form across the pair;
                // BRAE_CONTROL_ROTATIONAL_PAIR_DDT0U_UNROTATED=1: ddtCorrDdt0(U)'s neighbour vector unturned
                static const bool cnCycOmitted = std::getenv("BRAE_CONTROL_CN_CYCLIC_PAIR_OMITTED") != nullptr;
                static const bool cnCycEuler = std::getenv("BRAE_CONTROL_CN_CYCLIC_EULER_FORM") != nullptr;
                static const bool ddt0UUnrotated = std::getenv("BRAE_CONTROL_ROTATIONAL_PAIR_DDT0U_UNROTATED") != nullptr;
                if (hasCyclic_ && cyc_.phi.size() && !cnCycOmitted)
                {
                    // on a moving mesh the pair's ddt0 is Sf & ddtCorrDdt0(Uf) on its current areas, as the internal faces'
                    // is, and cycPhiOld_ is Sf & Uf_0 there (oldFluxesFromFaceVelocity)
                    const std::size_t nCyc = cyc_.phi.size();
                    const bool pairD0Sized = cnCorrUf_ ? cnCorrDUfdt0Cyc_[0].size() == nCyc : cnCorrDphidt0Cyc_.size() == nCyc;
                    if (!pairD0Sized || cycPhiOld_.size() != nCyc || cycFluxUold_.size() != nCyc)
                    {
                        throw std::runtime_error("brae: CrankNicolson's fvc::ddtCorr reached a cyclic pair whose old levels "
                                                 "were not taken (advanceTime)");
                    }
                    DeviceBuffer<scalar> dUfCyc;
                    if (cnCorrUf_)
                    {
                        deviceDotSf(cyc_.n, nullptr, cyc_.Sfx, cyc_.Sfy, cyc_.Sfz,
                                    cnCorrDUfdt0Cyc_[0], cnCorrDUfdt0Cyc_[1], cnCorrDUfdt0Cyc_[2], dUfCyc);
                    }
                    const DeviceBuffer<scalar>& dphiCyc = cnCorrUf_ ? dUfCyc : cnCorrDphidt0Cyc_;
                    DeviceBuffer<scalar> rAUfCyc, f0Cyc, effCyc, noIntCyc;
                    deviceCyclicFaceValue(cyc_, rAU, rAUfCyc);
                    if (cyc_.rotational && !ddt0UUnrotated)
                    {
                        deviceCyclicFluxRotTo(cyc_, cnCorrDdt0U_[0], cnCorrDdt0U_[1], cnCorrDdt0U_[2], f0Cyc);
                    }
                    else
                    {
                        deviceCyclicFluxTo(cyc_, cnCorrDdt0U_[0], cnCorrDdt0U_[1], cnCorrDdt0U_[2], f0Cyc);
                    }
                    const scalar rDtCyc = cnCycEuler ? scalar(1)/deltaT_ : rDtCoef;
                    const scalar w0Cyc = cnCycEuler ? scalar(0) : w0;
                    deviceCopy(effCyc, cycPhiOld_);
                    deviceScale(effCyc, rDtCyc);
                    deviceAxpy(w0Cyc, dphiCyc, effCyc);
                    deviceAxpy(-rDtCyc, cycFluxUold_, effCyc);
                    deviceAxpy(-w0Cyc, f0Cyc, effCyc);
                    if (ddtCorrIfOnes_.size() != cyc_.phi.size())
                    {
                        ddtCorrIfOnes_.copyFrom(std::vector<scalar>(cyc_.phi.size(), scalar(1)));
                    }
                    deviceDdtCorrFlux(0, noIntCyc, cycPhiOld_, noIntCyc, cycFluxUold_, noIntCyc, rAUfCyc, ddtCorrIfOnes_,
                                      scalar(1), noIntCyc, cyc_.phi, nullptr, &effCyc);
                }
                // CONTROL BRAE_CONTROL_CN_AMI_PAIR_APPLIED=1: the same form across a plain cyclicAMI, whose coefficient
                // OpenFOAM zeroes
                static const bool cnAmiApplied = std::getenv("BRAE_CONTROL_CN_AMI_PAIR_APPLIED") != nullptr;
                if (cnAmiApplied && hasAMI_ && ami_.phi.size() && cnCorrDphidt0Ami_.size() == ami_.phi.size()
                    && amiPhiOld_.size() == ami_.phi.size() && amiFluxUold_.size() == ami_.phi.size())
                {
                    DeviceBuffer<scalar> rAUfAmi, f0Ami, effAmi, noIntAmi, saved;
                    deviceAmiFaceValue(ami_, rAU, rAUfAmi);
                    deviceCopy(saved, ami_.phi);
                    interfaceFlux(ami_, cnCorrDdt0U_[0], cnCorrDdt0U_[1], cnCorrDdt0U_[2]);
                    deviceCopy(f0Ami, ami_.phi);
                    deviceCopy(ami_.phi, saved);
                    deviceCopy(effAmi, amiPhiOld_);
                    deviceScale(effAmi, rDtCoef);
                    deviceAxpy(w0, cnCorrDphidt0Ami_, effAmi);
                    deviceAxpy(-rDtCoef, amiFluxUold_, effAmi);
                    deviceAxpy(-w0, f0Ami, effAmi);
                    if (ddtCorrIfOnes_.size() != ami_.phi.size())
                    {
                        ddtCorrIfOnes_.copyFrom(std::vector<scalar>(ami_.phi.size(), scalar(1)));
                    }
                    deviceDdtCorrFlux(0, noIntAmi, amiPhiOld_, noIntAmi, amiFluxUold_, noIntAmi, rAUfAmi, ddtCorrIfOnes_,
                                      scalar(1), noIntAmi, ami_.phi, nullptr, &effAmi);
                }
            }
            else if (ddtScheme_ != DdtScheme::Euler && !backwardCorr && !backwardEulerCorr(backwardFirstNoCorr))
            {
                // backward without a second old level on a step whose time index is 2 or more: a restart's first step.
                // OpenFOAM's form there is backward's, with the U_0 and phi_0 it read (or copies of the old levels), and
                // brae reads neither yet. Nothing is applied, as before.
            }
            else
            {
                DeviceBuffer<scalar> fUoInt, fUoBnd, rAUfDdt, rAUbDdt;
                deviceVectorFlux(dm, Uold_[0], Uold_[1], Uold_[2], fUoInt);   // interpolate(U_old) & Sf
                // ...and on the boundary U.oldTime()'s patch values (EulerDdtScheme.C fvcDdtUfCorr/fvcDdtPhiCorr:
                // fvc::dotInterpolate(Sf, U.oldTime())), the ones stored when the old level was taken (advanceTime), not the old
                // cells re-blended through U's descriptor as it stands. A wedge's refValue is rebuilt from the NEW U at every
                // evaluate, so from the second outer corrector on the re-blend gave the wedge faces a normal velocity: on
                // movingCone under adjustableRunTime 1.2e-16 to 2.5e-16 of ddtCorr flux through faces where OpenFOAM's is
                // round-off (1e-19), once the coefficient opened on the second or third step without a move, and p 1.5e-3 off
                // OpenFOAM's. CONTROL BRAE_CONTROL_DDTCORR_OLD_BOUNDARY_REDERIVED=1: re-blended, as before (under backward
                // with the old-old level's, both as before; see below)
                static const bool oldBoundaryRederived = std::getenv("BRAE_CONTROL_DDTCORR_OLD_BOUNDARY_REDERIVED") != nullptr;
                DeviceBuffer<scalar> uob[3];
                for (int kk = 0; kk < 3; ++kk)
                {
                    if (oldBoundaryRederived)
                    {
                        deviceBCValue(dbU_.comp[kk], Uold_[kk], uob[kk]);
                    }
                    else if (UbOld_[kk].size() == static_cast<std::size_t>(dbU_.comp[kk].n))
                    {
                        deviceCopy(uob[kk], UbOld_[kk]);
                    }
                    else
                    {
                        throw std::runtime_error("brae: fvc::ddtCorr reached before the step's old-time patch values of U were "
                                                 "taken (advanceTime)");
                    }
                }
                deviceBoundaryFlux(dm, uob[0], uob[1], uob[2], fUoBnd);
                deviceInterpolate(dm, rAU, rAUfDdt);        // fvc::interpolate(rAU) -- rAU, not rAtU
                deviceBCValue(dbExtrap_, rAU, rAUbDdt);     // adjacent-cell value on the boundary
                // Stage harness: the correction ALONE, as pre/post pairs, so it can be differenced against
                // OpenFOAM's own fvc::interpolate(rAU)*fvc::ddtCorr without unpicking it from phiHbyA.
                const bool dumpDdt = stageDumpActive() && stageDumpFirstOnly("ddtCorr");
                if (dumpDdt) { stageDump("stage_ddtCorr_pre", phiHi); stageDump("stage_ddtCorr_preB", phiHb); }
                // backward's fvcDdtUfCorr (backwardDdtScheme.C): the corrected quantity is
                //     (coefft0*phi_o - coefft00*phi_oo) - (coefft0*fluxU_o - coefft00*fluxU_oo)
                // while the coupling coefficient stays on the SINGLE old level. coefft0/coefft00 are the
                // same pair the implicit ddt source already uses, rebuilt here from the same ddtCoeffs() call.
                DeviceBuffer<scalar> effInt, effBnd, fUo2Int, fUo2Bnd;
                if (backwardCorr)
                {
                    deviceVectorFlux(dm, Uold2_[0], Uold2_[1], Uold2_[2], fUo2Int);
                    // The old-old level's patch values are STORED too: dotInterpolate(Sf, coefft0*U.oldTime() -
                    // coefft00*U.oldTime().oldTime()) (backwardDdtScheme.C:766-771) reads U_0_0's own patch values, those
                    // U_0 held when advanceTime aged it (UbOld2_). Re-blended through U's descriptor as it stands, a wedge's
                    // took a refValue rebuilt from the NEW U while the old level's was stored: on movingCone with a static
                    // mesh under backward, 2.9e-1 at step 2 and 1.0e+1 at step 3 against OpenFOAM (both levels re-blended,
                    // as before the old level was stored: 4.2e-4, 1.1e-2). CONTROL BRAE_CONTROL_DDTCORR_OLDOLD_BOUNDARY_
                    // REDERIVED=1: this level re-blended alone; BRAE_CONTROL_DDTCORR_OLD_BOUNDARY_REDERIVED=1 re-blends both
                    static const bool oldOldRederived =
                        std::getenv("BRAE_CONTROL_DDTCORR_OLDOLD_BOUNDARY_REDERIVED") != nullptr;
                    DeviceBuffer<scalar> u2b[3];
                    for (int k = 0; k < 3; ++k)
                    {
                        if (oldBoundaryRederived || oldOldRederived)
                        {
                            deviceBCValue(dbU_.comp[k], Uold2_[k], u2b[k]);
                        }
                        else if (UbOld2_[k].size() == static_cast<std::size_t>(dbU_.comp[k].n))
                        {
                            deviceCopy(u2b[k], UbOld2_[k]);
                        }
                        else
                        {
                            throw std::runtime_error("brae: backward's fvc::ddtCorr reached before the old-old patch values "
                                                     "of U were taken (advanceTime)");
                        }
                    }
                    deviceBoundaryFlux(dm, u2b[0], u2b[1], u2b[2], fUo2Bnd);
                    const DdtCoeffs dc = ddtCoeffs(ddtScheme_, deltaT_, deltaT0_, ocCoeff_, cnWarm_);
                    const scalar c0 = dc.coefft0, c00 = dc.coefft00;
                    deviceCopy(effInt, phiOldInt_);   deviceScale(effInt, c0);
                    deviceAxpy(-c00, phiOld2Int_, effInt);
                    deviceAxpy(-c0,  fUoInt,      effInt);
                    deviceAxpy(+c00, fUo2Int,     effInt);
                    deviceCopy(effBnd, phiOldBnd_);   deviceScale(effBnd, c0);
                    deviceAxpy(-c00, phiOld2Bnd_, effBnd);
                    deviceAxpy(-c0,  fUoBnd,      effBnd);
                    deviceAxpy(+c00, fUo2Bnd,     effBnd);
                }
                deviceDdtCorrFlux(dm.nInternalFaces, phiOldInt_, phiOldBnd_, fUoInt, fUoBnd,
                                  rAUfDdt, rAUbDdt, ddtCorrBndMask_, scalar(1)/deltaT_, phiHi, phiHb,
                                  backwardCorr ? &effInt : nullptr, backwardCorr ? &effBnd : nullptr);
                // ...and on the interface. See the note on amiPhiOld_ for why this is the one coupled
                // place OF keeps the correction. deviceDdtCorrFlux's boundary sweep is elementwise, so
                // it serves here with an all-ones mask and no internal part.
                DeviceBuffer<scalar> noInt;
                auto ifDdtCorr = [&](const DeviceBuffer<scalar>& phiOld, const DeviceBuffer<scalar>& fUo,
                                     const DeviceBuffer<scalar>& rAUface, DeviceBuffer<scalar>& phi,
                                     const DeviceBuffer<scalar>* mask)
                {
                    if (phi.size() == 0 || phiOld.size() != phi.size() || fUo.size() != phi.size()) return;
                    if (ddtCorrIfOnes_.size() != phi.size())
                        ddtCorrIfOnes_.copyFrom(std::vector<scalar>(phi.size(), scalar(1)));
                    deviceDdtCorrFlux(0, noInt, phiOld, noInt, fUo, noInt, rAUface,
                                      mask && mask->size() == phi.size() ? *mask : ddtCorrIfOnes_, scalar(1)/deltaT_, noInt, phi);
                };
                // ...on a cyclicACMI's faces only: fvcDdtPhiCoeff zeroes the coupling coefficient on isA<cyclicAMIFvPatch>
                // (ddtScheme.C:175-184), which a cyclicACMIFvPatch is not (it derives from coupledFvPatch), so the note on
                // amiPhiOld_ holds -- but the correction was applied on every face of the interface, a plain cyclicAMI's
                // too: pimpleFoam/RAS/rotatingFanInRoom run laminar on a static mesh had p 4.2e-02 from OpenFOAM's at step
                // 2, and 1.3e-03 with `ddtCorr no` in both codes (Arrhenius 5960641). amiDdtMask_ is 1 on an ACMI's faces
                // and 0 on a plain cyclicAMI's. CONTROL BRAE_CONTROL_AMI_DDTCORR_APPLIED=1: every face, as before.
                static const bool amiDdtApplied = std::getenv("BRAE_CONTROL_AMI_DDTCORR_APPLIED") != nullptr;
                if (hasAMI_)
                {
                    DeviceBuffer<scalar> rAUfAmi;
                    deviceAmiFaceValue(ami_, rAU, rAUfAmi);       // fvc::interpolate(rAU) on the interface
                    if (dumpDdt) stageDump("stage_ddtCorr_amiPre", ami_.phi);
                    ifDdtCorr(amiPhiOld_, amiFluxUold_, rAUfAmi, ami_.phi, amiDdtApplied ? nullptr : &amiDdtMask_);
                    if (dumpDdt) stageDump("stage_ddtCorr_amiPost", ami_.phi);
                }
                // ...and across a CYCLIC pair, where OpenFOAM's coefficient is the internal faces' own: fvcDdtPhiCoeff
                // zeroes it on a patch whose U fixesValue and on a cyclicAMI only (ddtScheme.C:175-184), and a cyclic's U
                // does not fix its value. phi.oldTime() and flux(U.oldTime()) on the pair are built in advanceTime
                // (cycPhiOld_, cycFluxUold_; from Uf.oldTime() on a moving mesh); interpolate(rAU) is the pair's
                // weighted value. Both were built and never applied: on RAS/TJunctionFan with p a plain cyclic, U was
                // 5.4e-02 from OpenFOAM's at step 2, and within 2.1e-10 with `ddtCorr no` in both codes (Arrhenius
                // 5893993). CONTROL BRAE_CONTROL_CYCLIC_DDTCORR_OMITTED=1: omitted, as before.
                //
                // UNDER `backward`, from its second step, the pair takes backward's own form, as the internal faces do:
                // (coefft0*phi_o - coefft00*phi_oo) - (Sf & interpolate(coefft0*U_o - coefft00*U_oo)) with the coefficient
                // on the single old level (backwardDdtScheme.C:738-776); the pair's second levels (cycPhiOld2_,
                // cycFluxUold2_) are aged in advanceTime. On its first step it takes Euler's form, as the internal faces
                // do (deltaT0_ GREAT while the time index is below 2). It was refused at every step: periodicPlaneChannel
                // as shipped (backward, cyclic both ways) did not run. On a moving mesh the pair's levels are the face
                // velocity's, Sf & Uf.oldTime() and Sf & Uf.oldTime().oldTime() on the current areas
                // (oldFluxesFromFaceVelocity, UfOld2Cyc_), as backwardDdtScheme::fvcDdtUfCorr reads them on every face; it
                // was refused by name there. Still refused: a restart whose first step has no second level on the pair.
                // CONTROLS BRAE_CONTROL_CYCLIC_BACKWARD_EULER_FORM=1: Euler's form across the pair at every step;
                // BRAE_CONTROL_BACKWARD_MOVING_CYCLIC_REFUSED=1: a moving mesh refused, as before.
                static const bool cycDdtOmitted = std::getenv("BRAE_CONTROL_CYCLIC_DDTCORR_OMITTED") != nullptr;
                static const bool cycBackwardEulerForm = std::getenv("BRAE_CONTROL_CYCLIC_BACKWARD_EULER_FORM") != nullptr;
                static const bool backwardMovingRefused = std::getenv("BRAE_CONTROL_BACKWARD_MOVING_CYCLIC_REFUSED") != nullptr;
                if (hasCyclic_ && !cycDdtOmitted)
                {
                    DeviceBuffer<scalar> rAUfCyc;
                    deviceCyclicFaceValue(cyc_, rAU, rAUfCyc);    // fvc::interpolate(rAU) on the pair
                    if (backwardCorr && !cycBackwardEulerForm)
                    {
                        if (ufActive_ && backwardMovingRefused)
                        {
                            throw std::runtime_error(
                                "brae: PIMPLE/ddtCorr under `backward` across a cyclic pair on a moving mesh. backward's "
                                "correction reads the pair's face velocity two time levels back (backwardDdtScheme.C, "
                                "fvcDdtUfCorr), which brae does not carry; refused rather than apply another form.");
                        }
                        if (ufActive_ && UfOld2Cyc_[0].size() != static_cast<std::size_t>(cyc_.n))
                        {
                            throw std::runtime_error(
                                "brae: PIMPLE/ddtCorr under `backward` across a cyclic pair on a moving mesh, on a step with "
                                "no second old level of the face velocity on the pair; refused rather than apply another "
                                "form.");
                        }
                        if (cycPhiOld2_.size() != cycPhiOld_.size() || cycFluxUold2_.size() != cycFluxUold_.size())
                        {
                            throw std::runtime_error(
                                "brae: PIMPLE/ddtCorr under `backward` across a cyclic pair on a step with no second old "
                                "level on the pair (a restart's first step); refused rather than apply another form.");
                        }
                        const DdtCoeffs dc = ddtCoeffs(ddtScheme_, deltaT_, deltaT0_, ocCoeff_, cnWarm_);
                        DeviceBuffer<scalar> eff;
                        deviceCopy(eff, cycPhiOld_);
                        deviceScale(eff, dc.coefft0);
                        deviceAxpy(-dc.coefft00, cycPhiOld2_, eff);
                        deviceAxpy(-dc.coefft0, cycFluxUold_, eff);
                        deviceAxpy(+dc.coefft00, cycFluxUold2_, eff);
                        if (ddtCorrIfOnes_.size() != cyc_.phi.size())
                        {
                            ddtCorrIfOnes_.copyFrom(std::vector<scalar>(cyc_.phi.size(), scalar(1)));
                        }
                        deviceDdtCorrFlux(0, noInt, cycPhiOld_, noInt, cycFluxUold_, noInt, rAUfCyc, ddtCorrIfOnes_,
                                          scalar(1)/deltaT_, noInt, cyc_.phi, nullptr, &eff);
                    }
                    else
                    {
                        ifDdtCorr(cycPhiOld_, cycFluxUold_, rAUfCyc, cyc_.phi, nullptr);
                    }
                }
                if (dumpDdt)
                {
                    stageDump("stage_ddtCorr_post", phiHi);
                    stageDump("stage_ddtCorr_postB", phiHb);
                    stageDump("stage_ddtCorr_phiOld", phiOldInt_);
                    stageDump("stage_ddtCorr_fluxUold", fUoInt);
                    stageDump("stage_ddtCorr_rAUf", rAUfDdt);
                }
            }
        }
        // OF pcEqn.H line 1: `rho = thermo.rho();` -- the SIMPLEC/transonic path REFRESHES the solver's
        // rho at the TOP, before phiHbyA is built, and again at the bottom. pEqn.H (subsonic) does NOT:
        // it only assigns rho at the end. Counted directly in the two files: pcEqn.H has the statement in
        // its first three lines, pEqn.H has none.
        //
        // brae had no top-of-file refresh on either path, so phiHbyA was weighted with the PREVIOUS
        // iteration's rho. That was masked while thermo.correct() happened to overwrite rho mid-iteration;
        // separating the solver and thermo densities exposed it. Measured on squareBend at iteration 1 with
        // every linear system at machine tolerance: HbyA exact to 7.5e-07 but phiHbyA 1.68e-02 -- the only
        // quantity that would not come down with solver tolerance.
        if (ctl_.consistent) deviceThermoRho(th_, dp_, tc_, th_.rho);
        // ...and rho's BOUNDARY with them: `rho = thermo.rho()` is GeometricField::operator=, patch values included, so on
        // rhoSimpleStep's points the registered rho_b is thermo's from here to the tail. Three readers take it: the phiHbyA
        // weighting below, the transonic phid, and the flowRateInletVelocity that U.correctBoundaryConditions() re-evaluates
        // after the correction (flowRateInletVelocityFvPatchVectorField.C:210-220). A heRhoThermo's thermo.rho() is the rho_
        // its EEqn's thermo.correct() made (rhoBndEEqn_); a psiThermo's is p_b psi_b, the current p_b and the T_b thermo.correct()
        // left. brae kept the previous tail's. MEASURED on squareBend (S1 of tests/rho_update_points_vs_openfoam.sh), every solve
        // pinned: with the previous tail's rho_b, p 2.2e-02 and nut 1.9e-02 from OpenFOAM at iteration 2; with this, p below
        // 2.6e-04 and nut 6.8e-03, the rest of the gap then the inlet U written from the assembly (Arrhenius 6296225).
        // CONTROL BRAE_CONTROL_PCEQN_RHO_BOUNDARY_LAG=1: the previous tail's rho_b, as before.
        static const bool pcEqnRhoBoundaryLag = std::getenv("BRAE_CONTROL_PCEQN_RHO_BOUNDARY_LAG") != nullptr;
        if (ctl_.consistent && compressible_ && ofUpdatePoints_ && !pcEqnRhoBoundaryLag
            && rhoBndP_.size() == static_cast<std::size_t>(dbP_.n))
        {
            if (tc_.rhoThermoType && rhoBndEEqn_.size() == rhoBndP_.size())
            {
                deviceCopy(rhoBndP_, rhoBndEEqn_);
            }
            else
            {
                deviceThermoRhoBoundary(dbP_, dp_, TBnd_, tc_, rhoBndP_);
            }
            // ...but a fixedRho patch, which the assignment leaves as it is (holdFixedRho)
            holdFixedRho();
        }
        // ...and the SIMPLEC flux's density: pcEqn.H:24 `fvc::interpolate(rho*(rAtU - rAU))` reads the rho line 1 has just
        // assigned, thermo's after this iteration's EEqn. drAtUFlux_ was weighted where rAtU is formed, above, with the
        // previous tail's. Invisible while p is uniform (squareBend's iteration 1, snGrad(p) = 0). MEASURED at its iteration 2
        // (S1 of tests/rho_update_points_vs_openfoam.sh, every solve pinned): the pressure matrix within 2.3e-08 of OpenFOAM's
        // and its source 1.5e-06 off on 97,712 of 112,000 cells, all of it in -div of the corrected phiHbyA (-1.5296e-06
        // against -1.6075e-06 at wall cell 100000), relax()'s share within 2.3e-09 there (Arrhenius 6306162). CONTROL
        // BRAE_CONTROL_SIMPLEC_FLUX_RHO_LAG=1: the previous tail's rho, as before.
        static const bool simplecFluxRhoLag = std::getenv("BRAE_CONTROL_SIMPLEC_FLUX_RHO_LAG") != nullptr;
        if (ctl_.consistent && compressible_ && ofUpdatePoints_ && !simplecFluxRhoLag && drAtU.size() == th_.rho.size())
        {
            DeviceBuffer<scalar> t;
            deviceHadamard(t, th_.rho, drAtU);
            deviceCopy(drAtUFlux_, t);
        }
        if (compressible_)
        {
            // OF rhoSimpleFoam pEqn.H: phiHbyA = fvc::interpolate(rho)*fvc::flux(HbyA), i.e. a MASS flux.
            // Both halves must be weighted: deviceInterpolate covers internal faces only, and the boundary
            // rho comes from the boundary p and T rather than the adjacent cell -- see
            // deviceThermoRhoBoundary for why extrapolating there is silently wrong at a fixed-T inlet.
            DeviceBuffer<scalar> rhoF;
            deviceInterpolate(dm, th_.rho, rhoF);
            DeviceBuffer<scalar> tmp;
            deviceHadamard(tmp, rhoF, phiHi);
            deviceCopy(phiHi, tmp);

            // OF: fvc::interpolate(rho) on a patch is rho.boundaryField()[patchi] -- the SOLVER's rho
            // field, assigned once per outer iteration at the end of pEqn.H and then RELAXED. Rebuilding
            // it here from the current p_b and T_b bypasses that relaxation exactly as the cell-side
            // thermo.correct() did. Measured on aerofoilNACA0012 (rho relax 0.01) at iteration 2: the
            // unweighted boundary flux(HbyA) matched OF to 1.7e-04, but the flux-weighted density was
            // 1.313 against OF's 1.168, making the inlet mass influx 12.4% too large. That imbalance is
            // the pressure equation's compatibility condition, and this system is nearly pure Neumann
            // (the whole boundary anchors it with sum|iC| ~ 2e-3), so a 7% error in sum(pSrc) moved the
            // pressure LEVEL by tens of kPa per iteration and pinned p at the pMax ceiling.
            DeviceBuffer<scalar> rhoB;
            if (rhoBndP_.size() == static_cast<std::size_t>(dbP_.n)) deviceCopy(rhoB, rhoBndP_);
            else
            {
                deviceThermoTBoundary(dbP_, dp_, dbHe_, th_.he, tc_, &th_.T, &TFixMask_, &TFixBnd_, TBnd_);
                deviceThermoRhoBoundary(dbP_, dp_, TBnd_, tc_, rhoB);
            }
            if (stageDumpActive() && stageDumpFirstOnly("rhoBphi")) stageDump("stage_rhoBphi", rhoB);
            DeviceBuffer<scalar> tmpB;
            deviceHadamard(tmpB, rhoB, phiHb);
            deviceCopy(phiHb, tmpB);
            // ...and the pair's faces. fvc::interpolate(rho) on a cyclic patch is the coupled interpolation,
            // w*rho[own] + (1-w)*rho[nbr] (surfaceInterpolationScheme.C:284-292, the lerp of patchInternalField
            // and patchNeighbourField), and cyc_.phi holds fvc::flux(HbyA) there (interfaceFlux above). brae left
            // the pair's phiHbyA VOLUMETRIC beside a mass flux on every other face, so the pressure equation's
            // continuity and the next momentum and energy assemblies' convection across the pair took 1/rho of
            // OpenFOAM's flux. MEASURED on the bc_rows rho_lam fixture made periodic (rhoSimpleFoam/cyclic): U 1.02e-03
            // from OpenFOAM's at iteration 20, largest in the rows next to the pair (Arrhenius 6703926); with this, the
            // pair's rho*rAU below and EEqn's coupling 1.5e-12 (Arrhenius 6708647), and under this control alone 1.2e-03.
            // CONTROL BRAE_CONTROL_RHO_CYCLIC_VOLUMETRIC_FLUX=1: the volumetric flux, as before.
            static const bool rhoCycVolFlux = std::getenv("BRAE_CONTROL_RHO_CYCLIC_VOLUMETRIC_FLUX") != nullptr;
            if (hasCyclic_ && !rhoCycVolFlux)
            {
                DeviceBuffer<scalar> rhoCyc;
                deviceCyclicFaceValue(cyc_, th_.rho, rhoCyc);
                DeviceBuffer<scalar> tmpC;
                deviceHadamard(tmpC, rhoCyc, cyc_.phi);
                deviceCopy(cyc_.phi, tmpC);
            }
            // ...and the AMI pair's: interpolate(rho) there is w*rho_own + (1-w)*sum_k w_k rho_nbr_k (the coupled lerp with
            // cyclicAMIFvPatchField::patchNeighbourField), and ami_.phi holds fvc::flux(HbyA) (interfaceFlux above). As the
            // cyclic pair's, it was left VOLUMETRIC. CONTROL BRAE_CONTROL_RHO_AMI_VOLUMETRIC_FLUX=1: the volumetric flux.
            static const bool rhoAmiVolFlux = std::getenv("BRAE_CONTROL_RHO_AMI_VOLUMETRIC_FLUX") != nullptr;
            if (hasAMI_ && !rhoAmiVolFlux)
            {
                DeviceBuffer<scalar> rhoAmi;
                deviceAmiFaceValue(ami_, th_.rho, rhoAmi);
                DeviceBuffer<scalar> tmpA;
                deviceHadamard(tmpA, rhoAmi, ami_.phi);
                deviceCopy(ami_.phi, tmpA);
            }
        }
        // The REAL phiHbyA = interpolate(rho)*flux(HbyA), i.e. OF's phiHbyA at the top of pEqn.H. The
        // separate stage_fluxHbyA above is the UNWEIGHTED flux -- comparing that against OF's phiHbyA
        // shows a clean 1/rho scale factor and looks exactly like a defect. It is not one.
        if (stageDumpActive() && stageDumpFirstOnly("phiHbyA")) stageDump("stage_phiHbyA", phiHi);
        if (stageDumpActive() && stageDumpFirstOnly("phiHbyAb")) stageDump("stage_phiHbyAb", phiHb);
        if (mrf_.active) deviceMrfApplyFrameFlux(mrf_, +1.0, phiHi, phiHb);   // MRF.makeRelative(phiHbyA) before pressure
        // rhoSimpleFoam's constrainPressure(p, rho, U, phiHbyA, rhorAUf|rhorAtU, MRF), on the mass flux just weighted and
        // BEFORE adjustPhi and the SIMPLEC flux (pEqn.H:8-12 then :54, pcEqn.H:10-16 then :62-64), where the incompressible
        // pEqn.H calls it after both: the SIMPLEC term's snGrad(p) reads the gradient set here. MEASURED on the bc_rows
        // rho fixture's fixedFluxPressure row before this, refused at start-up (Arrhenius 6698956). CONTROL
        // BRAE_CONTROL_FIXED_FLUX_PRESSURE_FROZEN=1: the file's gradient, never updated.
        if (compressible_)
        {
            constrainPressureGradients(dm, phiHb, rAtU);
        }
        // adjustPhi (OF order: after flux(HbyA), before the SIMPLEC correction): enforce global continuity by
        // scaling the adjustable outflow when there is no pressure reference (closed/all-velocity domains).
        // On a moving mesh it adjusts the RELATIVE flux: pimpleFoam's pEqn.H:13-18 brackets adjustPhi with fvc::makeRelative
        // and fvc::makeAbsolute, as CorrectPhi does (correctPhi below), so a moving wall's absolute flux is not taken for an
        // inflow. brae adjusted the absolute flux. MEASURED on a 30-degree sector with rotational cyclic sides moved whole
        // along x (oscillatingLinearMotion), its walls movingWallVelocity: the walls' absolute fluxes do not cancel (the two
        // sides' areas are not opposite), and brae stopped at step 1 with "continuity error cannot be removed by adjusting
        // the outflow" where OpenFOAM ran (Arrhenius 6261538). CONTROL BRAE_CONTROL_PEQN_ADJUSTPHI_ABSOLUTE=1: the absolute
        // flux adjusted, as before
        static const bool adjustAbsolute = std::getenv("BRAE_CONTROL_PEQN_ADJUSTPHI_ABSOLUTE") != nullptr;
        if (ctl_.needRef && !adjustAbsolute && meshPhiValid_ && !meshPhi_.empty())
        {
            const std::vector<scalar> mp = schemeMeshPhi();
            applyMeshPhi(fvp_, mp, scalar(-1), phiHi, phiHb, cyc_.phi, ami_.phi);
            deviceAdjustPhi(adjustMask_, phiHb, &phiHi);
            applyMeshPhi(fvp_, mp, scalar(+1), phiHi, phiHb, cyc_.phi, ami_.phi);
        }
        else if (ctl_.needRef)
        {
            deviceAdjustPhi(adjustMask_, phiHb, &phiHi);
        }
        // B1 + SIMPLEC: OF's pcEqn.H builds phid from the ORIGINAL phiHbyA and subtracts
        // interp(psi*p)*phiHbyA/interp(rho) using that ORIGINAL too -- the SIMPLEC term is ADDED beside it,
        // not folded in first:
        //     phiHbyA += interp(rho*(rAtU-rAU))*snGrad(p)*magSf - interp(psi*p)*phiHbyA/interp(rho);
        // brae applies its SIMPLEC correction to phiHi below, so without this snapshot both the phid and
        // the subtraction would use the already-corrected flux. That is exactly why squareBend (consistent
        // yes) diverged with contGlobal -283 at iteration 1 while a non-SIMPLEC duct was fine.
        DeviceBuffer<scalar> phiHi0, phiHb0;
        if (compressible_ && ctl_.transonic) { deviceCopy(phiHi0, phiHi); deviceCopy(phiHb0, phiHb); }
        if (ctl_.consistent)
        {
            // pimpleFoam's SIMPLEC terms (pEqn.H: phiHbyA += interpolate(rAtU - rAU)*snGrad(p)*magSf, HbyA -= (rAU - rAtU)*grad(p))
            // read fvc::grad of the p ENTERING this corrector. gx/gy/gz hold the momentum predictor's, which is that p on the first
            // corrector only: from a transient step's second corrector on the previous one has solved p, and the pass-0 refresh
            // below comes after this block. Found by the multi-GPU driver's oracle gate (brief #18, JUPITER 2834090): pitzDaily
            // laminar, consistent yes, Euler 1 x 2 at Courant 41, the first corrector's p initial residual OpenFOAM's to 6 digits and
            // the second's 0.045942 against 0.045465, U 6.3e-02 from OpenFOAM after one step; 7.2e-14 with the gradient refreshed
            // (2836461). Here: tests/pimple_simplec_corrector_grad_vs_openfoam.sh. CONTROL BRAE_CONTROL_SIMPLEC_PREDICTOR_GRAD=1:
            // the predictor's gradient, as before
            static const bool simplecPredictorGrad = std::getenv("BRAE_CONTROL_SIMPLEC_PREDICTOR_GRAD") != nullptr;
            if (simplecPredictorGrad && ctl_.innerCorrector > 0)
            {
                static bool said = false;
                if (!said)
                {
                    said = true;
                    std::fprintf(stderr, "brae: CONTROL BRAE_CONTROL_SIMPLEC_PREDICTOR_GRAD INJECTED: the later correctors' SIMPLEC "
                                         "terms from the momentum predictor's grad(p)\n");
                }
            }
            if (ctl_.innerCorrector > 0 && !simplecPredictorGrad)
            {
                DeviceBuffer<scalar> pbvS;
                deviceBCValue(dbP_, dp_, pbvS);
                deviceGradOf(dm, dp_, pbvS, ctl_.gradPLeastSq, scalar(0), gx, gy, gz);
                if (hasCyclic_) deviceCyclicAddGrad(cyc_, dp_, dm.V, gx, gy, gz, pJumpPtr());
                if (hasAMI_)    interfaceAddGrad(ami_, dp_, dm.V, gx, gy, gz, pAmiJumpPtr());
            }
            // phiHbyA += interpolate(rAtU-rAU)*snGrad(p)*magSf = laplacian(interp(drAtU), p).flux()  (NOT via HbyA flux)
            DeviceBuffer<scalar> drAtUf;
            deviceInterpolate(dm, drAtUFlux_, drAtUf);   // rho*(rAtU-rAU) when compressible
            DeviceBuffer<scalar> ld, lu, ll;
            // the snGrad scheme's coefficients (simplecSnGrad): nonOrthDeltaCoeffs for a corrected, uncorrected or limited snGrad(p)
            // (was orthogonal dc -> cos(theta) too small on non-orth meshes), deltaCoeffs for an orthogonal one
            const SimplecSnGrad sg = simplecSnGrad(ctl_);
            deviceLaplacianCoeffs(dm, drAtUf, ld, lu, ll, sg.nonOrthCoeffs);
            DeviceBuffer<scalar> fInt;
            deviceMatrixFluxInternal(deviceLduView(dm, ld, lu, ll), dp_, fInt);
            deviceAxpy(1.0, fInt, phiHi);
            // OF's term is interp(rAtU-rAU)*fvc::snGrad(p)*magSf, and snGrad(p) is the CORRECTED snGrad (orth + non-orth).
            // The orth part is the laplacian flux above; add the non-orth part interp(drAtU)*(corrVec.grad(p)_f)*magSf so
            // the SIMPLEC flux correction is complete on non-orthogonal meshes (no-op when orthogonal: corrVec~=0).
            // ...capped under `limited corrected <psi>`, which it was not, and none where the snGrad scheme takes none
            const scalar snCap = sg.cap;
            if (sg.corrected)
            {
                DeviceBuffer<scalar> ffcS;
                if (snCap < scalar(1))
                    deviceLaplacianCorrFluxLimited(dm, drAtUf, dp_, gx, gy, gz, snCap, ffcS);
                else
                    deviceLaplacianCorrFlux(dm, drAtUf, gx, gy, gz, ffcS);
                deviceAxpy(1.0, ffcS, phiHi);
            }
            DeviceBuffer<scalar> dIC, dBC;
            if (pBndRegisteredRho)
            {
                // rho_b (rAtU - rAU)_c on the patches (pBndRegisteredRho)
                DeviceBuffer<scalar> dCell;
                DeviceBuffer<scalar> dFace;
                deviceGatherPatchInternal(dbP_, drAtU, dCell);
                deviceHadamard(dFace, rhoBndP_, dCell);
                deviceBCLaplacianCoeffsFace(dbP_, dFace, dIC, dBC);
            }
            else
            {
                deviceBCLaplacianCoeffs(dbP_, drAtUFlux_, dIC, dBC);
            }
            DeviceBuffer<scalar> fBnd;
            deviceMatrixFluxBoundary(dbP_, dIC, dBC, dp_, fBnd);
            deviceAxpy(1.0, fBnd, phiHb);
            // ...AND ON THE COUPLED INTERFACE FACES, which neither call above reaches:
            // deviceMatrixFluxInternal walks the internal faces and deviceMatrixFluxBoundary the
            // NON-coupled patches, and a cyclic or cyclicAMI face is in neither list. OpenFOAM has no such
            // gap -- `fvc::interpolate(rAtU - rAU)*fvc::snGrad(p)*mesh.magSf()` is a surfaceScalarField
            // whose COUPLED boundary values are evaluated like every other patch's, so the SIMPLEC
            // correction reaches the interface flux there.
            //
            // Without it the interface flux is inconsistent with the pressure equation about to be
            // assembled from the same rAtU, and it shows up as a continuity error on exactly the interface
            // cells. Measured on the basic/simpleFoam/implicitAMI tutorial with brae seeded at OpenFOAM's
            // own converged fields -- where the true divergence is zero -- the continuity error was 0.128
            // while the momentum residual was 2.8e-07, which is what pointed at the pressure side.
            //
            // THE DIFFUSIVITY IS NEGATED because the primitive reused here subtracts: interfaceCorrectFlux
            // is `phi -= ifCoeff*(interp(p) - p[own])`, the POST-solve pressure correction, whereas OF's
            // SIMPLEC term ADDS that same laplacian flux. Passing -drAtU turns the one into the other
            // exactly, and reuses a coefficient path that is already gated instead of adding a second one.
            if ((hasCyclic_ || hasAMI_) && sg.nonOrthCoeffs != (ctl_.nonOrth || ctl_.nonOrthCoeffs))
                throw std::runtime_error("brae: SIMPLEC (`consistent yes`) across a cyclic or cyclicAMI interface with snGradSchemes "
                                         "taking other delta coefficients than laplacianSchemes: the interface's coefficient is the "
                                         "laplacian's; refused rather than run it under the snGrad's name");
            if (hasCyclic_ || hasAMI_)
            {
                DeviceBuffer<scalar> negDrAtU;
                deviceCopy(negDrAtU, drAtUFlux_);
                deviceScale(negDrAtU, -1.0);
                DeviceBuffer<scalar> scratch;
                scratch.copyFrom(std::vector<scalar>(nC_, 0.0));
                // ifCoeff is ONE buffer shared by the momentum and pressure assemblies (see the note where
                // cycIfCoeffMom_/amiIfCoeffMom_ are taken), so borrow it and put it back.
                if (hasCyclic_)
                {
                    DeviceBuffer<scalar> keep;
                    deviceCopy(keep, cyc_.ifCoeff);
                    interfaceAssembleLaplacian(cyc_, negDrAtU, scratch, false);
                    deviceCyclicCorrectFlux(cyc_, dp_, pJumpPtr());
                    if (sg.corrected)   // a corrected snGrad(p): its non-orth half too
                    {
                        // ...capped as an internal face's under `limited corrected <psi>`, and none at all at psi = 0
                        // (deviceCyclicLapCorrFlux reads 0 as the whole correction)
                        DeviceBuffer<scalar> ffcS;
                        if (snCap >= scalar(1))
                            interfaceLapCorrP(cyc_, negDrAtU, gx, gy, gz, scratch, ffcS);
                        else if (snCap > scalar(0))
                            deviceCyclicLapCorrFlux(cyc_, negDrAtU, dp_, gx, gy, gz, snCap, pJumpPtr(), ffcS);
                        if (ffcS.size())
                            deviceAxpy(-1.0, ffcS, cyc_.phi);
                    }
                    deviceCopy(cyc_.ifCoeff, keep);
                }
                if (hasAMI_)
                {
                    DeviceBuffer<scalar> keep;
                    deviceCopy(keep, ami_.ifCoeff);
                    interfaceAssembleLaplacian(ami_, negDrAtU, scratch, false);
                    interfaceCorrectFlux(ami_, dp_, pAmiJumpPtr());
                    if (sg.corrected)
                    {
                        DeviceBuffer<scalar> ffcS;
                        interfaceLapCorrP(ami_, negDrAtU, gx, gy, gz, scratch, ffcS);
                        deviceAxpy(-1.0, ffcS, ami_.phi);
                    }
                    deviceCopy(ami_.ifCoeff, keep);
                }
            }
            // HbyA adjustment AFTER the flux (feeds the velocity corrector only): HbyA -= (rAU-rAtU)*grad(p)
            for (int kk = 0; kk < 3; ++kk)
            {
                DeviceBuffer<scalar> t;
                deviceHadamard(t, drAtU, *gg[kk]);
                deviceAxpy(1.0, t, HbyA[kk]);
            }
            // ...and its boundary value on a patch a mapped U patch samples (unit MAP2)
            captureMapped2OldTerm(drAtU, gg);
        }
        DeviceBuffer<scalar> rAUf;
        // rho*rAtU. Needed BOTH for the internal laplacian coefficient and for the BOUNDARY ones, so it
        // is built outside the branch rather than local to it -- see the boundary call below.
        DeviceBuffer<scalar> rhoRAtU_p;
        if (compressible_)
        {
            // OF rhoSimpleFoam pEqn.H: rhorAUf = fvc::interpolate(rho*rAU). The laplacian coefficient is
            // the ONLY change the subsonic pressure equation needs -- there is no psi*p term outside the
            // transonic branch, so the system stays symmetric and the AMG-PCG path is unchanged.
            deviceHadamard(rhoRAtU_p, th_.rho, rAtU);
            deviceInterpolate(dm, rhoRAtU_p, rAUf);
        }
        else
        {
            deviceInterpolate(dm,rAtU,rAUf);
        }
        // The pressure laplacian's cell diffusivity on the cyclic pair: rhorAUf there is the coupled interpolation of
        // rho*rAU (pEqn.H:2, surfaceInterpolationScheme.C:284-292), as on every internal face. brae took rAtU, so the
        // pair's coefficient, and the pressure flux it corrects the pair's phi by, came 1/rho of OpenFOAM's. MEASURED on
        // rhoSimpleFoam/cyclic (see the pair's phiHbyA note above): U 8.0e-04 from OpenFOAM's at iteration 20 under this
        // control alone, 1.5e-12 without it (Arrhenius 6708647). CONTROL BRAE_CONTROL_RHO_CYCLIC_LAPLACIAN_RAU=1: rAtU on
        // the pair, as before.
        static const bool rhoCycLapRAU = std::getenv("BRAE_CONTROL_RHO_CYCLIC_LAPLACIAN_RAU") != nullptr;
        const DeviceBuffer<scalar>& rAtUCyc = (compressible_ && !rhoCycLapRAU) ? rhoRAtU_p : rAtU;
        // ...and on the AMI pair: rhorAUf there is the AMI's coupled interpolation of rho*rAU, which interfaceAssembleLaplacian
        // forms from the cell field it is given (w*g_own + (1-w)*sum_k w_k g_nbr_k). CONTROL BRAE_CONTROL_RHO_AMI_LAPLACIAN_RAU=1:
        // rAtU on the AMI pair, as before.
        static const bool rhoAmiLapRAU = std::getenv("BRAE_CONTROL_RHO_AMI_LAPLACIAN_RAU") != nullptr;
        const DeviceBuffer<scalar>& rAtUAmi = (compressible_ && !rhoAmiLapRAU) ? rhoRAtU_p : rAtU;
        // The pressure laplacian's FACE diffusivity, OF's rhorAUf = fvc::interpolate(rho*rAU).
        if (stageDumpActive() && stageDumpFirstOnly("rhorAUf")) stageDump("stage_rhorAUf", rAUf);
        if (stageDumpActive() && stageDumpFirstOnly("rhorAU"))
        {
            if (compressible_) stageDump("stage_rhorAU", rhoRAtU_p);
            stageDump("stage_rhoP", th_.rho);
            stageDump("stage_rAUp", rAtU);
        }
        // B1 TRANSONIC (OF rhoSimpleFoam pEqn.H). Computed ONCE, before the non-orthogonal loop, exactly
        // where OF computes it -- phid is built from the ORIGINAL phiHbyA, before the subtraction below.
        //
        //     phid     = (interp(psi)/interp(rho)) * phiHbyA
        //     phiHbyA -= interp(psi*p) * phiHbyA / interp(rho)
        //
        // For perfectGas rho IS psi*p cell-wise, so that second line drives phiHbyA to zero and the whole
        // mass flux is carried implicitly by fvm::div(phid,p). It is written as the general expression
        // anyway, because rho is bounded (rhoMin/rhoMax) and relaxed, and under either of those rho and
        // psi*p genuinely differ -- taking the shortcut would be right only until someone set rhoMax.
        DeviceBuffer<scalar> phidI, phidB;
        if (compressible_ && ctl_.transonic)
        {
            DeviceBuffer<scalar> psiF, rhoF, ratio;
            deviceInterpolate(dm, th_.psi, psiF);
            deviceInterpolate(dm, th_.rho, rhoF);
            deviceDivide(ratio, psiF, rhoF);              // psi_f / rho_f
            deviceHadamard(phidI, ratio, phiHi0);         // phid = (psi_f/rho_f) * phiHbyA_ORIGINAL

            // Boundary: psi_b/rho_b = 1/p_b exactly, because deviceThermoRhoBoundary builds
            // rho_b = p_b/(R T_b) from that same relation -- no second boundary thermo evaluation.
            // Computed BEFORE phiHb is zeroed below, matching OF's ordering (phid uses the original flux).
            DeviceBuffer<scalar> pBndV;
            deviceBCValue(dbP_, dp_, pBndV);
            // ...which holds only while rho_b = psi_b p_b, so OF's own quotient is taken (pcEqn.H:23, :28; pEqn.H:19, :22):
            // psi_b thermo's from this iteration's T_b over the registered rho_b that weighted phiHbyA. Under pcEqn.H the two
            // are one number in exact arithmetic, and three pinned iterations of squareBend moved 1.8e-10 between them
            // (Arrhenius 6307919); run to convergence as validation/transonic_vs_openfoam.sh runs it, 1/p_b went NaN by
            // iteration 500 where the quotient converges in 154 iterations against OpenFOAM's 156 (Arrhenius 6309572,
            // 6306797). Where the two part on the way is not localised. CONTROL BRAE_CONTROL_TRANSONIC_BOUNDARY_PSI_FROM_P=1:
            // 1/p_b, as before (transonic_vs_openfoam's control).
            static const bool psiFromP = std::getenv("BRAE_CONTROL_TRANSONIC_BOUNDARY_PSI_FROM_P") != nullptr;
            const bool psiExact = ofUpdatePoints_ && !psiFromP && tc_.model != ThermoModel::liquidH2O
                && TBnd_.size() == static_cast<std::size_t>(dbP_.n)
                && rhoBndP_.size() == static_cast<std::size_t>(dbP_.n);
            DeviceBuffer<scalar> psiOverRhoB;
            if (psiExact)
            {
                psiOverRhoB.resize(dbP_.n);
                psiOverRhoBoundaryK<<<nBlocks(dbP_.n), TPB>>>(
                    dbP_.n,
                    tc_.R,
                    TBnd_.data(),
                    rhoBndP_.data(),
                    psiOverRhoB.data());
                cudaCheck(cudaGetLastError(), "psiOverRhoBoundary");
                deviceHadamard(phidB, psiOverRhoB, phiHb0);
            }
            else
            {
                deviceDivide(phidB, phiHb0, pBndV);
            }

            DeviceBuffer<scalar> psip, psipF, fac, tmp;
            deviceHadamard(psip, th_.psi, dp_);
            deviceInterpolate(dm, psip, psipF);
            deviceDivide(fac, psipF, rhoF);               // interp(psi*p)/interp(rho)
            deviceHadamard(tmp, phiHi0, fac);             // the subtraction also uses the ORIGINAL flux
            deviceAxpy(-1.0, tmp, phiHi);                 // phiHbyA -= interp(psi*p)*phiHbyA_orig/interp(rho)
            // At a boundary face psi_b*p_b IS rho_b, so that factor is exactly 1 and the ORIGINAL boundary
            // flux cancels itself: phiHb -= phiHb0. Under SIMPLEC that leaves whatever the SIMPLEC boundary
            // correction added, which is what OF keeps too -- zeroing it outright would discard that term.
            if (psiExact)
            {
                DeviceBuffer<scalar> facB;
                DeviceBuffer<scalar> subB;
                deviceHadamard(facB, psiOverRhoB, pBndV);   // psi_b p_b / rho_b
                deviceHadamard(subB, facB, phiHb0);
                deviceAxpy(-1.0, subB, phiHb);
            }
            else
            {
                deviceAxpy(-1.0, phiHb0, phiHb);
            }

            if (stageDumpActive())
            {
                stageDump("stage_phiHbyA0", phiHi0);   // pre-SIMPLEC, pre-subtraction: what phid is built from
                stageDump("stage_phid", phidI);
                stageDump("stage_phidB", phidB);
            }
        }

        // constrainPressure(p, U, phiHbyA, rAtU(), MRF) -- pimpleFoam's and simpleFoam's pEqn.H, after adjustPhi and the
        // SIMPLEC flux, before the pressure equation (constrainPressureGradients). rhoSimpleFoam's runs earlier, above.
        if (!compressible_)
        {
            constrainPressureGradients(dm, phiHb, rAtU);
        }
        // pressure matrix buffers are PERSISTENT members: their addresses stay fixed across SIMPLE steps (only the
        // values change), so the V-cycle CUDA graph (keyed on diagCp_) is captured once and replayed every step.
        // p.relax() blends with prevIter() (GeometricField::relax, GeometricField.C:1099-1114), which storePrevIterFields
        // stores once an outer iteration (pimpleControl.C:243, 259), before the momentum predictor: pPrevIter_. It was p
        // as this corrector found it, which is the same thing with one corrector an iteration and not with two, where
        // the second relaxed toward the first's result. MEASURED on incompressible/pimpleFoam/LES/vortexShed laminar,
        // relaxationFactors { p 0.8; }, nOuterCorrectors 5: brae's U 1.7e+02 off OpenFOAM's after one step with
        // nCorrectors 2, 6.6e-10 with nCorrectors 1 (Arrhenius 5899188). A path that did not pass the momentum predictor
        // first keeps the corrector's own p. CONTROL BRAE_CONTROL_P_RELAX_CORRECTOR_BASELINE=1: that baseline everywhere
        static const bool pRelaxCorrectorBaseline = std::getenv("BRAE_CONTROL_P_RELAX_CORRECTOR_BASELINE") != nullptr;
        DeviceBuffer<scalar> pPrev;
        if (!pRelaxCorrectorBaseline && pPrevIter_.size() == dp_.size())
        {
            deviceCopy(pPrev, pPrevIter_);
        }
        else
        {
            deviceCopy(pPrev, dp_);
        }
        // nNonOrthogonalCorrectors (OF SIMPLE, pEqn.H `while (simple.correctNonOrthogonal())`): re-solve
        // laplacian(rAtU,p) == div(phiHbyA) (nNonOrth+1) times, recomputing the EXPLICIT non-orthogonal correction
        // (corrVec.grad(p)) from the UPDATED p each pass; the conservative flux is committed only on the final pass.
        // Orthogonal scheme -> corrVec = 0 so the correction vanishes and one pass suffices (identical to nNonOrth=0).
        // The pEqn is fully re-assembled each pass, exactly as OF rebuilds the fvMatrix (deviceFoldPressure WRITES
        // diagCp_/bp_, and setReference doubles a FRESH diag, so per-pass re-assembly is self-consistent). Unchanged
        // for SIMPLE vs SIMPLEC: rAtU is just the diffusivity (= rAU for SIMPLE, = 1/(1/rAU - H1) for SIMPLEC); the
        // one-time SIMPLEC phiHbyA/HbyA correction above already used the entry p, as in OF (it is outside this loop).
        // freestreamPressure's updateCoeffs, inside the pressure fvMatrix constructor: its valueFraction from
        // U's STORED patch velocity, which the momentum solve's evaluate left (UbStored_). Every non-orthogonal
        // pass rebuilds the matrix from that same Up, so once here is each pass's number.
        if (freestreamStored())
            deviceUpdateMixedFreestream(dbU_, dbP_, phiBnd_, Uk_[0], Uk_[1], Uk_[2],
                                        compressible_ ? &rhoBnd_ : nullptr, /*which=*/2,
                                        &UbStored_[0], &UbStored_[1], &UbStored_[2]);
        // ...and totalPressure's, in the same constructor (uniformTotalPressureFvPatchScalarField.C:151-218): p0 at
        // this time, U's patch values as the last evaluate left them (the momentum solve's for the first
        // corrector, the previous corrector's U.correctBoundaryConditions() after that), and phi as it stands,
        // which this corrector has not yet replaced. Every non-orthogonal pass reads the same three. Done once
        // at the momentum assembly instead, p_b took U_b from the end of the PREVIOUS step and the flux from
        // before this step's first corrector: on RAS/TJunction p_b = p0 exactly at step 1 (OpenFOAM's p0 - p_b
        // 2.28e-4 on the middle inlet face, tight solves) and lagged a step after. CONTROL
        // BRAE_CONTROL_TOTAL_PRESSURE_AT_MOMENTUM=1: the momentum assembly's point, as before.
        static const bool totalPAtMomentum = std::getenv("BRAE_CONTROL_TOTAL_PRESSURE_AT_MOMENTUM") != nullptr;
        if (hasTotalP_ && ofUpdatePoints_ && !totalPAtMomentum) updateTotalPressure();
        // ...and uniformDensityHydrostaticPressure's, in the same constructor: its formula again, over the blend p.relax()
        // left (below)
        updateHydrostaticP();
        // ...and syringePressure's and plenumPressure's: their state advanced on phi as it stands and the values the faces
        // hold
        updatePressureFamilyState();
        // ...and outletMachNumberPressure's, on p's old level, U's patch values as the momentum solve's evaluate left them
        // and the registered rho's (updateOutletMachP); each pass's constructor runs it again (below)
        updateOutletMachP(1);
        // ...and fixedMean's (fixedMeanFvPatchField.C:99-126): the face values from p's cells as they stand, which this
        // corrector has not yet solved. Done once at the momentum assembly instead, every corrector after the first read
        // the cells of the step before. Unlike totalPressure's, the cells it reads move between non-orthogonal passes, and
        // OpenFOAM's evaluate after each solve clears the patch's updated flag, so the next pass's constructor runs it
        // again (in the loop below). CONTROL BRAE_CONTROL_FIXED_MEAN_AT_MOMENTUM=1: the momentum assembly's point, as before.
        static const bool fixedMeanAtMomentum = std::getenv("BRAE_CONTROL_FIXED_MEAN_AT_MOMENTUM") != nullptr;
        const bool fixedMeanAtPressure = !fixedMean_.empty() && ofUpdatePoints_ && !fixedMeanAtMomentum;
        // ...and a p table's, in the same constructor: its value at this time, the same for every non-orthogonal pass
        const bool pTablesAtPressure = !pTables_.empty() && ofUpdatePoints_;
        if (pTablesAtPressure)
        {
            updatePTables();
        }
        if (fixedMeanAtPressure)
        {
            updateFixedMean();
        }
        // ...and p's coded and expression conditions (codedPAtPressure)
        const bool codedPMoved = codedPAtPressure() && updateCodedAndExprP();
        // ...and a mapped p patch's first update (timeVaryingMappedFixedValue: the file's value until here)
        applyMappedStart(1);
        // ...and a fan's jump, in the same constructor (fanFvPatchField.C:182-193)
        const bool fanJumpMoved = applyFanJump();
        // ...and the gradient the first corrector's non-orthogonal correction reads. OpenFOAM takes fvc::grad(p) for it inside
        // fvm::laplacian(rAtU, p), after this constructor's updateCoeffs, and totalPressure's updateCoeffs writes its face
        // value at once (operator==), while a mixed patch's only moves its valueFraction. Pass 0 of the first corrector
        // reuses the momentum predictor's gradient, which read the totalPressure faces as they were stored. So it is taken
        // again here, before p's inletOutlet switch below, freestream faces at their stored values. MEASURED on
        // incompressible/simpleFoam/windAroundBuildings from OpenFOAM's iteration 20 (two outlet faces outflow with the
        // relaxed -0.231 and -0.096 still stored), one iteration at p relaxation 1, every solve pinned: HbyA and phiHbyA
        // OpenFOAM's to 1.6e-15, the pressure system's coefficients to 1.7e-16, the solved p 1.5e-08 off (U on the outlet
        // 7.4e-08); exact (9.7e-12) once those stored values are zero (Arrhenius 5872167, 5872277). CONTROL
        // BRAE_CONTROL_PASS0_GRAD_BEFORE_TOTAL_PRESSURE=1: the momentum predictor's gradient, as before.
        static const bool pass0GradBeforeTp = std::getenv("BRAE_CONTROL_PASS0_GRAD_BEFORE_TOTAL_PRESSURE") != nullptr;
        // a fan's new jump moves the gradient on the pair's cells the same way, and so does a p table's new value or a
        // coded p's update
        if (((hasTotalP_ && ofUpdatePoints_ && !totalPAtMomentum) || fanJumpMoved || fixedMeanAtPressure
             || pTablesAtPressure || codedPMoved || !outletMachP_.empty())
            && ctl_.nonOrth && ctl_.innerCorrector == 0 && !pass0GradBeforeTp)
        {
            DeviceBuffer<scalar> pbvTp;
            deviceBCValue(dbP_, dp_, pbvTp);
            if (freestreamStored())
            {
                deviceStoredFreestreamValues(dbP_, pbStored_, pbvTp);
            }
            deviceGradOf(dm, dp_, pbvTp, ctl_.gradPLeastSq, scalar(0), gx, gy, gz);
            if (hasCyclic_)
            {
                deviceCyclicAddGrad(cyc_, dp_, dm.V, gx, gy, gz, pJumpPtr());
            }
            if (hasAMI_)
            {
                interfaceAddGrad(ami_, dp_, dm.V, gx, gy, gz, pAmiJumpPtr());
            }
        }
        // ...and p's inletOutlet, in the same constructor (inletOutletFvPatchField.C updateCoeffs: valueFraction =
        // 1 - pos0(phip)) on the flux as it stands; every non-orthogonal pass reads the same flux. Switched once at the
        // momentum assembly instead, a corrector after the first kept the switch from the flux before the step: RAS/TJunction
        // with outlet1's p inletOutlet (inletValue 10) started zeroGradient on step 1's zero flux and stayed so through the
        // second corrector, where OpenFOAM's is fixed at 10 on every inflow face -- p outlet1 4.9e-01 at step 1 (Arrhenius
        // 5797202). CONTROL BRAE_CONTROL_P_IO_AT_MOMENTUM=1: once at the momentum assembly, as before.
        static const bool pIOAtMomentum = std::getenv("BRAE_CONTROL_P_IO_AT_MOMENTUM") != nullptr;
        if (ofUpdatePoints_ && !pIOAtMomentum)
        {
            deviceUpdateInletOutlet(dbP_, phiBnd_);
        }
        const int nPass = (ctl_.nonOrth ? ctl_.nNonOrth : 0) + 1;
        DeviceBuffer<scalar> pIC, pBC, ffcP, ffcPcyc, ffcPami;
        DeviceSolverPerf pp, pp0;
        // The other half of OF's finalInnerIter(): `corrNonOrtho_ == nNonOrthCorr_ + 1`. The caller has
        // already decided whether this is the final pressure corrector; only its LAST non-orth pass gets
        // pFinal, the earlier passes being intermediate solves of the same corrector. Restored on the way
        // out so the steady caller, which never sets it, is unaffected.
        const bool finalInnerCorrector = ctl_.finalInner;
        // Only the transonic div(phid,p) below makes the matrix asymmetric. Every other pressure matrix keeps
        // its off-diagonal once and hands pU_ to every reader as the lower: one face scalar, 208 MB of a
        // 17.5 GB footprint on boxy5's 4.94 M cells (BRAE_POOL_STATS census, 2026-10-17).
        const bool pSymmetric = !(compressible_ && ctl_.transonic);
        const DeviceBuffer<scalar>& pLower = pSymmetric ? pU_ : pL_;
        for (int nonOrthPass = 0; nonOrthPass < nPass; ++nonOrthPass)
        {
            ctl_.finalInner = finalInnerCorrector && (nonOrthPass == nPass - 1);
            // fixedMean again, on the cells the last pass solved, before this pass's gradient reads its faces. CONTROL
            // BRAE_CONTROL_FIXED_MEAN_ONCE_PER_CORRECTOR=1: the first pass's value kept through the later ones
            static const bool fixedMeanOncePerCorrector = std::getenv("BRAE_CONTROL_FIXED_MEAN_ONCE_PER_CORRECTOR") != nullptr;
            if (fixedMeanAtPressure && nonOrthPass > 0 && !fixedMeanOncePerCorrector)
            {
                updateFixedMean();
            }
            // ...and p's coded and expression conditions, which this pass's constructor updates again after the last
            // pass's evaluate cleared their flag (fvMatrix.C:396, fvPatchField.C:336-345)
            if (nonOrthPass > 0 && codedPAtPressure())
            {
                updateCodedAndExprP();
            }
            // ...and outletMachNumberPressure's: the last pass's evaluate cleared its flag, and in the process's first
            // iteration p's old level now holds the first pass's value (updateOutletMachP)
            if (nonOrthPass > 0)
            {
                updateOutletMachP(1);
            }
            // OpenFOAM assembles fvm::laplacian(rAtU, p) of every corrector with its corrected snGrad's explicit part from
            // fvc::grad of the CURRENT p. Pass 0 took the entry gradient in gx/gy/gz, the momentum predictor's, which is the
            // current p's only for the first corrector: from a transient step's second corrector on (nCorrectors >= 2) p has
            // been solved since. Measured on snappyHexMesh's Ahmed body, kOmegaSST, Euler 1 x 2 from a developed start: U
            // 3.8e-5 (cells to 1.7e-2) from OpenFOAM serial after one step (Arrhenius job 5067080); the private driver's copy
            // measured 1.7e-2 in U on pitzDaily from rest and carries the same fix (its 0d56353). CONTROL
            // BRAE_CONTROL_PASS0_PREDICTOR_GRAD=1: the predictor's gradient, as before
            static const bool pass0PredictorGrad = std::getenv("BRAE_CONTROL_PASS0_PREDICTOR_GRAD") != nullptr;
            const bool pass0Stale = nonOrthPass == 0 && ctl_.innerCorrector > 0 && ctl_.nonOrth && !pass0PredictorGrad;
            if (nonOrthPass > 0 || pass0Stale)   // grad(p) from the current p (the first corrector's pass 0: the entry grad)
            {
                DeviceBuffer<scalar> pbvN;
                deviceBCValue(dbP_, dp_, pbvN);
                // ...and p's STORED patch values, which fvc::grad(p) reads (p.boundaryField()): on pass 0 of a later
                // corrector a freestreamPressure face holds what the previous corrector's solve and p.relax() left,
                // blended under THAT corrector's valueFraction, while dbP_ already carries the one this pressure
                // assembly has just recomputed from U's patch values (fvMatrix.C:396). A later pass's evaluate used
                // this assembly's valueFraction, so there the blend is the stored value. Measured on airFoil2D under
                // pimpleFoam, 1 outer x 2 correctors: p 2.4e-05 at the inlet at step 1, where the valueFraction and
                // the U patch values it reads agree with OpenFOAM's to 2e-16 (Arrhenius 5860628).
                // CONTROL BRAE_CONTROL_PASS0_P_GRAD_REBLEND=1: the blend under the new valueFraction, as before
                static const bool pass0GradReblend = std::getenv("BRAE_CONTROL_PASS0_P_GRAD_REBLEND") != nullptr;
                if (pass0Stale && freestreamStored() && !pass0GradReblend)
                {
                    deviceStoredFreestreamValues(dbP_, pbStored_, pbvN);
                }
                deviceGradOf(dm, dp_, pbvN, ctl_.gradPLeastSq, scalar(0), gx, gy, gz);
                if (hasCyclic_) deviceCyclicAddGrad(cyc_, dp_, dm.V, gx, gy, gz, pJumpPtr());
                if (hasAMI_)    interfaceAddGrad(ami_, dp_, dm.V, gx, gy, gz, pAmiJumpPtr());
            }
            if (pSymmetric)
            {
                deviceLaplacianCoeffsSymmetric(dm, rAUf, pD_, pU_, ctl_.nonOrth || ctl_.nonOrthCoeffs);
            }
            else
            {
                deviceLaplacianCoeffs(dm, rAUf, pD_, pU_, pL_, ctl_.nonOrth || ctl_.nonOrthCoeffs);
            }
            // OF: `- fvm::laplacian(rhorAtU, p)` with `rhorAtU = rho*rAtU` (pcEqn.H:13), and an fvMatrix's
            // internalCoeffs/boundaryCoeffs are built from the SAME diffusivity as its internal
            // coefficients. brae passed the unweighted rAtU here while the internal coefficients used
            // interpolate(rho*rAtU) -- so every pressure boundary coefficient was too large by 1/rho.
            // Measured on squareBend's fixedValue outlet: iC and bC both 2.6154x OF's, against
            // 1/rho = 1/0.3823 = 2.6157. The inlet (zeroGradient, coefficients ~0) and the walls hid it.
            if (pBndRegisteredRho)
            {
                // rho_b rAtU_c on the patches (pBndRegisteredRho)
                DeviceBuffer<scalar> rCell;
                DeviceBuffer<scalar> rFace;
                deviceGatherPatchInternal(dbP_, rAtU, rCell);
                deviceHadamard(rFace, rhoBndP_, rCell);
                deviceBCLaplacianCoeffsFace(dbP_, rFace, pIC, pBC);
            }
            else
            {
                deviceBCLaplacianCoeffs(dbP_, compressible_ ? rhoRAtU_p : rAtU, pIC, pBC);
            }
            // Stage harness: the PRESSURE boundary coefficients. Dumped AFTER the transonic div term is
            // folded in below (that is where the dump call sits), on the first non-orthogonal pass only.
            // brae's pressure matrix is the NEGATIVE of OF's (brae solves laplacian(p) = div(phiHbyA),
            // OF solves div(phiHbyA) + div(phid,p) - laplacian(p) == 0), so these compare against OF's
            // with a sign flip -- the comparison reports both so the flip is visible rather than assumed.
            // B1: + fvm::div(phid, p) in OF's arrangement. brae solves laplacian(p) = div(phiHbyA), which
            // is OF's equation multiplied by -1, so the div coefficients SUBTRACT here. Folding them into
            // pU_/pL_/pIC/pBC (rather than a side channel) also makes the flux reconstruction below correct
            // for free: deviceMatrixFluxInternal is lduMatrix::faceH over the ASSEMBLED off-diagonals,
            // exactly as OF's fvMatrix::flux() is.
            if (compressible_ && ctl_.transonic)
            {
                DeviceBuffer<scalar> dD, dU, dL, dIC, dBC;
                deviceDivUpwindCoeffs(dm, phidI, dD, dU, dL);   // fvSchemes: div(phid,p) Gauss upwind
                deviceBCDivCoeffs(dbP_, phidB, dIC, dBC);
                deviceAxpy(-1.0, dD, pD_);
                deviceAxpy(-1.0, dU, pU_);
                deviceAxpy(-1.0, dL, pL_);
                deviceAxpy(-1.0, dIC, pIC);
                deviceAxpy(-1.0, dBC, pBC);
            }
            DeviceBuffer<scalar> divPhiH;
            deviceDiv(dm, phiHi, phiHb, divPhiH);
            if (hasCyclic_) interfaceAddDiv(cyc_, dm.V, divPhiH);            // + cyclic-face flux into continuity div(phiHbyA)
            if (hasAMI_)    interfaceAddDiv(ami_, dm.V, divPhiH);               // + AMI-face flux into continuity div(phiHbyA)
            // Stage harness: div(phiHbyA) BEFORE the pEqn relaxation adds (D-D0)*p to it. The two were
            // cancelling, so only the pre-relax value shows whether div(phiHbyA) itself is wrong.
            if (stageDumpActive() && stageDumpFirstOnly("divPhiH")) stageDump("stage_divPhiH", divPhiH);
            // P1: the pressure RHS before assembly -- div(phiHbyA), internal and boundary kept apart.
            if (pTraceActive() && nonOrthPass == 0)
            {
                pTraceDump("P1_divPhiHbyA", pTraceIt_, divPhiH);
                pTraceDump("P1_phiHbyAi",   pTraceIt_, phiHi);
                pTraceDump("P1_phiHbyAb",   pTraceIt_, phiHb);
            }
            if (stageDumpActive() && stageDumpFirstOnly("pcoeff"))
            {
                stageDump("stage_pIC", pIC);
                stageDump("stage_pBC", pBC);
            }
            // B1: OF relaxes the pEqn in the TRANSONIC branch only ("Relax the pressure equation to
            // ensure diagonal-dominance"); the subsonic branch relaxes only the FIELD. fvMatrix::relax()
            // enforces D = max(|D|, sumOff)/alpha and adds (D - D0)*psi to the source -- not a no-op even
            // at alpha = 1, because the dominance clamp still applies, and that clamp is the point:
            // fvm::div(phid,p) is an upwind term whose off-diagonals can otherwise swamp the laplacian.
            //
            // ORDER MATTERS. It relaxes the RAW diagonal with the boundary internalCoeffs passed
            // SEPARATELY, then folds -- exactly as deviceSolveScalarTransport does. Relaxing the already-
            // folded diagCp_ while also passing pIC counts the boundary diagonal TWICE in the dominance
            // clamp, which is what this code did at first.
            // SIGN CONVENTION, which cost two wrong attempts before it was measured. brae's pressure
            // matrix is A = +laplacian: deviceLaplacianCoeffs gives upper = lower = +c and diag = -sum(c),
            // OF's native fvm::laplacian orientation, so brae's diagonal is NEGATIVE. OF's pEqn matrix is
            // -fvm::laplacian, POSITIVE diagonal, and relaxKernel (like fvMatrix::relax) computes
            // fmax(fabs(d0), sumOff)/alpha -- which FORCES the diagonal positive. Applied straight to
            // brae's matrix it FLIPS the sign: measured iteration-1 contGlobal -9.8e+06 against -18.5 with
            // the relaxation off entirely.
            //
            // So relax in OF's orientation and transform back. A = -M, so negate the diagonal, relax,
            // negate the result and delta. The off-diagonals are left alone because sumOff uses |.| only,
            // and delta negates the same way, which keeps the source update in the scalar transport's own
            // form (b += delta*psi).
            if (compressible_ && ctl_.transonic && ctl_.hasRelaxPEqn)
            {
                DeviceBuffer<scalar> negD, negIC, rdM, deltaM;
                DeviceBuffer<scalar>& dTerm = pRelaxSrc_;
                deviceCopy(negD, pD_);   deviceScale(negD, -1.0);
                deviceCopy(negIC, pIC);  deviceScale(negIC, -1.0);
                deviceRelaxDiag(deviceLduView(dm, negD, pU_, pLower), dm, negIC, ctl_.relaxPEqn, rdM, deltaM);
                deviceScale(rdM, -1.0);        // back to brae's orientation
                deviceScale(deltaM, -1.0);
                deviceHadamard(dTerm, deltaM, dp_);
                // dTerm is applied to bp_ AFTER the fold, NOT to divPhiH before it. foldPressureKernel
                // computes b = V*divPhi + boundaryCoeffs -- divPhiH is a PER-VOLUME divergence that the
                // fold integrates. The relaxation source (D - D0)*p is already absolute, so adding it here
                // scaled it by the cell volume and it vanished: -0.0025 * 1.5625e-08 = -3.906e-11, exactly
                // what bp_ measured at every inlet cell against OF's 0.0025.
                if (stageDumpActive() && stageDumpFirstOnly("prelax"))
                {
                    stageDump("stage_pRelaxDelta", deltaM);   // the (D - D0) the relax produced
                    stageDump("stage_pRelaxTerm", dTerm);     // and its source contribution, delta*p
                }
                deviceCopy(pD_, rdM);
            }
            // WHAT THE SIGN FIX DID, AND DID NOT, DO. It removed the divergence: squareBend (Mach 0.958,
            // transonic + SIMPLEC) went NaN by iteration 50 before, and now runs 500 stable iterations at
            // Ux ~1e-2. But the ANSWER IS STILL WRONG -- p 72% and U 264% off OF, residuals STALLING at
            // 7e-2 where OF reaches 1e-3 in 156 iterations. A stalling residual means the assembled
            // equation is not consistent with the flux/thermo update around it, so at least one defect
            // remains in this branch. Stable-and-wrong is the worst state this project has a name for,
            // which is exactly why transonic stays REFUSED by default.
            deviceFoldPressure(dm, pD_, divPhiH, pIC, pBC, diagCp_, bp_);
            if (pRelaxSrc_.size()) deviceAxpy(1.0, pRelaxSrc_, bp_);   // pEqn.relax() source, absolute -> post-fold
            // Stage harness: the assembled LINEAR SYSTEM. diagCp_ is the diagonal including the boundary
            // internalCoeffs and bp_ the full RHS -- the like-for-like counterparts of OF's D() and
            // source()+boundary. brae's matrix is the NEGATIVE of OF's, so expect a sign flip.
            if (stageDumpActive() && stageDumpFirstOnly("psystem"))
            {
                stageDump("stage_pD", diagCp_);
                stageDump("stage_pSrc", bp_);
            }
            // P2: the assembled linear system. diagCp_ includes the boundary internalCoeffs and bp_ the
            // full RHS including boundaryCoeffs -- the counterparts of OF's D() and source()+boundary.
            // brae's pressure matrix is the NEGATIVE of OF's, so the comparison flips the sign rather
            // than assuming it. pIC/pBC go out separately so a boundary-only defect is visible as one.
            if (pTraceActive() && nonOrthPass == 0)
            {
                pTraceDump("P2_pD",   pTraceIt_, diagCp_);
                pTraceDump("P2_pSrc", pTraceIt_, bp_);
                pTraceDump("P2_pIC",  pTraceIt_, pIC);
                pTraceDump("P2_pBC",  pTraceIt_, pBC);
            }
            // cyclic pressure Laplacian laplacian(rAtU,p), rho*rAtU when compressible: fold the interface diagonal into diagCp_ + set cyc_.ifCoeff.
            if (hasCyclic_) interfaceAssembleLaplacian(cyc_, rAtUCyc, diagCp_, /*addToDiag*/true);
            if (hasAMI_)    interfaceAssembleLaplacian(ami_, rAtUAmi, diagCp_, /*addToDiag*/true);   // AMI pressure laplacian
            // Stage harness: the assembled AMI interface, per SOURCE face. The quantity to check first is the
            // row sum: the pressure operator annihilates constants only if each row's off-diagonal sum
            // (ifCoeff*sum_k w_k) cancels its diagonal term (-ifCoeff), i.e. only if sum_k w_k == 1. That is
            // what the ACMI re-normalisation in ami_interface.cuh restores -- before it, blended faces summed
            // to their coverage and this dump was how the residual showed up as a number.
            if (hasAMI_ && stageDumpActive() && stageDumpFirstOnly("amiP"))
            {
                stageDump("stage_ami_magSf",   ami_.magSf);
                stageDump("stage_ami_dc",      ami_.deltaCoeffs);
                stageDump("stage_ami_weights", ami_.weights);
                stageDump("stage_ami_wsum",    ami_.weightsSum);
                stageDump("stage_ami_ifCoeff", ami_.ifCoeff);
                stageDump("stage_ami_w",       ami_.weight);
                const std::vector<label> oc = ami_.ownCell.host(), of = ami_.off.host(), nc = ami_.nbrCell.host();
                stageDump("stage_ami_own", std::vector<scalar>(oc.begin(), oc.end()));
                stageDump("stage_ami_off", std::vector<scalar>(of.begin(), of.end()));
                stageDump("stage_ami_nbr", std::vector<scalar>(nc.begin(), nc.end()));
                stageDump("stage_ami_rAtU", rAtU);
                stageDump("stage_ami_Sfx", ami_.Sfx);
                stageDump("stage_ami_Sfy", ami_.Sfy);
            }
            // explicit non-orth correction: faceFluxCorr from grad(p) for THIS pass; add -V*div(ffc) to b, and subtract
            // ffc from the reconstructed flux below (so div(phi)=0 on non-orth faces). gx/gy/gz = grad(p) this pass.
            ffcP = DeviceBuffer<scalar>();
            ffcPcyc = DeviceBuffer<scalar>();
            ffcPami = DeviceBuffer<scalar>();
            if (ctl_.nonOrth)
            {
                deviceLaplacianCorrFluxLimited(dm, rAUf, dp_, gx, gy, gz, nonOrthLimitP, ffcP);
                DeviceBuffer<scalar> sc;
                deviceFaceDivSource(dm, ffcP, sc);
                deviceAxpy(1.0, sc, bp_);
                // a cyclic face's correction under `limited corrected <psi>` capped as an internal face's (limitedSnGrad.C:48-58
                // limits every face of the surface field, the coupled patches' too) and none at all at psi = 0, where
                // interfaceLapCorrP took it whole (and deviceCyclicLapCorrFlux reads 0 as the whole correction). The multi-GPU
                // driver's processor faces take the same: at 2 ranks on snappyHexMesh's Ahmed body the whole correction was p
                // 9.1e-5 from OpenFOAM's after a laminar step, 7.9e-13 under plain `corrected` (JUPITER job 2723274). An AMI face
                // under the cap does not reach here: the momentum laplacian refuses it
                const scalar pIfCap = lapUnlimitedControl("coupled") ? scalar(1) : nonOrthLimitP;
                if (hasCyclic_ && pIfCap < scalar(1))
                {
                    if (pIfCap > scalar(0))
                    {
                        deviceCyclicLapCorrFlux(cyc_, rAtUCyc, dp_, gx, gy, gz, pIfCap, pJumpPtr(), ffcPcyc);
                        deviceCyclicAddToOwner(cyc_, ffcPcyc, -1.0, bp_);
                    }
                }
                else if (hasCyclic_)
                {
                    interfaceLapCorrP(cyc_, rAtUCyc, gx, gy, gz, bp_, ffcPcyc);
                }
                if (hasAMI_)    interfaceLapCorrP(ami_, rAtUAmi, gx, gy, gz, bp_, ffcPami);
            }
            // No fixedValue-p patch -> singular all-Neumann pressure: pEqn.setReference(pRefCell, pRefValue), which adds
            // diag()[ref] to the reference cell's diagonal and diag()[ref]*pRefValue to its source. diag() is the internal
            // faces' sum (pD_); here diagCp_ already holds the interface coefficients a cyclic or AMI pair folds in above,
            // so the increment is taken from pD_. The cyclic/AMI path instead shifted every diagonal by -1e-10 mean|diag|,
            // which leaves the level free: on pimpleFoam/laminar/mixerVesselAMI2D brae's p at the reference cell went
            // -26, -6875, -20564 over three steps where OpenFOAM's stays -1e-05 (Arrhenius 5960846). Without a coupled pair
            // the two increments are the same number (a zeroGradient or fixedGradient wall folds nothing into the
            // diagonal). CONTROL BRAE_CONTROL_REFERENCE_DIAGONAL_SHIFT=1: the shift, as before.
            if (ctl_.needRef)
            {
                static const bool diagonalShift = std::getenv("BRAE_CONTROL_REFERENCE_DIAGONAL_SHIFT") != nullptr;
                if ((hasCyclic_ || hasAMI_) && diagonalShift)
                {
                    const scalar eps = -1e-10 * (deviceSumMag(diagCp_) / nC_);
                    deviceAxpy(eps, ones_, diagCp_);
                }
                else if (hasCyclic_ || hasAMI_)
                {
                    deviceSetReferenceFrom(diagCp_, bp_, ctl_.pRefCell, ctl_.pRefValue, pD_);
                }
                else
                {
                    deviceSetReference(diagCp_, bp_, ctl_.pRefCell, ctl_.pRefValue);
                }
            }
            // pEqn.solve(p.select(pimple.finalInnerIter())) (pimpleFoam pEqn.H:48)
            ctl_.requireFinalEntry(ctl_.finalInner, ctl_.pFinalMissing, "pFinal");
            if (hasCyclic_ || hasAMI_)
            {
                // Periodic/AMI: interface-coupled operator solved with Jacobi-PCG (no AMG; the internal-face Galerkin
                // coarse operator cannot represent the interface edges).
                // BOTH, when the mesh has both -- see deviceLduViewCyclicAmi. A ternary here dropped one
                // interface's off-diagonal out of the matrix while its diagonal and flux stayed in.
                DeviceLduView pvc =
                    (hasCyclic_ && hasAMI_)
                    ? deviceLduViewCyclicAmi(dm,diagCp_,pU_,pLower,
                                             cyc_.n, cyc_.ownCell.data(), cyc_.nbrCell.data(), cyc_.ifCoeff.data(),
                                             ami_.n, ami_.ownCell.data(), ami_.off.data(), ami_.nbrCell.data(),
                                             ami_.weight.data(), ami_.ifCoeff.data())
                    : hasCyclic_
                    ? deviceLduViewCyclic(dm,diagCp_,pU_,pLower, cyc_.n, cyc_.ownCell.data(), cyc_.nbrCell.data(), cyc_.ifCoeff.data(),
                                          pJump_.size() ? pJump_.data() : nullptr)
                    : deviceLduViewAmi(dm,diagCp_,pU_,pLower, ami_.n, ami_.ownCell.data(), ami_.off.data(), ami_.nbrCell.data(), ami_.weight.data(), ami_.ifCoeff.data());
                // a jump cyclicAMI's jump, which the field's own product subtracts (DeviceLduView::amiJump)
                if (hasAMI_ && pAmiJump_.size())
                {
                    pvc.amiJump = pAmiJump_.data();
                }
                const scalar nfp = deviceNormFactor(pvc, dp_, bp_, ones_);
                // A NON-CONFORMING AMI makes this operator non-self-adjoint (see the constructor), and CG
                // requires symmetry. Conforming interfaces -- every plain cyclic, and an AMI whose two
                // sides happen to match 1:1 -- stay on PCG, which is both faster and the path all the
                // existing cyclic cases are validated on.
                // The interface edges are now IN the agglomeration, so the coarse grids can move the
                // periodic mode and the V-cycle is a valid preconditioner here. Galerkin needs the fine
                // coefficients over the SAME extended edge list the hierarchy was built from:
                // [internal faces | interface entries], the second half gathered from the interface
                // off-diagonals. The pressure matrix is symmetric, so upper and lower agree.
                // A NON-CONFORMING AMI keeps BiCGStab (the operator is not self-adjoint), so it does not
                // use the V-cycle -- and must not pay for a Galerkin re-coarsening it will never read.
                const bool amgHere = nAmgIfEdges_ && !amiNonConforming_;
                if (amgHere)
                {
                    const int nE = static_cast<int>(nIf_ + nAmgIfEdges_);
                    amgFineUpper_.resize(nE);
                    amgFineLower_.resize(nE);
                    amgFineCoeffKernel<<<nBlocks(nE), TPB>>>(
                        (int)nIf_, (int)nAmgCycEdges_, (int)nAmgAmiEdges_,
                        pU_.data(), pLower.data(),
                        hasCyclic_ ? cyc_.ifCoeff.data() : nullptr,
                        hasAMI_    ? ami_.ifCoeff.data() : nullptr,
                        nAmgAmiEdges_ ? amgIfAmiSrc_.data() : nullptr,
                        nAmgAmiEdges_ ? amgIfAmiW_.data()   : nullptr,
                        amgFineUpper_.data(), amgFineLower_.data());
                    cudaCheck(cudaGetLastError(), "amgFineCoeff");
                    amgGalerkin(amg_, diagCp_, amgFineUpper_, amgFineLower_);
                }
                pp = amiNonConforming_
                   ? deviceJacobiBiCGStab(pvc, bp_, dp_, nfp, ctl_.pTol(), ctl_.pRelTol(), ctl_.pMaxIter(),
                                          ctl_.pcgCheckEvery, ctl_.pMinIter())
                   : amgHere
                   ? deviceAMGPCG(pvc, amg_, bp_, dp_, nfp, ctl_.pTol(), ctl_.pRelTol(), ctl_.pMaxIter(),
                                  /*captureVcycle*/false, ctl_.pcgCheckEvery, /*corrScaling*/false, ctl_.pMinIter())
                   : deviceJacobiPCG(pvc, bp_, dp_, nfp, ctl_.pTol(), ctl_.pRelTol(), ctl_.pMaxIter(), ctl_.pMinIter());
            }
            else if (compressible_ && ctl_.transonic)
            {
                // B1: the transonic pressure matrix is NOT SYMMETRIC. fvm::div(phid,p) is an upwind
                // convection term, so pU_ != pL_ -- and AMG-PCG (like any CG) requires symmetry. Left on
                // the PCG path it does not merely lose efficiency: it fails to converge and every SIMPLE
                // step burns the full 3000-iteration cap, which is how this first showed up (squareBend
                // stalled before printing iteration 1). BiCGStab handles the asymmetry; it is the same
                // solver brae already uses for every asymmetric scalar transport.
                const DeviceLduView pv = deviceLduView(dm, diagCp_, pU_, pLower);
                const scalar nfp = deviceNormFactor(pv, dp_, bp_, ones_);
                pp = deviceJacobiBiCGStab(pv, bp_, dp_, nfp, ctl_.pTol(), ctl_.pRelTol(), ctl_.pMaxIter(), ctl_.pcgCheckEvery, ctl_.pMinIter());
            }
            else
            {
                const scalar nfp = deviceNormFactor(deviceLduView(dm,diagCp_,pU_,pLower), dp_, bp_, ones_);
                amgGalerkin(amg_, diagCp_, pU_, pLower);                                    // re-coarsen the pressure matrix
                pp = deviceAMGPCG(deviceLduView(dm,diagCp_,pU_,pLower), amg_, bp_, dp_, nfp, ctl_.pTol(), ctl_.pRelTol(), ctl_.pMaxIter(), ctl_.useGraph, ctl_.pcgCheckEvery, ctl_.corrScaling, ctl_.pMinIter());
            }
            if (nonOrthPass == 0) pp0 = pp;   // SIMPLE residualControl uses the FIRST pass's initial residual (OF convention)
            // the solve's p.correctBoundaryConditions() (fvMatrix::solve) evaluates a held face
            releaseHeldStart(1);
            // ...and a coded p patch (codedUpdate)
            if (codedPAtPressure())
            {
                codedEvaluate(1);
            }
            // pEqn.H's solve of p, one a pass: what PIMPLE residualControl reads (pimpleStep). Every pass of every pressure
            // corrector replaces the last one's (meshState::setSolverPerformance), so the test reads the step's last solve
            // against its first. CONTROLS, each said once and deliberately wrong: BRAE_CONTROL_PIMPLE_RESIDUAL_P_FIRST_PASS=1
            // records a corrector's first non-orthogonal pass only, as brae's res.p did; BRAE_CONTROL_PIMPLE_RESIDUAL_P_LAST_
            // CORRECTOR_REF=1 opens p's entry again at each pressure corrector of the first outer corrector, so its first solve
            // is that corrector's, as the reference brae stored from res.p was the last corrector's
            static const bool pFirstPass = std::getenv("BRAE_CONTROL_PIMPLE_RESIDUAL_P_FIRST_PASS") != nullptr;
            static const bool pLastRef = std::getenv("BRAE_CONTROL_PIMPLE_RESIDUAL_P_LAST_CORRECTOR_REF") != nullptr;
            static bool pControlSaid = false;
            if ((pFirstPass || pLastRef) && !pControlSaid)
            {
                pControlSaid = true;
                std::printf("  *** CONTROL %s: residualControl records p %s. This run is deliberately wrong. ***\n",
                            pFirstPass ? "BRAE_CONTROL_PIMPLE_RESIDUAL_P_FIRST_PASS"
                                       : "BRAE_CONTROL_PIMPLE_RESIDUAL_P_LAST_CORRECTOR_REF",
                            pFirstPass ? "at each corrector's first non-orthogonal pass only"
                                       : "from the first outer corrector's last pressure corrector");
            }
            if (pLastRef && outerPass_ == 0 && nonOrthPass == 0)
            {
                outerSolves_.erase(std::remove_if(outerSolves_.begin(), outerSolves_.end(),
                                                  [](const OuterSolve& o) { return o.field == "p"; }),
                                   outerSolves_.end());
            }
            if (!pFirstPass || nonOrthPass == 0)
            {
                recordOuterSolve("p", pp.initialResidual, pp.finalResidual);
            }
        }
        ctl_.finalInner = finalInnerCorrector;   // undo the per-pass narrowing (see the loop head)
        res.p = pp0.initialResidual;
        res.pFinal = pp.finalResidual;
        res.pIters = pp.nIterations;
        if (std::getenv("BRAE_SOLVER_DEBUG")) std::printf("    p %s iters=%d  init=%.2e final=%.2e\n",
                                                        (hasCyclic_||hasAMI_) ? (amiNonConforming_ ? "Jacobi-BiCGStab (non-conforming AMI)" : "Jacobi-PCG") : ((compressible_ && ctl_.transonic) ? "Jacobi-BiCGStab" : "AMG-PCG"), pp.nIterations, pp.initialResidual, pp.finalResidual);
        const DeviceLduView pview = deviceLduView(dm,diagCp_,pU_,pLower);
        DeviceBuffer<scalar> pfi;
        deviceMatrixFluxInternal(pview, dp_, pfi);
        deviceCopy(phiInt_, phiHi);
        deviceAxpy(-1.0, pfi, phiInt_);
        if (ctl_.nonOrth) deviceAxpy(-1.0, ffcP, phiInt_);   // phi -= faceFluxCorrection (continuity on non-orth faces)
        DeviceBuffer<scalar> pfb;
        deviceMatrixFluxBoundary(dbP_, pIC, pBC, dp_, pfb);
        deviceCopy(phiBnd_, phiHb);
        deviceAxpy(-1.0, pfb, phiBnd_);
        if (hasCyclic_) deviceCyclicCorrectFlux(cyc_, dp_, pJumpPtr());   // cyc_.phi -= ifCoeff*(p_nbr - p_own) : conservative periodic flux (pre-relax dp_)
        if (hasAMI_)    interfaceCorrectFlux(ami_, dp_, pAmiJumpPtr());       // ami_.phi -= ifCoeff*(interp(p_nbr) - p_own)
        if (hasCyclic_ && ctl_.nonOrth && ffcPcyc.size()) deviceAxpy(-1.0, ffcPcyc, cyc_.phi);   // cyclic-face non-orth flux correction (matches phiInt_ -= ffcP)
        if (hasAMI_ && ctl_.nonOrth && ffcPami.size()) deviceAxpy(-1.0, ffcPami, ami_.phi);       // AMI-face non-orth flux correction
        if (stageDumpActive() && stageDumpFirstOnly("pSolved"))
        {
            stageDump("stage_pSolved", dp_);         // straight out of the linear solver
            stageDump("stage_phiSolved", phiInt_);
            if (hasAMI_) stageDump("stage_ami_phiCorrected", ami_.phi);   // interface flux after the p correction
        }
        if (stageDumpActive() && stageDumpFirstOnly("pSolved")) stageDump("stage_pSolved", dp_);   // pre-relax, pre-limit
        // P3: straight out of the linear solve, BEFORE field relaxation -- the decisive quantity. If the
        // RHS and matrix still agree here and this does not, the defect is in the solve path (reference
        // handling, AMG-PCG, the boundary contribution in Amul, initial guess or stopping criterion)
        // rather than anywhere in the SIMPLE assembly upstream of it.
        if (pTraceActive())
        {
            pTraceDump("P3_pSolved", pTraceIt_, dp_);
            pTraceNote(pTraceIt_, "p_initialResidual", pp0.initialResidual);
            pTraceNote(pTraceIt_, "p_finalResidual",   pp.finalResidual);
            pTraceNote(pTraceIt_, "p_nIterations",     pp.nIterations);
        }
        // The last pass's solve ended in p.correctBoundaryConditions(), so p's freestream faces hold the blend
        // of the SOLVED cells under this pressure assembly's valueFraction; p.relax() then relaxes that boundary
        // value with the field. A blend of the relaxed cells is another number wherever the valueFraction
        // moved since prevIter was stored.
        if (freestreamStored())
        {
            DeviceBuffer<scalar> pbSolved;
            deviceBCValue(dbP_, dp_, pbSolved);
            deviceCopy(pbStored_, pbSolved);
            deviceScale(pbStored_, ctl_.pRelax());
            deviceAxpy(1.0 - ctl_.pRelax(), pbPrev_, pbStored_);
        }
        // ...and a totalPressure face, a fixedValue whose value the pressure assembly's updateCoeffs set: p.relax() blends it
        // with prevIter too, and that blend is what U = HbyA - rAtU*grad(p) reads below, what the next momentum assembly's
        // grad(p) and SIMPLEC terms read, and what OpenFOAM writes, until the next pressure assembly sets it again. On the
        // points that set it there (ofUpdatePoints_). MEASURED on incompressible/simpleFoam/windAroundBuildings from
        // OpenFOAM's iteration 20 under the tutorial's p relaxation 0.3, one iteration, every solve pinned: an outlet face
        // turning from inflow (-0.2309) to outflow wrote 0 where OpenFOAM writes 0.7 x -0.2309 = -0.1616 (the entry 1.0
        // off), and U on the outlet 2.6e-03 from OpenFOAM's (Arrhenius 5870755). CONTROL
        // BRAE_CONTROL_TOTAL_PRESSURE_UNRELAXED=1: the value the assembly set, unrelaxed, as before.
        static const bool tpUnrelaxed = std::getenv("BRAE_CONTROL_TOTAL_PRESSURE_UNRELAXED") != nullptr;
        if (hasTotalP_ && ofUpdatePoints_ && !tpUnrelaxed && ctl_.pRelax() < 1)
        {
            deviceRelaxTotalPressure(dbP_, tpPrev_, ctl_.pRelax());
        }
        // ...and a fixedMean face the same way: p.relax() blends the value this pressure assembly set with prevIter.
        // Under BRAE_CONTROL_FIXED_MEAN_AT_MOMENTUM the value is the momentum assembly's, unrelaxed, as before. CONTROL
        // BRAE_CONTROL_FIXED_MEAN_UNRELAXED=1: the pressure assembly's value, unrelaxed
        static const bool fixedMeanUnrelaxed = std::getenv("BRAE_CONTROL_FIXED_MEAN_UNRELAXED") != nullptr;
        if (fixedMeanAtPressure && !fixedMeanUnrelaxed && ctl_.pRelax() < 1 && fmPrev_.size() == dbP_.refValue.size())
        {
            const scalar alpha = ctl_.pRelax();
            const std::vector<scalar> prev = fmPrev_.host();
            std::vector<scalar> rv = dbP_.refValue.host();
            for (const auto& e : fixedMean_)
            {
                if (e.start < 0 || e.start + e.count > (label)rv.size())
                {
                    continue;
                }
                for (label i = e.start; i < e.start + e.count; ++i)
                {
                    // GeometricField::relax: prevIter + alpha*(value - prevIter), the same order of operations
                    rv[i] = prev[i] + alpha*(rv[i] - prev[i]);
                }
            }
            dbP_.refValue.copyFrom(rv);
        }
        // ...and a uniformDensityHydrostaticPressure, syringePressure or plenumPressure face: p.relax() blends the value the
        // assembly set with prevIter, which for the first is the file's value at the first iteration (its dictionary
        // constructor reads it, .C:66-69). MEASURED on the bc row rhoSimpleFoam/uniformDensityHydrostaticPressure (p
        // relaxation 0.3) with the formula unrelaxed: alphat 1.17e-06 from OpenFOAM on the outlet (Arrhenius 6724584).
        // CONTROL BRAE_CONTROL_HYDROSTATIC_P_UNRELAXED=1: unrelaxed
        static const bool uhUnrelaxed = std::getenv("BRAE_CONTROL_HYDROSTATIC_P_UNRELAXED") != nullptr;
        if (!relaxFacesP_.empty() && !uhUnrelaxed && ctl_.pRelax() < 1 && uhPrev_.size() == dbP_.refValue.size())
        {
            const scalar alpha = ctl_.pRelax();
            const std::vector<scalar> prev = uhPrev_.host();
            std::vector<scalar> rv = dbP_.refValue.host();
            for (const label f : relaxFacesP_)
            {
                // GeometricField::relax: prevIter + alpha*(value - prevIter)
                rv[f] = prev[f] + alpha*(rv[f] - prev[f]);
            }
            dbP_.refValue.copyFrom(rv);
        }
        // ...and a p table's faces the same way (GeometricField::relax, GeometricField.C:1099-1114, boundary included).
        // CONTROL BRAE_CONTROL_P_TABLE_UNRELAXED=1: the pressure assembly's value, unrelaxed
        static const bool pTablesUnrelaxed = std::getenv("BRAE_CONTROL_P_TABLE_UNRELAXED") != nullptr;
        if (pTablesAtPressure && !pTablesUnrelaxed && ctl_.pRelax() < 1 && ptPrev_.size() == dbP_.refValue.size())
        {
            const scalar alpha = ctl_.pRelax();
            const std::vector<scalar> prev = ptPrev_.host();
            std::vector<scalar> rv = dbP_.refValue.host();
            for (const PTable& e : pTables_)
            {
                for (label i = e.start; i < e.start + e.count; ++i)
                {
                    const std::size_t j = static_cast<std::size_t>(i);
                    rv[j] = prev[j] + alpha*(rv[j] - prev[j]);
                }
            }
            dbP_.refValue.copyFrom(rv);
        }
        // ...and a fixedFluxPressure face too: p.relax() assigns it prevIter + alpha*(solved - prevIter) (operator==), and
        // U = HbyA - rAU*grad(p) reads that blend; only then does `if (pLimited) p.correctBoundaryConditions()` set it back
        // to p_c + gradient/deltaCoeffs (rhoSimpleFoam pEqn.H:83-103, pcEqn.H:97-115; pressureControl.C:231-258 returns
        // true whenever pMin or pMax is set). brae read p_c + gradient/deltaCoeffs at the correction, which differs by
        // (1 - alpha)(g_new - g_prevIter)/deltaCoeffs. MEASURED on the bc_rows rho fixture's fixedFluxPressure row (p
        // relaxation 0.3), every iteration written: iteration 1 within 2.8e-12 of OpenFOAM in every field (the gradient
        // starts and stays ~0), iteration 2 p and phi within 2.5e-11 but U 1.9e-04 off, 6.6e-02 in k by iteration 20
        // (Arrhenius 6703550, 6703247). Under no pressure limit OpenFOAM keeps the blend until the next solve, which this
        // does not carry, so it is taken only where the limit re-evaluates. CONTROL BRAE_CONTROL_FIXED_FLUX_PRESSURE_UNRELAXED=1:
        // p_c + gradient/deltaCoeffs at the correction, as before.
        static const bool ffpUnrelaxed = std::getenv("BRAE_CONTROL_FIXED_FLUX_PRESSURE_UNRELAXED") != nullptr;
        const bool ffpRelax = compressible_
                           && (rc_.limitMaxP || rc_.limitMinP)
                           && ofUpdatePoints_
                           && !ffpUnrelaxed
                           && ctl_.pRelax() < 1
                           && dbP_.nSnGradFaces > 0
                           && ffpPrev_.size() == static_cast<std::size_t>(dbP_.n);
        DeviceBuffer<scalar> ffpBlend;
        if (ffpRelax)
        {
            // GeometricField::relax's order of operations: prevIter + alpha*(this - prevIter)
            deviceBCValue(dbP_, dp_, ffpBlend);
            deviceAxpy(-1.0, ffpPrev_, ffpBlend);
            deviceScale(ffpBlend, ctl_.pRelax());
            deviceAxpy(1.0, ffpPrev_, ffpBlend);
        }
        deviceScale(dp_, ctl_.pRelax());
        deviceAxpy(1.0 - ctl_.pRelax(), pPrev, dp_);
        if (stageDumpActive() && stageDumpFirstOnly("pRelaxed")) stageDump("stage_pRelaxed", dp_);
        if (pTraceActive()) pTraceDump("P4_pRelaxed", pTraceIt_, dp_);   // after p.relax()
        DeviceBuffer<scalar> pbv2;
        deviceBCValue(dbP_, dp_, pbv2);
        if (freestreamStored()) deviceStoredFreestreamValues(dbP_, pbStored_, pbv2);
        if (ffpRelax)
        {
            takeMaskedK<<<nBlocks(dbP_.n), TPB>>>(
                dbP_.n,
                dbP_.snGradMask.data(),
                ffpBlend.data(),
                pbv2.data());
            cudaCheck(cudaGetLastError(), "fixedFluxPressure relaxed boundary");
        }
        if (pTraceActive()) pTraceDump("P5_pBoundary", pTraceIt_, pbv2);   // after BC evaluation
        DeviceBuffer<scalar> gnx,gny,gnz;
        deviceGradOf(dm, dp_, pbv2, ctl_.gradPLeastSq, scalar(0), gnx, gny, gnz);
        if (hasCyclic_) deviceCyclicAddGrad(cyc_, dp_, dm.V, gnx, gny, gnz, pJumpPtr());   // + cyclic-face contribution to grad(p)
        if (hasAMI_)    interfaceAddGrad(ami_, dp_, dm.V, gnx, gny, gnz, pAmiJumpPtr());       // + AMI-face contribution to grad(p)
        DeviceBuffer<scalar>* gn[3]={&gnx,&gny,&gnz};
        // SIMPLEC: rAtU. Into U's own block: the corrector reads HbyA, rAtU and grad(p), never U, and a solver
        // graph keyed on the field it solves finds the field where it was. A new block moved in each iteration put
        // U wherever the pool's free list stood, and once the momentum source went back after the pressure phase
        // (step 4) those addresses stopped recurring: the BiCGStab graph cache, keyed on psi and never evicted,
        // took an entry an iteration (implicitAMI 101 after 100 iterations, 5 before; BRAE_CACHE_STATS, GB10).
        // BRAE_CONTROL_U_CORRECTOR_NEW_BLOCK=1, a gate's CONTROL, deliberately wrong: the new block moved in, as
        // before (tests/bicg_graph_cache_bounded.sh).
        static const bool newBlockControl = std::getenv("BRAE_CONTROL_U_CORRECTOR_NEW_BLOCK") != nullptr;
        for (int kk = 0; kk < 3; ++kk)
        {
            if (newBlockControl)
            {
                DeviceBuffer<scalar> Un;
                deviceCorrector(HbyA[kk], rAtU, *gn[kk], Un);
                Uk_[kk] = std::move(Un);
            }
            else
            {
                deviceCorrector(HbyA[kk], rAtU, *gn[kk], Uk_[kk]);
            }
        }
        // pEqn.H's U.correctBoundaryConditions(): swirlFanVelocity's updateCoeffs runs at every evaluate (it never sets
        // updated(), swirlFanVelocityFvPatchField.C:242-250) on p's pair as the solve's evaluate left it
        evaluateSwirlPressure();
        updateSwirlJump(time_, true);
        // the assignment's boundary value on a patch a mapped U patch samples, before the evaluate below (unit MAP2)
        captureMapped2Assigned(rAtU, gn, pbv2);
        // pEqn.H's U.correctBoundaryConditions() evaluates a held face (the first, with no momentum predictor)
        releaseHeldStart(0);
        if (hasWedge_) deviceUpdateWedge(dbU_, Uk_[0], Uk_[1], Uk_[2]);   // pEqn.H's U.correctBoundaryConditions()
        // maxwellSlipU: the solve's evaluate cleared updated(), so this evaluate runs its updateCoeffs first, on T_b as this
        // iteration's thermo.correct() left it (maxwellSlipUFvPatchVectorField.C:148-192); the value it leaves is what the
        // next assembly's fvc::grad(U) reads (UbMaxwell_). setMaxwellSlip refuses the pass with no momentum predictor,
        // where the patch would still be updated() here
        updateMaxwellSlipU();
        // supersonicFreestream by the same rule, on the corrected cells and p's patch values after p.relax() (pbv2)
        updateSupersonicFreestreamU(pbv2);
        if (hasSym_)   deviceUpdateSymmetry(dbU_, Uk_[0], Uk_[1], Uk_[2]); // ...for the symmetry patches too (item 13)
        if (!maxwell_.empty())
        {
            for (int k = 0; k < 3; ++k)
            {
                deviceBCValue(dbU_.comp[k], Uk_[k], UbMaxwell_[k]);
            }
        }
        // advective, before the stored values below take the blend: that same evaluate finds the patch not updated() whenever
        // U was evaluated since the assembly -- by the momentum solve, or by the corrector before -- and runs updateCoeffs on
        // the flux this corrector made before it blends (mixedFvPatchField.C:234-237). The first corrector of a pass with no
        // momentum predictor keeps the assembly's coefficients, as inletOutlet's switch below does.
        // CONTROL BRAE_CONTROL_ADVECTIVE_ASSEMBLY_ONLY=1: the assembly's coefficients for the whole pass
        static const bool advAssemblyOnly = std::getenv("BRAE_CONTROL_ADVECTIVE_ASSEMBLY_ONLY") != nullptr;
        // mapped, at the same evaluate and by the same rule: it samples the corrected U unless the patch is still updated()
        // from the assembly (mappedFixedValueFvPatchField.C:114-135). CONTROL BRAE_CONTROL_MAPPED_ASSEMBLY_ONLY=1: the
        // assembly's sample for the whole pass
        static const bool mappedAssemblyOnly = std::getenv("BRAE_CONTROL_MAPPED_ASSEMBLY_ONLY") != nullptr;
        if (!mapped_.empty() && !mappedAssemblyOnly && (ctl_.innerCorrector > 0 || ctl_.momentumPredictor))
        {
            updateMappedInlets();
        }
        // ...and the rest of the family (unit MAP2), by the same rule
        if (!mapped2U_.empty() && !mappedAssemblyOnly && (ctl_.innerCorrector > 0 || ctl_.momentumPredictor))
        {
            updateMapped2U(/*atAssembly=*/false);
        }
        // ...and mappedFlowRate, from the corrected flux (mappedFlowRateFvPatchVectorField.C:107-182). outletMappedUniformInlet
        // keeps its value through the time index (.C:298) and the timeVaryingMappedFixedValue table its time: neither moves
        if (!mappedFlowRateU_.empty() && !mappedAssemblyOnly && (ctl_.innerCorrector > 0 || ctl_.momentumPredictor))
        {
            updateMappedFlowRateU();
        }
        if (hasAdvective_ && !advAssemblyOnly && (ctl_.innerCorrector > 0 || ctl_.momentumPredictor))
        {
            updateAdvective();
        }
        // ...and permeableAlphaPressureInletOutletVelocity: the solve's evaluate cleared updated(), so this
        // U.correctBoundaryConditions() re-runs its updateCoeffs (mixedFvPatchField.C:234-237) on the flux just corrected,
        // and the value it stores is blended with those coefficients. So it runs before U's stored patch values are taken
        // below: taken first, they kept the momentum assembly's valueFraction, and the next assembly's fvc::grad(U) (the
        // stress term's, mixedMask faces from UbStored_) read the cell value where OpenFOAM's reads phi/magSf*n. MEASURED
        // on the bc_rows simpleFoam permeable fixture at iteration 2: d(Ux)/dx in an inlet cell 320.6 against OpenFOAM's
        // -8032.5, the momentum source off in the 16 inlet cells and their neighbours alone (Arrhenius 6710411); with the
        // update here the three permeable rows are green (Arrhenius 6710996). CONTROL
        // BRAE_CONTROL_PERMEABLE_U_AFTER_STORED=1: the update after the stored values are taken, as before.
        static const bool permAfterStored = std::getenv("BRAE_CONTROL_PERMEABLE_U_AFTER_STORED") != nullptr;
        if (!permAfterStored)
        {
            updatePermeableU();
        }
        // ...and the pressure-driven velocity inlets, by the same rule: the solve's evaluate cleared updated(), so this
        // U.correctBoundaryConditions() runs their updateCoeffs on the corrected flux (fvPatchField::evaluate,
        // mixedFvPatchField.C:234-237), and the value it leaves is what the next assembly's grad(U) and the write read.
        // The first corrector of a pass with no momentum predictor is the exception, as for advective above: nothing has
        // evaluated U since the assembly, so the patch is still updated() and keeps the assembly's coefficients.
        // CONTROL BRAE_CONTROL_PRESSURE_FLUX_U_ASSEMBLY_ONLY=1: the momentum assembly's coefficients for the whole pass.
        static const bool pfAssemblyOnly = std::getenv("BRAE_CONTROL_PRESSURE_FLUX_U_ASSEMBLY_ONLY") != nullptr;
        if (!pfAssemblyOnly && (ctl_.innerCorrector > 0 || ctl_.momentumPredictor))
        {
            updatePressureFluxU();
        }
        // ...but where the patch is still updated() a fixedValue kind keeps what the corrector's `U = HbyA -
        // rAtU*fvc::grad(p)` assigns it through its own operator=, n*(n & U_b) or its kin
        // (pressureInletVelocityFvPatchVectorField.C:152-158, pressureInletUniformVelocity...C:109-115,
        // pressureDirectedInletVelocity...C:188-194), U_b that assignment's patch value. This driver does not form it
        // (interFoam's loops do, from their own assignment: assignFromCellsWhileUpdated), so it refuses by name rather
        // than keep the assembly's value.
        else if (pfHasFixedKind_ && !pfAssemblyOnly)
        {
            throw std::runtime_error("brae: a pressureInletVelocity, pressureInletUniformVelocity or "
                                     "pressureDirectedInletVelocity U patch under `momentumPredictor no`: at the first "
                                     "corrector OpenFOAM keeps the value U's assignment gives it through the condition's "
                                     "operator=, which this driver does not form. Refusing rather than keeping the "
                                     "momentum assembly's value.");
        }
        // ...and a coded U patch's evaluate, at every corrector's U.correctBoundaryConditions() (codedUpdate)
        codedEvaluate(0);
        // ...and a swirlFlowRateInletVelocity under a mass flux, by the same rule: its updateCoeffs reads rho's patch values
        // as they stand (swirlFlowRateInletVelocityFvPatchVectorField.C:181-184)
        if (ctl_.innerCorrector > 0 || ctl_.momentumPredictor)
        {
            updateSwirlFlowRateMassU();
        }
        // ...and the flow-rate outlets, by the same rule, from the corrected cells (their updateCoeffs reads
        // patchInternalField, flowRateOutletVelocityFvPatchVectorField.C:154). CONTROL
        // BRAE_CONTROL_SCALED_PROFILE_U_ASSEMBLY_ONLY=1: the momentum assembly's profile for the whole pass.
        static const bool spAssemblyOnly = std::getenv("BRAE_CONTROL_SCALED_PROFILE_U_ASSEMBLY_ONLY") != nullptr;
        if (!spAssemblyOnly && (ctl_.innerCorrector > 0 || ctl_.momentumPredictor))
        {
            updateScaledProfileU();
        }
        // ...and fixedMean / fixedMeanOutletInlet on U, by the same rule: their updateCoeffs reads patchInternalField
        // (fixedMeanFvPatchField.C:108, fixedMeanOutletInletFvPatchField.C:117), so U.correctBoundaryConditions() after
        // U = HbyA - rAU*grad(p) takes the corrected cells. MEASURED on the bc rows' inlet with the assembly's values kept:
        // U 4.8e-04 (simpleFoam) and p 1.9e-03 (pimpleFoam) from OpenFOAM at step 20 (Arrhenius 6740253). CONTROL
        // BRAE_CONTROL_FIXED_MEAN_U_ASSEMBLY_ONLY=1: the momentum assembly's values for the whole pass
        static const bool fmUAssemblyOnly = std::getenv("BRAE_CONTROL_FIXED_MEAN_U_ASSEMBLY_ONLY") != nullptr;
        if (!fmUAssemblyOnly && (ctl_.innerCorrector > 0 || ctl_.momentumPredictor))
        {
            updateFixedMeanU();
        }
        // ...and fixedShearStress by the same rule, from the corrected cells and nuEff on the patch
        // (fixedShearStressFvPatchVectorField.C:99-126); where the patch is still updated() it keeps the assembly's value,
        // fixedValue's operator= being disabled (fixedValueFvPatchField.H). CONTROL
        // BRAE_CONTROL_FIXED_SHEAR_STRESS_ASSEMBLY_ONLY=1: the assembly's value for the whole pass
        static const bool fssAssemblyOnly = std::getenv("BRAE_CONTROL_FIXED_SHEAR_STRESS_ASSEMBLY_ONLY") != nullptr;
        if (!fssAssemblyOnly && (ctl_.innerCorrector > 0 || ctl_.momentumPredictor))
        {
            updateFixedShearStressU();
        }
        // ...and pressurePIDControlInletVelocity by the same rule, on the corrected p (.C:211-348). CONTROL
        // BRAE_CONTROL_PID_CONTROL_ASSEMBLY_ONLY=1: the assembly's value for the whole pass
        static const bool pidAssemblyOnly = std::getenv("BRAE_CONTROL_PID_CONTROL_ASSEMBLY_ONLY") != nullptr;
        if (!pidAssemblyOnly && (ctl_.innerCorrector > 0 || ctl_.momentumPredictor))
        {
            updatePIDControlU();
        }
        // ...and fluxCorrectedVelocity's evaluate at every corrector: it re-forms the value from the cells and the corrected
        // flux whether or not the patch is updated() (.C:96-121)
        updateFluxCorrectedU();
        // ...and the freestream faces: that evaluate finds them not updated() (the momentum solve's evaluate
        // cleared the flag), so it runs updateCoeffs first -- the valueFraction from the stored Up the momentum
        // solve left -- and then blends the corrected cells. The closures read U's boundary after this.
        if (freestreamStored())
        {
            deviceUpdateMixedFreestream(dbU_, dbP_, phiBnd_, Uk_[0], Uk_[1], Uk_[2],
                                        compressible_ ? &rhoBnd_ : nullptr, /*which=*/1,
                                        &UbStored_[0], &UbStored_[1], &UbStored_[2]);
            for (int k = 0; k < 3; ++k) deviceBCValue(dbU_.comp[k], Uk_[k], UbStored_[k]);
        }
        // ...AND THE FLUX-CONDITIONAL CLASSES, which that same correctBoundaryConditions moves.
        // inletOutlet's valueFraction is neg(phi) and pressureInletOutletVelocity's typing is the flux
        // sign, both set inside updateCoeffs -- which evaluate() runs whenever the patch is not still
        // updated() (mixedFvPatchField.C:234-237). This loop applied them ONCE per outer iteration, at
        // the momentum assembly, so correctors 2..N ran on the switch the assembly left while
        // OpenFOAM's had moved to the flux each corrector produced. THE FIRST corrector of a pass with
        // no momentum predictor is the exception, and is OpenFOAM's own: nothing has evaluated U since
        // the assembly, so its patches are still updated() and keep the assembly's coefficients -- the
        // rule interFoam's loop carries as DeviceUBoundaryCall::evaluateStillUpdated. With a momentum
        // predictor its solve ends in an evaluate, which clears the flag, so every corrector switches.
        // BRAE_IO_NO_CORRECTOR_REFRESH=1 restores the behaviour before this correction -- the switch
        // left at the momentum assembly's flux for the whole pass. An instrument, not a mode, and it
        // is the CONTROL a gate for this needs: THERE IS NO SUCH GATE YET, and here is why, measured
        // on RAS/TJunction (two inletOutlet outlets, nCorrectors 2) with the flips COUNTED. Of the 50
        // io faces, exactly 25 ever change type, once, at corrector 0 of the FIRST step -- and they
        // change from the zeroGradient the assembly's phi = 0 implies to fixedValue at the inletValue,
        // with the case starting from rest, so U_cell is itself ~0 = inletValue and the two states
        // COINCIDE. Every later step: 0 of 50. Three stagings were built to force more (a p0 table
        // crossing the outlet's own pressure, and a large reversal at ten times the step) and each
        // read the same digits with the refresh and without it.
        // WHAT A DISCRIMINATING CASE NEEDS, from that: the flip must happen WITHIN a step, between
        // correctors -- a flip between steps is caught by the assembly call above and this one never
        // sees it -- AND the patch's velocity must be far from the inletValue when it happens, which
        // means a developed flow reversing at an outlet face that still carries a large tangential
        // velocity. Until such a case exists this correction is faithful-but-unwitnessed, and saying
        // so is the point of this comment.
        static const bool ioRefreshOff = (std::getenv("BRAE_IO_NO_CORRECTOR_REFRESH") != nullptr);
        if (!ioRefreshOff && (ctl_.innerCorrector > 0 || ctl_.momentumPredictor))
        {
            deviceUpdateInletOutlet(dbU_, phiBnd_);
            // ...and U's stored patch values are that evaluate's, taken after the switch: the next corrector's
            // freestreamPressure reads them as Up (freestreamPressureFvPatchScalarField.C:115-119), and on a face this
            // corrector turned to inflow OpenFOAM's is the inletValue where the stored values above, taken before the
            // switch, held the cell's. MEASURED on the bc_rows pimpleFoam/freestream row (U freestream, p freestreamPressure
            // on the top): 5 of the 40 top faces inflow after step 1's first corrector in OpenFOAM, step 1's second p
            // solve starting from residual 0.06620 in brae against OpenFOAM's 0.06608, k 2.738e-03 off by step 20
            // (Arrhenius 6711137), 1.8e-11 with the values after the switch (6715727). CONTROL
            // BRAE_CONTROL_FREESTREAM_UP_BEFORE_SWITCH=1: the values from before the switch, as before (2.738e-03 again,
            // 6715728)
            static const bool upBeforeSwitch = std::getenv("BRAE_CONTROL_FREESTREAM_UP_BEFORE_SWITCH") != nullptr;
            if (freestreamStored() && !upBeforeSwitch)
            {
                for (int k = 0; k < 3; ++k)
                {
                    deviceBCValue(dbU_.comp[k], Uk_[k], UbStored_[k]);
                }
            }
        }
        // pEqn.H's U.correctBoundaryConditions() is an evaluate whatever the switch did: the inletOutlet faces' stored
        // value is now the blend of the corrected cells, what the next momentum assembly's grad(U) reads
        if (ioStoredU())
        {
            for (int k = 0; k < 3; ++k)
            {
                deviceBCValue(dbU_.comp[k], Uk_[k], UbIo_[k]);
            }
        }
        // pressureInletOutletVelocity moves here too, on pimpleStep and step(). Its updateCoeffs ends in its own
        // evaluate (pressureInletOutletVelocityFvPatchVectorField.C:180-183), which clears updated(), so
        // every U.correctBoundaryConditions() re-runs it, the first corrector's included: valueFraction
        // neg(phi)(I - nn) from the flux this corrector just made, then the blend of the corrected cells.
        // Left at the momentum assembly's switch, the patch stayed zeroGradient through all of step 1 on
        // RAS/TJunction, where phi starts at zero: brae's tangential inlet velocity was -1.69e-6 at the
        // edge faces where OpenFOAM's is 0, and the next corrector's total pressure read it. Same
        // directionMixed form as the assembly's call; rhoSimpleStep takes it too. step() kept the assembly's switch
        // while the form re-applied here was the LEGACY one (every inflow component fixed at n(n.U_cell)), which on
        // TJunction moved U from 7.078e-03 to 7.690e-02 against OpenFOAM, ten steps of 0.002; with the directionMixed
        // form it takes this point (windAroundBuildings, step()). CONTROL BRAE_CONTROL_PIOV_ASSEMBLY_ONLY=1: the
        // assembly's switch for the whole step, as before.
        static const bool piovAssemblyOnly = (std::getenv("BRAE_CONTROL_PIOV_ASSEMBLY_ONLY") != nullptr);
        if (hasPiov_ && ofUpdatePoints_ && !piovAssemblyOnly)
        {
            deviceUpdatePressureInletOutletVelocity(dbU_, phiBnd_, Uk_[0], Uk_[1], Uk_[2], /*directionMixed=*/true);
        }
        if (permAfterStored)
        {
            updatePermeableU();
        }
        // ...and flowRateInletVelocity, on rhoSimpleStep: the same U.correctBoundaryConditions() re-runs its updateCoeffs
        // (flowRateInletVelocityFvPatchVectorField.C:201-238, the updated flag cleared by the solve's evaluate) against rho's
        // patch values as they stand there, which on the SIMPLEC path are pcEqn.H's first line's, not the previous tail's the
        // momentum assembly read. That value is what OpenFOAM writes, and what the turbulence correction's inlets read
        // (turbulentIntensityKineticEnergyInlet's 1.5 (I |U_b|)^2). MEASURED on squareBend (S1 of
        // tests/rho_update_points_vs_openfoam.sh), every solve pinned: with heRhoThermo's registered rho_b from the p before the
        // solve, the assembly's inlet U was written, 7.2e-02 off OpenFOAM at iteration 2 (Arrhenius 6296225). A pEqn.H case
        // reads the same rho_b at both points, and an incompressible step the same rate. CONTROL
        // BRAE_CONTROL_FLOWRATE_ASSEMBLY_ONLY=1: the momentum assembly's value, as before.
        static const bool flowRateAssemblyOnly = std::getenv("BRAE_CONTROL_FLOWRATE_ASSEMBLY_ONLY") != nullptr;
        if (compressible_ && ofUpdatePoints_ && !flowRateAssemblyOnly)
        {
            updateFlowRateInlets();
        }
        // limitVelocity (fvOptions.correct): clamp |U| <= max on the corrected (output) velocity. OF clamps after the
        // momentum predictor; cf clamps the post-corrector U so the WRITTEN field is bounded (matches OF's output).
        if (limUActive_) deviceFvoLimitVelocity(limUCells_, limUMax_, Uk_[0], Uk_[1], Uk_[2]);
        // meanVelocityForce.correct -- OF pimpleFoam pEqn.H's LAST fvOptions.correct(U), i.e. after
        // U = HbyA - rAU*grad(p), next to limitVelocity (the other fvOptions constraint applied here).
        //
        // THE POSITION IS THE POINT. This ran before H()/HbyA was built, so HbyA was formed from the
        // corrected velocity and the corrector U = HbyA - rAU*grad(p) then overwrote it -- the step
        // ended with the mean velocity wherever the pressure solve left it rather than pinned at Ubar.
        // The source kept driving to make up a deficit that the next correction had already erased, so
        // the mean climbed anyway: 0.386 against OpenFOAM's 0.129 with Ubar = 0.1335. Applying it last,
        // as OF does, is what actually holds the mean.
        // dGradP = relax*(|Ubar| - magUbarAve)/rAUave; accumulate gradP_; correct U += flowDir*rAU*dGradP. Reductions
        // and the body force/correction use maskV/mask01 so selectionMode all (whole field) and cellZone both work.
        if (mvfActive_)
        {
            const scalar magUbarAve = (mvfFlowDir_.x*deviceDot(Uk_[0], mvfMaskV_) + mvfFlowDir_.y*deviceDot(Uk_[1], mvfMaskV_)
                                     + mvfFlowDir_.z*deviceDot(Uk_[2], mvfMaskV_)) / mvfVtot_;
            const scalar rAUave = deviceDot(rAU, mvfMaskV_) / mvfVtot_;
            const scalar dGradP = mvfRelax_ * (mvfUbarMag_ - magUbarAve) / rAUave;
            // ASSIGN, never accumulate -- OF meanVelocityForce::correct sets dGradP_ outright
            // (meanVelocityForce.C:170), so a second correct() in the same matrix REPLACES the first
            // rather than adding to it. Only constrain() folds an increment into the running total, and
            // it does so once per momentum-matrix build.
            //
            // brae accumulated on every call. With OF's own call pattern -- correct(U) after the
            // momentum predictor AND again after U = HbyA - rAU*grad(p) -- that is two increments
            // banked per step where OF banks one, so the driving pressure gradient grew about twice as
            // fast as the flow could respond. The result is a feedback loop that oscillates with
            // GROWING amplitude rather than settling: measured on LES/periodicPlaneChannel, gradP went
            // 0.116 -> 0.229 -> -0.143 -> -0.382 -> 0.600 while the mean velocity it is supposed to
            // pin at Ubar = 0.1335 ran away to 1.476 -- eleven times the target, L2rel(U) = 1.00e+01
            // against OpenFOAM, which held 0.129 throughout.
            mvfDGradP_ = dGradP;
            if (std::getenv("BRAE_MVF_DEBUG")) std::printf("    mvf: magUbarAve=%.6g rAUave=%.6g dGradP=%.6g gradP=%.6g\n", magUbarAve, rAUave, dGradP, mvfGradP0_ + mvfDGradP_);
            DeviceBuffer<scalar> rAUm;
            deviceHadamard(rAUm, rAU, mvfMask01_);              // rAU in the selection, 0 else
            deviceAxpy(mvfFlowDir_.x*dGradP, rAUm, Uk_[0]);
            deviceAxpy(mvfFlowDir_.y*dGradP, rAUm, Uk_[1]);
            deviceAxpy(mvfFlowDir_.z*dGradP, rAUm, Uk_[2]);
        }
        // ...and the last line of OF's pEqn.H: make the flux this corrector produced relative to the mesh
        // motion. phiHbyA is an ABSOLUTE flux (fvc::flux(HbyA)), so phi = phiHbyA - pEqn.flux() is too;
        // the next corrector rebuilds it absolute again, so this runs per corrector exactly as OF does.
        // No-op on a static mesh.
        // pEqn.H's last two lines, in order: correct the face velocity from the ABSOLUTE flux, THEN make
        // the flux relative. Swapping them would feed Uf a relative flux and lose the mesh motion twice.
        correctUf();
        makeFluxRelative(fvp_, dm_.nInternalFaces);
    }

    // 1 on an inletOutlet face of f whose dictionary constructor leaves valueFraction 0, on the uncoupled boundary layout
    std::vector<label> DeviceSimpleSolver::ioFreshAtConstruction(
        const GeometricField<scalar>& f,
        const std::vector<FvPatch>& fvp)
    {
        std::vector<label> fresh;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type))
            {
                continue;
            }
            const bool isFresh = f.boundary[pi]->bcCategory() == 3 && !f.boundary[pi]->constructedFullyFixed();
            for (label i = 0; i < fvp[pi].size; ++i)
            {
                fresh.push_back(isFresh ? 1 : 0);
            }
        }
        return fresh;
    }

    void DeviceSimpleSolver::enterOpenFoamUpdatePoints()
    {
        if (ofUpdatePoints_)
        {
            return;
        }
        // kEpsilon's, the kOmegaSST family's and the SpalartAllmaras family's k and epsilon|omega (nuTilda) switch at the
        // turbulence correction on these points (correctTurbulence), so the first step's earlier readers -- the 'calculated'
        // nut patches in the momentum assembly's nuEff, and the stored values the limiter's gradients take -- meet an
        // inletOutlet face before any switch. OpenFOAM's stored patch value is the file's `value` there; brae's construction
        // state is fixedValue(inletValue). MEASURED on RAS/TJunction restarted from brae's own 0.01 (every outlet2 face
        // outflow, the file's k the cells' 0.048 to 0.10 against inletValue 0.2): U 6.3e-04 off the uninterrupted run at
        // 0.02, all of it behind outlet2; with TJunctionFan's inlet 1.4e-04. From rest (value == inletValue) it changes
        // nothing. The seed the other drivers' closures take (DeviceBoundary::ioStored); BRAE_IO_STORED=0 is its control.
        static const bool turbSwitchAtMomentum = std::getenv("BRAE_CONTROL_TURB_SWITCH_AT_MOMENTUM") != nullptr;
        if (!turbSwitchAtMomentum && switchesAtTurbulenceCorrection(ctl_) && ioStoredEnabled())
        {
            // ...but not a face whose constructor fixed it (valueFraction 1, atmBoundaryLayerInletK and Omega): its snGrad() is
            // (refValue - cell)*deltaCoeffs from the start, which a fresh face's 0 replaced in F1's CDkOmega at the first
            // turbulence correction. MEASURED on the bc_rows atmBoundaryLayerInlet rows (k and omega ABL inlets, kOmegaSST):
            // simpleFoam p 1.8e-05, pimpleFoam k 3.1e-04, the pimpleFoam error a pulse leaving the inlet at the first step;
            // the kEpsilon rows, which have no F1, at 1e-11 (Arrhenius 6698956, 6703936).
            // CONTROL BRAE_CONTROL_IO_FRESH_ALL=1: every inletOutlet face fresh, as before.
            static const bool freshAll = std::getenv("BRAE_CONTROL_IO_FRESH_ALL") != nullptr;
            if (freshAll || ioFreshCtor_[0].empty())
            {
                dbK_.ioFresh.copyFrom(dbK_.ioMask.host());
            }
            else
            {
                dbK_.ioFresh.copyFrom(ioFreshCtor_[0]);
            }
            if (freshAll || ioFreshCtor_[1].empty())
            {
                dbEps_.ioFresh.copyFrom(dbEps_.ioMask.host());
            }
            else
            {
                dbEps_.ioFresh.copyFrom(ioFreshCtor_[1]);
            }
        }
        ofUpdatePoints_ = true;
    }

    DeviceSimpleResidual DeviceSimpleSolver::step()
    {
        const DeviceMesh& dm = dm_;
        DeviceSimpleResidual res;
        // simpleFoam's boundary updates at OpenFOAM's points, pimpleStep's (simpleFoam.C:112-117 is pimpleFoam's order with one
        // outer and one inner corrector, and the same fvMatrix constructors and evaluates move the same boundaries): k and
        // epsilon|omega|nuTilda switched, and the turbulent inlets made from U's and k's patch values, at the turbulence
        // correction; the limiters' gradients on the stored values; totalPressure and p inletOutlet at the pressure assembly;
        // pressureInletOutletVelocity after the momentum solve and the correction; the wall nut held from correctNut. The
        // momentum assembly took them all before, from the flux the iteration started with and the refValue form of the
        // inlets. MEASURED against OpenFOAM v2412, every solve pinned: incompressible/simpleFoam/squareBend from rest (a
        // turbulentIntensityKineticEnergyInlet and turbulentMixingLengthDissipationRateInlet), iteration 1, nut on the inlet
        // 3.4 from OpenFOAM, 4.2e-04 with these points; windAroundBuildings from OpenFOAM's iteration 20 at p relaxation 1,
        // U on its pressureInletOutletVelocity outlet 9.2e-04, 7.4e-08 (Arrhenius 5870755, 5870922). pitzDaily, which has
        // no such patch, is the same to the bit either way. rhoSimpleStep takes the same points (see there). CONTROL
        // BRAE_CONTROL_STEADY_UPDATE_POINTS_LEGACY=1: the momentum assembly's points, as before.
        static const bool legacyPoints = std::getenv("BRAE_CONTROL_STEADY_UPDATE_POINTS_LEGACY") != nullptr;
        if (!legacyPoints)
        {
            enterOpenFoamUpdatePoints();
        }
        // BRAE_PHASE_TIME=1: the wall time of each phase of the iteration, the device drained at every
        // boundary (so the sum is a little above an untimed iteration's). The share each phase takes is
        // the number to have before optimising one of them.
        static const bool phaseTime = std::getenv("BRAE_PHASE_TIME") != nullptr;
        using PhaseClock = std::chrono::steady_clock;
        PhaseClock::time_point phaseT0;
        if (phaseTime)
        {
            cudaDeviceSynchronize();
            phaseT0 = PhaseClock::now();
        }
        auto phaseMs = [&]()
        {
            cudaDeviceSynchronize();
            const PhaseClock::time_point t = PhaseClock::now();
            const double ms = std::chrono::duration<double, std::milli>(t - phaseT0).count();
            phaseT0 = t;
            return ms;
        };
        // BRAE_POOL_STATS=1 attributes the device pool's growth and peak to these phases
        detail::devicePool().phase("momentum");
        solveMomentumPredictor(res);
        const double msU = phaseTime ? phaseMs() : 0.0;
        detail::devicePool().phase("pressure");
        // This driver assembles the momentum matrix again before its next H() and captures neither phase in a graph,
        // so the pressure phase hands the matrix's off-diagonals and the momentum source back as soon as HbyA's flux
        // is taken. The next sources part rewrites relaxSrc whole before any read (the lifetime audit, 2026-10-17:
        // dead at momentum entry under both poisons). They went back after this phase before (step 4); in it, they
        // stop counting toward the pressure phase's peak too. The stress term's workspace goes back at its last use,
        // in the momentum phase.
        correctPressureVelocity(res, /*releaseMomentumMatrix*/ true);
        const double msP = phaseTime ? phaseMs() : 0.0;
        detail::devicePool().phase("turbulence");
        // The turbulence fields' old levels for their Euler derivative (setSteadyTurbulenceDdt): the fields as the iteration
        // found them, which is what GeometricField::storeOldTimes keeps at their first write in the time step -- nothing
        // in the momentum or pressure phase writes them. MEASURED on incompressible/simpleFoam/squareBend from rest, one
        // iteration, every solve pinned, against OpenFOAM's assembled epsilon equation (tools/dumpKEpsilon): every cell's
        // diagonal 1.0*V above brae's, the Euler term at deltaT 1; with the inlet's k and epsilon fixed at iteration 1's
        // values nut was 4.3e-02 off after that iteration (Arrhenius 5870941, 5871717).
        if (steadyTurbulenceDdtActive() && ctl_.turbulent && !ctl_.les)
        {
            deviceCopy(kOld_, dk_);
            if (!ctl_.sa)
            {
                deviceCopy(e2Old_, de_);
            }
            if (ctl_.lm)
            {
                deviceCopy(ReThetatOld_, ReThetat_);
                deviceCopy(gammaIntOld_, gammaInt_);
            }
        }
        // this step drops the grad(U) memo after turbulence (below), so the model may drop it as soon as it has
        // read it
        correctTurbulence(/*releaseGradUMemo*/ true);
        // correctNut's patch nut, as OpenFOAM writes it: this steady step had no call, so its written patches stayed one
        // correction behind on every patch (snappyHexMesh's Ahmed body, kOmegaSST: brae's n was OpenFOAM's n - 1 to 5e-18,
        // outlet 3.3e-2 from OpenFOAM's n; Arrhenius job 5067080), byte for byte the BRAE_CONTROL_NUT_BOUNDARY_LAG=1 control
        refreshNutBoundary();
        // Turbulence's own held buffers are dead from here to its next correct(): the shared grad(U) memo, which
        // U's change misses at every iteration's first site, and the folded systems its colour-order sweeps
        // read (one a Krylov solve read keeps its addresses for that solve's graph). Both sat idle through the
        // momentum phase, whose part mom:sources is where the cell-field class peaks (the lifetime audit: dead
        // at momentum entry under both poisons; the class census: nine plus two of the 104 alive at the peak
        // on boxy5 at 4.94 M cells).
        deviceGradUSharedRelease(dm);
        deviceScalarTransportFoldRelease(dm);
        detail::devicePool().phase("continuity");
        if (phaseTime)
        {
            const double msT = phaseMs();
            std::printf("  phase ms: momentum %.1f  pressure %.1f  turbulence %.1f\n",
                        msU,
                        msP,
                        msT);
        }
        // OF continuityErrs.H: contErr = fvc::div(phi) on the CORRECTED flux; sum local = sum(V|contErr|)/sumV,
        // global = sum(V contErr)/sumV. deviceDiv gives Sum(phi)/V per cell, so R = V*div = the cell flux balance.
        {
            DeviceBuffer<scalar> divPhi;
            deviceDiv(dm, phiInt_, phiBnd_, divPhi);
            // The interface faces are NOT in the DeviceBoundary (deviceDiv cannot see them), so their flux has to
            // be added the same way div(phiHbyA) does it for the pressure equation. Omitting it here does not
            // report a smaller error, it reports a LARGER one: the pEqn drives div(phi) INCLUDING the interface
            // to zero, so a residual that leaves the interface out measures the interface flux itself.
            if (hasCyclic_) interfaceAddDiv(cyc_, dm.V, divPhi);
            if (hasAMI_)    interfaceAddDiv(ami_, dm.V, divPhi);
            DeviceBuffer<scalar> R;
            deviceHadamard(R, divPhi, dm.V);
            const scalar sumV = deviceDot(dm.V, ones_) + 1e-300;
            res.contLocal  = deviceSumMag(R) / sumV;
            res.contGlobal = deviceDot(R, ones_) / sumV;
        }
        return res;
    }

    // Advance one time level: roll the old-time velocity fields (t-2 <- t-1 <- current) and the time steps
    // (deltaT0 <- deltaT). Call ONCE at the top of each time step, before the outer-corrector loop -- OF does this at
    // runTime++ (the registry ages every field's oldTime). First call: Uold2_ stays empty + deltaT0_=0, so ddtCoeffs()
    // bootstraps to Euler exactly like pimpleFoam's first step (only one old level exists yet).
    std::vector<scalar> DeviceSimpleSolver::moveMesh(
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<FvPatch>& fvp,
        const std::vector<vector>& oldPoints,
        const std::vector<vector>& newPoints,
        scalar deltaT)
    {
        // an opening baffle's starting areas are the mesh's at its construction; on a moving mesh
        // activePressureForceBaffleVelocity takes them again at every update (.C:325-337) and activeBaffleVelocity does not
        if (!activeBaffles_.empty())
        {
            throw std::runtime_error("brae: U patch '" + activeBaffles_.front().name + "' (" + activeBaffles_.front().type +
                                     "): on a moving mesh; brae carries the opening baffles on a static mesh only. "
                                     "Refused.");
        }
        // 0. storeOldVol(V()) -- OF fvMesh::movePoints:944, BEFORE the geometry is recomputed. The ddt
        //    source needs the volume the old-time field belongs to. ONCE per time index (fvMesh::storeOldVol:
        //    curTimeIndex_ < time().timeIndex(), fvMesh.C:164-219), V00 taking V0 first: a later update in the same step
        //    (moveMeshOuterCorrectors) keeps the step's old volumes. brae stored them at every update, so a second move in a
        //    step took the first move's volumes as old. CONTROL BRAE_CONTROL_OLD_VOLUME_EVERY_MOVE=1: at every update, as
        //    before (V00 then aged at every update too).
        static const bool oldVolumeEveryMove = std::getenv("BRAE_CONTROL_OLD_VOLUME_EVERY_MOVE") != nullptr;
        if (oldVolumeEveryMove || timeIndex_ < 0 || vOldIndex_ < timeIndex_)
        {
            if (Vold2_.size() && Vold_.size())
            {
                deviceCopy(Vold2_, Vold_);   // V00 = V0
            }
            Vold_.copyFrom(dm_.V.host());   // DeviceBuffer is non-copyable; this is storeOldVol
            if ((ddtScheme_ == DdtScheme::backward || ddtScheme_ == DdtScheme::CrankNicolson) && !Vold2_.size())
            {
                deviceCopy(Vold2_, Vold_);   // V00() constructed from V0, on the scheme's first fvmDdt of a moving mesh
            }
            vOldIndex_ = timeIndex_;
        }

        // 1. geometry: only the geometric buffers, addressing untouched (OF clearGeom + clearOut).
        refreshDeviceMeshGeometry(dm_, m, g, fvp);
        // 1a. ...and each field's boundary, which holds its own copy of the patches' deltaCoeffs, magSf and normals
        //     (buildDeviceBoundary / buildDeviceVectorBoundary at construction). OF's fvPatch::deltaCoeffs, magSf and
        //     nf ARE the mesh's, recomputed by movePoints, so every boundary coefficient, boundary snGrad and gradient
        //     correction after a move reads the moved geometry. Here they kept the start's. fvp is the caller's rebuilt
        //     patch list (rebuildMovedPatches), and deviceBoundaryGeometry gives the arrays a fresh build would.
        //     MEASURED on pimpleFoam/laminar/movingCone, step 1 against OpenFOAM's instrumented pimpleFoam
        //     (tools/dumpPimpleFoam, every solve tight, laplacians uncorrected): the momentum source 2.9e-02 off on
        //     the cone's cells (the stress term's boundary gradient) and the relaxed diagonal 1.3e-04 on the cells at
        //     `left`, while the same case held static matched to 2e-15 (Arrhenius 6092881).
        //     CONTROL BRAE_CONTROL_MOVING_BOUNDARY_GEOMETRY_STALE=1: the start's geometry kept, as before.
        static const bool boundaryGeometryStale = std::getenv("BRAE_CONTROL_MOVING_BOUNDARY_GEOMETRY_STALE") != nullptr;
        if (!boundaryGeometryStale)
        {
            const DeviceBoundaryGeometryHost bg = deviceBoundaryGeometry(fvp, g);
            const int nB = static_cast<int>(bg.dc.size());
            if (dbU_.comp[0].n == nB)
            {
                for (int c = 0; c < 3; ++c)
                {
                    dbU_.comp[c].deltaCoeffs.copyFrom(bg.dc);
                    dbU_.comp[c].magSf.copyFrom(bg.ms);
                    dbU_.comp[c].gradSymN.copyFrom(bg.gsn);
                }
                dbU_.nx.copyFrom(bg.nrm[0]);
                dbU_.ny.copyFrom(bg.nrm[1]);
                dbU_.nz.copyFrom(bg.nrm[2]);
            }
            DeviceBoundary* scalarBoundaries[] =
            {
                &dbP_,
                &dbK_,
                &dbEps_,
                &dbExtrap_,
                &dbReThetat_,
                &dbGammaInt_,
                &dbPcorr_,
                &dbHe_,
                &dbSig_[0],
                &dbSig_[1],
                &dbSig_[2],
                &dbSig_[3],
                &dbSig_[4],
                &dbSig_[5],
            };
            for (DeviceBoundary* d : scalarBoundaries)
            {
                // a boundary this case never built (n 0) has nothing to refresh
                if (d->n != nB)
                {
                    continue;
                }
                d->deltaCoeffs.copyFrom(bg.dc);
                d->magSf.copyFrom(bg.ms);
            }
        }

        // 1b. AMI weights. A sliding interface maps source faces to target faces by OVERLAP, so its
        //     weights are a function of the current geometry -- once the rotor turns they address the
        //     wrong faces. OF rebuilds them on a move (cyclicAMIPolyPatch::movePoints ->
        //     AMIInterpolation::update); brae built them once at construction and never again, which
        //     is why pimpleFoam/RAS/rotatingFanInRoom diverged with a growing continuity error while
        //     its Courant number sat at 0.46 -- flux crossing the interface was being gathered from
        //     faces that had rotated away.
        //
        //     Both halves must re-run: buildAMIInterfaces recomputes the overlap from the MOVED
        //     geometry, buildDeviceAMI re-uploads it. Doing only the upload would re-send stale weights.
        //
        //     ...but the WEIGHTS are the only thing a move invalidates. OF's phi is a surfaceScalarField
        //     and fvMesh::movePoints recomputes the AMI without touching the flux its coupled patch is
        //     carrying. buildDeviceAMI returns a FRESH DeviceAMI whose .phi is a newly allocated buffer,
        //     so assigning it wholesale threw that flux away at the top of every step after the first.
        //     ami_.phi is the interface's convection coefficient (deviceAmiAssembleMomentum takes
        //     min(phi,0)/max(phi,0) from it), so a zeroed one leaves the interface with pure diffusion
        //     and no convective coupling at all. On pimpleFoam/RAS/oscillatingInletACMI2D that showed up
        //     as step 1 matching OF to 6e-04 and step 2 putting the inlet channel 1140 above the duct --
        //     and as a RESTART curing it, because the constructor rebuilds the flux from U while a
        //     continuation has nothing left to rebuild it from.
        //     The patch sizes are fixed (only the overlap moves), so the flux stays face-for-face valid.
        if (hasAMI_)
        {
            DeviceBuffer<scalar> phiKeep = std::move(ami_.phi);
            const std::vector<AMIInterface> amis = buildAMIInterfaces(m, g, fvp);
            ami_ = buildDeviceAMI(amis);
            setAmiDdtMask(amis);
            if (phiKeep.size() == ami_.phi.size()) ami_.phi = std::move(phiKeep);
            amiRuns_.clear();
            for (const auto& a : amis) amiRuns_.push_back({a.patch, (label)a.ownCell.size()});
        }

        // 1c. A cyclic pair's geometry. fvMesh::movePoints recomputes every coupled patch's areas, weights and deltas, and a
        //     cyclic's transform (cyclicPolyPatch::movePoints -> calcTransforms, cyclicPolyPatch.C:1001-1009); a pair's own
        //     face order and addressing do not change. brae built the pair once, at construction, so on a mesh that turns it
        //     kept the start's area vectors: a 30-degree sector rotated whole about its axis (rotatingMotion, omega 1) was U
        //     2.7e-3 and p 3.5e-2 from OpenFOAM over six steps under Euler, with its Uf turned (Arrhenius 6261395); a pair
        //     moved by translation keeps its areas, 2.3e-11. A rotational pair's transform is OpenFOAM's own formula on the
        //     moved faces (openfoamRotationalForwardT), about the boundary file's centre and axis, which do not move: a
        //     rotation about that axis keeps it, a translation does not. The pair's flux is carried across, as the AMI's is.
        //     CONTROL BRAE_CONTROL_MOVING_CYCLIC_GEOMETRY_STALE=1: the start's geometry and transform kept, as before.
        //     CONTROL BRAE_CONTROL_MOVING_CYCLIC_TRANSFORM_BUILDER=1: the moved faces' transform by brae's start-up formula
        //     (the angle between the two halves' first faces), which a translation does not move as OpenFOAM's does
        static const bool cyclicGeometryStale = std::getenv("BRAE_CONTROL_MOVING_CYCLIC_GEOMETRY_STALE") != nullptr;
        static const bool cyclicTransformBuilder = std::getenv("BRAE_CONTROL_MOVING_CYCLIC_TRANSFORM_BUILDER") != nullptr;
        if (hasCyclic_ && !cyclicGeometryStale)
        {
            DeviceBuffer<scalar> phiKeep = std::move(cyc_.phi);
            std::vector<CyclicInterface> cyclics = buildCyclicInterfaces(m, g, fvp);
            for (CyclicInterface& ci : cyclics)
            {
                if (ci.translational || ci.ami || cyclicTransformBuilder)
                {
                    continue;
                }
                const FvPatch& P = fvp[static_cast<std::size_t>(ci.patch)];
                const FvPatch& N = fvp[static_cast<std::size_t>(ci.nbrPatch)];
                ci.forwardT = openfoamRotationalForwardT(m.patches()[static_cast<std::size_t>(ci.patch)], P, N, g);
                layCyclicFaces(ci, P, N, g);
            }
            cyc_ = buildDeviceCyclic(cyclics, g, fvp);
            if (phiKeep.size() == cyc_.phi.size())
            {
                cyc_.phi = std::move(phiKeep);
            }
        }

        // 1e. fvc::ddtCorr's old flux on the areas this move leaves. fvcDdtUfCorr evaluates mesh.Sf() & Uf.oldTime() when it
        //     is called (EulerDdtScheme.C, backwardDdtScheme.C:694-736), so after a later outer corrector's move it reads the
        //     moved areas. brae formed it once, at advanceTime, on the first move's areas. MEASURED on movingCone under Euler
        //     with moveMeshOuterCorrectors (tests/pimple_backward_moving_vs_openfoam.sh, arm ME): exact at step 1, where
        //     Uf.oldTime() is zero, and p 8.3e-3 from OpenFOAM at step 2 (Arrhenius 6200652). The first move of a step
        //     precedes advanceTime, which forms it. CONTROL BRAE_CONTROL_OUTER_MOVE_OLD_FLUX_STALE=1: as before.
        static const bool outerOldFluxStale = std::getenv("BRAE_CONTROL_OUTER_MOVE_OLD_FLUX_STALE") != nullptr;
        if (ufActive_ && !outerOldFluxStale && timeIndex_ >= 0 && oldFluxIndex_ == timeIndex_)
        {
            oldFluxesFromFaceVelocity();
            if (hasAMI_ && ami_.phi.size())
            {
                // ...and flux(U.oldTime()) across the sliding interface, which advanceTime builds once on its areas then
                // (interfaceFlux writes into ami_.phi, so the flux is kept around the call)
                DeviceBuffer<scalar> keep;
                deviceCopy(keep, ami_.phi);
                interfaceFlux(ami_, Uold_[0], Uold_[1], Uold_[2]);
                deviceCopy(amiFluxUold_, ami_.phi);
                deviceCopy(ami_.phi, keep);
            }
            // A cyclic pair's flux(U.oldTime()) is not formed again: a mesh with a cyclic moves here only as a solid body
            // (velocityComponentLaplacian refuses a cyclic's point patch by name), whose second update in a step puts every
            // point where the first did
        }

        // 2. meshPhi = sweptVol/deltaT, per face (OF fvMesh::movePoints stores this as mesh.phi()).
        //    KEPT, not applied here. See makeFluxRelative() for where fvc::makeRelative belongs and why
        //    doing it at the move was wrong.
        ageMeshPhi(deltaT, true);
        meshPhi_ = meshPhi(m, oldPoints, newPoints, deltaT);
        meshPhiValid_ = true;
        if (stageDumpActive())
        {
            stageDump("stage_meshPhi", meshPhi_);
            // the time levels this move leaves, named by the time index so a continuous run and a restart compare step for step
            const std::string at = "_t" + std::to_string(timeIndex_);
            stageDump("stage_mv_V0" + at, Vold_);
            if (Vold2_.size())
            {
                stageDump("stage_mv_V00" + at, Vold2_);
            }
            stageDump("stage_mv_meshPhiOld" + at, meshPhiOld_);
            stageDump("stage_mv_meshPhiC" + at, std::vector<scalar>{meshPhiC_});
            stageDump("stage_mv_meshPhiScheme" + at, schemeMeshPhi());
            // ...and the interface's share of it, which is the quantity this was all about.
            std::vector<scalar> imp;
            for (const auto& r : amiRuns_)
            {
                const label st = (r.first >= 0 && r.first < (label)fvp.size()) ? fvp[r.first].start : -1;
                for (label i = 0; i < r.second; ++i)
                    imp.push_back((st >= 0 && (std::size_t)(st + i) < meshPhi_.size()) ? meshPhi_[st + i] : 0.0);
            }
            if (!imp.empty()) stageDump("stage_ami_meshPhi", imp);
        }
        return meshPhi_;
    }

    void DeviceSimpleSolver::ageMeshPhi(scalar deltaT, bool move)
    {
        if (timeIndex_ >= 0 && meshPhiIndex_ == timeIndex_)
        {
            return;   // a later update in the same step: mesh.phi() keeps its old level (no storeOldTimes)
        }
        // A move after the flux exists asks for its old level (fvMesh::movePoints), which makes or ages it; a step without a
        // move ages it only if it exists. brae aged it at every new index. MEASURED on movingCone under CrankNicolson 0.9, the
        // mesh updated every second step: the move at step 2 creates mesh.phi() with no old level, and CrankNicolson's meshPhi
        // first asks for one at step 3, after fvMesh::phi() has zeroed the flux, so OpenFOAM's is zero where brae's was step
        // 2's flux: meshPhiCN_0 that far off at step 3, phi 1.1e+01 (Arrhenius 6203481). CONTROL
        // BRAE_CONTROL_MESH_PHI_OLD_ALWAYS=1: aged at every new index, as before.
        static const bool always = std::getenv("BRAE_CONTROL_MESH_PHI_OLD_ALWAYS") != nullptr;
        if (meshPhiValid_ && !meshPhi_.empty() && (always || move || meshPhiHasOld_))
        {
            meshPhiOld_ = meshPhi_;
            meshPhiHasOld_ = true;
        }
        meshPhiIndex_ = timeIndex_;
        // dt0 as advanceTime will take it: the last step's, or a restart's runTime.deltaT0() at its first step
        const scalar dt0 = (deltaT_ > scalar(0)) ? deltaT_ : restartDeltaT0_;
        meshPhiC_ = (ddtScheme_ == DdtScheme::backward && dt0 > scalar(0)) ? deltaT/(deltaT + dt0) : scalar(0);
    }

    void DeviceSimpleSolver::meshPhiOldAsked() const
    {
        static const bool always = std::getenv("BRAE_CONTROL_MESH_PHI_OLD_ALWAYS") != nullptr;
        if (!meshPhiHasOld_ && !always && !meshPhi_.empty())
        {
            meshPhiOld_ = meshPhi_;
            meshPhiHasOld_ = true;
        }
    }

    std::vector<scalar> DeviceSimpleSolver::schemeMeshPhi() const
    {
        // CrankNicolson's (CrankNicolsonDdtScheme.C meshPhi): its own DDt0Field meshPhiCN_0, created zero by the first call
        // (startTimeIndex that step), or read at a restart (startTimeIndex -2), and evaluated once a time index after it,
        //     meshPhiCN_0 = coef0*mesh.phi().oldTime() - offCentre(meshPhiCN_0)
        // returning coef*mesh.phi() - offCentre(meshPhiCN_0); coef 1 + ocCoeff after the start index, coef0 one later, else 1
        // (.C:186-226). brae took mesh.phi(). CONTROL BRAE_CONTROL_CN_MESH_PHI_RAW=1: mesh.phi(), as before
        static const bool cnRaw = std::getenv("BRAE_CONTROL_CN_MESH_PHI_RAW") != nullptr;
        if (ddtScheme_ == DdtScheme::CrankNicolson && !cnRaw && !meshPhi_.empty())
        {
            if (timeIndex_ < 0)
            {
                throw std::runtime_error("brae: CrankNicolson's mesh flux depends on the run's time index, which the driver "
                                         "did not set (setTimeIndex)");
            }
            const scalar oc = ocCoeff_;
            const scalar w0 = (oc < scalar(1)) ? oc : scalar(1);   // offCentre_
            if (cnMeshPhi0Start_ == -1)
            {
                cnMeshPhi0_.assign(meshPhi_.size(), scalar(0));
                cnMeshPhi0Start_ = timeIndex_;
                cnMeshPhi0Index_ = timeIndex_;
            }
            else if (cnMeshPhi0Index_ != timeIndex_)
            {
                if (cnMeshPhi0_.size() != meshPhi_.size())
                {
                    throw std::runtime_error("brae: CrankNicolson's meshPhiCN_0 has " + std::to_string(cnMeshPhi0_.size())
                                             + " values where the mesh has " + std::to_string(meshPhi_.size()) + " faces");
                }
                meshPhiOldAsked();   // coef0*mesh.phi().oldTime()
                const std::vector<scalar>& old = meshPhiOld_.size() == meshPhi_.size() ? meshPhiOld_ : meshPhi_;
                const scalar coef0 = (timeIndex_ > cnMeshPhi0Start_ + 1) ? scalar(1) + oc : scalar(1);
                for (std::size_t f = 0; f < cnMeshPhi0_.size(); ++f)
                {
                    const scalar a = coef0*old[f];
                    const scalar o = w0*cnMeshPhi0_[f];
                    cnMeshPhi0_[f] = a - o;
                }
                cnMeshPhi0Index_ = timeIndex_;
            }
            const scalar coef = (timeIndex_ > cnMeshPhi0Start_) ? scalar(1) + oc : scalar(1);
            std::vector<scalar> out(meshPhi_.size());
            for (std::size_t f = 0; f < out.size(); ++f)
            {
                const scalar a = coef*meshPhi_[f];
                const scalar o = w0*cnMeshPhi0_[f];
                out[f] = a - o;
            }
            return out;
        }
        static const bool raw = std::getenv("BRAE_CONTROL_BACKWARD_MESH_PHI_RAW") != nullptr;
        if (ddtScheme_ == DdtScheme::backward && !raw)
        {
            meshPhiOldAsked();   // backward's meshPhi asks for mesh.phi().oldTime() at every call, its coefficient 0 or not
        }
        if (raw || meshPhiC_ == scalar(0) || meshPhi_.empty())
        {
            return meshPhi_;
        }
        const std::vector<scalar>& old = meshPhiOld_.size() == meshPhi_.size() ? meshPhiOld_ : meshPhi_;
        const scalar coefftn0 = 1 + meshPhiC_;   // backwardDdtScheme.C meshPhi: coefftn_0 = 1 + coefft0_00
        std::vector<scalar> out(meshPhi_.size());
        for (std::size_t f = 0; f < out.size(); ++f)
        {
            out[f] = coefftn0*meshPhi_[f] - meshPhiC_*old[f];
        }
        return out;
    }

    void DeviceSimpleSolver::setOldVolumesRead(const std::vector<scalar>& V0)
    {
        Vold_.copyFrom(V0);
        // V00 made from the V0 just read, whatever the scheme: fvMesh's constructor calls (void)V00() on reading V0
        // (fvMesh.C:306-325). brae made it only under backward, and the driver names the scheme after the restart reads
        // (setDdtScheme), so it never did: the first restarted step built V00 from the step's own V0, the current
        // volumes. MEASURED on movingCone under backward, brae restarted from its own write at step 2 against its
        // continuous run (Arrhenius 6200694): every other input of step 3 bit-equal, V00 2.9e-03 off, p 2.6e-02 off
        // at that step. CONTROL BRAE_CONTROL_RESTART_V00_UNSET=1: as before.
        static const bool restartV00Unset = std::getenv("BRAE_CONTROL_RESTART_V00_UNSET") != nullptr;
        if (!restartV00Unset || ddtScheme_ == DdtScheme::backward)
        {
            deviceCopy(Vold2_, Vold_);
        }
        vOldIndex_ = timeIndex_;
    }

    std::vector<scalar> DeviceSimpleSolver::oldVolumesForWrite() const
    {
        // V0 once V00 exists, whatever the scheme: V00() makes V0 AUTO_WRITE (fvMeshGeometry.C:233-256) and writeObject writes
        // it then (fvMesh.C:1110-1114). Under Euler V00 exists after a restart from a write that held V0 (fvMesh.C:306-325);
        // brae wrote V0 under backward and CrankNicolson only, so OpenFOAM restarted from brae's later write took V0 as the
        // current volumes, which a step without a move then reads (EulerDdtScheme.C:385-392). CONTROL
        // BRAE_CONTROL_EULER_V0_UNWRITTEN=1: under backward and CrankNicolson only, as before.
        static const bool eulerV0Unwritten = std::getenv("BRAE_CONTROL_EULER_V0_UNWRITTEN") != nullptr;
        if ((eulerV0Unwritten && !twoOldLevels()) || !Vold2_.size() || !Vold_.size())
        {
            return {};
        }
        return Vold_.host();
    }

    // fvc::makeRelative(phi, U): phi -= mesh.phi(). OF calls this at the END of pEqn.H, on the flux the
    // pressure corrector has just produced, using the meshPhi of the move at the top of that same step.
    //
    // WHY NOT AT THE MOVE, where brae used to do it. Two things went wrong there:
    //   - it relativised the PREVIOUS step's flux with THIS step's meshPhi, so fvm::div(phi,U) convected
    //     with phi_abs(n-1) - meshPhi(n) where OF uses phi_abs(n-1) - meshPhi(n-1)
    //   - on the FIRST step it turned the initial phi (0, from U = 0) into -meshPhi, a spurious
    //     convective flux the same order as the physical one. OF leaves phi alone at the move unless the
    //     case asks for correctPhi -- pimpleFoam.C guards that whole block with `if (correctPhi)`, and
    //     oscillatingInletACMI2D says no.
    // Measured on that case: step 1 velocity was 2.2e-02 (L2) from OpenFOAM with the whole moving channel
    // wrong by ~10%, against 4.7e-07 for the same case held static.
    //
    // AND IT INCLUDES THE INTERFACE. phi is one surfaceScalarField in OF, so makeRelative reaches the
    // coupled patches too; in brae that flux lives on cyc_/ami_.phi and was never relativised. On this
    // fixture the interface's own meshPhi is ~0 -- the channel slides IN the interface plane, so those
    // faces sweep no volume -- but a rotor whose AMI is not a surface of revolution, or any interface
    // with a normal component of motion, has a non-zero one.
    // phi +/- mesh.phi(), across every place brae keeps a flux: the internal faces, the non-coupled
    // boundary faces (phiBnd_ skips the coupled ones, like DeviceBoundary), and the interfaces.
    // sign = -1 is fvc::makeRelative, +1 is fvc::makeAbsolute.
    bool DeviceSimpleSolver::absoluteDivU(DeviceBuffer<scalar>& divU)
    {
        static const bool relative = std::getenv("BRAE_CONTROL_DIVU_RELATIVE_FLUX") != nullptr;
        if (relative || !meshPhiValid_ || meshPhi_.empty())
        {
            return false;
        }
        DeviceBuffer<scalar> absInt;
        DeviceBuffer<scalar> absBnd;
        DeviceBuffer<scalar> absCyc;
        DeviceBuffer<scalar> absAmi;
        deviceCopy(absInt, phiInt_);
        deviceCopy(absBnd, phiBnd_);
        if (cyc_.phi.size())
        {
            deviceCopy(absCyc, cyc_.phi);
        }
        if (ami_.phi.size())
        {
            deviceCopy(absAmi, ami_.phi);
        }
        applyMeshPhi(fvp_, schemeMeshPhi(), scalar(+1), absInt, absBnd, absCyc, absAmi);
        deviceDiv(dm_, absInt, absBnd, divU);
        // the interfaces' share, from their absolute flux: swapped in and back, the buffers exchanged, not the values
        if (hasAMI_ && ami_.n)
        {
            std::swap(ami_.phi, absAmi);
            interfaceAddDiv(ami_, dm_.V, divU);
            std::swap(ami_.phi, absAmi);
        }
        if (hasCyclic_ && cyc_.n)
        {
            std::swap(cyc_.phi, absCyc);
            interfaceAddDiv(cyc_, dm_.V, divU);
            std::swap(cyc_.phi, absCyc);
        }
        return true;
    }

    void DeviceSimpleSolver::applyMeshPhi(
        const std::vector<FvPatch>& fvp,
        const std::vector<scalar>& mp,
        scalar sign,
        DeviceBuffer<scalar>& fInt,
        DeviceBuffer<scalar>& fBnd,
        DeviceBuffer<scalar>& fCyc,
        DeviceBuffer<scalar>& fAmi)
    {
        if (mp.empty()) return;
        if (fInt.size())
        {
            std::vector<scalar> pi = fInt.host();
            for (std::size_t f = 0; f < pi.size() && f < mp.size(); ++f) pi[f] += sign*mp[f];
            fInt.copyFrom(pi);
        }
        if (fBnd.size())
        {
            std::vector<scalar> pb = fBnd.host();
            std::size_t b = 0;
            for (std::size_t pj = 0; pj < fvp.size(); ++pj)
            {
                if (isCoupledInterfaceType(fvp[pj].type)) continue;
                for (label i = 0; i < fvp[pj].size; ++i, ++b)
                {
                    const std::size_t f = static_cast<std::size_t>(fvp[pj].start + i);
                    if (b < pb.size() && f < mp.size()) pb[b] += sign*mp[f];
                }
            }
            fBnd.copyFrom(pb);
        }
        auto onInterface = [&](const std::vector<std::pair<label, label>>& runs, DeviceBuffer<scalar>& phi)
        {
            if (runs.empty() || phi.size() == 0) return;
            std::vector<scalar> h = phi.host();
            std::size_t off = 0;
            for (const auto& r : runs)
            {
                const label st = (r.first >= 0 && r.first < (label)fvp.size()) ? fvp[r.first].start : -1;
                for (label i = 0; i < r.second; ++i)
                {
                    const std::size_t f = static_cast<std::size_t>(st + i);
                    if (st >= 0 && off + i < h.size() && f < mp.size()) h[off + i] += sign*mp[f];
                }
                off += static_cast<std::size_t>(r.second);
            }
            phi.copyFrom(h);
        };
        onInterface(cycRuns_, fCyc);
        onInterface(amiRuns_, fAmi);
    }

    // fvc::correctUf(Uf, U, phi) -- fvcMeshPhi.C. Uf = fvc::interpolate(U) with its NORMAL component
    // replaced by the one the conservative flux implies:  Uf += n*(phi/magSf - (n & Uf)).
    // phi must be ABSOLUTE here, which is why this runs before makeFluxRelative, as in pEqn.H.
    // fvc::interpolate(U) on a cyclic pair's faces, Uf's value there before correctUf's flux correction: w*U[own] +
    // (1-w)*patchNeighbourField, whose neighbour vector is turned by forwardT on a rotational pair (cyclicFvPatchField.C:
    // 131-160). brae interpolated each component alone, the neighbour's unturned: on a moving mesh phi = Sf & Uf after the
    // move then crossed a rotational pair with another flux. MEASURED on a 30-degree sector rotated whole about its axis
    // (rotatingMotion, omega 1, Euler): p 2.7 from OpenFOAM at step 1 and 9.0 at step 2, the velocity worst beside the pair
    // (Arrhenius 6261336); a translational pair moved whole was within 2.3e-11 (6261315). CONTROL
    // BRAE_CONTROL_ROTATIONAL_PAIR_UF_UNROTATED=1: each component alone, as before
    static void cyclicFaceVelocity(const DeviceCyclic& cyc,
                                   const DeviceBuffer<scalar>* U,
                                   DeviceBuffer<scalar>* Uf)
    {
        static const bool unrotated = std::getenv("BRAE_CONTROL_ROTATIONAL_PAIR_UF_UNROTATED") != nullptr;
        if (cyc.rotational && !unrotated)
        {
            deviceCyclicVectorFaceValue(cyc, U[0], U[1], U[2], Uf[0], Uf[1], Uf[2]);
            return;
        }
        for (int k = 0; k < 3; ++k)
        {
            deviceCyclicFaceValue(cyc, U[k], Uf[k]);
        }
    }

    void DeviceSimpleSolver::enableUf()
    {
        ufActive_ = true;
        const DeviceMesh& dm = dm_;
        if (hasCyclic_)
        {
            cyclicFaceVelocity(cyc_, Uk_, UfCyc_);
        }
        for (int k = 0; k < 3; ++k)
        {
            // Construction is the plain interpolation -- NO flux correction. OF's Uf(fvc::interpolate(U))
            // is only made consistent with phi by the first correctUf at the end of step 1's pressure
            // corrector. Getting this wrong shows up only at step 1, where Uf.oldTime() is this value.
            deviceInterpolate(dm, Uk_[k], UfInt_[k]);
            deviceBCValue(dbU_.comp[k], Uk_[k], UfBnd_[k]);
            if (hasAMI_)    deviceAmiFaceValue(ami_, Uk_[k], UfAmi_[k]);
            deviceCopy(UfOldInt_[k], UfInt_[k]);        // oldTime() bootstraps to the field itself
            deviceCopy(UfOldBnd_[k], UfBnd_[k]);
            if (hasAMI_)    deviceCopy(UfOldAmi_[k], UfAmi_[k]);
            if (hasCyclic_) deviceCopy(UfOldCyc_[k], UfCyc_[k]);
        }
    }

    void DeviceSimpleSolver::setFaceVelocity(
        const SurfaceVectorField& Uf,
        const std::vector<FvPatch>& fvp,
        bool oldLevel)
    {
        if (!ufActive_)
        {
            return;
        }
        if (Uf.internal.size() != static_cast<std::size_t>(dm_.nInternalFaces) || Uf.boundary.size() != fvp.size())
        {
            throw std::runtime_error("brae: the start's Uf does not match the mesh (internal faces or patches).");
        }
        auto cmpt = [](const vector& v, int k)
        {
            return k == 0 ? v.x : (k == 1 ? v.y : v.z);
        };
        // the interfaces' faces, in the order their runs concatenate them
        auto onInterface = [&](const std::vector<std::pair<label, label>>& runs, int k)
        {
            std::vector<scalar> h;
            for (const auto& r : runs)
            {
                const std::vector<vector>& b = Uf.boundary[static_cast<std::size_t>(r.first)];
                if (b.size() != static_cast<std::size_t>(r.second))
                {
                    throw std::runtime_error("brae: the start's Uf carries no value on the coupled patch "
                                             + fvp[static_cast<std::size_t>(r.first)].name + ".");
                }
                for (const vector& v : b)
                {
                    h.push_back(cmpt(v, k));
                }
            }
            return h;
        };
        for (int k = 0; k < 3; ++k)
        {
            std::vector<scalar> in(Uf.internal.size());
            for (std::size_t f = 0; f < in.size(); ++f)
            {
                in[f] = cmpt(Uf.internal[f], k);
            }
            DeviceBuffer<scalar>& toInt = oldLevel ? UfOldInt_[k] : UfInt_[k];
            DeviceBuffer<scalar>& toBnd = oldLevel ? UfOldBnd_[k] : UfBnd_[k];
            DeviceBuffer<scalar>& toAmi = oldLevel ? UfOldAmi_[k] : UfAmi_[k];
            DeviceBuffer<scalar>& toCyc = oldLevel ? UfOldCyc_[k] : UfCyc_[k];
            toInt.copyFrom(in);
            // the uncoupled patches in order, an `empty` one's faces zero (it holds no value, and no flux crosses it)
            std::vector<scalar> bn;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                const std::vector<vector>& b = Uf.boundary[pi];
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    bn.push_back(i < static_cast<label>(b.size()) ? cmpt(b[static_cast<std::size_t>(i)], k) : scalar(0));
                }
            }
            toBnd.copyFrom(bn);
            if (hasAMI_)
            {
                toAmi.copyFrom(onInterface(amiRuns_, k));
            }
            if (hasCyclic_)
            {
                toCyc.copyFrom(onInterface(cycRuns_, k));
            }
            if (oldLevel)
            {
                continue;
            }
            deviceCopy(UfOldInt_[k], UfInt_[k]);
            deviceCopy(UfOldBnd_[k], UfBnd_[k]);
            if (hasAMI_)    deviceCopy(UfOldAmi_[k], UfAmi_[k]);
            if (hasCyclic_) deviceCopy(UfOldCyc_[k], UfCyc_[k]);
        }
        if (oldLevel)
        {
            ufAgeCount_ = 1;
            // Uf_0 read: its old-old level is made from it there (readOldTimeIfPresent), before the first restarted step
            ufOldRead_ = true;
        }
    }

    namespace
    {
    // a surface vector field's components on the internal faces and on the uncoupled patches' faces in patch order (an `empty`
    // patch's faces zero), the layout of the solver's face-velocity buffers
    void surfaceVectorToBuffers(
        const SurfaceVectorField& f,
        const std::vector<FvPatch>& fvp,
        const char* what,
        DeviceBuffer<scalar> (&in)[3],
        DeviceBuffer<scalar> (&bn)[3])
    {
        if (f.boundary.size() != fvp.size())
        {
            throw std::runtime_error(std::string("brae: ") + what + " does not match the mesh's patches");
        }
        for (int k = 0; k < 3; ++k)
        {
            const auto cmpt = [k](const vector& v)
            {
                return k == 0 ? v.x : (k == 1 ? v.y : v.z);
            };
            std::vector<scalar> i(f.internal.size());
            for (std::size_t j = 0; j < i.size(); ++j)
            {
                i[j] = cmpt(f.internal[j]);
            }
            std::vector<scalar> b;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                const std::vector<vector>& v = f.boundary[pi];
                for (label j = 0; j < fvp[pi].size; ++j)
                {
                    b.push_back(j < static_cast<label>(v.size()) ? cmpt(v[static_cast<std::size_t>(j)]) : scalar(0));
                }
            }
            in[k].copyFrom(i);
            bn[k].copyFrom(b);
        }
    }

    // ...and back: the internal faces and every uncoupled patch's faces (none on an `empty` patch)
    SurfaceVectorField buffersToSurfaceVector(
        const DeviceBuffer<scalar> (&in)[3],
        const DeviceBuffer<scalar> (&bn)[3],
        const std::vector<FvPatch>& fvp)
    {
        SurfaceVectorField out;
        std::vector<scalar> i[3], b[3];
        for (int k = 0; k < 3; ++k)
        {
            i[k] = in[k].host();
            b[k] = bn[k].host();
        }
        out.internal.resize(i[0].size());
        for (std::size_t f = 0; f < i[0].size(); ++f)
        {
            out.internal[f] = vector{i[0][f], i[1][f], i[2][f]};
        }
        out.boundary.resize(fvp.size());
        std::size_t o = 0;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type))
            {
                continue;
            }
            const std::size_t n = static_cast<std::size_t>(fvp[pi].size);
            if (fvp[pi].type != "empty" && o + n <= b[0].size())
            {
                out.boundary[pi].resize(n);
                for (std::size_t j = 0; j < n; ++j)
                {
                    out.boundary[pi][j] = vector{b[0][o + j], b[1][o + j], b[2][o + j]};
                }
            }
            o += n;
        }
        return out;
    }
    }

    SurfaceVectorField DeviceSimpleSolver::cnCorrDUfdt0Field(const std::vector<FvPatch>& fvp) const
    {
        SurfaceVectorField out = buffersToSurfaceVector(cnCorrDUfdt0Int_, cnCorrDUfdt0Bnd_, fvp);
        // ...and a cyclic's values: a coupled fvsPatchField writes `value` and reads it MUST_READ (coupledFvsPatchField.C:
        // 106-110, .H:89), so a write without them is one OpenFOAM cannot restart from, and brae's own restart reads them
        if (hasCyclic_ && cnCorrDUfdt0Cyc_[0].size() == static_cast<std::size_t>(cyc_.n))
        {
            std::vector<scalar> h[3];
            for (int k = 0; k < 3; ++k)
            {
                h[k] = cnCorrDUfdt0Cyc_[k].host();
            }
            std::size_t off = 0;
            for (const auto& r : cycRuns_)
            {
                const std::size_t n = static_cast<std::size_t>(r.second);
                std::vector<vector>& v = out.boundary[static_cast<std::size_t>(r.first)];
                v.resize(n);
                for (std::size_t i = 0; i < n && off + i < h[0].size(); ++i)
                {
                    v[i] = vector{h[0][off + i], h[1][off + i], h[2][off + i]};
                }
                off += n;
            }
        }
        return out;
    }

    void DeviceSimpleSolver::setCnCorrUfRestart(
        const std::vector<vector>& ddt0U,
        const std::vector<vector>& ddt0UBoundary,
        const SurfaceVectorField& dUfdt0,
        const std::vector<FvPatch>& fvp,
        long startIndex)
    {
        if (ddtScheme_ != DdtScheme::CrankNicolson || !ufActive_)
        {
            throw std::runtime_error("brae: setCnCorrUfRestart on a run that is not CrankNicolson on a moving mesh");
        }
        if (ddt0U.size() != static_cast<std::size_t>(nC_) || dUfdt0.internal.size() != static_cast<std::size_t>(dm_.nInternalFaces))
        {
            throw std::runtime_error("brae: the CrankNicolson restart's ddtCorrDdt0(U) or ddtCorrDdt0(Uf) does not fit the mesh");
        }
        for (int k = 0; k < 3; ++k)
        {
            std::vector<scalar> c(ddt0U.size()), b(ddt0UBoundary.size());
            for (std::size_t i = 0; i < ddt0U.size(); ++i)
            {
                c[i] = k == 0 ? ddt0U[i].x : (k == 1 ? ddt0U[i].y : ddt0U[i].z);
            }
            for (std::size_t i = 0; i < ddt0UBoundary.size(); ++i)
            {
                b[i] = k == 0 ? ddt0UBoundary[i].x : (k == 1 ? ddt0UBoundary[i].y : ddt0UBoundary[i].z);
            }
            cnCorrDdt0U_[k].copyFrom(c);
            cnCorrDdt0Ub_[k].copyFrom(b);
        }
        surfaceVectorToBuffers(dUfdt0, fvp, "the CrankNicolson restart's ddtCorrDdt0(Uf)", cnCorrDUfdt0Int_, cnCorrDUfdt0Bnd_);
        // ...and its cyclic patch values, which OpenFOAM reads with the rest (MUST_READ on a coupled fvsPatchField,
        // coupledFvsPatchField.H:89); the driver refuses a file without them by name. CONTROL
        // BRAE_CONTROL_CN_RESTART_PAIR_DUFDT0_ZERO=1: taken as zero
        if (hasCyclic_)
        {
            static const bool pairZero = std::getenv("BRAE_CONTROL_CN_RESTART_PAIR_DUFDT0_ZERO") != nullptr;
            for (int k = 0; k < 3; ++k)
            {
                std::vector<scalar> h;
                for (const auto& r : cycRuns_)
                {
                    const std::size_t pi = static_cast<std::size_t>(r.first);
                    const std::vector<vector>& b = dUfdt0.boundary[pi];
                    if (pairZero)
                    {
                        h.insert(h.end(), static_cast<std::size_t>(r.second), scalar(0));
                        continue;
                    }
                    if (b.size() != static_cast<std::size_t>(r.second))
                    {
                        throw std::runtime_error("brae: the CrankNicolson restart's ddtCorrDdt0(Uf) has " + std::to_string(b.size())
                                                 + " values on the cyclic patch " + fvp[pi].name + " for "
                                                 + std::to_string(r.second) + " faces");
                    }
                    for (const vector& v : b)
                    {
                        h.push_back(k == 0 ? v.x : (k == 1 ? v.y : v.z));
                    }
                }
                cnCorrDUfdt0Cyc_[k].copyFrom(h);
            }
        }
        cnCorrUf_ = true;
        cnCorrStart_ = -2;
        cnCorrEvaluated_ = startIndex;
    }

    SurfaceVectorField DeviceSimpleSolver::faceVelocity(const std::vector<FvPatch>& fvp, bool oldLevel) const
    {
        SurfaceVectorField out;
        if (!ufActive_)
        {
            return out;
        }
        std::vector<scalar> in[3], bn[3], am[3], cy[3];
        for (int k = 0; k < 3; ++k)
        {
            in[k] = oldLevel ? UfOldInt_[k].host() : UfInt_[k].host();
            bn[k] = oldLevel ? UfOldBnd_[k].host() : UfBnd_[k].host();
            if (hasAMI_)    am[k] = oldLevel ? UfOldAmi_[k].host() : UfAmi_[k].host();
            if (hasCyclic_) cy[k] = oldLevel ? UfOldCyc_[k].host() : UfCyc_[k].host();
        }
        out.internal.resize(in[0].size());
        for (std::size_t f = 0; f < in[0].size(); ++f)
        {
            out.internal[f] = vector{in[0][f], in[1][f], in[2][f]};
        }
        out.boundary.resize(fvp.size());
        std::size_t b = 0;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type))
            {
                continue;
            }
            const std::size_t n = static_cast<std::size_t>(fvp[pi].size);
            if (fvp[pi].type != "empty")
            {
                out.boundary[pi].resize(n);
                for (std::size_t i = 0; i < n; ++i)
                {
                    out.boundary[pi][i] = vector{bn[0][b + i], bn[1][b + i], bn[2][b + i]};
                }
            }
            b += n;
        }
        auto fromInterface = [&](const std::vector<std::pair<label, label>>& runs, const std::vector<scalar>* h)
        {
            std::size_t off = 0;
            for (const auto& r : runs)
            {
                const std::size_t n = static_cast<std::size_t>(r.second);
                std::vector<vector>& v = out.boundary[static_cast<std::size_t>(r.first)];
                v.resize(n);
                for (std::size_t i = 0; i < n && off + i < h[0].size(); ++i)
                {
                    v[i] = vector{h[0][off + i], h[1][off + i], h[2][off + i]};
                }
                off += n;
            }
        };
        if (hasAMI_)    fromInterface(amiRuns_, am);
        if (hasCyclic_) fromInterface(cycRuns_, cy);
        return out;
    }

    SurfaceScalarField DeviceSimpleSolver::meshPhiField(const std::vector<FvPatch>& fvp) const
    {
        SurfaceScalarField out;
        if (!meshPhiValid_)
        {
            return out;
        }
        const std::size_t nIF = static_cast<std::size_t>(dm_.nInternalFaces);
        out.internal.assign(meshPhi_.begin(), meshPhi_.begin() + static_cast<std::ptrdiff_t>(std::min(nIF, meshPhi_.size())));
        out.boundary.resize(fvp.size());
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            const std::size_t st = static_cast<std::size_t>(fvp[pi].start);
            const std::size_t n = static_cast<std::size_t>(fvp[pi].size);
            if (fvp[pi].type == "empty" || st + n > meshPhi_.size())
            {
                continue;
            }
            out.boundary[pi].assign(meshPhi_.begin() + static_cast<std::ptrdiff_t>(st),
                                    meshPhi_.begin() + static_cast<std::ptrdiff_t>(st + n));
        }
        return out;
    }

    void DeviceSimpleSolver::correctUf()
    {
        if (!ufActive_) return;
        const DeviceMesh& dm = dm_;
        for (int k = 0; k < 3; ++k)
        {
            deviceInterpolate(dm, Uk_[k], UfInt_[k]);            // fvc::interpolate(U), internal faces
            deviceBCValue(dbU_.comp[k], Uk_[k], UfBnd_[k]);      // ...and U_b on the ordinary patches
            if (hasAMI_)    deviceAmiFaceValue(ami_, Uk_[k], UfAmi_[k]);      // ...and the coupled ones,
        }                                                                     //    where it is the interp
        if (hasCyclic_)
        {
            cyclicFaceVelocity(cyc_, Uk_, UfCyc_);
        }
        deviceCorrectUf(dm.nInternalFaces, nullptr, dm.Sfx, dm.Sfy, dm.Sfz, dm.magSf, phiInt_,
                        UfInt_[0], UfInt_[1], UfInt_[2]);
        deviceCorrectUf(dm.nBndFaces, dm.bndGFace.data(), dm.Sfx, dm.Sfy, dm.Sfz, dm.magSf, phiBnd_,
                        UfBnd_[0], UfBnd_[1], UfBnd_[2]);
        if (hasAMI_)
            deviceCorrectUf(ami_.n, nullptr, ami_.Sfx, ami_.Sfy, ami_.Sfz, ami_.magSf, ami_.phi,
                            UfAmi_[0], UfAmi_[1], UfAmi_[2]);
        if (hasCyclic_)
            deviceCorrectUf(cyc_.n, nullptr, cyc_.Sfx, cyc_.Sfy, cyc_.Sfz, cyc_.magSf, cyc_.phi,
                            UfCyc_[0], UfCyc_[1], UfCyc_[2]);
    }

    // OF CorrectPhi (finiteVolume/cfdTools/general/CorrectPhi/CorrectPhi.C) together with the pimpleFoam.C
    // lines that wrap it:
    //
    //     phi = mesh.Sf() & Uf();          // absolute flux from the MAPPED surface velocity
    //     CorrectPhi(U, phi, p, rAUf = 1, divU = 0, pimple);
    //     fvc::makeRelative(phi, U);
    //
    // WHY IT EXISTS. When the mesh moves, the stored phi was computed on the OLD face areas. Reusing it
    // is not a small error on a rotating or sliding interface, where a face's Sf changes direction as
    // well as size: the momentum equation convects with a flux that does not close, and the pressure
    // equation is then asked to fix a continuity error that is really a geometry error. On brae the
    // symptom was unmistakable -- the two worst cases in the pimpleFoam sweep were exactly the two whose
    // continuity residual ran away (axialTurbine contLocal 2.0, oscillatingInletPeriodicAMI2D 3.4).
    //
    // Uf IS THE INPUT, not phi. That is the whole point: Uf is a face VELOCITY, so remapping it onto the
    // new Sf gives a flux consistent with the new geometry, which the old flux is not. This is why the
    // solver refuses to run the projection unless Uf is being maintained.
    scalar DeviceSimpleSolver::correctPhi(const std::vector<FvPatch>& fvp, int nNonOrth)
    {
        const DeviceMesh& dm = dm_;
        if (!ufActive_ || dm.nCells <= 0) return 0;
        // pcorr takes p's patch types (CorrectPhi.C:56-70), so a fan pair's pcorr is a jump cyclic too; this path builds it
        // as a plain cyclic. No fan case reaches here on a static mesh; refused rather than correct the flux without it.
        if (!fanPairs_.empty() || !amiJumpPairs_.empty())
        {
            throw std::runtime_error(
                "brae: correctPhi on a mesh with a jump cyclic (a fan, or a jump cyclicAMI): the pcorr equation here "
                "carries no jump across the pair.");
        }

        // ---- phi = Sf & Uf, on every face family the mesh has ---------------------------------------
        deviceDotSf(dm.nInternalFaces, nullptr, dm.Sfx, dm.Sfy, dm.Sfz,
                    UfInt_[0], UfInt_[1], UfInt_[2], phiInt_);
        deviceDotSf(dm.nBndFaces, dm.bndGFace.data(), dm.Sfx, dm.Sfy, dm.Sfz,
                    UfBnd_[0], UfBnd_[1], UfBnd_[2], phiBnd_);
        if (hasAMI_)    deviceDotSf(ami_.n, nullptr, ami_.Sfx, ami_.Sfy, ami_.Sfz,
                                    UfAmi_[0], UfAmi_[1], UfAmi_[2], ami_.phi);
        if (hasCyclic_) deviceDotSf(cyc_.n, nullptr, cyc_.Sfx, cyc_.Sfy, cyc_.Sfz,
                                    UfCyc_[0], UfCyc_[1], UfCyc_[2], cyc_.phi);

        // ---- correctUphiBCs: phi_b = U_b & Sf wherever U fixes its value ----------------------------
        // OF sets this BEFORE the projection so the prescribed wall/inlet flux is what pcorr has to work
        // around, not something it is free to correct away. adjustMask_ is already !fixesValue(), built
        // from the same patch order as phiBnd_.
        {
            DeviceBuffer<scalar> ubx, uby, ubz, phiFix;
            deviceBCValue(dbU_.comp[0], Uk_[0], ubx);
            deviceBCValue(dbU_.comp[1], Uk_[1], uby);
            deviceBCValue(dbU_.comp[2], Uk_[2], ubz);
            deviceBoundaryFlux(dm, ubx, uby, ubz, phiFix);
            deviceSelectFixedFlux(adjustMask_, phiFix, phiBnd_);
        }

        // ---- pcorr.needReference(): adjustPhi on the RELATIVE flux, as OF does ----------------------
        // The bracket matters. adjustPhi enforces global continuity, and on a moving mesh the quantity
        // that has to balance is the flux RELATIVE to the mesh -- the absolute one legitimately does not
        // sum to zero when the domain volume is changing. OF makes it relative, adjusts, makes it
        // absolute again (CorrectPhi.C:79-84); dropping the round trip would push the volume-change rate
        // into the adjustment.
        if (ctl_.needRef && meshPhiValid_ && !meshPhi_.empty())
        {
            const std::vector<scalar> mp = schemeMeshPhi();
            applyMeshPhi(fvp, mp, scalar(-1), phiInt_, phiBnd_, cyc_.phi, ami_.phi);
            deviceAdjustPhi(adjustMask_, phiBnd_, &phiInt_);
            applyMeshPhi(fvp, mp, scalar(+1), phiInt_, phiBnd_, cyc_.phi, ami_.phi);
        }
        else if (ctl_.needRef)
        {
            deviceAdjustPhi(adjustMask_, phiBnd_, &phiInt_);
        }

        // ---- the pcorr Poisson: laplacian(1, pcorr) == div(phi) -------------------------------------
        // rAUf is the dimensioned scalar 1 in pimpleFoam's correctPhi.H, so the diffusivity is unity on
        // every face and in every cell -- not rAU. Using rAU here would still project the flux, but to a
        // different weighting than OF's, and the difference does not vanish with mesh refinement.
        DeviceBuffer<scalar> onesF, onesC, pcorr;
        onesF.copyFrom(std::vector<scalar>(static_cast<std::size_t>(std::max(dm.nInternalFaces, 0)), scalar(1)));
        onesC.copyFrom(std::vector<scalar>(static_cast<std::size_t>(nC_), scalar(1)));
        pcorr.copyFrom(std::vector<scalar>(static_cast<std::size_t>(nC_), scalar(0)));

        DeviceSolverPerf pr{};
        const int nPasses = std::max(nNonOrth, 0) + 1;
        // pcorr's correction past the first pass (pass 0's pcorr is zero) under `limited corrected <psi>`: taken whole by
        // deviceLaplacianCorrFlux and interfaceLapCorrP below, so refused, as the momentum laplacian's used to be run
        if (nPasses > 1 && ctl_.nonOrth && lapLimit(ctl_, "pcorr") < scalar(1))
            throw std::runtime_error("brae: correctPhi's pcorr equation under laplacianSchemes `limited corrected "
                                     + std::to_string(ctl_.nonOrthLimit) + "` with nNonOrthogonalCorrectors "
                                     + std::to_string(nNonOrth) + ": its non-orthogonal correction is not capped here; refused "
                                       "rather than run the whole correction");
        for (int pass = 0; pass < nPasses; ++pass)
        {
            // pcorr.select(pimple.finalNonOrthogonalIter()) (CorrectPhi.C:108-110): the last pass on pcorrFinal, those
            // before it on pcorr, each looked up where it is solved, so a missing one stops OpenFOAM at that pass
            const bool finalPass = pass == nPasses - 1;
            if (finalPass ? ctl_.pcorrFinalMissing : ctl_.pcorrMissing)
            {
                throw std::runtime_error(std::string("brae: correctPhi: system/fvSolution has no solver entry for `")
                                         + (finalPass ? "pcorrFinal" : "pcorr") + "`, on which CorrectPhi solves "
                                         + (finalPass ? "its last" : "an earlier") + " non-orthogonal pass "
                                           "(pcorr.select(finalNonOrthogonalIter())); OpenFOAM stops at that lookup");
            }
            DeviceBuffer<scalar> pcD, pcU, pcL, pcIC, pcBC, diagC, b, divPhi, ffc;
            deviceLaplacianCoeffs(dm, onesF, pcD, pcU, pcL, ctl_.nonOrth || ctl_.nonOrthCoeffs);
            deviceBCLaplacianCoeffs(dbPcorr_, onesC, pcIC, pcBC);
            deviceDiv(dm, phiInt_, phiBnd_, divPhi);
            if (hasCyclic_) interfaceAddDiv(cyc_, dm.V, divPhi);
            if (hasAMI_)    interfaceAddDiv(ami_, dm.V, divPhi);
            deviceFoldPressure(dm, pcD, divPhi, pcIC, pcBC, diagC, b);
            if (hasCyclic_) interfaceAssembleLaplacian(cyc_, onesC, diagC, /*addToDiag*/true);
            if (hasAMI_)    interfaceAssembleLaplacian(ami_, onesC, diagC, /*addToDiag*/true);

            DeviceBuffer<scalar> ffcCyc, ffcAmi;
            if (ctl_.nonOrth && pass > 0)   // pass 0 has pcorr == 0, so its gradient contributes nothing
            {
                if (ctl_.gradPcorrLeastSq && (hasCyclic_ || hasAMI_))
                {
                    throw std::runtime_error("brae: correctPhi: grad(pcorr) resolves to `leastSquares` on a mesh with a "
                                             "cyclic or cyclicAMI interface, which no least-squares fit here carries.");
                }
                DeviceBuffer<scalar> gx, gy, gz, pbv, sc;
                deviceBCValue(dbPcorr_, pcorr, pbv);
                deviceGradOf(dm, pcorr, pbv, ctl_.gradPcorrLeastSq, scalar(0), gx, gy, gz);   // gradSchemes grad(pcorr)
                if (hasCyclic_) interfaceAddGrad(cyc_, pcorr, dm.V, gx, gy, gz);
                if (hasAMI_)    interfaceAddGrad(ami_, pcorr, dm.V, gx, gy, gz);
                deviceLaplacianCorrFlux(dm, onesF, gx, gy, gz, ffc);
                deviceFaceDivSource(dm, ffc, sc);
                deviceAxpy(1.0, sc, b);
                if (hasCyclic_) interfaceLapCorrP(cyc_, onesC, gx, gy, gz, b, ffcCyc);
                if (hasAMI_)    interfaceLapCorrP(ami_, onesC, gx, gy, gz, b, ffcAmi);
            }
            // pcorr inherits p's reference requirement exactly: its patches are fixedValue wherever p's
            // fix a value, so it is singular in precisely the cases p is.
            // ...and pcorr's the same way, at the cell CorrectPhi names, pcorrEqn.setReference(0, 0) (CorrectPhi.C:106), its
            // increment the internal faces' sum. (The path without a coupled pair takes pRefCell there: the same cell unless
            // the case moves pRefCell off 0; open, ungated.)
            if (ctl_.needRef)
            {
                static const bool diagonalShift = std::getenv("BRAE_CONTROL_REFERENCE_DIAGONAL_SHIFT") != nullptr;
                if ((hasCyclic_ || hasAMI_) && diagonalShift)
                {
                    const scalar eps = -1e-10 * (deviceSumMag(diagC) / nC_);
                    deviceAxpy(eps, ones_, diagC);
                }
                else if (hasCyclic_ || hasAMI_)
                {
                    deviceSetReferenceFrom(diagC, b, 0, scalar(0), pcD);
                }
                else
                {
                    deviceSetReference(diagC, b, ctl_.pRefCell, scalar(0));
                }
            }
            // Jacobi-PCG, not the AMG path p uses: amgGalerkin re-coarsens the shared hierarchy in place,
            // and pcorr is a unit-diffusivity Poisson solved to a loose tolerance once per mesh move --
            // not worth handing it p's hierarchy and then rebuilding that for p on the next line.
            // both interfaces on a mesh with both, as the pressure's view; CONTROL BRAE_CONTROL_CYCLIC_AMI_ONE_INTERFACE=1:
            // the cyclic's alone, as before
            static const bool pcorrOneInterface = std::getenv("BRAE_CONTROL_CYCLIC_AMI_ONE_INTERFACE") != nullptr;
            const DeviceLduView pv = (hasCyclic_ && hasAMI_ && !pcorrOneInterface)
                ? deviceLduViewCyclicAmi(dm, diagC, pcU, pcL, cyc_.n, cyc_.ownCell.data(), cyc_.nbrCell.data(),
                                         cyc_.ifCoeff.data(), ami_.n, ami_.ownCell.data(), ami_.off.data(), ami_.nbrCell.data(),
                                         ami_.weight.data(), ami_.ifCoeff.data())
                : (hasCyclic_ || hasAMI_)
                ? (hasCyclic_
                    ? deviceLduViewCyclic(dm, diagC, pcU, pcL, cyc_.n, cyc_.ownCell.data(), cyc_.nbrCell.data(), cyc_.ifCoeff.data())
                    : deviceLduViewAmi(dm, diagC, pcU, pcL, ami_.n, ami_.ownCell.data(), ami_.off.data(), ami_.nbrCell.data(), ami_.weight.data(), ami_.ifCoeff.data()))
                : deviceLduView(dm, diagC, pcU, pcL);
            const scalar nf = deviceNormFactor(pv, pcorr, b, ones_);
            const DeviceSolverPerf r = deviceJacobiPCG(pv,
                                                       b,
                                                       pcorr,
                                                       nf,
                                                       finalPass ? ctl_.tolPcorrFinal : ctl_.tolPcorr,
                                                       finalPass ? ctl_.relTolPcorrFinal : ctl_.relTolPcorr,
                                                       finalPass ? ctl_.maxIterPcorrFinal : ctl_.maxIterPcorr,
                                                       finalPass ? ctl_.minIterPcorrFinal : ctl_.minIterPcorr);
            if (pass == 0) pr = r;

            if (finalPass)   // OF: phi -= pcorrEqn.flux() on the FINAL non-orthogonal pass only
            {
                DeviceBuffer<scalar> fi, fb;
                deviceMatrixFluxInternal(pv, pcorr, fi);
                deviceAxpy(-1.0, fi, phiInt_);
                if (ffc.size()) deviceAxpy(-1.0, ffc, phiInt_);
                deviceMatrixFluxBoundary(dbPcorr_, pcIC, pcBC, pcorr, fb);
                deviceAxpy(-1.0, fb, phiBnd_);
                if (hasCyclic_) interfaceCorrectFlux(cyc_, pcorr);   // cyc_.phi -= ifCoeff*(pcorr_nbr - pcorr_own)
                if (hasAMI_)    interfaceCorrectFlux(ami_, pcorr);
                if (ffcCyc.size()) deviceAxpy(-1.0, ffcCyc, cyc_.phi);
                if (ffcAmi.size()) deviceAxpy(-1.0, ffcAmi, ami_.phi);
            }
        }

        // ---- pimpleFoam.C: make the flux relative to the mesh motion --------------------------------
        makeFluxRelative(fvp, dm.nInternalFaces);
        return pr.initialResidual;
    }

    CourantNumbers DeviceSimpleSolver::courantNumbers(scalar deltaT) const
    {
        CourantNumbers c;
        const DeviceMesh& dm = dm_;
        if (dm.nCells <= 0) return c;
        DeviceBuffer<scalar> sumPhi;
        deviceSurfaceSumMagPhi(dm, phiInt_, phiBnd_,
                               hasCyclic_ ? &cyc_.ownCell : nullptr, hasCyclic_ ? &cyc_.phi : nullptr,
                               hasAMI_    ? &ami_.ownCell : nullptr, hasAMI_    ? &ami_.phi : nullptr,
                               sumPhi);
        // OF CourantNo.H: CoNum = 0.5*max(sumPhi/V)*deltaT, meanCoNum = 0.5*(sum(sumPhi)/sum(V))*deltaT.
        const scalar sumV = deviceSumMag(dm.V);
        c.CoNum     = scalar(0.5)*deviceMaxRatio(sumPhi, dm.V)*deltaT;
        c.meanCoNum = (sumV > 0) ? scalar(0.5)*(deviceSumMag(sumPhi)/sumV)*deltaT : scalar(0);
        return c;
    }


    void DeviceSimpleSolver::makeFluxRelative(const std::vector<FvPatch>& fvp, label nInternalFaces)
    {
        if (!meshPhiValid_ || meshPhi_.empty()) return;
        applyMeshPhi(fvp, schemeMeshPhi(), scalar(-1), phiInt_, phiBnd_, cyc_.phi, ami_.phi);
        (void)nInternalFaces;
    }

    // Split the flattened interface flux back out per coupled patch, and put it back. Both directions use
    // the SAME (patch, count) runs recorded where the interface was built, so a layout change cannot make
    // the write and the read disagree silently.
    // The patches whose `value` is written evaluated: a cyclicAMI (cyclicAMIFvPatchField::write), a cyclicACMI
    // (cyclicACMIFvPatchField::write, its value the coupled evaluation, coupledFvPatchField::evaluate, on the ACMI's
    // re-normalised weights) and a cyclicPeriodicAMI, whose fields are cyclicAMI's. CONTROL BRAE_CONTROL_ACMI_TEMPLATE_VALUES=1:
    // a cyclicACMI and a cyclicPeriodicAMI write the template, as before -- MEASURED on the tests/bc_rows cyclicACMI rows
    // (simpleFoam, pimpleFoam, rhoSimpleFoam), every cell within 1.5e-10 of OpenFOAM and the ACMI patches' U 0.18-0.19 off it,
    // the start file's value echoed (Arrhenius 6724002).
    static bool isAmiValuePatch(const std::string& type)
    {
        static const bool acmiTemplate = std::getenv("BRAE_CONTROL_ACMI_TEMPLATE_VALUES") != nullptr;
        if (type == "cyclicAMI")
        {
            return true;
        }
        return !acmiTemplate && (type == "cyclicACMI" || type == "cyclicPeriodicAMI");
    }

    std::map<std::string, std::vector<scalar>> DeviceSimpleSolver::amiPatchValues(
        AmiValueField field,
        const std::vector<FvPatch>& fvp) const
    {
        const DeviceBuffer<scalar>& cell = field == AmiValueField::p ? dp_
                                         : field == AmiValueField::k ? dk_
                                         : field == AmiValueField::eps ? de_
                                         : dnut_;
        return amiPatchValues(cell, fvp, field == AmiValueField::p ? pAmiJumpPtr() : nullptr);
    }

    std::map<std::string, std::vector<scalar>> DeviceSimpleSolver::amiPatchValues(
        const DeviceBuffer<scalar>& cell,
        const std::vector<FvPatch>& fvp,
        const DeviceBuffer<scalar>* jump) const
    {
        std::map<std::string, std::vector<scalar>> out;
        static const bool templateValues = std::getenv("BRAE_CONTROL_AMI_TEMPLATE_VALUES") != nullptr;
        if (templateValues || !hasAMI_ || ami_.n == 0)
        {
            return out;
        }
        if (cell.size() != static_cast<std::size_t>(nC_))
        {
            return out;
        }
        DeviceBuffer<scalar> fv;
        deviceAmiFaceValue(ami_, cell, fv, jump);
        const std::vector<scalar> h = fv.host();
        std::size_t off = 0;
        for (const auto& r : amiRuns_)
        {
            const std::size_t n = static_cast<std::size_t>(r.second);
            if (off + n > h.size())
            {
                break;
            }
            if (r.first >= 0 && r.first < static_cast<label>(fvp.size()) && isAmiValuePatch(fvp[r.first].type))
            {
                out[fvp[r.first].name] = std::vector<scalar>(h.begin() + off, h.begin() + off + n);
            }
            off += n;
        }
        return out;
    }

    std::map<std::string, std::vector<vector>> DeviceSimpleSolver::amiPatchValuesU(
        const std::vector<FvPatch>& fvp) const
    {
        std::map<std::string, std::vector<vector>> out;
        static const bool templateValues = std::getenv("BRAE_CONTROL_AMI_TEMPLATE_VALUES") != nullptr;
        if (templateValues || !hasAMI_ || ami_.n == 0)
        {
            return out;
        }
        // the neighbour's cells AMI-interpolated, rotated across a rotational pair (patchNeighbourField's transform)
        DeviceBuffer<scalar> nx, ny, nz;
        if (ami_.rotational)
        {
            deviceAmiInterpolateVec(ami_, Uk_[0], Uk_[1], Uk_[2], nx, ny, nz);
        }
        else
        {
            deviceAmiInterpolate(ami_, Uk_[0], nx);
            deviceAmiInterpolate(ami_, Uk_[1], ny);
            deviceAmiInterpolate(ami_, Uk_[2], nz);
        }
        const std::vector<scalar> hx = nx.host();
        const std::vector<scalar> hy = ny.host();
        const std::vector<scalar> hz = nz.host();
        const std::vector<scalar> w = ami_.weights.host();
        const std::vector<label> own = ami_.ownCell.host();
        const std::vector<scalar> ux = Uk_[0].host();
        const std::vector<scalar> uy = Uk_[1].host();
        const std::vector<scalar> uz = Uk_[2].host();
        std::size_t off = 0;
        for (const auto& r : amiRuns_)
        {
            const std::size_t n = static_cast<std::size_t>(r.second);
            if (off + n > hx.size() || off + n > w.size() || off + n > own.size())
            {
                break;
            }
            if (r.first >= 0 && r.first < static_cast<label>(fvp.size()) && isAmiValuePatch(fvp[r.first].type))
            {
                std::vector<vector>& v = out[fvp[r.first].name];
                v.resize(n);
                for (std::size_t i = 0; i < n; ++i)
                {
                    const std::size_t f = off + i;
                    const label c = own[f];
                    const scalar a = w[f];
                    v[i] = vector{a*ux[c] + (scalar(1) - a)*hx[f], a*uy[c] + (scalar(1) - a)*hy[f], a*uz[c] + (scalar(1) - a)*hz[f]};
                }
            }
            off += n;
        }
        return out;
    }

    std::vector<std::pair<label, std::vector<scalar>>> DeviceSimpleSolver::interfacePatchFlux() const
    {
        std::vector<std::pair<label, std::vector<scalar>>> out;
        auto split = [&out](const std::vector<std::pair<label, label>>& runs, const DeviceBuffer<scalar>& phi)
        {
            if (runs.empty() || phi.size() == 0) return;
            const std::vector<scalar> h = phi.host();
            std::size_t off = 0;
            for (const auto& r : runs)
            {
                const std::size_t n = static_cast<std::size_t>(r.second);
                if (off + n > h.size()) break;                      // layout mismatch: write nothing rather than garbage
                out.push_back({r.first, std::vector<scalar>(h.begin() + off, h.begin() + off + n)});
                off += n;
            }
        };
        split(cycRuns_, cyc_.phi);
        split(amiRuns_, ami_.phi);
        return out;
    }

    std::vector<std::pair<label, std::vector<scalar>>> DeviceSimpleSolver::interfacePatchFluxCarried() const
    {
        return interfacePatchFluxFrom(cycPhiCarried_, amiPhiCarried_);
    }

    std::vector<std::pair<label, std::vector<scalar>>> DeviceSimpleSolver::interfacePatchFluxFrom(
        const DeviceBuffer<scalar>& cyc,
        const DeviceBuffer<scalar>& ami) const
    {
        std::vector<std::pair<label, std::vector<scalar>>> out;
        auto split = [&out](const std::vector<std::pair<label, label>>& runs, const DeviceBuffer<scalar>& phi)
        {
            if (runs.empty() || phi.size() == 0)
            {
                return;
            }
            const std::vector<scalar> h = phi.host();
            std::size_t off = 0;
            for (const auto& r : runs)
            {
                const std::size_t n = static_cast<std::size_t>(r.second);
                if (off + n > h.size())
                {
                    break;
                }
                out.push_back({r.first, std::vector<scalar>(h.begin() + off, h.begin() + off + n)});
                off += n;
            }
        };
        split(cycRuns_, cyc);
        split(amiRuns_, ami);
        return out;
    }

    void DeviceSimpleSolver::interfacePatchFluxInto(
        const std::vector<std::pair<label, std::vector<scalar>>>& byPatch,
        DeviceBuffer<scalar>& cyc,
        DeviceBuffer<scalar>& ami,
        const char* what) const
    {
        auto fill = [&byPatch, what](const std::vector<std::pair<label, label>>& runs, std::size_t total,
                                     DeviceBuffer<scalar>& out)
        {
            if (runs.empty() || total == 0)
            {
                return;
            }
            std::vector<scalar> h;
            h.reserve(total);
            for (const auto& r : runs)
            {
                const std::size_t n = static_cast<std::size_t>(r.second);
                const std::vector<scalar>* v = nullptr;
                for (const auto& b : byPatch)
                {
                    if (b.first == r.first)
                    {
                        v = &b.second;
                        break;
                    }
                }
                if (!v || v->size() != n)
                {
                    throw std::runtime_error(std::string("brae: ") + what + " holds no value for coupled patch "
                                             + std::to_string(r.first) + " (" + std::to_string(n) + " faces)");
                }
                h.insert(h.end(), v->begin(), v->end());
            }
            if (h.size() != total)
            {
                throw std::runtime_error(std::string("brae: ") + what + "'s coupled patch values do not span the pair");
            }
            out.copyFrom(h);
        };
        fill(cycRuns_, cyc_.phi.size(), cyc);
        fill(amiRuns_, ami_.phi.size(), ami);
    }

    // ...and the interface flux at this step's top, phi_0 on the coupled patches (cycPhiOld_ and amiPhiOld_ hold the
    // interface's phi.oldTime(), aged in advanceTime; empty before the first step)
    std::vector<std::pair<label, std::vector<scalar>>> DeviceSimpleSolver::interfacePatchFluxOld() const
    {
        return interfacePatchFluxFrom(cycPhiOld_, amiPhiOld_);
    }

    std::vector<std::pair<label, std::vector<scalar>>> DeviceSimpleSolver::cnCorrDphidt0Interface() const
    {
        return interfacePatchFluxFrom(cnCorrDphidt0Cyc_, cnCorrDphidt0Ami_);
    }

    std::vector<vector> DeviceSimpleSolver::cnCorrDdt0U() const
    {
        const std::vector<scalar> x = cnCorrDdt0U_[0].host();
        const std::vector<scalar> y = cnCorrDdt0U_[1].host();
        const std::vector<scalar> z = cnCorrDdt0U_[2].host();
        std::vector<vector> v(x.size());
        for (std::size_t i = 0; i < x.size(); ++i)
        {
            v[i] = vector{x[i], y[i], z[i]};
        }
        return v;
    }

    std::vector<vector> DeviceSimpleSolver::cnCorrDdt0UBoundary() const
    {
        const std::vector<scalar> x = cnCorrDdt0Ub_[0].host();
        const std::vector<scalar> y = cnCorrDdt0Ub_[1].host();
        const std::vector<scalar> z = cnCorrDdt0Ub_[2].host();
        std::vector<vector> v(x.size());
        for (std::size_t i = 0; i < x.size(); ++i)
        {
            v[i] = vector{x[i], y[i], z[i]};
        }
        return v;
    }

    void DeviceSimpleSolver::setCnCorrRestart(
        const std::vector<vector>& ddt0U,
        const std::vector<vector>& ddt0UBoundary,
        const std::vector<scalar>& dphidt0Internal,
        const std::vector<scalar>& dphidt0Boundary,
        const std::vector<std::pair<label, std::vector<scalar>>>& dphidt0Interface,
        long startIndex)
    {
        if (ddtScheme_ != DdtScheme::CrankNicolson)
        {
            throw std::runtime_error("brae: setCnCorrRestart on a run whose ddt scheme is not CrankNicolson");
        }
        if (ddt0U.size() != static_cast<std::size_t>(nC_) || dphidt0Internal.size() != phiInt_.size()
            || dphidt0Boundary.size() != phiBnd_.size())
        {
            throw std::runtime_error("brae: the CrankNicolson restart's ddtCorrDdt0(U) or ddtCorrDdt0(phi) does not fit the mesh");
        }
        for (int k = 0; k < 3; ++k)
        {
            std::vector<scalar> c(ddt0U.size()), b(ddt0UBoundary.size());
            for (std::size_t i = 0; i < ddt0U.size(); ++i)
            {
                c[i] = k == 0 ? ddt0U[i].x : (k == 1 ? ddt0U[i].y : ddt0U[i].z);
            }
            for (std::size_t i = 0; i < ddt0UBoundary.size(); ++i)
            {
                b[i] = k == 0 ? ddt0UBoundary[i].x : (k == 1 ? ddt0UBoundary[i].y : ddt0UBoundary[i].z);
            }
            cnCorrDdt0U_[k].copyFrom(c);
            cnCorrDdt0Ub_[k].copyFrom(b);
        }
        cnCorrDphidt0Int_.copyFrom(dphidt0Internal);
        cnCorrDphidt0Bnd_.copyFrom(dphidt0Boundary);
        // ...and its pair values, MUST_READ in OpenFOAM's coupled fvsPatchField (coupledFvsPatchField.H:89). CONTROL
        // BRAE_CONTROL_CN_PAIR_DPHIDT0_UNREAD=1: the pair's left zero
        static const bool pairUnread = std::getenv("BRAE_CONTROL_CN_PAIR_DPHIDT0_UNREAD") != nullptr;
        if (pairUnread)
        {
            cnCorrDphidt0Cyc_.copyFrom(std::vector<scalar>(cyc_.phi.size(), scalar(0)));
            cnCorrDphidt0Ami_.copyFrom(std::vector<scalar>(ami_.phi.size(), scalar(0)));
        }
        else
        {
            interfacePatchFluxInto(dphidt0Interface, cnCorrDphidt0Cyc_, cnCorrDphidt0Ami_, "the start's ddtCorrDdt0(phi)");
        }
        cnCorrStart_ = -2;
        cnCorrEvaluated_ = startIndex;
    }

    std::vector<vector> DeviceSimpleSolver::Uold() const
    {
        const std::vector<scalar> x = Uold_[0].host();
        const std::vector<scalar> y = Uold_[1].host();
        const std::vector<scalar> z = Uold_[2].host();
        std::vector<vector> v(x.size());
        for (std::size_t i = 0; i < x.size(); ++i)
        {
            v[i] = vector{x[i], y[i], z[i]};
        }
        return v;
    }

    std::vector<vector> DeviceSimpleSolver::UoldBoundary() const
    {
        const std::vector<scalar> x = UbOld_[0].host();
        const std::vector<scalar> y = UbOld_[1].host();
        const std::vector<scalar> z = UbOld_[2].host();
        std::vector<vector> v(x.size());
        for (std::size_t i = 0; i < x.size(); ++i)
        {
            v[i] = vector{x[i], y[i], z[i]};
        }
        return v;
    }

    void DeviceSimpleSolver::updateDfmInlets()
    {
        // the clock: a steady driver's iteration (setSteadyInletClock), else pimpleStep's step
        const long index = steadyInletClock_ ? steadyInletIndex_ : timeIndex_;
        const scalar dt = steadyInletClock_ ? steadyInletDeltaT_ : deltaT_;
        if (index < 0)
        {
            throw std::runtime_error("brae: a digital-filter inlet reached its update with no time index set (setTimeIndex)");
        }
        for (DfmInlet& in : dfm_)
        {
            if (in.lastIndex == index)
            {
                continue;
            }
            // curTimeIndex_ == -1: initialisePatch() first (turbulentDigitalFilterInletFvPatchField.C:383-386), with the
            // deltaT of the step that asks
            if (!in.gen->initialised())
            {
                in.gen->initialise(in.data, dt);
            }
            const std::vector<vector> v = in.gen->values(dt, dfmAdjustTimeStep_);
            std::vector<scalar> c(static_cast<std::size_t>(in.count));
            for (int k = 0; k < 3; ++k)
            {
                for (label i = 0; i < in.count; ++i)
                {
                    const vector& u = v[static_cast<std::size_t>(i)];
                    c[static_cast<std::size_t>(i)] = k == 0 ? u.x : (k == 1 ? u.y : u.z);
                }
                cudaCheck(cudaMemcpy(dbU_.comp[k].refValue.data() + in.offset, c.data(),
                                     static_cast<std::size_t>(in.count)*sizeof(scalar), cudaMemcpyHostToDevice),
                          "digital-filter inlet values");
            }
            in.lastIndex = index;
        }
        // the DFSEM inlets: the first draw seeds the eddies (initialisePatch, initialiseEddyBox, initialiseEddies), each
        // new time index convects them by the step's deltaT and sums their fluctuations
        for (DfsemInlet& in : dfsem_)
        {
            if (in.lastIndex == index)
            {
                continue;
            }
            if (!in.gen->initialised())
            {
                in.gen->initialise(in.data);
            }
            const std::vector<vector> v = in.gen->values(dt);
            std::vector<scalar> c(static_cast<std::size_t>(in.count));
            for (int k = 0; k < 3; ++k)
            {
                for (label i = 0; i < in.count; ++i)
                {
                    const vector& u = v[static_cast<std::size_t>(i)];
                    c[static_cast<std::size_t>(i)] = k == 0 ? u.x : (k == 1 ? u.y : u.z);
                }
                cudaCheck(cudaMemcpy(dbU_.comp[k].refValue.data() + in.offset, c.data(),
                                     static_cast<std::size_t>(in.count)*sizeof(scalar), cudaMemcpyHostToDevice),
                          "DFSEM inlet values");
            }
            in.lastIndex = index;
        }
        // the turbulentInlet patches: updateCoeffs once a time index (turbulentInletFvPatchField.C:116-152), from the value
        // each holds -- the last step's, on the first the file's
        for (TurbInlet& in : turbInlet_)
        {
            if (!in.state->update(index, in.value))
            {
                continue;
            }
            std::vector<scalar> c(static_cast<std::size_t>(in.count));
            for (int k = 0; k < 3; ++k)
            {
                for (label i = 0; i < in.count; ++i)
                {
                    const vector& u = in.value[static_cast<std::size_t>(i)];
                    c[static_cast<std::size_t>(i)] = k == 0 ? u.x : (k == 1 ? u.y : u.z);
                }
                cudaCheck(cudaMemcpy(dbU_.comp[k].refValue.data() + in.offset, c.data(),
                                     static_cast<std::size_t>(in.count)*sizeof(scalar), cudaMemcpyHostToDevice),
                          "turbulentInlet values");
            }
        }
    }

    // mappedPatchBase's NEARESTCELL sampling (mappedPatchBase.C:309-349): every face centre plus the patch's offset, and the
    // cell the cell tree finds it inside (indexedOctree<treeDataCell>::findInside over polyMesh::CELL_TETS). Ported as the
    // face-plane test (primitiveMesh::pointInCell, FACE_PLANES), which is the tet test's answer on a convex cell with planar
    // faces; a sampled cell with a face off its plane, a sample in no cell and a sample in two (on a shared face, where the
    // tree's traversal order would decide) are refused by name. The rest of the mappedPatch dictionary brae reads is
    // refused unless it is that mode: another sampleMode, another region or patch, an offsetMode other than uniform.
    DeviceSimpleSolver::MappedInlet DeviceSimpleSolver::mappedInletOf(
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const FvPatch& p,
        const PatchInfo& info,
        const MappedFixedValuePatchField& field,
        label offset)
    {
        // the sampling and its refusals are mapped_patch_sampling.cuh's, shared with rhoCentralFoam's CUDA arm
        const std::vector<label> cells = mapped::nearestCells(m, g, p, info);
        MappedInlet in;
        in.offset = offset;
        in.count = p.size;
        in.setAverage = field.setAverage();
        in.average = field.average();
        for (label i = 0; i < p.size; ++i)
        {
            in.magSf.push_back(g.magSf()[p.start + i]);
        }
        in.cells.copyFrom(cells);
        return in;
    }

    void DeviceSimpleSolver::updateMappedInlets()
    {
        // CONTROL BRAE_CONTROL_MAPPED_FROZEN=1: never sampled, the patch held at its file `value` (the fail-proof of the
        // mapped and mappedField rows, tests/bc_rows/rows_map.py)
        static const bool frozen = std::getenv("BRAE_CONTROL_MAPPED_FROZEN") != nullptr;
        if (frozen)
        {
            return;
        }
        for (MappedInlet& in : mapped_)
        {
            // mappedPatchFieldBase::mappedField (.C:630-690, NEARESTCELL with interpolationScheme cell): each face takes
            // the sampled cell's value
            DeviceBuffer<scalar> s[3];
            std::vector<vector> v(static_cast<std::size_t>(in.count));
            for (int k = 0; k < 3; ++k)
            {
                deviceGatherCells(Uk_[k], in.cells, s[k]);
                const std::vector<scalar> h = s[k].host();
                for (label i = 0; i < in.count; ++i)
                {
                    (k == 0 ? v[static_cast<std::size_t>(i)].x : (k == 1 ? v[static_cast<std::size_t>(i)].y : v[static_cast<std::size_t>(i)].z))
                        = h[static_cast<std::size_t>(i)];
                }
            }
            // ...and setAverage (.C:788-802, mapped::setAverage). CONTROL BRAE_CONTROL_MAPPED_SHIFT_ONLY=1: always the
            // shift, never the scaling (for tests/pimple_mapped_inlet_vs_openfoam.sh)
            if (in.setAverage)
            {
                static const bool shiftOnly = std::getenv("BRAE_CONTROL_MAPPED_SHIFT_ONLY") != nullptr;
                mapped::setAverage(v, in.magSf, in.average, shiftOnly);
            }
            std::vector<scalar> c(static_cast<std::size_t>(in.count));
            for (int k = 0; k < 3; ++k)
            {
                for (label i = 0; i < in.count; ++i)
                {
                    const vector& u = v[static_cast<std::size_t>(i)];
                    c[static_cast<std::size_t>(i)] = k == 0 ? u.x : (k == 1 ? u.y : u.z);
                }
                cudaCheck(cudaMemcpy(dbU_.comp[k].refValue.data() + in.offset, c.data(),
                                     static_cast<std::size_t>(in.count)*sizeof(scalar), cudaMemcpyHostToDevice),
                          "mapped inlet values");
            }
        }
    }

    namespace
    {
    // a patch's values into U's three refValue arrays at its faces of the uncoupled boundary layout
    void putURefValues(
        DeviceVectorBoundary& dbU,
        label offset,
        const std::vector<vector>& v,
        const char* what)
    {
        std::vector<scalar> c(v.size());
        for (int k = 0; k < 3; ++k)
        {
            for (std::size_t i = 0; i < v.size(); ++i)
            {
                c[i] = k == 0 ? v[i].x : (k == 1 ? v[i].y : v[i].z);
            }
            cudaCheck(cudaMemcpy(dbU.comp[k].refValue.data() + offset, c.data(), c.size()*sizeof(scalar),
                                 cudaMemcpyHostToDevice),
                      what);
        }
    }
    } // namespace

    // timeVaryingMappedFixedValueFvPatchField::updateCoeffs (.C:171-190): operator==(MappedFile::value(t)) at the run's time,
    // in U's fvMatrix constructor; the corrector's evaluate repeats it at the same time, so once here is the whole of it.
    // CONTROL BRAE_CONTROL_TVMAPPED_FROZEN=1: the value of the first update held for the run
    void DeviceSimpleSolver::updateTimeVaryingMappedU()
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_TVMAPPED_FROZEN") != nullptr;
        if (tvMappedU_.empty() || frozen)
        {
            return;
        }
        for (const TimeVaryingMappedU& e : tvMappedU_)
        {
            const std::vector<vector> v = e.field->valueAt(time_);
            if (static_cast<label>(v.size()) != e.count)
            {
                throw std::runtime_error("brae: a timeVaryingMappedFixedValue U patch's table does not cover its faces.");
            }
            putURefValues(dbU_, e.offset, v, "timeVaryingMappedFixedValue values");
        }
    }

    // outletMappedUniformInletFvPatchField::updateCoeffs (.C:291-419), once a time index (:298, curTimeIndex_): for each
    // outlet, with the solver's phi on it, gSum(phi*U_b)/gSum(phi)*fraction + offset when gSum(phi) > SMALL, else
    // gSum(magSf*U_b)/gSum(magSf) (:340-374); with no timeDelay the stored history is that one value at t, which
    // interpolateXY returns as it is (interpolateXY.C:106-109); the inlet takes the sum over the outlets (:379-401). U_b is
    // the outlet's patch value as the last evaluate left it, rebuilt here from the cells that evaluate read, the sums run
    // in face order as gSum's. CONTROL BRAE_CONTROL_OUTLET_MAPPED_FROZEN=1: never updated, the file's `value` held
    void DeviceSimpleSolver::updateOutletMappedU()
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_OUTLET_MAPPED_FROZEN") != nullptr;
        // CONTROL BRAE_CONTROL_OUTLET_MAPPED_DELAY_IGNORED=1: the timeDelay and the stored history read and never applied,
        // the outlet's value at t taken as it is
        static const bool delayIgnored = std::getenv("BRAE_CONTROL_OUTLET_MAPPED_DELAY_IGNORED") != nullptr;
        if (outletMappedU_.empty() || frozen)
        {
            return;
        }
        if (outletMappedDone_ && outletMappedTime_ == time_)
        {
            return;
        }
        outletMappedDone_ = true;
        outletMappedTime_ = time_;
        DeviceBuffer<scalar> ub[3];
        std::vector<scalar> uh[3];
        for (int k = 0; k < 3; ++k)
        {
            deviceBCValue(dbU_.comp[k], Uk_[k], ub[k]);
            uh[k] = ub[k].host();
        }
        const std::vector<scalar> phi = phiBnd_.host();
        const std::vector<scalar>* const u[3] = {&uh[0], &uh[1], &uh[2]};
        for (const OutletMappedU& e : outletMappedU_)
        {
            // every outlet's history is appended first, then each contributes its part (.C:313-376, 378-401)
            std::vector<vector> v(e.outletStart.size());
            for (std::size_t o = 0; o < e.outletStart.size(); ++o)
            {
                v[o] = mapped::outletMappedValue(phi, u, e.outletStart[o], e.outletCount[o], e.outletMagSf[o],
                                                 e.fraction[o], e.shift[o]);
            }
            vector inletFld{0, 0, 0};
            for (std::size_t o = 0; o < e.outletStart.size(); ++o)
            {
                if (delayIgnored)
                {
                    inletFld = inletFld + v[o];
                    continue;
                }
                inletFld = inletFld + mapped::outletMappedDelayed(outletMapHistories()[e.historyKey[o]], time_,
                                                                  e.timeDelay[o], v[o],
                                                                  "brae: outletMappedUniformInlet patch '" + e.name + "'");
            }
            putURefValues(dbU_, e.offset, std::vector<vector>(static_cast<std::size_t>(e.count), inletFld),
                          "outletMappedUniformInlet values");
        }
    }

    // mappedFlowRateFvPatchVectorField::updateCoeffs (.C:107-182): the sampled faces' flux, U = -phi/magSf on this patch's
    // faces, then n*U for a volumetric flux or n*U/rho_b for a mass flux, rho the registered field's patch values
    // (lookupPatchField(rhoName_), :151) -- this solver's phi is a mass flux exactly where it is compressible. At every
    // updateCoeffs OpenFOAM runs, as mapped's: the momentum assembly and each corrector's U.correctBoundaryConditions().
    // CONTROL BRAE_CONTROL_MAPPED_FLOW_RATE_FROZEN=1: never updated, the file's `value` held
    void DeviceSimpleSolver::updateMappedFlowRateU()
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_MAPPED_FLOW_RATE_FROZEN") != nullptr;
        if (mappedFlowRateU_.empty() || frozen)
        {
            return;
        }
        const std::vector<scalar> phi = phiBnd_.host();
        std::vector<scalar> rho;
        if (compressible_)
        {
            if (rhoBndP_.size() != static_cast<std::size_t>(dbU_.comp[0].n))
            {
                throw std::runtime_error("brae: a mappedFlowRate U patch under a mass flux reached its update before the "
                                         "registered rho's patch values were set");
            }
            rho = rhoBndP_.host();
        }
        for (const MappedFlowRateU& e : mappedFlowRateU_)
        {
            std::vector<vector> v(static_cast<std::size_t>(e.count));
            for (label i = 0; i < e.count; ++i)
            {
                const std::size_t j = static_cast<std::size_t>(i);
                const scalar U = -phi[static_cast<std::size_t>(e.sampled[j])]/e.magSf[j];
                const vector nU{e.nf[j].x*U, e.nf[j].y*U, e.nf[j].z*U};
                if (compressible_)
                {
                    const scalar r = rho[static_cast<std::size_t>(e.offset + i)];
                    v[j] = vector{nU.x/r, nU.y/r, nU.z/r};
                }
                else
                {
                    v[j] = nU;
                }
            }
            putURefValues(dbU_, e.offset, v, "mappedFlowRate values");
        }
    }

    // THE REST OF THE MAPPED FAMILY ON U (unit MAP2), at every updateCoeffs OpenFOAM runs: the momentum assembly's fvMatrix
    // constructor (atAssembly) and each corrector's U.correctBoundaryConditions(), where the patch is not still updated().
    // Mixed (mappedMixedFvPatchField.C:178-214, mappedMixedFieldFvPatchField.C:136-170): refValue the sampled patch's cells
    // (mappedInternalField, mappedPatchFieldBase.C:819-850), refGrad 0, valueFraction nbrKDelta/(nbrKDelta + myKDelta) with
    // KDelta the patch deltaCoeffs times the weightField's cells (mappedWeightField, .C:889-940). InternalValue
    // (mappedFixedInternalValueFvPatchField.C:98-183): mappedFixedValue's update, the sampled patch's values and setAverage
    // (mappedFixedValueFvPatchField.C:114-135, mappedPatchFieldBase.C:696-724, 788-802), then the sampled patch's cells written
    // into this patch's. Pushed (mappedFixedPushedInternalValueFvPatchField.C:98-111): mappedFixedValue's update, then this
    // patch's values written into its cells. VelocityFlux (mappedVelocityFluxFixedValueFvPatchField.C:141-229): the sampled
    // patch's U values, and its phi values into this patch's phi. CONTROLS, the fail-proofs of the rows
    // (tests/bc_rows/rows_map.py): BRAE_CONTROL_MAPPED_MIXED_FROZEN=1 the mixed pair's coefficients never updated;
    // BRAE_CONTROL_MAPPED_INTERNAL_UNWRITTEN=1 the internal-value kinds' cells never written;
    // BRAE_CONTROL_MAPPED_VELOCITY_FLUX_PHI_UNSET=1 mappedVelocityFlux's phi never written;
    // BRAE_CONTROL_MAPPED_STORED_AS_CELLS=1 at a corrector, the sampled patch's corrected cells where the assignment's
    // boundary value stands
    void DeviceSimpleSolver::updateMapped2U(bool atAssembly)
    {
        static const bool mixedFrozen = std::getenv("BRAE_CONTROL_MAPPED_MIXED_FROZEN") != nullptr;
        static const bool unwritten = std::getenv("BRAE_CONTROL_MAPPED_INTERNAL_UNWRITTEN") != nullptr;
        static const bool phiUnset = std::getenv("BRAE_CONTROL_MAPPED_VELOCITY_FLUX_PHI_UNSET") != nullptr;
        static const bool storedAsCells = std::getenv("BRAE_CONTROL_MAPPED_STORED_AS_CELLS") != nullptr;
        // CONTROL BRAE_CONTROL_MAPPED_PUSH_OLD_BEFORE=1: at the first step the old level as advanceTime took it, before the
        // internal-value kinds' write, as before (the pimpleFoam fail-proof of tests/bc_rows/rows_map.py's
        // mappedFixedPushedInternalValue U_inlet_setAverage arm)
        static const bool oldBeforeWrite = std::getenv("BRAE_CONTROL_MAPPED_PUSH_OLD_BEFORE") != nullptr;
        // CONTROL BRAE_CONTROL_MAPPED_PUSH_VALIDATE_LIVE=1: rhoSimpleStep's validate() boundary nut from the cells as the
        // first assembly's write left them, as before (the rhoSimpleFoam fail-proof of the same arm)
        static const bool validateCellsLive = std::getenv("BRAE_CONTROL_MAPPED_PUSH_VALIDATE_LIVE") != nullptr;
        // BRAE_CONTROL_MAPPED_FROZEN=1 (updateMappedInlets' control): kind Field never sampled either
        static const bool mappedFrozen = std::getenv("BRAE_CONTROL_MAPPED_FROZEN") != nullptr;
        if (mapped2U_.empty())
        {
            return;
        }
        std::vector<scalar> phiHost;
        bool phiChanged = false;
        for (Mapped2U& e : mapped2U_)
        {
            if (e.kind == Mapped2U::Field && mappedFrozen)
            {
                continue;
            }
            const std::size_t n = static_cast<std::size_t>(e.count);
            const DeviceBuffer<label>& from = e.cellSampling ? e.sampleCells : e.nbrCells;
            // the sampled cells' U (nearestCell's interpolationScheme cell, or the sampled patch's patchInternalField)
            std::vector<scalar> hc[3];
            for (int k = 0; k < 3; ++k)
            {
                DeviceBuffer<scalar> s;
                deviceGatherCells(Uk_[k], from, s);
                hc[k] = s.host();
            }
            if (e.kind == Mapped2U::Mixed)
            {
                if (mixedFrozen)
                {
                    continue;
                }
                std::vector<scalar> vf(n);
                std::vector<scalar> kMy;
                std::vector<scalar> kNbr;
                if (e.weight == 2)
                {
                    DeviceBuffer<scalar> s;
                    deviceGatherCells(dk_, e.myCells, s);
                    kMy = s.host();
                    deviceGatherCells(dk_, e.nbrCells, s);
                    kNbr = s.host();
                }
                for (std::size_t i = 0; i < n; ++i)
                {
                    scalar my = e.myDelta[i];
                    scalar nbr = e.nbrDelta[i];
                    if (e.weight == 2)
                    {
                        my *= kMy[i];
                        nbr *= kNbr[i];
                    }
                    vf[i] = nbr/(nbr + my);
                }
                const std::vector<scalar> zero(n, scalar(0));
                for (int k = 0; k < 3; ++k)
                {
                    DeviceBoundary& b = dbU_.comp[k];
                    cudaCheck(cudaMemcpy(b.refValue.data() + e.offset, hc[k].data(), n*sizeof(scalar),
                                         cudaMemcpyHostToDevice),
                              "mappedMixed refValue");
                    cudaCheck(cudaMemcpy(b.refGrad.data() + e.offset, zero.data(), n*sizeof(scalar),
                                         cudaMemcpyHostToDevice),
                              "mappedMixed refGrad");
                    cudaCheck(cudaMemcpy(b.valueFraction.data() + e.offset, vf.data(), n*sizeof(scalar),
                                         cudaMemcpyHostToDevice),
                              "mappedMixed valueFraction");
                }
                continue;
            }
            // the patch's new values: the sampled cells (nearestCell), or the sampled patch's values -- its cells as the last
            // evaluate left them, or, at a corrector that updates this patch before it evaluates the sampled one, the
            // assignment's boundary value (captureMapped2Assigned)
            std::vector<vector> v(n);
            const bool assigned = !atAssembly && !e.cellSampling && e.nbrLater && !storedAsCells;
            if (assigned && (!mapped2Assigned_ || e.assigned.size() != n))
            {
                throw std::runtime_error("brae: the mapped U patch '" + e.name + "' reached its corrector update before the "
                                         "corrector's assignment was taken");
            }
            for (std::size_t i = 0; i < n; ++i)
            {
                v[i] = assigned ? e.assigned[i] : vector{hc[0][i], hc[1][i], hc[2][i]};
            }
            if (e.setAverage)
            {
                // mappedPatchFieldBase.C:788-802 (mapped::setAverage)
                mapped::setAverage(v, e.magSf, e.average, false);
            }
            putURefValues(dbU_, e.offset, v, "mapped U values");
            if ((e.kind == Mapped2U::InternalValue || e.kind == Mapped2U::Pushed) && !unwritten)
            {
                // rhoSimpleStep's first assembly still has validate()'s boundary nut to make, from the cells as read
                // (cellsAsRead_): keep them before the write
                if (atAssembly && !validateCellsLive && holdRhoNutBnd() && !rhoNutBndHeldValid_)
                {
                    CellsAsRead r;
                    r.cells.copyFrom(e.writeCells.host());
                    for (int k = 0; k < 3; ++k)
                    {
                        deviceGatherCells(Uk_[k], e.writeCells, r.values[k]);
                    }
                    cellsAsRead_.push_back(std::move(r));
                }
                // UIndirectList<Type>(intFld, faceCells) = nbrIntFld (InternalValue) or *this (Pushed)
                const std::vector<label> wf = e.writeFaces.host();
                for (int k = 0; k < 3; ++k)
                {
                    std::vector<scalar> w(wf.size());
                    for (std::size_t j = 0; j < wf.size(); ++j)
                    {
                        const std::size_t i = static_cast<std::size_t>(wf[j]);
                        w[j] = e.kind == Mapped2U::InternalValue ? hc[k][i]
                                                                  : (k == 0 ? v[i].x : (k == 1 ? v[i].y : v[i].z));
                    }
                    DeviceBuffer<scalar> wd;
                    wd.copyFrom(w);
                    deviceScatterCells(wd, e.writeCells, Uk_[k]);
                    // ...and U.oldTime(), where this step creates it after the write: the copy of U as it now stands,
                    // its cells and this patch's values (EulerDdtScheme.C:388 reads vf.oldTime() after the fvMatrix
                    // constructor's updateCoeffs, fvMatrix.C:396; oldTime() with no old level copies the field,
                    // GeometricField.C:904-919). From the second step on the constructor's boundaryFieldRef() stores
                    // the old level before the write (GeometricField.C:945-980), as advanceTime takes it.
                    if (atAssembly && UOldCreationPending_ && !oldBeforeWrite
                        && Uold_[k].size() == Uk_[k].size())
                    {
                        deviceScatterCells(wd, e.writeCells, Uold_[k]);
                        if (UbOld_[k].size() == static_cast<std::size_t>(dbU_.comp[k].n))
                        {
                            std::vector<scalar> pv(n);
                            for (std::size_t i = 0; i < n; ++i)
                            {
                                pv[i] = k == 0 ? v[i].x : (k == 1 ? v[i].y : v[i].z);
                            }
                            cudaCheck(cudaMemcpy(UbOld_[k].data() + e.offset, pv.data(), n*sizeof(scalar),
                                                 cudaMemcpyHostToDevice),
                                      "mapped internal-value old-time patch values");
                        }
                    }
                }
            }
            if (e.kind == Mapped2U::VelocityFlux && !phiUnset)
            {
                // phi.boundaryFieldRef()[patch().index()] == newPhiValues: the solver's own flux, a mass flux where it is
                // compressible, as phi names it there
                if (phiHost.empty())
                {
                    phiHost = phiBnd_.host();
                }
                for (std::size_t i = 0; i < n; ++i)
                {
                    phiHost[static_cast<std::size_t>(e.offset) + i] = phiHost[static_cast<std::size_t>(e.nbrFaces[i])];
                }
                phiChanged = true;
            }
        }
        if (phiChanged)
        {
            phiBnd_.copyFrom(phiHost);
        }
        if (!atAssembly)
        {
            mapped2Assigned_ = false;
            mapped2OldSet_ = false;
        }
    }

    // a corrector reads the assignment's boundary value on a sampled patch when a kind that reads the sampled VALUES updates
    // before it
    bool DeviceSimpleSolver::mapped2ReadsAssigned() const
    {
        for (const Mapped2U& e : mapped2U_)
        {
            if (e.kind != Mapped2U::Mixed && !e.cellSampling && e.nbrLater)
            {
                return true;
            }
        }
        return false;
    }

    // simpleFoam's and pimpleFoam's SIMPLEC line `HbyA -= (rAU - rAtU())*fvc::grad(p)` on the sampled faces: HbyA's boundary
    // there is the cells' (constrainHbyA leaves an assignable patch alone, and rAU*UEqn.H() extrapolates), but grad(p)'s
    // is gaussGrad::correctBoundaryConditions's, g_c + n*(snGrad(p) - n & g_c) (gaussGrad.C:157-167), snGrad(p) =
    // deltaCoeffs*(p_b - p_c) for every non-coupled basic type. Taken where the solver applies the line: the part off the
    // cells' value, (rAtU - rAU)_c*(snGrad(p) - n & g_c), along n
    void DeviceSimpleSolver::captureMapped2OldTerm(
        const DeviceBuffer<scalar>& drAtU,
        DeviceBuffer<scalar>* const g[3])
    {
        if (!mapped2ReadsAssigned())
        {
            return;
        }
        DeviceBuffer<scalar> pb;
        deviceBCValue(dbP_, dp_, pb);
        const std::vector<scalar> pbh = pb.host();
        for (Mapped2U& e : mapped2U_)
        {
            if (e.kind == Mapped2U::Mixed || e.cellSampling || !e.nbrLater)
            {
                continue;
            }
            const std::size_t n = static_cast<std::size_t>(e.count);
            DeviceBuffer<scalar> s;
            deviceGatherCells(drAtU, e.nbrCells, s);
            const std::vector<scalar> d = s.host();
            deviceGatherCells(dp_, e.nbrCells, s);
            const std::vector<scalar> pc = s.host();
            std::vector<scalar> gc[3];
            for (int k = 0; k < 3; ++k)
            {
                deviceGatherCells(*g[k], e.nbrCells, s);
                gc[k] = s.host();
            }
            e.oldTerm.assign(n, scalar(0));
            for (std::size_t i = 0; i < n; ++i)
            {
                const vector& nf = e.nbrNf[i];
                const scalar sn = e.nbrDelta[i]*(pbh[static_cast<std::size_t>(e.nbrFaces[i])] - pc[i]);
                const scalar ng = nf.x*gc[0][i] + nf.y*gc[1][i] + nf.z*gc[2][i];
                e.oldTerm[i] = d[i]*(sn - ng);
            }
        }
        mapped2OldSet_ = true;
    }

    // `U = HbyA - rAtU*fvc::grad(p)` (simpleFoam pEqn.H, pimpleFoam pEqn.H, rhoSimpleFoam pEqn.H/pcEqn.H) assigns the boundary
    // too (GeometricField::operator=), and on a zeroGradient patch fvPatchField::operator= takes the value: HbyA_b -
    // rAtU_c*grad(p)_b, which is the corrected cell's value plus n*((rAtU - rAU)_c*(snGrad(p_old) - n & g_old) -
    // rAtU_c*(snGrad(p) - n & g)). Taken right after the solver's assignment, from the p it relaxed and its boundary
    void DeviceSimpleSolver::captureMapped2Assigned(
        const DeviceBuffer<scalar>& rAtU,
        DeviceBuffer<scalar>* const g[3],
        const DeviceBuffer<scalar>& pb)
    {
        if (!mapped2ReadsAssigned())
        {
            return;
        }
        const std::vector<scalar> pbh = pb.host();
        for (Mapped2U& e : mapped2U_)
        {
            if (e.kind == Mapped2U::Mixed || e.cellSampling || !e.nbrLater)
            {
                continue;
            }
            const std::size_t n = static_cast<std::size_t>(e.count);
            DeviceBuffer<scalar> s;
            deviceGatherCells(rAtU, e.nbrCells, s);
            const std::vector<scalar> r = s.host();
            deviceGatherCells(dp_, e.nbrCells, s);
            const std::vector<scalar> pc = s.host();
            std::vector<scalar> gc[3];
            std::vector<scalar> uc[3];
            for (int k = 0; k < 3; ++k)
            {
                deviceGatherCells(*g[k], e.nbrCells, s);
                gc[k] = s.host();
                deviceGatherCells(Uk_[k], e.nbrCells, s);
                uc[k] = s.host();
            }
            const bool old = ctl_.consistent && mapped2OldSet_ && e.oldTerm.size() == n;
            if (ctl_.consistent && !old)
            {
                throw std::runtime_error("brae: the mapped U patch '" + e.name + "': the SIMPLEC part of the corrector's "
                                         "assignment was not taken");
            }
            e.assigned.assign(n, vector{0, 0, 0});
            for (std::size_t i = 0; i < n; ++i)
            {
                const vector& nf = e.nbrNf[i];
                const scalar sn = e.nbrDelta[i]*(pbh[static_cast<std::size_t>(e.nbrFaces[i])] - pc[i]);
                const scalar ng = nf.x*gc[0][i] + nf.y*gc[1][i] + nf.z*gc[2][i];
                const scalar t = (old ? e.oldTerm[i] : scalar(0)) - r[i]*(sn - ng);
                e.assigned[i] = vector{uc[0][i] + nf.x*t, uc[1][i] + nf.y*t, uc[2][i] + nf.z*t};
            }
        }
        mapped2Assigned_ = true;
    }

    // mappedPatchBase's NEARESTPATCHFACE: mapped_patch_sampling.cuh's, shared with rhoCentralFoam's CUDA arm
    std::vector<label> DeviceSimpleSolver::nearestPatchFaces(
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const FvPatch& p,
        const PatchInfo& info,
        const std::vector<FvPatch>& patches)
    {
        return mapped::nearestPatchFaces(m, g, p, info, patches);
    }

    void DeviceSimpleSolver::setAdvectiveDdtScheme(const std::string& entry)
    {
        // advectiveFvPatchField.C:180-183 makes a word of the entry: its first token
        std::istringstream in(entry);
        std::string word;
        in >> word;
        if (word == "Euler" || word == "CrankNicolson")
        {
            advScheme_ = 0;
        }
        else if (word == "backward")
        {
            advScheme_ = 1;
        }
        else
        {
            throw std::runtime_error(
                "brae: an advective U patch under the ddt scheme `" + entry + "` (the fvSchemes entry U's name looks up). "
                "OpenFOAM's advectiveFvPatchField forms Euler, CrankNicolson, backward and localEuler, and stops on any "
                "other (advectiveFvPatchField.C:259, :309); brae ports the first three and refuses the rest.");
        }
    }

    // pressurePermeableAlphaInletOutletVelocity (alpha `none`): its updateCoeffs on the boundary flux as it stands, at the
    // momentum assembly and at the U.correctBoundaryConditions() after the pressure correction. refValue (phi/magSf)*n,
    // or phi/(rho_b*magSf)*n under rhoSimpleFoam, whose phi is a mass flux and whose rho_b is the registered rho's
    // (lookupPatchField(rhoName_), .C:142-147: rhoBndP_), and valueFraction neg(phi) (.C:127-176). brae built the patch
    // at its constructor's state (valueFraction 1, refValue 0, .C:86-90) and never updated it: a no-slip wall where
    // OpenFOAM lets the flux in. MEASURED on the bc_rows permeable rows at step 20: simpleFoam 3.3e-09, pimpleFoam 9.2e-12,
    // rhoSimpleFoam 8.9e-11 from OpenFOAM; under this control 7.1e+04, 6.3 and 0.94 (Arrhenius 6710996). CONTROL
    // BRAE_CONTROL_PERMEABLE_U_FROZEN=1: the constructor's state, as before.
    void DeviceSimpleSolver::updatePermeableU()
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_PERMEABLE_U_FROZEN") != nullptr;
        if (!hasPermeableU_ || frozen)
        {
            return;
        }
        const DeviceBuffer<scalar>* rhoB = nullptr;
        if (compressible_)
        {
            if (rhoBndP_.size() != static_cast<std::size_t>(dbU_.comp[0].n))
            {
                throw std::runtime_error("brae: permeableAlphaPressureInletOutletVelocity under a mass flux reached its update "
                                         "before the registered rho's patch values were set");
            }
            rhoB = &rhoBndP_;
        }
        deviceUpdatePermeableAlphaPiov(dbU_, permMaskU_, permNx_, permNy_, permNz_, phiBnd_, rhoB);
        // pressureInletOutletParSlipVelocity reads U's cells as they stand at its updateCoeffs (.C:130-131), and this is
        // called at those instants. CONTROL BRAE_CONTROL_PARSLIP_NO_TANGENTIAL=1: the cells left out, so the refValue is
        // the flux's normal velocity alone (the permeable wall's form)
        if (hasParSlipU_)
        {
            static const bool noTangential = std::getenv("BRAE_CONTROL_PARSLIP_NO_TANGENTIAL") != nullptr;
            DeviceBuffer<scalar> cells[3];
            if (!noTangential)
            {
                for (int k = 0; k < 3; ++k)
                {
                    deviceGatherPatchInternal(dbU_.comp[k], Uk_[k], cells[k]);
                }
            }
            deviceUpdateParSlipPiov(dbU_,
                                    permMaskU_,
                                    permNx_,
                                    permNy_,
                                    permNz_,
                                    phiBnd_,
                                    rhoB,
                                    noTangential ? nullptr : cells);
        }
    }

    // The pressure-driven velocity inlets (PressureFluxVelocityPatchField): their updateCoeffs on the boundary flux as it
    // stands -- refValue n*phi/magSf, inletDir*phi/((n & inletDir)*magSf), divided by rho_b under a mass flux, and
    // valueFraction 1 or neg(phi) by kind; pressureInletUniformVelocity's mean over its patch -- at the points
    // updatePermeableU runs. CONTROL BRAE_CONTROL_PRESSURE_FLUX_U_FROZEN=1: the dictionary's state for the whole run.
    void DeviceSimpleSolver::updatePressureFluxU()
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_PRESSURE_FLUX_U_FROZEN") != nullptr;
        if (!hasPressureFluxU_ || frozen)
        {
            return;
        }
        const DeviceBuffer<scalar>* rhoB = nullptr;
        if (compressible_)
        {
            if (rhoBndP_.size() != static_cast<std::size_t>(dbU_.comp[0].n))
            {
                throw std::runtime_error("brae: a pressure-driven velocity inlet under a mass flux reached its update "
                                         "before the registered rho's patch values were set");
            }
            rhoB = &rhoBndP_;
        }
        deviceUpdatePressureFluxVelocity(dbU_, pfKindU_, pfN_, pfDir_, phiBnd_, rhoB, pfUniformStart_, pfUniformCount_);
        // The three fixedValue kinds end their updateCoeffs in operator== (pressureInletVelocityFvPatchVectorField.C:119,
        // pressureInletUniformVelocityFvPatchVectorField.C:103, pressureDirectedInletVelocityFvPatchVectorField.C:151): the
        // STORED value moves with it, and the momentum assembly's fvc::grad(U) reads the stored values on the mixed-mask
        // faces (UbStored_, deviceStoredFreestreamValues), these among them. The inlet-outlet pair are mixed: their stored
        // value waits for the evaluate. MEASURED on the bc_rows simpleFoam channel, pressureDirectedInletVelocity with
        // inletDirection (1 0.2 0) and value (10 0 0), whose first update forms (10 2 0): U 5.6e-02 (relative) from
        // OpenFOAM after one iteration and the row's gate 1.9e-02 at iteration 20 (Arrhenius 6715582, 6715943); with the
        // file's value (10 2 0), 1.7e-13 after one (6715977); with the stored value moved here, the gate 4.2e-12
        // (6716067). CONTROL BRAE_CONTROL_PRESSURE_FLUX_U_STORED_AS_READ=1: the stored value left until the corrector's
        // evaluate
        static const bool storedAsRead = std::getenv("BRAE_CONTROL_PRESSURE_FLUX_U_STORED_AS_READ") != nullptr;
        if (freestreamStored() && !storedAsRead)
        {
            deviceStoreRefValues(dbU_, pfFixedU_, UbStored_);
        }
    }

    // swirlFlowRateInletVelocity's updateCoeffs where phi is a mass flux: tangentialVelocity + n*avgU/rho_b, rho_b the
    // registered rho's patch values (rhoBndP_, what lookupPatchField returns) at every call
    // (swirlFlowRateInletVelocityFvPatchVectorField.C:178-184). A volumetric flux needs nothing here: the condition's value
    // is constant in time and formed at its first update (.C:176). CONTROL BRAE_CONTROL_SWIRL_FLOW_RATE_VOLUMETRIC=1: the
    // volumetric form under a mass flux too
    void DeviceSimpleSolver::updateSwirlFlowRateMassU()
    {
        static const bool volumetric = std::getenv("BRAE_CONTROL_SWIRL_FLOW_RATE_VOLUMETRIC") != nullptr;
        if (!hasSwirlFlowRateU_ || !compressible_ || volumetric)
        {
            return;
        }
        if (rhoBndP_.size() != static_cast<std::size_t>(dbU_.comp[0].n))
        {
            throw std::runtime_error("brae: swirlFlowRateInletVelocity under a mass flux reached its update before the "
                                     "registered rho's patch values were set");
        }
        deviceSetRefValuesOverRho(dbU_, swMask_, swTang_, swNormal_, rhoBndP_);
    }

    // The flow-rate outlets and flowRateInletVelocity's extrapolated profile (ScaledProfileVelocityPatchField): their
    // updateCoeffs on the cells as they stand, a mass rate weighted by the registered rho's patch values (rhoBndP_, the
    // field lookupPatchField returns) or, on a solver that registers none, by the condition's rhoOutlet|rhoInlet; the
    // matched outlets after the others, off their inlet patch's value. CONTROL BRAE_CONTROL_SCALED_PROFILE_U_FROZEN=1:
    // the file's value for the whole run.
    void DeviceSimpleSolver::updateScaledProfileU()
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_SCALED_PROFILE_U_FROZEN") != nullptr;
        if (!hasScaledProfileU_ || frozen)
        {
            return;
        }
        const bool registered = compressible_;
        if (registered && rhoBndP_.size() != static_cast<std::size_t>(dbU_.comp[0].n))
        {
            throw std::runtime_error("brae: a flow-rate velocity patch under a mass rate reached its update before the "
                                     "registered rho's patch values were set");
        }
        for (std::size_t k = 0; k < spName_.size(); ++k)
        {
            if (!spMass_[k] || registered)
            {
                continue;
            }
            // flowRateOutletVelocityFvPatchVectorField.C:209-215 and flowRateInletVelocity...C:225-231: no registered rho
            // and no positive constant; matchedFlowRateOutletVelocity...C:228-231: no registered rho at all
            if (spMatched_[k] || spRhoFallback_[k] < 0)
            {
                throw std::runtime_error("brae: the flow-rate velocity patch '" + spName_[k] + "' gives a mass rate and "
                                         "this solver registers no density field" + std::string(spMatched_[k] ? "" :
                                         ", nor does the patch give a positive rhoOutlet|rhoInlet")
                                         + "; OpenFOAM stops there.");
            }
        }
        // a patch naming `rho thermo:rho` weights its sums by that field's patch values (flowRateOutletVelocityFvPatch
        // VectorField.C:199-205), the others by rho's: one buffer on the boundary layout, rho's with those runs replaced
        const DeviceBuffer<scalar>* rhoB = registered ? &rhoBndP_ : nullptr;
        if (!spThermoRho_.empty())
        {
            const std::vector<scalar> tr = thermoRhoBoundary(spName_.front()).host();
            std::vector<scalar> rho = rhoBndP_.host();
            for (const auto& run : spThermoRho_)
            {
                for (label j = 0; j < run.second; ++j)
                {
                    const std::size_t f = static_cast<std::size_t>(run.first + j);
                    rho[f] = tr[f];
                }
            }
            spRho_.copyFrom(rho);
            rhoB = &spRho_;
        }
        deviceUpdateScaledProfileVelocity(dbU_, spStart_, spCount_, spSign_, spRate_, spMassD_, spRhoFallbackD_,
                                          spInStart_, spInCount_, spN_, Uk_[0], Uk_[1], Uk_[2],
                                          rhoB);
        // each is a fixedValue whose updateCoeffs ends in operator== (flowRateOutletVelocityFvPatchVectorField.C:181,
        // matchedFlowRateOutletVelocity...C:184, flowRateInletVelocity...C:191): the stored value the assembly's
        // fvc::grad(U) reads moves with it, as updatePressureFluxU's fixedValue kinds' does.
        // CONTROL BRAE_CONTROL_SCALED_PROFILE_U_STORED_AS_READ=1: the stored value left until the corrector's evaluate
        static const bool storedAsRead = std::getenv("BRAE_CONTROL_SCALED_PROFILE_U_STORED_AS_READ") != nullptr;
        if (freestreamStored() && !storedAsRead)
        {
            deviceStoreRefValues(dbU_, spFaceU_, UbStored_);
        }
    }

    // fixedMean and fixedMeanOutletInlet on U and p, copiedFixedValue on k, directionMixed on U: what the patch fields the
    // factory built for them carry, on the uncoupled boundary layout. p's two take updateFixedMean's entries (the pressure
    // assembly's update and p.relax()'s blend), and replace a driver's earlier setFixedMean with the same patches.
    void DeviceSimpleSolver::setGenericUpdates(
        const std::vector<FvPatch>& fvp,
        const GeometricField<vector>& U,
        const GeometricField<scalar>& p,
        const GeometricField<scalar>* k)
    {
        // a meanValue the factory did not hold (a Function1 other than a constant, or none): refused here, with the field,
        // in collectFixedMean's words (fan_pressure.cuh)
        const auto refuseUnheld = [&](
            const std::string& unheld,
            const std::string& type,
            const std::string& field,
            std::size_t pi)
        {
            if (unheld.empty())
            {
                return;
            }
            throw std::runtime_error(
                "brae: " + type + " on patch " + fvp[pi].name + " of " + field + " -- its `meanValue` is "
                + (unheld == "missing" ? std::string("missing") : "not a constant (`" + unheld + "`)")
                + ". brae holds a constant mean only (a value, `constant <value>` or `uniform <value>`); a time-varying "
                  "Function1 is not supported.");
        };
        std::vector<FixedMean> pMeans;
        std::vector<label> fixedFaces;
        std::vector<label> copiedFaces;
        std::vector<label> dmixFaces;
        label offset = 0;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type))
            {
                continue;
            }
            const label n = fvp[pi].size;
            const fvPatchField<vector>* u = U.boundary[pi].get();
            const auto* uMean = dynamic_cast<const FixedMeanPatchField<vector>*>(u);
            const auto* uMeanOi = dynamic_cast<const FixedMeanOutletInletPatchField<vector>*>(u);
            if (uMean || uMeanOi)
            {
                refuseUnheld(
                    uMean ? uMean->meanUnheld() : uMeanOi->meanUnheld(),
                    uMean ? "fixedMean" : "fixedMeanOutletInlet",
                    "U",
                    pi);
                FixedMeanU e;
                e.start = offset;
                e.count = n;
                e.meanValue = uMean ? uMean->meanValue() : uMeanOi->meanValue();
                fixedMeanU_.push_back(e);
            }
            fixedFaces.insert(fixedFaces.end(), static_cast<std::size_t>(n), uMean ? 1 : 0);
            hasFixedMeanFixedU_ = hasFixedMeanFixedU_ || (uMean && n > 0);
            const bool dmix = dynamic_cast<const DirectionMixedPatchField*>(u) != nullptr;
            dmixFaces.insert(dmixFaces.end(), static_cast<std::size_t>(n), dmix ? 1 : 0);
            hasDirectionMixedU_ = hasDirectionMixedU_ || (dmix && n > 0);
            const fvPatchField<scalar>* pp = p.boundary[pi].get();
            const auto* pMean = dynamic_cast<const FixedMeanPatchField<scalar>*>(pp);
            const auto* pMeanOi = dynamic_cast<const FixedMeanOutletInletPatchField<scalar>*>(pp);
            if (pMean || pMeanOi)
            {
                refuseUnheld(
                    pMean ? pMean->meanUnheld() : pMeanOi->meanUnheld(),
                    pMean ? "fixedMean" : "fixedMeanOutletInlet",
                    "p",
                    pi);
                FixedMean e;
                e.start = offset;
                e.count = n;
                e.meanValue = pMean ? pMean->meanValue() : pMeanOi->meanValue();
                pMeans.push_back(e);
            }
            const auto* kCopied = k ? dynamic_cast<const CopiedFixedValuePatchField*>(k->boundary[pi].get()) : nullptr;
            if (kCopied)
            {
                // the copy is made from nut's patch values as correctNut left them (nutBndAll_); no other source field
                // has its patch values at k's updateCoeffs here
                if (kCopied->sourceFieldName() != "nut" || !ctl_.turbulent || ctl_.les || ctl_.sa)
                {
                    throw std::runtime_error(
                        "brae: k patch '" + fvp[pi].name + "' is copiedFixedValue from `" + kCopied->sourceFieldName()
                        + "`; this solver copies nut's patch values into a k-epsilon or k-omega model's k only.");
                }
                hasCopiedK_ = hasCopiedK_ || n > 0;
            }
            copiedFaces.insert(copiedFaces.end(), static_cast<std::size_t>(n), kCopied ? 1 : 0);
            offset += n;
        }
        // CONTROL BRAE_CONTROL_FIXED_MEAN_P_FROZEN=1: p's fixedMean and fixedMeanOutletInlet left at the file's value
        static const bool pFrozen = std::getenv("BRAE_CONTROL_FIXED_MEAN_P_FROZEN") != nullptr;
        if (!pMeans.empty())
        {
            fixedMean_ = pFrozen ? std::vector<FixedMean>() : pMeans;
        }
        if (hasFixedMeanFixedU_)
        {
            fmFixedFaceU_.copyFrom(fixedFaces);
        }
        if (hasCopiedK_)
        {
            copiedFaceK_.copyFrom(copiedFaces);
        }
        if (hasDirectionMixedU_)
        {
            dmixFaceU_.copyFrom(dmixFaces);
        }
        // fixedShearStress and fluxCorrectedVelocity on U
        std::vector<label> fssFaces;
        std::vector<label> fcFaces;
        std::vector<scalar> fcStart[3];
        bool anyFss = false;
        offset = 0;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type))
            {
                continue;
            }
            const label n = fvp[pi].size;
            const auto* fss = dynamic_cast<const FixedShearStressPatchField*>(U.boundary[pi].get());
            if (fss && n > 0)
            {
                FixedShearStressU e;
                e.name = fvp[pi].name;
                e.start = offset;
                e.count = n;
                e.tau0 = fss->tau0();
                fixedShearU_.push_back(e);
                anyFss = true;
            }
            const auto* fc = dynamic_cast<const FluxCorrectedVelocityPatchField*>(U.boundary[pi].get());
            hasFluxCorrectedU_ = hasFluxCorrectedU_ || (fc && n > 0);
            const std::vector<vector>& v = U.boundary[pi]->value();
            for (label i = 0; i < n; ++i)
            {
                fssDeltaCoeffs_.push_back(fvp[pi].deltaCoeffs[i]);
                fssFaces.push_back(fss ? 1 : 0);
                fcFaces.push_back(fc ? 1 : 0);
                // the zeroGradient constructor's value, the cells' (fluxCorrectedVelocityFvPatchVectorField.C:68-78)
                const vector u = (fc && static_cast<std::size_t>(i) < v.size()) ? v[static_cast<std::size_t>(i)]
                                                                                 : vector{0, 0, 0};
                fcStart[0].push_back(u.x);
                fcStart[1].push_back(u.y);
                fcStart[2].push_back(u.z);
            }
            offset += n;
        }
        if (!anyFss)
        {
            fssDeltaCoeffs_.clear();
        }
        if (anyFss)
        {
            fssFaceU_.copyFrom(fssFaces);
            // nuEff(patchi) is the model's: Maxwell's nu0 = nu + nuM is not what the patch reads, and no gate holds it
            if (ctl_.maxwell)
            {
                throw std::runtime_error("brae: a fixedShearStress U patch under the Maxwell model: its nuEff on the patch "
                                         "is not formed here. Refusing rather than use another viscosity.");
            }
        }
        if (hasFluxCorrectedU_)
        {
            // ZDES's shielding forms grad(|curl U|) on the boundary from (U_b - U_c)*deltaCoeffs (device_spalart.cu), which
            // on this class's faces is not its zero snGrad; the calculated-nut kernels are handed the values that give it
            // (fluxCorrectedSnGradValuesU), this one is not
            if (ctl_.sa && ctl_.saCoeffs.zdes)
            {
                throw std::runtime_error("brae: a fluxCorrectedVelocity U patch under SpalartAllmaras ZDES: the shielding's "
                                         "boundary curl would read the stored value's normal component as a gradient. "
                                         "Refusing rather than use another snGrad.");
            }
            fcMaskU_.copyFrom(fcFaces);
            // the stored value is returned by every evaluation of U's boundary while ioFresh is set
            // (device_boundary_assembly.cu, bcValueKernel); no other update clears ioFresh on these faces
            for (int k = 0; k < 3; ++k)
            {
                DeviceBoundary& db = dbU_.comp[k];
                const std::size_t nb = static_cast<std::size_t>(db.n);
                if (fcFaces.size() != nb || db.ioStored.size() != nb || db.ioFresh.size() != nb)
                {
                    throw std::runtime_error("brae: a fluxCorrectedVelocity U patch does not span U's device boundary");
                }
                std::vector<scalar> st = db.ioStored.host();
                std::vector<label> fr = db.ioFresh.host();
                for (std::size_t i = 0; i < nb; ++i)
                {
                    if (fcFaces[i])
                    {
                        if (fr[i])
                        {
                            throw std::runtime_error("brae: a fluxCorrectedVelocity U face already holds a stored value");
                        }
                        st[i] = fcStart[k][i];
                        fr[i] = 1;
                    }
                }
                db.ioStored.copyFrom(st);
                db.ioFresh.copyFrom(fr);
            }
        }
    }

    void DeviceSimpleSolver::fluxCorrectedSnGradValuesU(DeviceBuffer<scalar>* ub)
    {
        for (int k = 0; k < 3; ++k)
        {
            deviceBCValue(dbU_.comp[k], Uk_[k], ub[k]);
            DeviceBuffer<scalar> c;
            deviceGatherPatchInternal(dbU_.comp[k], Uk_[k], c);
            const int n = static_cast<int>(ub[k].size());
            takeMaskedK<<<nBlocks(n), TPB>>>(
                n,
                fcMaskU_.data(),
                c.data(),
                ub[k].data());
            cudaCheck(cudaGetLastError(), "fluxCorrectedVelocity snGrad values");
        }
    }

    // fixedMean's and fixedMeanOutletInlet's updateCoeffs on U (fixedMeanFvPatchField.C:98-127,
    // fixedMeanOutletInletFvPatchField.C:107-136): the cells' values held to the patch's area-weighted mean, into refValue,
    // which is the value on a fixedMean face and on an outletInlet face the switch fixes. The patch-wide sums are made on
    // the host over the small boundary gather. CONTROL BRAE_CONTROL_FIXED_MEAN_U_FROZEN=1: the file's value for the run.
    void DeviceSimpleSolver::updateFixedMeanU()
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_FIXED_MEAN_U_FROZEN") != nullptr;
        if (fixedMeanU_.empty() || frozen)
        {
            return;
        }
        std::vector<scalar> c[3];
        std::vector<scalar> rv[3];
        for (int k = 0; k < 3; ++k)
        {
            DeviceBuffer<scalar> pin;
            deviceGatherPatchInternal(dbU_.comp[k], Uk_[k], pin);
            c[k] = pin.host();
            rv[k] = dbU_.comp[k].refValue.host();
        }
        const std::vector<scalar> aSf = dbU_.comp[0].magSf.host();
        for (const FixedMeanU& e : fixedMeanU_)
        {
            if (e.start < 0 || e.start + e.count > static_cast<label>(aSf.size()))
            {
                throw std::runtime_error("brae: a fixedMean U patch lies outside U's boundary faces");
            }
            std::vector<vector> pif(static_cast<std::size_t>(e.count));
            std::vector<vector> out(static_cast<std::size_t>(e.count));
            for (label j = 0; j < e.count; ++j)
            {
                const std::size_t q = static_cast<std::size_t>(e.start + j);
                pif[static_cast<std::size_t>(j)] = vector{c[0][q], c[1][q], c[2][q]};
            }
            fixedMeanValues(e.meanValue, aSf.data() + e.start, pif.data(), e.count, out.data());
            for (label j = 0; j < e.count; ++j)
            {
                const std::size_t q = static_cast<std::size_t>(e.start + j);
                rv[0][q] = out[static_cast<std::size_t>(j)].x;
                rv[1][q] = out[static_cast<std::size_t>(j)].y;
                rv[2][q] = out[static_cast<std::size_t>(j)].z;
            }
        }
        for (int k = 0; k < 3; ++k)
        {
            dbU_.comp[k].refValue.copyFrom(rv[k]);
        }
        // fixedMean ends in fixedValue's operator== (.C:124-126): the stored value the assembly's fvc::grad(U) reads moves
        // with it, as updateScaledProfileU's does. outletInlet's update moves refValue and the switch only.
        if (freestreamStored() && hasFixedMeanFixedU_)
        {
            deviceStoreRefValues(dbU_, fmFixedFaceU_, UbStored_);
        }
    }

    // copiedFixedValue's updateCoeffs on k, operator==(lookupPatchField(sourceFieldName))
    // (copiedFixedValueFvPatchScalarField.C:95-108), in kEqn's constructor: nut's patch values as the last correctNut left
    // them, or validate()'s on the first correction. CONTROL BRAE_CONTROL_COPIED_FIXED_VALUE_FROZEN=1: the file's value.
    void DeviceSimpleSolver::updateCopiedK()
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_COPIED_FIXED_VALUE_FROZEN") != nullptr;
        if (!hasCopiedK_ || frozen)
        {
            return;
        }
        const int n = dbK_.n;
        if (nutBndAll_.size() != static_cast<std::size_t>(n) || copiedFaceK_.size() != static_cast<std::size_t>(n))
        {
            throw std::runtime_error("brae: a copiedFixedValue k patch reached its copy before nut's patch values were "
                                     "made on k's boundary faces");
        }
        takeMaskedK<<<nBlocks(n), TPB>>>(
            n,
            copiedFaceK_.data(),
            nutBndAll_.data(),
            dbK_.refValue.data());
        cudaCheck(cudaGetLastError(), "copiedFixedValue k");
    }

    // nuEff(patchi) of the momentum transport model, on every face of U's boundary: nut(patchi) + nu(patchi)
    // (RASModel.H:250, LESModel.H, laminarModel.C:228 with nut 0), nu(patchi) = transport_.mu(patchi)/rho_.boundaryField()
    // under a compressible model (CompressibleTurbulenceModel.H:127-131), rho_ the solver's registered rho. nut's patch values
    // are the last correctNut's (nutBndAll_), mu's the last thermo correct's (muBnd_).
    std::vector<scalar> DeviceSimpleSolver::patchNuEffNow()
    {
        const std::size_t nb = static_cast<std::size_t>(dbU_.comp[0].n);
        std::vector<scalar> nut(nb, scalar(0));
        if (nutBndAll_.size() == nb)
        {
            nut = nutBndAll_.host();
        }
        else if (ctl_.turbulent)
        {
            throw std::runtime_error("brae: nuEff on U's patches was asked for before nut's patch values were made");
        }
        std::vector<scalar> nuEff(nb);
        if (compressible_)
        {
            const DeviceBuffer<scalar>& rhoB = turbulenceRhoBnd();
            if (muBnd_.size() != nb || rhoB.size() != nb)
            {
                throw std::runtime_error("brae: nuEff on U's patches was asked for before mu's and rho's patch values were made");
            }
            const std::vector<scalar> mu = muBnd_.host();
            const std::vector<scalar> rho = rhoB.host();
            for (std::size_t i = 0; i < nb; ++i)
            {
                nuEff[i] = nut[i] + mu[i]/rho[i];
            }
        }
        else
        {
            if (nuBndConst_.size() != nb)
            {
                throw std::runtime_error("brae: nuEff on U's patches was asked for before nu's patch values were made");
            }
            const std::vector<scalar> nu = nuBndConst_.host();
            for (std::size_t i = 0; i < nb; ++i)
            {
                nuEff[i] = nut[i] + nu[i];
            }
        }
        return nuEff;
    }

    // fixedShearStress's updateCoeffs on U (fixedShearStressFvPatchVectorField.C:99-126): nuEff on the patch, the cells as
    // they stand, ry the patch's deltaCoeffs, and
    //     U_b = tauHat*(tauHat & (tau0*(1/(ry*nuEff)) + U_c)),   tauHat = tau0/(mag(tau0) + ROOTVSMALL)
    // set with operator== (fixedValue): refValue, and the stored value the assembly's fvc::grad(U) reads. Called where U's
    // updateCoeffs runs: in the momentum fvMatrix's constructor, and in every U.correctBoundaryConditions() after an
    // evaluate (each corrector's). CONTROL BRAE_CONTROL_FIXED_SHEAR_STRESS_FROZEN=1: the patch held at its first value.
    void DeviceSimpleSolver::updateFixedShearStressU()
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_FIXED_SHEAR_STRESS_FROZEN") != nullptr;
        if (fixedShearU_.empty() || frozen)
        {
            return;
        }
        std::vector<scalar> c[3];
        std::vector<scalar> rv[3];
        for (int k = 0; k < 3; ++k)
        {
            DeviceBuffer<scalar> pin;
            deviceGatherPatchInternal(dbU_.comp[k], Uk_[k], pin);
            c[k] = pin.host();
            rv[k] = dbU_.comp[k].refValue.host();
        }
        const std::vector<scalar> nuEff = patchNuEffNow();
        const scalar rootVSmall = 1.0e-150;   // ROOTVSMALL, double precision
        for (const FixedShearStressU& e : fixedShearU_)
        {
            if (e.start < 0 || e.start + e.count > static_cast<label>(nuEff.size()))
            {
                throw std::runtime_error("brae: a fixedShearStress U patch lies outside U's boundary faces");
            }
            const vector tau0 = e.tau0;
            const scalar magTau0 = std::sqrt(tau0.x*tau0.x + tau0.y*tau0.y + tau0.z*tau0.z);
            const scalar d = magTau0 + rootVSmall;
            const vector tauHat{tau0.x/d, tau0.y/d, tau0.z/d};
            for (label j = 0; j < e.count; ++j)
            {
                const std::size_t q = static_cast<std::size_t>(e.start + j);
                const scalar s = 1.0/(fssDeltaCoeffs_[q]*nuEff[q]);
                const vector t{tau0.x*s + c[0][q], tau0.y*s + c[1][q], tau0.z*s + c[2][q]};
                const scalar th = tauHat.x*t.x + tauHat.y*t.y + tauHat.z*t.z;
                rv[0][q] = tauHat.x*th;
                rv[1][q] = tauHat.y*th;
                rv[2][q] = tauHat.z*th;
            }
        }
        for (int k = 0; k < 3; ++k)
        {
            dbU_.comp[k].refValue.copyFrom(rv[k]);
        }
        if (freestreamStored())
        {
            deviceStoreRefValues(dbU_, fssFaceU_, UbStored_);
        }
    }

    namespace
    {
    // fluxCorrectedVelocity's evaluate on the faces of mask (fluxCorrectedVelocityFvPatchVectorField.C:90-121):
    // zeroGradient's value, the cells', then U_b - n*(n & U_b) + n*phi/magSf, n*phi/(rho_b*magSf) under a mass flux
    // (rhoB non-null). Written to the faces' stored values, which deviceBCValue returns while ioFresh is set.
    __global__ void fluxCorrectedUK(
        int n,
        const label* __restrict__ mask,
        const scalar* __restrict__ nx,
        const scalar* __restrict__ ny,
        const scalar* __restrict__ nz,
        const scalar* __restrict__ magSf,
        const scalar* __restrict__ phiB,
        const scalar* __restrict__ rhoB,
        const scalar* __restrict__ cx,
        const scalar* __restrict__ cy,
        const scalar* __restrict__ cz,
        bool zeroGradientOnly,
        scalar* __restrict__ sx,
        scalar* __restrict__ sy,
        scalar* __restrict__ sz)
    {
        const int i = blockIdx.x*blockDim.x + threadIdx.x;
        if (i >= n || !mask[i])
        {
            return;
        }
        if (zeroGradientOnly)
        {
            sx[i] = cx[i];
            sy[i] = cy[i];
            sz[i] = cz[i];
            return;
        }
        const scalar n0 = nx[i];
        const scalar n1 = ny[i];
        const scalar n2 = nz[i];
        const scalar un = __dadd_rn(__dadd_rn(__dmul_rn(n0, cx[i]), __dmul_rn(n1, cy[i])), __dmul_rn(n2, cz[i]));
        const scalar den = rhoB ? __dmul_rn(rhoB[i], magSf[i]) : magSf[i];
        const scalar p = phiB[i];
        sx[i] = __dadd_rn(__dsub_rn(cx[i], __dmul_rn(n0, un)), __dmul_rn(n0, p)/den);
        sy[i] = __dadd_rn(__dsub_rn(cy[i], __dmul_rn(n1, un)), __dmul_rn(n1, p)/den);
        sz[i] = __dadd_rn(__dsub_rn(cz[i], __dmul_rn(n2, un)), __dmul_rn(n2, p)/den);
    }
    }

    // fluxCorrectedVelocity's evaluate on U, from the cells and the boundary flux as they stand: called where OpenFOAM
    // evaluates U's boundary (after the momentum solve, after every corrector's velocity correction). rho_b the registered
    // rho (lookupPatchField(rhoName_), .C:113-115: rhoBndP_) under a mass flux. CONTROL
    // BRAE_CONTROL_FLUX_CORRECTED_U_ZERO_GRADIENT=1: zeroGradient's value alone, the normal component left the cells'.
    void DeviceSimpleSolver::updateFluxCorrectedU()
    {
        if (!hasFluxCorrectedU_)
        {
            return;
        }
        static const bool zeroGradientOnly = std::getenv("BRAE_CONTROL_FLUX_CORRECTED_U_ZERO_GRADIENT") != nullptr;
        const int n = dbU_.comp[0].n;
        const std::size_t un = static_cast<std::size_t>(n);
        if (phiBnd_.size() != un || dbU_.nx.size() != un)
        {
            throw std::runtime_error("brae: a fluxCorrectedVelocity U patch reached its evaluate before the boundary flux "
                                     "was made");
        }
        const scalar* rhoB = nullptr;
        if (compressible_)
        {
            if (rhoBndP_.size() != un)
            {
                throw std::runtime_error("brae: a fluxCorrectedVelocity U patch under a mass flux reached its evaluate "
                                         "before the registered rho's patch values were set");
            }
            rhoB = rhoBndP_.data();
        }
        DeviceBuffer<scalar> pin[3];
        for (int k = 0; k < 3; ++k)
        {
            deviceGatherPatchInternal(dbU_.comp[k], Uk_[k], pin[k]);
        }
        fluxCorrectedUK<<<nBlocks(n), TPB>>>(
            n,
            fcMaskU_.data(),
            dbU_.nx.data(),
            dbU_.ny.data(),
            dbU_.nz.data(),
            dbU_.comp[0].magSf.data(),
            phiBnd_.data(),
            rhoB,
            pin[0].data(),
            pin[1].data(),
            pin[2].data(),
            zeroGradientOnly,
            dbU_.comp[0].ioStored.data(),
            dbU_.comp[1].ioStored.data(),
            dbU_.comp[2].ioStored.data());
        cudaCheck(cudaGetLastError(), "fluxCorrectedVelocity U");
    }

    // pressurePIDControlInletVelocity on U: each patch's faces, geometry and zones, and the controller's state as the
    // dictionary constructor leaves it (.C:125-150): Q the flux of the value read, error and errorIntegral read, the old
    // ones zero, the time index the construction's. A zone face on a boundary is refused by name: faceZoneAverage takes it
    // from the patch values of a master face (...Templates.C:58-66), which brae does not form here.
    void DeviceSimpleSolver::setPidControlU(
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<FvPatch>& fvp,
        const GeometricField<vector>& U)
    {
        std::vector<label> faces;
        label offset = 0;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type))
            {
                continue;
            }
            const label n = fvp[pi].size;
            const auto* pid = dynamic_cast<const PressurePIDControlInletVelocityPatchField*>(U.boundary[pi].get());
            for (label i = 0; i < n; ++i)
            {
                faces.push_back(pid ? 1 : 0);
            }
            if (pid && n > 0)
            {
                const std::string who = "brae: U patch '" + fvp[pi].name + "' (pressurePIDControlInletVelocity): ";
                // under a mass flux the controller's rho is the patch's `rho` averaged by area (.C:240-247), formed in
                // updatePIDControlU; the name is checked by setCompressible, where the flux is known to be one
                PidControlU e;
                e.name = fvp[pi].name;
                e.start = offset;
                e.count = n;
                e.c = pid->controls();
                const std::vector<vector>& v = pid->value();
                scalar q = 0;
                for (label i = 0; i < n; ++i)
                {
                    const std::size_t f = static_cast<std::size_t>(fvp[pi].start + i);
                    const vector sf = g.Sf()[f];
                    e.nf.push_back(fvp[pi].nf[static_cast<std::size_t>(i)]);
                    e.Sf.push_back(sf);
                    e.magSf.push_back(g.magSf()[f]);
                    const vector& u = v[static_cast<std::size_t>(i)];
                    q += u.x*sf.x + u.y*sf.y + u.z*sf.z;
                }
                e.Q = -q;
                e.error = e.c.error;
                e.errorIntegral = e.c.errorIntegral;
                e.timeIndex = pfTimeIndex_;
                const auto zone = [&](
                    const std::vector<label>& labels,
                    const std::string& zoneName) -> std::vector<PidZoneFace>
                {
                    std::vector<PidZoneFace> out;
                    for (const label f : labels)
                    {
                        if (f < 0 || f >= m.nFaces())
                        {
                            throw std::runtime_error(who + "faceZone '" + zoneName + "' names face " + std::to_string(f) +
                                                     ", which the mesh does not have.");
                        }
                        if (f >= m.nInternalFaces())
                        {
                            throw std::runtime_error(who + "faceZone '" + zoneName + "' holds boundary face " +
                                                     std::to_string(f) + "; brae averages a zone's internal faces only.");
                        }
                        PidZoneFace z;
                        z.own = m.owner()[static_cast<std::size_t>(f)];
                        z.nei = m.neighbour()[static_cast<std::size_t>(f)];
                        z.w = g.weights()[static_cast<std::size_t>(f)];
                        z.da = g.magSf()[static_cast<std::size_t>(f)];
                        z.cf = g.Cf()[static_cast<std::size_t>(f)];
                        out.push_back(z);
                    }
                    return out;
                };
                e.up = zone(e.c.upstreamFaces, e.c.upstream);
                e.down = zone(e.c.downstreamFaces, e.c.downstream);
                pidU_.push_back(std::move(e));
            }
            offset += n;
        }
        if (!pidU_.empty())
        {
            pidFaceU_.copyFrom(faces);
        }
    }

    // pressurePIDControlInletVelocity's updateCoeffs on U (pressurePIDControlInletVelocityFvPatchVectorField.C:211-348), at
    // every update point of U, with the p cells as they stand there:
    //   a new time index first rolls Q, error and errorIntegral into their old values (.C:228-234);
    //   Q = -gSum(U_b & Sf) of the value before this update (.C:258);
    //   the zones' area and area-weighted centre and linearInterpolate(p) (...Templates.C:34-75, .C:42-63), whence L,
    //   L/A and the measured drop (.C:262-296);
    //   QTarget and QMeasured, transient or steady (.C:299-313), the errors (.C:316-318), and U_b = -nf*(QTarget + P*error
    //   + I*errorIntegral + D*errorDifferential)/A (.C:321-329).
    // CONTROL BRAE_CONTROL_PID_CONTROL_FROZEN=1: the patch held at its file value (the rows' wrong form).
    // CONTROL BRAE_CONTROL_PID_CONTROL_RHO_ONE=1: rho 1 under a mass flux, the volumetric controller's
    void DeviceSimpleSolver::updatePIDControlU()
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_PID_CONTROL_FROZEN") != nullptr;
        static const bool pidRhoOne = std::getenv("BRAE_CONTROL_PID_CONTROL_RHO_ONE") != nullptr;
        if (pidU_.empty() || frozen)
        {
            return;
        }
        std::vector<scalar> rhoPid;
        if (compressible_ && !pidRhoOne)
        {
            static const bool rhoThermoBnd = std::getenv("BRAE_CONTROL_RHO_THERMO_BOUNDARY") != nullptr;
            const bool registered = ofUpdatePoints_ && !rhoThermoBnd && rhoBndP_.size() == rhoBnd_.size();
            rhoPid = registered ? rhoBndP_.host() : rhoBnd_.host();
        }
        const std::vector<scalar> pc = dp_.host();
        std::vector<scalar> rv[3];
        for (int k = 0; k < 3; ++k)
        {
            rv[k] = dbU_.comp[k].refValue.host();
        }
        const bool steady = ddtScheme_ == DdtScheme::steadyState;
        const scalar vSmall = 1.0e-300;   // VSMALL, double precision
        for (PidControlU& e : pidU_)
        {
            if (e.timeIndex != pfTimeIndex_)
            {
                e.timeIndex = pfTimeIndex_;
                e.oldQ = e.Q;
                e.oldError = e.error;
                e.oldErrorIntegral = e.errorIntegral;
            }
            // the density: 1 on a volumetric flux; on a mass flux gSum(rhop*magSf)/gSum(magSf) of the registered rho's
            // patch values (.C:236-247) -- pEqn.H:105-109's of the iteration before at both of U's update points (UEqn's
            // matrix and pEqn.H:87), the rho totalPressure's head reads (updateTotalPressure)
            scalar rho = 1;
            if (compressible_ && !pidRhoOne)
            {
                scalar rhoA = 0;
                scalar sumA = 0;
                for (label i = 0; i < e.count; ++i)
                {
                    const std::size_t j = static_cast<std::size_t>(i);
                    const std::size_t f = static_cast<std::size_t>(e.start + i);
                    rhoA += rhoPid[f]*e.magSf[j];
                    sumA += e.magSf[j];
                }
                rho = rhoA/sumA;
            }
            scalar patchA = 0;
            scalar q = 0;
            for (label i = 0; i < e.count; ++i)
            {
                const std::size_t j = static_cast<std::size_t>(i);
                const std::size_t f = static_cast<std::size_t>(e.start + i);
                patchA += e.magSf[j];
                q += rv[0][f]*e.Sf[j].x + rv[1][f]*e.Sf[j].y + rv[2][f]*e.Sf[j].z;
            }
            e.Q = -q;
            // faceZoneAverage of the face centres and of linearInterpolate(p), lambda*(p_P - p_N) + p_N
            // (surfaceInterpolationScheme.C:270)
            const auto average = [&](
                const std::vector<PidZoneFace>& zf,
                scalar& area,
                vector& xAvg,
                scalar& pAvg)
            {
                area = 0;
                xAvg = vector{0, 0, 0};
                pAvg = 0;
                for (const PidZoneFace& z : zf)
                {
                    const scalar pf = z.w*(pc[static_cast<std::size_t>(z.own)] - pc[static_cast<std::size_t>(z.nei)])
                                    + pc[static_cast<std::size_t>(z.nei)];
                    area += z.da;
                    xAvg = vector{xAvg.x + z.da*z.cf.x, xAvg.y + z.da*z.cf.y, xAvg.z + z.da*z.cf.z};
                    pAvg += z.da*pf;
                }
                const scalar div = area + vSmall;
                xAvg = vector{xAvg.x/div, xAvg.y/div, xAvg.z/div};
                pAvg /= div;
            };
            scalar Aa = 0;
            scalar Ab = 0;
            vector xa{0, 0, 0};
            vector xb{0, 0, 0};
            scalar pa = 0;
            scalar pb = 0;
            average(e.up, Aa, xa, pa);
            average(e.down, Ab, xb, pb);
            const vector dx{xa.x - xb.x, xa.y - xb.y, xa.z - xb.z};
            const scalar L = std::sqrt(dx.x*dx.x + dx.y*dx.y + dx.z*dx.z);
            const scalar LbyALinear = L/(Aa - Ab)*std::log(Aa/Ab);
            const scalar LbyAStep = L/2*(1/Aa + 1/Ab);
            const scalar LbyA = (1 - e.c.shapeFactor)*LbyALinear + e.c.shapeFactor*LbyAStep;
            const scalar deltaP = pa - pb;
            const scalar a = (1/(Ab*Ab) - 1/(Aa*Aa))/(2*rho);
            scalar QTarget = 0;
            scalar QMeasured = 0;
            if (!steady)
            {
                const scalar b = LbyA/pfDeltaT_;
                const scalar c = -LbyA/pfDeltaT_*e.oldQ;
                QTarget = (-b + std::sqrt(b*b - 4*a*(c - e.c.deltaP)))/(2*a);
                QMeasured = (-b + std::sqrt(b*b - 4*a*(c - deltaP)))/(2*a);
            }
            else
            {
                QTarget = std::sqrt(e.c.deltaP/a);
                QMeasured = std::sqrt(deltaP/a);
            }
            e.error = QTarget - QMeasured;
            e.errorIntegral = e.oldErrorIntegral + 0.5*(e.error + e.oldError);
            const scalar errorDifferential = e.oldError - e.error;
            const scalar s = QTarget + e.c.P*e.error + e.c.I*e.errorIntegral + e.c.D*errorDifferential;
            for (label i = 0; i < e.count; ++i)
            {
                const std::size_t j = static_cast<std::size_t>(i);
                const std::size_t f = static_cast<std::size_t>(e.start + i);
                rv[0][f] = (-e.nf[j].x*s)/patchA;
                rv[1][f] = (-e.nf[j].y*s)/patchA;
                rv[2][f] = (-e.nf[j].z*s)/patchA;
            }
        }
        for (int k = 0; k < 3; ++k)
        {
            dbU_.comp[k].refValue.copyFrom(rv[k]);
        }
        if (freestreamStored())
        {
            deviceStoreRefValues(dbU_, pidFaceU_, UbStored_);
        }
    }

    void DeviceSimpleSolver::setActiveBaffles(
        const FvGeometry& g,
        const std::vector<FvPatch>& fvp,
        const GeometricField<vector>& U,
        const std::vector<CyclicInterface>& cyclics)
    {
        activeBaffles_ = activeBaffle::collect(fvp, g, U, cyclics);
        if (activeBaffles_.empty())
        {
            return;
        }
        const activeBaffle::Baffle& b0 = activeBaffles_.front();
        const std::string who = "brae: U patch '" + b0.name + "' (" + b0.type + "): ";
        // a cyclicACMI's rescale moves face areas too, from the same raw areas: the two are not composed here
        if (!g.rawArea().empty())
        {
            throw std::runtime_error(who + "this mesh also has cyclicACMI areas scaled by their overlap; brae does not carry "
                                     "both moving the mesh's areas. Refused.");
        }
        std::vector<label> cells;
        for (const activeBaffle::Baffle& b : activeBaffles_)
        {
            abSideStart_.push_back(cells.size());
            const std::vector<label> side = activeBaffle::sideCells(b, fvp);
            cells.insert(cells.end(), side.begin(), side.end());
            // the wall's first face on the uncoupled boundary layout, which DeviceMesh's boundary half and every
            // DeviceBoundary share (deviceMeshGeometryHost, deviceBoundaryGeometry)
            label off = 0;
            for (label pj = 0; pj < b.wall; ++pj)
            {
                if (!isCoupledInterfaceType(fvp[static_cast<std::size_t>(pj)].type))
                {
                    off += fvp[static_cast<std::size_t>(pj)].size;
                }
            }
            abWallBnd_.push_back(off);
            std::printf("  %s on %s: the open fraction moved at U's first assembly of each time step, and the areas of the "
                        "wall and of the pair %s/%s split by it (the device geometry refreshed in place)\n",
                        b.type.c_str(),
                        b.name.c_str(),
                        fvp[static_cast<std::size_t>(b.cyclic)].name.c_str(),
                        fvp[static_cast<std::size_t>(b.nbr)].name.c_str());
        }
        abSideCells_.copyFrom(cells);
        abG_ = g;
        abCyclics_ = cyclics;
    }

    // The opening baffles' updateCoeffs (active_baffle_velocity_cpp.cuh), at U's first assembly of a time index: OpenFOAM's
    // UEqn constructs an fvMatrix of U before anything in the equation reads the mesh's areas, and that constructor runs
    // U's updateCoeffs (fvMatrix.C), which moves the open fraction once per time index and writes the areas into the mesh.
    // Everything after it in the step -- this assembly's laplacian and gradients, the pressure equation, the turbulence
    // correction -- reads the new areas; everything before it the last step's (at the start, the mesh's own: the startup's
    // flux, grad(U) and wall distance, and on a restart those of the raw mesh again, whatever open fraction was read).
    // The areas go to this solver's copy of the geometry (abG_) and from it, in place, to every device copy of them:
    //   the device mesh's Sf and magSf on the walls' faces (its internal faces and the other patches do not move);
    //   each field's boundary copy of magSf, and U's normals (Sf/|Sf| of the rescaled area, fvPatch::nf);
    //   the cyclic pairs' Sf and magSf (refreshDeviceCyclicAreas);
    //   the pairs' flux(U.oldTime()), which advanceTime formed on the last step's areas and fvc::ddtCorr forms on these
    //   (dotInterpolate(mesh().Sf(), U.oldTime()) in pEqn.H).
    // What stays: the cell volumes and centres, the weights, delta coefficients and non-orthogonal vectors (a static mesh
    // never recomputes them, and a uniform rescale keeps each face's direction), the wall distance (computed once, at the
    // turbulence model's construction), and the pressure solve's AMG hierarchy, whose aggregation was built on the
    // starting areas and whose coarse matrices are formed from the fine matrix at every solve: a preconditioner, which a
    // solve taken to its tolerance does not let into the answer. The grad(U) memo's fingerprint holds U's boundary magSf,
    // so a memo from before the update is not handed back after it.
    // CONTROL BRAE_CONTROL_ACTIVE_BAFFLE_FRACTION_FROZEN=1: the open fraction kept where it starts, the areas split by it
    // (the rows' wrong form, maxOpenFractionDelta 0). CONTROL BRAE_CONTROL_ACTIVE_BAFFLE_AREAS_UNSCALED=1: the fraction
    // moves and the areas stay the mesh's own.
    void DeviceSimpleSolver::updateActiveBaffles()
    {
        if (activeBaffles_.empty())
        {
            return;
        }
        static const bool frozen = std::getenv("BRAE_CONTROL_ACTIVE_BAFFLE_FRACTION_FROZEN") != nullptr;
        static const bool unscaled = std::getenv("BRAE_CONTROL_ACTIVE_BAFFLE_AREAS_UNSCALED") != nullptr;
        if (ddtScheme_ == DdtScheme::CrankNicolson)
        {
            throw std::runtime_error("brae: U patch '" + activeBaffles_.front().name + "' (" + activeBaffles_.front().type +
                                     "): CrankNicolson's ddtCorr keeps the pair's old fluxes across steps on the areas they "
                                     "were formed on; brae has not carried an opening baffle under it. Refused.");
        }
        deviceGatherIndexed(dp_, abSideCells_, abSideP_);
        const std::vector<scalar> ps = abSideP_.host();
        bool moved = false;
        for (std::size_t k = 0; k < activeBaffles_.size(); ++k)
        {
            const bool now = activeBaffle::update(activeBaffles_[k],
                                                  pfTimeIndex_,
                                                  pfDeltaT_,
                                                  ps.data() + abSideStart_[k],
                                                  fvp_,
                                                  frozen);
            moved = moved || now;
        }
        if (!moved || unscaled)
        {
            return;
        }
        for (const activeBaffle::Baffle& b : activeBaffles_)
        {
            activeBaffle::setAreas(b, fvp_, abG_);
        }
        const auto put = [](
            DeviceBuffer<scalar>& d,
            std::size_t offset,
            const std::vector<scalar>& v)
        {
            if (v.empty()) return;
            if (offset + v.size() > d.size())
            {
                throw std::runtime_error("brae: an opening baffle's areas fall outside a device array they refresh");
            }
            cudaCheck(cudaMemcpy(d.data() + offset, v.data(), v.size()*sizeof(scalar), cudaMemcpyHostToDevice),
                      "active baffle areas");
        };
        DeviceBoundary* scalarBoundaries[] =
        {
            &dbP_,
            &dbK_,
            &dbEps_,
            &dbExtrap_,
            &dbReThetat_,
            &dbGammaInt_,
            &dbPcorr_,
            &dbHe_,
            &dbSig_[0],
            &dbSig_[1],
            &dbSig_[2],
            &dbSig_[3],
            &dbSig_[4],
            &dbSig_[5],
        };
        const int nB = dm_.nBndFaces;
        for (std::size_t k = 0; k < activeBaffles_.size(); ++k)
        {
            const FvPatch& W = fvp_[static_cast<std::size_t>(activeBaffles_[k].wall)];
            const std::size_t n = static_cast<std::size_t>(W.size);
            std::vector<scalar> sx(n), sy(n), sz(n), ms(n), nx(n), ny(n), nz(n);
            for (std::size_t i = 0; i < n; ++i)
            {
                const std::size_t f = static_cast<std::size_t>(W.start) + i;
                const vector sf = abG_.Sf()[f];
                const scalar mg = abG_.magSf()[f];
                sx[i] = sf.x;
                sy[i] = sf.y;
                sz[i] = sf.z;
                ms[i] = mg;
                // deviceBoundaryGeometry's normal
                nx[i] = mg > 0 ? sf.x/mg : 0.0;
                ny[i] = mg > 0 ? sf.y/mg : 0.0;
                nz[i] = mg > 0 ? sf.z/mg : 0.0;
            }
            const std::size_t bnd = static_cast<std::size_t>(abWallBnd_[k]);
            const std::size_t all = static_cast<std::size_t>(nIf_) + bnd;
            put(dm_.Sfx, all, sx);
            put(dm_.Sfy, all, sy);
            put(dm_.Sfz, all, sz);
            put(dm_.magSf, all, ms);
            if (dbU_.comp[0].n == nB)
            {
                for (int c = 0; c < 3; ++c)
                {
                    put(dbU_.comp[c].magSf, bnd, ms);
                }
                put(dbU_.nx, bnd, nx);
                put(dbU_.ny, bnd, ny);
                put(dbU_.nz, bnd, nz);
            }
            for (DeviceBoundary* d : scalarBoundaries)
            {
                // a boundary this case never built (n 0) has nothing to refresh
                if (d->n != nB)
                {
                    continue;
                }
                put(d->magSf, bnd, ms);
            }
        }
        if (hasCyclic_)
        {
            refreshDeviceCyclicAreas(cyc_, abCyclics_, abG_, fvp_);
            if (cyc_.phi.size() && cycFluxUold_.size() == cyc_.phi.size())
            {
                formPairOldFluxes();
            }
        }
    }

    std::map<std::string, std::string> DeviceSimpleSolver::UPatchStateEntries(int precision) const
    {
        std::map<std::string, std::string> out;
        const auto key = [](const std::string& k) -> std::string
        {
            std::string s = "        " + k;
            if (s.size() < 24)
            {
                s.resize(24, ' ');
            }
            else
            {
                s += ' ';
            }
            return s;
        };
        for (const FixedShearStressU& e : fixedShearU_)
        {
            std::ostringstream os;
            os << std::setprecision(precision);
            os << key("tau") << "(" << e.tau0.x << " " << e.tau0.y << " " << e.tau0.z << ");\n";
            out[e.name] += os.str();
        }
        for (const PidControlU& e : pidU_)
        {
            std::ostringstream os;
            os << std::setprecision(precision);
            os << key("deltaP") << e.c.deltaP << ";\n";
            os << key("upstream") << e.c.upstream << ";\n";
            os << key("downstream") << e.c.downstream << ";\n";
            os << key("shapeFactor") << e.c.shapeFactor << ";\n";
            if (e.c.pName != "p")
            {
                os << key("p") << e.c.pName << ";\n";
            }
            if (e.c.rhoName != "none")
            {
                os << key("rho") << e.c.rhoName << ";\n";
            }
            os << key("P") << e.c.P << ";\n";
            os << key("I") << e.c.I << ";\n";
            os << key("D") << e.c.D << ";\n";
            os << key("error") << e.error << ";\n";
            os << key("errorIntegral") << e.errorIntegral << ";\n";
            out[e.name] += os.str();
        }
        for (const activeBaffle::Baffle& b : activeBaffles_)
        {
            out[b.name] += activeBaffle::writeEntries(b, precision, key);
        }
        return out;
    }

    void DeviceSimpleSolver::updateAdvective()
    {
        if (!hasAdvective_)
        {
            return;
        }
        if (advScheme_ < 0)
        {
            throw std::runtime_error("brae: an advective U patch reached its first update with no ddt scheme set "
                                     "(setAdvectiveDdtScheme)");
        }
        if (UbOld_[0].size() != static_cast<std::size_t>(dbU_.comp[0].n))
        {
            throw std::runtime_error("brae: an advective U patch reached its first update before the step's old-time patch "
                                     "values were taken (advanceTime)");
        }
        // CONTROL BRAE_CONTROL_ADVECTIVE_EULER_FORM=1: backward's case takes Euler's form. CONTROL
        // BRAE_CONTROL_ADVECTIVE_LINF_IGNORED=1: no relaxation towards fieldInf. CONTROL BRAE_CONTROL_ADVECTIVE_ZEROGRADIENT=1:
        // valueFraction 0, the patch a zeroGradient one (the update skipped, the construction coefficients kept)
        static const bool eulerForm = std::getenv("BRAE_CONTROL_ADVECTIVE_EULER_FORM") != nullptr;
        static const bool lInfIgnored = std::getenv("BRAE_CONTROL_ADVECTIVE_LINF_IGNORED") != nullptr;
        static const bool zeroGradient = std::getenv("BRAE_CONTROL_ADVECTIVE_ZEROGRADIENT") != nullptr;
        if (zeroGradient)
        {
            return;
        }
        const bool backward = advScheme_ == 1 && !eulerForm;
        const DeviceBuffer<scalar>* o[3] = {&UbOld_[0], &UbOld_[1], &UbOld_[2]};
        const DeviceBuffer<scalar>* oo[3] = {&UbOld2_[0], &UbOld2_[1], &UbOld2_[2]};
        const DeviceBuffer<scalar>* f[3] = {&advFInf_[0], &advFInf_[1], &advFInf_[2]};
        DeviceBuffer<scalar> noLInf;
        if (lInfIgnored)
        {
            noLInf.copyFrom(std::vector<scalar>(advLInf_.size(), scalar(-1.0e+15)));
        }
        deviceUpdateAdvective(dbU_, advMask_, advSpeed_, phiBnd_, o, backward ? oo : nullptr, deltaT_, backward,
                              lInfIgnored ? noLInf : advLInf_, f);
    }

    void DeviceSimpleSolver::setOldLevelsRestart(const OldLevelsRestart& r)
    {
        if (ddtScheme_ != DdtScheme::backward && ddtScheme_ != DdtScheme::CrankNicolson)
        {
            throw std::runtime_error("brae: setOldLevelsRestart on a run whose ddt scheme is neither backward nor CrankNicolson");
        }
        if (!(r.deltaT0 > scalar(0)))
        {
            throw std::runtime_error("brae: a backward restart needs runTime.deltaT0() at its first step");
        }
        // Each level is the one advanceTime turns into the old-old level at the first restarted step (it copies the field
        // as read into the old one): the file's <field>_0. A level left empty is a copy of the field, made by advanceTime at
        // that step's top, as oldTime() makes it when first asked for.
        const auto seed = [](DeviceBuffer<scalar>& level, const std::vector<scalar>& values, const DeviceBuffer<scalar>& field,
                             const char* what)
        {
            if (values.empty())
            {
                level.resize(0);
                return;
            }
            if (values.size() != field.size())
            {
                throw std::runtime_error(std::string("brae: the backward restart's ") + what + " has " +
                                         std::to_string(values.size()) + " values where the field has " +
                                         std::to_string(field.size()));
            }
            level.copyFrom(values);
        };
        if (!r.U0.empty())
        {
            uAgeCount_ = 1;   // U_0 read: AUTO_WRITE from the start (GeometricField::readOldTimeIfPresent)
        }
        for (int k = 0; k < 3; ++k)
        {
            std::vector<scalar> c;
            if (!r.U0.empty())
            {
                c.resize(r.U0.size());
                for (std::size_t i = 0; i < r.U0.size(); ++i)
                {
                    c[i] = k == 0 ? r.U0[i].x : (k == 1 ? r.U0[i].y : r.U0[i].z);
                }
            }
            seed(Uold_[k], c, Uk_[k], "U_0");
        }
        seed(phiOldInt_, r.phi0Internal, phiInt_, "phi_0 (internal faces)");
        seed(phiOldBnd_, r.phi0Boundary, phiBnd_, "phi_0 (boundary faces)");
        // ...and on the pair under CrankNicolson: phi_0's cyclic and cyclicAMI values, which advanceTime ages into the pair's
        // old-old flux at the first restarted step (GeometricField::readOldTimeIfPresent reads every patch). CONTROL
        // BRAE_CONTROL_CN_PAIR_PHI0_UNREAD=1: the pair's left as the copy made at that step
        static const bool pairPhi0Unread = std::getenv("BRAE_CONTROL_CN_PAIR_PHI0_UNREAD") != nullptr;
        if (ddtScheme_ == DdtScheme::CrankNicolson && !r.phi0Internal.empty() && (hasCyclic_ || hasAMI_) && !pairPhi0Unread)
        {
            interfacePatchFluxInto(r.phi0Interface, cycPhiOld_, amiPhiOld_, "the start's phi_0");
        }
        if (ctl_.turbulent && !ctl_.les)
        {
            seed(kOld_, r.k0, dk_, ctl_.sa ? "nuTilda_0" : "k_0");
            if (!ctl_.sa)
            {
                seed(e2Old_, r.e20, de_, "epsilon_0 or omega_0");
            }
        }
        // the old-old patch values at the first restarted step: U_0's patch values as read (OpenFOAM's U_0_0 is U_0 as read,
        // each patch as its constructor left it: a wedge's evaluated from U_0's cells), which advanceTime ages out of UbOld_
        // (above). Under backward and CrankNicolson on every face, for their fvc::ddtCorr; else on an advective patch alone.
        // Without U_0 they are a copy of the old ones, as at a first step. CONTROL BRAE_CONTROL_ADVECTIVE_RESTART_OLD2_COPY=1:
        // the copy on an advective patch, whatever the start holds. CONTROL BRAE_CONTROL_RESTART_OLD2_BOUNDARY_COPY=1: the
        // copy on every face under backward and CrankNicolson
        static const bool advOld2Copy = std::getenv("BRAE_CONTROL_ADVECTIVE_RESTART_OLD2_COPY") != nullptr;
        static const bool old2Copy = std::getenv("BRAE_CONTROL_RESTART_OLD2_BOUNDARY_COPY") != nullptr;
        const bool seedAll = ddtScheme_ == DdtScheme::backward || ddtScheme_ == DdtScheme::CrankNicolson;
        advOld2CopyPending_ = seedAll && hasAdvective_ && advOld2Copy && !old2Copy;
        if (!r.U0Boundary.empty() && !old2Copy && (seedAll || (hasAdvective_ && !advOld2Copy)))
        {
            if (static_cast<int>(r.U0Boundary.size()) != dbU_.comp[0].n)
            {
                throw std::runtime_error("brae: the backward restart's U_0 patch values do not span the device boundary");
            }
            for (int k = 0; k < 3; ++k)
            {
                std::vector<scalar> c(r.U0Boundary.size());
                for (std::size_t i = 0; i < c.size(); ++i)
                {
                    c[i] = k == 0 ? r.U0Boundary[i].x : (k == 1 ? r.U0Boundary[i].y : r.U0Boundary[i].z);
                }
                UbOld_[k].copyFrom(c);
            }
        }
        restartDeltaT0_ = r.deltaT0;
        restartSeedPending_ = true;
        // phi_0 read: phi's old-old level exists before the first restarted step (readOldTimeIfPresent), which CrankNicolson's
        // ddtCorr reads at its first evaluation and which makes phi_0 written from that step on
        if (!r.phi0Internal.empty())
        {
            cnPhiOld2At_ = r.startIndex;
        }
    }

    void DeviceSimpleSolver::setInterfacePatchFlux(const std::vector<std::pair<label, std::vector<scalar>>>& byPatch)
    {
        // true when every run of the interface took its patch's written flux
        auto seed = [&byPatch](const std::vector<std::pair<label, label>>& runs, DeviceBuffer<scalar>& phi) -> bool
        {
            if (runs.empty() || phi.size() == 0) return false;
            std::vector<scalar> h = phi.host();
            std::size_t off = 0;
            bool every = true;
            for (const auto& r : runs)
            {
                const std::size_t n = static_cast<std::size_t>(r.second);
                if (off + n > h.size())
                {
                    every = false;
                    break;
                }
                bool found = false;
                for (const auto& b : byPatch)
                    if (b.first == r.first && b.second.size() == n)
                    {
                        std::copy(b.second.begin(), b.second.end(), h.begin() + off);
                        found = true;
                        break;
                    }
                every = every && found;
                off += n;
            }
            phi.copyFrom(h);
            return every;
        };
        // ...recorded, so the compressible start (revalidateAfterThermo) does not rebuild it from rho*U over the restore
        cycPhiFromFile_ = seed(cycRuns_, cyc_.phi) || cycPhiFromFile_;
        amiPhiFromFile_ = seed(amiRuns_, ami_.phi) || amiPhiFromFile_;
    }

    void DeviceSimpleSolver::setPatchVelocity(label patchi, const std::vector<vector>& Uw)
    {
        // dbU_ holds the three components' boundary descriptors in DeviceBoundary face order; a patch
        // occupies a contiguous run starting at its own offset.
        if (patchi < 0 || patchi >= (label)patchStart_.size()) return;
        const label start = patchStart_[patchi];
        for (int k = 0; k < 3; ++k)
        {
            std::vector<scalar> rv = dbU_.comp[k].refValue.host();
            for (std::size_t i = 0; i < Uw.size(); ++i)
            {
                const std::size_t f = static_cast<std::size_t>(start) + i;
                if (f < rv.size()) rv[f] = (k == 0 ? Uw[i].x : k == 1 ? Uw[i].y : Uw[i].z);
            }
            dbU_.comp[k].refValue.copyFrom(rv);
        }
    }

    // See the header for why. The wall velocities are taken from dbU_ rather than from a host U field
    // because on a moving mesh those two disagree: movingWallVelocity is assigned straight into the
    // device boundary by setPatchVelocity, so dbU_ is what the solver actually imposes.
    // kOmegaSST's and Spalart-Allmaras' wall distance y, with what rides on it: the nearest wall's outward normal (ZDES2020) and
    // IDDES's filter widths. OpenFOAM's wallDist builds it with the turbulence model and again at every mesh motion
    // (wallDist::movePoints); refreshWallDistance is the second.
    void DeviceSimpleSolver::computeWallDistance(
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<FvPatch>& fvp)
    {
        std::vector<vector> wallOrigin;                              // nearest wall-face centre (IDDES wall-normal source)
        // ZDES2020 shielding reads OF's wallDist::n(), the nearest wall face's OUTWARD unit
        // normal, and it must come from the SAME method that produced y -- the wave carries
        // the seed face's normal, exactDistance takes the normal at the hit point. A case
        // that asks for it writes `nRequired yes` under wallDist (NACA4412 does).
        // ...and so does IDDESDelta's wall-normal spacing (IDDESDelta.C:54, `wallDist::New(mesh).n()`)
        static const bool hwnVertex = std::getenv("BRAE_CONTROL_IDDES_HWN_VERTEX") != nullptr;
        const bool needWallN = (ctl_.sa && ctl_.saCoeffs.zdes) || (ctl_.iddes && !hwnVertex);
        std::vector<vector> wallNormal;
        // `delta maxDeltaxyz`: OF's face-normal hmax, computed once (static geometry) and
        // shared by the sub-grid model, the DES length scale and DEShybrid.
        // OF wallDist: `meshWave` (the default) or `exactDistance`. IDDES additionally needs
        // the wall ORIGIN, which only the wave carries, so exactDistance is not offered there.
        if (ctl_.exactWallDist && !ctl_.iddes)
            y_.copyFrom(exactCellWallDist(m, g, fvp, needWallN ? &wallNormal : nullptr));
        else
            y_.copyFrom(cellWallDist(m, g, fvp, ctl_.iddes ? &wallOrigin : nullptr,
                                     needWallN ? &wallNormal : nullptr));   // wall distance (SST F1/F2/F3; SA dTilda)
        if (needWallN && wallNormal.size() == static_cast<std::size_t>(nC_))
        {
            std::vector<scalar> packed(3*static_cast<std::size_t>(nC_));
            for (label c = 0; c < nC_; ++c)
            {
                packed[c]            = wallNormal[c].x;
                packed[nC_ + c]      = wallNormal[c].y;
                packed[2*nC_ + c]    = wallNormal[c].z;
            }
            wallN_.copyFrom(packed);
        }
        if (ctl_.iddes)   // IDDESDelta's hmax and wall-normal spacing, uploaded once at setup and after a move
        {
            // hmax as the case names it (readIddesDelta): maxDeltaxyz's face-normal width (maxDeltaxyz.C:44-79), or the larger
            // of it and cubeRootVol (maxDeltaxyzCubeRootLESDelta.C:50-64). It was the cell's axis-aligned vertex extent,
            // whatever the entry -- the same width on an axis-aligned hex, not on any other cell.
            // CONTROL BRAE_CONTROL_IDDES_HMAX_BBOX=1: that extent, as before.
            static const bool hmaxBBox = std::getenv("BRAE_CONTROL_IDDES_HMAX_BBOX") != nullptr;
            std::vector<scalar> hmax = hmaxBBox ? cellMaxDeltaXYZ(m) : cellMaxDeltaFaceNormal(m, g, ctl_.iddesHmaxDeltaCoeff);
            if (ctl_.iddesHmaxCubeRoot && !hmaxBBox)
            {
                const std::vector<scalar> cbrt = cpu::LESdelta::cubeRootVol(m, g, fvp, ctl_.iddesCubeRootDeltaCoeff);
                for (std::size_t c = 0; c < hmax.size(); ++c)
                {
                    hmax[c] = std::max(hmax[c], cbrt[c]);
                }
            }
            hmax_.copyFrom(hmax);
            // the wall-normal spacing as OpenFOAM takes it (cellFaceToFaceNormalMax). It was the vertex extent along the
            // direction from the nearest wall point, which near a corner or an edge is a diagonal. Witnessed cell by cell
            // against OpenFOAM's IDDESDelta in tests/pimple_surfacemountedcube_vs_openfoam.sh (arm D1): under the control the
            // delta moves in 1484 of 19,800 cells, and hmax in 18,600 under HMAX_BBOX once the mesh is rotated (Arrhenius
            // 6030271). Neither was what put that case's fields off OpenFOAM's (6025961). CONTROL
            // BRAE_CONTROL_IDDES_HWN_VERTEX=1: as before.
            const std::vector<scalar> hwn = hwnVertex ? cellWallNormalSpacing(m, g, wallOrigin, hmax)
                                                      : cellFaceToFaceNormalMax(m, g, wallNormal);
            hwn_.copyFrom(hwn);
            // IDDESDelta's delta itself (IDDESDelta.C:92-104), for DEShybrid's `delta`
            const scalar Cw = ctl_.sa ? ctl_.saCoeffs.Cw : ctl_.ksstCoeffs.Cw;
            const std::vector<scalar> yh = y_.host();
            std::vector<scalar> dI(hmax.size());
            for (std::size_t c = 0; c < hmax.size(); ++c)
            {
                dI[c] = std::min(std::max(std::max(Cw*yh[c], Cw*hmax[c]), hwn[c]), hmax[c]);
            }
            iddesDelta_.copyFrom(dI);
            if (stageDumpActive())
            {
                stageDump("stage_iddes_delta", iddesDelta_);
            }
            // the IDDESDelta inputs, beside stage_y, for a comparison with OpenFOAM's (tools/dumpSAIDDES writes y, hmax, delta)
            if (stageDumpActive())
            {
                stageDump("stage_hmax", hmax_);
                stageDump("stage_hwn", hwn_);
            }
        }
    }

    // OF wallDist::movePoints (wallDist.C:193-215), from fvMesh::movePoints: when updateInterval (fvSchemes wallDist, default 1)
    // is positive and divides the time index, the distance is recomputed on the moved mesh (meshWave::movePoints returns true,
    // patchDistMethod.H:150). brae built it once, in the constructor: on a mesh whose walls move relative to one another --
    // pimpleFoam/RAS/rotatingFanInRoom's fan turns inside a cyclicAMI cylinder, and the wave crosses the cylinder -- every
    // later step read the distance of the starting mesh. updateInterval 0 never recomputes; any other interval is refused at
    // start-up on a moving mesh (the global time index is not carried here). CONTROL BRAE_CONTROL_WALL_DIST_FROZEN=1: not
    // recomputed, as before.
    void DeviceSimpleSolver::refreshWallDistance(
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<FvPatch>& fvp)
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_WALL_DIST_FROZEN") != nullptr;
        if (!(ctl_.sst || ctl_.sa) || ctl_.wallDistUpdateInterval == 0)
        {
            return;
        }
        if (ctl_.wallDistUpdateInterval != 1)
        {
            throw std::runtime_error("brae: fvSchemes wallDist updateInterval " + std::to_string(ctl_.wallDistUpdateInterval)
                                     + " on a moving mesh is not ported (1, the default, and 0 are).");
        }
        if (!frozen)
        {
            computeWallDistance(m, g, fvp);
        }
        if (stageDumpActive())
        {
            stageDump("stage_y_moved", y_);   // the last move's (tests/pimple_walldist_coupled_vs_openfoam.sh, Y2)
        }
    }

    void DeviceSimpleSolver::refreshWallData(
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<FvPatch>& fvp)
    {
        const std::vector<scalar> rvx = dbU_.comp[0].refValue.host();
        const std::vector<scalar> rvy = dbU_.comp[1].refValue.host();
        const std::vector<scalar> rvz = dbU_.comp[2].refValue.host();
        std::vector<std::vector<vector>> wallU(fvp.size());
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (fvp[pi].type != "wall") continue;
            wallU[pi].resize(fvp[pi].size);
            const std::size_t st = static_cast<std::size_t>(patchStart_[pi]);
            for (label i = 0; i < fvp[pi].size; ++i)
            {
                const std::size_t f = st + static_cast<std::size_t>(i);
                if (f < rvx.size()) wallU[pi][i] = vector{rvx[f], rvy[f], rvz[f]};
            }
        }
        const bool refreshUw = wall_.refreshUw;
        wall_ = buildDeviceWallData(m, g, fvp, wallU, ctl_.turbWallPatch);
        wall_.refreshUw = refreshUw;
        applyEpsilonWallCoeffs();
        // ...and the nut wall functions' y, turbulenceModel::y_ (nearWallDist), which OpenFOAM recalculates at the turbulence
        // correction whenever the mesh is changing (turbulenceModel.C:92-98, nearWallDist::correct), before correctNut evaluates
        // the wall function; bndY_ is read only there. brae built it once, while the patches' deltaCoeffs follow the move: on
        // movingCone's piston after one step y was the start's 1.6667e-05 against the moved 1.7282e-05, and in the viscous
        // sublayer, where nut ~ nu*(1/(y*deltaCoeffs) - 1), SpalartAllmaras' wall nut was 3.69e-07 where OpenFOAM's is 5.93e-10
        // (Arrhenius 6228076). CONTROL BRAE_CONTROL_WALL_FUNCTION_Y_STALE=1: the start's y, as before.
        static const bool yStale = std::getenv("BRAE_CONTROL_WALL_FUNCTION_Y_STALE") != nullptr;
        if (!yStale && bndY_.size() > 0)
        {
            const std::vector<std::vector<scalar>> yW = nearWallDist(m, g, fvp);
            const std::vector<label> isW = bndIsWall_.host();
            std::vector<scalar> yv;
            yv.reserve(isW.size());
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    const bool wall = yv.size() < isW.size() && isW[yv.size()] != 0;
                    yv.push_back(wall ? yW[pi][i] : 0.0);
                }
            }
            if (yv.size() != isW.size())
            {
                throw std::logic_error("refreshWallData: " + std::to_string(yv.size()) + " boundary faces for "
                                       + std::to_string(isW.size()) + " in the wall mask");
            }
            bndY_.copyFrom(yv);
        }
        if (!yStale && !kLowRePatches_.empty())
        {
            setKLowReWallY(m, g, fvp);
        }
    }

    // kLowReWallFunction's y, turbulenceModel::y()[patchi] (nearWallDist, kLowReWallFunctionFvPatchScalarField.C:156), per
    // face of kLowReFace_
    void DeviceSimpleSolver::setKLowReWallY(
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<FvPatch>& fvp)
    {
        const std::vector<std::vector<scalar>> yW = nearWallDist(m, g, fvp);
        std::vector<scalar> y;
        for (const auto& e : kLowRePatches_)
        {
            for (label i = 0; i < fvp[e.first].size; ++i)
            {
                y.push_back(yW[e.first][i]);
            }
        }
        kLowReY_.copyFrom(y);
    }

    // kLowReWallFunction::updateCoeffs on every face that carries it, from k's cells as they stand (the caller runs this where
    // kEqn's fvMatrix is constructed, fvMatrix.C:396), and into `stored` too when the closure's gradients read stored patch
    // values. nu_w is turbulenceModel::nu(patchi): mu_b/rho_b when compressible (nuWallBnd_), the constant nu otherwise.
    // CONTROL BRAE_CONTROL_KLOWRE_FILE_VALUE=1: the wall k held at the file's value -- deliberately wrong
    void DeviceSimpleSolver::updateKLowReWall(DeviceBuffer<scalar>* stored)
    {
        const int n = static_cast<int>(kLowReFace_.size());
        if (n == 0)
        {
            return;
        }
        static const bool fileValue = std::getenv("BRAE_CONTROL_KLOWRE_FILE_VALUE") != nullptr;
        if (fileValue)
        {
            static bool said = false;
            if (!said)
            {
                std::printf("  *** CONTROL MODE: kLowReWallFunction holds the file's value. This run is deliberately "
                            "wrong. ***\n");
                said = true;
            }
            return;
        }
        if (compressible_ && nuWallBnd_.size() != dbK_.refValue.size())
        {
            throw std::runtime_error("brae: kLowReWallFunction needs nu at every boundary face on a compressible case; "
                                     "the solver holds " + std::to_string(nuWallBnd_.size()) + " for "
                                     + std::to_string(dbK_.refValue.size()));
        }
        const bool st = stored && stored->size() == dbK_.refValue.size();
        kLowReWallKernel<<<nBlocks(n), TPB>>>(n,
                                              kLowReFace_.data(),
                                              kLowReCo_.data(),
                                              kLowReY_.data(),
                                              dbK_.faceCell.data(),
                                              dk_.data(),
                                              ctl_.nu,
                                              compressible_ ? nuWallBnd_.data() : nullptr,
                                              dbK_.refValue.data(),
                                              st ? stored->data() : nullptr);
        cudaCheck(cudaGetLastError(), "kLowReWall");
    }

    // nutkRoughWallFunction::calcNut on its faces (nutkRoughWallFunctionFvPatchScalarField.C:58-127), over the k-based wall
    // nut the branch made there: limited to [0.5, 2] times max(the patch's previous nut, nu_w), the previous nut being the
    // last evaluation's (dnutBndWall_), or the file's value before the first (nutBndFile_), as validate()'s correctNut meets
    // it. This runs once per correctNut, where boundaryNuEff is evaluated at OpenFOAM's points (refreshNutBoundary).
    // CONTROL BRAE_CONTROL_NUTK_ROUGH_NO_HISTORY=1: each evaluation limited against the file's value -- deliberately wrong
    void DeviceSimpleSolver::applyNutkRoughWall(DeviceBuffer<scalar>& nutBnd)
    {
        const int n = static_cast<int>(nutkRoughFace_.size());
        if (n == 0)
        {
            return;
        }
        static const bool noHistory = std::getenv("BRAE_CONTROL_NUTK_ROUGH_NO_HISTORY") != nullptr;
        if (noHistory)
        {
            static bool said = false;
            if (!said)
            {
                std::printf("  *** CONTROL MODE: nutkRoughWallFunction limited against the file's nut at every "
                            "evaluation. This run is deliberately wrong. ***\n");
                said = true;
            }
        }
        const bool first = dnutBndWall_.size() != nutBnd.size();
        const DeviceBuffer<scalar>& prev = (first || noHistory) ? nutBndFile_ : dnutBndWall_;
        if (prev.size() != nutBnd.size())
        {
            throw std::runtime_error("brae: nutkRoughWallFunction's previous wall nut holds " + std::to_string(prev.size())
                                     + " values for " + std::to_string(nutBnd.size()) + " boundary faces.");
        }
        if (compressible_ && nuWallBnd_.size() != nutBnd.size())
        {
            throw std::runtime_error("brae: nutkRoughWallFunction needs nu at every boundary face on a compressible case.");
        }
        nutkRoughWallKernel<<<nBlocks(n), TPB>>>(n,
                                                 nutkRoughFace_.data(),
                                                 nutkRoughCo_.data(),
                                                 bndY_.data(),
                                                 dbK_.faceCell.data(),
                                                 dk_.data(),
                                                 ctl_.nu,
                                                 compressible_ ? nuWallBnd_.data() : nullptr,
                                                 prev.data(),
                                                 nutBnd.data());
        cudaCheck(cudaGetLastError(), "nutkRoughWall");
    }

    void DeviceSimpleSolver::oldFluxesFromFaceVelocity()
    {
        const DeviceMesh& dm = dm_;
        deviceDotSf(dm.nInternalFaces, nullptr, dm.Sfx, dm.Sfy, dm.Sfz,
                    UfOldInt_[0], UfOldInt_[1], UfOldInt_[2], phiOldInt_);
        deviceDotSf(dm.nBndFaces, dm.bndGFace.data(), dm.Sfx, dm.Sfy, dm.Sfz,
                    UfOldBnd_[0], UfOldBnd_[1], UfOldBnd_[2], phiOldBnd_);
        if (UfOld2Int_[0].size())   // backward's second level, on the CURRENT areas
        {
            deviceDotSf(dm.nInternalFaces, nullptr, dm.Sfx, dm.Sfy, dm.Sfz,
                        UfOld2Int_[0], UfOld2Int_[1], UfOld2Int_[2], phiOld2Int_);
            deviceDotSf(dm.nBndFaces, dm.bndGFace.data(), dm.Sfx, dm.Sfy, dm.Sfz,
                        UfOld2Bnd_[0], UfOld2Bnd_[1], UfOld2Bnd_[2], phiOld2Bnd_);
        }
        if (hasAMI_)
            deviceDotSf(ami_.n, nullptr, ami_.Sfx, ami_.Sfy, ami_.Sfz,
                        UfOldAmi_[0], UfOldAmi_[1], UfOldAmi_[2], amiPhiOld_);
        if (hasCyclic_)
            deviceDotSf(cyc_.n, nullptr, cyc_.Sfx, cyc_.Sfy, cyc_.Sfz,
                        UfOldCyc_[0], UfOldCyc_[1], UfOldCyc_[2], cycPhiOld_);
        // ...and the pair's second level, backward's Sf & Uf.oldTime().oldTime() (backwardDdtScheme.C, fvcDdtUfCorr) on the
        // CURRENT areas. advanceTime ages cycPhiOld_ into cycPhiOld2_, the previous step's Sf & Uf_0: the same while the
        // pair's areas hold still, another flux once they turn. CONTROL BRAE_CONTROL_MOVING_PAIR_OLDOLD_AGED=1: the aged
        // flux, as the static path ages it
        static const bool pairOldOldAged = std::getenv("BRAE_CONTROL_MOVING_PAIR_OLDOLD_AGED") != nullptr;
        if (hasCyclic_ && !pairOldOldAged && cyc_.n > 0 && UfOld2Cyc_[0].size() == static_cast<std::size_t>(cyc_.n))
        {
            deviceDotSf(cyc_.n, nullptr, cyc_.Sfx, cyc_.Sfy, cyc_.Sfz,
                        UfOld2Cyc_[0], UfOld2Cyc_[1], UfOld2Cyc_[2], cycPhiOld2_);
        }
    }

    void DeviceSimpleSolver::formPairOldFluxes()
    {
        // flux(U.oldTime()) is fvc::dotInterpolate(Sf, U.oldTime()), whose neighbour value on a rotational pair is the
        // neighbour cell's vector turned by forwardT (cyclicFvPatchField::patchNeighbourField, cyclicFvPatchField.C:131-160).
        // brae took the neighbour's vector unturned, so the pair's ddtCorr compared phi.oldTime() with another field's
        // flux. CONTROL BRAE_CONTROL_ROTATIONAL_PAIR_UOLD_UNROTATED=1: unturned, as before.
        // interfaceFlux writes into cyc_.phi, which IS the pair's flux: it is kept around the calls.
        static const bool uoldUnrotated = std::getenv("BRAE_CONTROL_ROTATIONAL_PAIR_UOLD_UNROTATED") != nullptr;
        DeviceBuffer<scalar> keep;
        deviceCopy(keep, cyc_.phi);
        auto pairFlux = [&](const DeviceBuffer<scalar>* u)
        {
            if (cyc_.rotational && !uoldUnrotated)
            {
                deviceCyclicFluxRot(cyc_, u[0], u[1], u[2]);
            }
            else
            {
                interfaceFlux(cyc_, u[0], u[1], u[2]);
            }
        };
        pairFlux(Uold_);
        deviceCopy(cycFluxUold_, cyc_.phi);
        if (Uold2_[0].size() == Uold_[0].size() && Uold2_[0].size() > 0)
        {
            pairFlux(Uold2_);
            deviceCopy(cycFluxUold2_, cyc_.phi);
        }
        deviceCopy(cyc_.phi, keep);
    }

    void DeviceSimpleSolver::advanceTime(scalar deltaT)
    {
        ++uAgeCount_;
        // the run's first step with no U_0 read (setOldLevelsRestart counts that read): U.oldTime() is created at this
        // step's first fvm::ddt(U), not here (GeometricField.C:904-919)
        UOldCreationPending_ = uAgeCount_ == 1;
        const bool cn  = (ddtScheme_ == DdtScheme::CrankNicolson);
        const bool two = (ddtScheme_ == DdtScheme::backward) || cn;   // backward (coefft00 term) + CrankNicolson (ddt0 recurrence) both need the 2nd old level
        if (restartSeedPending_)
        {
            // a backward or CrankNicolson restart's first step: a level setOldLevelsRestart was not given (no <field>_0 in the
            // start) is a copy of the field as it stands, which the rotation below then makes the old-old level too
            restartSeedPending_ = false;
            for (int k = 0; k < 3; ++k)
            {
                if (!Uold_[k].size())
                {
                    deviceCopy(Uold_[k], Uk_[k]);
                }
            }
            if (!phiOldInt_.size())
            {
                deviceCopy(phiOldInt_, phiInt_);
                deviceCopy(phiOldBnd_, phiBnd_);
            }
            if (ctl_.turbulent && !ctl_.les)
            {
                if (!kOld_.size())
                {
                    deviceCopy(kOld_, dk_);
                }
                if (!ctl_.sa && !e2Old_.size())
                {
                    deviceCopy(e2Old_, de_);
                }
            }
        }
        // under every scheme: Euler's fvc::ddtCorr reads U.oldTime()'s patch values too (the pressure corrector's)
        {
            // the old-old patch values under backward and CrankNicolson, on every face (their fvc::ddtCorr reads them, and
            // an advective patch's update under backward): the old ones of the step before, which storeOldTime ages into
            // U_0_0 before U_0 takes U (GeometricField.C:923-950) -- a restart's are U_0's as read, seeded by
            // setOldLevelsRestart. At a first step there are none, and they are a copy of the old ones (below), as
            // oldTime().oldTime() makes them when first asked for. Before, only an advective patch's were kept, and the
            // ddtCorr re-blended the rest
            const bool advBackward = (hasAdvective_ && advScheme_ == 1) || ddtScheme_ == DdtScheme::backward || cn;
            const bool advAge = advBackward && UbOld_[0].size() == static_cast<std::size_t>(dbU_.comp[0].n);
            if (advAge)
            {
                for (int k = 0; k < 3; ++k)
                {
                    deviceCopy(UbOld2_[k], UbOld_[k]);
                }
            }
            // the patch values the old levels take over (storeOldTime's operator==): what OpenFOAM writes in U_0, k_0, ..., and
            // what fvc::ddtCorr's Sf & U.oldTime() reads on the boundary
            for (int k = 0; k < 3; ++k)
            {
                if (dbU_.comp[k].n)
                {
                    deviceBCValue(dbU_.comp[k], Uk_[k], UbOld_[k]);
                }
            }
            // ...which on an advective face is the value its last evaluate left, the stored one: re-deriving it blends the cells
            // under the construction valueFraction 0 at a first step, the face cells where OpenFOAM's U_0 copies the value
            // read. CONTROL BRAE_CONTROL_ADVECTIVE_OLD_REDERIVED=1: re-derived
            static const bool advOldRederived = std::getenv("BRAE_CONTROL_ADVECTIVE_OLD_REDERIVED") != nullptr;
            if (hasAdvective_ && !advOldRederived)
            {
                const DeviceBuffer<scalar>* stored[3] = {&UbStored_[0], &UbStored_[1], &UbStored_[2]};
                deviceStoredMaskedValues(advMask_, stored, UbOld_);
            }
            if (advBackward && !advAge)
            {
                for (int k = 0; k < 3; ++k)
                {
                    deviceCopy(UbOld2_[k], UbOld_[k]);
                }
            }
            // the advective control's copy at a restart whose other faces were seeded from U_0 (setOldLevelsRestart)
            if (advOld2CopyPending_)
            {
                const DeviceBuffer<scalar>* old[3] = {&UbOld_[0], &UbOld_[1], &UbOld_[2]};
                deviceStoredMaskedValues(advMask_, old, UbOld2_);
                advOld2CopyPending_ = false;
            }
        }
        if (twoOldLevels())
        {
            if (ctl_.turbulent && !ctl_.les)
            {
                if (dbK_.n && dk_.size())
                {
                    deviceBCValue(dbK_, dk_, kbOld_);
                }
                if (!ctl_.sa && dbEps_.n && de_.size())
                {
                    deviceBCValue(dbEps_, de_, e2bOld_);
                }
            }
        }
        for (int k = 0; k < 3; ++k)
        {
            if (two && Uold_[k].size()) deviceCopy(Uold2_[k], Uold_[k]);   // t-2 <- t-1  (once t-1 exists)
            deviceCopy(Uold_[k], Uk_[k]);                                  // t-1 <- current
        }
        if (ctl_.maxwell && sig_[0].size())   // fvm::ddt(sigma): the stress carries its own old levels
        {
            for (int k = 0; k < 6; ++k)
            {
                if (two && sigOld_[k].size()) deviceCopy(sigOld2_[k], sigOld_[k]);
                deviceCopy(sigOld_[k], sig_[k]);
            }
        }
        if (ctl_.turbulent && !ctl_.les)   // turbulence old-time levels for fvm::ddt(k/eps): dk_ = k (or nuTilda), de_ = epsilon|omega. Pure LES nut is algebraic -> no ddt.
        {
            if (two && kOld_.size()) deviceCopy(kOld2_, kOld_);
            deviceCopy(kOld_, dk_);
            if (!ctl_.sa)   // SA is one-equation (no second scalar)
            {
                if (two && e2Old_.size()) deviceCopy(e2Old2_, e2Old_);
                deviceCopy(e2Old_, de_);
            }
            if (ctl_.lm)   // kOmegaSSTLM transition fields (ReThetat, gammaInt)
            {
                if (two && ReThetatOld_.size()) deviceCopy(ReThetatOld2_, ReThetatOld_);
                deviceCopy(ReThetatOld_, ReThetat_);
                if (two && gammaIntOld_.size()) deviceCopy(gammaIntOld2_, gammaIntOld_);
                deviceCopy(gammaIntOld_, gammaInt_);
            }
        }
        if (cn)   // CrankNicolson: update each transported variable's stored old ddt (ddt0) from the just-rotated old levels.
        {         // deltaT0 = the PREVIOUS deltaT (deltaT_ not yet overwritten); no-op on the first step (no oldTime.oldTime).
            const DdtCoeffs ddtc = ddtCoeffs(ddtScheme_, deltaT, deltaT_, ocCoeff_, cnWarm_);
            // On a moving mesh each level carries its own volumes, (rDtCoef0*(V0*psi0 - V00*psi00) - V00*offCentre(ddt0))/V0
            // (CrankNicolsonDdtScheme.C fvmDdt, mesh().moving()), with V0 and V00 as this step's first move stored them:
            // OpenFOAM evaluates ddt0 at the step's first fvm::ddt, after mesh.update(), and the first move runs before this
            // (pimpleStep). On a step without a move they are the last move's, as OpenFOAM's are.
            const DeviceBuffer<scalar>* V0 = cnOldOldVolumes() ? &Vold_ : nullptr;
            const DeviceBuffer<scalar>* V00 = cnOldOldVolumes();
            for (int k = 0; k < 3; ++k) deviceFvmDdtUpdateDdt0(ddtc, Uold_[k], Uold2_[k], Uddt0_[k], V0, V00);
            if (ctl_.maxwell && sig_[0].size())
                for (int k = 0; k < 6; ++k) deviceFvmDdtUpdateDdt0(ddtc, sigOld_[k], sigOld2_[k], sigddt0_[k], V0, V00);
            if (ctl_.turbulent && !ctl_.les)
            {
                deviceFvmDdtUpdateDdt0(ddtc, kOld_, kOld2_, kddt0_, V0, V00);
                if (!ctl_.sa) deviceFvmDdtUpdateDdt0(ddtc, e2Old_, e2Old2_, e2ddt0_, V0, V00);
                if (ctl_.lm)
                {
                    deviceFvmDdtUpdateDdt0(ddtc, ReThetatOld_, ReThetatOld2_, ReThetatddt0_, V0, V00);
                    deviceFvmDdtUpdateDdt0(ddtc, gammaIntOld_, gammaIntOld2_, gammaIntddt0_, V0, V00);
                }
            }
            if (ddtc.cn && Uold2_[0].size()) cnWarm_ = true;   // first (Euler-startup) ddt0 update done -> subsequent updates use 1+oc
        }
        // phi.oldTime(): the flux at the PREVIOUS time level, which fvc::ddtCorr reads. OF ages it at
        // runTime++ along with every other field, so it is fixed for the whole step -- all of the step's
        // pressure correctors see the same one, not each other's output.
        if (phiOldInt_.size()) { deviceCopy(phiOld2Int_, phiOldInt_); deviceCopy(phiOld2Bnd_, phiOldBnd_); }
        deviceCopy(phiOldInt_, phiInt_);
        deviceCopy(phiOldBnd_, phiBnd_);
        // The interface's phi.oldTime(), and flux(U.oldTime()) across it. Both are fixed for the step, so
        // they are built once here rather than per corrector. interfaceFlux writes into cyc_/ami_.phi --
        // that IS the flux buffer -- so it is saved and put back around the call.
        if (hasCyclic_ && cyc_.phi.size())
        {
            // ...and the pair's second levels, backward's: phi.oldTime().oldTime() aged as the internal faces' is, and
            // flux(U.oldTime().oldTime()) rebuilt from U_oo as the internal faces' fUo2 is
            if (cycPhiOld_.size() == cyc_.phi.size())
            {
                deviceCopy(cycPhiOld2_, cycPhiOld_);
            }
            deviceCopy(cycPhiOld_, cyc_.phi);
            formPairOldFluxes();
        }
        if (hasAMI_ && ami_.phi.size())
        {
            // ...and its second level, CrankNicolson's phi.oldTime().oldTime() on the pair (ddtCorrDdt0(phi)'s patch values)
            if (amiPhiOld_.size() == ami_.phi.size())
            {
                deviceCopy(amiPhiOld2_, amiPhiOld_);
            }
            deviceCopy(amiPhiOld_, ami_.phi);
            interfaceFlux(ami_, Uold_[0], Uold_[1], Uold_[2]);
            deviceCopy(amiFluxUold_, ami_.phi);
            deviceCopy(ami_.phi, amiPhiOld_);
        }
        // ...and on a MOVING mesh the old flux fvc::ddtCorr wants is not phi.oldTime() at all.
        // pimpleFoam passes fvc::ddtCorr(U, phi, Uf), which takes the Uf form whenever the mesh is
        // dynamic, and that form reads
        //
        //     phiUf0 = mesh.Sf() & Uf.oldTime()          (EulerDdtScheme::fvcDdtUfCorr)
        //
        // -- the CURRENT face areas dotted into the face velocity stored at the previous time level. It
        // is also the denominator of the coupling coefficient, not phi.oldTime(), so both halves of the
        // correction come from it.
        //
        // These differ whenever Sf changes between the two levels. On a translating mesh they do not,
        // and phi.oldTime() + mesh.phi() reproduces phiUf0 to 2.7e-10 -- which is what brae used to do.
        // A cyclicACMI breaks that: the overlap mask rescales the coupled areas every step. Measured on
        // the moving oscillatingInletACMI2D, the shortcut was exact at step 1 and 5.1e-03 out by step 10,
        // all of it on the interface columns.
        if (ufActive_)
        {
            ++ufAgeCount_;
            for (int k = 0; k < 3; ++k)   // age Uf, as runTime++ ages every registered field
            {
                if (UfOldInt_[k].size()) { deviceCopy(UfOld2Int_[k], UfOldInt_[k]); deviceCopy(UfOld2Bnd_[k], UfOldBnd_[k]); }
                if (hasCyclic_ && UfOldCyc_[k].size())
                {
                    deviceCopy(UfOld2Cyc_[k], UfOldCyc_[k]);
                }
                deviceCopy(UfOldInt_[k], UfInt_[k]);
                deviceCopy(UfOldBnd_[k], UfBnd_[k]);
                if (hasAMI_)    deviceCopy(UfOldAmi_[k], UfAmi_[k]);
                if (hasCyclic_) deviceCopy(UfOldCyc_[k], UfCyc_[k]);
            }
            oldFluxesFromFaceVelocity();
            oldFluxIndex_ = timeIndex_;
        }
        // a backward restart's first step takes runTime.deltaT0() from setOldLevelsRestart (deltaT_ is still 0 there)
        deltaT0_ = (deltaT_ > scalar(0)) ? deltaT_ : restartDeltaT0_;
        deltaT_  = deltaT;
        if (stageDumpActive())
        {
            // the old levels this step's equations read, named by the time index (see moveMesh)
            const std::string at = "_t" + std::to_string(timeIndex_);
            stageDump("stage_adv_dt" + at, std::vector<scalar>{deltaT_, deltaT0_});
            stageDump("stage_adv_phiOld" + at, phiOldInt_);
            stageDump("stage_adv_Uoldx" + at, Uold_[0]);
            if (Uold2_[0].size())
            {
                stageDump("stage_adv_Uold2x" + at, Uold2_[0]);
            }
            if (phiOld2Int_.size())
            {
                stageDump("stage_adv_phiOld2" + at, phiOld2Int_);
            }
            if (ufActive_)
            {
                stageDump("stage_adv_UfOldx" + at, UfOldInt_[0]);
                if (UfOld2Int_[0].size())
                {
                    stageDump("stage_adv_UfOld2x" + at, UfOld2Int_[0]);
                }
            }
        }
    }

    // One PIMPLE time step -- the transient counterpart of step(): the SAME three composable phases re-orchestrated under
    // outer (momentum<->pressure<->turbulence) + inner (pressure) corrector loops, with fvm::ddt(U) folded into the
    // predictor (active once setDdtScheme() set ddtScheme_ != steadyState). The momentum matrix is re-assembled each
    // outer corrector from the latest U/phi, exactly as OF's while(pimple.loop()) re-forms UEqn.
    void DeviceSimpleSolver::setCompressible(
        const ThermoCoeffs& tc,
        const RhoSimpleControls& rc,
        DeviceBoundary dbHe)
    {
        // A cyclicAMI or cyclicACMI pair takes what the cyclic pair takes, through the AMI's interpolation: the start flux
        // linearInterpolate(rho*U) & Sf (revalidateAfterThermo, compressibleCreatePhi.H), phiHbyA = interpolate(rho)*flux(HbyA)
        // (pEqn.H:8), rhorAUf = interpolate(rho*rAU) in the laplacian and its non-orthogonal flux (pEqn.H:2), and the
        // energy equation's div(phi,he), laplacian(alphaEff,he), div(phi,Ekp) and bounded terms (EEqn.H:6-12) across it.
        // `transonic yes` across a cyclic or AMI pair: phid and the phiHbyA subtraction are formed on internal and boundary
        // faces only, so the pair's phiHbyA would keep its whole mass flux and fvm::div(phid, p) have no coefficient across it
        // (pEqn.H:14-31, pcEqn.H:18-37)
        if ((hasCyclic_ || hasAMI_) && ctl_.transonic)
        {
            throw std::runtime_error("brae: rhoSimpleFoam `transonic yes` across a cyclic, cyclicAMI or cyclicACMI interface: phid "
                                     "and the transonic phiHbyA are not formed on the pair's faces; refused rather than run the "
                                     "pair subsonic");
        }
        // a fan's and a porousBafflePressure's jump divide the pair's mass flux by rho's patch value on the owner side
        // (fanFvPatchFields.C:60-64, porousBafflePressureFvPatchField.C:141-144), and the porous jump is multiplied by it on a
        // pressure in Pa (:174-180) with nu = mu_b/rho_b (CompressibleTurbulenceModel.H:127-131). That patch value is the
        // coupled evaluate of the registered rho's cells once rho.relax() has run (jumpPairRho), which it does whenever
        // relaxationFactors/fields names rho or a default: its result re-evaluates the pair from the relaxed cells
        // (GeometricField.C:1094, GeometricFieldFunctions.C:99, coupledFvPatchField.H:198-204). MEASURED on the bc rows' fan
        // (rhoSimpleFoam, rho 1): the rho_b OpenFOAM's written jump and phi imply at iterations 10 and 20 is that evaluate
        // of the previous iteration's written rho to 5.8e-16 (local v2412 runs). Without such an entry `rho = thermo.rho()`
        // copies thermo's rho(p_b, T_b) on the pair, a state this path does not keep; a liquid's rho_b and a Sutherland mu_b
        // on the pair are not formed here either. Each is refused by name.
        // pressurePIDControlInletVelocity under the mass flux: its density is the patch's `rho` (.C:240-247), the
        // registered rho here (updatePIDControlU). Its default `none` is a failed lookup in OpenFOAM (.C:140, :244), any
        // other name a field this path does not keep on the patch
        for (const PidControlU& e : pidU_)
        {
            if (e.c.rhoName != "rho")
            {
                throw std::runtime_error("brae: rhoSimpleFoam: U patch '" + e.name + "' (pressurePIDControlInletVelocity) "
                                         "names rho `" + e.c.rhoName + "`; under the mass flux the controller reads that "
                                         "field's patch values (pressurePIDControlInletVelocityFvPatchVectorField.C:240-247), "
                                         "and this solver forms the registered `rho` only"
                                         + std::string(e.c.rhoName == "none" ? " (OpenFOAM fails the lookup of `none`)"
                                                                               : "")
                                         + ".");
            }
        }
        for (const FanPair& f : fanPairs_)
        {
            if (!f.isFan && f.spec.kind != JumpCyclicSpec::Kind::Porous)
            {
                continue;
            }
            const std::string what = std::string("brae: rhoSimpleFoam: ") + (f.isFan ? "fan" : "porousBafflePressure")
                                   + " on patch '" + fvp_[static_cast<std::size_t>(f.ownPatch)].name + "' ";
            if (!tc.rhoFieldRelaxed)
            {
                throw std::runtime_error(what + "divides the pair's mass flux by rho's patch value there, which with no "
                                         "relaxationFactors/fields entry for rho (nor a default) is thermo's rho(p_b, T_b) "
                                         "on the pair (pEqn.H:105, heRhoThermo.C:102-140); this path keeps the coupled "
                                         "evaluate rho.relax() leaves. Refused.");
            }
            if (tc.model != ThermoModel::perfectGas)
            {
                throw std::runtime_error(what + "reads rho's patch value on the pair, which starts as thermo's rho(p_b, T_b) "
                                         "there; this path forms it for perfectGas only. Refused.");
            }
            if (f.spec.kind == JumpCyclicSpec::Kind::Porous && tc.sutherland)
            {
                throw std::runtime_error(what + "reads nu = mu_b/rho_b on the pair (porousBafflePressureFvPatchField.C:152-169), "
                                         "and a Sutherland mu_b is thermo's mu(T_b) there, which this path does not form. "
                                         "Refused.");
            }
        }
        // swirlFanVelocity under the mass flux divides deltaP by rho's patch value on the owner side
        // (swirlFanVelocityFvPatchField.C:55-58), read at the momentum assembly (the coupled evaluate rho.relax() leaves)
        // and at pcEqn.H's U.correctBoundaryConditions() (heRhoThermo's rho(p_b, T_b), copied by pcEqn.H:1); swirlPairRho
        // forms those two and refuses the rest. MEASURED on the bc_rows swirl baffle (local OpenFOAM v2412): under
        // pEqn.H (`consistent no`) with no p field relaxation OpenFOAM's own run stops before iteration 20, and with one
        // the pair is refused at construction, so that branch has no gate
        for (const SwirlPair& s : swirlPairs_)
        {
            const std::string what = "brae: rhoSimpleFoam: swirlFanVelocity on patch '"
                                   + fvp_[static_cast<std::size_t>(s.ownPatch)].name + "' ";
            if (s.spec.rhoName != "rho")
            {
                throw std::runtime_error(what + "names `rho " + s.spec.rhoName + "`; under the mass flux it divides deltaP "
                                         "by that field's patch values (swirlFanVelocityFvPatchField.C:55-58), and this "
                                         "solver forms the registered `rho` only. Refused.");
            }
            if (!tc.rhoFieldRelaxed)
            {
                throw std::runtime_error(what + "divides deltaP by rho's patch value on the pair, which with no "
                                         "relaxationFactors/fields entry for rho (nor a default) is thermo's rho(p_b, T_b) "
                                         "at the momentum assembly too (pEqn.H:105, heRhoThermo.C:102-140); this path keeps "
                                         "the coupled evaluate rho.relax() leaves there. Refused.");
            }
            if (tc.model != ThermoModel::perfectGas || !tc.rhoThermoType)
            {
                throw std::runtime_error(what + "reads rho's patch value on the pair after pcEqn.H:1's rho = thermo.rho(), "
                                         "which this path forms for heRhoThermo with a perfectGas only (rho_ = p_b/(R T_b), "
                                         "heRhoThermo.C:102-140). Refused.");
            }
            if (!ctl_.consistent)
            {
                throw std::runtime_error(what + "under SIMPLE (`consistent no`): pEqn.H leaves rho's pair as the previous "
                                         "iteration's relaxed evaluate at U.correctBoundaryConditions(), a branch with no "
                                         "gate (the swirl needs p unrelaxed, and OpenFOAM's own SIMPLE run of the bc_rows "
                                         "baffle without a p field relaxation stops). Only SIMPLEC (`consistent yes`) is "
                                         "ported. Refused.");
            }
        }
        tc_ = tc;
        rc_ = rc;
        dbHe_ = std::move(dbHe);
        th_.allocate(dm_.nCells);
        compressible_ = true;
        // fixedFluxPressure: correctPressureVelocity runs rhoSimpleFoam's constrainPressure, rho-weighted
        // (constrainPressureGradients), where it refused the patch here before.
    }

    // OpenFOAM's thermo is built on T's patch values as read: heThermo::init puts he(p_b, T_b) on he's patches
    // (heThermo.C:58-93, :79) and heRhoThermo::calculate (heRhoThermo.C:34-150, called at :159) inverts it back to T_b and
    // forms psi_b, rho_b, mu_b and alpha_b from it, so createFields' rho and validate()'s alphat_b (rho_b nut_b/Prt) take the
    // file's value on a held patch. The first EEqn assembly evaluates T there (gradientEnergyFvPatchScalarField.C:109,
    // mixedEnergyFvPatchScalarField.C:118) and sets he's coefficients from it; he's value stands until the EEqn solve
    // evaluates he, after which thermo.correct() takes T_b from it. The energy boundary's coefficients are T's, converted,
    // from the start: nothing reads them before that assembly
    void DeviceSimpleSolver::holdEnergyStart(
        const std::vector<label>& idx,
        const std::vector<scalar>& heHeld)
    {
        if (idx.empty())
        {
            return;
        }
        const std::size_t n = static_cast<std::size_t>(dbHe_.n);
        if (!compressible_ || idx.size() != heHeld.size() || dbHe_.ioStored.size() != n || dbHe_.ioFresh.size() != n)
        {
            throw std::runtime_error("brae: holdEnergyStart before setCompressible, or with faces off the energy boundary");
        }
        std::vector<scalar> st = dbHe_.ioStored.host();
        std::vector<label> fr = dbHe_.ioFresh.host();
        for (std::size_t i = 0; i < idx.size(); ++i)
        {
            const std::size_t j = static_cast<std::size_t>(idx[i]);
            if (j >= n)
            {
                throw std::runtime_error("brae: holdEnergyStart was handed a face off the energy boundary");
            }
            st[j] = heHeld[i];
            fr[j] = 1;
        }
        dbHe_.ioStored.copyFrom(st);
        dbHe_.ioFresh.copyFrom(fr);
        heldEnergyIdx_ = idx;
    }

    void DeviceSimpleSolver::setHeldEnergyFresh(label fresh)
    {
        if (heldEnergyIdx_.empty())
        {
            return;
        }
        std::vector<label> fr = dbHe_.ioFresh.host();
        for (const label j : heldEnergyIdx_)
        {
            fr[static_cast<std::size_t>(j)] = fresh;
        }
        dbHe_.ioFresh.copyFrom(fr);
    }

    DeviceSolverPerf DeviceSimpleSolver::solvePassiveScalar(
        DeviceBuffer<scalar>& field,
        DeviceBoundary& db,
        const char* fieldName,
        const DeviceBuffer<scalar>& D,
        const PassiveScalarSolve& ps,
        bool   schemeBounded,
        bool   schemeLimited,
        bool   schemeLinearUpwind,
        scalar schemeTwoByk,
        bool   schemeNonOrth,
        DeviceBuffer<scalar>* old,
        DeviceBuffer<scalar>* old2,
        DeviceBuffer<scalar>* ddt0)
    {
        const int nC = dm_.nCells;
        if (static_cast<int>(field.size()) != nC)
        {
            return DeviceSolverPerf{};
        }

        // The bounded-convection correction term needs div(phi); build it the same way every other
        // caller of deviceSolveScalarTransport does.
        DeviceBuffer<scalar> divPhi;
        deviceFaceDivSource(dm_, phiInt_, divPhi);
        // inletOutlet / outletInlet: switched on the flux's sign at the assembly, as OpenFOAM's updateCoeffs does
        // (inletOutletFvPatchField.C:114-127)
        if (ps.switchInletOutlet)
        {
            deviceUpdateInletOutlet(db, phiBnd_);
        }

        // fvm::ddt(s), from the solver's own time scheme. Old levels are advanced HERE, with the same
        // two-level rule advanceTime() uses: backward needs the coefft00 term and CrankNicolson the ddt0
        // recurrence, so both carry t-2; Euler does not.
        // A TRANSIENT solver whose deltaT_ is still 0 has not advanced yet: this solver learns deltaT
        // inside advanceTime(), and a functionObject fires BEFORE the first one. Solving here would drop
        // fvm::ddt(s) and solve a STEADY convection-diffusion problem instead -- not an approximation of
        // the transient one but a different, badly-conditioned equation, whose error then persists in
        // the field. Measured on pitzDaily: a tracer bounded by 1.0 reached 6.32. Skipping this single
        // step leaves the tracer at its initial value for one step, which is strictly smaller error.
        if (old && ddtScheme_ != DdtScheme::steadyState && deltaT_ <= scalar(0))
        {
            return DeviceSolverPerf{};
        }

        ScalarDdt sDdt{};
        if (old && ddtScheme_ != DdtScheme::steadyState)
        {
            const bool cn  = (ddtScheme_ == DdtScheme::CrankNicolson);
            const bool two = (ddtScheme_ == DdtScheme::backward) || cn;
            // the execute's first solve only: OpenFOAM stores s.oldTime() once in a time index, so the nCorr loop's
            // later solves take the same levels
            if (ps.advanceOld)
            {
                if (old->size() != static_cast<std::size_t>(nC))
                {
                    old->resize(nC);
                    deviceCopy(*old, field);
                }
                if (two && old2)
                {
                    if (old2->size() != static_cast<std::size_t>(nC))
                    {
                        old2->resize(nC);
                    }
                    deviceCopy(*old2, *old);       // t-2 <- t-1
                }
                deviceCopy(*old, field);           // t-1 <- current
            }
            const DdtCoeffs ddtc = ddtCoeffs(ddtScheme_, deltaT_, deltaT0_, ocCoeff_, cnWarm_);
            sDdt = ScalarDdt{ ddtc, old,
                              (two && old2 && old2->size()) ? old2 : nullptr,
                              (ddtc.cn && ddt0) ? ddt0 : nullptr,
                              oldVolumes(), oldOldVolumes() };
        }

        // grad(<field>) under its own gradSchemes entry, from the field as this solve finds it: what limitedLinear's
        // limiter (LimitedScheme.C:54) and the corrected laplacian (correctedSnGrad.C:52-55) take. Null: the
        // transport's own Gauss linear, which is what every tracer took before.
        DeviceBuffer<scalar> fgx;
        DeviceBuffer<scalar> fgy;
        DeviceBuffer<scalar> fgz;
        if (ps.ownGrad)
        {
            DeviceBuffer<scalar> bv;
            deviceBCValue(db, field, bv);
            deviceGradOf(dm_, field, bv, ps.leastSquares, ps.cellLimitK, fgx, fgy, fgz, hasCyclic_ ? &cyc_ : nullptr);
        }

        // Three process-wide settings belong to other fields: simpleFoam's colour rule (U and the turbulence fields only;
        // a tracer's smoothSolver keeps OpenFOAM's order), and the turbulence fields' preconditioner and
        // Neumann degree (a tracer's Krylov solve takes its own entry's DILU, or Jacobi). Held aside for this solve and
        // put back after it, the control's solve excepted, which took the turbulence fields' as before.
        const TurbColourRule savedRule = turbColourRule();
        const DeviceDilu* savedPrecon = turbPrecon();
        const int savedPolyDeg = turbPolyDeg();
        if (!ps.asBefore)
        {
            turbColourRule() = TurbColourRule{};
            turbPrecon() = nullptr;
            turbPolyDeg() = 1;
        }
        const ScalarStopRule stop = ps.asBefore ? ScalarStopRule{ps.keyTol, ctl_.keRelTol(), kUnreadEntryMaxIter, 0} : ps.stop;
        const bool gs = ps.asBefore ? false : ps.gs;
        const int checkEvery = ps.asBefore ? ctl_.bicgCheckEvery : 1;

        // No reaction: a passive scalar has no source. OF's fvOptions_(rho, s) is not applied -- brae
        // refuses unsupported fvOptions at start-up, so there is nothing here to drop silently.
        deviceSolveScalarTransport(
            dm_, db, field, fieldName, D, phiInt_, phiBnd_, divPhi,
            schemeBounded, schemeLimited, schemeLinearUpwind, schemeNonOrth, schemeTwoByk,
            ps.relax, stop, checkEvery, gs,
            [](DeviceBuffer<scalar>&, DeviceBuffer<scalar>&){},   // passive: no reaction
            nullptr, nullptr,
            hasAMI_ ? &ami_ : nullptr, hasCyclic_ ? &cyc_ : nullptr,
            sDdt,                 // steady -> default-constructed, so fvm::ddt(s) drops out
            nullptr, scalar(0),
            false,                // OF's scalarTransport does NOT bound; a tracer is not positive-definite
            nullptr, nullptr,                     // fvoSetMask, fvoSetVal
            nullptr, nullptr, nullptr, nullptr,   // limField, limGradX/Y/Z: the field's own
            ps.asBefore ? nullptr : ps.precon,
            ps.asBefore ? 1 : ps.nSweeps,
            ps.asBefore ? true : ps.gsSymmetric,
            scalar(1e-15),        // boundFloor, unread: the field is not bounded
            scalar(0),            // fieldGradLimitK: a cellLimited grad(<field>) comes in through ownGrad
            nullptr,              // storedBnd
            scalar(1),            // lapLimit: a `limited corrected` tracer laplacian is refused (requireUncappedLaplacian)
            ps.ownGrad ? &fgx : nullptr,
            ps.ownGrad ? &fgy : nullptr,
            ps.ownGrad ? &fgz : nullptr);
        turbColourRule() = savedRule;
        turbPrecon() = savedPrecon;
        turbPolyDeg() = savedPolyDeg;

        // the solve's record, taken off the store the turbulence report prints from
        DeviceSolverPerf perf{};
        if (!turbStore().empty() && turbStore().back().field == fieldName)
        {
            perf = turbStore().back().perf;
            turbStore().pop_back();
        }
        return perf;
    }

    void DeviceSimpleSolver::setAlphatPrt(const std::vector<scalar>& prtFace)
    {
        if (!prtFace.empty()) prtBnd_.copyFrom(prtFace);
    }

    void DeviceSimpleSolver::setAlphatThermal(
        const std::vector<label>& kind,
        const std::vector<AlphatJayatillekeCase>& jay,
        const std::vector<scalar>& convL,
        const std::vector<scalar>& alphatRead)
    {
        const std::size_t n = static_cast<std::size_t>(dbHe_.n);
        if (!compressible_ || kind.size() != n || jay.size() != n || convL.size() != n || alphatRead.size() != n)
        {
            throw std::runtime_error("brae: alphat's thermal conditions are set per boundary face of the compressible solver; "
                                     "the driver handed a different number of faces.");
        }
        // alpha_w is the thermo's alphahe on the patch and Cp_w its Cp(p_w, T_w): this path forms both for the gas, as
        // deviceAlphaEffBoundary does, and not for the liquid's correlations
        if (tc_.model == ThermoModel::liquidH2O)
        {
            throw std::runtime_error("brae: compressible::alphatJayatillekeWallFunction and convectiveHeatTransfer on alphat "
                                     "with a liquid's thermo: this driver forms their alpha_w and Cp_w for a perfect gas only. "
                                     "Refused.");
        }
        alphatThermal_.copyFrom(kind);
        alphatJay_.copyFrom(jay);
        alphatConvL_.copyFrom(convL);
        alphatThermalB_.copyFrom(alphatRead);
        anyAlphatThermal_ = true;
        alphatThermalValidated_ = false;
    }

    namespace
    {

    // alphat's thermal conditions on their faces (alphatThermalFaceValue, the law rhoCentralFoam's closure runs too), from
    // alphat's patch value as it stands: both laws lag it. alpha_w = transport alpha of mu_w and CpByCpv, as
    // deviceAlphaEffBoundary forms alphaEff(patchi) (heThermo.C:880-898); he's snGrad deltaCoeffs*(he_w - he_c), a
    // fixedValue's (fvPatchField::snGrad)
    __global__ void alphatThermalLegacyK(
        int n,
        ThermoCoeffs c,
        const label* __restrict__ kind,
        const AlphatJayatillekeCase* __restrict__ jay,
        const scalar* __restrict__ convL,
        const label* __restrict__ cell,
        const scalar* __restrict__ yW,
        const scalar* __restrict__ dcU,
        const scalar* __restrict__ k,
        const scalar* __restrict__ Ux,
        const scalar* __restrict__ Uy,
        const scalar* __restrict__ Uz,
        const scalar* __restrict__ Ubx,
        const scalar* __restrict__ Uby,
        const scalar* __restrict__ Ubz,
        const scalar* __restrict__ rhoB,
        const scalar* __restrict__ muB,
        const scalar* __restrict__ nuB,
        const scalar* __restrict__ nutB,
        const scalar* __restrict__ TB,
        const scalar* __restrict__ dcHe,
        const scalar* __restrict__ heB,
        const scalar* __restrict__ he,
        int control,
        scalar* __restrict__ alphatB)
    {
        const int i = blockIdx.x*blockDim.x + threadIdx.x;
        if (i >= n || !kind[i]) return;
        const int cl = cell[i];
        alphatB[i] = alphatThermalFaceValue(
            kind[i],
            jay[i],
            convL[i],
            Ux[cl],
            Uy[cl],
            Uz[cl],
            Ubx[i],
            Uby[i],
            Ubz[i],
            dcU[i],
            yW[i],
            k[cl],
            rhoB[i],
            muB[i],
            nuB[i],
            nutB[i],
            transportAlpha(muB[i], c),
            thermoCpByCpv(c),
            thermoCpOf(scalar(0), TB[i], c),
            dcHe[i]*(heB[i] - he[cl]),
            alphatB[i],
            control);
    }

    // alphaEff(patchi) = CpByCpv*(alpha_w + alphat_w) on the thermal conditions' faces, alphat_w their own value
    __global__ void alphaEffThermalK(
        int n,
        ThermoCoeffs c,
        const label* __restrict__ kind,
        const scalar* __restrict__ muB,
        const scalar* __restrict__ alphatB,
        scalar* __restrict__ alphaEffB)
    {
        const int i = blockIdx.x*blockDim.x + threadIdx.x;
        if (i >= n || !kind[i]) return;
        alphaEffB[i] = thermoCpByCpv(c)*(transportAlpha(muB[i], c) + alphatB[i]);
    }

    } // namespace

    // EddyDiffusivity::correctNut's alphat_.correctBoundaryConditions() (EddyDiffusivity.C:37-40) on the thermal conditions:
    // compressible::alphatJayatillekeWallFunction (alphatJayatillekeWallFunctionFvPatchScalarField.C:220-324) and
    // convectiveHeatTransfer (convectiveHeatTransferFvPatchScalarField.C:106-158), on the fields as they stand: rho_w the
    // turbulence model's rho (turbulenceRhoBnd), mu_w and nu_w the last thermo correct's, nut_w the patch nut correctNut
    // has just made (nutBndAll_), k, U and he as the step left them. CONTROLS, deliberately wrong:
    // BRAE_CONTROL_ALPHAT_JAYATILLEKE_AS_WALL_FUNCTION=1 runs alphatWallFunction's rho_w*nut_w/Prt on the Jayatilleke faces;
    // BRAE_CONTROL_CONVECTIVE_HTC_FROZEN=1 holds the convectiveHeatTransfer faces at the file's value
    void DeviceSimpleSolver::updateAlphatThermal()
    {
        if (!anyAlphatThermal_) return;
        const int n = dbHe_.n;
        const DeviceBuffer<scalar>& rhoB = turbulenceRhoBnd();
        const std::size_t nb = static_cast<std::size_t>(n);
        if (rhoB.size() != nb || muBnd_.size() != nb || nuWallBnd_.size() != nb || nutBndAll_.size() != nb
            || TBnd_.size() != nb || bndY_.size() != nb || dbU_.comp[0].n != n || !dk_.size())
        {
            throw std::runtime_error("brae: alphat's thermal conditions read rho, mu, nu, nut, T and y on every boundary face "
                                     "and k in the cells; this solver holds them on a different set of faces.");
        }
        static const bool jayCtl = std::getenv("BRAE_CONTROL_ALPHAT_JAYATILLEKE_AS_WALL_FUNCTION") != nullptr;
        static const bool convCtl = std::getenv("BRAE_CONTROL_CONVECTIVE_HTC_FROZEN") != nullptr;
        static bool said = false;
        if ((jayCtl || convCtl) && !said)
        {
            std::printf("  *** CONTROL MODE: alphat's %s. This run is deliberately wrong. ***\n",
                        jayCtl ? "Jayatilleke wall function runs as alphatWallFunction"
                               : "convectiveHeatTransfer holds its file value");
            said = true;
        }
        DeviceBuffer<scalar> uB[3];
        for (int k = 0; k < 3; ++k)
        {
            deviceBCValue(dbU_.comp[k], Uk_[k], uB[k]);
        }
        DeviceBuffer<scalar> heB;
        deviceBCValue(dbHe_, th_.he, heB);
        alphatThermalLegacyK<<<nBlocks(n), TPB>>>(
            n,
            tc_,
            alphatThermal_.data(),
            alphatJay_.data(),
            alphatConvL_.data(),
            dbHe_.faceCell.data(),
            bndY_.data(),
            dbU_.comp[0].deltaCoeffs.data(),
            dk_.data(),
            Uk_[0].data(),
            Uk_[1].data(),
            Uk_[2].data(),
            uB[0].data(),
            uB[1].data(),
            uB[2].data(),
            rhoB.data(),
            muBnd_.data(),
            nuWallBnd_.data(),
            nutBndAll_.data(),
            TBnd_.data(),
            dbHe_.deltaCoeffs.data(),
            heB.data(),
            th_.he.data(),
            jayCtl ? alphatThermalControlJayatillekeAsWallFunction
                   : (convCtl ? alphatThermalControlConvectiveFrozen : alphatThermalControlNone),
            alphatThermalB_.data());
        cudaCheck(cudaGetLastError(), "alphat thermal conditions");
    }

    void DeviceSimpleSolver::alphaEffThermalPatches(DeviceBuffer<scalar>& alphaEffBnd) const
    {
        if (!anyAlphatThermal_) return;
        const int n = dbHe_.n;
        if (alphaEffBnd.size() != static_cast<std::size_t>(n) || muBnd_.size() != static_cast<std::size_t>(n))
        {
            throw std::runtime_error("brae: alphaEff on alphat's thermal conditions is formed on every boundary face; the "
                                     "energy equation's patch diffusivity has a different size.");
        }
        alphaEffThermalK<<<nBlocks(n), TPB>>>(
            n,
            tc_,
            alphatThermal_.data(),
            muBnd_.data(),
            alphatThermalB_.data(),
            alphaEffBnd.data());
        cudaCheck(cudaGetLastError(), "alphaEff on alphat's thermal conditions");
    }

    namespace
    {

    // The registry an `expression` PatchFunction1 on T reads on this driver, holding what OpenFOAM's EEqn holds when
    // fixedEnergy::updateCoeffs calls Tw.evaluate() (fixedEnergyFvPatchScalarField.C:105-109): T's cells as the last
    // thermo.correct() left them; T's patch value as the last evaluation set it (the file `value` at the first, which
    // the dictionary constructor does not evaluate: uniformFixedValueFvPatchField.C:57-75); U's cells straight out of
    // the momentum predictor. snGrad(T) is fixedValue's deltaCoeffs*(T_b - T_c), as the OF-mirror's context takes it
    // (rhoSimpleFoam.cu). Any other name, U's patch value included, is refused by name: this driver does not hold it
    // at the point OpenFOAM reads it, and reading another field in its place is the substitution the refusal prevents.
    class DefaultPathTExprContext : public PatchExprContext
    {
    public:
        DefaultPathTExprContext(
            scalar time,
            scalar deltaT,
            const FvPatch& fvp,
            const std::string& origin,
            std::vector<scalar> Tw,
            std::vector<scalar> Tc,
            std::vector<vector> Uc)
            : time_(time),
              deltaT_(deltaT),
              fvp_(fvp),
              origin_(origin),
              Tw_(std::move(Tw)),
              Tc_(std::move(Tc)),
              Uc_(std::move(Uc))
        {}
        scalar timeValue() const override { return time_; }
        scalar deltaT() const override { return deltaT_; }
        bool scalarPatchValue(
            const std::string& name,
            std::vector<scalar>& out) const override
        {
            if (!carriedScalar(name, "the patch value")) return false;
            out = Tw_;
            return true;
        }
        bool scalarPatchInternal(
            const std::string& name,
            std::vector<scalar>& out) const override
        {
            if (!carriedScalar(name, "internalField()")) return false;
            out = Tc_;
            return true;
        }
        bool scalarPatchSnGrad(
            const std::string& name,
            std::vector<scalar>& out) const override
        {
            if (name == "U") refuse("snGrad(U)");
            if (!carriedScalar(name, "snGrad()")) return false;
            out.resize(Tw_.size());
            for (std::size_t i = 0; i < out.size(); ++i)
            {
                out[i] = fvp_.deltaCoeffs[i] * (Tw_[i] - Tc_[i]);
            }
            return true;
        }
        bool vectorPatchValue(
            const std::string& name,
            std::vector<vector>& /*out*/) const override
        {
            if (name == "U") refuse("U's patch value");
            return false;
        }
        bool vectorPatchInternal(
            const std::string& name,
            std::vector<vector>& out) const override
        {
            if (name != "U") return false;
            out = Uc_;
            return true;
        }
        std::string registeredNames() const override { return "T, internalField(U)"; }
    private:
        // T is served; U falls through to the vector accessors; any other name is refused here, by name.
        bool carriedScalar(
            const std::string& name,
            const char* what) const
        {
            if (name != "T" && name != "U") refuse("`" + name + "` (" + what + ")");
            return name == "T";
        }
        [[noreturn]] void refuse(const std::string& what) const
        {
            throw std::runtime_error(
                "brae: " + origin_ + ": the expression reads " + what + ", which rhoSimpleFoam's default device path "
                "does not register for an expression (it carries T -- value, internalField, snGrad -- and "
                "internalField(U)). Refusing rather than substituting; BRAE_RHOSIMPLEFOAM_MIRROR=1 registers p, rho, "
                "the energy, k, epsilon, nut and alphat too.");
        }
        scalar              time_;
        scalar              deltaT_;
        const FvPatch&      fvp_;
        std::string         origin_;
        std::vector<scalar> Tw_;
        std::vector<scalar> Tc_;
        std::vector<vector> Uc_;
    };

    } // namespace

    void DeviceSimpleSolver::setTExpressions(const std::vector<TExpressionPatch>& patches)
    {
        tExpr_.clear();
        tExprFaceCells_.clear();
        if (patches.empty()) return;
        const std::size_t nB = static_cast<std::size_t>(dbHe_.n);
        if (!compressible_
            || TFixMask_.size() != nB
            || TFixBnd_.size() != nB
            || dbHe_.refValue.size() != nB
            || dbHe_.bcType.size() != nB)
        {
            throw std::runtime_error("brae: an `expression` uniformValue on T needs the fixed-value T faces "
                                     "(setFixedBoundaryT) and the energy boundary (setCompressible) before it is bound.");
        }
        const std::vector<label> fixed = TFixMask_.host();
        const std::vector<label> heType = dbHe_.bcType.host();
        for (const TExpressionPatch& e : patches)
        {
            if (!e.fvp || !e.fn) throw std::runtime_error("brae: an `expression` uniformValue on T bound without its patch.");
            const std::size_t first = static_cast<std::size_t>(e.bndOffset);
            const std::size_t n = static_cast<std::size_t>(e.fvp->size);
            if (first + n > nB)
            {
                throw std::runtime_error("brae: T patch '" + e.fvp->name + "': its `expression` faces fall outside the "
                                         "device boundary arrays.");
            }
            // The evaluation writes TFixBnd_ and dbHe_.refValue, which only a fixed-value face reads.
            for (std::size_t i = first; i < first + n; ++i)
            {
                if (!fixed[i] || heType[i] != 1)
                {
                    throw std::runtime_error("brae: T patch '" + e.fvp->name + "': an `expression` uniformValue on a face "
                                             "this driver does not hold as a fixed-value T and energy face.");
                }
            }
            DeviceBuffer<label> faceCells;
            faceCells.copyFrom(e.fvp->faceCells);
            tExpr_.push_back(e);
            tExprFaceCells_.push_back(std::move(faceCells));
        }
    }

    void DeviceSimpleSolver::setTTables(const std::vector<TTablePatch>& patches)
    {
        tTable_.clear();
        if (patches.empty()) return;
        const std::size_t nB = static_cast<std::size_t>(dbHe_.n);
        if (!compressible_
            || TFixMask_.size() != nB
            || TFixBnd_.size() != nB
            || dbHe_.refValue.size() != nB
            || dbHe_.bcType.size() != nB)
        {
            throw std::runtime_error("brae: a `table` uniformValue on T needs the fixed-value T faces "
                                     "(setFixedBoundaryT) and the energy boundary (setCompressible) before it is bound.");
        }
        const std::vector<label> fixed = TFixMask_.host();
        const std::vector<label> heType = dbHe_.bcType.host();
        for (const TTablePatch& e : patches)
        {
            const std::size_t first = static_cast<std::size_t>(e.bndOffset);
            const std::size_t n = static_cast<std::size_t>(e.nFaces);
            if (first + n > nB)
            {
                throw std::runtime_error("brae: a `table` uniformValue on T: its faces fall outside the device boundary arrays.");
            }
            // The evaluation writes TFixBnd_ and dbHe_.refValue, which only a fixed-value face reads.
            for (std::size_t i = first; i < first + n; ++i)
            {
                if (!fixed[i] || heType[i] != 1)
                {
                    throw std::runtime_error("brae: a `table` uniformValue on T on a face this driver does not hold as a "
                                             "fixed-value T and energy face.");
                }
            }
            tTable_.push_back(e);
        }
    }

    void DeviceSimpleSolver::setThermalPatches(
        std::vector<ThermalPatch> patches,
        bool pPrevIterRegistered)
    {
        thermal_.clear();
        heImplicitOut_.resize(0);
        if (patches.empty())
        {
            return;
        }
        const ThermalPatch& first = patches.front();
        const std::string who = "brae: T patch '" + first.name + "' (" + first.type + "): ";
        const std::size_t nB = static_cast<std::size_t>(dbHe_.n);
        // the perfect gas's linear he(T) turns the coefficients into he's (mixedEnergyFvPatchScalarField.C:118-129); the
        // liquid's correlations are not carried for these conditions
        if (!compressible_ || tc_.model != ThermoModel::perfectGas)
        {
            throw std::runtime_error(who + "this driver carries the thermal conditions on a perfect gas (hConst) only.");
        }
        // kappaMethod lookup of a field other than T: the fields this solver registers by the EEqn's construction, whose
        // patch values updateThermalPatches hands in as the registry holds them there (unit VFUT). The registry there
        // (MEASURED, local OpenFOAM v2412 on the bc_rows rho fixture, kOmegaSST and heRhoThermo, objectRegistry debug at the
        // first update): T, e, p, rho, pPrevIter, rhoPrevIter, thermo:rho, thermo:psi, thermo:mu, thermo:alpha, alphat,
        // nut, k, omega. thermo:rho is a heRhoThermo's (rhoThermo.C:44-60; psiThermo has none), pPrevIter and rhoPrevIter
        // exist where the field is relaxed (solutionControlTemplates.C:36-50, solution.C:320-327), nut and alphat under a
        // turbulence model, k and omega under kOmegaSST. Every other name is refused here: OpenFOAM stops on a name it
        // does not register (temperatureCoupledBase.C:383-389), and another model's fields (epsilon, nuTilda, ...) are not
        // carried
        std::vector<std::string> carried = {"p", "rho", "thermo:psi", "thermo:mu", "thermo:alpha"};
        carried.push_back(tc_.internalEnergy ? "e" : "h");
        if (tc_.rhoThermoType)
        {
            carried.push_back("thermo:rho");
        }
        if (pPrevIterRegistered)
        {
            carried.push_back("pPrevIter");
        }
        if (tc_.rhoFieldRelaxed)
        {
            carried.push_back("rhoPrevIter");
        }
        if (ctl_.turbulent)
        {
            carried.push_back("nut");
            carried.push_back("alphat");
        }
        if (ctl_.modelName == "kOmegaSST")
        {
            carried.push_back("k");
            carried.push_back("omega");
        }
        checkThermalKappaLookup(patches, carried, "rhoSimpleFoam");
        bool needMixed = false;
        for (const ThermalPatch& tp : patches)
        {
            needMixed = needMixed || (tp.kind != ThermalPatchKind::totalTemperature
                                      && tp.kind != ThermalPatchKind::inletOutletTotalTemperature);
        }
        if (TFixMask_.size() != nB
            || TFixBnd_.size() != nB
            || dbHe_.bcType.size() != nB
            || dbHe_.refValue.size() != nB
            || dbHe_.deltaCoeffs.size() != nB
            || dbHe_.magSf.size() != nB
            || dbHe_.faceCell.size() != nB
            || (needMixed && (dbHe_.mixedMask.size() != nB
                              || dbHe_.valueFraction.size() != nB
                              || dbHe_.refGrad.size() != nB)))
        {
            throw std::runtime_error(who + "the thermal conditions need the fixed-value T faces (setFixedBoundaryT) and the "
                                     "energy boundary (setCompressible) before they are bound.");
        }
        const std::vector<label> heType = dbHe_.bcType.host();
        const std::vector<label> io = dbHe_.ioMask.size() == nB ? dbHe_.ioMask.host() : std::vector<label>(nB, 0);
        const std::vector<label> mixed = needMixed ? dbHe_.mixedMask.host() : std::vector<label>(nB, 0);
        const std::vector<label> fixed = TFixMask_.host();
        const std::vector<label> faceCell = dbHe_.faceCell.host();
        std::vector<label> cells;
        for (const ThermalPatch& tp : patches)
        {
            const std::size_t off = static_cast<std::size_t>(tp.bndOffset);
            const std::size_t n = static_cast<std::size_t>(tp.nFaces);
            if (off + n > nB)
            {
                throw std::runtime_error("brae: T patch '" + tp.name + "': its faces fall outside the device boundary arrays.");
            }
            for (std::size_t i = off; i < off + n; ++i)
            {
                bool held = false;
                if (tp.kind == ThermalPatchKind::totalTemperature)
                {
                    held = fixed[i] && heType[i] == 1 && !io[i];
                }
                else if (tp.kind == ThermalPatchKind::inletOutletTotalTemperature)
                {
                    held = io[i] != 0;
                }
                else
                {
                    held = heType[i] == 5 && mixed[i];
                }
                if (!held)
                {
                    throw std::runtime_error("brae: T patch '" + tp.name + "' (" + tp.type + "): a face this driver does not "
                                             "hold as the condition's base type in the energy boundary.");
                }
                cells.push_back(faceCell[i]);
            }
        }
        // ...and, after every patch's own, each coupled condition's neighbour's face cells in the neighbour patch's face
        // order, which its face map (nbrMap, nearestPatchFace) reads them by
        for (ThermalPatch& tp : patches)
        {
            if (!isCoupledThermalKind(tp.kind))
            {
                continue;
            }
            const std::size_t noff = static_cast<std::size_t>(tp.nbrOffset);
            const std::size_t nn = static_cast<std::size_t>(tp.nbrFaces);
            if (tp.nbrThermal < 0
                || static_cast<std::size_t>(tp.nbrThermal) >= patches.size()
                || noff + nn > nB
                || tp.nbrMap.size() != static_cast<std::size_t>(tp.nFaces))
            {
                throw std::runtime_error("brae: T patch '" + tp.name + "' (" + tp.type + "): the pair it samples was not "
                                         "resolved before the thermal conditions were bound.");
            }
            for (const label j : tp.nbrMap)
            {
                if (j < 0 || static_cast<std::size_t>(j) >= nn)
                {
                    throw std::runtime_error("brae: T patch '" + tp.name + "' (" + tp.type + "): its face map points "
                                             "outside the neighbour patch.");
                }
            }
            tp.nbrCellOff = static_cast<label>(cells.size());
            for (std::size_t j = noff; j < noff + nn; ++j)
            {
                cells.push_back(faceCell[j]);
            }
        }
        thermalFaceCells_.copyFrom(cells);
        // externalWallHeatFluxTemperature does not fix T's value (externalWallHeatFluxTemperatureFvPatchScalarField.H:
        // 255-258), so heRhoThermo::calculate inverts its T_b from the solved he_b (heRhoThermo.C:112-141) where every
        // other mixed T keeps the assembly's evaluate: its faces leave the mixed hold (holdInletOutletT). MEASURED on the
        // bc_rows rho fixture's power arm, iteration 1: OpenFOAM's T_b 353.237-353.382 across the patch (the solved cells
        // plus refGrad/deltaCoeffs), brae's held 353.1075 on every face (the start's uniform 300 plus the same), T top
        // 1.1e-03 off with T internal within 9.5e-13.
        // CONTROL BRAE_CONTROL_THERMAL_EWHF_HELD=1: those faces held as every other mixed T's
        static const bool ewhfHeld = std::getenv("BRAE_CONTROL_THERMAL_EWHF_HELD") != nullptr;
        if (needMixed)
        {
            std::vector<label> hold = mixed;
            for (const ThermalPatch& tp : patches)
            {
                if (tp.kind != ThermalPatchKind::externalPower
                    && tp.kind != ThermalPatchKind::externalFlux
                    && tp.kind != ThermalPatchKind::externalCoefficient)
                {
                    continue;
                }
                for (label i = 0; i < tp.nFaces && !ewhfHeld; ++i)
                {
                    hold[static_cast<std::size_t>(tp.bndOffset + i)] = 0;
                }
            }
            mixedHoldMask_.copyFrom(hold);
        }
        // useImplicit on turbulentTemperatureRadCoupledMixed (ThermalPatch::useImplicit, thermal_patch_fields.cuh has
        // OpenFOAM's chain): on this single-region solver the assembly adds no face, so the patch's faces leave the energy
        // matrix's boundary diagonal and source at the solve (fvScalarMatrix.C:189-214), after EEqn.relax() has read their
        // internal coefficients (fvMatrix.C:1102-1246); deviceSolveScalarTransport's implicitOut. MEASURED, local OpenFOAM
        // v2412 on the bc_rows rho fixture at iteration 20: 2.222e-03 from useImplicit false with both sides implicit,
        // 2.203e-03 with the master alone (k bottom).
        // CONTROL BRAE_CONTROL_USE_IMPLICIT_ASSEMBLY_OFF=1: the faces kept in the matrix, useImplicit false's form
        static const bool implicitOff = std::getenv("BRAE_CONTROL_USE_IMPLICIT_ASSEMBLY_OFF") != nullptr;
        std::vector<label> implicitOut(nB, 0);
        bool anyImplicit = false;
        for (const ThermalPatch& tp : patches)
        {
            if (!tp.useImplicit || implicitOff)
            {
                continue;
            }
            anyImplicit = true;
            for (label i = 0; i < tp.nFaces; ++i)
            {
                implicitOut[static_cast<std::size_t>(tp.bndOffset + i)] = 1;
            }
        }
        if (anyImplicit)
        {
            heImplicitOut_.copyFrom(implicitOut);
        }
        thermal_ = std::move(patches);
    }

    // The thermal conditions' updateCoeffs where rhoSimpleFoam runs them: the EEqn's fvMatrix constructor updates he's
    // patches (fvMatrix.C:396), and mixedEnergy::updateCoeffs evaluates T's patch first (Tw.evaluate(), mixedEnergyFvPatch
    // ScalarField.C:118), which runs the condition's updateCoeffs on what stands at that moment: the cells' T and T's patch
    // values of the last thermo.correct(), alpha_b of it and alphat_b of the last turbulence correct (kappaEff(patchi),
    // alphaEff(patchi)), the flux of the last pEqn, U's patch values after the momentum solve, psi_b of the last
    // thermo.correct(). mixedEnergy then takes refValue = he(p_b, Tw.refValue), refGrad = Cpv Tw.refGrad (+ deltaCoeffs (he(Tw)
    // - he(Tw on the face cells)), which is 0 for a single-specie mixture) and valueFraction (:120-129); fixedEnergy he(T_b)
    // (fixedEnergyFvPatchScalarField.C:105-109, setFixedPatchT). Nothing else in the iteration updates T's patches.
    // CONTROL BRAE_CONTROL_THERMAL_PATCHES_FROZEN=1: the coefficients the patches were built with, never updated.
    void DeviceSimpleSolver::updateThermalPatches(const DeviceBuffer<scalar>& alphaEffBnd, const DeviceBuffer<scalar>& rhoBnd)
    {
        if (thermal_.empty())
        {
            return;
        }
        static const bool frozen = std::getenv("BRAE_CONTROL_THERMAL_PATCHES_FROZEN") != nullptr;
        if (frozen)
        {
            return;
        }
        const std::size_t nB = static_cast<std::size_t>(dbHe_.n);
        if (alphaEffBnd.size() != nB || TBnd_.size() != nB || phiBnd_.size() != nB || rhoBnd.size() != nB
            || muBnd_.size() != nB)
        {
            throw std::runtime_error("brae: the thermal conditions on T need alphaEff's, T's, the flux's, rho's and mu's "
                                     "patch values on every boundary face.");
        }
        // a patch's run of the device boundary arrays on the host (a 2-D mesh's empty patches stay on the device)
        auto slice = [](const DeviceBuffer<scalar>& b, std::size_t off, std::size_t n)
        {
            std::vector<scalar> h(n);
            if (n)
            {
                cudaCheck(cudaMemcpy(h.data(), b.data() + off, n * sizeof(scalar), cudaMemcpyDeviceToHost),
                          "thermal patch slice D2H");
            }
            return h;
        };
        auto put = [](DeviceBuffer<scalar>& b, std::size_t off, const std::vector<scalar>& h)
        {
            if (!h.empty())
            {
                cudaCheck(cudaMemcpy(b.data() + off, h.data(), h.size() * sizeof(scalar), cudaMemcpyHostToDevice),
                          "thermal patch slice H2D");
            }
        };
        auto slice2 = [](const std::vector<scalar>& all, std::size_t off, std::size_t n)
        {
            return std::vector<scalar>(all.begin() + off, all.begin() + off + n);
        };
        DeviceBuffer<scalar> gathered;
        deviceGatherIndexed(th_.T, thermalFaceCells_, gathered);
        const std::vector<scalar> TcAll = gathered.host();
        bool needU = false;
        for (const ThermalPatch& tp : thermal_)
        {
            needU = needU || tp.kind == ThermalPatchKind::totalTemperature
                 || tp.kind == ThermalPatchKind::inletOutletTotalTemperature;
        }
        DeviceBuffer<scalar> ub[3];
        if (needU)
        {
            for (int k = 0; k < 3; ++k)
            {
                deviceBCValue(dbU_.comp[k], Uk_[k], ub[k]);
            }
        }
        const scalar Cpv = tc_.internalEnergy ? thermoCv(tc_) : tc_.Cp;
        // thermalInertia's thermo->rho(patchi) (turbulentTemperatureRadCoupledMixedFvPatchScalarField.C:591, :617), and
        // thermo:rho looked up: a heRhoThermo's rho_ boundary, which its last calculate() formed at the EEqn's
        // thermo.correct() of the iteration before from the p_b of that moment (rhoThermo.C:239-242, heRhoThermo.C:
        // 102-140; rhoBndEEqn_), the constructor's at this run's first iteration, p_b and T_b being the start's then
        // (rhoBnd_); a hePsiThermo's p_b psi_b at the current p_b (psiThermo.C:156-159; rhoBnd_)
        bool needRhoThermo = false;
        for (const ThermalPatch& tp : thermal_)
        {
            const bool look = tp.kappaMethod == ThermalKappaMethod::lookupField;
            needRhoThermo = needRhoThermo || tp.thermalInertia || (look && tp.kappaName == "thermo:rho");
        }
        const bool rhoThermoStored = tc_.rhoThermoType && rhoBndEEqn_.size() == nB;
        const DeviceBuffer<scalar>& rhoThermo = rhoThermoStored ? rhoBndEEqn_ : rhoBnd_;
        if (needRhoThermo && (!ofUpdatePoints_ || rhoThermo.size() != nB))
        {
            throw std::runtime_error("brae: thermalInertia and kappaMethod lookup of thermo:rho need the thermo's rho on every "
                                     "boundary face at OpenFOAM's update points; this run has neither.");
        }
        // kappaMethod lookup of a registered field (checkThermalKappaLookup's names), every boundary face's value as the
        // registry holds it at the EEqn's construction, formed once per name asked for. None of these moves in the pass
        // (only T's patches do, which lookup of T reads apart). OpenFOAM's iteration is UEqn, EEqn, pEqn, turbulence
        // ->correct() (rhoSimpleFoam.C:73-87), so at the EEqn:
        // - p: p_b as pEqn.H's p.relax() and pressureControl left it (pBoundary, what p is written with); pPrevIter is
        //   simpleControl::loop's copy of p at the iteration's top (simpleControl.C:157, solutionControlTemplates.C:36-53),
        //   which nothing has moved since;
        // - rho: the registered rho as pEqn.H's rho.relax() left it (rhoBnd), and rhoPrevIter its copy at the top;
        // - thermo:rho: rhoThermo above;
        // - thermo:psi, thermo:mu, thermo:alpha and e|h: what the last thermo.correct() formed from T_b (heRhoThermo.C:
        //   102-145, hePsiThermo.C:97-138): psi = 1/(R T_b) (perfectGas.H), mu (muBnd_), alphah(mu) (transportAlpha), and
        //   he itself, whose patch values the EEqn's solve left and T_b was inverted from (hConstTToHe of the T_b it gave,
        //   the pass's entry values);
        // - nut and alphat: the last correctNut's (nutBoundary, alphatBoundary: what each is written with);
        // - k and omega: the last kOmegaSST::correct()'s (kBoundary, epsBoundary).
        std::map<std::string, std::vector<scalar>> lookedUp;
        const std::vector<scalar> TbAll = TBnd_.host();
        auto lookupValues = [&](const std::string& name) -> const std::vector<scalar>&
        {
            auto hit = lookedUp.find(name);
            if (hit != lookedUp.end())
            {
                return hit->second;
            }
            std::vector<scalar> v;
            if (name == "p" || name == "pPrevIter")
            {
                v = pBoundary();
            }
            else if (name == "rho" || name == "rhoPrevIter")
            {
                v = rhoBnd.host();
            }
            else if (name == "thermo:rho")
            {
                v = rhoThermo.host();
            }
            else if (name == "thermo:psi")
            {
                v.resize(TbAll.size());
                for (std::size_t i = 0; i < v.size(); ++i)
                {
                    v[i] = 1.0/(tc_.R*TbAll[i]);
                }
            }
            else if (name == "thermo:mu" || name == "thermo:alpha")
            {
                v = muBnd_.host();
                if (name == "thermo:alpha")
                {
                    for (scalar& x : v)
                    {
                        x = transportAlpha(x, tc_);
                    }
                }
            }
            else if (name == (tc_.internalEnergy ? "e" : "h"))
            {
                v.resize(TbAll.size());
                for (std::size_t i = 0; i < v.size(); ++i)
                {
                    v[i] = hConstTToHe(TbAll[i], tc_);
                }
            }
            else if (name == "nut")
            {
                v = nutBoundary();
            }
            else if (name == "alphat")
            {
                v = alphatBoundary();
            }
            else if (name == "k")
            {
                v = kBoundary();
            }
            else if (name == "omega")
            {
                v = epsBoundary();
            }
            else
            {
                throw std::logic_error("brae: kappaMethod lookup of `" + name + "` passed the start-up check unhandled.");
            }
            if (v.size() != nB)
            {
                throw std::runtime_error("brae: kappaMethod lookup of `" + name + "` found no patch values on every boundary "
                                         "face at the energy's update.");
            }
            return lookedUp.emplace(name, std::move(v)).first->second;
        };
        std::size_t cellOff = 0;
        // each coupled patch's T as its evaluate in this assembly leaves it, for a later patch of the pair to read
        std::vector<std::vector<scalar>> evaluated(thermal_.size());
        for (std::size_t k = 0; k < thermal_.size(); ++k)
        {
            ThermalPatch& tp = thermal_[k];
            const std::size_t off = static_cast<std::size_t>(tp.bndOffset);
            const std::size_t n = static_cast<std::size_t>(tp.nFaces);
            const std::vector<scalar> Tb = slice(TBnd_, off, n);
            const std::vector<scalar> aEff = slice(alphaEffBnd, off, n);
            const std::vector<scalar> phi = slice(phiBnd_, off, n);
            const std::vector<scalar> dc = slice(dbHe_.deltaCoeffs, off, n);
            const std::vector<scalar> magSf = slice(dbHe_.magSf, off, n);
            // smoluchowskiJumpT's mu_b and rho_b: thermo:mu's patch values of the last thermo.correct(), and the solver's
            // registered rho as pEqn.H left it (the field lookupPatchField("rho") finds, the one alphat's update reads)
            std::vector<scalar> muB;
            std::vector<scalar> rhoB;
            if (tp.kind == ThermalPatchKind::smoluchowski)
            {
                muB = slice(muBnd_, off, n);
                rhoB = slice(rhoBnd, off, n);
            }
            const std::vector<scalar> Tc(TcAll.begin() + static_cast<std::ptrdiff_t>(cellOff),
                                         TcAll.begin() + static_cast<std::ptrdiff_t>(cellOff + n));
            cellOff += n;
            std::vector<scalar> ux, uy, uz, psi;
            if (needU)
            {
                ux = slice(ub[0], off, n);
                uy = slice(ub[1], off, n);
                uz = slice(ub[2], off, n);
            }
            // psi = 1/(R T) (perfectGas.H), at the T_b of the last thermo.correct()
            psi.resize(n);
            for (std::size_t i = 0; i < n; ++i)
            {
                psi[i] = 1.0/(tc_.R*Tb[i]);
            }
            ThermalPatchInputs in;
            in.Tb = Tb.data();
            in.Tc = Tc.data();
            in.alphaEff = aEff.data();
            in.Cp = tc_.Cp;
            in.CpByCpv = thermoCpByCpv(tc_);
            in.phi = phi.data();
            in.Ux = needU ? ux.data() : nullptr;
            in.Uy = needU ? uy.data() : nullptr;
            in.Uz = needU ? uz.data() : nullptr;
            in.psi = psi.data();
            in.muB = muB.empty() ? nullptr : muB.data();
            in.rhoB = rhoB.empty() ? nullptr : rhoB.data();
            in.Pr = tc_.Pr;
            in.deltaCoeffs = dc.data();
            in.magSf = magSf.data();
            in.deltaT = pfDeltaT_;
            in.timeIndex = pfTimeIndex_;
            // the coupled conditions read the other patch of their pair, mapped face by face (mappedPatchBase::
            // distribute): its face cells' T (patchInternalField), its alphaEff and deltaCoeffs (its kappa(), KDelta),
            // and its T on the patch (thermalBaffle1D's nbrTp, thermalBaffle1DFvPatchScalarField.C:378-380). That last is
            // the neighbour's evaluate in THIS assembly where the neighbour comes first: the energy's patches update in
            // patch order (fvMatrix.C:396, GeometricBoundaryField::updateCoeffs), and mixedEnergy's update evaluates T's
            // patch before the next one runs (mixedEnergyFvPatchScalarField.C:118); otherwise it is what the last
            // thermo.correct() kept (the file's value before the first). CONTROLS: BRAE_CONTROL_THERMAL_COUPLING_OWN_SIDE=1
            // reads this side's own arrays in place of the neighbour's (the sampling's fail-proof);
            // BRAE_CONTROL_THERMAL_BAFFLE_NEIGHBOUR_LAST_ITERATION=1 reads the neighbour's T as the last thermo.correct()
            // kept it whatever the order
            std::vector<scalar> TcNbr;
            std::vector<scalar> aNbr;
            std::vector<scalar> dcNbr;
            std::vector<scalar> TbNbr;
            std::vector<scalar> kappaB;
            std::vector<scalar> kappaBNbr;
            if (tp.kappaMethod == ThermalKappaMethod::lookupField)
            {
                const std::vector<scalar>& all = lookupValues(tp.kappaName);
                kappaB.assign(all.begin() + off, all.begin() + off + n);
                in.kappaB = kappaB.data();
            }
            // thermalInertia's own side: Cp(p_b, Tp) is hConst's Cp (perfectGas adds nothing, hConstThermoI.H), rho the
            // thermo's (rhoThermo above), and T's old-time patch values the patch's own Tp. rhoSimpleFoam forms one EEqn an
            // iteration and touches T non-const only at thermo.correct() (heRhoThermo.C:66, :207-222), which stores no old
            // time within its own time index (GeometricField.C:904-919): so the first condition to ask T.oldTime() in an
            // iteration creates or stores it as T stands (:945-975), before any patch of the pass has moved, and every later
            // one reads that copy, in which its own patch is still its Tp. A restart has no T_0 to read: created NO_WRITE
            // (:949-958) and given no old level of its own, it is never written (:935-938)
            std::vector<scalar> CpB;
            std::vector<scalar> rhoThermoB;
            std::vector<scalar> CpNbr;
            std::vector<scalar> rhoThermoNbr;
            if (tp.thermalInertia)
            {
                CpB.assign(n, tc_.Cp);
                rhoThermoB = slice(rhoThermo, off, n);
                in.TpOld = Tb.data();
                in.CpB = CpB.data();
                in.rhoThermoB = rhoThermoB.data();
            }
            if (isCoupledThermalKind(tp.kind))
            {
                static const bool ownSide = std::getenv("BRAE_CONTROL_THERMAL_COUPLING_OWN_SIDE") != nullptr;
                static const bool lastIteration =
                    std::getenv("BRAE_CONTROL_THERMAL_BAFFLE_NEIGHBOUR_LAST_ITERATION") != nullptr;
                const std::size_t nk = static_cast<std::size_t>(tp.nbrThermal);
                const std::size_t noff = static_cast<std::size_t>(tp.nbrOffset);
                const std::size_t nn = static_cast<std::size_t>(tp.nbrFaces);
                const std::vector<scalar> aN = slice(alphaEffBnd, noff, nn);
                const std::vector<scalar> dcN = slice(dbHe_.deltaCoeffs, noff, nn);
                const bool fresh = nk < k && !lastIteration && evaluated[nk].size() == nn;
                const std::vector<scalar> TbN = fresh ? evaluated[nk] : slice(TBnd_, noff, nn);
                // the neighbour's looked-up field on its own patch (nbrField.kappa(nbrField)), and thermalInertia's
                // neighbour thermo rho there (:583-596): neither moves within the pass
                const ThermalPatch& nbr = thermal_[nk];
                const bool nbrLookup = nbr.kappaMethod == ThermalKappaMethod::lookupField;
                const std::vector<scalar> kN = nbrLookup ? slice2(lookupValues(nbr.kappaName), ownSide ? off : noff,
                                                                  ownSide ? n : nn)
                                                         : std::vector<scalar>();
                const std::vector<scalar> rhoN = tp.thermalInertia ? slice(rhoThermo, ownSide ? off : noff,
                                                                           ownSide ? n : nn)
                                                                   : std::vector<scalar>();
                TcNbr.resize(n);
                aNbr.resize(n);
                dcNbr.resize(n);
                TbNbr.resize(n);
                kappaBNbr.resize(nbrLookup ? n : 0);
                rhoThermoNbr.resize(tp.thermalInertia ? n : 0);
                for (std::size_t i = 0; i < n; ++i)
                {
                    const std::size_t j = static_cast<std::size_t>(tp.nbrMap[i]);
                    TcNbr[i] = ownSide ? Tc[i] : TcAll[static_cast<std::size_t>(tp.nbrCellOff) + j];
                    aNbr[i] = ownSide ? aEff[i] : aN[j];
                    dcNbr[i] = ownSide ? dc[i] : dcN[j];
                    TbNbr[i] = ownSide ? Tb[i] : TbN[j];
                    if (nbrLookup)
                    {
                        kappaBNbr[i] = kN[ownSide ? i : j];
                    }
                    if (tp.thermalInertia)
                    {
                        rhoThermoNbr[i] = rhoN[ownSide ? i : j];
                    }
                }
                in.nbr = &thermal_[nk];
                in.TcNbr = TcNbr.data();
                in.alphaEffNbr = aNbr.data();
                in.deltaCoeffsNbr = dcNbr.data();
                in.TbNbr = TbNbr.data();
                in.kappaBNbr = nbrLookup ? kappaBNbr.data() : nullptr;
                if (tp.thermalInertia)
                {
                    CpNbr.assign(n, tc_.Cp);
                    in.CpNbr = CpNbr.data();
                    in.rhoThermoNbr = rhoThermoNbr.data();
                }
            }
            ThermalPatchCoeffs c;
            thermalPatchCoeffs(tp, in, c);
            if (isCoupledThermalKind(tp.kind))
            {
                evaluated[k] = thermalEvaluate(c, in, n);
            }
            if (tp.kind == ThermalPatchKind::totalTemperature || tp.kind == ThermalPatchKind::inletOutletTotalTemperature)
            {
                // fixedEnergy's he_b, and inletOutlet's inletValue (the switch on neg(phi) is the energy boundary's own)
                setFixedPatchT(off, c.refValue);
                continue;
            }
            std::vector<scalar> heRef(n);
            std::vector<scalar> heGrad(n);
            for (std::size_t i = 0; i < n; ++i)
            {
                heRef[i] = hConstTToHe(c.refValue[i], tc_);
                heGrad[i] = Cpv*c.refGrad[i];
            }
            put(dbHe_.valueFraction, off, c.valueFraction);
            put(dbHe_.refValue, off, heRef);
            put(dbHe_.refGrad, off, heGrad);
        }
    }

    void DeviceSimpleSolver::setFixedRho(
        std::vector<label> faces,
        std::vector<scalar> values)
    {
        if (faces.size() != values.size())
        {
            throw std::logic_error("brae: setFixedRho: " + std::to_string(faces.size()) + " faces and "
                                   + std::to_string(values.size()) + " values.");
        }
        for (const label f : faces)
        {
            if (f < 0 || f >= dbP_.n)
            {
                throw std::logic_error("brae: setFixedRho: a face outside the device boundary arrays.");
            }
        }
        fixedRhoFaces_.copyFrom(faces);
        fixedRhoValues_.copyFrom(values);
    }

    // `rho = thermo.rho()` is GeometricField::operator=, which leaves a fixedValue patch as it is (fixedValueFvPatchField.H:
    // 202-216), and rho.relax()'s operator== then blends that value with its own prevIter, the same value: fixedRho's
    // updateCoeffs (psi_b p_b, fixedRhoFvPatchScalarField.C:100-113) is never called in rhoSimpleFoam. So the registered
    // rho's patch keeps the file's value, where brae assigned thermo's. MEASURED with local OpenFOAM v2412 on the bc_rows
    // rho fixture's inlet (value 1.5): 1.5 written at iteration 20, against 1.1589 under `calculated`, nut on the inlet
    // 8.4e-01 apart. CONTROL BRAE_CONTROL_FIXED_RHO_ASSIGNED=1: thermo's rho_b assigned there as on every other face
    void DeviceSimpleSolver::holdFixedRho()
    {
        static const bool assigned = std::getenv("BRAE_CONTROL_FIXED_RHO_ASSIGNED") != nullptr;
        if (assigned || fixedRhoFaces_.size() == 0 || rhoBndP_.size() != static_cast<std::size_t>(dbP_.n))
        {
            return;
        }
        deviceScatterCells(fixedRhoValues_, fixedRhoFaces_, rhoBndP_);
    }

    // maxwellSlipU (rhoCentralFoam's BCs) under this driver: partialSlip faces of the device boundary (symMask 2), whose
    // slip fraction and reference the symmetry update turns into the per-component blend (transformSlipComponents);
    // updateMaxwellSlipU writes the two at each of the patch's updates
    void DeviceSimpleSolver::setMaxwellSlip(std::vector<MaxwellSlipPatch> patches)
    {
        maxwell_.clear();
        if (patches.empty())
        {
            return;
        }
        const std::string who = "brae: U patch '" + patches.front().name + "' (maxwellSlipU): ";
        // psi_b = 1/(R T_b) (perfectGas.H) is the only equation of state carried here
        if (!compressible_ || tc_.model != ThermoModel::perfectGas)
        {
            throw std::runtime_error(who + "this driver carries it on a perfect gas only.");
        }
        // Without a momentum predictor OpenFOAM does not evaluate U between the assembly's update and the corrector's
        // U.correctBoundaryConditions(), which then finds the patch updated() and keeps the assembly's coefficients
        // (fvPatchField::evaluate); the patch's values in between are the last iteration's. Not carried here
        if (!ctl_.momentumPredictor)
        {
            throw std::runtime_error(who + "momentumPredictor is off, under which the patch keeps the previous iteration's "
                                     "values through the assembly; not carried by this driver.");
        }
        const std::size_t nB = static_cast<std::size_t>(dbU_.n);
        if (dbU_.slipFraction.size() != nB
            || dbU_.slipRef[0].size() != nB
            || dbU_.slipRef[1].size() != nB
            || dbU_.slipRef[2].size() != nB
            || dbU_.comp[0].symMask.size() != nB)
        {
            throw std::runtime_error(who + "the device boundary carries no partialSlip faces to update.");
        }
        // thermal creep's fvc::grad(T) is Gauss linear on the cells and T's patch values (the driver refuses another
        // grad(T) scheme); across a coupled interface the gradient takes the neighbour's cells, not carried here
        bool creep = false;
        for (const MaxwellSlipPatch& mp : patches)
        {
            creep = creep || mp.thermalCreep;
        }
        if (creep && (hasCyclic_ || hasAMI_))
        {
            throw std::runtime_error(who + "thermalCreep on a mesh with a coupled interface: its fvc::grad(T) across the "
                                     "interface is not carried here.");
        }
        const std::vector<label> sym = dbU_.comp[0].symMask.host();
        const std::vector<label> faceCell = dbU_.comp[0].faceCell.host();
        std::vector<label> cells;
        std::vector<label> mask(nB, 0);
        std::vector<scalar> ub[3] = {std::vector<scalar>(nB, 0), std::vector<scalar>(nB, 0), std::vector<scalar>(nB, 0)};
        for (const MaxwellSlipPatch& mp : patches)
        {
            const std::size_t off = static_cast<std::size_t>(mp.bndOffset);
            const std::size_t n = static_cast<std::size_t>(mp.nFaces);
            if (off + n > nB || mp.Uwall.size() != n || mp.value.size() != n)
            {
                throw std::runtime_error("brae: U patch '" + mp.name + "' (maxwellSlipU): its faces fall outside the device "
                                         "boundary arrays.");
            }
            for (std::size_t i = 0; i < n; ++i)
            {
                if (sym[off + i] != 2)
                {
                    throw std::runtime_error("brae: U patch '" + mp.name + "' (maxwellSlipU): face " + std::to_string(i)
                                             + " is not a partialSlip face of the device boundary.");
                }
                mask[off + i] = 1;
                cells.push_back(faceCell[off + i]);
                // the value it was read with, which the first assembly's fvc::grad(U) reads
                ub[0][off + i] = mp.value[i].x;
                ub[1][off + i] = mp.value[i].y;
                ub[2][off + i] = mp.value[i].z;
            }
        }
        maxwellMask_.copyFrom(mask);
        maxwellCells_.copyFrom(cells);
        for (int k = 0; k < 3; ++k)
        {
            UbMaxwell_[k].copyFrom(ub[k]);
        }
        maxwell_ = std::move(patches);
    }

    // maxwellSlipUFvPatchVectorField::updateCoeffs (.C:148-192), curvature off (the factory refuses it):
    //     C1 = sqrt(psi_b*piByTwo)*(2 - a)/a, valueFraction = 1/(1 + deltaCoeffs*C1*(mu_b/rho_b)), refValue = Uwall
    //     thermalCreep: refValue -= 3 nu/(4 T_b) transform(I - n n, grad(T)_b)
    // in OpenFOAM's operation order. grad(T)_b is gaussGrad's patch value, the face cell's gradient plus
    // n (snGrad(T) - n & it) (gaussGrad.C, correctBoundaryConditions), with T's snGrad taken as (T_b - T_c) deltaCoeffs,
    // whose normal part (I - n n) removes, as rhoCentralFoam's port does (rhoCentralSlipBCs.cu). mu_b and psi_b are thermo:mu's and thermo:psi's patch values, from T_b as the last
    // thermo.correct() left it (TBnd_); rho_b is the registered rho's (lookupPatchField("rho"), rhoBndP_), which pEqn.H
    // assigns after the corrector's U.correctBoundaryConditions(), so both updates of an iteration read the previous tail's.
    // CONTROL BRAE_CONTROL_MAXWELL_SLIP_FROZEN=1: the constructor's valueFraction 1 and refValue the read value for the
    // whole run, a no-slip wall for a wall at rest
    void DeviceSimpleSolver::updateMaxwellSlipU()
    {
        if (maxwell_.empty())
        {
            return;
        }
        static const bool frozen = std::getenv("BRAE_CONTROL_MAXWELL_SLIP_FROZEN") != nullptr;
        if (frozen)
        {
            return;
        }
        const std::size_t nB = static_cast<std::size_t>(dbU_.n);
        if (TBnd_.size() != nB || rhoBndP_.size() != nB || dbU_.comp[0].deltaCoeffs.size() != nB)
        {
            throw std::runtime_error("brae: maxwellSlipU needs T's and the registered rho's patch values on every boundary "
                                     "face.");
        }
        DeviceBuffer<scalar> muB;
        deviceThermoMuBoundary(TBnd_, tc_, muB);
        auto slice = [](const DeviceBuffer<scalar>& b, std::size_t off, std::size_t n)
        {
            std::vector<scalar> h(n);
            if (n)
            {
                cudaCheck(cudaMemcpy(h.data(), b.data() + off, n * sizeof(scalar), cudaMemcpyDeviceToHost),
                          "maxwellSlipU slice D2H");
            }
            return h;
        };
        auto put = [](DeviceBuffer<scalar>& b, std::size_t off, const std::vector<scalar>& h)
        {
            if (!h.empty())
            {
                cudaCheck(cudaMemcpy(b.data() + off, h.data(), h.size() * sizeof(scalar), cudaMemcpyHostToDevice),
                          "maxwellSlipU slice H2D");
            }
        };
        // thermal creep's fvc::grad(T): Gauss linear on thermo's T and its patch values as they stand, at the faces' cells
        bool creep = false;
        for (const MaxwellSlipPatch& mp : maxwell_)
        {
            creep = creep || mp.thermalCreep;
        }
        std::vector<scalar> gc[3];
        std::vector<scalar> TcAll;
        if (creep)
        {
            DeviceBuffer<scalar> g[3];
            deviceGaussGrad(dm_, th_.T, TBnd_, g[0], g[1], g[2]);
            for (int k = 0; k < 3; ++k)
            {
                DeviceBuffer<scalar> gathered;
                deviceGatherIndexed(g[k], maxwellCells_, gathered);
                gc[k] = gathered.host();
            }
            DeviceBuffer<scalar> gathered;
            deviceGatherIndexed(th_.T, maxwellCells_, gathered);
            TcAll = gathered.host();
        }
        // constant::mathematical::piByTwo
        const scalar piByTwo = 0.5*M_PI;
        std::size_t cellOff = 0;
        for (const MaxwellSlipPatch& mp : maxwell_)
        {
            const std::size_t off = static_cast<std::size_t>(mp.bndOffset);
            const std::size_t n = static_cast<std::size_t>(mp.nFaces);
            const std::vector<scalar> Tb = slice(TBnd_, off, n);
            const std::vector<scalar> rho = slice(rhoBndP_, off, n);
            const std::vector<scalar> mu = slice(muB, off, n);
            const std::vector<scalar> dc = slice(dbU_.comp[0].deltaCoeffs, off, n);
            std::vector<scalar> nf[3];
            if (mp.thermalCreep)
            {
                nf[0] = slice(dbU_.nx, off, n);
                nf[1] = slice(dbU_.ny, off, n);
                nf[2] = slice(dbU_.nz, off, n);
            }
            const scalar a = mp.accommodationCoeff;
            std::vector<scalar> vf(n);
            std::vector<scalar> r[3] = {std::vector<scalar>(n), std::vector<scalar>(n), std::vector<scalar>(n)};
            for (std::size_t i = 0; i < n; ++i)
            {
                // perfectGas::psi = 1/(R T)
                const scalar psi = 1.0/(tc_.R*Tb[i]);
                const scalar C1 = std::sqrt(psi*piByTwo)*(2.0 - a)/a;
                const scalar nu = mu[i]/rho[i];
                vf[i] = 1.0/(1.0 + dc[i]*C1*nu);
                scalar R[3] = {mp.Uwall[i].x, mp.Uwall[i].y, mp.Uwall[i].z};
                if (mp.thermalCreep)
                {
                    const std::size_t j = cellOff + i;
                    const scalar nv[3] = {nf[0][i], nf[1][i], nf[2][i]};
                    const scalar g[3] = {gc[0][j], gc[1][j], gc[2][j]};
                    const scalar sn = (Tb[i] - TcAll[j])*dc[i];
                    const scalar d = sn - (nv[0]*g[0] + nv[1]*g[1] + nv[2]*g[2]);
                    scalar gb[3];
                    for (int k = 0; k < 3; ++k)
                    {
                        gb[k] = g[k] + nv[k]*d;
                    }
                    // (I - n n) & grad(T)_b, row by row of the tensor
                    const scalar f = (3.0*nu)/(4.0*Tb[i]);
                    for (int k = 0; k < 3; ++k)
                    {
                        scalar t = 0;
                        for (int l = 0; l < 3; ++l)
                        {
                            const scalar Ikl = k == l ? scalar(1) : scalar(0);
                            t += (Ikl - nv[k]*nv[l])*gb[l];
                        }
                        R[k] = R[k] - f*t;
                    }
                }
                r[0][i] = R[0];
                r[1][i] = R[1];
                r[2][i] = R[2];
            }
            cellOff += n;
            put(dbU_.slipFraction, off, vf);
            for (int k = 0; k < 3; ++k)
            {
                put(dbU_.slipRef[k], off, r[k]);
            }
        }
    }

    void DeviceSimpleSolver::maxwellSlipState(
        std::size_t i,
        std::vector<scalar>& valueFraction,
        std::vector<vector>& refValue) const
    {
        const MaxwellSlipPatch& mp = maxwell_.at(i);
        const std::size_t off = static_cast<std::size_t>(mp.bndOffset);
        const std::size_t n = static_cast<std::size_t>(mp.nFaces);
        const std::vector<scalar> vf = dbU_.slipFraction.host();
        const std::vector<scalar> rx = dbU_.slipRef[0].host();
        const std::vector<scalar> ry = dbU_.slipRef[1].host();
        const std::vector<scalar> rz = dbU_.slipRef[2].host();
        valueFraction.assign(vf.begin() + static_cast<std::ptrdiff_t>(off),
                             vf.begin() + static_cast<std::ptrdiff_t>(off + n));
        refValue.resize(n);
        for (std::size_t j = 0; j < n; ++j)
        {
            refValue[j] = vector{rx[off + j], ry[off + j], rz[off + j]};
        }
    }

    std::vector<vector> DeviceSimpleSolver::UPatchValuesNow() const
    {
        DeviceBuffer<scalar> b[3];
        for (int k = 0; k < 3; ++k)
        {
            deviceBCValue(dbU_.comp[k], Uk_[k], b[k]);
        }
        if (freestreamStored())
        {
            const DeviceBuffer<scalar>* stored[3] = {&UbStored_[0], &UbStored_[1], &UbStored_[2]};
            deviceStoredFreestreamValues(dbU_, stored, b);
        }
        const std::vector<scalar> x = b[0].host();
        const std::vector<scalar> y = b[1].host();
        const std::vector<scalar> z = b[2].host();
        std::vector<vector> v(x.size());
        for (std::size_t i = 0; i < v.size(); ++i)
        {
            v[i] = vector{x[i], y[i], z[i]};
        }
        return v;
    }

    // outletMachNumberPressureFvPatchScalarField::updateCoeffs (.C:142-242, mach_number_patch_fields.cuh) where rhoSimpleFoam
    // runs it: pEqn.H's matrix construction (stage 1, every non-orthogonal pass) and, under a pressure limit, the
    // p.correctBoundaryConditions() after the U correction (stage 2). It reads p.oldTime()'s and U.oldTime()'s patch values,
    // and an old level is created by its first oldTime() call as a copy of the field as it stands, then stored again only
    // at the next time index's first change of the field (GeometricField.C:904-980). So in the process's first iteration p's
    // old level is the start value at the first update and that update's own value after it (the next fvMatrix
    // constructor's boundaryFieldRef() stores it, fvMatrix.C:396), and U's is U as the momentum solve left it; from the
    // second iteration on both are the previous iteration's end (constrainPressure's p.boundaryFieldRef() and UEqn's matrix
    // store them), captured at stage 0. U_b is U's patch values as they stand, rho_b the registered rho's (lookupPatchField
    // "rho", rhoBndP_: pEqn.H assigns it after both updates), gamma thermo.gamma()'s, Cp/(Cp - R) on a perfect gas with
    // hConst (species::thermo::gamma, thermoI.H). CONTROLS BRAE_CONTROL_OUTLET_MACH_FROZEN=1: the file's value held;
    // BRAE_CONTROL_OUTLET_MACH_PB_CURRENT=1: pb the patch's value as it stands at each update, not the old level's
    void DeviceSimpleSolver::updateOutletMachP(int stage)
    {
        if (outletMachP_.empty())
        {
            return;
        }
        static const bool frozen = std::getenv("BRAE_CONTROL_OUTLET_MACH_FROZEN") != nullptr;
        static const bool pbCurrent = std::getenv("BRAE_CONTROL_OUTLET_MACH_PB_CURRENT") != nullptr;
        if (frozen)
        {
            return;
        }
        const std::string who = "brae: p patch '" + outletMachP_.front().name + "' (outletMachNumberPressure): ";
        // thermo.gamma() is carried for a perfect gas with hConst (ThermoCoeffs); phi must be a mass flux (.C:162-166)
        if (!compressible_ || tc_.model != ThermoModel::perfectGas)
        {
            throw std::runtime_error(who + "this driver carries it on a compressible perfect gas only.");
        }
        if (stage == 0 && outletMachFirst_)
        {
            return;
        }
        const std::size_t nB = static_cast<std::size_t>(dbP_.n);
        if (rhoBndP_.size() != nB)
        {
            throw std::runtime_error(who + "it needs the registered rho's patch values on every boundary face.");
        }
        std::vector<scalar> rv = dbP_.refValue.host();
        const std::vector<vector> Ub = UPatchValuesNow();
        if (rv.size() != nB || Ub.size() != nB)
        {
            throw std::runtime_error(who + "p's and U's boundary arrays do not span the same faces.");
        }
        if (stage == 0)
        {
            for (OutletMachP& e : outletMachP_)
            {
                e.pOld.assign(rv.begin() + e.start, rv.begin() + e.start + e.count);
                e.UOld.assign(Ub.begin() + e.start, Ub.begin() + e.start + e.count);
            }
            return;
        }
        const std::vector<scalar> rho = rhoBndP_.host();
        // species::thermo::gamma: Cp/(Cp - CpMCv), hConst's Cp_ + perfectGas::Cp (0), perfectGas::CpMCv = R
        const scalar Cp = tc_.Cp + scalar(0);
        const scalar gammaFace = Cp/(Cp - tc_.R);
        for (OutletMachP& e : outletMachP_)
        {
            const std::size_t s = static_cast<std::size_t>(e.start);
            const std::size_t n = static_cast<std::size_t>(e.count);
            if (outletMachFirst_)
            {
                e.pOld.assign(rv.begin() + s, rv.begin() + s + n);
                e.UOld.assign(Ub.begin() + s, Ub.begin() + s + n);
            }
            const std::vector<scalar> pbNow(rv.begin() + s, rv.begin() + s + n);
            const std::vector<vector> UbNow(Ub.begin() + s, Ub.begin() + s + n);
            const std::vector<scalar> rhoNow(rho.begin() + s, rho.begin() + s + n);
            const std::vector<scalar> gamma(n, gammaFace);
            const std::vector<scalar> pbNew = outletMachNumberPressure(e.c, "brae: p patch '" + e.name + "': ",
                                                                       pbCurrent ? pbNow : e.pOld, UbNow, e.UOld, gamma,
                                                                       rhoNow, e.magSf);
            for (std::size_t i = 0; i < n; ++i)
            {
                rv[s + i] = pbNew[i];
            }
            // the process's first update creates p's old level before its operator==; the next constructor stores the
            // updated field in it
            if (outletMachFirst_)
            {
                e.pOld = pbNew;
            }
        }
        outletMachFirst_ = false;
        dbP_.refValue.copyFrom(rv);
    }

    // supersonicFreestreamFvPatchVectorField::updateCoeffs (.C:155-285, mach_number_patch_fields.cuh) where rhoSimpleFoam
    // runs it: UEqn's matrix construction, on the cells the iteration starts from, and pEqn.H's U.correctBoundaryConditions()
    // after the U correction (the momentum solve's evaluate cleared updated()), on the corrected cells. p_b is p's patch
    // values as they stand (pb), psi_b thermo:psi's, 1/(R T_b) on a perfect gas (perfectGasI.H), and T_b T's, both as the
    // last thermo.correct() left them (TBnd_). It sets refValue and valueFraction; the value is the next evaluate's blend,
    // and the assembly's fvc::grad(U) reads the stored one (UbStored_). CONTROL BRAE_CONTROL_SUPERSONIC_FREESTREAM_FROZEN=1:
    // the constructor's refValue (the file's value) and valueFraction 1 held
    void DeviceSimpleSolver::updateSupersonicFreestreamU(const DeviceBuffer<scalar>& pb)
    {
        if (supersonicU_.empty())
        {
            return;
        }
        static const bool frozen = std::getenv("BRAE_CONTROL_SUPERSONIC_FREESTREAM_FROZEN") != nullptr;
        if (frozen)
        {
            return;
        }
        const std::string who = "brae: U patch '" + supersonicU_.front().name + "' (supersonicFreestream): ";
        if (!compressible_ || tc_.model != ThermoModel::perfectGas)
        {
            throw std::runtime_error(who + "this driver carries it on a compressible perfect gas only.");
        }
        // Without a momentum predictor OpenFOAM does not evaluate U between the assembly's update and the corrector's
        // U.correctBoundaryConditions(), which then keeps the assembly's coefficients (fvPatchField::evaluate)
        if (!ctl_.momentumPredictor)
        {
            throw std::runtime_error(who + "momentumPredictor is off, under which the patch keeps the assembly's "
                                     "coefficients through the corrector; not carried by this driver.");
        }
        const std::size_t nB = static_cast<std::size_t>(dbU_.n);
        if (TBnd_.size() != nB || pb.size() != nB)
        {
            throw std::runtime_error(who + "it needs p's and T's patch values on every boundary face.");
        }
        if (supersonicCells_.size() == 0)
        {
            std::vector<label> cells;
            for (const SupersonicU& e : supersonicU_)
            {
                cells.insert(cells.end(), e.faceCells.begin(), e.faceCells.end());
            }
            supersonicCells_.copyFrom(cells);
        }
        std::vector<scalar> Uc[3];
        for (int k = 0; k < 3; ++k)
        {
            DeviceBuffer<scalar> gathered;
            deviceGatherIndexed(Uk_[k], supersonicCells_, gathered);
            Uc[k] = gathered.host();
        }
        const std::vector<scalar> ph = pb.host();
        const std::vector<scalar> Tb = TBnd_.host();
        std::vector<scalar> ref[3];
        std::vector<scalar> vfk[3];
        for (int k = 0; k < 3; ++k)
        {
            ref[k] = dbU_.comp[k].refValue.host();
            vfk[k] = dbU_.comp[k].valueFraction.host();
        }
        std::size_t cellOff = 0;
        for (const SupersonicU& e : supersonicU_)
        {
            const std::size_t s = static_cast<std::size_t>(e.start);
            const std::size_t n = static_cast<std::size_t>(e.count);
            std::vector<vector> U(n);
            std::vector<scalar> pp(n);
            std::vector<scalar> psi(n);
            std::vector<scalar> T(n);
            for (std::size_t i = 0; i < n; ++i)
            {
                U[i] = vector{Uc[0][cellOff + i], Uc[1][cellOff + i], Uc[2][cellOff + i]};
                pp[i] = ph[s + i];
                T[i] = Tb[s + i];
                // perfectGas::psi(p, T) = 1.0/(R()*T)
                psi[i] = 1.0/(tc_.R*T[i]);
            }
            cellOff += n;
            std::vector<vector> Up;
            std::vector<scalar> vf;
            supersonicFreestream(e.c, "brae: U patch '" + e.name + "': ", U, e.nf, pp, psi, T, Up, vf);
            for (std::size_t i = 0; i < n; ++i)
            {
                ref[0][s + i] = Up[i].x;
                ref[1][s + i] = Up[i].y;
                ref[2][s + i] = Up[i].z;
                for (int k = 0; k < 3; ++k)
                {
                    vfk[k][s + i] = vf[i];
                }
            }
        }
        for (int k = 0; k < 3; ++k)
        {
            dbU_.comp[k].refValue.copyFrom(ref[k]);
            dbU_.comp[k].valueFraction.copyFrom(vfk[k]);
        }
    }

    void DeviceSimpleSolver::setTHeatAddition(const std::vector<THeatAdditionPatch>& patches)
    {
        tHeat_.clear();
        if (patches.empty()) return;
        const std::size_t nB = static_cast<std::size_t>(dbHe_.n);
        if (!compressible_
            || TFixMask_.size() != nB
            || TFixBnd_.size() != nB
            || dbHe_.refValue.size() != nB
            || dbHe_.bcType.size() != nB)
        {
            throw std::runtime_error("brae: an outletMappedUniformInletHeatAddition T patch needs the fixed-value T faces "
                                     "(setFixedBoundaryT) and the energy boundary (setCompressible) before it is bound.");
        }
        // thermo.Cp(pp, pT, outletPatchID) (.C:171): hConst's constant Cp; the liquid's Cp(T) is not carried here
        if (tc_.model != ThermoModel::perfectGas)
        {
            throw std::runtime_error("brae: an outletMappedUniformInletHeatAddition T patch under a thermo whose Cp is not "
                                     "hConst's constant: not ported. Refused.");
        }
        const std::vector<label> fixed = TFixMask_.host();
        const std::vector<label> heType = dbHe_.bcType.host();
        for (const THeatAdditionPatch& e : patches)
        {
            const std::size_t first = static_cast<std::size_t>(e.bndOffset);
            const std::size_t n = static_cast<std::size_t>(e.nFaces);
            if (first + n > nB
                || static_cast<std::size_t>(e.outletOffset + e.outletFaces) > nB
                || e.outletMagSf.size() != static_cast<std::size_t>(e.outletFaces))
            {
                throw std::runtime_error("brae: an outletMappedUniformInletHeatAddition T patch: its faces or its outlet's "
                                         "fall outside the device boundary arrays.");
            }
            // The update writes TFixBnd_ and dbHe_.refValue, which only a fixed-value face reads.
            for (std::size_t i = first; i < first + n; ++i)
            {
                if (!fixed[i] || heType[i] != 1)
                {
                    throw std::runtime_error("brae: an outletMappedUniformInletHeatAddition T patch on a face this driver "
                                             "does not hold as a fixed-value T and energy face.");
                }
            }
            tHeat_.push_back(e);
        }
    }

    // outletMappedUniformInletHeatAdditionFvPatchField::updateCoeffs (.C:123-188, src/thermoTools), where rhoSimpleFoam
    // reaches it: the EEqn's fvMatrix constructor, through fixedEnergy's Tw.evaluate() (fixedEnergyFvPatchScalarField.C:
    // 105-109), once an iteration as the expressions above. With the outlet's net flux above SMALL, the flux-weighted mean
    // of the outlet's T values plus Q/(gSum(phi)*gAverage(Cp)), clamped to [TMin, TMax]; otherwise the area-weighted mean.
    // The outlet's T values are the last thermo.correct()'s (heThermo::calculate sets a non-fixed T_b from he_b), the flux
    // the solver's own, a mass flux; Q a constant, so Q(average) is Q. Sums in face order as gSum's. CONTROL
    // BRAE_CONTROL_HEAT_ADDITION_FROZEN=1: never updated, the file's `value` held (the fail-proof of its rows,
    // tests/bc_rows/rows_map.py)
    void DeviceSimpleSolver::updateTHeatAddition()
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_HEAT_ADDITION_FROZEN") != nullptr;
        if (tHeat_.empty() || frozen)
        {
            return;
        }
        DeviceBuffer<scalar> Tb;
        deviceThermoTBoundary(dbP_, dp_, dbHe_, th_.he, tc_, &th_.T, &TFixMask_, &TFixBnd_, Tb);
        const std::vector<scalar> tb = Tb.host();
        const std::vector<scalar> phi = phiBnd_.host();
        for (const THeatAdditionPatch& e : tHeat_)
        {
            // the outlet's (constant) Cp on each of its faces (mapped::heatAdditionT averages it as gAverage does)
            const std::vector<scalar> cp(static_cast<std::size_t>(e.outletFaces), tc_.Cp);
            const scalar T = mapped::heatAdditionT(phi, tb, e.outletOffset, e.outletFaces, e.outletMagSf, cp, e.Q, e.TMin,
                                                   e.TMax);
            setFixedPatchT(static_cast<std::size_t>(e.bndOffset), std::vector<scalar>(static_cast<std::size_t>(e.nFaces), T));
        }
    }

    void DeviceSimpleSolver::setFixedPatchT(
        std::size_t off,
        const std::vector<scalar>& TwNew)
    {
        if (TwNew.empty()) return;
        const std::size_t bytes = TwNew.size() * sizeof(scalar);
        // he_b = HE(p_b, T_b): p_b is read only by the liquid's internal-energy form, e = h(T) - p/rho(T)
        std::vector<scalar> heNew(TwNew.size());
        if (tc_.model == ThermoModel::liquidH2O)
        {
            const EnergyForm form = tc_.internalEnergy ? EnergyForm::sensibleInternalEnergy
                                                       : EnergyForm::sensibleEnthalpy;
            std::vector<scalar> pw(TwNew.size(), scalar(0));
            if (tc_.internalEnergy && dbP_.n == dbHe_.n)
            {
                DeviceBuffer<scalar> pB;
                deviceBCValue(dbP_, dp_, pB);
                cudaCheck(cudaMemcpy(pw.data(), pB.data() + off, bytes, cudaMemcpyDeviceToHost),
                          "T patch p_b D2H");
            }
            for (std::size_t i = 0; i < heNew.size(); ++i)
            {
                heNew[i] = h2oEnergy(form, pw[i], TwNew[i]);
            }
        }
        else
        {
            for (std::size_t i = 0; i < heNew.size(); ++i)
            {
                heNew[i] = hConstTToHe(TwNew[i], tc_);
            }
        }
        cudaCheck(cudaMemcpy(TFixBnd_.data() + off, TwNew.data(), bytes, cudaMemcpyHostToDevice),
                  "T patch value H2D");
        cudaCheck(cudaMemcpy(dbHe_.refValue.data() + off, heNew.data(), bytes, cudaMemcpyHostToDevice),
                  "T patch energy value H2D");
    }

    // uniformFixedValueFvPatchField::updateCoeffs (uniformFixedValueFvPatchField.C:171-182) at the point rhoSimpleFoam
    // reaches it: the EEqn's fvMatrix constructor updates he's patches (fvMatrix.C:396), fixedEnergy::updateCoeffs
    // evaluates T's patch and sets he_b = HE(p_b, T_b) from it (fixedEnergyFvPatchScalarField.C:105-109). Once per
    // iteration: thermo.correct() keeps a fixesValue T_b and recomputes he_b from it (hePsiThermo.C:106-119), and
    // nothing else in the step evaluates T's patch. The time is timeOutputValue(), the iteration's (setExpressionTime).
    // TBnd_ is left as it is: alphaEff(patchi) in this EEqn reads alpha_b from the last thermo.correct(), i.e. from the
    // previous T_b, and the post-pressure refresh then takes the new T_b from TFixBnd_ (liquid) or he_b (gas).
    void DeviceSimpleSolver::evaluateTExpressions()
    {
        for (std::size_t k = 0; k < tExpr_.size(); ++k)
        {
            const TExpressionPatch& e = tExpr_[k];
            const label n = e.fvp->size;
            if (n == 0) continue;
            const std::size_t off = static_cast<std::size_t>(e.bndOffset);
            const std::size_t bytes = static_cast<std::size_t>(n) * sizeof(scalar);
            std::vector<scalar> Tw(static_cast<std::size_t>(n));
            cudaCheck(cudaMemcpy(Tw.data(), TFixBnd_.data() + off, bytes, cudaMemcpyDeviceToHost),
                      "T expression patch value D2H");
            DeviceBuffer<scalar> gathered;
            deviceGatherIndexed(th_.T, tExprFaceCells_[k], gathered);
            std::vector<scalar> Tc = gathered.host();
            std::vector<vector> Uc(static_cast<std::size_t>(n));
            deviceGatherIndexed(Uk_[0], tExprFaceCells_[k], gathered);
            const std::vector<scalar> ux = gathered.host();
            deviceGatherIndexed(Uk_[1], tExprFaceCells_[k], gathered);
            const std::vector<scalar> uy = gathered.host();
            deviceGatherIndexed(Uk_[2], tExprFaceCells_[k], gathered);
            const std::vector<scalar> uz = gathered.host();
            for (std::size_t i = 0; i < Uc.size(); ++i)
            {
                Uc[i] = vector{ux[i], uy[i], uz[i]};
            }
            const DefaultPathTExprContext ctx(
                exprTime_,
                exprDeltaT_,
                *e.fvp,
                e.fn->spec().origin,
                std::move(Tw),
                std::move(Tc),
                std::move(Uc));
            const std::vector<scalar> TwNew = e.fn->value(exprTime_, ctx, n);
            setFixedPatchT(off, TwNew);
        }
        // a `table` uniformValue, uniform over its patch: refValueFunc_->value(t) (uniformFixedValueFvPatchField.C:178)
        for (const TTablePatch& e : tTable_)
        {
            if (e.nFaces == 0) continue;
            const std::vector<scalar> TwNew(static_cast<std::size_t>(e.nFaces), e.fn.value(exprTime_));
            setFixedPatchT(static_cast<std::size_t>(e.bndOffset), TwNew);
        }
        // ...and the heat-addition inlet, at the same constructor (unit MAP2)
        updateTHeatAddition();
    }


    // See the header for why the phases are ordered UEqn -> EEqn -> pEqn -> thermo -> turbulence.
    DeviceSimpleResidual DeviceSimpleSolver::rhoSimpleStep()
    {
        const DeviceMesh& dm = dm_;
        DeviceSimpleResidual res;
        // rhoSimpleFoam's boundary updates at OpenFOAM's points, as step() takes them: rhoSimpleFoam.C:75-87 runs UEqn, EEqn,
        // pEqn (or pcEqn) and turbulence->correct(), each boundary moving in the constructor or evaluate of its own field's
        // equation (fvMatrix.C:396, fvPatchField.C:336-344), and the energy equation moves none of the boundaries below. So
        // k, epsilon and omega switch, and the turbulent inlets take U's and k's patch values (turbulentIntensityKinetic
        // EnergyInlet.C:129-145, turbulentMixingLengthDissipationRateInlet.C:127-142), at the turbulence correction on the flux
        // the pressure equation produced; pressureInletOutletVelocity evaluates after the momentum solve and after
        // U.correctBoundaryConditions() in pEqn.H, and HbyA on it is constrainHbyA's; totalPressure moves at the pressure
        // assembly and p.relax() blends its value. The momentum assembly took them all before, from the flux the iteration
        // started with and the refValue form of the inlets. CONTROL BRAE_CONTROL_RHO_UPDATE_POINTS_LEGACY=1: the momentum
        // assembly's points, as before.
        static const bool rhoLegacyPoints = std::getenv("BRAE_CONTROL_RHO_UPDATE_POINTS_LEGACY") != nullptr;
        if (!rhoLegacyPoints)
        {
            enterOpenFoamUpdatePoints();
        }

        // muEff. The momentum assembly builds nuEff = dnut_ + nuConst_ and nuConst_ has exactly two uses
        // (seeded from ctl_.nu at construction, added here), so handing it the DYNAMIC viscosity turns the
        // same expression into muEff without touching the assembly. mu is T-dependent under Sutherland, so
        // it must be refreshed every outer iteration, not seeded once. dnut_ is zero while the solve is
        // laminar; phase 4 fills it with mut and this line keeps working unchanged.
        deviceCopy(nuConst_, th_.mu);
        // laminar generalizedNewtonian: nuEff() RETURNS nu_, it does not add to the molecular nu, so this
        // overwrites nuConst_ (= muEff's laminar part) rather than adding to it. Placed straight after the
        // thermo copy because nu0 = mu/rho must be the CURRENT thermo viscosity, as OF's
        // `nu_ = viscosityModel_->nu(this->nu(), strainRate())` re-evaluates it every correct().
        if (ctl_.gnPowerLaw)
        {
            DeviceBuffer<scalar> gradU, S2;
            deviceGradU(dm, dbU_, Uk_[0], Uk_[1], Uk_[2], gradU,
                        hasAMI_ ? &ami_ : nullptr, hasCyclic_ ? &cyc_ : nullptr, nullptr, ctl_.gradULeastSq);
            deviceS2(gradU, nC_, S2);            // 2*magSqr(symm(gradU)); sqrt(S2) = OF's strainRate
            deviceGeneralizedNewtonianPowerLawMu(S2, th_.rho, ctl_.gnNuMin, ctl_.gnNuMax, ctl_.gnN, nuConst_);
            if (std::getenv("BRAE_GN_DEBUG"))
            {
                const std::vector<scalar> hm = nuConst_.host(), hr = th_.rho.host(), hs = S2.host();
                double mn=1e300,mx=-1e300,rn=1e300,rx=-1e300,sn=1e300,sx=-1e300;
                for (std::size_t q=0;q<hm.size();++q){ mn=std::min(mn,(double)hm[q]); mx=std::max(mx,(double)hm[q]);
                    rn=std::min(rn,(double)hr[q]); rx=std::max(rx,(double)hr[q]);
                    sn=std::min(sn,std::sqrt(std::max(0.0,(double)hs[q]))); sx=std::max(sx,std::sqrt(std::max(0.0,(double)hs[q]))); }
                std::printf("  [gn] mu %.4e..%.4e  rho %.4e..%.4e  strainRate %.4e..%.4e\n", mn,mx,rn,rx,sn,sx);
            }
        }

        // Boundary rho and mu for this iteration. Both are T-dependent, so they move with the solution and
        // must be refreshed here rather than seeded once. nuBndConst_ becomes mu_b, which turns the boundary
        // expression nuEffBnd = nuBndConst_ + nut_b into muEff_b = mu_b + rho_b*nut_b once the wall nut is
        // rho_b-weighted (see addWallNutToMuEff).
        // One T_b for all three, as in OF's single boundary loop -- not three separate inversions of he_b.
        // CONTROL BRAE_CONTROL_RHO_T_INLETOUTLET_POST_SOLVE=1: an inletOutlet T's patch value from the solved energy, as before
        static const bool tIoPostSolve = std::getenv("BRAE_CONTROL_RHO_T_INLETOUTLET_POST_SOLVE") != nullptr;
        const bool tIoHold = ofUpdatePoints_ && !tIoPostSolve;
        static const bool turbThermoState = std::getenv("BRAE_CONTROL_RHO_TURB_THERMO_STATE") != nullptr;
        const bool turbRegistered = ofUpdatePoints_ && !turbThermoState;
        deviceThermoTBoundary(dbP_, dp_, dbHe_, th_.he, tc_, &th_.T, &TFixMask_, &TFixBnd_, TBnd_);
        if (tIoHold)
        {
            holdInletOutletT(TBnd_);
        }
        {
            // rho_b = rho(p_b, T_b) on p's patch values as the field holds them (pBoundaryHeld)
            DeviceBuffer<scalar> pbHeld;
            pBoundaryHeld(pbHeld);
            deviceThermoRhoBoundaryFromValues(pbHeld, TBnd_, tc_, rhoBnd_);
        }
        deviceThermoMuBoundary(TBnd_, tc_, muBnd_);
        // OF nu(patchi) = mu_b/rho_b, rho the registered field (turbulenceRhoBnd): the last correctNut's, whose wall nut the
        // momentum assembly below makes again
        if (turbRegistered && rhoBndP_.size() == muBnd_.size())
        {
            deviceDivide(nuWallBnd_, muBnd_, rhoBndP_);
        }
        else
        {
            deviceThermoNuBoundary(dbP_, dp_, TBnd_, tc_, nuWallBnd_);   // OF nu(patchi), for the wall functions
        }
        deviceGatherWallNu(wfBndIdx_, nuWallBnd_, wfNu_);   // same nu, in the wall-face ordering omega/G0 uses
        deviceCopy(nuBndConst_, muBnd_);

        // flowRateInletVelocity (massFlowRate): OF recomputes avgU = -mdot/gSum(rho*magSf) every time the
        // U boundary is updated, so it tracks the inlet density as the solution develops. Done here, before
        // the momentum predictor, so the predictor sees the same inlet OF's does.
        //
        // THE DENSITY HERE MUST BE THE SOLVER'S rho, NOT thermo.rho(). OF's
        // flowRateInletVelocityFvPatchVectorField::updateCoeffs does
        //     patch().lookupPatchField<volScalarField>(rhoName_)   // rhoName_ defaults to "rho"
        // which resolves to the REGISTERED rho -- the relaxed field createFields.H built -- and that is
        // the same field `phiHbyA = fvc::interpolate(rho)*fvc::flux(HbyA)` weights the flux with. Using
        // one density for both is what makes the inlet flux telescope exactly:
        //     sum_i rho_i|Sf|_i * (-mdot / sum_j rho_j|Sf|_j)  ==  -mdot
        // Feed avgU a DIFFERENT density from the one weighting the flux and the cancellation breaks, so
        // the inlet no longer delivers the prescribed mass flow. Measured on angledDuct (relaxRho 0.01):
        // OF's inlet flux is pinned at exactly -1.00000e-01 kg/s every iteration, brae's ran
        // -0.100024 -> -0.099690 -> -0.104411 -> -0.068195, and that net mass imbalance is what drove the
        // pressure level to -300 kPa by iteration 4.
        //
        // Invisible on every other compressible case in validation/: they all set rho 1.0, where the
        // relaxed and thermo densities are identical. angledDuct is the one case with BOTH a relaxed rho
        // and a flowRateInletVelocity inlet.
        // (the flow-rate inlets are updated inside solveMomentumPredictor now, which is the next
        //  statement and is also where the incompressible and PIMPLE steps reach them)

        solveMomentumPredictor(res);
        // Stage harness: U straight out of the MOMENTUM PREDICTOR. OF's UEqn.H() uses THIS U (not the
        // initial field), so it is its own stage between rAU and HbyA. Missing it was why the first
        // Phase 1 pass could not explain a 4% HbyA error on a case whose 0/U is uniform zero.
        if (stageDumpActive() && stageDumpFirstOnly("Upred"))
        {
            stageDump3("stage_Upred", Uk_[0], Uk_[1], Uk_[2]);
        }

        // T's `expression` patches, where the EEqn's construction evaluates them (see evaluateTExpressions): before
        // anything below reads he's patch values
        evaluateTExpressions();

        // EEqn, with OF's kinetic-energy term: EEqn.H is div(phi,he) + div(phi,K) - laplacian(alphaEff,he).
        // K is built from the velocity the momentum predictor just produced, matching OF's ordering.
        // sensibleInternalEnergy convects Ekp = 0.5|U|^2 + p/rho, sensibleEnthalpy just K = 0.5|U|^2.
        // p_b comes from the pressure BC and rho_b from the boundary p and T, so the boundary half of
        // div(phi,Ekp) is evaluated on the patch exactly as OF's fvc::div does, not extrapolated.
        // div(phi) for the energy equation's "bounded" term. Was passed as zeros, which silently
        // disabled the term even when fvSchemes asked for it.
        DeviceBuffer<scalar> divPhiHe;
        deviceDiv(dm, phiInt_, phiBnd_, divPhiHe);
        // The cyclic pair in EEqn: its faces are outside dbHe_, so fvm::div(phi,he), fvm::laplacian(alphaEff,he),
        // div(phi,Ekp) and the bounded terms' surfaceIntegrate(phi) (fvcSurfaceIntegrate.C:64-75, every patch) saw
        // none of them, as if the pair were an adiabatic wall with no flux. The transport takes the pair through cyc_,
        // the momentum's way: its convection on cyc_.phi, the mass flux once the pair's phiHbyA is weighted (pressure
        // assembly), and alphaEff's coupled interpolation. MEASURED on rhoSimpleFoam/cyclic: T 3.5e-05 from OpenFOAM's at
        // iteration 20 under this control alone, 1.5e-12 without it (Arrhenius 6708647). CONTROL
        // BRAE_CONTROL_RHO_CYCLIC_ENERGY_UNCOUPLED=1: EEqn without the pair, as before.
        static const bool rhoCycEnergyUncoupled = std::getenv("BRAE_CONTROL_RHO_CYCLIC_ENERGY_UNCOUPLED") != nullptr;
        DeviceCyclic* eCyc = (hasCyclic_ && !rhoCycEnergyUncoupled) ? &cyc_ : nullptr;
        if (eCyc) interfaceAddDiv(cyc_, dm.V, divPhiHe);
        // ...and the AMI pair, the same terms through the AMI's stencil (deviceSolveScalarTransport's `ami`, the turbulence
        // transport's): its convection on ami_.phi, alphaEff's coupled interpolation, Ekp upwind across it. CONTROL
        // BRAE_CONTROL_RHO_AMI_ENERGY_UNCOUPLED=1: EEqn without the AMI pair, as before.
        static const bool rhoAmiEnergyUncoupled = std::getenv("BRAE_CONTROL_RHO_AMI_ENERGY_UNCOUPLED") != nullptr;
        DeviceAMI* eAmi = (hasAMI_ && !rhoAmiEnergyUncoupled) ? &ami_ : nullptr;
        if (eAmi) interfaceAddDiv(ami_, dm.V, divPhiHe);
        DeviceBuffer<scalar> kineticSrc;
        DeviceBuffer<scalar> pBndK;
        // Ekp's p/rho (EEqn.H:9) on p's patch values as the field holds them (pBoundaryHeld)
        if (tc_.internalEnergy)
        {
            pBoundaryHeld(pBndK);
        }
        // Ekp's p/rho on a patch face divides by the REGISTERED rho's patch value (EEqn.H's p/rho, createFields.H's rho), what
        // the last `rho = thermo.rho()` and rho.relax() left (rhoBndP_): a heRhoThermo's rho_ from the p before the last
        // pressure solve, a psiThermo's psi_b p_b from the p after it, relaxed where rho is. brae divided by thermo's rho_b at
        // the current p_b, so its p_b/rho_b was R T_b. MEASURED on squareBend (S1 of tests/rho_update_points_vs_openfoam.sh,
        // heRhoThermo, transonic), every solve pinned, against OpenFOAM's instrumented rhoSimpleFoam (tools/dumpPEqn) at
        // iteration 2: the energy source 6.4e-06 off on the 400 inlet cells and on no other cell, by phi_b (p_b/rho_b - R T_b)
        // to every printed digit (Ekp_b 445175 in OpenFOAM, 424508 in brae; Arrhenius 6301685). CONTROL
        // BRAE_CONTROL_EKP_THERMO_RHO_BOUNDARY=1: thermo's rho_b, as before.
        static const bool ekpThermoRho = std::getenv("BRAE_CONTROL_EKP_THERMO_RHO_BOUNDARY") != nullptr;
        const DeviceBuffer<scalar>& ekpRhoBnd =
            (ofUpdatePoints_ && !ekpThermoRho && rhoBndP_.size() == rhoBnd_.size()) ? rhoBndP_ : rhoBnd_;
        deviceEnergyKineticSource(dm, dbU_, Uk_[0], Uk_[1], Uk_[2], phiInt_, phiBnd_, kineticSrc,
                                  tc_.internalEnergy ? &dp_ : nullptr,
                                  tc_.internalEnergy ? &th_.rho : nullptr,
                                  tc_.internalEnergy ? &pBndK : nullptr,
                                  tc_.internalEnergy ? &ekpRhoBnd : nullptr,
                                  // div(phi,K|Ekp) scheme. luHe was parsed but never forwarded, so a case
                                  // asking for `div(phi,Ekp) bounded Gauss linearUpwind` silently ran upwind
                                  // on a term that is a large share of the energy under sensibleInternalEnergy
                                  // (Ekp = 0.5|U|^2 + p/rho, and p/rho is order 40% of e).
                                  &dbHe_, ctl_.limitedKin, ctl_.twoBykKin, ctl_.luKin, ctl_.gradKinLimitK,
                                  ctl_.boundedKin,    // parsed since the scheme work, but never forwarded until now
                                  eCyc,
                                  eAmi);
        // alphaEff on the PATCHES, so the alphatWallFunction actually reaches the wall heat flux.
        // ALWAYS when compressible, not just when turbulent. OF's laplacian uses the PATCH diffusivity,
        // alpha_b = alphah(p_b, T_b) evaluated at the BOUNDARY temperature. With transport const that
        // equals the adjacent cell value and the distinction is invisible; under sutherland a 700 K wall
        // against a 370 K first cell makes mu_b ~1.6x the cell mu, and using the cell value understates
        // the wall heat flux by that much while converging perfectly.
        // alphat's patch values are the last correctNut's (EddyDiffusivity.C:96-101, alphatWallFunctionFvPatchScalarField.C:
        // 104-125): rho_b*nut_b/Prt with rho_b the turbulence model's rho, the solver's registered and relaxed rho
        // (rhoBndP_, as pEqn.H's rho.relax() left it), not thermo's. They differ by the relaxation wherever rho is relaxed.
        // CONTROL BRAE_CONTROL_RHO_THERMO_BOUNDARY=1: thermo's boundary rho (rhoBnd_), as before.
        static const bool rhoThermoBoundary = std::getenv("BRAE_CONTROL_RHO_THERMO_BOUNDARY") != nullptr;
        const DeviceBuffer<scalar>& alphatRho =
            (ofUpdatePoints_ && !rhoThermoBoundary && rhoBndP_.size() == rhoBnd_.size()) ? rhoBndP_ : rhoBnd_;
        DeviceBuffer<scalar> alphaEffBnd;
        if (compressible_)
            deviceAlphaEffBoundary(muBnd_, alphatRho,
                                   ctl_.turbulent ? &nutBndAll_ : nullptr,
                                   prtBnd_.size() ? &prtBnd_ : nullptr,
                                   TBnd_, tc_, alphaEffBnd);
        // ...and on alphat's thermal conditions, alphaEff(patchi) with alphat's own patch value there, which the last
        // correctNut's update left (updateAlphatThermal): validate()'s at the first iteration
        if (compressible_ && anyAlphatThermal_)
        {
            if (!alphatThermalValidated_)
            {
                throw std::runtime_error("brae: alphat's thermal conditions are updated at validate()'s correctNut, the first "
                                         "momentum assembly with the patch nut held (OpenFOAM's update points); this run "
                                         "reached the energy equation without it. Refused.");
            }
            alphaEffThermalPatches(alphaEffBnd);
        }
        // the thermal conditions' updateCoeffs in the EEqn's construction (updateThermalPatches), before the assembly and the
        // evaluate of T's patches below read their coefficients
        if (compressible_)
        {
            updateThermalPatches(alphaEffBnd, alphatRho);
        }
        // the energy's laplacian under `limited corrected <psi>`: deviceSolveEnergy carries no cap, so it is refused rather than
        // run the whole correction; rhoSimpleFoam's mirror (BRAE_RHOSIMPLEFOAM_MIRROR=cuda) carries it on he
        if (ctl_.nonOrth && lapLimit(ctl_, "energy") < scalar(1))
            throw std::runtime_error("brae: the energy equation under laplacianSchemes `limited corrected "
                                     + std::to_string(ctl_.nonOrthLimit) + "`: this driver's energy laplacian takes the whole "
                                       "non-orthogonal correction; refused (BRAE_RHOSIMPLEFOAM_MIRROR=cuda carries the cap)");
        // useImplicit beside a coupled interface on the energy: OpenFOAM's assembled solve re-creates each coupled patch's
        // interface as a plain cyclicFvPatchField or cyclicAMIFvPatchField on the assembly's patch (fvMatrix.C:477-552), a
        // jump cyclic's jump not carried over, which this driver does not port and no gate holds
        if (heImplicitOut_.size() && (eCyc || eAmi))
        {
            throw std::runtime_error("brae: a T patch sets useImplicit on a mesh with a cyclic or cyclicAMI pair in the "
                                     "energy equation: OpenFOAM's assembled solve re-creates the pair's interface on the "
                                     "assembly (fvMatrix.C:477-552), which this driver does not port; refused.");
        }
        // T on its inletOutlet faces as this EEqn's assembly evaluates it, before the solve moves he (holdInletOutletT): the
        // inletValue on inflow, the cell's T on outflow, T's own values (inletOutletTK). deviceThermoTBoundary runs first for
        // the liquid's he refValue, which it re-derives on those faces at the current p_b (mixedEnergyFvPatchScalarField's
        // updateCoeffs); its T is overwritten there. The liquid kernel returned the inletValue on every inletOutlet face whatever
        // the flux (the face's fixed mask is its type at set-up), and the gas kernel inverted he_b, the cell's he, where
        // OpenFOAM copies the cell's T. MEASURED on squareBendLiq as shipped (its coded massFlowRate a constant 5), five
        // iterations, every solve pinned: the outlet's T 7.2e-02 from OpenFOAM at iteration 2 and 1.0e-01 at 5, the rest
        // within 8.1e-03 (Arrhenius 6293432).
        if (tIoHold && compressible_ && dbHe_.n)
        {
            // a held T patch (holdEnergyStart) is evaluated here too: Tw.evaluate() in this assembly's updateCoeffs
            // (mixedEnergyFvPatchScalarField.C:118) gives T the blend of the pre-solve cells, while he keeps the held value
            // until the solve. MEASURED on the bc_rows rhoSimpleFoam/uniformMixed three-entry arm with the hold in force here:
            // T held at the file's 350 through iteration 1's thermo.correct() where OpenFOAM's is 0.3 x 350 + 0.7 x 300, k on
            // the patch 2.271e-04 from OpenFOAM's (Arrhenius 6715316); T evaluated here, 2.8e-12 (6715584)
            setHeldEnergyFresh(0);
            deviceThermoTBoundary(dbP_, dp_, dbHe_, th_.he, tc_, &th_.T, &TFixMask_, &TFixBnd_, TioHeld_);
            setHeldEnergyFresh(1);
            const bool haveInletValue = TFixBnd_.size() == static_cast<std::size_t>(dbHe_.n);
            inletOutletTK<<<nBlocks(dbHe_.n), TPB>>>(
                dbHe_.n,
                dbHe_.ioMask.data(),
                dbHe_.bcType.data(),
                dbHe_.faceCell.data(),
                th_.T.data(),
                haveInletValue ? TFixBnd_.data() : nullptr,
                TioHeld_.data());
            cudaCheck(cudaGetLastError(), "inletOutletT");
        }
        deviceSolveEnergy(
            dm,
            dbHe_,
            th_,
            tc_,
            phiInt_,
            phiBnd_,
            divPhiHe,
            ctl_.boundedHe,
            ctl_.limitedHe,   // div(phi,h|e) limitedLinear, from fvSchemes -- was hardcoded false
            ctl_.luHe,        // div(phi,h|e) linearUpwind,   from fvSchemes -- was hardcoded false
            ctl_.nonOrth,
            ctl_.twoBykHe,
            rc_.relaxHe,
            eTol_,              // fvSolution solvers.(h|e).tolerance -- was hardcoded 1e-10
            eRelTol_,           //                        .relTol     -- was hardcoded 0.0
            ctl_.bicgCheckEvery,
            eUseGS_,            //                        .solver smoothSolver -- was hardcoded false
            eAmi,
            eCyc,
            &kineticSrc,
            alphaEffBnd.size() ? &alphaEffBnd : nullptr,
            ctl_.gradHeLimitK,
            fixTActive_ ? &fixTMask_ : nullptr,   // fvOptions fixedTemperatureConstraint (OF eqn.setValues)
            fixTActive_ ? &fixTHe_   : nullptr,   // grad(he) cellLimited coeff, from the gradient linearUpwind names
            heImplicitOut_.size() ? &heImplicitOut_ : nullptr);   // useImplicit's faces (setThermalPatches)

        // the EEqn solve's he.correctBoundaryConditions() evaluates a held T patch's energy face (holdEnergyStart)
        setHeldEnergyFresh(0);
        heldEnergyIdx_.clear();
        // Capture the energy solve's residuals before correctTurbulence() clears the shared report store.
        for (const ScalarSolveEntry& se : turbulenceReport())
            if (se.field == "he")
            { res.he = se.perf.initialResidual; res.heFinal = se.perf.finalResidual; res.heIters = se.perf.nIterations; }

        // OF EEqn.H: `EEqn.solve(); fvOptions.correct(he); thermo.correct();` -- the constraint is applied
        // to he BEFORE the thermo update, so T and every property derived from it come out of the clamped
        // energy. Clamping after thermo.correct() would leave T and he disagreeing for the rest of the step.
        if (limTActive_)
        {
            deviceFvoLimitEnergy(limTCells_, limTMin_, limTMax_, th_.he);
            // OF clamps the he boundary too, but only for selectionMode all (`!cellSetOption::useSubMesh()`).
            if (limTAllCells_ && dbHe_.n > 0)
            {
                DeviceBuffer<scalar> heB;
                deviceBCValue(dbHe_, th_.he, heB);
                deviceFvoLimitEnergyBoundary(dbHe_, limTMin_, limTMax_, heB);
            }
        }

        // OF EEqn.H ends with thermo.correct(), so the PRESSURE equation sees psi/mu/alpha from the
        // just-solved he. brae used to update thermo only after the pressure step, leaving the pEqn on
        // the previous iteration's psi; doing it here is OF's ordering.
        //
        // WHICH FIELDS THIS MOVES IS OF'S DEFINITION, not a decision taken here. hePsiThermo::calculate
        // writes T/psi/mu/alpha and has no rho argument at all; heRhoThermo::calculate writes those AND
        // rho. deviceThermoCorrect dispatches exactly as OF's virtual call does.
        deviceThermoCorrect(th_, dp_, tc_);
        // ...and its patches: T_b from the solved energy, an inletOutlet face's held (the transonic pressure equation's psi_b
        // reads it), and a heRhoThermo's rho_b from the p before the pressure solve, which pEqn.H's `rho = thermo.rho()` takes.
        // squareBend (heRhoThermo, zeroGradient p on its inlet and walls) took rho_b from the solved p instead.
        // CONTROL BRAE_CONTROL_HERHO_RHO_BOUNDARY_POST_SOLVE=1: rho_b from the solved p, as before.
        static const bool heRhoPostSolve = std::getenv("BRAE_CONTROL_HERHO_RHO_BOUNDARY_POST_SOLVE") != nullptr;
        const bool heRhoLag = ofUpdatePoints_ && compressible_ && tc_.rhoThermoType && !heRhoPostSolve;
        if (ofUpdatePoints_ && compressible_)
        {
            deviceThermoTBoundary(dbP_, dp_, dbHe_, th_.he, tc_, &th_.T, &TFixMask_, &TFixBnd_, TBnd_);
            if (tIoHold)
            {
                holdInletOutletT(TBnd_);
            }
            if (heRhoLag)
            {
                // ...on p's patch values as the field holds them (pBoundaryHeld)
                DeviceBuffer<scalar> pbHeld;
                pBoundaryHeld(pbHeld);
                deviceThermoRhoBoundaryFromValues(pbHeld, TBnd_, tc_, rhoBndEEqn_);
            }
        }

        correctPressureVelocity(res);

        // P6: p as pressureControl sees it, before any clamping. Dumped unconditionally (not inside the
        // limiter branch) so the trace has the same six stages whether or not limits are configured.
        if (pTraceActive()) pTraceDump("P6_pPreLimit", pTraceIt_, dp_);

        // pressureControl::limit(p), in OF's position: after the pressure solve and the U correction,
        // BEFORE rho is recomputed. Clamping after rho would let one NaN density through per iteration.
        if (rc_.limitMaxP || rc_.limitMinP)
        {
            deviceLimitPressure(dp_,
                                rc_.limitMinP ? rc_.pMinLimit : -1e300,
                                rc_.limitMaxP ? rc_.pMaxLimit : 1e300);
        }
        // pEqn.H:102-105, `if (pLimited || closedVolume) p.correctBoundaryConditions();`: pressureControl::limit returns true
        // whenever pMin or pMax is set, clipped or not (pressureControl.C:231-258), so p's patches evaluate again here on the
        // corrected U_b and the new flux. A totalPressure face goes back to p0 - 0.5 rho_b |U_b|^2, unrelaxed, rho_b the
        // registered rho from before `rho = thermo.rho()` below. MEASURED on validation/rhoTP (pMin 1000, p relaxation 0.3) at
        // iteration 1: the inlet 100149.3 Pa against OpenFOAM's 100094.8 (Arrhenius 6291525). CONTROL
        // BRAE_CONTROL_RHO_P_LIMIT_NO_BC_EVAL=1: not evaluated again, as before.
        static const bool pLimitNoEval = std::getenv("BRAE_CONTROL_RHO_P_LIMIT_NO_BC_EVAL") != nullptr;
        if ((rc_.limitMaxP || rc_.limitMinP) && ofUpdatePoints_ && !pLimitNoEval && hasTotalP_)
        {
            updateTotalPressure();
        }
        if ((rc_.limitMaxP || rc_.limitMinP) && ofUpdatePoints_ && !pLimitNoEval)
        {
            updateHydrostaticP();
            updatePressureFamilyState();
            // outletMachNumberPressure's on the corrected U_b, replacing p.relax()'s blend of the face (updateOutletMachP)
            updateOutletMachP(2);
        }
        // ...and a fan's or porousBafflePressure's jump: that evaluate finds the pair not updated() (the solve's evaluate
        // cleared the flag), so calcFanJump runs again on the corrected flux and rho's patch value from before `rho =
        // thermo.rho()` below (coupledFvPatchField.C:134-139, fanFvPatchField.C:182-193, porousBafflePressureFvPatchField.C:
        // 131-188), and the next momentum predictor's grad(p) and the write take that jump. MEASURED on the bc rows' fan
        // (rhoSimpleFoam, pMinFactor and pMaxFactor set): OpenFOAM's written jump at iterations 10 and 20 is the curve at the
        // written, corrected phi to 5.8e-16 (local v2412 runs). CONTROL BRAE_CONTROL_RHO_P_LIMIT_NO_FAN_EVAL=1: the jump of
        // the pressure assembly kept
        static const bool pLimitNoFanEval = std::getenv("BRAE_CONTROL_RHO_P_LIMIT_NO_FAN_EVAL") != nullptr;
        if ((rc_.limitMaxP || rc_.limitMinP) && ofUpdatePoints_ && !pLimitNoEval && !pLimitNoFanEval && !fanPairs_.empty())
        {
            computeFanJump();
            applyFanJump();
        }
        // ...and p's two sides of a swirlFanVelocity pair: the same evaluate leaves them the limited cells' with the jump just
        // applied (jumpCyclicFvPatchField.C:95-128), what the next momentum assembly's calcFanJump and EEqn's
        // thermo.correct() read; the corrector's U.correctBoundaryConditions() read them before the limiter. Equal to that
        // read unless the limiter clipped a cell beside the pair (none on the bc_rows baffle)
        if ((rc_.limitMaxP || rc_.limitMinP) && ofUpdatePoints_ && !pLimitNoEval && !swirlPairs_.empty())
        {
            evaluateSwirlPressure();
        }
        // ...and p's coded and expression conditions: that evaluate finds them not updated(), so an exprFixedValue face takes
        // its expression again over p.relax()'s blend (exprFixedValueFvPatchField.C:187-223), and a coded one's redirect
        // runs the snippet and is left updated(), the next pEqn constructor copying that state (codedUpdate). MEASURED on
        // the bc_rows rhoSimpleFoam exprFixedValue p_outlet_time arm (p relaxation 0.3, pMinFactor and pMaxFactor set):
        // without it the outlet held the blend, 100176.69 Pa at step 20 where OpenFOAM's is the expression's 100200, U
        // 4.222e-03 off (Arrhenius 6730351, again 6738231); with it 2.8e-12 (6738230). CONTROL
        // BRAE_CONTROL_RHO_P_LIMIT_NO_CODED_EVAL=1: not evaluated again, as before
        static const bool pLimitNoCodedEval = std::getenv("BRAE_CONTROL_RHO_P_LIMIT_NO_CODED_EVAL") != nullptr;
        if ((rc_.limitMaxP || rc_.limitMinP) && !pLimitNoEval && !pLimitNoCodedEval && codedPAtPressure())
        {
            codedEvaluate(1);
            if (!exprBCs_.empty())
            {
                evaluateExprBCs(1u << 1);
            }
        }
        // ...and fixedMean's and fixedMeanOutletInlet's: that evaluate finds them not updated() and runs their updateCoeffs on
        // the relaxed, limited cells (fixedMeanFvPatchField.C:98-127, fixedMeanOutletInletFvPatchField.C:107-136), which
        // replaces p.relax()'s blend of the face. MEASURED on the bc rows' outlet (p relaxation 0.3, pMinFactor 0.1) with
        // the blend kept: U 1.9e-06 from OpenFOAM at iteration 20 (Arrhenius 6740246). CONTROL
        // BRAE_CONTROL_RHO_FIXED_MEAN_RELAXED_KEPT=1: the blend kept
        static const bool fmRelaxedKept = std::getenv("BRAE_CONTROL_RHO_FIXED_MEAN_RELAXED_KEPT") != nullptr;
        if ((rc_.limitMaxP || rc_.limitMinP) && ofUpdatePoints_ && !pLimitNoEval && !fmRelaxedKept && !fixedMean_.empty())
        {
            updateFixedMean();
        }
        // ...and a freestreamPressure face: that evaluate finds it not updated() (the solve's evaluate cleared the flag), so
        // its updateCoeffs takes the valueFraction from U's patch values as U.correctBoundaryConditions() just left them
        // (freestreamPressureFvPatchScalarField.C:109-121) and the blend is of the relaxed, limited cells
        // (mixedFvPatchField.C:232-250). The face held p.relax()'s blend of the solved face with prevIter until now, and
        // kept it into the next iteration's momentum assembly, its prevIter and the write. MEASURED on the bc_rows
        // rhoSimpleFoam freestreamPressure row (p relaxation 0.3, pMinFactor 0.1, pMaxFactor 2): at iteration 1 every field
        // within ~1e-12 of OpenFOAM's but p on the freestreamPressure face, 2.6e-08, and alphat 2.830e-05 off by
        // iteration 20 (Arrhenius 6711691); with this evaluate 2.2e-12 on freestreamPressure and freestreamVelocity, 2.8e-12 on
        // freestream (6715584). CONTROL BRAE_CONTROL_RHO_FREESTREAM_P_RELAXED_KEPT=1: the relaxed blend kept, as before
        // (2.830e-05 again, 6715596).
        static const bool fsRelaxedKept = std::getenv("BRAE_CONTROL_RHO_FREESTREAM_P_RELAXED_KEPT") != nullptr;
        if ((rc_.limitMaxP || rc_.limitMinP) && ofUpdatePoints_ && !pLimitNoEval && !fsRelaxedKept && freestreamStored())
        {
            deviceUpdateMixedFreestream(
                dbU_,
                dbP_,
                phiBnd_,
                Uk_[0],
                Uk_[1],
                Uk_[2],
                compressible_ ? &rhoBnd_ : nullptr,
                /*which=*/2,
                &UbStored_[0],
                &UbStored_[1],
                &UbStored_[2]);
            DeviceBuffer<scalar> pbEval;
            deviceBCValue(dbP_, dp_, pbEval);
            deviceCopy(pbStored_, pbEval);
        }

        // End of pEqn.H/pcEqn.H. OF does exactly `rho = thermo.rho()` here -- NO thermo.correct() -- so
        // T, psi, mu and alpha keep the values EEqn's thermo.correct() gave them, and only rho moves.
        // Re-running the full update is harmless for those four (he has not changed since the energy
        // solve, so T/psi/mu/alpha come out identical), but NOT for rho, which depends on the p the
        // pressure equation just changed. And what OF's `thermo.rho()` returns depends on the thermo type:
        //
        //     hePsiThermo:  p_*psi_   -> recomputed with the JUST-SOLVED p    (what this line does)
        //     heRhoThermo:  rho_      -> the STORED field, from BEFORE the solve
        //
        // brae accepted heRhoThermo on the grounds that rho == psi*p exactly for perfectGas. That is true
        // of the arithmetic and false of the timing: a heRhoThermo case must carry a rho that LAGS the
        // pressure by one outer iteration. squareBend is heRhoThermo, and its rho was 7.0e-02 off OF at
        // iteration 1 -- which then propagates into phid (+5%) and the whole transonic pressure equation.
        // OF pEqn.H tail: `rho = thermo.rho(); rho.relax();`. deviceThermoRho IS thermo.rho() --
        // p*psi for hePsiThermo, the stored rho_ for heRhoThermo -- so the one-iteration lag a
        // heRhoThermo case carries falls out of OF's own definition instead of a copy-restore dance.
        deviceThermoRho(th_, dp_, tc_, th_.rho);
        // OF pEqn.H: `rho = thermo.rho(); if (!simple.transonic()) { rho.relax(); }` -- the transonic
        // branch does NOT relax rho, because its pressure equation already carries psi*p implicitly and
        // relaxing rho on top of that lags the two against each other. brae relaxed unconditionally; that
        // was invisible while thermo.correct() was overwriting rho anyway, and became a divergence
        // (squareBend -> NaN) the moment the solver rho was separated and the relaxation started working.
        if (!ctl_.transonic) deviceRhoRelax(th_, tc_);
        // from here rho's patch value on a jump pair is the coupled evaluate of these cells (jumpPairRho)
        pairRhoRelaxed_ = pairRhoRelaxed_ || (!ctl_.transonic && tc_.rhoFieldRelaxed);
        // ...and the BOUNDARY half of the same field, with the same factor. OF's rho.relax() relaxes the
        // internal and boundary values of one field together; brae keeps them in two buffers, so both
        // have to be stepped here or the pressure equation reads a relaxed rho inside and an unrelaxed
        // one on the patches.
        if (compressible_)
        {
            deviceThermoTBoundary(dbP_, dp_, dbHe_, th_.he, tc_, &th_.T, &TFixMask_, &TFixBnd_, TBnd_);
            if (tIoHold)
            {
                holdInletOutletT(TBnd_);
            }
            if (heRhoLag && rhoBndEEqn_.size() == static_cast<std::size_t>(dbP_.n))
            {
                deviceCopy(rhoBndP_, rhoBndEEqn_);
            }
            else
            {
                deviceThermoRhoBoundary(dbP_, dp_, TBnd_, tc_, rhoBndP_);
            }
            if (rhoBndPPrev_.size() != rhoBndP_.size()) deviceCopy(rhoBndPPrev_, rhoBndP_);   // never on the
            deviceRhoRelaxBuffer(rhoBndP_, rhoBndPPrev_, tc_);                                 // seeded path
            // a fixedRho patch keeps its value through both (holdFixedRho)
            holdFixedRho();
        }

        // What kEpsilon|kOmegaSST::correct() reads at the patches: mu_b as the EEqn's thermo.correct() left it and nu(patchi)
        // = mu_b/rho_b, rho the one pEqn.H just assigned. They were the step's top values: thermo's rho from before the pressure
        // solve, and T_b from before the energy solve, which a zeroGradient T wall moves (squareBend: k 1.1e-05 off OpenFOAM at
        // iteration 1, Arrhenius 6291525). Under BRAE_CONTROL_RHO_TURB_THERMO_STATE=1 the step's top values, as before.
        if (turbRegistered && compressible_ && rhoBndP_.size() == TBnd_.size())
        {
            deviceThermoMuBoundary(TBnd_, tc_, muBnd_);
            deviceDivide(nuWallBnd_, muBnd_, rhoBndP_);
            deviceGatherWallNu(wfBndIdx_, nuWallBnd_, wfNu_);
        }
        correctTurbulence();
        refreshNutBoundary();   // correctNut's patch nut, as OpenFOAM writes it
        // correctNut's alphat_.correctBoundaryConditions() on alphat's thermal conditions, after the patch nut it reads
        if (alphatThermalValidated_ && ctl_.turbulenceOn)
        {
            updateAlphatThermal();
        }

        // alphat = mut/Prt, for the NEXT iteration's energy equation. Must follow correctTurbulence(),
        // which is what makes nut valid. No-op while laminar (nut empty -> alphat stays zero), so the
        // energy equation is unaffected until phase 4.1 gives the SST a compressible nut.
        deviceAlphat(th_, dnut_, tc_);

        // Continuity. NOTE: with a mass flux this is a MASS residual, not a volumetric one -- the number
        // means something different from the incompressible report even though the code is identical.
        // Flagged in phi-audit.md as an INTERPRET site.
        {
            DeviceBuffer<scalar> divPhi;
            deviceDiv(dm, phiInt_, phiBnd_, divPhi);
            if (hasCyclic_) interfaceAddDiv(cyc_, dm.V, divPhi);   // interface faces are outside the DeviceBoundary
            if (hasAMI_)    interfaceAddDiv(ami_, dm.V, divPhi);   // (see step(): the pEqn's div includes them)
            DeviceBuffer<scalar> R;
            deviceHadamard(R, divPhi, dm.V);
            const scalar sumV = deviceDot(dm.V, ones_) + 1e-300;
            res.contLocal = deviceSumMag(R) / sumV;
            res.contGlobal = deviceDot(R, ones_) / sumV;
        }
        return res;
    }

    namespace
    {
    // wordRe::compile(DETECT) (wordReI.H:117-130, regExpCxx::is_meta, regExpCxxI.H:42-51): solutionControl::read keeps each
    // residualControl name as a wordRe from a plain string (solutionControl.C:69, wordReI.H:286-290), so a name holding one of
    // these characters is a regular expression, matched against the whole field name; any other name is a literal
    bool residualControlIsPattern(const std::string& name)
    {
        return name.find_first_of(".*+?()|[]") != std::string::npos;
    }

    // wordRe::match: a literal compares equal, a pattern matches the whole name. A pattern that does not compile is kept as a
    // literal (wordReI.H:143-147)
    bool residualControlMatches(
        const std::string& name,
        const std::string& field)
    {
        if (!residualControlIsPattern(name)) return name == field;
        try
        {
            return std::regex_match(field, compileFoamRegex(name));
        }
        catch (const std::regex_error&)
        {
            return name == field;
        }
    }

    // BRAE_CONTROL_PIMPLE_RESIDUAL_FINAL: the rule brae had before it took OpenFOAM's: the last solve's FINAL residual tested,
    // and the second outer corrector storing the reference without testing. Deliberately wrong, said once
    bool pimpleResidualFinalControl()
    {
        static const bool on = std::getenv("BRAE_CONTROL_PIMPLE_RESIDUAL_FINAL") != nullptr;
        static bool said = false;
        if (on && !said)
        {
            said = true;
            std::printf("  *** CONTROL BRAE_CONTROL_PIMPLE_RESIDUAL_FINAL: residualControl tests the final residual from the "
                        "third outer corrector on. This run is deliberately wrong. ***\n");
        }
        return on;
    }

    // BRAE_CONTROL_PIMPLE_RESIDUAL_UNSOLVED_U: U recorded at every outer corrector although momentumPredictor off leaves it
    // unsolved (its residuals then zero), so that a U entry is tested as the loop over the entries tested it before brae took
    // OpenFOAM's rule. Deliberately wrong, said once
    bool pimpleResidualUnsolvedUControl()
    {
        static const bool on = std::getenv("BRAE_CONTROL_PIMPLE_RESIDUAL_UNSOLVED_U") != nullptr;
        static bool said = false;
        if (on && !said)
        {
            said = true;
            std::printf("  *** CONTROL BRAE_CONTROL_PIMPLE_RESIDUAL_UNSOLVED_U: residualControl records U when the momentum "
                        "predictor did not solve it. This run is deliberately wrong. ***\n");
        }
        return on;
    }
    }   // namespace

    // meshState::setSolverPerformance (meshStateTemplates.C:33-58) as maxResidual reads it: a field's first solve of the
    // step opens its entry, every later solve replaces the last one's residuals
    void DeviceSimpleSolver::recordOuterSolve(
        const std::string& field,
        scalar initial,
        scalar final)
    {
        for (OuterSolve& s : outerSolves_)
        {
            if (s.field != field) continue;
            s.last = initial;
            s.lastFinal = final;
            return;
        }
        OuterSolve s;
        s.field = field;
        s.first = initial;
        s.last = initial;
        s.lastFinal = final;
        outerSolves_.push_back(s);
    }

    // What brae records is the solves of U (the momentum predictor's) and of p (every pressure corrector's, every
    // non-orthogonal pass). An entry is tested as OpenFOAM tests it when the fields it can match are among those, or are
    // turbulence fields OpenFOAM never tests: with turbOnFinalIterOnly (pimpleControl.C:51-52, default true) the turbulence
    // is solved on the final outer corrector, after the step's last test (pimpleFoam.C:179-183), and the next step's first
    // solve empties the dictionary. Everything else is refused by name: a turbulence field solved on every corrector (brae
    // does not record those solves), a name that is none of these, and on a moving mesh a pattern or pcorr (OpenFOAM records
    // the correctPhi and mesh-motion solves there too).
    void DeviceSimpleSolver::checkOuterResidualControl(bool meshMoves)
    {
        static const char* const turbulenceFields[] = {"k", "epsilon", "omega", "nuTilda"};
        for (const DeviceSimpleControls::OuterResidualControl& rc : ctl_.outerResidualControl)
        {
            const bool flow = residualControlMatches(rc.field, "U") || residualControlMatches(rc.field, "p");
            bool turbulence = false;
            for (const char* f : turbulenceFields)
            {
                if (residualControlMatches(rc.field, f)) turbulence = true;
            }
            if (meshMoves && (residualControlIsPattern(rc.field) || residualControlMatches(rc.field, "pcorr")))
                throw std::runtime_error(
                    "brae: PIMPLE/residualControl entry '" + rc.field + "' on a moving mesh: OpenFOAM records the pcorr and "
                    "mesh-motion solves too, which brae does not. Name U or p.");
            if (turbulence && ctl_.turbulent && !ctl_.turbOnFinalIterOnly)
                throw std::runtime_error(
                    "brae: PIMPLE/residualControl entry '" + rc.field + "' matches a turbulence field, which turbOnFinalIterOnly "
                    "off solves on every outer corrector and OpenFOAM then tests; brae does not record those solves.");
            if (!flow && !turbulence)
                throw std::runtime_error(
                    "brae: PIMPLE/residualControl names field '" + rc.field + "', whose solves brae does not record. Only U "
                    "and p are tested (and the turbulence fields, which OpenFOAM never tests under turbOnFinalIterOnly).");
            if (turbulence && !flow)
                std::printf("  PIMPLE residualControl: %s is never tested: its solves come after the step's last test, as "
                            "in OpenFOAM\n",
                            rc.field.c_str());
        }
    }

    // OF pimpleControl::criteriaSatisfied (pimpleControl.C:61-126), called at the top of outer corrector `corr` (1-based),
    // when the previous ones' solves are in outerSolves_. For each field solved this step, the first residualControl entry
    // that matches it (applyToField, solutionControl.C:142-157) tests the INITIAL residual of the field's LAST solve
    // (maxTypeResidual, solutionControl.C:230-233; a vector's components by cmptMax, an unsolved one left at Zero) against
    // `tolerance`; from the third corrector on also its ratio to the stored reference against `relTol`. The second corrector
    // stores the reference, the INITIAL residual of the field's FIRST solve of the step, and tests `tolerance` alone. A field
    // passes on either test; every tested field must pass, and at least one must have been tested.
    bool DeviceSimpleSolver::outerCriteriaSatisfied(
        int corr,
        int nOuter)
    {
        // no test on the first corrector, nor on the final one: finalIter() is converged_ || corr_ == nCorrPIMPLE_
        // (pimpleControl.C:64, pimpleControlI.H:92-95)
        if (corr == 1 || ctl_.outerResidualControl.empty() || corr == nOuter) return false;
        // storeInitialResiduals(): corr_ == 2 (pimpleControlI.H:79-83)
        const bool storeIni = corr == 2;
        const bool control = pimpleResidualFinalControl();
        // OpenFOAM's ROOTVSMALL in double (doubleScalar.H:65)
        const scalar rootVSmall = 1e-150;
        outerInitialResidual_.resize(ctl_.outerResidualControl.size(), scalar(0));
        bool achieved = true;
        bool checked = false;
        for (const OuterSolve& s : outerSolves_)
        {
            std::size_t fieldi = 0;
            while (fieldi < ctl_.outerResidualControl.size()
                   && !residualControlMatches(ctl_.outerResidualControl[fieldi].field, s.field))
            {
                ++fieldi;
            }
            if (fieldi == ctl_.outerResidualControl.size()) continue;
            const DeviceSimpleControls::OuterResidualControl& rc = ctl_.outerResidualControl[fieldi];
            checked = true;
            const scalar last = control ? s.lastFinal : s.last;
            // A NON-FINITE residual must not silently read as "not converged". Every comparison below is false for NaN,
            // so the field never satisfies its criterion and the outer loop quietly runs every corrector. Measured on an
            // all-Neumann pressure system with no reference cell: p's final residual came back NaN and the loop ran all
            // five correctors while reporting nothing.
            if (!std::isfinite(last))
                throw std::runtime_error(
                    "brae: PIMPLE/residualControl on field '" + s.field + "' read a non-finite residual (" +
                    std::to_string((double)last) + "). The solve produced a non-finite value; continuing would run every "
                    "outer corrector with the control silently disabled. Check the pressure reference (pRefCell/pRefValue) "
                    "on a closed domain.");
            const bool absCheck = last < rc.absTol;
            bool relCheck = false;
            if (storeIni)
            {
                outerInitialResidual_[fieldi] = s.first;
            }
            else
            {
                const scalar relative = last / (outerInitialResidual_[fieldi] + rootVSmall);
                relCheck = relative < rc.relTol;
            }
            achieved = achieved && (absCheck || relCheck);
        }
        if (control && storeIni) return false;
        return checked && achieved;
    }


    DeviceSimpleSolver::~DeviceSimpleSolver()
    {
        // Every buffer this object owns goes back to the device pool here, and the pool reissues a
        // freed block to the next same-size request -- so the next solver can receive these very
        // addresses. Captured CUDA graphs key on pointers and would see nothing change; the generation
        // is what tells them. See deviceGraphGeneration() in reductions.cu for the measurement.
        bumpDeviceGraphGeneration();
    }


    DeviceSimpleResidual DeviceSimpleSolver::pimpleStep(scalar deltaT, int nOuterCorrectors, int nCorrectors,
                                                       const std::function<void(int)>& moveMesh)
    {
        const DeviceMesh& dm = dm_;
        // THE FIRST mesh update runs BEFORE advanceTime, not inside the loop with the others.
        //
        // OpenFOAM ages its fields (++runTime) and then updates the mesh, because phi.oldTime() is a
        // stored field it reads LAZILY in pEqn, by which point the geometry is current. brae builds the
        // old flux EAGERLY -- advanceTime turns Uf.oldTime() into phiOld against the current Sf -- so
        // running it on pre-move geometry pairs an old face velocity with old areas, which is neither
        // form OpenFOAM has. Measured: with the first update moved after advanceTime, movingCone went
        // 3.6e-03 -> 8.0e-03, mixerVesselAMI2D 8.8e-03 -> 1.9e-02 and oscillatingInletACMI2D
        // 1.3e-02 -> 2.0e-02. The additional moveMeshOuterCorrectors updates DO belong inside the loop:
        // by then the fields are aged and only the geometry is being re-converged.
        const int nOuter = nOuterCorrectors > 0 ? nOuterCorrectors : 1;
        const int nCorr  = nCorrectors      > 0 ? nCorrectors      : 1;
        if (!outerControlChecked_)
        {
            checkOuterResidualControl(static_cast<bool>(moveMesh));
            outerControlChecked_ = true;
        }
        // the step's first solve empties OpenFOAM's solverPerformanceDict (meshStateTemplates.C:44-49); no test reads it
        // before then
        outerSolves_.clear();
        int nRan = 0;
        // the mesh's finalIteration flag at each move, which the motion solve's solverDict() reads: pimpleControl::loop
        // sets it before the loop's body runs mesh.update() (pimpleControl.C:251-254), and the first corrector is the
        // final one when there is only one (criteriaSatisfied never holds on it, pimpleControl.C:64)
        motionFinalIteration_ = (nOuter == 1);
        // phi_0 on a moving mesh whose start held it (setPhiOldCarried): the flux the previous step left, which storeOldTimes
        // stores at phi's first change of this step -- after the move, so it is kept here, before the move's correctPhi
        // rewrites phi
        if (phiOldCarried_)
        {
            deviceCopy(phiCarriedInt_, phiInt_);
            deviceCopy(phiCarriedBnd_, phiBnd_);
            if (hasCyclic_ && cyc_.phi.size())
            {
                deviceCopy(cycPhiCarried_, cyc_.phi);
            }
            if (hasAMI_ && ami_.phi.size())
            {
                deviceCopy(amiPhiCarried_, ami_.phi);
            }
        }
        if (moveMesh) moveMesh(0);
        advanceTime(deltaT);                                  // store oldTime() + set deltaT/deltaT0 for ddtCoeffs()
        enterOpenFoamUpdatePoints();
        DeviceSimpleResidual res;
        for (int oc = 0; oc < nOuter; ++oc)
        {
            // OF pimpleControl::loop -> mesh.data().setFinalIteration(true) on the LAST outer corrector.
            // That is the flag the bare solve() in UEqn.H and the turbulence models pick up, so U and
            // k/epsilon are on their Final entries for the whole of this iteration.
            // OF pimpleControl::finalIter() = converged_ || corr_ == nCorrPIMPLE_. residualControl can
            // therefore make an EARLIER iteration the final one: when the criteria are met at the top of
            // an iteration, OF flags that iteration final, runs it, and leaves the loop.
            // OF calls criteriaSatisfied() at the TOP of loop(), reading the residuals the PREVIOUS
            // iteration left in solverPerformanceDict -- so convergence detected here makes THIS
            // iteration the final one, not the next. Checking after the body instead runs one iteration
            // too many, which is what the contract test caught.
            // OF pimpleFoam.C:140 -- mesh.controlledUpdate() runs on the first outer iteration, or on
            // every one when moveMeshOuterCorrectors is set. Everything geometric that follows (AMI
            // rebuild, moving-wall velocity, wall distance, correctPhi) is the callback's business.
            // The criteria come first, as in pimpleControl::loop: they read the previous corrector's residuals only, and
            // the move on this corrector solves on the Final entry when they make it the last.
            if (!ctl_.outerResidualControl.empty() && !outerConverged_)
                outerConverged_ = outerCriteriaSatisfied(oc + 1, nOuter);
            if (moveMesh && oc > 0 && ctl_.moveMeshOuterCorrectors)
            {
                motionFinalIteration_ = (oc == nOuter - 1) || outerConverged_;
                moveMesh(oc);
            }
            ctl_.finalIter = (oc == nOuter - 1) || outerConverged_;
            outerPass_ = oc;
            if (ctl_.solveFlow)
            {
            solveMomentumPredictor(res);                     // momentum incl. implicit ddt
            // UEqn.H's solve of U, when the predictor ran: one SolverPerformance<vector>, cmptMax over the solved
            // components (solutionControl.C:232-233; an unsolved one is Zero, fvMatrixSolve.C:142-164). With
            // momentumPredictor off UEqn.H never calls solve (UEqn.H:19-24) and pEqn.H sets U from HbyA (pEqn.H:61-62), so
            // nothing of U's enters the store and criteriaSatisfied, looping over the store (pimpleControl.C:75-81), never
            // tests a U entry: p (and a turbulence field solved before a test) decide alone
            const bool uSolved = res.solvedU[0] > 0 || res.solvedU[1] > 0 || res.solvedU[2] > 0;
            if (pimpleResidualUnsolvedUControl() || uSolved)
            {
                const scalar ui[3] = {res.Ux, res.Uy, res.Uz};
                const scalar uf[3] = {res.UxFinal, res.UyFinal, res.UzFinal};
                scalar initial = 0;
                scalar final = 0;
                for (int kk = 0; kk < 3; ++kk)
                {
                    if (res.solvedU[kk] <= 0) continue;
                    initial = std::max(initial, ui[kk]);
                    final = std::max(final, uf[kk]);
                }
                recordOuterSolve("U", initial, final);
            }
            for (int pc = 0; pc < nCorr; ++pc)               // PIMPLE pressure (inner) correctors
            {
                // ...p is different: pEqn.H asks for p.select(pimple.finalInnerIter()), which is the LAST
                // pressure corrector regardless of which outer iteration this is, unless the case set
                // finalOnLastPimpleIterOnly. The non-orth half of finalInnerIter() is applied inside
                // correctPressureVelocity, which owns that loop.
                ctl_.finalInner = (pc == nCorr - 1) && (!ctl_.finalOnLastPimpleIterOnly || ctl_.finalIter);
                ctl_.innerCorrector = pc;   // the flux-conditional patches' lag -- see correctPressureVelocity
                correctPressureVelocity(res);
            }
            }   // solveFlow
            // OF pimpleFoam.C: `if (pimple.turbCorr()) { laminarTransport.correct(); turbulence->correct(); }`
            // with turbCorr() = !turbOnFinalIterOnly || finalIter(). The outer loop iterates the
            // pressure-velocity coupling; the turbulence transport is advanced ONCE per time step unless
            // the case asks otherwise. Correcting it every outer iteration integrates the model
            // nOuterCorrectors times per physical step -- a different equation, not a tighter solve.
            ++outerIterations_;
            if (!ctl_.turbOnFinalIterOnly || ctl_.finalIter)
            {
                correctTurbulence();
                refreshNutBoundary();   // correctNut's patch nut, as OpenFOAM writes it
                ++turbCorrections_;
            }
            nRan = oc + 1;
            if (ctl_.finalIter) break;   // OF leaves the loop after running the final iteration
        }
        // pimpleControl::loop's closing line (pimpleControl.C:213-239): converged in the correctors run, or, with a
        // residualControl and more than one corrector asked for, not converged within them
        if (outerConverged_)
            std::printf("PIMPLE: converged in %d iterations\n", nRan);
        else if (!ctl_.outerResidualControl.empty() && nOuter != 1)
            std::printf("PIMPLE: not converged within %d iterations\n", nOuter);
        outerConverged_ = false;
        ctl_.finalIter = false;    // the steady path and anything outside the loop read the base entries
        motionFinalIteration_ = false;
        ctl_.finalInner = false;
        // continuity errors on the corrected flux (identical to step()).
        {
            DeviceBuffer<scalar> divPhi;
            deviceDiv(dm, phiInt_, phiBnd_, divPhi);
            if (hasCyclic_) interfaceAddDiv(cyc_, dm.V, divPhi);   // interface faces are outside the DeviceBoundary
            if (hasAMI_)    interfaceAddDiv(ami_, dm.V, divPhi);   // (see step(): the pEqn's div includes them)
            DeviceBuffer<scalar> R;
            deviceHadamard(R, divPhi, dm.V);
            const scalar sumV = deviceDot(dm.V, ones_) + 1e-300;
            res.contLocal  = deviceSumMag(R) / sumV;
            res.contGlobal = deviceDot(R, ones_) / sumV;
        }
        return res;
    }

    void DeviceSimpleSolver::lesCalculatedNut(
        const DeviceBuffer<scalar>& gradU,
        const DeviceBuffer<scalar>* const* UbStored)
    {
        const int nB = dbU_.comp[0].n;
        if (nB == 0)
        {
            return;
        }
        DeviceBuffer<scalar> gradB;
        deviceBoundaryGradU(dm_, dbU_, Uk_[0], Uk_[1], Uk_[2], gradU, gradB, UbStored);
        DeviceBuffer<scalar> smallB;
        smallB.copyFrom(std::vector<scalar>(static_cast<std::size_t>(nB), scalar(1e-15)));   // SMALL, LESdelta's boundary
        if (ctl_.wale)
        {
            deviceWaleNut(nB, gradB, smallB, ctl_.waleCoeffs, lesNutCalcB_, &smallB);
        }
        else
        {
            deviceSmagorinskyNut(nB, gradB, smallB, ctl_.smagCoeffs, lesNutCalcB_, &smallB);
        }
    }

    // The geometric LES width the case's `delta` selects, as the constructor takes it: maxDeltaxyz, or cubeRootVol; under
    // vanDriest the width it wraps, always. Empty when cbrt(V) is cubeRootVol (deltaCoeff 1 on a 3-D mesh), which every
    // consumer then takes from the current volumes in its own kernel, and under IDDES (IDDESDelta builds its own).
    std::vector<scalar> DeviceSimpleSolver::lesGeometricWidth(
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<FvPatch>& fvp) const
    {
        static const bool deltaCbrt = std::getenv("BRAE_CONTROL_LES_DELTA_CBRT") != nullptr;
        if (ctl_.lesDeltaMax)
        {
            return cellMaxDeltaFaceNormal(m, g, ctl_.lesDeltaCoeff);
        }
        if (ctl_.lesVanDriest)
        {
            return cpu::LESdelta::cubeRootVol(m, g, fvp, ctl_.lesCubeRootCoeff);
        }
        if (deltaCbrt || ctl_.iddes)
        {
            return {};
        }
        const cpu::LESdelta::GeometricDirections gd = cpu::LESdelta::geometricDirections(m, fvp);
        if (ctl_.lesCubeRootCoeff != scalar(1) || gd.nD == 2)
        {
            return cpu::LESdelta::cubeRootVol(m, g, fvp, ctl_.lesCubeRootCoeff);
        }
        return {};
    }

    // The LES width on a moved mesh. OpenFOAM recomputes it in LESModel::correct, when the mesh is changing
    // (cubeRootVolDelta.C, maxDeltaxyz.C: correct()), and vanDriest's wall distance at every move (wallDistAddressing::
    // movePoints; vanDriest's wallDistAddressing::New(mesh) takes the constructor's updateInterval 1, wallDistAddressing.H:220,
    // not the case's wallDist entry) and its geometric width at its own correct (vanDriestDelta::correct). brae computed
    // both once, at the start. vanDriest's are read only by its calcDelta, so they are rebuilt here; a plain width
    // is also read by DEShybrid in the momentum equation, before the correction, so it takes effect at the next turbulence
    // correction (takeLesWidthAfterMove), as OpenFOAM's. A width brae takes as cbrt(V) in the kernels (empty lesDelta_)
    // follows the moved volumes by itself. CONTROL BRAE_CONTROL_LES_GEOMETRY_FROZEN=1: the start's, as before.
    // CONTROL BRAE_CONTROL_LES_WIDTH_AT_MOVE=1: the moved width taken at the move, so DEShybrid reads it a correction early.
    void DeviceSimpleSolver::refreshLesGeometry(
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<FvPatch>& fvp)
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_LES_GEOMETRY_FROZEN") != nullptr;
        static const bool atMove = std::getenv("BRAE_CONTROL_LES_WIDTH_AT_MOVE") != nullptr;
        if (frozen || !ctl_.turbulent)
        {
            return;
        }
        if (ctl_.lesVanDriest)
        {
            vdGeom_.copyFrom(lesGeometricWidth(m, g, fvp));
            std::vector<label> cellWall;
            vdY_.copyFrom(cellWallDist(m, g, fvp, nullptr, nullptr, true, nullptr, nullptr, &cellWall));
            vdCellWall_.copyFrom(cellWall);
            return;
        }
        if ((ctl_.les || ctl_.des) && lesDelta_.size() > 0)
        {
            lesWidthMoved_.copyFrom(lesGeometricWidth(m, g, fvp));
            lesWidthStale_ = true;
            if (atMove)
            {
                takeLesWidthAfterMove();
            }
        }
    }

    // LESModel::correct's delta().correct(), on a mesh that moved since the last one: the width refreshLesGeometry staged.
    // DEShybrid's held width, when it holds one, is taken here too: the width this correction computes is the one the next
    // momentum equation reads
    void DeviceSimpleSolver::takeLesWidthAfterMove()
    {
        if (desWidthHeld_.size() > 0)
        {
            holdDesHybridWidth();
        }
        if (!lesWidthStale_)
        {
            return;
        }
        deviceCopy(lesDelta_, lesWidthMoved_);
        lesWidthStale_ = false;
    }

    // The delta field DEShybrid's entry names (DEShybrid's lookupObject(deltaName_)): `hmax`, IDDESDelta's (refused without
    // IDDES, where OpenFOAM's lookup fails); `delta`, the LES model's -- IDDESDelta's own under IDDES, else lesDelta_ (empty:
    // cubeRootVol, as the sensor's kernel takes it from the volumes). The scheme must agree with the model rather than pick a
    // second, different width. CONTROL BRAE_CONTROL_DESHYBRID_LES_DELTA=1: lesDelta_ whatever the entry names, as before
    const DeviceBuffer<scalar>* DeviceSimpleSolver::desHybridDelta() const
    {
        static const bool lesDeltaOnly = std::getenv("BRAE_CONTROL_DESHYBRID_LES_DELTA") != nullptr;
        if (!lesDeltaOnly && ctl_.desCoeffs.deltaField == 1)
        {
            if (!ctl_.iddes)
            {
                throw std::runtime_error("brae: div(phi,U) Gauss DEShybrid names `hmax`, a field only IDDESDelta "
                                         "registers; OpenFOAM's lookup fails without it, and so does brae.");
            }
            return &hmax_;
        }
        if (!lesDeltaOnly && ctl_.iddes)
        {
            return &iddesDelta_;
        }
        return &lesDelta_;
    }

    // DEShybrid looks the LES delta up in the momentum equation (DEShybrid.H calcBlendingFactor), before LESModel::correct
    // recomputes it on the moved mesh (cubeRootVolDelta.C:128-134, IDDESDelta.C:194-201, each only when the mesh is
    // changing), so it reads the width of the last correction. A width brae holds as a field is staged that way
    // (takeLesWidthAfterMove). cbrt(V), which the sensor takes from the volumes, and IDDES's hmax and delta, which
    // refreshWallDistance rebuilds at the move, were read as moved; they are held here, before the time loop and at each
    // turbulence correction. CONTROL BRAE_CONTROL_DESHYBRID_WIDTH_AT_MOVE=1: not held, the moved mesh's, as before.
    void DeviceSimpleSolver::holdDesHybridWidth()
    {
        static const bool atMove = std::getenv("BRAE_CONTROL_DESHYBRID_WIDTH_AT_MOVE") != nullptr;
        if (!ctl_.desHybrid || atMove)
        {
            return;
        }
        const DeviceBuffer<scalar>* dd = desHybridDelta();
        if (dd == &lesDelta_ && lesDelta_.size() > 0)
        {
            return;
        }
        desWidthIsVolume_ = dd->size() == 0;
        deviceCopy(desWidthHeld_, desWidthIsVolume_ ? dm_.V : *dd);
    }

    void DeviceSimpleSolver::updateVanDriestDelta()
    {
        if (ctl_.vdCalcInterval <= 0)
        {
            return;
        }
        if (ctl_.vdCalcInterval > 1)
        {
            if (timeIndex_ < 0)
            {
                throw std::runtime_error("brae: vanDriest's calcInterval reads the run's time index, which the driver did "
                                         "not set (setTimeIndex)");
            }
            if (timeIndex_ % ctl_.vdCalcInterval != 0)
            {
                return;
            }
        }
        // CONTROL BRAE_CONTROL_VANDRIEST_GEOMETRIC=1: the geometric delta it wraps, never damped
        static const bool geometricOnly = std::getenv("BRAE_CONTROL_VANDRIEST_GEOMETRIC") != nullptr;
        if (geometricOnly)
        {
            deviceCopy(lesDelta_, vdGeom_);
            return;
        }
        const int nWall = static_cast<int>(vdWallBnd_.size());
        if (nutBndAll_.size() != nuBndConst_.size())
        {
            throw std::logic_error("brae: vanDriest needs nut's boundary values, which no assembly has made yet");
        }
        DeviceBuffer<scalar> ub[3];
        for (int k = 0; k < 3; ++k)
        {
            deviceBCValue(dbU_.comp[k], Uk_[k], ub[k]);
        }
        DeviceBuffer<scalar> ystar;
        ystar.resize(static_cast<std::size_t>(nWall > 0 ? nWall : 1));
        if (nWall > 0)
        {
            vanDriestYstarKernel<<<nBlocks(nWall), TPB>>>(nWall, vdWallBnd_.data(), dbU_.comp[0].faceCell.data(),
                                                          dbU_.comp[0].deltaCoeffs.data(), ub[0].data(), ub[1].data(),
                                                          ub[2].data(), Uk_[0].data(), Uk_[1].data(), Uk_[2].data(),
                                                          nutBndAll_.data(), ctl_.nu, ystar.data());
            cudaCheck(cudaGetLastError(), "vanDriestYstar");
        }
        if (lesDelta_.size() != static_cast<std::size_t>(nC_))
        {
            lesDelta_.resize(static_cast<std::size_t>(nC_));
        }
        vanDriestDeltaKernel<<<nBlocks(nC_), TPB>>>(nC_, vdCellWall_.data(), ystar.data(), vdY_.data(), vdGeom_.data(),
                                                     ctl_.vdKappa, ctl_.vdCdelta, ctl_.vdAplus, lesDelta_.data());
        cudaCheck(cudaGetLastError(), "vanDriestDelta");
    }

    void DeviceSimpleSolver::setAmiJumpPair(
        const AmiJumpPair& f,
        const std::vector<scalar>& Jown,
        std::vector<scalar>& into) const
    {
        for (label i = 0; i < f.nOwn; ++i)
        {
            into[static_cast<std::size_t>(f.ownStart + i)] = Jown[static_cast<std::size_t>(i)];
        }
        // the non-owner's jump(): cyclicAMIPatch().interpolate(nbrPatch.jump()), the owner's jump AMI-interpolated onto
        // this side (fixedJumpAMIFvPatchField.C:113-133), and patchNeighbourField negates it there (jumpCyclicAMI
        // FvPatchField.C:126-130)
        for (label i = 0; i < f.nNbr; ++i)
        {
            scalar v = 0;
            const label b = f.nbrOff[static_cast<std::size_t>(i)];
            const label e = f.nbrOff[static_cast<std::size_t>(i) + 1];
            for (label k = b; k < e; ++k)
            {
                v += f.nbrW[static_cast<std::size_t>(k)]*Jown[static_cast<std::size_t>(f.nbrFace[static_cast<std::size_t>(k)])];
            }
            into[static_cast<std::size_t>(f.nbrStart + i)] = -v;
        }
    }

    void DeviceSimpleSolver::computeFanJump()
    {
        // uniformJumpAMI: the owner's jumpTable(t) at this assembly's time (uniformJumpAMIFvPatchField.C:107-121);
        // fixedJumpAMI is held from construction. CONTROL BRAE_CONTROL_UNIFORM_JUMP_FROZEN=1, as the cyclic's: the table
        // read at the first assembly's time and held
        if (!amiJumpPairs_.empty() && pAmiJump_.size())
        {
            static const bool frozen = std::getenv("BRAE_CONTROL_UNIFORM_JUMP_FROZEN") != nullptr;
            static const scalar firstTime = time_;
            for (const AmiJumpPair& f : amiJumpPairs_)
            {
                if (f.spec.kind != JumpCyclicSpec::Kind::Uniform)
                {
                    continue;
                }
                const std::vector<scalar> J(static_cast<std::size_t>(f.nOwn), f.spec.table.value(frozen ? firstTime : time_));
                setAmiJumpPair(f, J, pAmiJumpPending_);
            }
        }
        if (fanPairs_.empty() || !pJump_.size())
        {
            return;
        }
        const std::vector<scalar> phiCyc = cyc_.phi.host();
        // rhoSimpleFoam's mass flux: a fan's and a porousBafflePressure's jump read it divided by rho's patch value on the
        // owner side (setCompressible), the registered rho's (th_.rho) as this corrector finds it
        std::vector<scalar> rhoCells;
        if (compressible_)
        {
            rhoCells = th_.rho.host();
        }
        for (FanPair& f : fanPairs_)
        {
            std::vector<scalar> phip(phiCyc.begin() + f.ownStart, phiCyc.begin() + f.ownStart + f.n);
            // mode nonDimensional reads rpm and dm at the step's time (fanFvPatchFields.C:125-126)
            f.curve.setTime(time_);
            // fixedJump: held from construction; uniformJump and porousBafflePressure: their own rule (jumpPairJump)
            if (!f.isFan && f.spec.kind == JumpCyclicSpec::Kind::Fixed)
            {
                continue;
            }
            std::vector<scalar> rhoB;
            if (compressible_ && (f.isFan || f.spec.kind == JumpCyclicSpec::Kind::Porous))
            {
                rhoB = jumpPairRho(f, rhoCells);
            }
            // fanFvPatchFields.C:55-64: volFlowRate = max(phi_p, 0), divided by rho_p under a mass flux
            if (f.isFan && !rhoB.empty())
            {
                for (label i = 0; i < f.n; ++i)
                {
                    phip[static_cast<std::size_t>(i)] /= rhoB[static_cast<std::size_t>(i)];
                }
            }
            const std::vector<scalar> J = f.isFan ? f.curve.jump(fvp_[static_cast<std::size_t>(f.ownPatch)], phip)
                                                  : jumpPairJump(f, phip, rhoB);
            for (label i = 0; i < f.n; ++i)
            {
                pJumpPending_[static_cast<std::size_t>(f.ownStart + i)] = J[static_cast<std::size_t>(i)];
                pJumpPending_[static_cast<std::size_t>(f.nbrStart + i)] = -J[static_cast<std::size_t>(i)];
            }
        }
    }

    std::vector<scalar> DeviceSimpleSolver::jumpPairJump(
        const FanPair& f,
        const std::vector<scalar>& phip,
        const std::vector<scalar>& rhoB) const
    {
        const FvPatch& pp = fvp_[static_cast<std::size_t>(f.ownPatch)];
        const std::size_t n = static_cast<std::size_t>(f.n);
        std::vector<scalar> J(n, scalar(0));
        if (f.spec.kind == JumpCyclicSpec::Kind::Uniform)
        {
            // uniformJumpFvPatchField.C:111-125: setJump(jumpTable(t)) with t the time of this assembly.
            // CONTROL BRAE_CONTROL_UNIFORM_JUMP_FROZEN=1: the table read at the first assembly's time and held
            static const bool frozen = std::getenv("BRAE_CONTROL_UNIFORM_JUMP_FROZEN") != nullptr;
            static const scalar firstTime = time_;
            const scalar v = f.spec.table.value(frozen ? firstTime : time_);
            std::fill(J.begin(), J.end(), v);
            return J;
        }
        // porousBafflePressureFvPatchField.C:137-180, the shared law (porousBafflePressureJump): a kinematic p takes the
        // jump as it is, rhoSimpleFoam's p in Pa under its mass flux times rho_p (:174-180). nu_p is the constant laminar
        // nu, mu_b/rho_p under the mass flux (setCompressible refuses a Sutherland mu)
        const bool massFlux = !rhoB.empty();
        std::vector<scalar> nu(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            nu[i] = massFlux ? tc_.mu0/rhoB[i] : ctl_.nu;
        }
        return porousBafflePressureJump(f.spec, pp, phip, rhoB, nu, massFlux, massFlux);
    }

    std::vector<scalar> DeviceSimpleSolver::jumpPairRho(
        const FanPair& f,
        const std::vector<scalar>& rhoCells) const
    {
        // before the first rho.relax() of a start with no rho file: createFields' copy of thermo.rho() on the pair
        // (revalidateAfterThermo). After it, and from a rho file (its cyclic patch evaluates on construction,
        // cyclicFvPatchField.C:75-78): the coupled evaluate of the cells, w rho_own + (1 - w) rho_nbr
        // (coupledFvPatchField.C:134-152). CONTROL BRAE_CONTROL_JUMP_PAIR_RHO_OWN_CELL=1: the owner cell's rho
        static const bool ownCell = std::getenv("BRAE_CONTROL_JUMP_PAIR_RHO_OWN_CELL") != nullptr;
        if (!pairRhoRelaxed_ && !f.rhoStart.empty() && !ownCell)
        {
            return f.rhoStart;
        }
        std::vector<scalar> r(static_cast<std::size_t>(f.n));
        for (std::size_t i = 0; i < r.size(); ++i)
        {
            const scalar ro = rhoCells[static_cast<std::size_t>(f.ownCells[i])];
            const scalar rn = rhoCells[static_cast<std::size_t>(f.nbrCells[i])];
            r[i] = ownCell ? ro : f.ownW[i]*ro + (scalar(1) - f.ownW[i])*rn;
        }
        return r;
    }

    void DeviceSimpleSolver::setJumpPairStartPressure(const std::vector<std::pair<label, std::vector<scalar>>>& byOwnerPatch)
    {
        for (const auto& b : byOwnerPatch)
        {
            for (FanPair& f : fanPairs_)
            {
                if (f.ownPatch == b.first && b.second.size() == static_cast<std::size_t>(f.n))
                {
                    f.pStart = b.second;
                }
            }
        }
    }

    bool DeviceSimpleSolver::applyFanJump()
    {
        // CONTROL BRAE_CONTROL_FAN_JUMP_FROM_PHIHBYA=1: the jump from the pair's flux as it stands here, phiHbyA's
        static const bool fromPhiHbyA = std::getenv("BRAE_CONTROL_FAN_JUMP_FROM_PHIHBYA") != nullptr;
        if (fromPhiHbyA)
        {
            computeFanJump();
        }
        bool moved = false;
        if (!amiJumpPairs_.empty() && pAmiJump_.size() && pAmiJumpPending_ != pAmiJumpHost_)
        {
            pAmiJumpHost_ = pAmiJumpPending_;
            pAmiJump_.copyFrom(pAmiJumpHost_);
            moved = true;
        }
        if (fanPairs_.empty() || !pJump_.size() || pJumpPending_ == pJumpHost_)
        {
            return moved;
        }
        pJumpHost_ = pJumpPending_;
        // same size, so the same device block: a captured graph that reads pJump_ reads the new values
        pJump_.copyFrom(pJumpHost_);
        return true;
    }

    void DeviceSimpleSolver::setAmiDdtMask(
        const std::vector<AMIInterface>& amis)
    {
        std::vector<scalar> mask;
        for (const AMIInterface& a : amis)
        {
            mask.insert(mask.end(), a.ownCell.size(), a.acmi ? scalar(1) : scalar(0));
            amiHasAcmi_ = amiHasAcmi_ || a.acmi;
        }
        amiDdtMask_.copyFrom(mask);
    }

    std::map<std::string, std::vector<scalar>> DeviceSimpleSolver::fixedFluxPressureGradients(
        const std::vector<FvPatch>& fvp) const
    {
        std::map<std::string, std::vector<scalar>> out;
        if (dbP_.nSnGradFaces == 0)
        {
            return out;
        }
        const std::vector<label> mask = dbP_.snGradMask.host();
        const std::vector<scalar> g = dbP_.refGrad.host();
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type) || fvp[pi].size == 0)
            {
                continue;
            }
            const std::size_t st = static_cast<std::size_t>(patchStart_[pi]);
            if (!mask[st])
            {
                continue;
            }
            out[fvp[pi].name] = std::vector<scalar>(g.begin() + static_cast<std::ptrdiff_t>(st),
                                                    g.begin() + static_cast<std::ptrdiff_t>(st + static_cast<std::size_t>(fvp[pi].size)));
        }
        return out;
    }

    std::map<std::string, std::pair<std::vector<scalar>, std::vector<scalar>>> DeviceSimpleSolver::fanPatchValues(
        const std::vector<FvPatch>& fvp) const
    {
        std::map<std::string, std::pair<std::vector<scalar>, std::vector<scalar>>> out;
        // a jump cyclicAMI pair: each side's evaluate, w*p_own + (1 - w)*(interp(p) - jump) (coupledFvPatchField::
        // evaluate over jumpCyclicAMIFvPatchField::patchNeighbourField, :96-133), and the owner's jump, which
        // fixedJumpAMIFvPatchField::write writes on the owner side only (:163-175)
        if (!amiJumpPairs_.empty() && hasAMI_)
        {
            DeviceBuffer<scalar> fv;
            deviceAmiFaceValue(ami_, dp_, fv, pAmiJumpPtr());
            const std::vector<scalar> h = fv.host();
            const bool appliedAmi = pAmiJump_.size() > 0;
            for (const AmiJumpPair& f : amiJumpPairs_)
            {
                const auto o = h.begin() + f.ownStart;
                const auto nb = h.begin() + f.nbrStart;
                std::vector<scalar> jo(static_cast<std::size_t>(f.nOwn), scalar(0));
                if (appliedAmi)
                {
                    jo.assign(pAmiJumpHost_.begin() + f.ownStart, pAmiJumpHost_.begin() + f.ownStart + f.nOwn);
                }
                out[fvp[static_cast<std::size_t>(f.ownPatch)].name] = {std::vector<scalar>(o, o + f.nOwn), jo};
                out[fvp[static_cast<std::size_t>(f.nbrPatch)].name] = {std::vector<scalar>(nb, nb + f.nNbr), {}};
            }
        }
        if (fanPairs_.empty())
        {
            return out;
        }
        const std::vector<scalar> pc = dp_.host();
        const bool applied = pJump_.size() > 0;
        for (const FanPair& f : fanPairs_)
        {
            const std::size_t n = static_cast<std::size_t>(f.n);
            std::vector<scalar> vo(n);
            std::vector<scalar> vn(n);
            std::vector<scalar> jo(n);
            for (std::size_t i = 0; i < n; ++i)
            {
                const scalar J = applied ? pJumpHost_[static_cast<std::size_t>(f.ownStart) + i] : scalar(0);
                const scalar po = pc[static_cast<std::size_t>(f.ownCells[i])];
                const scalar pn = pc[static_cast<std::size_t>(f.nbrCells[i])];
                vo[i] = f.ownW[i]*po + (scalar(1) - f.ownW[i])*(pn - J);
                vn[i] = f.nbrW[i]*pn + (scalar(1) - f.nbrW[i])*(po + J);
                jo[i] = J;
            }
            out[fvp[static_cast<std::size_t>(f.ownPatch)].name] = {vo, jo};
            out[fvp[static_cast<std::size_t>(f.nbrPatch)].name] = {vn, {}};   // the neighbour writes no jump
        }
        return out;
    }

    void DeviceSimpleSolver::uploadSwirlJump()
    {
        if (swirlPairs_.empty())
        {
            return;
        }
        std::vector<scalar> h[3];
        for (int k = 0; k < 3; ++k)
        {
            h[k].assign(static_cast<std::size_t>(cyc_.n), scalar(0));
        }
        for (const SwirlPair& s : swirlPairs_)
        {
            for (label i = 0; i < s.n; ++i)
            {
                const vector& J = s.jump[static_cast<std::size_t>(i)];
                const scalar c[3] = {J.x, J.y, J.z};
                for (int k = 0; k < 3; ++k)
                {
                    h[k][static_cast<std::size_t>(s.ownStart + i)] = c[k];
                    h[k][static_cast<std::size_t>(s.nbrStart + i)] = -c[k];
                }
            }
        }
        for (int k = 0; k < 3; ++k)
        {
            cyc_.uJump[k].copyFrom(h[k]);
        }
    }

    void DeviceSimpleSolver::setSwirlStartPressure(const std::vector<std::pair<label, std::vector<scalar>>>& byPatch)
    {
        for (SwirlPair& s : swirlPairs_)
        {
            for (const auto& e : byPatch)
            {
                if (e.first != s.ownPatch && e.first != s.nbrPatch)
                {
                    continue;
                }
                if (static_cast<label>(e.second.size()) != s.n)
                {
                    throw std::runtime_error("brae: p's `value` on the swirlFanVelocity pair's patch '"
                                             + fvp_[static_cast<std::size_t>(e.first)].name + "' has "
                                             + std::to_string(e.second.size()) + " values on a patch of "
                                             + std::to_string(s.n) + " faces.");
                }
                (e.first == s.ownPatch ? s.pOwn : s.pNbr) = e.second;
            }
        }
    }

    std::vector<std::pair<label, std::vector<scalar>>> DeviceSimpleSolver::jumpPatchStartValues(
        const FieldData<scalar>& pFd,
        const std::vector<FvPatch>& fvp)
    {
        std::vector<std::pair<label, std::vector<scalar>>> out;
        for (const PatchFieldData<scalar>& pd : pFd.boundary)
        {
            const bool jumpType = pd.type == "fan" || pd.type == "fixedJump" || pd.type == "uniformJump"
                               || pd.type == "porousBafflePressure";
            if (!jumpType || !pd.hasValue)
            {
                continue;
            }
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (fvp[pi].name != pd.name)
                {
                    continue;
                }
                const std::size_t n = static_cast<std::size_t>(fvp[pi].size);
                std::vector<scalar> v = pd.valueUniform ? std::vector<scalar>(n, pd.uniformValue) : pd.values;
                if (v.size() == n)
                {
                    out.push_back({static_cast<label>(pi), std::move(v)});
                }
            }
        }
        return out;
    }

    void DeviceSimpleSolver::evaluateSwirlPressure()
    {
        if (swirlPairs_.empty())
        {
            return;
        }
        const std::vector<scalar> pc = dp_.host();
        const bool applied = pJump_.size() > 0 && !pJumpHost_.empty();
        for (SwirlPair& s : swirlPairs_)
        {
            for (label i = 0; i < s.n; ++i)
            {
                const std::size_t k = static_cast<std::size_t>(i);
                const scalar J = applied ? pJumpHost_[static_cast<std::size_t>(s.ownStart + i)] : scalar(0);
                const scalar po = pc[static_cast<std::size_t>(s.ownCells[k])];
                const scalar pn = pc[static_cast<std::size_t>(s.nbrCells[k])];
                s.pOwn[k] = s.ownW[k]*po + (scalar(1) - s.ownW[k])*(pn - J);
                s.pNbr[k] = s.nbrW[k]*pn + (scalar(1) - s.nbrW[k])*(po + J);
            }
        }
    }

    void DeviceSimpleSolver::updateSwirlJump(
        scalar t,
        bool afterPressure)
    {
        if (swirlPairs_.empty())
        {
            return;
        }
        static const bool ignored = std::getenv("BRAE_CONTROL_SWIRL_JUMP_IGNORED") != nullptr;
        if (ignored)
        {
            return;
        }
        for (SwirlPair& s : swirlPairs_)
        {
            if (!compressible_)
            {
                s.jump = swirlFanJump(s.spec, t, s.pOwn, s.pNbr, s.tanDir, s.rMag);
                continue;
            }
            // rhoSimpleFoam's phi is a mass flux, so deltaP is divided by rho's patch value on the owner side
            // (swirlFanVelocityFvPatchField.C:55-58), as it stands at this read (swirlPairRho)
            const std::vector<scalar> rhoB = swirlPairRho(s, afterPressure);
            s.jump = swirlFanJump(s.spec, t, s.pOwn, s.pNbr, s.tanDir, s.rMag, &rhoB);
            if (!afterPressure)
            {
                s.pOwnThermo = s.pOwn;
            }
        }
        uploadSwirlJump();
    }

    std::vector<scalar> DeviceSimpleSolver::swirlPairRho(
        const SwirlPair& s,
        bool afterPressure) const
    {
        const std::size_t n = static_cast<std::size_t>(s.n);
        std::vector<scalar> r(n);
        if (afterPressure)
        {
            // pcEqn.H:1's `rho = thermo.rho()` copied heRhoThermo's rho_ onto the registered rho, patch values included
            // (setCompressible refuses pEqn.H and hePsiThermo): on the pair rho(p_b, T_b) as this iteration's EEqn
            // thermo.correct() formed it (heRhoThermo.C:102-140), p_b the owner's value the momentum assembly found (p
            // has not moved between them) and T_b = THE(he_b), he_b the coupled evaluate of the solved he, which for an
            // hConst perfectGas is the same interpolation of T's cells, rho = p/(R T) (perfectGasI.H)
            const std::vector<scalar> Tc = th_.T.host();
            for (std::size_t i = 0; i < n; ++i)
            {
                const scalar To = Tc[static_cast<std::size_t>(s.ownCells[i])];
                const scalar Tn = Tc[static_cast<std::size_t>(s.nbrCells[i])];
                const scalar Tb = s.ownW[i]*To + (scalar(1) - s.ownW[i])*Tn;
                r[i] = s.pOwnThermo[i]/(tc_.R*Tb);
            }
            return r;
        }
        // the momentum assembly: before the first rho.relax() of a start with no rho file, createFields' copy of thermo's
        // rho(p_b, T_b) (rhoStart, revalidateAfterThermo); after it, and from a rho file (its cyclic patch evaluates on
        // construction, cyclicFvPatchField.C:75-78), the coupled evaluate of the registered rho's cells, w rho_own +
        // (1 - w) rho_nbr (coupledFvPatchField.C:134-152), which rho.relax() leaves (GeometricField.C:1094,
        // GeometricFieldFunctions.C:99)
        if (!pairRhoRelaxed_ && !s.rhoStart.empty())
        {
            return s.rhoStart;
        }
        const std::vector<scalar> rc = th_.rho.host();
        for (std::size_t i = 0; i < n; ++i)
        {
            const scalar ro = rc[static_cast<std::size_t>(s.ownCells[i])];
            const scalar rn = rc[static_cast<std::size_t>(s.nbrCells[i])];
            r[i] = s.ownW[i]*ro + (scalar(1) - s.ownW[i])*rn;
        }
        return r;
    }

    std::map<std::string, std::pair<std::vector<vector>, std::vector<vector>>> DeviceSimpleSolver::swirlPatchValues(
        const std::vector<FvPatch>& fvp) const
    {
        std::map<std::string, std::pair<std::vector<vector>, std::vector<vector>>> out;
        if (swirlPairs_.empty())
        {
            return out;
        }
        const std::vector<scalar> u[3] = {Uk_[0].host(), Uk_[1].host(), Uk_[2].host()};
        const auto cellU = [&](label c)
        {
            const std::size_t j = static_cast<std::size_t>(c);
            return vector{u[0][j], u[1][j], u[2][j]};
        };
        for (const SwirlPair& s : swirlPairs_)
        {
            const std::size_t n = static_cast<std::size_t>(s.n);
            std::vector<vector> vo(n);
            std::vector<vector> vn(n);
            for (std::size_t i = 0; i < n; ++i)
            {
                const vector& J = s.jump[i];
                const vector Uo = cellU(s.ownCells[i]);
                const vector Un = cellU(s.nbrCells[i]);
                vo[i] = s.ownW[i]*Uo + (scalar(1) - s.ownW[i])*(Un - J);
                vn[i] = s.nbrW[i]*Un + (scalar(1) - s.nbrW[i])*(Uo + J);
            }
            out[fvp[static_cast<std::size_t>(s.ownPatch)].name] = {vo, s.jump};
            out[fvp[static_cast<std::size_t>(s.nbrPatch)].name] = {vn, {}};   // the neighbour writes no jump
        }
        return out;
    }

    std::map<std::string, std::string> DeviceSimpleSolver::swirlWriteEntries(int precision) const
    {
        std::map<std::string, std::string> out;
        for (const SwirlPair& s : swirlPairs_)
        {
            out[fvp_[static_cast<std::size_t>(s.ownPatch)].name] = swirlFanWriteTail(s.spec, precision);
        }
        return out;
    }

    void DeviceSimpleSolver::setMRF(
        const MRFZone& z,
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<std::string>& nonRotating)
    {
        mrf_ = buildDeviceMRF(z, m, g, fvp_, nonRotating);
        deviceMrfApplyFrameFlux(mrf_, +1.0, phiInt_, phiBnd_);     // initial phi -> relative (OF createFields)
        // NOTE: MRF is NOT applied to the cyclic/cyclicAMI interface flux. Ground truth: OF never combines MRF with
        // cyclicAMI (0/12 MRF tutorials use AMI, all use conformal multi-zone meshes; rotating AMI is done by a
        // MOVING MESH in transient solvers, not MRF). So there is no MRF x AMI pattern to support here.
    }

    void DeviceSimpleSolver::setFvOptions(const FvOptionsData& fo)
    {
        hasFvoMom_ = fo.hasMomentum;
        if (fo.hasMomentum)
        {
            for (int c = 0; c < 3; ++c)
                fvoMomSu_[c].copyFrom(fo.momSu[c]);
            if (!fo.momSp.empty()) fvoMomSp_.copyFrom(fo.momSp);
        }
        for (const auto& s : fo.scaSu)
            fvoScaSu_[s.first].copyFrom(s.second);   // scalar (k/epsilon/...) sources
        for (const auto& s : fo.scaSp)
            fvoScaSp_[s.first].copyFrom(s.second);
        if (fo.porActive)
        {
            por_.active = true;
            por_.d = fo.porD;
            por_.f = fo.porF;
            por_.fixed = fo.porFixed;                                  // porosityModels::fixedCoeff
            por_.rhoRef = fo.porRhoRef;
            for (int k = 0; k < 9; ++k) { por_.fa[k] = fo.porAlphaT[k]; por_.fb[k] = fo.porBetaT[k]; }
            por_.cells.copyFrom(fo.porCells);
        }
        if (fo.mvfActive)
        {
            mvfActive_ = true;
            mvfRelax_ = fo.mvfRelax;
            const scalar m = std::sqrt(fo.mvfUbar.x*fo.mvfUbar.x + fo.mvfUbar.y*fo.mvfUbar.y + fo.mvfUbar.z*fo.mvfUbar.z);
            mvfUbarMag_ = m;
            mvfFlowDir_ = m > 0 ? vector{fo.mvfUbar.x/m, fo.mvfUbar.y/m, fo.mvfUbar.z/m} : vector{1,0,0};
            std::vector<scalar> m01(nC_, fo.mvfCells.empty() ? 1.0 : 0.0);   // selectionMode all -> ones; cellZone -> 1 in zone
            for (label c : fo.mvfCells)
                if (c >= 0 && c < nC_) m01[c] = 1.0;
            mvfMask01_.copyFrom(m01);
            deviceHadamard(mvfMaskV_, dm_.V, mvfMask01_);                     // maskV = V in the selection (0 else)
            mvfVtot_ = deviceSumMag(mvfMaskV_);                               // total selection volume
        }
        if (!fo.fixScaVals.empty() && !fo.fixScaCells.empty())
        {
            std::vector<label> mask(nC_, 0);
            for (label c : fo.fixScaCells) if (c >= 0 && c < nC_) mask[c] = 1;
            fixScaMask_.copyFrom(mask);
            const auto itk = fo.fixScaVals.find("k");
            if (itk != fo.fixScaVals.end()) { fixScaK_ = true; fixScaKVal_.copyFrom(std::vector<scalar>(nC_, itk->second)); }
            // the "second" turbulence scalar: epsilon on kEpsilon, omega on kOmegaSST -- brae holds both in de_
            auto ite = fo.fixScaVals.find(ctl_.sst ? "omega" : "epsilon");
            if (ite != fo.fixScaVals.end()) { fixScaE_ = true; fixScaEVal_.copyFrom(std::vector<scalar>(nC_, ite->second)); }
        }
        // BOTH fvOptions below turn a TEMPERATURE into an ENERGY with hConstTToHe, and both then keep the
        // result as a SCALAR. That is exact for a perfect gas, where he is a linear, pressure-independent
        // function of T. It is wrong twice over for a liquid: the correlation is a 5th-order polynomial,
        // and under sensibleInternalEnergy e = h(T) - p/rho(T) varies with pressure, so a single scalar
        // cannot represent the limit across the field at all.
        //
        // REFUSED RATHER THAN APPROXIMATED. Converting properly means carrying per-cell energy limits
        // recomputed against the live p, which is a real change and one no case in the suite exercises
        // yet (squareBendLiq sets no fvOptions). Silently converting with the gas formula is what the
        // rest of this fix exists to eliminate -- a plausible number from an inapplicable equation.
        if (tc_.model == ThermoModel::liquidH2O && (fo.fixTActive || fo.limTActive))
        {
            throw std::runtime_error(
                "brae: fvOptions limitTemperature/fixedTemperatureConstraint are not supported on the "
                "liquid thermo path yet. Both convert a temperature limit into a single energy scalar "
                "using the perfect-gas relation; for a liquid the energy is a polynomial in T and, under "
                "sensibleInternalEnergy, also depends on p, so the limit is a field rather than a "
                "constant. Remove the source, or run this case on the perfect-gas path.");
        }
        if (fo.fixTActive)
        {
            // OF: eqn.setValues(cells_, thermo.he(thermo.p(), Tuni, cells_)). The temperature is converted
            // ONCE with the case thermo, exactly as limitTemperature's limits are.
            fixTActive_ = true;
            std::vector<label> mask(nC_, 0);
            for (label c : fo.fixTCells) if (c >= 0 && c < nC_) mask[c] = 1;
            fixTMask_.isWallCell.copyFrom(mask);
            fixTHe_.copyFrom(std::vector<scalar>(nC_, hConstTToHe(fo.fixTTemp, tc_)));
        }
        if (fo.limTActive)
        {
            limTActive_ = true;
            limTAllCells_ = fo.limTAllCells;
            // OF converts the two TEMPERATURE limits into ENERGY limits once, with the case's own thermo
            // (limitTemperature.C: heMin = thermo.he(p, Tmin, cells)), and clamps he. With hConst the
            // conversion is exact and p-independent, so the two limits are scalars rather than fields.
            limTMin_ = hConstTToHe(fo.limTMin, tc_);
            limTMax_ = hConstTToHe(fo.limTMax, tc_);
            std::vector<label> tc = fo.limTCells;
            if (tc.empty())   // selectionMode all
            {
                tc.resize(nC_);
                for (label c = 0; c < nC_; ++c) tc[c] = c;
            }
            limTCells_.copyFrom(tc);
        }
        if (fo.limUActive)
        {
            limUActive_ = true;
            limUMax_ = fo.limUMax;
            std::vector<label> lc = fo.limUCells;
            if (lc.empty())   // selectionMode all
            {
                lc.resize(nC_);
                for (label c = 0; c < nC_; ++c)
                    lc[c] = c;
            }
            limUCells_.copyFrom(lc);
        }
        if (fo.vdcActive)
        {
            vdcActive_ = true;
            vdcUMax_ = fo.vdcUMax;
            vdcC_ = fo.vdcC;
            std::vector<label> vc = fo.vdcCells;
            if (fo.vdcAll)   // selectionMode all; an EMPTY cellZone selection damps nothing (a part may hold none of it)
            {
                vc.resize(nC_);
                for (label c = 0; c < nC_; ++c)
                    vc[c] = c;
            }
            vdcCells_.copyFrom(vc);
        }
        if (fo.adActive)
        {
            adActive_ = true;
            adDisks_.clear();
            adDisks_.resize(fo.adDisks.size());
            for (std::size_t di = 0; di < fo.adDisks.size(); ++di)
            {
                const auto& src = fo.adDisks[di];
                auto& d = adDisks_[di];
                d.diskDir = src.diskDir;
                d.area    = src.area;
                d.a       = src.a;
                std::vector<scalar> dm01(nC_, 0.0);
                for (label c : src.diskCells)
                    if (c>=0 && c<nC_) dm01[c] = 1.0;
                DeviceBuffer<scalar> dmask;
                dmask.copyFrom(dm01);
                deviceHadamard(d.maskVDisk, dm_.V, dmask);
                d.vtot = deviceSumMag(d.maskVDisk);   // V in THIS disk / its own total volume
                std::vector<scalar> mon(nC_, 0.0);
                for (label c : src.monitorCells)
                    if (c>=0 && c<nC_) mon[c] = 1.0;
                d.monMask01.copyFrom(mon);
                d.nmon = (scalar)src.monitorCells.size();
            }
        }
        fvoCount_ = fo.count;
    }

}  // namespace brae
