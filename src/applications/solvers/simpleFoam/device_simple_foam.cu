// Out-of-line definitions of brae::DeviceSimpleSolver, moved from device_simple_foam.cuh so brae_core compiles the
// SIMPLE solver bodies ONCE (every consumer TU used to re-parse ~1000 lines of inline CUDA). Bodies are verbatim;
// the class declaration (members + method signatures) stays in the header. Prerequisite for the PIMPLE solver,
// which reuses solveMomentumPredictor / correctPressureVelocity / correctTurbulence under a transient loop.
#include <functional>
#include <limits>
#include "les_delta_cpp.cuh"   // cubeRootVol (3-D and 2-D) for the device LES width
#include "device_simple_foam.cuh"
#include "device_P1.cuh"   // the radiation fvOption's P1 on the EEqn (enableRadiation)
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
#include "device_simple_foam/bc_wall_function_kernels.H"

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

// |b - A psi| summed over the cells, over the norm factor: a solve's TRUE final residual, recomputed from the matrix it
// was handed (deviceJacobiBiCGStab reports its recurrence's), as interFoam's deviceTrueResidual
scalar amiTrueResidual(
    const DeviceLduView& A,
    const DeviceBuffer<scalar>& b,
    const DeviceBuffer<scalar>& psi,
    scalar normFactor)
{
    DeviceBuffer<scalar> Ax(b.size());
    DeviceBuffer<scalar> r(b.size());
    deviceAmul(A, psi, Ax, /*onField=*/true);
    deviceCopy(r, b);
    deviceAxpy(-1.0, Ax, r);
    return deviceSumMag(r)/normFactor;
}

// the solve met neither its tolerance nor its relTol, however it stopped
bool solveMissed(
    const DeviceSolverPerf& perf,
    scalar tol,
    scalar relTol)
{
    return !(perf.finalResidual < tol || (relTol > scalar(0) && perf.finalResidual < relTol*perf.initialResidual));
}

// the solve met neither its tolerance nor its relTol and used every iteration it was allowed
bool solveLeftShort(
    const DeviceSolverPerf& perf,
    scalar tol,
    scalar relTol,
    int maxIter)
{
    const bool converged = perf.finalResidual < tol
                        || (relTol > scalar(0) && perf.finalResidual < relTol*perf.initialResidual);
    return !converged && perf.nIterations >= maxIter;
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

#include "device_simple_foam/bc_turbulence_switch_rules.H"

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
    #include "device_simple_foam/bc_start_value_helpers.H"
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
        // It is assessed here, on the start mesh, and again at every AMI rebuild of a moving mesh (pimpleStep's 1b): a
        // pair that conforms as meshed stops conforming once a side turns, and the pressure must then leave the CG it
        // was assessed for -- the user's decision of 2026-12-18 (assessAmiConformity). MEASURED (Arrhenius 6894251, the
        // release, which assessed it once): a rotor annulus faceted as its stator, conforming as meshed and turned 4
        // degrees a step -- the AMG-PCG on the turned pair ran its 5,000 iterations to a residual of 3.4e+14 in the first
        // step and the run stopped at 0.02 (tests/pimple_ami_conformity_changes_vs_openfoam.sh).
        assessAmiConformity(amis, fvp, -1);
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
        #include "device_simple_foam/setup_jump_pairs.H"
        dbU_  = buildDeviceVectorBoundary(U, fvp, g);
        dbP_  = buildDeviceBoundary(p, fvp, g);
        #include "device_simple_foam/setup_start_values.H"
        #include "device_simple_foam/setup_swirl_fan.H"
        #include "device_simple_foam/setup_pressure_constraint.H"
        #include "device_simple_foam/setup_wall_nut.H"
        #include "device_simple_foam/setup_velocity_patches.H"
        #include "device_simple_foam/setup_pressure_family.H"
        #include "device_simple_foam/setup_flow_rate_patches.H"
        #include "device_simple_foam/setup_stored_mixed.H"
        #include "device_simple_foam/setup_turbulent_inlets.H"
        #include "device_simple_foam/setup_mapped.H"
        #include "device_simple_foam/setup_start_evaluate.H"
        #include "device_simple_foam/setup_update_flags.H"
        #include "device_simple_foam/setup_wall_functions.H"
        #include "device_simple_foam/setup_boundary_masks.H"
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
        // kept for a rebuild of the hierarchy when an AMI pair comes back to conforming (buildPressureAmg)
        amgIntOwn_ = ownerInt;
        amgIntNei_ = neiInt;
        amgIntFw_ = fwAMG;
        amgCycOwn_.clear();
        amgCycNbr_.clear();
        amgCycFw_.clear();
        for (const CyclicInterface& c : cyclics)
        {
            for (std::size_t i = 0; i < c.faceCells.size(); ++i)
            {
                amgCycOwn_.push_back(c.faceCells[i]);
                amgCycNbr_.push_back(c.nbrFaceCells[i]);
                // |Sf| of this patch face, the same geometric weight the internal faces carry.
                amgCycFw_.push_back(fvp[c.patch].magSf[i]);
            }
        }
        ctorMark("pre-AMG");
        buildPressureAmg(hasAMI_ ? buildAMIInterfaces(m, g, fvp) : std::vector<AMIInterface>(),
                         /*mayUseCache*/true);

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
        #include "device_simple_foam/setup_wedge_start.H"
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
        #include "device_simple_foam/setup_turbulence_fields.H"
        dnut_.copyFrom(nv);
        nuConst_.copyFrom(std::vector<scalar>(nC_, ctl_.nu));
        zeroSrc_.copyFrom(std::vector<scalar>(nC_, 0.0));
        zeroBndU_.copyFrom(std::vector<scalar>(dbU_.n, 0.0));
        ones_.copyFrom(std::vector<scalar>(nC_, 1.0));            // unit vector for the OF normFactor
        if (stageDumpActive() && y_.size()) stageDump("stage_y", y_);   // wall distance (SST F1/F2)
        validateTurbulence();                                    // OF turbulenceModel ctor bound() + simpleFoam.C:92 validate()
    }

    #include "device_simple_foam/bc_coded_expr.H"

    #include "device_simple_foam/bc_rho_start_state.H"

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

    // U's smoothSolver on a mesh with a coupled pair: OpenFOAM's sweep carries the pair, its term moved to the right-hand
    // side at the top of every sweep (deviceSymGaussSeidel). This took Jacobi-BiCGStab there, the case's smoother
    // substituted: rotatingFanInRoom's U was 4.3e-05 and omega 7% off OpenFOAM's after one step (Arrhenius 6895528).
    // CONTROL BRAE_CONTROL_INTERFACE_GS_BICGSTAB=1: Jacobi-BiCGStab on such a mesh, as before.
    bool DeviceSimpleSolver::interfaceGsBicgstab() const
    {
        static const bool control = std::getenv("BRAE_CONTROL_INTERFACE_GS_BICGSTAB") != nullptr;
        return control && (hasCyclic_ || hasAMI_);
    }

    std::string DeviceSimpleSolver::momentumSolverName() const
    {
        if (colourU_)
        {
            return ctl_.gsUSym ? "smoothSolver[colourSymGaussSeidel]" : "smoothSolver[colourGaussSeidel]";
        }
        if (ctl_.gsU && !interfaceGsBicgstab())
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
    // CONTROL BRAE_CONTROL_SIGMA_SYMMETRY_PER_COMPONENT=1: each of sigma's six components takes its own patch value on a
    // symmetry plane (the cell's, as for a scalar), as before.
    static bool sigmaSymmetryPerComponent()
    {
        static const bool on = std::getenv("BRAE_CONTROL_SIGMA_SYMMETRY_PER_COMPONENT") != nullptr;
        return on;
    }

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
        // limitFuncs::magSqr(sigma), which for a symmTensor is tr(sigma) (LimitFuncs.C:54-62), so ONE limiter
        // per face serves all six components -- which is also why the limiter field is built once, out here.
        // tr(sigma)'s patch values are the trace of sigma's own, the symmetry planes' mirrored ones included.
        // magSqr was used before: sigma_xx and sigma_yy 5% off at planarContraction's re-entrant corner at
        // step 2, 2e-5 with `Gauss upwind` in both codes.
        // CONTROL BRAE_CONTROL_SIGMA_LIMITER_MAGSQR=1: magSqr(sigma), with the cells' values on the patches, as before.
        static const bool limiterMagSqr = std::getenv("BRAE_CONTROL_SIGMA_LIMITER_MAGSQR") != nullptr;
        DeviceBuffer<scalar> trSig, mgx, mgy, mgz, trBnd;
        const bool vanAlbada = ctl_.divSigmaVanAlbada;
        if (vanAlbada && limiterMagSqr)
        {
            deviceSymmMagSqr(nC_, sig_, trSig);
            deviceBCValue(dbExtrap_, trSig, trBnd);
            deviceGaussGrad(dm, trSig, trBnd, mgx, mgy, mgz);
        }
        else if (vanAlbada)
        {
            deviceSymmTrace(sig_, trSig);
            DeviceBuffer<scalar> sigBnd[6];
            for (int q = 0; q < 6; ++q)
            {
                deviceBCValue(dbSig_[q], sig_[q], sigBnd[q]);
            }
            if (!sigmaSymmetryPerComponent())
            {
                deviceSymmTensorSymmetryValues(dm, dbU_.comp[0], sig_, sigBnd);
            }
            deviceSymmTrace(sigBnd, trBnd);
            deviceGaussGrad(dm, trSig, trBnd, mgx, mgy, mgz);
        }
        const DdtCoeffs ddtc = ddtCoeffs(ddtScheme_, deltaT_, deltaT0_, ocCoeff_, cnWarm_);
        DeviceBuffer<scalar> zeroD(std::vector<scalar>(static_cast<std::size_t>(nC_), scalar(0)));
        DeviceBuffer<scalar> divU;
        deviceDiv(dm, phiInt_, phiBnd_, divU);
        // sigma stops where its own entry says (sigma, or sigmaFinal on PIMPLE's final iteration: fvMatrix.C:1536-1542).
        // It solved on the turbulence slot's tolerance and relTol, never read in a laminar case, and the old cap: on
        // planarContraction, two steps with every entry 1e-14, sigma stayed 3e-5 off OpenFOAM's after the limiter fix.
        // CONTROL BRAE_CONTROL_SIGMA_STOP_FROM_TURBULENCE=1: the turbulence slot's figures, as before.
        static const bool sigmaStopFromTurbulence = std::getenv("BRAE_CONTROL_SIGMA_STOP_FROM_TURBULENCE") != nullptr;
        if (!sigmaStopFromTurbulence)
        {
            ctl_.requireFinalEntry(ctl_.finalIter, ctl_.sigmaFinalMissing, "sigmaFinal");
        }
        const ScalarStopRule sigmaStop = sigmaStopFromTurbulence
                                             ? ScalarStopRule{ctl_.keTol(), ctl_.keRelTol(), kUnreadEntryMaxIter, 0}
                                             : ScalarStopRule{ctl_.sigmaTol(),
                                                              ctl_.sigmaRelTol(),
                                                              ctl_.sigmaMaxIter(),
                                                              ctl_.sigmaMinIter()};
        // ...and runs the smoother its entry names, symGaussSeidel in both tutorials, in OpenFOAM's cell order, with the
        // entry's nSweeps: every component on its own, as fvMatrix<symmTensor>::solveSegregated solves them. It ran
        // BiCGStab before, whatever the entry said: planarContraction end to end 3.2e-6 off OpenFOAM at 0.01 with every
        // other defect fixed, where OpenFOAM's own envelope is 6.2e-8. The device sweep carries no cyclic or AMI
        // interface, so on such a mesh (planarPoiseuille) the scalar transport still runs BiCGStab, and says so.
        // CONTROL BRAE_CONTROL_SIGMA_BICGSTAB=1: BiCGStab whatever the entry names, as before.
        static const bool sigmaBiCGStab = std::getenv("BRAE_CONTROL_SIGMA_BICGSTAB") != nullptr;
        const bool sigmaGS = ctl_.sigmaGS() && !sigmaBiCGStab;
        if (sigmaGS && (hasCyclic_ || hasAMI_))
        {
            static bool told = false;
            if (!told)
            {
                noticeApproximated("solvers/sigma smoother",
                                   std::string("case asks a GaussSeidel smoothSolver; brae's device sweep does not carry a ")
                                       + (hasAMI_ ? "cyclicAMI" : "cyclic")
                                       + " interface, so sigma is solved by BiCGStab on this mesh, under the entry's "
                                         "tolerance, relTol, maxIter and minIter");
                told = true;
            }
        }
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
                ctl_.relaxSigma, sigmaStop, ctl_.bicgCheckEvery, /*useGS=*/sigmaGS,
                [&](DeviceBuffer<scalar>& diag, DeviceBuffer<scalar>& src)
                { deviceMaxwellReaction(dm.V, rLambda, P[k], diag, src); },
                nullptr, nullptr, hasAMI_ ? &ami_ : nullptr, hasCyclic_ ? &cyc_ : nullptr, sDdt,
                nullptr, scalar(0), /*boundPositive=*/false,   // sigma is NOT positive-definite: it has negative components
                /*fvoSetMask=*/nullptr, /*fvoSetVal=*/nullptr,
                // the shared tr(sigma) limiter -- one per face for all six components (LimitFuncs.C:54-62)
                vanAlbada ? &trSig : nullptr, vanAlbada ? &mgx : nullptr,
                vanAlbada ? &mgy : nullptr, vanAlbada ? &mgz : nullptr,
                /*precon=*/nullptr,
                sigmaGS ? ctl_.sigmaNSweeps() : 1,
                ctl_.sigmaGSSym());
        }
    }

    // BRAE_SYM_CHECK=1: print the no-penetration oracle on the boundary velocity correctTurbulence
    // hands the closures. Off by default; it reads three boundary arrays back to the host per call.
    static bool symCheckOn()
    {
        static const bool on = std::getenv("BRAE_SYM_CHECK") != nullptr;
        return on;
    }

    #include "device_simple_foam/bc_atm_wall_z0.H"

    void DeviceSimpleSolver::correctTurbulence(bool releaseGradUMemo)
    {
        applyAtmZ0Time();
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
        #include "device_simple_foam/stage_turbulence_updates.H"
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
                                             ctl_.keTol(), ctl_.keRelTol(), ctl_.bicgCheckEvery,
                                             ctl_.lmSchemeRead ? ctl_.boundedLM : ctl_.bounded, ctl_.nonOrth,
                                             ctl_.gsEps, hasAMI_ ? &ami_ : nullptr, hasCyclic_ ? &cyc_ : nullptr, reDdt, giDdt,   // LM transition ddt
                                             // div(phi,ReThetat) and div(phi,gammaInt) as the case names them where
                                             // the driver reads them (simpleFoam, transitionScalarScheme); upwind
                                             // where it does not (pimpleFoam), as before
                                             ctl_.lmSchemeRead && ctl_.limitedLM, ctl_.lmSchemeRead && ctl_.luLM, ctl_.gsKESym,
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

    #include "device_simple_foam/bc_flow_rate_inlet.H"

    #include "device_simple_foam/bc_nut_boundary.H"

    #include "device_simple_foam/bc_thermo_patch_values.H"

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
        heldPressureFaces(pB);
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

    std::vector<double> DeviceSimpleSolver::bodyForcePatchSums(
        DeviceForceFaces& faces,
        std::vector<label>& selected,
        const std::vector<label>& patches,
        const std::vector<FvPatch>& fvp,
        scalar rhoP,
        scalar rhoV,
        scalar pRef,
        const vector& origin)
    {
        if (selected != patches || faces.patchOffset.size() != patches.size() + 1)
        {
            // a face's place in the boundary arrays counts every non-coupled patch, empty ones included (ForcesFO)
            std::vector<label> slot(fvp.size(), -1);
            label offset = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                slot[pi] = offset;
                offset += fvp[pi].size;
            }
            std::vector<label> bnd;
            faces.patchOffset.assign(1, 0);
            for (const label pi : patches)
            {
                const std::size_t k = static_cast<std::size_t>(pi);
                if (k >= fvp.size() || slot[k] < 0)
                {
                    throw std::runtime_error("brae pimpleFoam: a moving body's patch is not a non-coupled patch of the mesh");
                }
                for (label i = 0; i < fvp[k].size; ++i)
                {
                    bnd.push_back(slot[k] + i);
                }
                faces.patchOffset.push_back(static_cast<int>(bnd.size()));
            }
            faces.nFaces = static_cast<int>(bnd.size());
            faces.bnd.copyFrom(bnd);
            selected = patches;
        }
        // CONTROL BRAE_CONTROL_BODY_LOAD_GEOMETRY_STALE=1: the selection's Sf and Cf kept from the first update, where the mesh
        // moves under them -- deliberately wrong
        static const bool geometryStale = std::getenv("BRAE_CONTROL_BODY_LOAD_GEOMETRY_STALE") != nullptr;
        if (!geometryStale || faces.Sf.size() != static_cast<std::size_t>(3)*faces.nFaces)
        {
            deviceForceFacesGeometry(faces, dm_);
        }
        else
        {
            static bool said = false;
            if (!said)
            {
                said = true;
                std::printf("  *** CONTROL MODE: the body's load keeps the face geometry of its first update. This run is "
                            "deliberately wrong. ***\n");
            }
        }
        return forcePatchSums(faces, rhoP, rhoV, pRef, origin);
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

    #include "device_simple_foam/bc_start_values.H"

    #include "device_simple_foam/bc_fixed_mean_p.H"

    #include "device_simple_foam/bc_normal_ramps.H"

    #include "device_simple_foam/bc_pressure_family.H"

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
        #include "device_simple_foam/stage_ueqn_first_updates.H"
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
        #include "device_simple_foam/stage_ueqn_updates.H"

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
        #include "device_simple_foam/stage_ueqn_nut_boundary.H"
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
            // a symmetry plane's value is the TENSOR mirrored, not each component's own extrapolation: sigma_xy is
            // zero on planarPoiseuille's centreline (basicSymmetryFvPatchField.C:99-116). Per component, U was 2.75e-5
            // out at step 2 in the three cells beside it, and 3e-12 with the centreline a plain patch in both codes.
            if (!sigmaSymmetryPerComponent())
            {
                deviceSymmTensorSymmetryValues(dm, dbU_.comp[0], sig_, sBnd);
            }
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
        heldPressureFaces(pbv);   // ...and on the held faces what p.relax() left (setHeldPressureFaces)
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
            if (ctl_.gsU && !interfaceGsBicgstab())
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
        #include "device_simple_foam/stage_ueqn_solve_evaluate.H"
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
        // ...and its correct(U) on the solved velocity, inside UEqn.H's `if (momentumPredictor)` after the solve (UEqn.H:23):
        // the flow-rate kick U += rAU*dGradP on the selection, which H() then reads from the selection's neighbours. brae
        // corrected only after the pressure correctors. MEASURED on LES/periodicHill/transient (inletCellZone, the cells
        // beside the inlet pair) from steadyState's 1500, every solve tight: U 8.5e-05 rms off OpenFOAM on the zone at step
        // 1, 2.4e-05 on the outlet's column across the pair, 2.7e-07 mid-channel (Arrhenius 6902155). CONTROL
        // BRAE_CONTROL_MVF_PREDICTOR_CORRECT_OMITTED=1: no correct after the predictor, as before
        static const bool mvfPredictorCorrectOmitted = std::getenv("BRAE_CONTROL_MVF_PREDICTOR_CORRECT_OMITTED") != nullptr;
        if (mvfActive_ && ctl_.momentumPredictor && !mvfPredictorCorrectOmitted)
        {
            // rA = 1/A, A = (relaxed diagonal + cmptAv(internalCoeffs))/V, as correctPressureVelocity builds it from the
            // same matrix
            DeviceBuffer<scalar> cmptAvIC;
            if (hasCmptBC_)
            {
                deviceCopy(cmptAvIC, iC[0]);
                deviceAxpy(1.0, iC[1], cmptAvIC);
                deviceAxpy(1.0, iC[2], cmptAvIC);
                deviceScale(cmptAvIC, 1.0/3.0);
            }
            DeviceBuffer<scalar> diagA, dumb, rAU;
            deviceFold(dm_, mDiagR, zeroSrc_, hasCmptBC_ ? cmptAvIC : iC[0], zeroBndU_, diagA, dumb);
            deviceReciprocalV(dm_, diagA, rAU);
            mvfCorrect(rAU);
        }
    }

    #include "device_simple_foam/bc_constrain_pressure.H"

    // meanVelocityForce::correct(U) (meanVelocityForce.C:146-187): dGradP = relax*(|Ubar| - magUbarAve)/rAUave, assigned, and
    // U += flowDir*rAU*dGradP on the selection. OpenFOAM calls it after the momentum predictor's solve (UEqn.H:23, simpleFoam's
    // and pimpleFoam's) and after every pressure corrector (pEqn.H's last line), with rA = 1/A of the momentum matrix
    // (constrain, :224-244). Reductions and the correction use maskV/mask01 so selectionMode all and cellZone both work.
    void DeviceSimpleSolver::mvfCorrect(const DeviceBuffer<scalar>& rAU)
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

    void DeviceSimpleSolver::correctPressureVelocity(
        DeviceSimpleResidual& res,
        bool releaseMomentumMatrix)
    {
        // Put the momentum interface coefficient back before H() is built: a previous corrector's pressure
        // assembly leaves the LAPLACIAN coefficient in the same buffer (see solveMomentumPredictor).
        if (hasCyclic_ && cycIfCoeffMom_.size() == cyc_.ifCoeff.size()) deviceCopy(cyc_.ifCoeff, cycIfCoeffMom_);
        if (hasAMI_    && amiIfCoeffMom_.size() == ami_.ifCoeff.size()) deviceCopy(ami_.ifCoeff, amiIfCoeffMom_);
        #include "device_simple_foam/stage_peqn_fan_jump.H"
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
        #include "device_simple_foam/stage_hbya_boundary.H"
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
                // was refused by name there. A restart's first step has the pair's second level too (advanceTime,
                // setOldLevelsRestart); a step still without one is refused.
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
        #include "device_simple_foam/stage_pceqn_rho_boundary.H"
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
                heldPressureFaces(pbvS);   // the last corrector's p.relax() blend on the held faces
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
        #include "device_simple_foam/stage_peqn_updates.H"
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
            #include "device_simple_foam/stage_peqn_pass_updates.H"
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
                heldPressureFaces(pbvN);   // held only before this corrector's first solve (pass0Stale)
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
                // what ran, for the BRAE_SOLVER_DEBUG line (it said Jacobi-PCG where the AMG-PCG ran)
                pSolvedBy_ = amiNonConforming_ ? "Jacobi-BiCGStab (non-conforming AMI)" : amgHere ? "AMG-PCG" : "Jacobi-PCG";
                // across a side that does not conform, held to its TRUE final residual (deviceJacobiBiCGStabTrue)
                int pLegs = 0;
                pp = amiNonConforming_
                   ? deviceJacobiBiCGStabTrue(pvc,
                                              bp_,
                                              dp_,
                                              nfp,
                                              ctl_.pTol(),
                                              ctl_.pRelTol(),
                                              ctl_.pMaxIter(),
                                              ctl_.pcgCheckEvery,
                                              ctl_.pMinIter(),
                                              &pLegs)
                   : amgHere
                   ? deviceAMGPCG(pvc, amg_, bp_, dp_, nfp, ctl_.pTol(), ctl_.pRelTol(), ctl_.pMaxIter(),
                                  /*captureVcycle*/false, ctl_.pcgCheckEvery, /*corrScaling*/false, ctl_.pMinIter())
                   : deviceJacobiPCG(pvc, bp_, dp_, nfp, ctl_.pTol(), ctl_.pRelTol(), ctl_.pMaxIter(), ctl_.pMinIter());
                if (hasAMI_)
                {
                    // a BiCGStab is short however it stopped (a breakdown stops it before maxIter); the PCG at maxIter
                    const bool shortHere = amiNonConforming_
                                         ? solveMissed(pp,
                                                       ctl_.pTol(),
                                                       ctl_.pRelTol())
                                         : solveLeftShort(pp,
                                                          ctl_.pTol(),
                                                          ctl_.pRelTol(),
                                                          ctl_.pMaxIter());
                    long& solves = amiNonConforming_ ? amiRecord_.pBiCGStab : amiRecord_.pPcg;
                    long& shorts = amiNonConforming_ ? amiRecord_.pBiCGStabShort : amiRecord_.pPcgShort;
                    ++solves;
                    if (shortHere)
                    {
                        ++shorts;
                    }
                    // the true residual is a reduction and a host read per solve, so only under the solver diagnostics
                    static const bool solverDebug = std::getenv("BRAE_SOLVER_DEBUG") != nullptr;
                    if (solverDebug && amiNonConforming_)
                    {
                        std::printf("    p: Jacobi-BiCGStab across `%s`: %d iterations, final residual %.9e, recomputed "
                                    "from the matrix %.9e, tolerance %.9e relTol %g, %d leg(s)\n",
                                    amiNonConformingPatch_.c_str(),
                                    pp.nIterations,
                                    static_cast<double>(pp.finalResidual),
                                    static_cast<double>(amiTrueResidual(pvc, bp_, dp_, nfp)),
                                    static_cast<double>(ctl_.pTol()),
                                    static_cast<double>(ctl_.pRelTol()),
                                    pLegs);
                    }
                }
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
            #include "device_simple_foam/stage_p_solve_evaluate.H"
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
                                                        (hasCyclic_||hasAMI_) ? pSolvedBy_ : ((compressible_ && ctl_.transonic) ? "Jacobi-BiCGStab" : "AMG-PCG"), pp.nIterations, pp.initialResidual, pp.finalResidual);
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
        #include "device_simple_foam/stage_p_relax.H"
        if (heldRelax)
        {
            pHeldValid_ = true;
            pHeldStart_ = false;
            heldPressureFaces(pbv2);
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
        #include "device_simple_foam/stage_u_correct.H"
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
            mvfCorrect(rAU);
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

    #include "device_simple_foam/bc_update_points.H"

    DeviceSimpleResidual DeviceSimpleSolver::step()
    {
        const DeviceMesh& dm = dm_;
        DeviceSimpleResidual res;
        #include "device_simple_foam/stage_simple_update_points.H"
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
            const bool wasNonConforming = amiNonConforming_;
            assessAmiConformity(amis, fvp, time_);
            static const bool hierarchyOnce = std::getenv("BRAE_CONTROL_AMI_HIERARCHY_ONCE") != nullptr;
            if (wasNonConforming && !amiNonConforming_ && nAmgIfEdges_ && !hierarchyOnce)
            {
                buildPressureAmg(amis,
                                 /*mayUseCache*/false);
            }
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
        }
        // ...whose patch values are U's stored ones (createUfIfPresent.H:42-56: the interpolate's boundary is
        // U.boundaryField()), an inletOutlet face's the file's `value` (inletOutletFvPatchField.C:64-85), where the
        // descriptor's construction seed gives the inletValue. correctPhi's first flux, Sf & Uf, switches the face on it.
        // MEASURED on the wing (pimpleFoam/RAS/wingMotion2D, a developed start, inletOutlet outlet with inletValue 0):
        // Sf & Uf 0 on the outlet where OpenFOAM's is 0.97 (tools/dumpPimpleFoam). CONTROL
        // BRAE_CONTROL_CORRECTPHI_IO_UNSWITCHED=1: the seed, as before (and correctPhi's switch below left out).
        static const bool ioUnswitched = std::getenv("BRAE_CONTROL_CORRECTPHI_IO_UNSWITCHED") != nullptr;
        if (ioStoredU() && !ioUnswitched)
        {
            const DeviceBuffer<scalar>* io[3] = {&UbIo_[0], &UbIo_[1], &UbIo_[2]};
            deviceStoredInletOutletValues(dbU_, io, UfBnd_);
        }
        for (int k = 0; k < 3; ++k)
        {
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
        // stage harness: the move's geometry and the flux at each point of the projection, against tools/dumpPimpleFoam's
        const bool cpDump = stageDumpActive() && stageDumpFirstOnly("correctPhi");
        if (cpDump)
        {
            stageDump3("stage_cp_Sf", dm.Sfx, dm.Sfy, dm.Sfz);
            stageDump3("stage_cp_Cf", dm.Cfx, dm.Cfy, dm.Cfz);
            stageDump3("stage_cp_C", dm.Cx, dm.Cy, dm.Cz);
            stageDump3("stage_cp_corrVec", dm.corrVecX, dm.corrVecY, dm.corrVecZ);
            stageDump("stage_cp_nonOrthDc", dm.nonOrthDc);
            stageDump("stage_cp_weights", dm.w);
            stageDump("stage_cp_V", dm.V);
            stageDump3("stage_cp_UfPre", UfInt_[0], UfInt_[1], UfInt_[2]);
            stageDump("stage_cp_phiSfUf", phiInt_);
            stageDump("stage_cp_phiSfUfB", phiBnd_);
        }

        // ---- correctUphiBCs: phi_b = U_b & Sf wherever U fixes its value ----------------------------
        // OF sets this BEFORE the projection so the prescribed wall/inlet flux is what pcorr has to work
        // around, not something it is free to correct away. adjustMask_ is already !fixesValue(), built
        // from the same patch order as phiBnd_.
        // Its evaluate() runs each patch's updateCoeffs first (correctUphiBCs.C:45-61), and an inletOutlet's switches
        // valueFraction = neg(phi_b) on phi as it stands, Sf & Uf (inletOutletFvPatchField.C:114-126); the face's stored
        // value is that evaluate from here on, what UEqn's fvc::grad(U) reads. brae switched it at the momentum
        // assembly only, so at the first move U_b was the construction seed, the inletValue: on the wing, the outlet's
        // phi 0.93 after the projection where OpenFOAM's is 0.975, U 1.4e-04 from OpenFOAM after one step at
        // nOuterCorrectors 1 and 1.9e-06 at 2 (Arrhenius 6912432, 6915491). CONTROL BRAE_CONTROL_CORRECTPHI_IO_UNSWITCHED=1
        // (enableUf, above).
        static const bool ioUnswitched = std::getenv("BRAE_CONTROL_CORRECTPHI_IO_UNSWITCHED") != nullptr;
        if (!ioUnswitched)
        {
            deviceUpdateInletOutlet(dbU_, phiBnd_);
        }
        {
            DeviceBuffer<scalar> ubx, uby, ubz, phiFix;
            deviceBCValue(dbU_.comp[0], Uk_[0], ubx);
            deviceBCValue(dbU_.comp[1], Uk_[1], uby);
            deviceBCValue(dbU_.comp[2], Uk_[2], ubz);
            deviceBoundaryFlux(dm, ubx, uby, ubz, phiFix);
            deviceSelectFixedFlux(adjustMask_, phiFix, phiBnd_);
            if (ioStoredU() && !ioUnswitched)
            {
                deviceCopy(UbIo_[0], ubx);
                deviceCopy(UbIo_[1], uby);
                deviceCopy(UbIo_[2], ubz);
            }
            if (cpDump)
            {
                stageDump("stage_cp_phiFixB", phiBnd_);
                stageDump3("stage_cp_Ub", ubx, uby, ubz);
            }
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
            const scalar pcTol = finalPass ? ctl_.tolPcorrFinal : ctl_.tolPcorr;
            const scalar pcRelTol = finalPass ? ctl_.relTolPcorrFinal : ctl_.relTolPcorr;
            const int pcMaxIter = finalPass ? ctl_.maxIterPcorrFinal : ctl_.maxIterPcorr;
            const int pcMinIter = finalPass ? ctl_.minIterPcorrFinal : ctl_.minIterPcorr;
            // the starting field, for a redo across a pair that does not conform
            DeviceBuffer<scalar> pcorrStart;
            if (hasAMI_ && amiNonConforming_)
            {
                deviceCopy(pcorrStart, pcorr);
            }
            DeviceSolverPerf r = deviceJacobiPCG(pv,
                                                 b,
                                                 pcorr,
                                                 nf,
                                                 pcTol,
                                                 pcRelTol,
                                                 pcMaxIter,
                                                 pcMinIter);
            // A Jacobi-PCG left short across an AMI side that does not conform -- an operator that is not self-adjoint,
            // the constructor's measurement -- is redone from its starting field with Jacobi-BiCGStab, as p is solved
            // there and as interFoam's device loop redoes its pcorr; a solve that met its stopping test stands, so
            // every pcorr that converged before converges to the same field. The user's decision of 2026-12-18.
            // CONTROL BRAE_CONTROL_AMI_PCORR_PCG=1: the Jacobi-PCG's result stands there too, as before.
            static const bool pcorrPcgStands = std::getenv("BRAE_CONTROL_AMI_PCORR_PCG") != nullptr;
            if (hasAMI_)
            {
                const bool shortHere = solveLeftShort(r,
                                                      pcTol,
                                                      pcRelTol,
                                                      pcMaxIter);
                ++amiRecord_.pcorrPcg;
                if (shortHere && amiNonConforming_ && !pcorrPcgStands)
                {
                    deviceCopy(pcorr, pcorrStart);
                    int legs = 0;
                    r = deviceJacobiBiCGStabTrue(pv,
                                                 b,
                                                 pcorr,
                                                 nf,
                                                 pcTol,
                                                 pcRelTol,
                                                 pcMaxIter,
                                                 ctl_.pcgCheckEvery,
                                                 pcMinIter,
                                                 &legs);
                    ++amiRecord_.pcorrRedone;
                    const bool shortAgain = solveMissed(r,
                                                        pcTol,
                                                        pcRelTol);
                    if (shortAgain)
                    {
                        ++amiRecord_.pcorrRedoneShort;
                    }
                    std::printf("  pcorr: the Jacobi-PCG stopped short across `%s`, which does not conform; redone with "
                                "Jacobi-BiCGStab: %d iterations, final residual %.9e, recomputed from the matrix %.9e, "
                                "tolerance %.9e relTol %g, %d leg(s)\n",
                                amiNonConformingPatch_.c_str(),
                                r.nIterations,
                                static_cast<double>(r.finalResidual),
                                static_cast<double>(amiTrueResidual(pv, b, pcorr, nf)),
                                static_cast<double>(pcTol),
                                static_cast<double>(pcRelTol),
                                legs);
                }
                else if (shortHere)
                {
                    ++amiRecord_.pcorrPcgShort;
                }
            }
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

        if (cpDump)
        {
            stageDump("stage_cp_phiAbs", phiInt_);
            stageDump("stage_cp_phiAbsB", phiBnd_);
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

    #include "device_simple_foam/bc_random_inlets.H"

    #include "device_simple_foam/bc_mapped.H"

    #include "device_simple_foam/bc_advective_ddt_scheme.H"

    #include "device_simple_foam/bc_flux_driven_u.H"

    #include "device_simple_foam/bc_generic_updates_setup.H"

    #include "device_simple_foam/bc_u_patch_updates.H"

    #include "device_simple_foam/bc_pid_control_u.H"

    #include "device_simple_foam/bc_active_baffles.H"

    #include "device_simple_foam/bc_u_patch_state.H"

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
        // ...and on the pair under CrankNicolson and backward: phi_0's cyclic and cyclicAMI values, which advanceTime ages into
        // the pair's old-old flux at the first restarted step (GeometricField::readOldTimeIfPresent reads every patch, and
        // makes phi_0_0 a copy of phi_0 as read: GeometricField.C:130-166). backward reads that level on the pair at once
        // (backwardDdtScheme.C:738-776). CONTROL BRAE_CONTROL_CN_PAIR_PHI0_UNREAD=1: the pair's left as the copy made at
        // that step
        static const bool pairPhi0Unread = std::getenv("BRAE_CONTROL_CN_PAIR_PHI0_UNREAD") != nullptr;
        const bool pairPhi0Scheme = ddtScheme_ == DdtScheme::CrankNicolson || ddtScheme_ == DdtScheme::backward;
        if (pairPhi0Scheme && !r.phi0Internal.empty() && (hasCyclic_ || hasAMI_) && !pairPhi0Unread)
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
        // OF wallDist: `meshWave` (the default) or `exactDistance`, for IDDES too: IDDESDelta takes y and n from the
        // case's method (IDDESDelta.C:54 and 92-104), and exactDistance's n is the surface normal at the hit point
        // (exactPatchDistMethod.C, getNormal). Only the wall ORIGIN is the wave's alone, and only the
        // BRAE_CONTROL_IDDES_HWN_VERTEX spacing reads it. IDDES on an exactDistance case was given meshWave's y and n
        // silently: wallMountedHump's SA-IDDES at step 1, nuTilda 7.4e-2 off OpenFOAM's in the first cell layer of the
        // bottom wall, as far as OpenFOAM's own meshWave run is from its exactDistance run.
        // CONTROL BRAE_CONTROL_IDDES_EXACT_AS_WAVE=1: meshWave under IDDES, as before.
        static const bool iddesExactAsWave = std::getenv("BRAE_CONTROL_IDDES_EXACT_AS_WAVE") != nullptr;
        const bool exact = ctl_.exactWallDist && !(ctl_.iddes && (hwnVertex || iddesExactAsWave));
        if (exact)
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

    #include "device_simple_foam/bc_wall_lowre_rough.H"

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
            // ...and on a cyclic pair under backward, whose ddtCorr reads phi.oldTime().oldTime() there at this step: with no
            // phi_0 in the start both levels are copies of phi as it stands (GeometricField::oldTime, GeometricField.C:
            // 944-961, asked for by backwardDdtScheme::fvcDdtPhiCorr, backwardDdtScheme.C:738-776), so the pair's correction
            // is coefft*(phi_o - flux(U_o)). It was refused by name: LES/periodicHill/transient as shipped, restarted from
            // steadyState's 1500 at index 1500, did not run. CONTROL BRAE_CONTROL_BACKWARD_RESTART_PAIR_REFUSED=1: refused,
            // as before
            static const bool pairRestartRefused = std::getenv("BRAE_CONTROL_BACKWARD_RESTART_PAIR_REFUSED") != nullptr;
            if (ddtScheme_ == DdtScheme::backward && hasCyclic_ && cyc_.phi.size() && cycPhiOld_.size() != cyc_.phi.size()
                && !pairRestartRefused)
            {
                deviceCopy(cycPhiOld_, cyc_.phi);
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
            // under SIMPLEC pcEqn.H:1 hands the pair thermo's rho(p_b, T_b) before every assembly (formPairRhoThermo), with
            // or without a rho relaxation
            if (!tc.rhoFieldRelaxed && !ctl_.consistent)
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

    #include "device_simple_foam/bc_energy_held_start.H"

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

    #include "device_simple_foam/bc_alphat_thermal.H"

    #include "device_simple_foam/bc_thermal_patches.H"

    #include "device_simple_foam/bc_maxwell_slip.H"

    #include "device_simple_foam/bc_outlet_mach_supersonic.H"

    #include "device_simple_foam/bc_energy_patch_updates.H"


    // See the header for why the phases are ordered UEqn -> EEqn -> pEqn -> thermo -> turbulence.
    void DeviceSimpleSolver::enableRadiation(
        const radiation::P1Model& host,
        const FieldData<scalar>& Gfd,
        const PrimitiveMesh& m,
        const std::vector<FvPatch>& patches)
    {
        radiation_ = std::make_shared<radiation::DeviceP1>(host, Gfd, m, patches, dm_);
    }

    DeviceSimpleResidual DeviceSimpleSolver::rhoSimpleStep()
    {
        const DeviceMesh& dm = dm_;
        DeviceSimpleResidual res;
        #include "device_simple_foam/stage_rho_update_points.H"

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

        #include "device_simple_foam/stage_rho_thermo_boundary.H"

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
        #include "device_simple_foam/stage_eeqn_updates.H"
        // the radiation fvOption (radiation.C:76-87): fv::option::addSup runs radiation_->correct() and then eqn += Sh, as
        // the EEqn's right-hand side is evaluated -- after he's patches were updated by the LHS's fvMatrix constructor. An
        // instrumented OpenFOAM P1 logged all 4 of 4 he patches updated before every radiation solve (tests/radiation/
        // p1_oracle.sh, hook.txt). correct() reads T's patch values as that assembly evaluated them (Tw.evaluate() in he's
        // updateCoeffs): deviceThermoTBoundary on he's updated coefficients and the pre-solve cells, the inletOutlet faces
        // as inletOutletTK holds them above
        std::function<void(DeviceBuffer<scalar>&, DeviceBuffer<scalar>&)> radiationSource;
        if (radiation_)
        {
            if (!compressible_ || !dbHe_.n)
            {
                throw std::runtime_error("brae: the radiation fvOption needs rhoSimpleFoam's energy equation; refused.");
            }
            setHeldEnergyFresh(0);
            deviceThermoTBoundary(dbP_, dp_, dbHe_, th_.he, tc_, &th_.T, &TFixMask_, &TFixBnd_, radTb_);
            setHeldEnergyFresh(1);
            if (tIoHold)
            {
                const bool haveInletValue = TFixBnd_.size() == static_cast<std::size_t>(dbHe_.n);
                inletOutletTK<<<nBlocks(dbHe_.n), TPB>>>(
                    dbHe_.n,
                    dbHe_.ioMask.data(),
                    dbHe_.bcType.data(),
                    dbHe_.faceCell.data(),
                    th_.T.data(),
                    haveInletValue ? TFixBnd_.data() : nullptr,
                    radTb_.data());
                cudaCheck(cudaGetLastError(), "inletOutletT (radiation)");
            }
            radiation_->correct(radiationTimeIndex_, dm, th_.T, radTb_);
            // CONTROL BRAE_CONTROL_RADIATION_NO_SH=1: the model solved and written, its source left out of the EEqn
            static const bool noSh = std::getenv("BRAE_CONTROL_RADIATION_NO_SH") != nullptr;
            if (!noSh)
            {
                radiationSource = [&](DeviceBuffer<scalar>& diag, DeviceBuffer<scalar>& source)
                {
                    radiation_->subtractSh(dm, th_.T, th_.he, dp_, tc_, diag, source);
                };
            }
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
            heImplicitOut_.size() ? &heImplicitOut_ : nullptr,   // useImplicit's faces (setThermalPatches)
            radiationSource ? &radiationSource : nullptr);       // the radiation fvOption's -Sh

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
        #include "device_simple_foam/stage_rho_thermo_correct_boundary.H"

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
        #include "device_simple_foam/stage_rho_p_limit_evaluate.H"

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
        #include "device_simple_foam/stage_rho_relax_boundary.H"

        #include "device_simple_foam/stage_rho_turbulence.H"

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


    void DeviceSimpleSolver::assessAmiConformity(
        const std::vector<AMIInterface>& amis,
        const std::vector<FvPatch>& patches,
        scalar t)
    {
        // CONTROL BRAE_CONTROL_AMI_CONFORMITY_ONCE=1: the start mesh's assessment for the whole run, as before
        static const bool once = std::getenv("BRAE_CONTROL_AMI_CONFORMITY_ONCE") != nullptr;
        if (t >= scalar(0) && once)
        {
            return;
        }
        std::string side;
        for (const AMIInterface& a : amis)
        {
            if (amiSideNonConforming(a.ownCell.size(), a.nbrCell.size()))
            {
                side = patches[a.patch].name;
                break;
            }
        }
        // the attribution escape hatch: the PCG whatever the pair
        if (std::getenv("BRAE_AMI_PCG"))
        {
            side.clear();
        }
        ++amiRecord_.assessments;
        if (!side.empty())
        {
            ++amiRecord_.nonConforming;
        }
        const bool was = amiNonConforming_;
        const std::string wasSide = amiNonConformingPatch_;
        amiNonConforming_ = !side.empty();
        amiNonConformingPatch_ = side;
        const std::string now = side.empty()
                              ? std::string("every side conforms: p by the PCG")
                              : "`" + side + "` does not conform: p by Jacobi-BiCGStab, pcorr's PCG redone by it if left short";
        if (t < scalar(0))
        {
            if (!amis.empty())
            {
                std::printf("  p across the AMI pair: conformity assessed on the start mesh and at every AMI rebuild: %s\n",
                            now.c_str());
            }
            return;
        }
        if (was != amiNonConforming_)
        {
            ++amiRecord_.changes;
            if (amiRecord_.changes <= 10)
            {
                std::printf("  AMI conformity changed at time %.9g: %s (it was: %s)\n",
                            static_cast<double>(t),
                            now.c_str(),
                            was ? ("`" + wasSide + "` did not conform").c_str() : "every side conformed");
            }
        }
    }


    // The pressure hierarchy: the internal faces and, appended after them, the coupled pair's edges -- a cyclic's
    // faces and an AMI's stencil entries, its weights folded in -- as the constructor's comment above has it. Built
    // once, at construction, and again when an AMI pair comes back to conforming (moveMesh, 1b): the AMG-PCG runs only
    // on a conforming pair, and a hierarchy agglomerated from another stencil is no preconditioner for it. MEASURED
    // (Arrhenius 6895627, tests/pimple_ami_conformity_changes_vs_openfoam.sh): restarted at 0.1, where the pair does not
    // conform, the hierarchy took that stencil's two entries a face; at 0.15, where the pair conforms again, the
    // AMG-PCG ran its 5,000 iterations to 3.8e-02 where the uninterrupted run's, on the start's conforming hierarchy,
    // converged in 93, and the restart ended 3.2e-03 from OpenFOAM; rebuilt here, 4.4e-10 (Arrhenius 6895711).
    // CONTROL BRAE_CONTROL_AMI_HIERARCHY_ONCE=1: the constructor's hierarchy for the whole run, as before.
    void DeviceSimpleSolver::buildPressureAmg(
        const std::vector<AMIInterface>& amis,
        bool mayUseCache)
    {
        std::vector<label> ownerInt(amgIntOwn_);
        std::vector<label> neiInt(amgIntNei_);
        std::vector<scalar> fwAMG(amgIntFw_);
        nAmgIfEdges_ = 0;
        amgIfOwn_.clear();
        amgIfNbr_.clear();
        if (hasCyclic_ || hasAMI_)
        {
            amgIfOwn_ = amgCycOwn_;
            amgIfNbr_ = amgCycNbr_;
            fwAMG.insert(fwAMG.end(), amgCycFw_.begin(), amgCycFw_.end());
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
        // The hierarchy CACHE keys on the mesh only, so a run that adds interface edges must not reload a
        // hierarchy built without them (or vice versa). Interface meshes therefore build fresh.
        // BRAE_AMG_CACHE=0 builds it here and touches no file, read or write (interFoam's switch, the same word).
        static const bool amgCacheOff = []()
        {
            const char* e = std::getenv("BRAE_AMG_CACHE");
            return e && std::atoi(e) == 0;
        }();
        if (nAmgIfEdges_ || amgCacheOff || !mayUseCache)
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
    }


    DeviceSimpleSolver::~DeviceSimpleSolver()
    {
        // the run's record across an AMI pair, explicit as the user's decision of 2026-12-18 asks
        if (hasAMI_)
        {
            const AmiRecord& r = amiRecord_;
            std::printf("AMI pressure paths over the run: conformity assessed %ld times (the start mesh and every AMI "
                        "rebuild), a side not conforming at %ld, changed at %ld\n",
                        r.assessments,
                        r.nonConforming,
                        r.changes);
            std::printf("  p: %ld by the PCG with every side conforming, %ld of them left short; %ld by Jacobi-BiCGStab "
                        "across a non-conforming side, %ld of them left short\n",
                        r.pPcg,
                        r.pPcgShort,
                        r.pBiCGStab,
                        r.pBiCGStabShort);
            std::printf("  pcorr: %ld by Jacobi-PCG; %ld left short with every side conforming or under the control "
                        "(stands); %ld left short across a non-conforming side and redone with Jacobi-BiCGStab, %ld of "
                        "them short again\n",
                        r.pcorrPcg,
                        r.pcorrPcgShort,
                        r.pcorrRedone,
                        r.pcorrRedoneShort);
        }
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

    #include "device_simple_foam/bc_les_nut_patches.H"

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

    #include "device_simple_foam/bc_jump_pairs.H"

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

    #include "device_simple_foam/bc_patch_write_values.H"

    #include "device_simple_foam/bc_swirl_fan.H"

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
            // the gradient the constructor reads from the start's <name>Properties, 0 without one (meanVelocityForce.C:88,
            // 104-117); dGradP_ starts at 0 (:89)
            mvfGradP0_ = fo.mvfGradP0;
            mvfDGradP_ = 0;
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
