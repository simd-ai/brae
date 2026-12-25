#pragma once
// CUDA DRIVER -- one simpleFoam SIMPLE iteration, device-resident, composed of the ported components.
//
// provenance:
//   openfoam:  applications/solvers/incompressible/simpleFoam/simpleFoam.C:79-97 (the time-loop body)
//   reference: src/applications/solvers/simpleFoam/simpleFoam_cpp.cu
//   cuda:      src/applications/solvers/simpleFoam/simpleFoam.cu
//   tests:     tests/test_simple_step_cuda.cu
//
// THE DRIVER OWNS NO NUMERICS -- the same contract as the _cpp driver it mirrors:
//
//     gpu::assembleUEqn         UEqn.cu           (fvm::div + divDevReff + relax)
//     gpu::addPressureGradient  UEqn.cu           (-fvc::grad(p))
//     deviceJacobiBiCGStab      lduMatrix/solvers (the momentum solve, non-symmetric)
//     gpu::pressurePredictor    pEqn.cu           (rAU, HbyA, phiHbyA, adjustPhi)
//     gpu::assemblePEqn         pEqn.cu           (laplacian == div(phiHbyA), setReference)
//     deviceAMGPCG              GAMGPreconditioner(the pressure solve)
//     gpu::correctFlux          pEqn.cu           (phi = phiHbyA - pEqn.flux())
//     gpu::relaxField           pEqn.cu           (p.relax())
//     gpu::correctVelocity      pEqn.cu           (U = HbyA - rAU*grad(p))
//     correct()                 caller-supplied   (turbulence->correct(), simpleFoam.C:94)
//
// Compare with what it replaces: device_simple_foam.cu, 3578 lines, included by pimpleFoam,
// rhoSimpleFoam and five headers in solvers/common.
//
// ORDERING, taken from OpenFOAM and not rearranged:
//   * the momentum predictor solves a COPY of UEqn with -grad(p) added; pEqn.H needs the original for
//     A() and H(), and adding grad(p) to UEqn itself changes rAU and HbyA;
//   * p is relaxed AFTER the flux correction and BEFORE the velocity correction, so phi is built from
//     the unrelaxed pressure and U from the relaxed one;
//   * turbulence->correct() runs at the END, so the next iteration's UEqn uses this iteration's nut --
//     a lagged coupling, not a simultaneous one.
#include "cf_types.cuh"
#include "device_buffer.cuh"
#include "device_mesh.cuh"
#include "device_boundary.cuh"
#include "device_amg.cuh"
#include "device_dilu.cuh"   // DeviceDilu: the case's `preconditioner DILU`, honoured on the momentum solve
#include "UEqn.cuh"
#include "actuation_disk.cuh"
#include "device_MRF.cuh"
#include "pEqn.cuh"
#include <functional>
#include <map>
#include <string>

namespace brae {
namespace gpu {

// The device-resident solution state the loop carries between iterations.
struct SolverFields
{
    DeviceBuffer<scalar> Ux, Uy, Uz;
    DeviceBuffer<scalar> p;
    DeviceBuffer<scalar> phiInt, phiBnd;
};

// Optional instrumentation of the driver's internals. The per-stage tests compare each kernel against the
// _cpp reference and pass at 1e-16, yet the driver's phi output is wrong by 1.17 relative from identical
// inputs -- so the defect is in what the driver FEEDS a stage, not in the stage. That is invisible from
// outside, hence this. Host-side vectors, filled only when a probe is attached; nullptr costs nothing.
struct StepProbe
{
    std::vector<scalar> rAU, rAUface;
    std::vector<scalar> HbyA[3], HbyAb[3];
    std::vector<scalar> phiHbyAInt, phiHbyABnd;
    std::vector<scalar> pDiag, pUpper, pLower, pSource, pIC, pBC;
    std::vector<scalar> pSolved, phiInt, phiBnd;
};

struct StepInput
{
    // nuEff for THIS iteration. Supplied by the caller because it comes from the turbulence model, which
    // the caller owns (see `correct` below): nuEff = nu + nut from the PREVIOUS iteration.
    const DeviceBuffer<scalar>* nuEffCell = nullptr;
    const DeviceBuffer<scalar>* nuEffFace = nullptr;
    const DeviceBuffer<scalar>* nuEffBndFace = nullptr;

    scalar relaxU = 0.7;
    scalar relaxP = 0.3;
    scalar tolU = 1e-10, relTolU = 0.0;
    // OF fvVectorMatrix::solveSegregated solves each U component with the `U` lduMatrix solver, and
    // pitzDaily -- like most tutorials -- asks for smoothSolver/symGaussSeidel. Routing that through
    // Jacobi-BiCGStab is a silent solver substitution AND the dominant cost: measured ~42 BiCGStab
    // iterations per component per outer step, ~90% of all linear-algebra time on this path.
    bool   uSymGaussSeidel = false;
    // WHICH GaussSeidel smoother the case's U entry named: true = symGaussSeidel (ascending then
    // descending), false = GaussSeidel, whose sweep loop in GaussSeidelSmoother.C is the ascending walk
    // ONLY. Different smoothers -- the same relTol stops in a different place, and on validation/T3A a
    // smoother that stops elsewhere is the difference between converging and limit-cycling.
    bool   uGaussSeidelSymmetric = true;
    // fvSolution solvers/U/preconditioner. OpenFOAM's PBiCGStab is a PRECONDITIONED BiCGStab, and DILU is
    // what essentially every incompressible tutorial asks for; this driver ran Jacobi and announced it.
    // Both reach the requested relTol, but they stop at different residuals -- the compressible mirror
    // measured k landing at 5.4e-09 from OpenFOAM under Jacobi against 8.4e-12 under DILU, on systems
    // agreeing to 1e-11 (queue item 27). Owned by the driver, which builds one schedule per mesh.
    const DeviceDilu* preconU = nullptr;
    // fvMesh::validComponents<vector>() -- which IS polyMesh::solutionD() (fvMeshTemplates.C:33-44,
    // VectorSpaceI.H:435-446): +1 solved, -1 knocked out by an EMPTY patch.
    // fvMatrix<vector>::solveSegregated `continue`s on every -1 (fvMatrixSolve.C:164), so on a 2D case
    // OpenFOAM never solves the empty direction and that component's SolverPerformance stays
    // default-constructed at Zero (SolverPerformance.H:127-133). Filled by the driver from the mesh's
    // empty patches; the default solves all three, which is right only for a mesh that has none. The
    // step cannot derive it -- it sees a DeviceMesh, from which a patch TYPE cannot be recovered.
    int    solutionD[3] = {1, 1, 1};
    scalar tolP = 1e-10, relTolP = 0.0;
    // p's AMG V-cycle in FP64 (AMGData::doubleCycle), set on the hierarchy when it is built
    bool amgDoubleCycle = false;
    // PER FIELD, because lduMatrix::solver::readControls (lduMatrixSolver.C:190-208) reads minIter and
    // maxIter out of THAT field's own solver sub-dictionary, defaulting to 0 and
    // lduMatrix::defaultMaxIter = 1000 (lduMatrix.H:125). There used to be ONE maxIter here, read from
    // the `p` entry and handed to the momentum solve as well: validation/T3A caps
    // `"(U|k|omega|gammaInt|ReThetat)"` at 10 and says nothing about p, so brae ran U at 1000 where
    // OpenFOAM stops at 10. A cap is a statement about the ANSWER, not a performance hint -- two solvers
    // stopped by a cap hold two different residuals.
    int    maxIterU = 1000, minIterU = 0;
    // fvSolution solvers/U/nSweeps (smoothSolver.C:78, default 1): smoothing sweeps between residual
    // EVALUATIONS, so the stop test is only consulted on a multiple of it. Read from U's own entry, like
    // maxIter and minIter beside it. Meaningful only on the smoothSolver path.
    int    nSweepsU = 1;
    int    maxIterP = 1000, minIterP = 0;
    // V-cycle graph replay and PCG residual-read cadence. NOTE: on CUDA >= 13 deviceAMGPCG dispatches
    // first to its DEVICE-RESIDENT conditional-graph PCG (BRAE_PCG_DEVICE, default on), which captures
    // the whole Krylov loop and ignores both of these -- measured A/B: 17.9 s on vs 18.7 s off at 440k.
    // These therefore only reach the host-driven fallback. They are passed explicitly rather than left
    // to defaults so the fallback is not silently the slow one.
    // Reuse the AMG hierarchy STRUCTURE across runs. The agglomeration is the build cost and depends only
    // on the mesh (the matrix VALUES are re-Galerkined every iteration regardless), so it serializes next
    // to constant/polyMesh and is reloaded when it is newer than `owner`. Empty = no caching.
    std::string amgCacheDir;
    bool   captureVcycle = true;
    int    pcgCheckEvery = 1;
    bool   momentumPredictor = true;
    bool   bounded = false;              // div(phi,U) `bounded`
    bool   linearUpwind = false;         // div(phi,U) `linearUpwind`: deferred correction, upwind matrix
    scalar gradULimitK = 0.0;            // the gradient `linearUpwind` NAMES (0 = plain Gauss)
    // The gradSchemes `grad(U)` ENTRY, which is a different lookup and reaches divDevReff and every
    // turbulence closure. See MomentumInput in UEqn.cuh.
    scalar gradUSchemeLimitK = 0.0;
    cpu::DivScheme scheme = cpu::DivScheme::upwind;   // the div(phi,U) scheme, shared with the reference
    scalar         schemeCoeff = 1.0;                 // the `k` of `limitedLinear k`
    const DevicePorosity* porosity = nullptr;         // explicitPorositySource/DarcyForchheimer
    const DeviceRotorDisk* rotor = nullptr;           // rotorDiskSource (Froude blade-element momentum)
    const DeviceActuationDisk* actuationDisk = nullptr;   // actuationDiskSource (Froude actuator disk)
    // MRF zones, already resolved against the mesh and uploaded. Null with hasMRF set is a REFUSAL:
    // a case that declares MRF and gets none of it converges to a confidently wrong answer.
    const std::vector<DeviceMRFZone>* mrf = nullptr;
    scalar         nuLaminar = 0.0;
    bool   correctedLaplacian = false;   // `corrected` laplacianSchemes
    bool   nonOrthCoeffs = false;        // nonOrthDeltaCoeffs with no correction -- solver_controls.cuh:226
    // `limited <k> corrected` (OF limitedSnGrad): caps the non-orth correction against the orthogonal
    // part of the same snGrad. 0 = no cap, which is what `corrected` and `limited 1` both mean.
    scalar snGradLimitCoeff = 0.0;
    label  nNonOrthogonalCorrectors = 0;

    label  pRefCell = -1;
    scalar pRefValue = 0.0;

    const DeviceBuffer<label>* adjustable = nullptr;        // adjustPhi mask   (!fixesValue)
    const DeviceBuffer<label>* takeUAtBoundary = nullptr;   // constrainHbyA mask (!assignable)

    bool hasMRF = false, hasFvOptions = false, consistent = false;   // all refused downstream

    StepProbe* probe = nullptr;   // optional; see StepProbe

    // turbulence->correct(), called at the END of the iteration exactly where simpleFoam.C:94 calls it.
    // A hook rather than a hard dependency because the model is runtime-selected: the driver must not
    // know which one it is, and a driver that hard-codes kEpsilon is the god object starting over.
    std::function<void()> correct;
    // THE FREESTREAM FAMILY'S STORED VALUES, kept by the driver (simpleFoamV2.cu); null without a freestream patch.
    // freestreamVelocity and freestreamPressure take their valueFraction from U's patch value as the LAST
    // evaluate left it, and fvc::grad reads U's and p's patch values as they stand -- p's relaxed with the field by
    // p.relax(). fsUbGrad: U's boundary for the momentum assembly's gradients (the evaluation, with the freestream
    // faces' stored value); fsPbStored: p's, stored and relaxed; the hooks refresh U's stored value and the
    // valueFractions at OpenFOAM's points -- after the momentum solve, at the pressure assembly, and in the
    // evaluate after the velocity correction.
    const DeviceBuffer<scalar>* const* fsUbGrad = nullptr;
    DeviceBuffer<scalar>* fsPbStored = nullptr;
    std::function<void()> fsAfterMomentum;
    std::function<void()> fsBeforePressureLoop;
    std::function<void()> fsAfterCorrection;
};

using Residuals = std::map<std::string, scalar>;


// Scratch that persists across iterations (the AMG hierarchy is built once per mesh, and `ones` is the
// unit vector deviceNormFactor needs). Kept out of StepInput so the loop cannot accidentally rebuild it.
struct SolverWorkspace
{
    AMGData amg;
    bool    amgBuilt = false;
    DeviceBuffer<scalar> ones;
    // The pressure system's PERSISTENT buffers. The existing GPU driver keeps these as members and
    // re-Galerkins the hierarchy against the same allocations every iteration; allocating them fresh each
    // iteration instead gives the AMG state a different fine matrix to attach to each time, and the
    // cached V-cycle/PCG graphs are keyed on that matrix. Keeping them here matches the pattern that
    // works and removes a whole class of stale-pointer question.
    PressureMatrix       P;
    DeviceBuffer<scalar> diagC, b;

    // What every linear solve of the LAST step reported, in the order it ran, so the driver can print
    // OpenFOAM's own three numbers per solve -- `Initial residual`, `Final residual`, `No Iterations`
    // (SolverPerformance.C:99-117) -- and a brae log can be diffed against an OpenFOAM one. This lives
    // HERE and not in the Residuals map on purpose: SimpleControl::criteriaSatisfied walks every key of
    // that map against the case's residualControl regexes, so a `".*"` entry would test an iteration
    // count against 1e-5 and the run would never converge. One entry per component OpenFOAM would print
    // a line for (a knocked-out direction leaves none), and one per pressure corrector.
    struct SolveReport
    {
        std::string field;         // "Ux", "Uy", "Uz", "p"
        scalar      initial = 0;
        scalar      final   = 0;
        int         nIterations = 0;
    };
    std::vector<SolveReport> report;
};

// One SIMPLE iteration, in place on `f`.
Residuals simpleStep(
    SolverFields&                f,
    SolverWorkspace&             w,
    const DeviceMesh&            dm,
    const DeviceVectorBoundary&  dbU,
    const DeviceBoundary&        dbP,
    const StepInput&             in);

} // namespace gpu
} // namespace brae
