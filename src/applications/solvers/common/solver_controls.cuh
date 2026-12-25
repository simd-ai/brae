#pragma once
// SIMPLE solver configuration + per-step residual report -- the PODs that parameterise DeviceSimpleSolver.
// Split out of device_simple_foam.cuh so the solver interface, PIMPLE, rhoSimple etc. can share the controls
// without pulling in the full solver implementation. Pure data (+ the model-coeff PODs); no device code.
#include "nut_wall_function.cuh"   // enum class NutWall, beside the formulas it selects
#include "cf_types.cuh"
#include "kepsilon_coeffs.cuh"
#include "komega_sst_coeffs.cuh"
#include "spalart_coeffs.cuh"
#include "smagorinsky_coeffs.cuh"
#include "function1.cuh"   // atmWallZ0Time: a table-of-time z0
#include "deshybrid_coeffs.cuh"
#include "solver_norm.cuh"   // SolverNorm: each entry's `norm`
#include <stdexcept>
#include <string>
#include <vector>

namespace brae {

// Which nut wall function to apply, chosen from the 0/nut boundaryField TYPE (matching OpenFOAM),
// NOT from the turbulence model. nutk = k-based stepwise log law (nutkWallFunction); Spalding =
// velocity-based Spalding blend (nutUSpaldingWallFunction); Blended = velocity-based binomial n=4
// blend (nutUBlendedWallFunction). All three are honoured on any RAS model, exactly as OF does.
// The enum itself lives in nut_wall_function.cuh, beside the formulas it selects between, so the
// turbulence closures can dispatch on it without including this solver-level header. Everything below
// still reads NutWall::..., unqualified, because it stays in namespace brae.
// enum class NutWall { Nutk, Spalding, Blended, NutU, LowRe };   // NutU = nutUWallFunction (STEPWISE
// blender); LowRe = nutLowReWallFunction, whose calcNut() returns Zero UNCONDITIONALLY
// (nutLowReWallFunctionFvPatchScalarField.C:38-42 is the whole function). It used to be mapped to
// Nutk with a warning on stderr, on the argument that the two are identical on a resolved mesh --
// which is false as stated, because nutk s yPlus is the K-BASED Cmu^0.25*y*sqrt(k)/nu, not
// u_tau*y/nu, so a mesh resolved in friction units can still take nutk s log branch where OpenFOAM
// returns exactly 0. A warning is not a refusal and a substitution is not a port.

struct DeviceSimpleControls
{
    scalar nu = 1e-5, relaxU = 0.7, relaxP = 0.3, relaxK = 0.7, relaxEps = 0.7;
    // The same factors on the LAST outer corrector (OF's ".*Final" idiom). Default to the ordinary
    // factor so a case without Final entries behaves exactly as before.
    scalar relaxUFinal = 0.7, relaxPFinal = 0.3, relaxKFinal = 0.7, relaxEpsFinal = 0.7;
    // Whether the case NAMES each equation's factor: by its name, a regex covering it, or `default`
    // (solution::relaxEquation, solution.C:379-410). fvMatrix::relax() calls relax(alpha) only then
    // (fvMatrix.C:1250-1263), and relax(1) is not the identity: it adds cmptMax(cmptMag(internalCoeffs))
    // to the diagonal, takes max(mag(D), sumOff), removes cmptMin(internalCoeffs) and adds (D - D0)*psi
    // to the source (fvMatrix.C:1150, 1211, 1238, 1245). That moves every cell with a negative boundary
    // coefficient -- a convective inflow face that does not fix its value -- or with a diagonal below
    // its off-diagonal sum. readRelaxationFactors sets these from the case; a struct built by hand
    // keeps relaxing with the factors above, as before.
    bool relaxEquationU = true, relaxEquationK = true, relaxEquationEps = true;
    bool relaxEquationUFinal = true, relaxEquationKFinal = true, relaxEquationEpsFinal = true;
    // kOmegaSSTLM's two equations, each relaxed under its own name (kOmegaSSTLM.C:544, :581)
    scalar relaxReThetat = 0.7, relaxReThetatFinal = 0.7, relaxGammaInt = 0.7, relaxGammaIntFinal = 0.7;
    bool relaxEquationReThetat = true, relaxEquationReThetatFinal = true;
    bool relaxEquationGammaInt = true, relaxEquationGammaIntFinal = true;
    // ...each solved on its own fvSolution entry, the Final one in PIMPLE's final iteration (kOmegaSSTLM.C:546, :583;
    // fvMatrix.C:1536-1541). `refused` says why this driver cannot solve on the entry as written; empty when it can.
    struct TransitionSolve
    {
        scalar tol = 1e-6, relTol = 0.0;
        int maxIter = 1000, minIter = 0;
        bool gs = false, gsSymmetric = true;
        int nSweeps = 1;
        SolverNorm norm;
        std::string refused;
    };
    TransitionSolve reThetatSolve, reThetatSolveFinal, gammaIntSolve, gammaIntSolveFinal;
    vector bodyForce{0, 0, 0};                     // constant momentum source (drives periodic/cyclic channels). +V*g.
    // lduMatrix::defaultTolerance is 1e-6 for every field (lduMatrix.C:45, read at lduMatrixSolver.C:199);
    // these were 1e-8 / 1e-7 / 1e-8, which a driver bypassing the reader would have run in silence.
    scalar tolU = 1e-6, tolP = 1e-6, tolKE = 1e-6;
    scalar relTolU = 0.0, relTolP = 0.0, relTolKE = 0.0;   // solver relTol (fvSolution solvers.{U,p,k,epsilon}.relTol). 0 = abs tol.
    // The ENERGY equation's own entry (solvers/h, /e, or a regex covering it), filled when the caller
    // names the field. OF's lduMatrix::solver reads every field from its own sub-dictionary
    // (lduMatrixSolver.C:196-205; defaults tolerance 1e-6, relTol 0, maxIter 1000, minIter 0). The rho
    // mirror used to take the energy tolerance from tolKE -- the TURBULENCE slot, which no steady caller
    // filled -- so he solved to 1e-8/0 whatever the case said.
    scalar tolHe = 1e-6, relTolHe = 0.0;
    int    maxIterHe = 1000, minIterHe = 0;
    SolverNorm normHe;
    // fvSolution's `Final` VARIANTS (solvers.pFinal / UFinal / kFinal ...). PIMPLE spends its early outer
    // correctors getting close and its last one getting the answer, so OF gives the last one its own,
    // tighter settings: pimpleControl::loop calls mesh.data().setFinalIteration(true) on the final outer
    // corrector, and fvMatrix::solve() then resolves its dictionary through GeometricField::select(),
    // which appends "Final" to the field name. Every solve inside that outer corrector uses them --
    // including each inner PISO pressure corrector, since the flag is per outer iteration.
    //
    // brae read only the base entries, so a case's pFinal was inert: with the oscillatingInletACMI2D
    // settings (p: 1e-5/relTol 0.01, pFinal: 1e-10/relTol 0) that left the FINAL flux converged to the
    // loose figure and reported time-step continuity of 1.7e-04 where OF reaches 1e-14. It cost a long
    // detour in the cyclicACMI hunt, because a continuity residual that size reads as a coupling defect.
    // brae's dict audit had been printing `solvers/pFinal/ (whole sub-dictionary never read)` throughout.
    //
    // A key the Final entry omits takes lduMatrix::solver's default, as OpenFOAM reads each key from the entry it solves on
    // (lduMatrixSolver.C:193-207): a pFinal without maxIter stops at 1000, not at p's cap. An ABSENT Final entry falls back
    // to the base one here, because the steady callers never solve on it; a PIMPLE p or U solve that needs it refuses by
    // name (requireFinalEntry), where OpenFOAM stops at solution::solverDict's mandatory subDict (solution.C:474-478).
    // The turbulence fields' Final entries (kFinal, epsilonFinal, omegaFinal, nuTildaFinal) still fall back to the base
    // entry when absent, where OpenFOAM stops: an open defect (docs/roadmap.md).
    // fvSolution solvers.<field>.{maxIter,minIter}. OF's lduMatrix::solver reads both (defaults 1000 and
    // 0) and they are NOT cosmetic: LES/NACA4412 caps the pressure solve at `maxIter 10`, and on its
    // impulsive first step GAMG leaves with a residual of 4.26 against an initial 1 -- an unconverged
    // field by construction. A solver that instead runs to convergence produces a different (better, but
    // different) answer, and the two cannot be compared on that step at all. minIter forces iterations
    // even when the initial residual already passes, which is how a case pins down "always do one sweep".
    int    maxIterU = 1000, maxIterP = 1000, maxIterKE = 1000;
    int    minIterU = 0,    minIterP = 0,    minIterKE = 0;
    int    maxIterUFinal = 1000, maxIterPFinal = 1000, maxIterKEFinal = 1000;
    // The reader's: the case has no pFinal / UFinal entry (a struct built by hand has none missing)
    bool   pFinalMissing = false;
    bool   UFinalMissing = false;
    // At a solve on `name`'s Final entry (final): refused by name when the case lacks it, as OpenFOAM stops there
    void requireFinalEntry(bool final,
                           bool missing,
                           const char* name) const
    {
        if (final && missing)
        {
            throw std::runtime_error(std::string("brae: system/fvSolution has no solver entry for `") + name
                                     + "`, on which OpenFOAM solves this field in PIMPLE's final iteration "
                                       "(GeometricField::select, solution::solverDict's mandatory lookup); refused rather "
                                       "than solved on the base entry");
        }
    }
    int    minIterUFinal = 0,    minIterPFinal = 0,    minIterKEFinal = 0;
    scalar tolUFinal = 1e-6, tolPFinal = 1e-6, tolKEFinal = 1e-6;
    scalar relTolUFinal = 0.0, relTolPFinal = 0.0, relTolKEFinal = 0.0;
    // The transported pair's OWN entries, one field each: k (nuTilda under Spalart-Allmaras) and the second
    // field, epsilon or omega. OpenFOAM's lduMatrix::solver reads tolerance, relTol, maxIter and minIter from
    // the dictionary of the field it solves (lduMatrixSolver.C:193-207) and the models solve each equation on
    // its own (kOmegaSSTBase.C:593/:618, kEpsilon.C:268/:288); the device closures take these.
    //
    // The ...KE figures above are the pair MERGED -- the tighter tolerance, relTol and maxIter, the larger
    // minIter -- which the device closures took until 2026-10-22: with k staged at 1e-13 beside omega at
    // 1e-15, k ran to its sweep cap at every solve on motorBike. They stay for the callers that still carry
    // one rule for the pair or take the pair's for a field of their own: the rho mirror drivers' host
    // closures, Maxwell's sigma, a scalarTransport object's relTol.
    scalar tolK = 1e-6, relTolK = 0.0, tolKFinal = 1e-6, relTolKFinal = 0.0;
    int    maxIterK = 1000, minIterK = 0, maxIterKFinal = 1000, minIterKFinal = 0;
    scalar tolEps = 1e-6, relTolEps = 0.0, tolEpsFinal = 1e-6, relTolEpsFinal = 0.0;
    int    maxIterEps = 1000, minIterEps = 0, maxIterEpsFinal = 1000, minIterEpsFinal = 0;
    // each entry's `norm` (solver_norm.cuh); the k slot is nuTilda's under Spalart-Allmaras
    SolverNorm normP, normPFinal, normU, normUFinal, normK, normKFinal, normEps, normEpsFinal;
    // TWO flags, because OF selects the Final entry two different ways and the difference is visible in
    // its log on any PISO-mode case (nOuterCorrectors 1, two pressure correctors):
    //
    //   GAMG: Solving for p, Initial residual = 0.0513, Final residual = 2.786e-04, No Iterations 4
    //   GAMG: Solving for p, Initial residual = 0.0042, Final residual = 5.988e-11, No Iterations 16
    //
    // corrector 1 stopped on `p` (relTol 0.01), corrector 2 on `pFinal` (1e-10, relTol 0) -- so pFinal
    // is NOT simply "the last outer iteration". pEqn.H asks for it explicitly:
    //     pEqn.solve(p.select(pimple.finalInnerIter()))
    // and finalInnerIter() = last PISO corrector AND last non-orthogonal pass (pimpleControlI.H:98),
    // gated on the outer iteration only when `finalOnLastPimpleIterOnly` is set, which defaults false.
    //
    // UEqn.H and the turbulence models instead call the bare solve(), which resolves through
    // fvMatrix::solverDict() -> psi_.select(mesh.data().isFinalIteration()) -- the flag pimpleControl
    // sets for the whole of the final OUTER corrector. Same case, same log: Ux converges to 3.1e-07
    // from an initial 3.3e-03, i.e. past the `U` relTol of 0.1, so it is on UFinal every step.
    //
    // Neither is ever set on the steady path: OF's simpleControl has no Final concept either.
    bool   finalInner = false;   // p        -- last pressure corrector, last non-orth pass
    // WHICH inner (pressure) corrector this is, 0-based. OpenFOAM's pEqn.H ends every corrector with
    // U.correctBoundaryConditions(), where a flux-conditional patch re-runs updateCoeffs on the flux
    // that corrector just produced -- EXCEPT on the first one of a pass that ran no momentum predictor,
    // where the patches are still updated() from the momentum assembly and mixedFvPatchField::evaluate
    // skips updateCoeffs (mixedFvPatchField.C:234-237). The interFoam loop carries the same rule
    // (DeviceUBoundaryCall::evaluateStillUpdated).
    int    innerCorrector = 0;
    bool   finalIter  = false;   // U, k/eps -- anywhere in the last outer corrector
    int    pMaxIter() const { return finalInner ? maxIterPFinal : maxIterP; }
    int    pMinIter() const { return finalInner ? minIterPFinal : minIterP; }
    int    uMaxIter() const { return finalIter  ? maxIterUFinal : maxIterU; }
    int    uMinIter() const { return finalIter  ? minIterUFinal : minIterU; }
    scalar pTol()     const { return finalInner ? tolPFinal     : tolP; }
    scalar pRelTol()  const { return finalInner ? relTolPFinal  : relTolP; }
    bool   pNoNorm()  const { return (finalInner ? normPFinal : normP).noNorm(); }
    bool   uNoNorm()  const { return (finalIter  ? normUFinal : normU).noNorm(); }
    bool   kNoNorm()  const { return (finalIter  ? normKFinal : normK).noNorm(); }
    bool   epsNoNorm() const { return (finalIter ? normEpsFinal : normEps).noNorm(); }
    scalar uRelax()   const { return finalIter  ? relaxUFinal   : relaxU; }
    bool   uRelaxed() const { return finalIter  ? relaxEquationUFinal : relaxEquationU; }
    // The factor for a solve that, like fvMatrix::relax(alpha) itself (fvMatrix.C:1104), leaves the
    // matrix as assembled for alpha <= 0 (deviceSolveScalarTransport): 0 when the case names none.
    scalar kRelaxEqn()   const { return (finalIter ? relaxEquationKFinal : relaxEquationK) ? kRelax() : scalar(0); }
    scalar epsRelaxEqn() const { return (finalIter ? relaxEquationEpsFinal : relaxEquationEps) ? epsRelax() : scalar(0); }
    scalar reThetatRelaxEqn() const
    {
        return (finalIter ? relaxEquationReThetatFinal : relaxEquationReThetat)
            ? (finalIter ? relaxReThetatFinal : relaxReThetat) : scalar(0);
    }
    scalar gammaIntRelaxEqn() const
    {
        return (finalIter ? relaxEquationGammaIntFinal : relaxEquationGammaInt)
            ? (finalIter ? relaxGammaIntFinal : relaxGammaInt) : scalar(0);
    }
    scalar pRelax()   const { return finalIter  ? relaxPFinal   : relaxP; }
    scalar kRelax()   const { return finalIter  ? relaxKFinal   : relaxK; }
    scalar epsRelax() const { return finalIter  ? relaxEpsFinal : relaxEps; }
    scalar uTol()     const { return finalIter  ? tolUFinal     : tolU; }
    scalar uRelTol()  const { return finalIter  ? relTolUFinal  : relTolU; }
    scalar keTol()    const { return finalIter  ? tolKEFinal    : tolKE; }
    scalar keRelTol() const { return finalIter  ? relTolKEFinal : relTolKE; }
    scalar kTol()       const { return finalIter ? tolKFinal       : tolK; }
    scalar kRelTol()    const { return finalIter ? relTolKFinal    : relTolK; }
    int    kMaxIter()   const { return finalIter ? maxIterKFinal   : maxIterK; }
    int    kMinIter()   const { return finalIter ? minIterKFinal   : minIterK; }
    scalar epsTol()     const { return finalIter ? tolEpsFinal     : tolEps; }
    scalar epsRelTol()  const { return finalIter ? relTolEpsFinal  : relTolEps; }
    int    epsMaxIter() const { return finalIter ? maxIterEpsFinal : maxIterEps; }
    int    epsMinIter() const { return finalIter ? minIterEpsFinal : minIterEps; }
    // fvSolution PIMPLE/finalOnLastPimpleIterOnly (pimpleControl.C:53, default false).
    bool   finalOnLastPimpleIterOnly = false;
    int    bicgCheckEvery = 1;      // batched convergence for ALL BiCGStab solves (momentum + k/eps); BRAE_BICG_CHECK_EVERY.
    bool   turbulent = false;
    bool   useGraph  = true;     // replay the pressure V-cycle from a cached CUDA graph (#7c-loop)
    bool   bounded   = false;    // "bounded Gauss upwind": add -Sp(div(phi),U). Set from fvSchemes; default off.
    bool   consistent = false;   // SIMPLEC (rAtU consistency correction, p=1). Set from fvSolution SIMPLE.consistent.
    bool   linearUpwind = false; // div(phi,U) "linearUpwind": add the deferred gradient correction. Set from fvSchemes.
    // div(phi,U) bare "linear" = central differencing (OF linear.H:106 -> the geometric weights).
    // Standard for LES, where upwind dissipation would damp the resolved turbulence the model exists to
    // capture. Unbounded by construction, which is why cases pair it with `bounded`.
    bool   divULinear = false;
    bool   linearUpwindV = false;// div(phi,U) "linearUpwindV": linearUpwind + OF's vector direction limiter (also sets linearUpwind).
    // div(phi,U) "limitedLinearV k": OF's NVDVTVDV vector limiter -- ONE limiter per face built from the
    // whole velocity vector, blending the central and upwind weights IMPLICITLY (no deferred correction).
    // laminar { model Maxwell; } -- the viscoelastic stress transport. nuM is the polymer viscosity and
    // lambda its relaxation time; both are material properties, not closure constants, and OF refuses
    // the model without them.
    // PIMPLE/momentumPredictor (OF pimpleControl, default TRUE). When off, pimpleFoam still ASSEMBLES
    // and relaxes UEqn -- rAU and HbyA come from it -- but never solves it: U is updated only by the
    // pressure corrector. laminar/planarPoiseuille turns it off, and solving anyway made its first step
    // 56% fast (0.00535 against 0.00343 m/s) because the predictor moved U before the corrector did.
    bool   momentumPredictor = true;
    // PIMPLE/correctPhi (OF createDyMControls.H, default = mesh.dynamic()). After the mesh moves, the
    // stored flux belongs to the OLD geometry: OF rebuilds the ABSOLUTE flux from the mapped surface
    // velocity (phi = Sf & Uf) and then PROJECTS it divergence-free by solving a pcorr Poisson, before
    // any momentum or pressure equation sees it. Skipping it leaves the step starting from a flux that
    // does not satisfy continuity on the mesh it is about to be used on.
    // PIMPLE loop contract (OF pimpleControl). These are not tuning knobs -- each selects part of the
    // pressure-velocity algorithm, so an unread one means solving a DIFFERENT algorithm.
    //
    // turbOnFinalIterOnly defaults to TRUE in OpenFOAM: turbulence->correct() runs ONCE per time step,
    // on the final outer corrector, because the outer loop is iterating the pressure-velocity coupling,
    // not the turbulence transport. brae corrected on every outer corrector, which on a case with
    // nOuterCorrectors 5 advanced the turbulence model five times per physical step. A 30-case sweep
    // missed it: most tutorials use nOuterCorrectors 1, where the two cadences coincide.
    bool   turbOnFinalIterOnly = true;
    bool   solveFlow = true;            // OF: skip the momentum/pressure solve entirely when false
    bool   simpleRho = false;           // OF SIMPLErho: compressible rho update cadence; inert here
    // PIMPLE residualControl: outer-loop convergence. When every controlled field meets its absolute or
    // RELATIVE tolerance, OF runs ONE more iteration flagged as final and then leaves the loop early.
    // That changes which iteration is `final`, and therefore which solver settings are used and when
    // turbulence is corrected -- so it is not a cost-only control.
    struct OuterResidualControl { std::string field; scalar absTol = 0; scalar relTol = 0; };
    std::vector<OuterResidualControl> outerResidualControl;
    // WHICH PATCHES CARRY THE TURBULENCE WALL FUNCTION, one entry per fvPatch, 1 = yes. OpenFOAM applies
    // epsilonWallFunction/omegaWallFunction per BOUNDARY CONDITION -- they are BC objects on the
    // epsilon/omega field, so only a patch whose BC is one gets a cornerWeights_ entry and an
    // epsilon0/G0 override. brae selected those cells by PATCH TYPE instead, which is a different set
    // whenever a `wall`-typed patch carries a plain BC. EMPTY means "fall back to the patch type",
    // which is what the SA and LES paths use -- they have no epsilon/omega field to read.
    std::vector<char> turbWallPatch;
    // EACH epsilonWallFunction PATCH'S OWN Cmu, kappa and E, one entry per fvPatch (the model's on every other patch).
    // OpenFOAM's epsilonWallFunction reads them from its patch dictionary (wallFunctionCoefficients, epsilonWallFunction
    // FvPatchScalarField.C:192-195 and :417) and forms epsilon0 and G0 with them, not with the nut patch's or the model's.
    // EMPTY means the model-wide KEpsilonCoeffs values, for a caller that does not read epsilon's conditions.
    std::vector<scalar> epsWallCmu, epsWallKappa, epsWallE;
    // ...the same three for EACH omegaWallFunction / atmOmegaWallFunction PATCH when the second field is omega
    // (omegaWallFunctionFvPatchScalarField.C:191-193), in the same lists, and its own beta1 here (:408, default 0.075). EMPTY
    // on an epsilon case
    std::vector<scalar> omegaWallBeta1;
    // the Cmu a case writes in realizableKE's coeffDict, which the model never reads (realizableKE.C:151-182) and the
    // dissipation mixing-length inlet does, ahead of its own (turbulentMixingLengthDissipationRateInletFvPatchScalarField.C
    // :149). -1: none written
    scalar realizableDictCmu = -1;
    // EACH atmEpsilonWallFunction / atmOmegaWallFunction PATCH'S z0, one entry per fvPatch: the patch's per-face z0 where its
    // epsilon (omega) condition is one of the two, empty elsewhere (fillAtmWallZ0). EMPTY when no patch carries one.
    std::vector<std::vector<scalar>> atmWallZ0;
    // (patch index, table) for each of them whose z0 is a table of time (atmZ0Time)
    std::vector<std::pair<std::size_t, Function1>> atmWallZ0Time;
    // EACH PATCH'S epsilon (omega) CONDITION, one entry per fvPatch: its sublayer blender (wallFunctionBlenders, resolved by
    // the factory) and its lowReCorrection, for fillWallBlend; turbWallOmega says the field is omega. EMPTY when the caller
    // did not read them
    bool turbWallOmega = false;
    std::vector<WallBlender> turbWallBlend;
    std::vector<char> turbWallLowRe;
    // WHICH PATCHES CARRY A NUT WALL FUNCTION, one entry per fvPatch, 1 = yes: a `wall` patch whose 0/nut condition is one of the
    // nut wall-function family (isNutWallFnType). OpenFOAM's nut on a wall patch is whatever that patch's own nut condition
    // evaluates (nut_.correctBoundaryConditions() in correctNut), so a wall patch carrying a plain nut condition -- a slip ground
    // with nut calculated or zeroGradient, a low-Re wall with fixedValue 0 -- is not given a wall function's value. EMPTY means
    // "fall back to the patch type", for a caller that does not read nut's conditions.
    std::vector<char> nutWallFnPatch;
    // OF createDyMControls.H, default FALSE: the mesh moves once per time step, on the first outer
    // iteration. When true it moves before EVERY outer corrector, so the outer loop converges the mesh
    // position alongside the pressure-velocity coupling.
    bool   moveMeshOuterCorrectors = false;
    // dynamicFvMesh::controlledUpdate -- dynamicMeshDict updateControl/updateInterval (OF's timeControl
    // with the "update" prefix). Default is every step.
    std::string meshUpdateControl = "always";
    int         meshUpdateInterval = 1;
    bool   correctPhi = false;
    // fvSolution solvers.pcorr -- OF's own tutorials give it a LOOSE tolerance (0.02) and relTol 0,
    // because the projection only has to remove the mapping error, not converge a pressure field.
    scalar tolPcorr = 0.02, relTolPcorr = 0.0;
    int    maxIterPcorr = 1000;
    // ...and its minIter, OpenFOAM's floor on the iterations (PCG.C:127,197-200); default 0
    int    minIterPcorr = 0;
    // ...and pcorrFinal's, which CorrectPhi solves its last non-orthogonal pass on (CorrectPhi.C:108-110)
    scalar tolPcorrFinal = 0.02;
    scalar relTolPcorrFinal = 0.0;
    int    maxIterPcorrFinal = 1000;
    int    minIterPcorrFinal = 0;
    // an entry fvSolution lacks: OpenFOAM stops at the pass that looks it up (solution.C:474-478), so brae refuses there
    bool   pcorrMissing = false;
    bool   pcorrFinalMissing = false;
    SolverNorm normPcorr, normPcorrFinal;
    // the solver each of the two entries names where it is not PCG with diagonal, which correctPhi runs: its notice
    std::string pcorrAsked, pcorrFinalAsked;
    bool   maxwell = false;
    scalar maxwellNuM = 0.0;
    scalar maxwellLambda = 0.0;
    bool   divSigmaVanAlbada = false;   // div(phi,sigma) Gauss vanAlbada (what both Maxwell tutorials name)
    // interFoam's VoF transport, both halves of it, in the same `twoByk` currency every other limited
    // scheme here uses (see kVanLeerTwoByk in device_mesh.cuh): > 0 is limitedLinear's 2/max(k,SMALL),
    // 0 is vanAlbada, -1 is vanLeer. Every interFoam tutorial writes
    //     div(phi,alpha)   Gauss vanLeer;
    //     div(phirb,alpha) Gauss linear;
    // so vanLeer is the default here and the compression flux is plain linear. Both are REFUSED by name
    // when the case asks for something brae does not have -- substituting a limiter on the interface
    // transport is not a tolerance, it is a different interface.
    scalar divAlphaTwoByk   = -1.0;    // kVanLeerTwoByk
    bool   divAlphaRbLinear = true;    // div(phirb,alpha) Gauss linear
    // WHETHER THE CASE NAMED ONE, which the value alone cannot say: the defaults above are what
    // every interFoam tutorial asks for, so a test asserting `divAlphaTwoByk == kVanLeerTwoByk`
    // passes whether the parser selected it or never ran -- the exact shape of the div(phi,sigma)
    // defect above. Caught by the fail-proof on tests/test_scheme_blocks.cu, 2026-09-16.
    bool   foundDivAlpha    = false;
    bool   foundDivAlphaRb  = false;
    scalar relaxSigma = 1.0;            // relaxationFactors/equations/sigma (OF sigmaEqn.relax(); absent -> none)
    bool   gsSigma = false;             // solvers/sigma smoothSolver + a GaussSeidel smoother
    // sigma's own stop rule, from solvers/sigma and, on PIMPLE's final iteration, solvers/sigmaFinal (Maxwell.C:236
    // solves sigmaEqn on fvMatrix::solverDict(), sigma.select(isFinalIteration()), fvMatrix.C:1536-1542), each key with
    // lduMatrix::solver's default where the entry omits it. sigma solved on the turbulence slot's figures before.
    scalar tolSigma = 1e-6, relTolSigma = 0.0, tolSigmaFinal = 1e-6, relTolSigmaFinal = 0.0;
    int    maxIterSigma = 1000, minIterSigma = 0, maxIterSigmaFinal = 1000, minIterSigmaFinal = 0;
    bool   sigmaFinalMissing = false;
    SolverNorm normSigma, normSigmaFinal;
    // its solver: smoothSolver + a GaussSeidel-family smoother, which one, and nSweeps (sigma, sigmaFinal)
    bool   gsSigmaSym = true, gsSigmaFinal = false, gsSigmaSymFinal = true;
    int    nSweepsSigma = 1, nSweepsSigmaFinal = 1;
    bool   sigmaGS()      const { return finalIter ? gsSigmaFinal      : gsSigma; }
    bool   sigmaGSSym()   const { return finalIter ? gsSigmaSymFinal   : gsSigmaSym; }
    int    sigmaNSweeps() const { return finalIter ? nSweepsSigmaFinal : nSweepsSigma; }
    scalar sigmaTol()     const { return finalIter ? tolSigmaFinal     : tolSigma; }
    scalar sigmaRelTol()  const { return finalIter ? relTolSigmaFinal  : relTolSigma; }
    int    sigmaMaxIter() const { return finalIter ? maxIterSigmaFinal : maxIterSigma; }
    int    sigmaMinIter() const { return finalIter ? minIterSigmaFinal : minIterSigma; }
    bool   divULimitedV = false;
    scalar divUTwoBykV  = 2.0;   // OF limitedLinearLimiter twoByk_ = 2/max(k, SMALL); k = 1 -> 2
    // OF LUST.H's two shares: weights() = 0.75*linear + 0.25*linearUpwind::weights(), and
    // correction() = 0.25*linearUpwind::correction(). Named here so the matrix and the deferred
    // correction cannot drift apart -- they have to sum to 1.
    static constexpr scalar lustCentralFrac = 0.75;
    static constexpr scalar lustUpwindFrac  = 0.25;
    bool   lust = false;         // div(phi,U) "LUST": deferred correction = 0.75*linear + 0.25*linearUpwind (OF LUST.H).
    // THE LAPLACIAN'S OWN snGrad SCHEME, from laplacianSchemes ONLY. An `fvm::laplacian` entry carries
    // its own snGrad scheme, built from that entry's Istream (laplacianScheme.H:121-141), so
    // `Gauss linear corrected` governs every laplacian in the solver and nothing else.
    // NAMED FOR THE COEFFICIENTS BUT MEANING THE CORRECTION -- read `nonOrthCoeffs` below before using it.
    bool   nonOrth = false;      // laplacianSchemes "corrected"|"limited": nonOrthDeltaCoeffs implicit + explicit corrVec.grad correction.
    // ...AND THE COEFFICIENT CHOICE, WHICH IS A SECOND FACT. `uncorrected` takes nonOrthDeltaCoeffs with
    // the correction flux left off: uncorrectedSnGrad.H:113-119 returns mesh().nonOrthDeltaCoeffs()
    // exactly as correctedSnGrad.H:108-114 does, and only orthogonalSnGrad.H:113-119 returns
    // deltaCoeffs(). With `nonOrth` alone -- which `hasWord(ln, "corrected")` leaves FALSE for the word
    // `uncorrected`, since it is word-boundaried -- brae ran ORTHOGONAL under the name `uncorrected`,
    // indistinguishable from the case having said `orthogonal`. Every consumer that picks coefficients
    // must read `nonOrth || nonOrthCoeffs`; every consumer that decides whether to ADD the correction
    // flux must read `nonOrth` alone.
    bool   nonOrthCoeffs = false;
    scalar nonOrthLimit = 1.0;   // that entry's "limited <psi>" coeff (OF fv::limitedSnGrad); 1.0 = "corrected" (unlimited).
    // fvc::snGrad's scheme, from snGradSchemes ONLY -- A DIFFERENT OPERATOR WITH A DIFFERENT ENTRY.
    // fvcSnGrad.C:56-64 looks the field up in snGradSchemes (schemesLookup.C:249-253); the laplacian
    // never consults that block and snGrad never consults the laplacian's. The block is OPTIONAL and
    // its own default is `corrected` (schemesLookup.C:82, populate(dict, "corrected")) -- which is why
    // snGradCorrected starts TRUE while nonOrth starts false: an absent snGradSchemes means corrected,
    // an absent laplacianSchemes is a FatalError in OpenFOAM (schemesLookup.C:83, mandatory).
    //
    // rhoSimpleFoam and simpleFoam reach fvc::snGrad in exactly one place, the SIMPLEC flux correction
    // (pcEqn.H:27,64 and pEqn.H:14): interpolate(rho*(rAtU - rAU))*fvc::snGrad(p)*magSf. Without
    // `consistent yes` these two are read by nothing, which is why the collapse survived: every rho
    // fixture with the blocks disagreeing (rhoCtl, rhoPM) is a perfect box, where corrected ==
    // orthogonal. validation/rhoSnGrad is the fixture that can see it.
    bool   snGradCorrected = true;   // snGradSchemes "corrected"|"limited"; OF's default when the block is absent
    // the snGrad block's own coefficient choice -- see nonOrthCoeffs above. TRUE with snGradCorrected
    // because OpenFOAM's absent-block default is `corrected`, which takes nonOrthDeltaCoeffs.
    // PARSED BUT NOT YET READ: the only consumer of this block's pair is rhoSimpleFoam's
    // `correctedFvcSnGrad` (rhoSimpleFoamDriver_cpp.cu:221), which is threaded in its own gated unit
    // against validation/rhoSnGrad. Stored here because the one reader answers both blocks at once; it is
    // a fact with no consumer yet, NOT a field that consumers leave unset.
    bool   snGradNonOrthCoeffs = true;
    scalar snGradLimit     = 1.0;    // snGradSchemes "limited <psi>" coeff; 1.0 = uncapped
    int    nNonOrth = 0;         // SIMPLE.nNonOrthogonalCorrectors: extra pressure-correction passes (pEqn re-solved nNonOrth+1 times). Set from fvSolution.
    scalar gradULimitK = 0.0;    // grad(U) "cellLimited Gauss linear <k>" coeff (OF cellLimitedGrad<minmod>); 0 = unlimited. Set from fvSchemes.
    bool   limitedK = false, limitedEps = false;  // div(phi,k|epsilon) "limitedLinear": implicit limited weight. Set from fvSchemes.
    bool   luK = false, luEps = false;             // div(phi,k|epsilon|nuTilda) "linearUpwind": deferred gradient correction. Set from fvSchemes.
    // kOmegaSSTLM's ReThetat and gammaInt: div(phi,ReThetat) and div(phi,gammaInt) (kOmegaSSTLM.C:537, :573), one scheme for
    // the two as deviceKOmegaSSTLMCorrect takes it. Set from fvSchemes by simpleFoam (gpuSimpleFoam.cu,
    // transitionScalarScheme), which sets lmSchemeRead; a driver that does not read them (pimpleFoam) runs both upwind,
    // `bounded` as div(phi,U) says, as before.
    bool   lmSchemeRead = false;
    bool   boundedLM = false;
    bool   limitedLM = false;
    bool   luLM = false;
    // ...and their gradients' cellLimited coefficients, 0 unlimited: grad(ReThetat) and grad(gammaInt), each its own entry
    // (transitionFieldGradRefused), and the gradient each one's linearUpwind names (transitionScalarScheme)
    scalar gradReThetatLimitK = 0.0, gradGammaIntLimitK = 0.0;
    scalar gradReThetatLULimitK = 0.0, gradGammaIntLULimitK = 0.0;
    // "the case ASKED for smoothSolver + a GaussSeidel smoother", read from fvSolution
    // solvers.{k|nuTilda} / {epsilon|omega} / U. For `symGaussSeidel` brae now runs OpenFOAM's own
    // sweep (device_sym_gauss_seidel.cuh level-schedules symGaussSeidelSmoother.C without changing an
    // operation). For `GaussSeidel` it does not -- OF's is the ascending walk only -- and that one
    // substitution is announced by linear_solver_setup.cuh.
    bool   gsK = false, gsEps = false;
    bool   gsU = false;
    // ...and WHICH GaussSeidel it asked for. OF has two smoothers under that family and they are not
    // settings of one another: symGaussSeidelSmoother.C walks the cells up then back down,
    // GaussSeidelSmoother.C walks them up ONLY -- its sweep loop has no second half. brae runs whichever
    // the case named (device_sym_gauss_seidel.cuh). One flag for the transported turbulence pair, as
    // nSweeps is, so a case naming different smoothers on k and epsilon|omega is refused rather than run
    // with whichever entry was read first.
    bool   gsUSym = true, gsKESym = true;
    // fvSolution solvers/<field>/nSweeps (smoothSolver.C:78, default 1): the sweeps between residual
    // EVALUATIONS, so it decides where a solve stops, not merely how fast it gets there.
    int    nSweepsU = 1, nSweepsHe = 1, nSweepsKE = 1;
    // nuTilda's OWN smoother and sweep count (Spalart-Allmaras). The case-order path does not run them --
    // it sweeps nuTilda with gsKESym and one sweep between evaluations, and says so (linear_solver_setup.cuh)
    // -- but the colour rule runs each field's own entry, so it needs them read.
    bool   gsNuTildaSym = true;
    int    nSweepsNuTilda = 1;
    // simpleFoam's COLOUR RULE was asked for: the driver sets it unless BRAE_SIMPLE_CASE_SOLVER=1, and the
    // solver decides per field whether the rule applies (device_simple_foam.cu, colourU_ / colourTurb_).
    bool   colourWhereGaussSeidel = false;
    // The ENERGY equation on a smoothSolver + GaussSeidel-family smoother, and which of the two OF
    // smoothers. True only when the case asks AND the calling driver honours it (SolverRunsAs::
    // smoothSolverOnEnergy) -- a shared flag that assumed the caller is how the mirror came to run
    // BiCGStab under a notice that said nothing.
    bool   gsHe = false, gsHeSym = true;
    // fvSolution asked for `preconditioner DILU` on U (OF's default for the momentum equations, and the
    // entry brae used to substitute Jacobi for). Only meaningful on the BiCGStab path -- a smoothSolver
    // has no preconditioner in OF either.
    bool   diluU = false;
    // DILU on the TURBULENCE solve (k, epsilon/omega, nuTilda), when the case asks for it. Separate from
    // diluU because the two are different fvSolution entries and a case can name one without the other.
    //
    // This is not a cost knob. Measured on turbulentFlatPlate:kEpsilon at y+ ~ 1, over 60 consecutive k
    // solves: OpenFOAM DILU-preconditioned PBiCGStab reduces the residual to a median 0.0064 of initial,
    // overshooting the case relTol of 0.1 by more than 10x in a single iteration, while brae Jacobi
    // BiCGStab stops right at the threshold, median 0.0726. In the stiff k-epsilon pair that leaves the
    // two fields mutually inconsistent every outer iteration and the case DIVERGES; solving them to
    // 1e-3 instead makes the same code converge to U 1.04e-05 of OpenFOAM.
    bool   diluKE = false;
    // The truncated Neumann series' degree on the transported turbulence scalars, when the case names
    // no preconditioner because brae is substituting its solver (linear_solver_setup.cuh has the
    // measurement). 1 is plain Jacobi -- the series' first term -- so 1 means "unchanged".
    int    polyDegKE = 1;
    // DILU on the ENERGY solve (h or e), when the case asks for it. A third entry because it is a third
    // fvSolution block: every compressible tutorial writes `"(U|e|k|epsilon)" { preconditioner DILU; }`,
    // so a driver honouring two of the three still substitutes Jacobi on the energy equation. Only the
    // OF-mirror driver consumes this; the legacy compressible drivers keep Jacobi there and say so.
    bool   diluHe = false;
    scalar twoBykK = 2.0, twoBykEps = 2.0;         // 2/max(k_,SMALL) from the limitedLinear coefficient (k_=1 -> 2).
    // div(phi,h|e) and div(phi,K|Ekp) -- the ENERGY equation's convection scheme (rhoSimpleFoam). Read from
    // fvSchemes like every other div scheme; brae used to hardcode upwind here and silently ignore what the
    // case asked for, which is a first-order downgrade that still converges. The K/Ekp term takes the same
    // scheme because OF's tutorials point div(phi,K) at the same entry ($energy) as div(phi,e).
    // div(phi,h|e) "bounded": OF's boundedConvectionScheme subtracts fvm::Sp(fvc::surfaceIntegrate(phi), he).
    // It vanishes at converged continuity, so every steady duct gate passes without it -- but it is a real
    // STABILISER while div(phi) != 0, and the NACA0012 case at Mach 0.72 diverges in one iteration without it.
    bool   boundedHe = false;
    // Same story for the turbulence scalars. OF's `bounded` is a per-SCHEME wrapper
    // (boundedConvectionScheme wraps one div), so div(phi,k) can be bounded while div(phi,U) is not.
    // brae read `bounded` only off the div(phi,U) line and reused that one flag for every scalar, so
    // demo/delta and demo/f16 (`div(phi,U) Gauss LUST` + `div(phi,nuTilda) bounded ...`) ran nuTilda
    // UNBOUNDED. The term is -Sp(div(phi),f): on an upwind row it takes diag from sum|outflow phi| to
    // sum|inflow phi| = sum|offdiag|, i.e. it guarantees marginal diagonal dominance. Without it any
    // cell with net inflow (everywhere, before continuity converges) is not diagonally dominant.
    bool   boundedK   = false;   // div(phi,k) / div(phi,nuTilda)
    bool   boundedEps = false;   // div(phi,epsilon) / div(phi,omega)
    bool   limitedHe = false;                      // div(phi,h|e) "limitedLinear"
    bool   luHe = false;                           // div(phi,h|e) "linearUpwind"
    scalar twoBykHe = 2.0;
    // div(phi,K|Ekp), the KINETIC term -- a separate fvSchemes entry from div(phi,h|e) and a separate
    // discretisation in OF. All four keys used to OR into the He slots, so a case asking for
    // `div(phi,e) linearUpwind` + `div(phi,K) upwind` ran the kinetic term second-order anyway (and the
    // reverse ran the energy equation first-order). They agree in every stock tutorial, where both are
    // `$energy` -- which is exactly why the merge went unnoticed.
    bool   boundedKin = false;
    bool   limitedKin = false;
    bool   luKin = false;
    scalar twoBykKin = 2.0;
    bool   foundKinScheme = false;                 // false -> mirror the He slots (the old behaviour)
    // OF's RAS/LES `turbulence` switch (RASModel.C:70, getOrDefault<Switch>("turbulence", true)). `off`
    // makes correct() return immediately: k, epsilon/omega and nut stay FROZEN at their initial values
    // while the momentum equation keeps using that frozen nut. It is NOT the same as `simulationType
    // laminar`, where nut is zero and never read. brae never read the switch, so a case asking to freeze
    // the turbulence ran a fully live model. Found by dict_audit (E5) once the audit was made to run on
    // REFUSED cases -- aerofoilNACA0012 sets it, and aerofoilNACA0012 refuses on fvOptions.
    bool   turbulenceOn = true;
    // B1: SIMPLE/transonic. OF's rhoSimpleFoam pEqn.H takes a different branch entirely -- the pressure
    // equation gains an IMPLICIT convection term fvm::div(phid, p) with phid = (psi_f/rho_f)*phiHbyA, the
    // part of phiHbyA now carried implicitly is subtracted off, and the matrix is relaxed (the subsonic
    // branch relaxes only the FIELD, never the equation). Running a transonic case down the subsonic
    // branch converges to a wrong answer in silence, which is why this was a refusal until now.
    bool   transonic = false;
    // OF fvMatrix::relax() applies relaxationFactors/equations/<field> and does NOTHING when the entry is
    // absent (fvMatrix.C:1250-1263 -- it only relaxes if relaxEquation() finds one). Both facts matter:
    // the factor AND whether it was given.
    bool   hasRelaxPEqn = false;
    scalar relaxPEqn = 1.0;
    // ...and whether relaxationFactors/fields names p or pFinal (or a `default`) at all: then p.relax() runs, a factor
    // of 1 included (solution.C:337-376, GeometricField.C:1089-1114), and its result re-evaluates a coupled patch from
    // the cells (GeometricFieldFunctions.C:99, coupledFvPatchField.H:198-204), a jump cyclic's pair without its jump.
    // relaxP alone cannot tell `p 1` from no entry.
    bool   relaxFieldPNamed = false;
    // grad(<turbulence scalar>) / grad(energy) cellLimited coefficients. Separate from gradULimitK: OF takes
    // one gradScheme entry per field, and aerofoilNACA0012 limits grad(U), grad(k) and grad(omega) alike.
    // The cellLimited coeff of the gradient the linearUpwind DIV STATEMENT names -- distinct from
    // gradULimitK/gradKLimitK, which come from an explicit gradSchemes `grad(U)`/`grad(k)` entry.
    // OF keeps these apart: linearUpwind.C takes mesh.gradScheme(gradSchemeName_), while kEpsilon.C's
    // production uses plain fvc::grad(U) -> gradSchemes `default`. Conflating them limits the production
    // gradient on a case that never asked for it, which collapses GbyNu and with it epsilon.
    // OF laminarModels::generalizedNewtonian + powerLaw viscosity (simulationType laminar, laminar{}).
    // Replaces the molecular viscosity with a strain-rate-dependent one; see device_generalized_newtonian.
    bool   gnPowerLaw = false;
    scalar gnNuMin = 0.0, gnNuMax = 0.0, gnN = 1.0;
    scalar gradULULimitK = 0.0;                    // linearUpwind's own grad(U)
    // ONE ENTRY, ONE FIELD. The four turbulence slots below were two until 2026-11-03: gradKLimitK took
    // whichever of grad(k), grad(omega), grad(epsilon), grad(nuTilda) came last, plus the gradient
    // div(phi,omega)'s linearUpwind names, and gradKLULimitK served the linearUpwind of both scalars.
    // The legacy closures read neither for CDkOmega or the laplacian correction, so a cellLimited
    // grad(k)/grad(omega) changed nothing: on the coarse motorBike, cold and tight, brae's fields were
    // bit-identical with and without it while OpenFOAM's omega moved 3.4e-02 (Arrhenius job 4860833).
    scalar gradKLULimitK = 0.0;                    // the gradient div(phi,k|nuTilda)'s linearUpwind names
    scalar gradEpsLULimitK = 0.0;                  // the gradient div(phi,epsilon|omega)'s linearUpwind names
    scalar gradKLimitK = 0.0;                      // gradSchemes grad(k), grad(nuTilda) under SA; named-then-default
    scalar gradEpsLimitK = 0.0;                    // gradSchemes grad(epsilon|omega); named-then-default
    // Non-empty when grad(k) or grad(epsilon|omega) resolves to a scheme the legacy closures do not compute
    // (leastSquares, cellMDLimited, faceLimited, ...). The legacy driver refuses on it where the gradient is
    // taken; the OF-mirror closures resolve their own and compute leastSquares, so the parser only records it.
    std::string gradTurbUncomputed;
    scalar gradHeLimitK = 0.0;                     // grad(h) / grad(e)
    // The cellLimited coefficient of the gradient the KINETIC term's linearUpwind uses. Separate from
    // gradHeLimitK because fvSchemes gives div(phi,K|Ekp) its own entry, which may name a different
    // gradient from div(phi,h|e); it falls back to the energy's when the case omits it.
    scalar gradKinLimitK = 0.0;                    // grad(K) / grad(Ekp)
    // THE BASE SCHEME of each gradient DeviceSimpleSolver's step takes, true where its gradSchemes entry -- the named one,
    // else a quoted (regex) entry it matches, else `default` (schemesLookupDetail.C:76-89) -- is leastSquares
    // (leastSquaresGrad.C), `cellLimited leastSquares <k>` included: cellLimitedGrad computes its base first
    // (cellLimitedGrad.C:86). Resolved by parseFvSchemesControls through the lookup refuseDeviceDriverLeastSquares
    // makes, so the two cannot disagree; a slot set here takes its cellLimited coefficient (the *LimitK above) from that
    // same entry. False is Gauss linear, every case's gradient before; the energy's two have none and are refused.
    bool gradPLeastSq     = false;                 // grad(p)
    bool gradPcorrLeastSq = false;                 // grad(pcorr): correctPhi's non-orthogonal correction (CorrectPhi.C)
    bool gradULeastSq     = false;                 // grad(U)
    bool gradULULeastSq   = false;                 // the gradient div(phi,U)'s linearUpwind/LUST/DEShybrid names
    bool gradKLeastSq     = false;                 // grad(k), grad(nuTilda) under SA
    bool gradEpsLeastSq   = false;                 // grad(epsilon|omega)
    bool gradKLULeastSq   = false;                 // the gradient div(phi,k|nuTilda)'s linearUpwind names
    bool gradEpsLULeastSq = false;                 // the gradient div(phi,epsilon|omega)'s linearUpwind names
    KEpsilonCoeffs keCoeffs;                       // k-eps model coeffs (default = OF); read from turbulenceProperties RAS.kEpsilonCoeffs.
    bool   sst = false;                            // RASModel kOmegaSST (the "second turbulence scalar" eps slot holds omega).
    bool   lm = false;                             // RASModel kOmegaSSTLM (sst + Langtry-Menter gamma-ReThetat transition).
    // The model word AS THE CASE NAMES IT (RASModel / LESModel / "laminar"), for every print that talks
    // about the model. The prints used to derive a label from the flags (`sst ? "kOmegaSST" :
    // "kEpsilon"`), which labelled realizableKE, RNGkEpsilon, SpalartAllmaras and every LES model as
    // "kEpsilon" -- a wrong statement in the run log about which equations are being solved.
    std::string modelName = "laminar";
    KOmegaSSTCoeffs ksstCoeffs;                    // kOmegaSST coeffs (default = OF); read from RAS.kOmegaSSTCoeffs.
    KOmegaSSTLMCoeffs lmCoeffs;                    // kOmegaSSTLM's transition constants (default = OF), from kOmegaSSTLMCoeffs.
    bool   sa = false;                             // RASModel SpalartAllmaras (one-equation: the "k" slot holds nuTilda; no 2nd scalar).
    bool   des = false;                            // SpalartAllmarasDDES/kOmegaSSTDDES (simulationType LES): DES length-scale limiter; needs sa/sst=true.
    bool   iddes = false;                          // SpalartAllmarasIDDES: the improved (WMLES-capable) length scale on the SA DES path; implies des+sa.
    // IDDESDelta's hmax (IDDESDelta.C:150-175): `maxDeltaxyz` when the case names none, its deltaCoeff from maxDeltaxyzCoeffs
    // (maxDeltaxyz.C:114-120, default 2); `maxDeltaxyzCubeRoot`, the larger of maxDeltaxyz and cubeRootVol, both from
    // maxDeltaxyzCubeRootCoeffs (maxDeltaxyzCubeRootLESDelta.C:52-60, 77-89). Its Cw is in saCoeffs/ksstCoeffs.
    bool   iddesHmaxCubeRoot = false;
    scalar iddesHmaxDeltaCoeff = 2.0;
    scalar iddesCubeRootDeltaCoeff = 1.0;
    SpalartAllmarasCoeffs saCoeffs;                // SA coeffs (default = OF) + nutUSpaldingWallFunction E/kappa + CDES (DES) + IDDES blending constants.
    bool   les = false;                            // pure LES Smagorinsky (simulationType LES): ALGEBRAIC sub-grid nut,
                                                   // NO transport scalar (no k/epsilon/omega/nuTilda). Mutually exclusive with sa/sst/des.
    SmagorinskyCoeffs smagCoeffs;                  // Smagorinsky coeffs (default = OF Ck=0.094, Ce=1.048); read from LES.SmagorinskyCoeffs.
    // WALE: the same algebraic-LES slot, a different velocity scale. `les` stays the flag for
    // "nut is algebraic, there is no transport scalar"; this only picks which formula fills it.
    bool wale = false;
    // fvSchemes wallDist `method exactDistance`: the true Euclidean distance to the wall surface, rather
    // than OF's default connectivity-propagated meshWave. Different y => a different F1/F2/dTilda.
    bool exactWallDist = false;
    // fvSchemes wallDist updateInterval (wallDist.C:127, default 1): recompute the distance on every n-th mesh motion; 0 never
    int wallDistUpdateInterval = 1;
    // div(phi,U) `Gauss DEShybrid <s1> <s2> <delta> ...`: a per-face blend of a low-dissipation scheme
    // and an upwind-biased one, driven by a DES sensor. See deshybrid_coeffs.cuh.
    // LES `delta maxDeltaxyz`: the filter width is OF's face-normal hmax rather than cubeRootVol.
    // Every consumer of the filter width (Smagorinsky, WALE, the SA/SST DES length scale, DEShybrid)
    // must use the SAME one, or the scheme and the model disagree about the resolved scale.
    bool   lesDeltaMax = false;
    scalar lesDeltaCoeff = 2.0;      // maxDeltaxyz's deltaCoeff (maxDeltaxyz.C:114-121, default 2)
    scalar lesCubeRootCoeff = 1.0;   // cubeRootVol's deltaCoeff (cubeRootVolDelta.C:101-108, default 1)
    // `delta vanDriest` (vanDriestDelta.C): the geometric delta above is the one it wraps (vanDriestCoeffs' own `delta`);
    // kappa from the LES dictionary, Aplus/Cdelta/calcInterval from vanDriestCoeffs (:96-140)
    bool   lesVanDriest = false;
    scalar vdKappa = 0.41;
    scalar vdAplus = 26.0;
    scalar vdCdelta = 0.158;
    int    vdCalcInterval = 1;
    bool desHybrid = false;
    DesHybridCoeffs desCoeffs;
    WaleCoeffs waleCoeffs;
    NutWall nutWall = NutWall::Nutk;               // nut wall function, read from the 0/nut wall BC TYPE (not the model),
                                                   // so nutUBlended/nutUSpalding are honoured on kEpsilon/kOmegaSST like OF.
    AtmNutkWall atmNutk;                           // atmNutkWallFunction on the walls (k-based path): on, z0, boundNut, read
                                                   // from the 0/nut wall BC; off -> smooth nutkWallFunction
    // nutURoughWallFunction / atmNutWallFunction / atmNutUWallFunction on the walls (nutWall NutURough, AtmNut, AtmNutU): the
    // law and its entries, read from the 0/nut wall BC by selectNutWall
    NutWallLawCase nutLaw;
    // nutkWallFunction / nutUWallFunction on the walls (nutWall Nutk, NutU): their sublayer blender, one for every wall
    // (selectNutWall); kind -1 is the conditions' default, stepwise
    WallBlender nutBlend;
    // nutTabulatedWallFunction (nutWall == Tabulated): the walls' uPlusTable, its name, shape and values as read from
    // constant/<name> (readUPlusTable)
    std::string         nutTableName;
    UPlusTableCase      nutTable;
    std::vector<scalar> nutTableData;
    bool   needRef = false;                        // no fixedValue-p patch -> singular pressure: adjustPhi + setReference.
    label  pRefCell = 0;
    scalar pRefValue = 0.0;                        // pressure reference (fvSolution SIMPLE.pRefCell/pRefValue).
    int    pcgCheckEvery = 1;      // pressure AMG-PCG residual-read cadence (BRAE_PCG_CHECK_EVERY). 1 = exact per-iter
                                   // (bit-identical); K>1 cuts (K-1)/K of the PCG host syncs (overshoots conv by <K).
    bool   corrScaling = false;    // AMG coarse-correction scaling + flexible CG (BRAE_CORR_SCALING). Cuts AMG cycles
                                   // ~2x at scale (graded meshes); nonlinear precond -> not bit-identical to off.
    std::string caseDir = ".";     // case directory, for the AMG hierarchy cache (constant/polyMesh/.brae_amgcache).
    bool   writeCache = false;     // write the mesh + AMG caches this run (set by -partition or BRAE_MESH_CACHE).
};

// OF-style per-field solve report for one SIMPLE step (matches OpenFOAM's "Solving for Ux/Uy/Uz/p" + continuity block).
struct DeviceSimpleResidual
{
    scalar Ux = 0, Uy = 0, Uz = 0, p = 0, pFinal = 0;
    scalar UxFinal = 0, UyFinal = 0, UzFinal = 0;
    int UxIters = 0, UyIters = 0, UzIters = 0;     // U per-component final + nIter
    int pIters = 0;
    // energy. Captured here rather than left in the turbulence report because correctTurbulence() clears
    // that store before the turbulence solves, which would wipe the EEqn entry the energy already pushed.
    scalar he = 0, heFinal = 0;
    int    heIters = 0;
    scalar contLocal = 0, contGlobal = 0;          // time step continuity errors, raw (driver applies deltaT + cumulative)
    // polyMesh::solutionD(): +1 solved, -1 knocked out by an EMPTY patch. fvMatrix<vector>::solveSegregated
    // `continue`s on every -1 (fvMatrixSolve.C:157-164), so OpenFOAM prints no `Solving for U<cmpt>` line
    // for it and stores a default SolverPerformance whose initialResidual is Zero -- which is what the
    // cmptMax in solutionControl.C:232 then compares. The driver needs both facts to report and to
    // converge the way OpenFOAM does, so the step hands them back with the residuals.
    int solvedU[3] = {1, 1, 1};
};

} // namespace brae
