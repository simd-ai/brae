#pragma once
// CUDA implementation of the compressible standard k-epsilon closure -- the device twin of kEpsilon_cpp.
//
// provenance:
//   openfoam:  src/TurbulenceModels/turbulenceModels/RAS/kEpsilon/kEpsilon.C:225-292
//     wall:    .../wallFunctions/epsilonWallFunctions/epsilonWallFunction/
//              epsilonWallFunctionFvPatchScalarField.C  (the patch write, G0, the cell overwrite, and
//              manipulateMatrix -> setValues)
//     nut:     .../nutkWallFunctions/nutkWallFunction/nutkWallFunctionFvPatchScalarField.C
//     alphat:  src/TurbulenceModels/compressible/EddyDiffusivity/EddyDiffusivity.C:33-40
//     bound:   src/finiteVolume/cfdTools/general/bound/bound.C:38-62
//   reference: src/TurbulenceModels/turbulenceModels/RAS/kEpsilon/kEpsilon_cpp.cu
//              (gated against tools/dumpKEpsilon by tests/rho_kepsilon_vs_openfoam.sh)
//   cuda:      src/TurbulenceModels/turbulenceModels/RAS/kEpsilon/kEpsilon.cu
//   tests:     tests/test_rho_kepsilon_cuda.cu
//
// TWO FLUXES, NOT ONE, and this is the trap the incompressible lineage cannot show. fvm::div takes the
// MASS flux; divU is a DILATATION and takes the VOLUMETRIC one, phi/interpolate(rho)
// (compressibleTurbulenceModel.C). `bounded` subtracts the divergence of the EQUATION's own flux, which
// is the mass one. Where rho is uniform all three coincide and nothing discriminates them.
//
// THE EPSILON PRODUCTION IS C1*rho*GbyNu*Cmu*k, NOT C1*G/k. The two are equal only where
// nut == Cmu k^2/eps, which is exactly what is not true in a wall cell.
//
// nu IS A FIELD, NOT A SCALAR. rhoSimpleFoam_cpp.cu passes /*nu=*/0.0 to the reference precisely because
// the compressible lineage has no case-constant viscosity, and every fallback that read that scalar was
// a divide-by-zero. This module therefore has NO scalar-nu path: nuCell and nuBndFace are required, and
// so is nuWallFace, because the wall functions are written in terms of nu AT THE WALL FACE and not the
// adjacent cell's.
//
// THE DIFFUSIVITY'S BOUNDARY IS nut's OWN BOUNDARY, not the adjacent cell's. DkEff()/DepsilonEff() are
// volScalarFields, so fvm::laplacian takes their PATCH values. At an inlet OpenFOAM's nut_b is
// Cmu*k_b^2/eps_b, which is far from the cell's -- so this module takes the FACE variant of the boundary
// laplacian coefficients, never the cell one.
//
// WHAT THE CALLER MUST HAVE DONE BEFORE ENTERING (this module refreshes none of it -- the same contract
// rhoUEqn.cuh states):
//   1. buildDeviceWallData with the 5-ARG overload, wfPatch[pi] = epsilon.boundary[pi]->
//      isTurbulenceWallFunction(). The 4-arg overload falls back to the patch TYPE alone, and a `wall`
//      carrying a plain fixedValue epsilon then gets silently constrained.
//   2. rho, and nu = mu(T)/rho on cells AND boundary faces, from THIS iteration's temperature.
//   3. phiByRho = phi / interpolate(rho), on internal AND boundary faces.
//
// ORDER IS LOAD-BEARING, in three places:
//   - G is captured BEFORE the wall replacement, because that is where OpenFOAM writes it.
//   - relax() -> fvOptions.constrain() -> setValues(wall), in that order (kEpsilon.C:265-267). setValues
//     transfers source_[nei] -= coeff*value and then ZEROES that coeff, so only the FIRST setValues
//     touching a cell moves anything into its neighbours.
//   - the k equation has NO wall setValues and NO boundaryManipulate (kEpsilon.C:286-288); kqRWallFunction
//     is zeroGradient. Constraining k in wall cells the way epsilon is constrained is a different equation.
//
// REFUSED, not ignored -- a comment is not a refusal, and every flag below throws and names itself:
//   realizable / RNG (the reference implements neither, and the coefficient set has already been
//   substituted by the time it arrives), coupled patches, unported fvOptions, a div scheme other than
//   upwind, a turbulence wall function on a non-`wall` patch, and a case that bounds one of the two
//   convection terms but not the other.
#include "turbulence_transport.cuh"   // turbulence::SolveControls
#include "cf_types.cuh"
#include "device_buffer.cuh"
#include "device_mesh.cuh"
#include "device_boundary.cuh"
#include "device_kepsilon.cuh"    // DeviceWallData, deviceGradU, deviceGByNuFromGradU, deviceWallEpsG0
#include "device_dilu.cuh"        // the case's DILU preconditioner for the k and epsilon solves
#include "device_colour_gauss_seidel.cuh"   // DeviceCellColouring: the colour-order smoothSolver (FP-1)
#include "kepsilon_coeffs.cuh"
#include "pEqn.cuh"               // PressureMatrix -- the assembled scalar object, shared not redefined
#include "device_crank_nicolson_ddt.cuh"
#include <string>
#include <vector>

namespace brae {
// `fvSchemes` div and grad entries for ONE equation (cpu/limitedSchemes_cpp.cuh). Forward-declared
// because this header only holds POINTERS to them; the .cu that dereferences them includes the
// definition. Keeps a host scheme header out of every device translation unit that sees this one.
namespace cpu { struct EqnDivScheme; struct EqnGradScheme; }
namespace gpu {
namespace kEpsilonRAS {

struct KEpsilonInput
{
    // --- the two fluxes. See the header: they are not interchangeable. ---
    const DeviceBuffer<scalar>* phiInt      = nullptr;   // MASS flux, kg/s -- convection and `bounded`
    const DeviceBuffer<scalar>* phiBnd      = nullptr;
    const DeviceBuffer<scalar>* phiByRhoInt = nullptr;   // VOLUMETRIC flux -- divU ONLY
    const DeviceBuffer<scalar>* phiByRhoBnd = nullptr;
    // THE FLUX A FLUX-CONDITIONAL PATCH LOOKS UP, when that is not the equation's own -- the host
    // reference's Compressible::bcPhi. inletOutlet reads the registry's `phi`. In rhoSimpleFoam that IS
    // the mass flux above, so null (the equation's flux) is right. In interFoam's `density variable`
    // lineage the equation convects with rhoPhi, which the ALPHA step built from the phi the time step
    // started on; `phi` has been through the pressure correctors since. Measured on RAS/damBreak at
    // step one: rhoPhi is exactly 0 on all 46 atmosphere faces (phi started at rest) and phi is not.
    const DeviceBuffer<scalar>* bcPhiBnd = nullptr;

    // --- the compressible instantiation: alpha = 1, rho = the solver's relaxed density ---
    const DeviceBuffer<scalar>* rhoCell    = nullptr;
    const DeviceBuffer<scalar>* rhoBndFace = nullptr;
    // fvm::ddt(alpha, rho, k|epsilon) (kEpsilon.C:254,275; EulerDdtScheme.C:365-398): rDeltaT*rho*V on
    // the diagonal and rDeltaT*rho.oldTime()*psi.oldTime()*V in the source. rDeltaT is 1/deltaT under
    // `ddtSchemes default Euler` and 0 under steadyState, where OpenFOAM's term is an empty matrix.
    // psi.oldTime() is the field as correct() is entered, snapshotted there before the wall override
    // writes it. rhoOldCell is rho.oldTime() as the CALLER resolves it (the step's firstIteration rule,
    // rhoSimpleFoam_cpp.cuh StepInput); null falls back to rhoCell, the host closure's rhoOldAt.
    scalar                      rDeltaT    = 0.0;
    const DeviceBuffer<scalar>* rhoOldCell = nullptr;
    // A MOVING MESH, as the host reference carries it (kEpsilonRef::Compressible::V0 / meshPhi) and the
    // kOmegaSST kernels do: EulerDdtScheme::fvmDdt under mesh().moving() takes the OLD volumes in the
    // source, rDeltaT*rho.oldTime()*psi.oldTime()*V0, where the diagonal keeps V; and divU is the
    // divergence of the ABSOLUTE flux, fvc::div(fvc::absolute(phi, U)) = div(phi + mesh.phi())
    // (kEpsilon.C:232-235). Null together on a static mesh. These were absent here, and a moving mesh ran
    // on the current volumes and the relative flux with nothing said: MEASURED on RAS/floatingObject's
    // released body, one step, device against host -- k 5.8e-06, nut 3.4e-06, epsilon 6.5e-07.
    const DeviceBuffer<scalar>* V0         = nullptr;
    // ...and mesh().V00(), which CrankNicolson's moving branch weights the old-old level by
    // (CrankNicolsonDdtScheme.C:862-893). Required with V0 under `cn`; unread otherwise.
    const DeviceBuffer<scalar>* V00        = nullptr;
    const DeviceBuffer<scalar>* meshPhiInt = nullptr;
    const DeviceBuffer<scalar>* meshPhiBnd = nullptr;
    // ...and the mesh flux on a coupled pair's faces, which divU's absolute flux takes like any other
    // face's. Null on a static mesh or a mesh with no pair; a moving mesh WITH a pair is refused without it.
    const DeviceBuffer<scalar>* meshPhiIf  = nullptr;
    const DeviceBuffer<scalar>* nuCell     = nullptr;    // mu(T)/rho per cell.        REQUIRED.
    const DeviceBuffer<scalar>* nuBndFace  = nullptr;    // mu_b/rho_b per bnd face.   REQUIRED.
    const DeviceBuffer<scalar>* nuWallFace = nullptr;    // the same, in WALL-face order
                                                         // (deviceGatherWallNu).      REQUIRED.

    // nut's boundary as it stands ENTERING correct(): what DkEff(patchi)/DepsilonEff(patchi) are built
    // from. NOT the owner cell's nut -- see the header.
    const DeviceBuffer<scalar>* nutBndFace = nullptr;
    // The same, gathered into WALL-face order, for the wall functions' G0: OpenFOAM's
    // epsilonWallFunction reads nutw[facei] from the nut patch field as stored, not a fresh
    // nutkWallFunction of the current k and nu_w -- the two differ wherever rho_b has moved since the
    // value was stored (5.4e-05 on rhoKE at iteration 1, worth 1e-06 in k). Null = recompute (the
    // old arithmetic), so a caller that cannot gather still runs; the rho hook gathers it.
    const DeviceBuffer<scalar>* nutWallFace = nullptr;

    // Which BOUNDARY FACES carry a turbulence wall function, and the near-wall distance on each. The
    // predicate is per FACE and not per cell: a cell can touch a wall patch and an inlet at once, and
    // correctNut must give those two faces different values. DeviceWallData answers the CELL question,
    // which is the one the epsilon constraint needs; this is the other one.
    const DeviceBuffer<label>*  wfBndMask    = nullptr;
    const DeviceBuffer<scalar>* wallYBndFace = nullptr;   // nearWallDist y, per boundary face
    // nutkWallFunction's OWN Cmu^0.25, kappa, E and yPlusLam per boundary face, from the NUT patch's
    // entry (WallFunctionCoeffs; item 16h-port). Null -> the model-wide KEpsilonCoeffs values.
    const DeviceBuffer<scalar>* nutWfCmu25Bnd  = nullptr;
    const DeviceBuffer<scalar>* nutWfKappaBnd  = nullptr;
    const DeviceBuffer<scalar>* nutWfEBnd      = nullptr;
    const DeviceBuffer<scalar>* nutWfYplLamBnd = nullptr;
    // WHICH member of the nut wall-function family each BOUNDARY FACE carries, as a NutWall code, from
    // 0/nut's boundaryField types. Null -> all nutk, which is what this closure computed for every
    // wall-function face regardless of what the case named.
    const DeviceBuffer<label>*  nutWfKindBnd   = nullptr;
    // nutkWallFunction / nutUWallFunction's blender and binomial exponent per boundary face (wallFunctionBlenders, WallBlend
    // codes; -1 off such a patch); null when every face runs the default, stepwise
    const DeviceBuffer<label>*  nutWfBlendBnd  = nullptr;
    const DeviceBuffer<scalar>* nutWfBlendNBnd = nullptr;

    // --- velocity, for the production term and the wall functions ---
    const DeviceBuffer<scalar>* Ux = nullptr;
    const DeviceBuffer<scalar>* Uy = nullptr;
    const DeviceBuffer<scalar>* Uz = nullptr;

    // --- schemes ---
    // Only `Gauss upwind` (with or without `bounded`) is ported, because that is all the reference
    // assembles: its two div terms are plain fvm::div with no scheme argument. Anything else refuses.
    // The solver the case named for each transported scalar (item 58): `smoothSolver` + a
    // GaussSeidel-family smoother runs OpenFOAM's own sweep under its stopping rule; anything else keeps
    // BiCGStab. Per field, because fvSolution can name one for k and another for epsilon; ONE smoother
    // variant and ONE nSweeps for the pair, which linear_solver_setup refuses to resolve when they differ.
    bool   gsK = false, gsEps = false, gsSymmetric = true;
    int    nSweepsKE = 1;
    // ...or `solver PBiCG; preconditioner DILU;` for BOTH equations (device_pbicg.cuh): NOT PBiCGStab,
    // and it needs `precon` below to carry the mesh's DILU schedule. waves/mangroveInteraction names it.
    bool   pbicgKE = false;
    // psi.oldTime(): the PREVIOUS STEP's field, which the caller supplies once `turbOnFinalIterOnly no`
    // makes the closure run on every outer corrector. Null keeps the field at entry -- identical while the
    // closure runs once per step (GeometricField.C:904-917; the host twins carry the same note).
    const DeviceBuffer<scalar>* kOldIn = nullptr;
    const DeviceBuffer<scalar>* epsOldIn = nullptr;
    // THE SECOND EQUATION'S OWN SOLVER SETTING. `fvMatrix::solve()` looks the solver dictionary up by
    // FIELD name (fvMatrix.C:1536-1542), so `epsilonFinal` may name different tolerances, sweep counts or a
    // different solver from `kFinal` and OpenFOAM honours each (kEpsilon.C:268 / kOmegaSSTBase.C:593 solve
    // the second equation, :288 / :618 solve k). This closure took k's for both and the driver refused a
    // mismatch. Null keeps that: the caller has ONE setting and says so. The host twin is
    // kEpsilon_cpp.cu's EqnSolveSetting.
    const turbulence::SolveControls* epsSolve = nullptr;
    // ...or CrankNicolson's fvm::ddt in Euler's place (device_crank_nicolson_ddt.cuh), transcribed from
    // the host closure: the scheme's clock, the two equations' OWN ddt0 fields kept by the caller across
    // steps, rho.oldTime().oldTime() (the ones vector in the incompressible lineage, as rhoCell is) and
    // the fields' old-old levels (k.oldTime().oldTime(), which the caller rotates once per time index).
    // rDeltaT must still be positive -- it marks the equation transient and the old levels are taken
    // -- but the Euler term is not added. The static form only; the interFoam driver refuses
    // CrankNicolson beside a moving mesh before the closure is built.
    const cpu::fv::CrankNicolsonClock* cn = nullptr;
    DeviceCnDdt0*               cnDdt0Eps = nullptr;
    DeviceCnDdt0*               cnDdt0K   = nullptr;
    // ...and their patch halves, for a caller that writes the two fields (null: unkept)
    const DeviceCnDdt0PatchOperands* cnPatchEps = nullptr;
    const DeviceCnDdt0PatchOperands* cnPatchK   = nullptr;
    // A COLD START's epsilon.oldTime(), CREATED inside the first call after the wall function's update
    // (the host's Compressible::epsOldCreated, with the measurement): the cells and the boundary faces as
    // they stand there, handed back. Null on every later call.
    DeviceBuffer<scalar>*       epsOldCreated    = nullptr;
    DeviceBuffer<scalar>*       epsOldBndCreated = nullptr;
    const DeviceBuffer<scalar>* rhoOOCell = nullptr;
    const DeviceBuffer<scalar>* epsOO     = nullptr;
    const DeviceBuffer<scalar>* kOO       = nullptr;
    // + fvOptions(epsilon) and + fvOptions(k) for an option whose addSup is -fvm::Sp(coeff, field): one
    // coefficient per cell, which the matrix takes as diag += V*coeff after every other term and before
    // relax() (kEpsilon.C:258 and :279). The CALLER forms the coefficient, from whatever the option
    // reads -- the mangroves' is Cx*Cd*a*N*|U|. Empty = no such option. The incompressible lineage
    // only: OpenFOAM's density-weighted form is -Sp(rho*coeff) and no gate holds it.
    //
    // ONE ENTRY PER OPTION: `fvOptions(k)` is a sum over the list, so two options that name the same
    // cell each add their own -Sp, and the matrix takes diag += V*coeff_1 then diag += V*coeff_2 --
    // term for term what the host's loop over the option list leaves, not V*(coeff_1 + coeff_2).
    std::vector<const DeviceBuffer<scalar>*> fvoSpEps;
    std::vector<const DeviceBuffer<scalar>*> fvoSpK;
    // FP-1: sweep the honoured smoothSolver in COLOUR order over `colouring` (turbulence_transport.cuh
    // SolveControls::gsColour); the driver announces the order per field.
    bool   gsColour = false;
    const DeviceCellColouring* colouring = nullptr;
    // SEPARATE fvSchemes entries, and the kernels have always taken them separately (the `bounded`
    // argument of the two assembly kernels, filled from boundedEps at the epsilon call and boundedK at
    // k's). The refusal that used to stand in front of this pair was guarding code that already worked.
    bool   boundedK   = false;
    bool   boundedEps = false;
    // EPSILON'S OWN div and grad entries. `fvc::grad(vf)` resolves `grad(<vf>)` by the FIELD's name and
    // `fvm::div(phi, vf)` its entry likewise, so `div(phi,k)` and `div(phi,epsilon)` are two schemes and
    // OpenFOAM assembles each; the same for the gradients the limiter and the corrected laplacian take.
    // NULL means "epsilon takes k's", which is what every caller got before these existed and what a
    // case with one `default` still means -- so no positional caller moves and nothing silently reads
    // the other field's entry. K's stay where they always were: `limitedLinear`/`limiterCoeff`/
    // `linearUpwind`/`luGradK` here and `co.gradKLeastSq`/`co.gradKLimitK` on the coefficients.
    const cpu::EqnDivScheme*  epsDiv  = nullptr;
    const cpu::EqnGradScheme* epsGrad = nullptr;
    bool   correctedLaplacian = false;   // BOTH halves: the implicit coefficient AND the explicit source
    bool   nonOrthCoeffs = false;   // nonOrthDeltaCoeffs without the correction -- inter_ueqn_cpp.cuh:181
    scalar snGradLimitCoeff   = 0.0;

    // --- relaxation. relax(1.0) is NOT the identity: fvMatrix::relax early-returns only on alpha <= 0,
    //     so at 1.0 it still applies the dominance clamp and moves the source. Hence a flag, not a
    //     sentinel value -- the same argument rhoUEqn.cuh makes. ---
    bool   relaxEquationEps = false;
    scalar relaxEps         = 1.0;
    bool   relaxEquationK   = false;
    scalar relaxK           = 1.0;

    // --- linear solve ---
    scalar tol     = 1e-12;
    scalar relTol  = 0.0;
    int    maxIter = 2000;
    int    minIter = 0;      // fvSolution solvers/<field>/minIter, OF's floor on the iteration count
    // fvSolution's `preconditioner DILU` on k and epsilon, which is what every compressible fixture in
    // the tree names and what the host reference has always run (pbicgstab.cuh is DILU-preconditioned).
    // Null keeps Jacobi.
    //
    // NOT A COST KNOB, and the k equation is where it shows. On sbMatched at iteration 2 the two arms'
    // assembled k systems agree to 1e-11 and both solutions satisfy their own system to
    // sum|Ax-b|/sum|b| ~ 1e-12, yet the solved k differed by 3.6e-06 per entry in the wall cells: the
    // device's Jacobi BiCGStab stalls about ten times short of the host's DILU on that ill-conditioned
    // system, and neither tolerance 1e-15 nor maxIter 40000 moves it. OpenFOAM converges along the DILU
    // path, so the arm that substitutes Jacobi lands somewhere else -- queue item 27.
    const DeviceDilu* precon = nullptr;
    // ...or, when the case names no preconditioner at all because its solver is not a P-solver, the
    // TRUNCATED NEUMANN SERIES in its place: deg-1 SpMVs, no factorisation, no ordering (device_pcg.cuh
    // carries the measurement that chose it over DILU and over a multicolour DILU). 1 is plain Jacobi.
    int polyDeg = 1;

    KEpsilonCoeffs co{};
    scalar         Prt = 1.0;            // EddyDiffusivity: alphat = rho*nut/Prt

    // --- the flux-conditional and turbulent inlets, refreshed where OpenFOAM refreshes them:
    //     epsilon_.boundaryFieldRef().updateCoeffs() fires on EVERY patch immediately before the
    //     equation, and it is the ONLY place per iteration where turbulentMixingLengthDissipationRateInlet
    //     recomputes its refValue from k's CURRENT patch values, and
    //     turbulentIntensityKineticEnergyInlet from U's. Freezing them at the case file's `value` is a
    //     silent no-turbulence inlet. A null mask means the case has no such patch; supplying one is the
    //     caller's job because the mask is a property of the case, not of the equation. ---
    // compressible::alphatWallFunction, per boundary face. OF ends every EddyDiffusivity::correctNut with
    // alphat_.correctBoundaryConditions(), and on such a patch that is operator==(rhow*tnutw/Prt_) with
    // the PATCH's own Prt_ (default 0.85) -- not the model's `Prt` above, whose default is 1.0. Two
    // different turbulent Prandtl numbers in one case, so the wall one is carried per face.
    // Null => no alphat boundary is written, which is what every caller got until now.
    const DeviceBuffer<label>*  alphatWallMask = nullptr;
    const DeviceBuffer<scalar>* alphatPrtFace  = nullptr;

    const DeviceBuffer<label>*  turbInletEpsMask = nullptr;
    const DeviceBuffer<scalar>* turbInletEpsLen  = nullptr;   // mixing length, per boundary face
    const DeviceBuffer<label>*  turbInletKMask   = nullptr;
    const DeviceBuffer<scalar>* turbInletKInt    = nullptr;   // turbulent intensity, per boundary face

    // --- fvOptions: a scalarFixedValueConstraint naming k or epsilon forces them on its cells through
    //     setValues, which is not the same as overwriting the field afterwards -- it also cuts the
    //     coupling out of the neighbours' equations. Resolved to a per-cell mask by the caller. ---
    const DeviceBuffer<label>*  fvoEpsMask = nullptr;
    const DeviceBuffer<scalar>* fvoEpsVal  = nullptr;
    const DeviceBuffer<label>*  fvoKMask   = nullptr;
    const DeviceBuffer<scalar>* fvoKVal    = nullptr;

    // div(phi,k) and div(phi,epsilon|omega) as `Gauss limitedLinear <k>`: ONE flag and ONE coefficient
    // for both, because the closures carry one -- entries that disagree are refused by the driver
    // rather than silently taking k's. `limiterCoeff` is the RAW k the case wrote; the weights compute
    // 2/max(k,SMALL) themselves. `limGradK` is the cellLimited coefficient of the case's grad(<field>),
    // which limits the LIMITER's own gradient (LimitedScheme.C:56-59) -- a different lookup from
    // KEpsilonCoeffs::gradKLimitK's use in the corrected laplacian.
    bool        limitedLinear = false;
    scalar      limiterCoeff  = 1.0;
    // `Gauss linearUpwind <name>` on the pair, and the cellLimited coefficient of the gradient it names
    // (turbulence_transport.cuh, TransportScheme::linearUpwind).
    bool        linearUpwind  = false;
    scalar      luGradK       = 0.0;

    // --- refusals ---
    bool        hasCoupledPatches      = false;
    // A PERIODIC PAIR, once the caller carries one. k's and epsilon's equations are
    // fvm::div - fvm::laplacian, so across a pair they need the interface off-diagonal in the matrix
    // AND in the solve -- see TransportScheme::cyc. `cycPhi` is the flux those equations convect with
    // on the pair's own faces. Both null = no pair, which is what hasCoupledPatches still refuses.
    DeviceCyclic*               cyc    = nullptr;
    const DeviceBuffer<scalar>* cycPhi = nullptr;
    // ...and the VOLUMETRIC flux on the pair, which is a different field from cycPhi in the
    // compressible lineage: divU is the dilatation and comes from phiByRho, divPhi is the equation's
    // own mass-flux divergence. In the incompressible lineage the two are one field and the caller
    // passes the same buffer twice, exactly as it does for phiByRhoInt/phiInt.
    const DeviceBuffer<scalar>* cycPhiByRho = nullptr;
    bool        hasUnportedFvOption    = false;
    bool        hasNonUpwindDivScheme  = false;
    bool        hasNonWallTurbWallFunc = false;
    std::string fvOptionUnsupported;
    std::string divSchemeUnsupported;
};

// Every intermediate kEpsilon::correct() forms, kept separate so a gate can name the FIRST divergent
// stage rather than reporting one number for the whole closure. Same argument as the other four modules'
// Stages structs: a wall defect and a relaxation defect are the same number once they are folded.
struct KEpsilonStages
{
    DeviceBuffer<scalar> gradU;        // 9*nC, OF column convention
    DeviceBuffer<scalar> gByNu;        // gradU && devTwoSymm(gradU)
    DeviceBuffer<scalar> divU;         // from the VOLUMETRIC flux
    DeviceBuffer<scalar> divPhi;       // from the MASS flux, for `bounded`
    DeviceBuffer<scalar> G;            // nut*gByNu, BEFORE the wall replacement
    DeviceBuffer<scalar> eps0, G0;     // epsilonWallFunction's near-wall values
    DeviceBuffer<label>  isWallCell;   // nw[c] != 0 -- the cells setValues will constrain
    DeviceBuffer<scalar> DepsilonEff;  // cells, WITHOUT the rho the compressible form multiplies in
    DeviceBuffer<scalar> DkEff;
    DeviceBuffer<scalar> gammaEpsFace, gammaKFace;   // the assembled face diffusivity, rho included
    DeviceBuffer<scalar> gammaEpsBnd,  gammaKBnd;

    scalar epsResidual = 0.0;
    scalar kResidual   = 0.0;
    label  wallCells   = 0;
    // the two solves whole, for a solver-log gate; the two residuals above are their initial ones
    DeviceSolverPerf epsPerf;
    DeviceSolverPerf kPerf;
};

// Stage 1: gradU, gByNu, divU, divPhi and G. Touches no matrix. G is left PRE-wall, which is the state
// OpenFOAM's own dump carries.
void production(
    KEpsilonStages&              st,
    const DeviceMesh&            dm,
    const DeviceVectorBoundary&  dbU,
    const DeviceBuffer<scalar>&  nut,
    const KEpsilonInput&         in);

// Stage 2: epsilonWallFunction. Fills eps0/G0/isWallCell and then applies OpenFOAM's overwrite --
// G[c] = G0[c] and epsilon[c] = eps0[c] on every wall-adjacent cell. Mutates G and epsilon in place,
// exactly where OpenFOAM mutates them.
void wallTreatment(
    KEpsilonStages&              st,
    DeviceBuffer<scalar>&        epsilon,
    const DeviceMesh&            dm,
    const DeviceWallData&        wall,
    const DeviceBuffer<scalar>&  k,
    const KEpsilonInput&         in);

// Stage 3: the epsilon system, up to and including relax -> constrain -> setValues. Solves nothing, so
// it can be compared against the reference's captured system without either side running a solver.
void assembleEpsEqn(
    PressureMatrix&              E,
    KEpsilonStages&              st,
    const DeviceMesh&            dm,
    DeviceBoundary&              dbEps,
    const DeviceBoundary&        dbK,      // turbulentMixingLengthDissipationRateInlet reads k's patch
    const DeviceBuffer<scalar>&  epsilon,
    const DeviceBuffer<scalar>&  k,
    const DeviceBuffer<scalar>&  nut,
    const KEpsilonInput&         in,
    // epsilon's PATCH VALUES as OpenFOAM's assembly reads them: the last evaluate's, with the
    // wall-function faces reassigned to the new wall cells (calculateTurbulenceFields' `epf ==
    // epsilon0`). correct() builds it; null evaluates dbEps live, the pre-H3.5 behaviour.
    const DeviceBuffer<scalar>*  epsBndValues = nullptr,
    // epsilon.oldTime() for fvm::ddt: the field at correct()'s entry. Null with in.rDeltaT > 0 throws.
    const DeviceBuffer<scalar>*  epsOld       = nullptr,
    // k's STORED patch values, what turbulentMixingLengthDissipationRateInlet reads (correct() captures them
    // before anything moves); null takes k's refValue, the same number only on a face that was an inflow
    const DeviceBuffer<scalar>*  kBndStored   = nullptr);

// Stage 4: the k system. No wall setValues and no boundaryManipulate -- see the header.
void assembleKEqn(
    PressureMatrix&              K,
    KEpsilonStages&              st,
    const DeviceMesh&            dm,
    DeviceBoundary&              dbK,
    const DeviceVectorBoundary&  dbU,      // turbulentIntensityKineticEnergyInlet reads U's patch
    const DeviceBuffer<scalar>&  k,
    const DeviceBuffer<scalar>&  epsilon,
    const DeviceBuffer<scalar>&  nut,
    const KEpsilonInput&         in,
    // k's STORED patch values for the gradients (the last evaluate, captured before this call refreshes
    // the turbulent inlet and the flux switch); null evaluates live, the same number only while no
    // patch's coefficients move between iterations.
    const DeviceBuffer<scalar>*  kBndValues = nullptr,
    const DeviceBuffer<scalar>*  kOld       = nullptr);   // k.oldTime() for fvm::ddt, as epsOld above

// Foam::bound(vsf, lowerBound): a cell that solved BELOW the floor takes the AREA-WEIGHTED average of
// its bounded neighbours, not a hard clamp (bound.C:38-56 via fvc::average = surfaceSum(magSf*ssf)/
// surfaceSum(magSf)). The legacy deviceBoundField delegates here.
// `fieldName` makes it emit OpenFOAM's `bounding <field>` line (bound.C:38-46) into boundStore, for the
// driver to print next to that field's own solve line. It is not optional here: this overload is the one
// the mirror closure calls, and every one of its call sites has the name.
// EddyDiffusivity::correctNut's boundary half -- shared with the kOmegaSST closure so the mask and the
// per-face Prt have ONE implementation. A wall-function face carries its own Prt_, an assignable
// `calculated` face the model's, and a fixedValue face is left alone.
void alphatBoundary(
    DeviceBuffer<scalar>&        alphatBnd,
    int                          nB,
    const DeviceBuffer<label>&   wallMask,
    const DeviceBuffer<scalar>&  rhoBnd,
    const DeviceBuffer<scalar>&  nutBnd,
    const DeviceBuffer<scalar>&  prtFace);

void boundField(
    DeviceBuffer<scalar>&        x,
    const DeviceMesh&            dm,
    const DeviceBoundary&        db,
    scalar                       floor,
    const char*                  fieldName);

// Stage 5: correctNut. nut = Cmu k^2/eps on cells; a turbulence-wall-function FACE takes
// nutkWallFunction; every other boundary face takes Cmu*k_b^2/eps_b -- NOT the owner cell's nut, which
// is what a `calculated` nut patch was getting wrong. Then alphat = rho*nut/Prt, unconditionally and
// whole-field, as EddyDiffusivity::correctNut has it.
void correctNut(
    DeviceBuffer<scalar>&        nut,
    DeviceBuffer<scalar>&        nutBnd,
    DeviceBuffer<scalar>*        alphat,
    DeviceBuffer<scalar>*        alphatBnd,      // null => the boundary is left alone (see alphatWallMask)
    const DeviceMesh&            dm,
    const DeviceBoundary&        dbK,
    const DeviceBoundary&        dbEps,
    const DeviceWallData&        wall,
    const DeviceBuffer<scalar>&  k,
    const DeviceBuffer<scalar>&  epsilon,
    const KEpsilonInput&         in,
    // U's boundary, for the U-based members of the nut wall-function family. Null (or a null
    // nutWfKindBnd) means every wall-function face takes nutk.
    const DeviceVectorBoundary*  dbU = nullptr);

// One kEpsilon::correct(): production -> wall -> epsilon eqn -> solve -> bound -> k eqn -> solve ->
// bound -> correctNut. Updates k, epsilon, nut and alphat in place.
//
// Throws (host-side) on every refusal in KEpsilonInput, matching the reference's contract.
void correct(
    DeviceBuffer<scalar>&        k,
    DeviceBuffer<scalar>&        epsilon,
    DeviceBuffer<scalar>&        nut,
    DeviceBuffer<scalar>&        nutBnd,
    DeviceBuffer<scalar>*        alphat,
    DeviceBuffer<scalar>*        alphatBnd,      // null => the boundary is left alone (see alphatWallMask)
    KEpsilonStages&              st,
    const DeviceMesh&            dm,
    const DeviceVectorBoundary&  dbU,
    DeviceBoundary&              dbK,
    DeviceBoundary&              dbEps,
    const DeviceWallData&        wall,
    const KEpsilonInput&         in);

} // namespace kEpsilonRAS
} // namespace gpu
} // namespace brae
