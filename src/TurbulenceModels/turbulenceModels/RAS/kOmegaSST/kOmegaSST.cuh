#pragma once
// kOmegaSST on the device, in the OF-MIRROR lineage.
//
// provenance:
//   openfoam: src/TurbulenceModels/turbulenceModels/Base/kOmegaSST/kOmegaSSTBase.C
//   brae:     src/TurbulenceModels/turbulenceModels/RAS/kOmegaSST/kOmegaSST.cu
//   host twin: kOmegaSST_cpp.cu -- this file is its device projection and must agree with it, not with
//              the legacy device SST
//   tests:    tests/rho_sst_device_vs_openfoam.sh
//
// WHY THIS EXISTS WHEN src/cuda/device_komega_sst.cu ALREADY HAS AN SST. That one is the LEGACY
// lineage's whole-closure entry point (deviceKOmegaSSTCorrect). Its PHYSICS kernels are shared and this
// file calls them -- F1, F2, CDkOmega, the two reactions, the production limiters, nut -- but its
// MACHINERY is the legacy one, and the mirror differs from it in exactly the places the mirror kEpsilon
// closure was written to fix:
//
//   * Foam::bound is an area-weighted neighbour average for a cell that solved NEGATIVE, not a clamp
//     (bound.C:38-56). The legacy deviceBoundField now delegates to the mirror's boundField.
//   * nut on a `calculated` patch is Cmu-style field assignment from the patch's OWN k and omega, not
//     the owner cell's value.
//   * the nut wall-function FAMILY dispatches per face on the patch's own type; the legacy path carries
//     a single nutWall integer for the whole case.
//   * `Gauss limitedLinear` and its limiter gradient, which the mirror resolves and refuses per field.
//
// Wiring the legacy closure into the rho mirror would give its CUDA arm a different answer from its own
// HOST arm on all four. Measured on validation/rhoSST at 20 iterations, the two lineages sit the same
// distance from OpenFOAM (legacy k 3.54e-04, mirror host 4.13e-04) but 6.44e-04 from EACH OTHER -- so
// the legacy SST is not wrong, it is a different code, and an arm must agree with its own reference.
#include "turbulence_transport.cuh"   // turbulence::SolveControls
#include "cf_types.cuh"
#include "device_buffer.cuh"
#include "device_mesh.cuh"
#include "device_boundary.cuh"
#include "device_kepsilon.cuh"      // DeviceWallData, deviceGradU, deviceGByNuFromGradU
#include "device_komega_sst.cuh"    // the shared SST physics kernels
#include "device_dilu.cuh"
#include "device_colour_gauss_seidel.cuh"   // DeviceCellColouring (FP-1)
#include "device_crank_nicolson_ddt.cuh"   // DeviceCnDdt0, deviceCnFvmDdt
#include "nut_wall_function.cuh"         // KLowReWallCase, kLowReWallValue
#include "device_cyclic.cuh"               // DeviceCyclic, the periodic pair
#include "komega_sst_coeffs.cuh"
#include "pEqn.cuh"
#include <string>

namespace brae {
// One equation's fvSchemes div and grad entries (cpu/limitedSchemes_cpp.cuh). Forward-declared: this
// header holds only POINTERS, and the .cu that dereferences them includes the definition.
namespace cpu { struct EqnDivScheme; struct EqnGradScheme; }
namespace gpu {
namespace kOmegaSSTRAS {

// The same shape as KEpsilonInput, field for field where the two models share a meaning, so the driver
// fills one or the other from the same host parse and the two arms cannot disagree about the case.
struct KOmegaSSTInput
{
    const DeviceBuffer<scalar>* phiInt      = nullptr;   // MASS flux, kg/s -- convection and `bounded`
    const DeviceBuffer<scalar>* phiBnd      = nullptr;
    // The VOLUMETRIC flux, for divU ONLY. OpenFOAM's (2/3)divU terms take fvc::div(phi) where phi is the
    // volumetric flux; feeding the mass-flux divergence makes that term wrong by a factor of rho, and
    // the two coincide only at constant density.
    const DeviceBuffer<scalar>* phiByRhoInt = nullptr;
    const DeviceBuffer<scalar>* phiByRhoBnd = nullptr;

    const DeviceBuffer<scalar>* rhoCell    = nullptr;    // null => the incompressible 1
    const DeviceBuffer<scalar>* rhoBndFace = nullptr;
    // fvm::ddt(alpha, rho, k|omega) (kOmegaSSTBase.C:572,602; EulerDdtScheme.C:365-398): rDeltaT*rho*V
    // on the diagonal, rDeltaT*rho.oldTime()*psi.oldTime()*V in the source; 0 under steadyState (an
    // empty matrix there). psi.oldTime() is the field at correct()'s entry, before the wall override;
    // rhoOldCell is rho.oldTime() as the caller resolves it (RhoStepInput::firstIteration), null ->
    // rhoCell, the host closure's rhoOldAt. Same contract as KEpsilonInput's.
    scalar                      rDeltaT    = 0.0;
    // LOCALEULER (interFoam): the per-cell rDeltaT setRDeltaT.H formed, which both fvm::ddts take in
    // rDeltaT's place (localEulerDdtScheme.C; the host's Compressible::rDeltaTCells). Null == the scalar.
    // Refused beside CrankNicolson or a moving mesh, as the host refuses it.
    const DeviceBuffer<scalar>* rDeltaTCells = nullptr;
    const DeviceBuffer<scalar>* rhoOldCell = nullptr;
    // A MOVING MESH. `V0` is the volume the cells had BEFORE this step's move, which OpenFOAM's Euler
    // ddt takes in the SOURCE while the diagonal keeps V (EulerDdtScheme::fvmDdt under
    // mesh().moving()); `meshPhiInt`/`meshPhiBnd` are the mesh flux, which makes the divU the closure's
    // SuSp terms read the ABSOLUTE flux -- fvc::div(fvc::absolute(phi, U)) = div(phi + mesh.phi()),
    // kOmegaSSTBase.C's divU. Null on a mesh that does not move, where both collapse to the static
    // forms. The host reference carries the same pair as Compressible::V0 / ::meshPhi.
    const DeviceBuffer<scalar>* V0         = nullptr;
    const DeviceBuffer<scalar>* meshPhiInt = nullptr;
    const DeviceBuffer<scalar>* meshPhiBnd = nullptr;
    const DeviceBuffer<scalar>* nuCell     = nullptr;    // mu(T)/rho per cell.       REQUIRED here
    const DeviceBuffer<scalar>* nuBndFace  = nullptr;    // mu_b/rho_b per bnd face.  REQUIRED here
    const DeviceBuffer<scalar>* nuWallFace = nullptr;    // the same, in WALL-face order
    const DeviceBuffer<scalar>* nutBndFace = nullptr;
    // The STORED wall nut in WALL-face order -- the nut boundary as it ENTERED correct().
    // omegaWallFunctionFvPatchScalarField::calculate reads nutw from the nut patch field
    // (omegaWallFunctionFvPatchScalarField.C:199-200) and pairs it with the CURRENT nu_w at :335-340.
    // Recomputing a nutkWallFunction there instead injects d(nutw) = (dnutw/dnu)*dnu_w every
    // iteration: measured k 1.98e-06 vs OpenFOAM at iteration 1 on rhoSST with every other field
    // at 1e-13, confined to the 160 wall cells, sign-flipped between the hot and cold walls
    // (predicted ratio -9.47, measured -8.8). Null keeps the recomputation.
    const DeviceBuffer<scalar>* nutWallFace = nullptr;

    // The wall-function face set and each face's own coefficients, exactly as the kEpsilon closure
    // carries them -- omegaWallFunction reads the NUT patch's coefficients for its G0 the same way.
    const DeviceBuffer<label>*  wfBndMask    = nullptr;
    const DeviceBuffer<scalar>* wallYBndFace = nullptr;
    // the cells of omega's fixedInternalValue patches, held in the omega equation at their values (kOmegaSSTBase.C:592
    // boundaryManipulate; fixedInternalValueCells). Null: none.
    const DeviceBuffer<label>*  omegaManipMask = nullptr;
    // Per boundary face: 1 where F1 is 1 by construction (a wall or empty patch). See rhoCreateFields.cuh.
    const DeviceBuffer<label>*  f1OneMask    = nullptr;
    // F1's patch half takes an inletOutlet or outletInlet face's snGrad from its coefficients, vf (refValue - cell)
    // deltaCoeffs (mixedFvPatchField.C:255-262), not from its stored value; vf the constructor's while ioFresh is set
    bool                        f1SnGradFromCoeffs = false;
    // ...but k's from its stored value where ioFresh was re-seeded mid-run: that value is the mapped one
    bool                        f1KSnGradStored = false;

    // --- the flux-conditional and turbulent inlets, refreshed where OpenFOAM refreshes them ---
    // omega_.boundaryFieldRef().updateCoeffs() (kOmegaSSTBase.C:541) fires BEFORE the gradients, so
    // turbulentMixingLengthFrequencyInlet recomputes omega's refValue from k's CURRENT patch values
    // there; k's own turbulentIntensityKineticEnergyInlet refreshes later, inside the k equation's
    // fvMatrix constructor (:600), from U's patch values. Both are inletOutlet underneath, so the flux
    // switch has to resolve after the refValue moves. Left out, an inlet stays at the case file's
    // placeholder `value`: measured on rhoTI, k's inlet sat at 0.1 where OpenFOAM computes 9.63 and the
    // field was 7.5e-02 off at iteration 1. A null mask means the case has no such patch.
    // omegaLen is the mixing length per boundary face; kInt the turbulent intensity.
    const DeviceBuffer<label>*  turbInletOmegaMask = nullptr;
    const DeviceBuffer<scalar>* turbInletOmegaLen  = nullptr;
    const DeviceBuffer<label>*  turbInletKMask     = nullptr;
    const DeviceBuffer<scalar>* turbInletKInt      = nullptr;
    // copiedFixedValue on k (copiedFixedValueFvPatchScalarField.C:95-108): k's value on the masked boundary faces copied
    // from the source field's patch values, nut's here, in the k equation's fvMatrix constructor (kOmegaSSTBase.C:600)
    // -- after CDkOmega and F1 took k's boundary from the previous update. Both null where no k patch is one.
    const DeviceBuffer<label>*  copiedKMask   = nullptr;
    const DeviceBuffer<scalar>* copiedKSource = nullptr;
    // kLowReWallFunction on k (kLowReWallFunctionFvPatchScalarField.C:138-197), set in the same constructor from k's cells,
    // the face's y and nu at the face (nuBndFace): 1 on its faces, each face's coefficients and y, in boundary-face order.
    // All null where no k patch is one.
    const DeviceBuffer<label>*          kLowReMask = nullptr;
    const DeviceBuffer<KLowReWallCase>* kLowReCo   = nullptr;
    const DeviceBuffer<scalar>*         kLowReY    = nullptr;
    const DeviceBuffer<scalar>* nutWfCmu25Bnd  = nullptr;
    const DeviceBuffer<scalar>* nutWfKappaBnd  = nullptr;
    const DeviceBuffer<scalar>* nutWfEBnd      = nullptr;
    const DeviceBuffer<scalar>* nutWfYplLamBnd = nullptr;
    const DeviceBuffer<label>*  nutWfKindBnd   = nullptr;
    // nutkWallFunction / nutUWallFunction's blender and binomial exponent per boundary face (wallFunctionBlenders, WallBlend
    // codes; -1 off such a patch); null when every face runs the default, stepwise
    const DeviceBuffer<label>*  nutWfBlendBnd  = nullptr;
    const DeviceBuffer<scalar>* nutWfBlendNBnd = nullptr;
    // nutkRoughWallFunction's per-face Ks, Cs and sqrt(sqrt(Cmu)), in boundary-face order; null when no face is
    // rough. Its limiter's history is nutBndFace (the wall nut as correctNut is entered), required with them.
    // `nutkRoughNoHistory` is the gate's control (BRAE_CONTROL_NUTKROUGH_NOHISTORY): the limiter against nu_w.
    const DeviceBuffer<scalar>* nutWfKsBnd         = nullptr;
    const DeviceBuffer<scalar>* nutWfCsBnd         = nullptr;
    const DeviceBuffer<scalar>* nutWfRoughCmu25Bnd = nullptr;
    bool                        nutkRoughNoHistory = false;
    // atmNutkWallFunction's per-face z0 and boundNut (1 or 0), one per boundary face, zero off an atmNutk patch;
    // null when no face is one. wallNutDispatchKernel runs atmNutkWallValue on a face whose kind is AtmNutk.
    const DeviceBuffer<scalar>* nutWfAtmZ0Bnd       = nullptr;
    const DeviceBuffer<label>*  nutWfAtmBoundNutBnd = nullptr;
    // nutURoughWallFunction / atmNutWallFunction / atmNutUWallFunction: each boundary face's law (nutWallLawCaseOf), one
    // per boundary face, any entry on a face of another kind; null when no face is one. wallNutDispatchKernel runs
    // nutWallLawValue on a face whose kind is NutURough, AtmNut or AtmNutU, with U's face normals for atmNutU's
    // tangential velocity.
    const DeviceBuffer<NutWallLawCase>* nutWfLawBnd = nullptr;
    // nutTabulatedWallFunction: the one u+ table every face of kind Tabulated reads (its shape and its values on the
    // device); null when no face is one. wallNutDispatchKernel runs nutTabulatedValue there, magGradU from U's
    // deltaCoeffs and the wall's fixed value, and stops by name where interpolateLog10 stops OpenFOAM.
    const UPlusTableCase*       nutTable     = nullptr;
    const DeviceBuffer<scalar>* nutTableData = nullptr;
    std::string                 nutTableName;
    // Which boundary faces nut's own patch FILLS (a `calculated` nut), so correctNut writes those and
    // leaves a pinned fixedValue alone.
    const DeviceBuffer<label>*  nutCalcMask    = nullptr;
    // alphat's boundary: WHICH faces EddyDiffusivity::correctNut writes, and each one's Prt. A
    // compressible::alphatWallFunction face carries its OWN Prt_ (its .C:125), an assignable
    // `calculated` face takes the model's, and a fixedValue face is left alone -- so this is a mask and
    // a per-face factor, not one scalar. Writing rho_b*nut_b/Prt over the whole boundary instead drifts
    // the energy equation every iteration.
    const DeviceBuffer<label>*  alphatWallMask = nullptr;
    const DeviceBuffer<scalar>* alphatPrtFace  = nullptr;

    const DeviceBuffer<scalar>* Ux = nullptr;
    const DeviceBuffer<scalar>* Uy = nullptr;
    const DeviceBuffer<scalar>* Uz = nullptr;
    const DeviceBuffer<scalar>* yCell = nullptr;         // wall distance per CELL, for F1/F2

    // --- schemes and solver, per field, from the case ---
    // SEPARATE fvSchemes entries, and the kernels have taken them separately all along (:782 reads
    // boundedOmega, :897 boundedK). The refusal that stood in front of this pair was guarding code
    // that already worked, on a reason that expired when the HOST split landed.
    bool   boundedK     = false;
    bool   boundedOmega = false;
    // OMEGA'S OWN div and grad entries; null means "omega takes k's", which is what a case with one
    // `default` means and what every caller got before these existed. `fvc::grad(vf)` resolves
    // `grad(<vf>)` by the FIELD's name, and CDkOmega reads grad(k) AND grad(omega) in ONE expression
    // (kOmegaSSTBase.C:548), so the two must be resolved separately rather than by one flag per call.
    const cpu::EqnDivScheme*  omegaDiv  = nullptr;
    const cpu::EqnGradScheme* omegaGrad = nullptr;
    bool   limitedLinear = false;      // ONE flag for the pair, as the host closure carries
    scalar limiterCoeff  = 1.0;        // RAW k; the transport helper converts to 2/max(k,SMALL)
    bool   linearUpwind  = false;      // `Gauss linearUpwind <name>` on the pair (TransportScheme)
    scalar luGradK       = 0.0;        // ...the cellLimited coefficient of the gradient it NAMES
    bool   correctedLaplacian = false;
    bool   nonOrthCoeffs = false;   // nonOrthDeltaCoeffs without the correction -- inter_ueqn_cpp.cuh:181
    scalar snGradLimitCoeff   = 0.0;
    // grad(U)'s cellLimited coefficient lives in `co` and NOWHERE ELSE. It used to be here as well --
    // one fvSchemes entry in two fields of one struct -- and interFoam's site filled the coeffs half
    // only, so the production strain ran on an UNLIMITED gradient while the host limited it (nut
    // 4.1315e-01 on validation/interFoamCyclic `sstLimU`). The refusal that caught the two
    // disagreeing is gone with the second field: there is nothing left to disagree.
    bool   relaxEquationOmega = false;
    scalar relaxOmega         = 1.0;
    bool   relaxEquationK     = false;
    scalar relaxK             = 1.0;
    scalar tol     = 1e-12;
    scalar relTol  = 0.0;
    int    maxIter = 2000;
    int    minIter = 0;
    const DeviceDilu* precon = nullptr;
    int    polyDeg = 1;
    bool   gsK = false, gsOmega = false, gsSymmetric = true;
    int    nSweepsKE = 1;
    // ...or `solver PBiCG; preconditioner DILU;` for BOTH equations (device_pbicg.cuh): NOT
    // PBiCGStab, and it needs `precon` above to carry the mesh's DILU schedule. The kEpsilon twin has
    // carried this since waves/mangroveInteraction (KEpsilonInput::pbicgKE); this branch set gsK and
    // gsOmega UNCONDITIONALLY, so a case naming PBiCG ran symGaussSeidel sweeps under PBiCG's
    // tolerance and said nothing -- the same silent substitution, in the twin that was not looked at.
    bool   pbicgKE = false;
    // psi.oldTime(): the PREVIOUS STEP's field, which the caller supplies once `turbOnFinalIterOnly no`
    // makes the closure run on every outer corrector. Null keeps the field at entry -- identical while the
    // closure runs once per step (GeometricField.C:904-917; the host twins carry the same note).
    const DeviceBuffer<scalar>* kOldIn = nullptr;
    const DeviceBuffer<scalar>* omegaOldIn = nullptr;
    // THE SECOND EQUATION'S OWN SOLVER SETTING. `fvMatrix::solve()` looks the solver dictionary up by
    // FIELD name (fvMatrix.C:1536-1542), so `omegaFinal` may name different tolerances, sweep counts or a
    // different solver from `kFinal` and OpenFOAM honours each (kEpsilon.C:268 / kOmegaSSTBase.C:593 solve
    // the second equation, :288 / :618 solve k). This closure took k's for both and the driver refused a
    // mismatch. Null keeps that: the caller has ONE setting and says so. The host twin is
    // kOmegaSST_cpp.cu's EqnSolveSetting.
    const turbulence::SolveControls* omegaSolve = nullptr;
    // FP-1: sweep the honoured smoothSolver in COLOUR order over `colouring` (SolveControls::gsColour).
    bool   gsColour = false;
    const DeviceCellColouring* colouring = nullptr;

    // fvOptions constraints, resolved to per-cell masks by the caller.
    const DeviceBuffer<label>*  fvoOmegaMask = nullptr;
    const DeviceBuffer<scalar>* fvoOmegaVal  = nullptr;
    const DeviceBuffer<label>*  fvoKMask     = nullptr;
    const DeviceBuffer<scalar>* fvoKVal      = nullptr;

    KOmegaSSTCoeffs co;
    scalar Prt = 1.0;

    // fvm::ddt(alpha, rho, psi) under CRANKNICOLSON, as KEpsilonInput carries it: the scheme's clock,
    // the two equations' OWN ddt0 fields kept by the caller across the run, and the old-old level of
    // each field (and of rho in the variable-density lineage). Null runs the Euler branch, which is
    // what `rDeltaT` drives. kOmegaSSTBase.C takes fvm::ddt through ddtSchemes at :572 and :602, so
    // a case naming CrankNicolson gets it on both equations or on neither.
    const cpu::fv::CrankNicolsonClock* cn = nullptr;
    DeviceCnDdt0*               cnDdt0Omega = nullptr;
    DeviceCnDdt0*               cnDdt0K     = nullptr;
    const DeviceBuffer<scalar>* rhoOOCell   = nullptr;
    const DeviceBuffer<scalar>* omegaOO     = nullptr;
    const DeviceBuffer<scalar>* kOO         = nullptr;

    // A PERIODIC PAIR, exactly as KEpsilonInput carries it: the pair's own off-diagonal for the
    // transport matrix AND for the solve (TransportScheme::cyc, solveScalarEqn's last argument),
    // the flux those equations convect with on those faces, and -- in the variable-density lineage --
    // the VOLUMETRIC flux there, which is what divU takes and is a different field from cycPhi.
    // Null is a mesh with no pair; `hasCoupledPatches` below then refuses one that has.
    DeviceCyclic*               cyc         = nullptr;
    const DeviceBuffer<scalar>* cycPhi      = nullptr;
    const DeviceBuffer<scalar>* cycPhiByRho = nullptr;

    // --- refusals, the same set the kEpsilon closure carries ---
    bool        hasCoupledPatches      = false;
    bool        hasUnportedFvOption    = false;
    bool        hasNonUpwindDivScheme  = false;
    bool        hasNonWallTurbWallFunc = false;
    std::string fvOptionUnsupported;
    std::string divSchemeUnsupported;
};

// Residuals, in solve order, so a gate can name the first divergent equation.
struct KOmegaSSTResiduals
{
    scalar omega = 0.0;
    scalar k     = 0.0;
    // ...and each solve's full record -- initial and final residual and iteration count -- which is what
    // a gate compares with OpenFOAM's "Solving for omega" lines (interFoam's device arm reads these)
    DeviceSolverPerf omegaPerf;
    DeviceSolverPerf kPerf;
};

// One kOmegaSSTBase::correct(): production -> omega wall function -> CDkOmega/F1/F2 -> omega eqn ->
// solve -> bound -> k eqn -> solve -> bound -> correctNut(S2). Updates k, omega, nut and alphat.
void correct(
    DeviceBuffer<scalar>&       k,
    DeviceBuffer<scalar>&       omega,
    DeviceBuffer<scalar>&       nut,
    DeviceBuffer<scalar>&       nutBnd,
    DeviceBuffer<scalar>*       alphat,
    DeviceBuffer<scalar>*       alphatBnd,
    KOmegaSSTResiduals&         res,
    const DeviceMesh&           dm,
    const DeviceVectorBoundary& dbU,
    DeviceBoundary&             dbK,
    DeviceBoundary&             dbOmega,
    const DeviceWallData&       wall,
    const KOmegaSSTInput&       in);

// kOmegaSSTBase::correctNut(S2) and EddyDiffusivity::correctNut (alphat = rho*nut/Prt): correct()'s last stage, the
// member OpenFOAM's validate() calls with S2 = 2*magSqr(symm(fvc::grad(U))). gradU is that fvc::grad(U).
void correctNut(
    const DeviceBuffer<scalar>& k,
    const DeviceBuffer<scalar>& omega,
    DeviceBuffer<scalar>&       nut,
    DeviceBuffer<scalar>&       nutBnd,
    DeviceBuffer<scalar>*       alphat,
    DeviceBuffer<scalar>*       alphatBnd,
    const DeviceBuffer<scalar>& S2,
    const DeviceBuffer<scalar>& gradU,
    const DeviceMesh&           dm,
    const DeviceVectorBoundary& dbU,
    const DeviceBoundary&       dbK,
    const DeviceBoundary&       dbOmega,
    const KOmegaSSTInput&       in);

} // namespace kOmegaSSTRAS
} // namespace gpu
} // namespace brae
