#pragma once
// rhoCentralFoam's case: the controls OpenFOAM reads (controlDict, fvSchemes' fluxScheme and reconstruct entries,
// fvSolution, thermophysicalProperties, turbulenceProperties), the mesh, and every start-up refusal.
//
// What runs (everything else is refused here, by name, before a field is read): single GPU, static mesh,
// hePsiThermo + pureMixture + const + hConst + perfectGas + sensibleInternalEnergy, laminar with every mu = 0
// (inviscid), Euler with a fixed deltaT or adjustTimeStep (setDeltaT.H on the central Courant number), any purgeWrite
// (milestone D), fluxScheme Kurganov or Tadmor (readFluxScheme.H), reconstruct(rho|T) vanLeer, vanAlbada, Minmod, MUSCL,
// SuperBee, limitedLinear k or upwind and reconstruct(U) their V forms or upwind (milestone F), Gauss linear gradients; on U, p and T the patch fields zeroGradient, fixedValue, slip, inletOutlet on the
// flux `phi` (milestone D), and the constraint types empty, symmetryPlane, symmetry and wedge (milestone C) on their
// own mesh patch types.
#include "cf_types.cuh"
#include "primitive_mesh.cuh"
#include "fv_geometry.cuh"
#include "fv_patch.cuh"
#include "interface/cyclic_interface.cuh"   // CyclicInterface: Case::pairs
#include "solution_directions.cuh"
#include "dynamic_motion_solver_fv_mesh_cpp.cuh"
#include <memory>
#include "rhoCentralThermo.cuh"
#include "rhoCentralPatchUpdate.cuh"
#include "run_clock.cuh"
#include "function1.cuh"
#include "time_controls.cuh"
#include "foam_dict.cuh"
#include "fv_patch_field.cuh"   // VectorFunction1, rotatingTotalPressure's omega
#include "function1.cuh"        // uniformTotalPressure's p0
#include "thermal_patch_fields.cuh"   // the thermal conditions on T (Case::thermal)
#include "coded_bc_specs.cuh"     // CodedBCSpec: a codedFixedValue or codedMixed as its field file holds it
#include "expr_bc_specs.cuh"      // ExprBCSpec, ExprPatchPlan: an exprFixedValue or exprMixed and what its update evaluates

#include <optional>

#include <string>
#include <vector>

namespace brae {
namespace rhoCentral {

// interpolationSchemes `linear` for a reconstruct(...) entry -- and `default linear` with no reconstruct entries, which
// is what 19 of the 19 density-based fvSchemes of the other v2412 solvers write. directionInterpolate.H then builds the
// plain linear scheme, whose weights are the mesh's (linear.H) whatever the direction: both the `pos` and the `neg`
// state are the linear interpolate. A limiter of exactly 1 in limitedSurfaceInterpolationScheme::weights gives those
// weights to the bit (1*w + 0*pos0 = w), so the flux paths take it as one more limiter selector, rhoCentral's own,
// beside device_mesh.cuh's (kVanLeerTwoByk and its kin, all in [-5, 0)).
constexpr scalar kLinearReconTwoByk = -50.0;

// fvSolution's controls of one implicit solve (milestone G): smoothSolver with the GaussSeidel or symGaussSeidel
// smoother, read with lduMatrix::solver's and smoothSolver's defaults (lduMatrixSolver.C readControls: maxIter 1000,
// minIter 0, tolerance 1e-6, relTol 0; smoothSolver.C: nSweeps 1)
struct SmoothSolveControls
{
    scalar tolerance = 1e-6, relTol = 0;
    int    maxIter = 1000, minIter = 0, nSweeps = 1;
    bool   symmetric = false;    // symGaussSeidel
    std::string smoother = "GaussSeidel";
};

struct Case
{
    std::string caseDir;
    std::string startName;    // the start time directory, as Time resolves it
    scalar      startTime = 0;
    int         writePrecision = 6;
    int         purgeWrite = 0;         // controlDict purgeWrite (TimeIO.C:322-333; negative read as 0, warned)
    TimeControls timeControls;          // adjustTimeStep, maxCo, maxDeltaT (createTimeControls.H)
    std::optional<RunClock> clock;      // the clock at the start: deltaT, write cadence, endTime (Time::setControls)

    PrimitiveMesh        m;
    FvGeometry           g;
    std::vector<FvPatch> patches;
    SolutionDirections   sd;
    GasCoeffs            gas;
    bool                 tadmor = false;   // fluxScheme Tadmor (readFluxScheme.H); Kurganov otherwise
    // local time stepping (milestone I): createRDeltaT.H's LTS = fv::localEulerDdt::enabled(mesh), ddtSchemes default
    // localEuler. setRDeltaT.H: rDeltaT = max(1/maxDeltaT, surfaceSum(amaxSf)/((2*maxCo)*V)), then fvc::smooth with
    // controlDict's rDeltaTSmoothingCoeff (default 0.02); Time advances by the controlDict deltaT, never set
    bool                 lts = false;
    // compressible RAS (milestone J): turbulenceProperties simulationType RAS; the model is read with the fields
    // (createFields: compressibleRAS::readCase)
    bool                 ras = false;
    scalar               rDeltaTSmoothingCoeff = 0.02;
    // interpolationSchemes reconstruct(rho), reconstruct(T) (rPsi, e, c) and reconstruct(U) (rhoU): the limiter of each,
    // as device_limiter.cuh's limiterOfR selects it (device_mesh.cuh's sentinels; limitedLinear's 2/max(k,SMALL) > 0),
    // and the statement as the case wrote it (milestone F)
    scalar               limRho = -1.0, limT = -1.0, limU = -1.0;   // kVanLeerTwoByk
    std::string          reconRho = "vanLeer", reconT = "vanLeer", reconU = "vanLeerV";

    // flat boundary addressing: every face of a patch that is not coupled, in patch order, empty faces included and
    // flagged -- the layout brae's DeviceMesh and DeviceBoundary use (isCoupledInterfaceType), so flat index k is mesh
    // face nInternalFaces + k only on a mesh without a coupled patch. A coupled pair's faces are carried by the CUDA
    // arm's DeviceCyclic instead (rhoCentralStep.cu): OpenFOAM's directed interpolate takes the cell across the pair
    // there (limitedSurfaceInterpolationScheme.C:156-170, LimitedScheme.C:89-120), not a patch value.
    label nC = 0, nIF = 0, nB = 0;
    std::vector<label> bCell;      // owner cell of boundary face k
    std::vector<int>   bPatch;     // patch of boundary face k
    std::vector<char>  bEmpty;     // 1 on an empty patch's face
    // per mesh patch: 1 on a coupled patch (a translational cyclic, run with its alias's own name in meshType, or a
    // translational cyclicAMI or cyclicPeriodicAMI), which holds no flat boundary face; and whether the mesh has one
    std::vector<char>  pCoupled;
    bool coupled = false;
    bool coupledPatch(std::size_t pi) const { return pi < pCoupled.size() && pCoupled[pi] != 0; }
    // every coupled side, in the shared pair's form (cyclic_interface.cuh): a cyclic's one neighbour cell a face, an
    // AMI side's stencil (buildAMIInterfaces, ami_interface.cuh) with its weights, delta and delta coefficients
    // (cyclicAMIFvPatch.C). The CUDA arm's DeviceCyclic and the writer's AMI values are both built from it
    std::vector<CyclicInterface> pairs;
    // a fixedJump or uniformJump on T across a cyclic pair: heBoundaryTypes gives e an energyJump there
    // (basicThermo.C:222-224), whose jump is he(p_b, T_b + jump) - he(p_b, T_b) on the owner side at every update
    // (energyJumpFvPatchScalarField.C:95-130). The owner (cyclicPolyPatch::owner, the lower patch index) holds T's jump:
    // fixedJump's `jump` (fixedJumpFvPatchField.C:67-100), or uniformJump's jumpTable at the update's time
    // (uniformJumpFvPatchField.C:111-125); the other side's is its negative (jumpCyclicFvPatchField.C:104-108)
    // ...and fixedJumpAMI and uniformJumpAMI on T across a cyclicAMI: e's jump an energyJumpAMI (basicThermo.C:226-229),
    // the owner's from its own faces' T_b and p_b (energyJumpAMIFvPatchScalarField.C:95-128), the other side's the
    // owner's AMI-interpolated onto it (fixedJumpAMIFvPatchField.C:115-131), negated in its patchNeighbourField
    // (jumpCyclicAMIFvPatchField.C:126-132) -- T's jump likewise
    struct TJump
    {
        std::size_t patch = 0;          // the owner side
        std::size_t nbrPatch = 0;
        bool uniform = false;
        std::vector<scalar> jump;       // fixedJump(AMI): one value per face
        Function1 table;                // uniformJump(AMI)
        bool ami = false;
        // a jump cyclicAMI's other side, face by face: its stencil over the owner's faces (offsets, owner face, weight)
        std::vector<label> nbrOff, nbrFace;
        std::vector<scalar> nbrW;
        // fan or porousBafflePressure (fixedJumps both, so e's patch is an energyJump, basicThermo.C:222-225): T's jump
        // formed again from the pair's mass flux at every update (fanFvPatchFields.C:45-161,
        // porousBafflePressureFvPatchField.C:130-197), zero from construction; each law the factory's own, taken from
        // T's placeholder patch field when the arm is built (FanCurve, JumpCyclicSpec)
        bool fan = false;
        bool porous = false;
    };
    std::vector<TJump> tJumps;
    // fan on p across a cyclic (fanFvPatchField<scalar>, a fixedJump): its jump on p's patch values only, which the pair's
    // p.correctBoundaryConditions() forms at rhoCentralFoam.C:287 from the flux (fanFvPatchFields.C:45-161) and
    // swirlFanVelocity reads. p never enters the fluxes (:284-288), so it acts through the swirl and p's written patch.
    // The owner's patch and its neighbour; each side's file `value`, p_b until the first :287 (the fan's dictionary
    // constructor reads it, fanFvPatchField.C:123-126). Its curve is p's placeholder's (FanCurve), taken by the arm
    struct PairFan
    {
        label patch = -1;
        label nbrPatch = -1;
        std::vector<scalar> valueOwn;
        std::vector<scalar> valueNbr;
    };
    std::vector<PairFan> pairFans;
    // swirlFanVelocity on U across a cyclic (swirlFanVelocityFvPatchField.C:37-119): the owner's patch and its neighbour.
    // Its spec is U's placeholder's (SwirlFanSpec), taken by the arm; deltaP reads p's patch values on the same pair, a
    // fan's (PairFan)
    struct SwirlFan
    {
        label patch = -1;
        label nbrPatch = -1;
    };
    std::vector<SwirlFan> swirls;

    // the transform patches (milestone C), face by face; see rhoCentralPatchUpdate.cuh for what each one changes
    std::vector<char>   bRhoConstraint;   // 1: the mesh patch is symmetryPlane, symmetry or wedge
    std::vector<char>   bTseedOwn;        // 1: T's patch field is a transform (its energy BC is the same transform)
    std::vector<int>    bUTransform;      // transformNone, transformMirror (symmetry kinds, slip) or transformRotate
    std::vector<tensor> bUR;              // I - 2.0*sqr(nHat) for a mirror, the wedge's faceT for a rotation

    // inletOutlet (milestone D): which fields carry one anywhere (each such field's patches are switched on this
    // step's phi before they are evaluated), and the faces where any of U, p, T does (the inflow diagnostic)
    bool ioU = false, ioP = false, ioT = false;
    std::vector<char>   bInletOutlet;
    // 1 on a U face whose inletOutlet switch starts ON: atmBoundaryLayerInletVelocity's constructor sets valueFraction 1
    // (atmBoundaryLayerInletVelocityFvPatchVectorField.C:55-79), where plain inletOutlet's sets 0
    std::vector<char>   bIoStartsOn;
    // a U patch draws a synthetic-turbulence inlet (turbulentDFSEMInlet, turbulentDigitalFilterInlet, turbulentInlet)
    bool turbulentInletU = false;

    // the viscous correctors (milestone G): createFieldRefs.H's inviscid = !(max(mu) > 0). When viscous, the U and e
    // solves' controls; gas.mu and gas.rPr carry the transport, gasAlphaEff(gas) the e equation's diffusivity
    bool                viscous = false;
    SmoothSolveControls solveU, solveE;

    // the nozzle boundaries (milestone H), as flat boundary-face lists with their per-face references: totalPressure
    // (the psi form) and waveTransmissive on p, totalTemperature on T. The CUDA arm runs them; the host reference
    // refuses them.
    std::vector<label>  tpFaces, wtFaces, ttFaces;
    std::vector<scalar> tpP0, tpGamma, wtFieldInf, wtLInf, wtGamma, ttT0, ttGamma;
    // wtFaces carry the whole advective family on p (isAdvectiveFamily): each face's speed form, 0 waveTransmissive,
    // 1 advective, 2 acousticWaveTransmissive, and the last's constant advectiveSpeed
    std::vector<label>  wtKind;
    std::vector<scalar> wtSpeed;
    bool nozzleBoundaries() const { return !tpFaces.empty() || !wtFaces.empty() || !ttFaces.empty(); }
    // uniformFixedValue on T with a `table` uniformValue: the patch's run of boundary faces and its table, evaluated at
    // runTime's value where T's patches update (uniformFixedValueFvPatchField.C:171-182); the CUDA arm only
    struct TTable
    {
        label offset = 0;
        label n = 0;
        Function1 fn;
    };
    std::vector<TTable> tTables;
    // fixedMean on T: the patch's run of boundary faces and its constant mean (fixedMeanFvPatchField.C:99-127), made by
    // the CUDA arm at each Tw.evaluate(); the host reference refuses it
    // outletInlet: fixedMeanOutletInlet, the same update into refValue, its faces switched by pos0(phi) (cs.ioT)
    struct FixedMeanT
    {
        label offset = 0;
        label n = 0;
        scalar mean = 0;
        bool outletInlet = false;
    };
    std::vector<FixedMeanT> fmT;
    // uniformTotalPressure and rotatingTotalPressure on p, among tpFaces (`first` indexes them): p0(t) re-sampled at every
    // update (uniformTotalPressureFvPatchScalarField.C:151), and the rotation velocity om ^ (Cf - axisHat*(axisHat & Cf))
    // added to U_b (rotatingTotalPressureFvPatchScalarField.C:101-122), om = omega(t), on the face centres the mesh starts
    // with (a moving mesh is refused)
    struct TpTimed
    {
        label first = 0, count = 0;
        Function1 p0;
    };
    struct TpRotating
    {
        label first = 0;
        std::vector<vector> Cf;
        VectorFunction1 omega;
    };
    // fanPressure on p, among tpFaces (`first` indexes them): totalPressure on p0 - dir*fanCurve(max(Q, 0)), Q =
    // dir*gSum(phi_b/rho_b) on the patch at every update (fanPressureFvPatchScalarField.C:148-220); dir +1 for `out`, -1
    // for `in`; the curve's points as the shared reader takes them (fan_pressure.cuh, collectFanPressure), a table linear
    // between them and clamped outside (Function1's default outOfBounds, TableBase.C)
    struct TpFan
    {
        label first = 0, count = 0, bndStart = 0;
        scalar dir = 1;
        Function1 curve;
        // nonDimensional: the rate and the rise scaled by rpm and dm (FanNonDimensional, fanPressureFvPatchScalarField.C:
        // 184-212), unit VTP
        bool nonDimensional = false;
        FanNonDimensional nd;
    };
    std::vector<TpTimed>    tpTimed;
    std::vector<TpRotating> tpRotating;
    std::vector<TpFan>      tpFans;
    // uniformDensityHydrostaticPressure on p: its faces and the formula's values (rhoCentralControls.cu), set by the CUDA
    // arm at every p.correctBoundaryConditions() from the first on
    std::vector<label>  uhFaces;
    std::vector<scalar> uhValue;
    // syringePressure and plenumPressure on p: each patch's run of boundary faces and the state its updateCoeffs advances
    // at :287's p.correctBoundaryConditions() on the step's mass flux (syringePressureFvPatchScalarField.C:187-228,
    // plenumPressureFvPatchScalarField.C:179-301), set by the CUDA arm
    struct PfState
    {
        std::string name;
        label first = 0, count = 0;
        bool syringe = false;
        SyringeState sy;
        PlenumState pl;
    };
    std::vector<PfState> pfState;
    // outletMachNumberPressure on p and supersonicFreestream on U (mach_number_patch_fields.cuh): each patch's run of
    // boundary faces and its entries, with the areas and the unit normals the updates read. The CUDA arm sets the first at
    // :287's p.correctBoundaryConditions() and the second at :232's U.correctBoundaryConditions(); the host reference
    // refuses them
    struct OmpPatch
    {
        std::string name;
        label first = 0, count = 0;
        OutletMachNumberPressureCoeffs c;
        std::vector<scalar> magSf;
    };
    std::vector<OmpPatch> ompP;
    struct SsfPatch
    {
        std::string name;
        label first = 0, count = 0;
        SupersonicFreestreamCoeffs c;
        std::vector<vector> nf;
        std::vector<label> faceCells;
    };
    std::vector<SsfPatch> ssfU;

    // the rarefied-gas walls of rhoCentralFoam/BCs (milestone I, biconic25-55Run35), flat boundary-face lists:
    // maxwellSlipU on U (a partialSlip whose refValue and valueFraction it sets from mu, rho, psi, T, grad(T) and
    // tauMC), smoluchowskiJumpT on T (a mixed one: valueFraction from mu, rho, psi, Pr; refValue Twall). CUDA arm.
    std::vector<label>  msFaces, sjFaces;
    std::vector<scalar> msAcc, msVf0, sjAcc, sjTwall, sjGamma;
    std::vector<vector> msUwall, msRef0;
    std::vector<int>    msCreep, msCurv;
    scalar              sjPr = 0;
    bool slipWalls() const { return !msFaces.empty() || !sjFaces.empty(); }

    // mesh motion (milestone K): constant/dynamicMeshDict's dynamicMotionSolverFvMesh (brae's shared
    // DynamicMotionSolverFvMesh, attached to m, g and patches by the driver once the Case is in place; null: a static
    // mesh); U's movingWallVelocity faces (flat boundary indices: their fixedValue set from the motion), whether U has
    // pressureInletOutletVelocity faces (the shared directionMixed update), and which totalPressure faces take the
    // rho form (psi none: p0 - 0.5*rho_b*neg(phi)*|U_b|^2) rather than milestone H's psi form
    std::shared_ptr<DynamicMotionSolverFvMesh> motion;
    std::vector<label> mwFaces;
    bool piovU = false;
    std::vector<char> tpRho;
    // ...and which of them name `U rhoU`: their dynamic head reads rhoCentralFoam's registered rhoU (rhoCentralFoam.C
    // createFields, rho*U) in place of U (totalPressureFvPatchScalarField.C:233 lookupPatchField(UName()))
    std::vector<char> tpRhoU;
    // permeableAlphaPressureInletOutletVelocity on U, the `alpha none` form alone (rhoCentralControls.cu): its flat
    // boundary faces, whose mixed refValue (phi/(rho_b*magSf))*n and valueFraction neg(phi) both arms set at :232's
    // U.correctBoundaryConditions() (pressurePermeableAlphaInletOutletVelocityFvPatchVectorField.C:135-158)
    std::vector<label> permFaces;

    // the shared factory's T conditions beyond fixedValue and zeroGradient (rhoCentralControls.cu, isAcceptedSharedType):
    // a fixedGradient T is gradientEnergy on e with the gradient Cpv*snGrad(Tw) (gradientEnergyFvPatchScalarField.C:
    // 95-119), a plain mixed T is mixedEnergy (mixedEnergyFvPatchScalarField.C:103-131). The CUDA arm runs them (e_b and
    // the e corrector's patch coefficients); the host reference refuses them.
    bool Tgradient = false, Tmixed = false;
    // the thermal conditions on T (thermal_patch_fields.cuh): wallHeatTransfer, externalWallHeatFluxTemperature,
    // lumpedMassWallTemperature and totalFlowRateAdvectiveDiffusive (mixed, in Tmixed), inletOutletTotalTemperature (an
    // inletOutlet, in ioT), each with its first face in the flat boundary arrays; and the coupled ones of unit TBAF
    // (mixed, in Tmixed), each with its pair resolved (thermal_coupling.cuh). The CUDA arm recomputes them where
    // OpenFOAM's updateCoeffs runs; the host reference refuses them
    std::vector<ThermalPatch> thermal;
    // flowRateInletVelocity on U, the volumetric form: the CUDA arm sets its value at the first U.correctBC (:232)
    bool frU = false;
    // freestreamVelocity on U, freestreamPressure on p: their valueFraction from the patch velocity at each update
    bool fsU = false, fsP = false;
    // codedFixedValue and codedMixed on U and p, exprFixedValue and exprMixed on p: each patch's run of boundary faces
    // and what its updates run, set by the CUDA arm at OpenFOAM's update points (rhoCentralStep.cu, DeviceArm); the host
    // reference refuses them
    struct CodedPatch
    {
        CodedBCSpec spec;
        bool onU = false;
        label first = 0;
        label count = 0;
    };
    std::vector<CodedPatch> codedPatches;
    struct ExprPatch
    {
        ExprBCSpec spec;
        ExprPatchPlan plan;
        label first = 0;
        label count = 0;
    };
    std::vector<ExprPatch> exprPatches;
    // U patches whose updateCoeffs the CUDA arm makes at :232 from phi, rho_b or U's cells, or whose slip descriptor it
    // refreshes before each evaluate (rhoCentralControls.cu, isFluxDrivenU; rhoCentralStep.cu, updateFluxDrivenU), or
    // which sample another patch or a time table (the mapped family, rhoCentralMappedBCs.cuh), as "<patch> (<type>)":
    // the host reference refuses them by name
    std::vector<std::string> deviceOnlyU;
    // ...and the T patches it updates from another patch (outletMappedUniformInletHeatAddition)
    std::vector<std::string> deviceOnlyT;
    // T's type on each patch as its dictionary names it, before the build turns some into the fixed value they hold
    std::vector<std::string> Ttype;

    // the dictionaries every reader of the case asks its questions of, kept for the unread-entry audit (dict_audit.cuh):
    // one object per file, so an entry one reader takes is not reported as unread by another's copy
    std::shared_ptr<FoamDict> fvSolution, turbulenceProperties, thermophysicalProperties;
};

// Reads and checks the case; refuses everything outside this stage's scope by name, before any field is read.
Case readRhoCentralCase(const std::string& caseDir);

// THE UNREAD-ENTRY AUDIT (dict_audit.cuh's auditDict, `brae NOTICE [unread]` lines): every entry of fvSolution,
// turbulenceProperties and thermophysicalProperties that no reader asked the case's own object for, and fvSchemes'
// top-level blocks and entries that no reader of the solver takes. Called once the fields and the RAS model are
// built, so every reader has asked its questions. It reports and does not refuse. BRAE_DICT_AUDIT=0 silences it.
void auditRhoCentralDictionaries(const Case& cs);

} // namespace rhoCentral
} // namespace brae
