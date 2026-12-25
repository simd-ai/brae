#pragma once
// interFoam's turbulence ON THE DEVICE: gpu::kEpsilonRAS::correct, handed what inter_turbulence_cpp.cu
// hands the host reference.
//
// provenance:
//   openfoam:  src/phaseSystemModels/twoPhaseInter/incompressibleInterPhaseTransportModel/
//                  incompressibleInterPhaseTransportModel.C:46-110, :134-144
//              src/TurbulenceModels/turbulenceModels/RAS/kEpsilon/kEpsilon.C:214-296
//   host:      src/applications/solvers/interFoam/inter_turbulence_cpp.cuh -- the ORACLE. It says what
//              the two lineages are and why validate() runs in one of them only.
//   closure:   src/TurbulenceModels/turbulenceModels/RAS/kEpsilon/kEpsilon.cuh, already gated against
//              its own host reference under rhoSimpleFoam (tests/test_rho_kepsilon_cuda.cu)
//   tests:     tests/interfoam_ras_dambreak_vs_openfoam.sh -- against real OpenFOAM, and against the
//              SAME device loop with the host closure in this one's place
//
// THIS FILE OWNS NO ARITHMETIC. The closure is the one rhoSimpleFoam runs; what differs is what each
// of its inputs IS in interFoam, and every one of these was measured on the host first:
//
//   the equation's flux   rhoPhi under `density variable`, phi otherwise
//   divU's flux           phi, ALWAYS -- the closure's `phiByRho` slot, which here is not a quotient
//   the patches' flux     phi, ALWAYS (KEpsilonInput::bcPhiBnd). rhoPhi is the alpha step's flux, built
//                         from the phi the time step STARTED on; at step one that is zero on every
//                         atmosphere face while phi is not
//   rho                   the mixture's under `density variable`; ONES otherwise. The closure has no
//                         rho-free path, and multiplying by 1.0 changes no bit
//   rho's patch values    the device step's own blend, which carries alpha2's one-pass-older patch values
//   nu                    the mixture's, cells and patches, in both lineages
//   validate()            the host's, at buildInterFields: nut arrives here already validated or not
#include "cf_types.cuh"
#include "device_fvoptions.cuh"   // DeviceMangroves
#include "device_dilu.cuh"
#include "device_colour_gauss_seidel.cuh"   // DeviceCellColouring: the turbulence rule's sweep order
#include "device_crank_nicolson_ddt.cuh"
#include "device_boundary.cuh"
#include "nut_wall_function.cuh"   // NutWallLawCase, the nutURough/atmNut/atmNutU law per boundary face
#include "device_buffer.cuh"
#include "device_kepsilon.cuh"
#include "device_mesh.cuh"
#include "fv_geometry.cuh"
#include "fv_patch.cuh"
#include "geometric_field.cuh"
#include "inter_solve_record.cuh"
#include "inter_turbulence_cpp.cuh"
#include "kEpsilon.cuh"
#include "kOmegaSST.cuh"
#include "primitive_mesh.cuh"
#include <limits>
#include <vector>

namespace brae {

struct DeviceInterTurbulence
{
    // the state, which outlives every step
    DeviceBuffer<scalar> k;
    DeviceBuffer<scalar> epsilon;
    DeviceBuffer<scalar> nut;
    DeviceBuffer<scalar> nutBnd;

    DeviceBoundary dbK;
    DeviceBoundary dbEps;
    DeviceWallData wall;
    // per BOUNDARY face: does it carry a turbulence wall function, its near-wall distance, and the nut
    // wall function's own kind and coefficients
    DeviceBuffer<label> wfBndMask;
    DeviceBuffer<scalar> wallYBndFace;
    // the cells of omega's fixedInternalValue patches, held in the omega equation at their values (kOmegaSSTBase.C:592
    // boundaryManipulate); empty when omega has none
    DeviceBuffer<label> omegaFivMask;
    DeviceBuffer<label> nutWfKindBnd;
    DeviceBuffer<scalar> nutWfCmu25Bnd;
    DeviceBuffer<scalar> nutWfKappaBnd;
    DeviceBuffer<scalar> nutWfEBnd;
    DeviceBuffer<scalar> nutWfYplLamBnd;
    // nutkWallFunction / nutUWallFunction's blender and exponent per boundary face (-1 off such a patch), uploaded only when
    // a face runs a blender other than their default, stepwise
    bool hasNutBlend = false;
    DeviceBuffer<label> nutWfBlendBnd;
    DeviceBuffer<scalar> nutWfBlendNBnd;
    // nutkRoughWallFunction's per-face Ks, Cs and sqrt(sqrt(Cmu)) (zero off a rough patch), uploaded only when
    // a face is rough, and the gate's no-history control
    bool hasRoughWall = false;
    DeviceBuffer<scalar> nutWfKsBnd;
    DeviceBuffer<scalar> nutWfCsBnd;
    DeviceBuffer<scalar> nutWfRoughCmu25Bnd;
    bool nutkRoughNoHistory = false;
    // atmNutkWallFunction's per-face z0 and boundNut (KOmegaSSTInput::nutWfAtmZ0Bnd), filled when a wall carries it
    bool hasAtmWall = false;
    DeviceBuffer<scalar> nutWfAtmZ0Bnd;
    DeviceBuffer<label> nutWfAtmBoundNutBnd;
    // nutURoughWallFunction / atmNutWallFunction / atmNutUWallFunction: each boundary face's law (KOmegaSSTInput::nutWfLawBnd),
    // filled when a wall carries one
    bool hasLawWall = false;
    DeviceBuffer<NutWallLawCase> nutWfLawBnd;
    // the faces of the atmospheric wall functions whose z0 is a table of time: wall.wfAtmZ0's (atmEpsilon, atmOmega),
    // nutWfAtmZ0Bnd's (atmNutk) and nutWfLawBnd's (atmNut, atmNutU), rewritten at the step's time by
    // deviceCorrectInterTurbulence (deviceApplyAtmZ0)
    std::vector<AtmZ0Slot> atmWallZ0Slots;
    std::vector<AtmZ0Slot> atmNutkZ0Slots;
    std::vector<AtmZ0Slot> nutLawZ0Slots;
    // nutTabulatedWallFunction: the one u+ table its walls read (KOmegaSSTInput::nutTable), filled when a wall carries it
    bool hasTabulatedWall = false;
    UPlusTableCase nutTable;
    DeviceBuffer<scalar> nutTableData;
    std::string nutTableName;
    // copiedFixedValue on k (KOmegaSSTInput::copiedKMask): 1 on its faces in boundary-face order, filled when a k patch
    // is one; its source is nut's patch values, nutBnd
    bool hasCopiedK = false;
    DeviceBuffer<label> copiedKMask;
    // kLowReWallFunction on k (KOmegaSSTInput::kLowReMask): its faces, each face's coefficients and the near-wall y, in
    // boundary-face order, filled when a k patch is one (fillInterKLowRe); y refreshed when the mesh moves
    bool hasKLowRe = false;
    DeviceBuffer<label> kLowReMask;
    DeviceBuffer<KLowReWallCase> kLowReCo;
    DeviceBuffer<scalar> kLowReY;
    // wall-face order -> boundary-face index, the order buildDeviceWallData decided
    DeviceBuffer<label> wallFaceOfBnd;
    int nWallFaces = 0;

    // rho = 1 for the uniform lineage, cells and boundary faces
    // the LES filter width, one per cell, computed once on the host by LESdelta::compute and uploaded
    // here: kEqn's nut and its destruction term both read it. Empty on a RAS case.
    DeviceBuffer<scalar> lesDelta;

    DeviceBuffer<scalar> onesCell;
    DeviceBuffer<scalar> onesBnd;
    // the mesh's DILU level schedule, built only when kFinal/epsilonFinal name `PBiCG` with `DILU`
    // (waves/mangroveInteraction): the closure then runs OpenFOAM's PBiCG (device_pbicg.cuh) and not
    // the smoothSolver sweep every other turbulent tutorial names
    DeviceDilu dilu;
    // the mesh's cell colouring, built when an entry is a Gauss-Seidel smoothSolver the turbulence rule
    // takes (device_inter_turbulence.cu, turbulenceColourOrder)
    DeviceCellColouring colouring;
    // kCoeff and epsilonCoeff of multiphaseMangrovesTurbulenceModel at this step's U, per cell
    // one per active multiphaseMangrovesTurbulenceModel, in the option list's order
    std::vector<DeviceBuffer<scalar>> mangroveK;
    std::vector<DeviceBuffer<scalar>> mangroveEps;
    // CrankNicolson's state (the host closure's InterTurbulenceCrankNicolson): the two ddt0 fields and
    // the old-old level of each field, rotated once per time index as storeOldTimes does
    DeviceCnDdt0 cnDdt0K;
    DeviceCnDdt0 cnDdt0Eps;
    // ...and what OpenFOAM WRITES of that state beside the cells (kEpsilon alone, under CrankNicolson): the
    // two fields' patch values at the old and the old-old level, over the device's boundary faces, the
    // operands of ddt0's patch half, and whether a cold start's old level is still to be created inside
    // the first call (InterTurbulenceCrankNicolson has the same set on the host)
    DeviceBuffer<scalar> kOldBnd, epsOldBnd, cnKOOBnd, cnEpsOOBnd;
    DeviceCnDdt0PatchOperands cnPatchK, cnPatchEps;
    bool cnOldLevelPending = false;
    // psi.oldTime() FOR THE CLOSURE, per TIME INDEX -- the device twin of InterTurbulence::kOldStep. These
    // were cnKEntry/cnEpsEntry, filled only under CrankNicolson; every ddt scheme reads the old-TIME level
    // and only the old-OLD level (cnKOO/cnEpsOO) is CN's, so they are advanced unconditionally now.
    DeviceBuffer<scalar> kOldStep;
    DeviceBuffer<scalar> epsOldStep;
    DeviceBuffer<scalar> cnKOO;
    DeviceBuffer<scalar> cnEpsOO;
    label oldStepTimeIndex = -1;
    // the patches hold their constructors' coefficients until the closure's first correct; a rebuild after it
    // (a topology change) seeds no construction state, and F1 reads the stored values' snGrad from then on
    bool constructionCoeffs = true;
    bool corrected = false;

    // kOmegaSST's own, when the case names it: the CELL wall distance F1 and F2 read (wallDist::New's y,
    // not the wall functions' near-wall face distance), the faces where F1 is 1 by construction, and
    // which nut faces the closure's field assignment fills. The second field lives in InterTurbulence::
    // omega there, not ::epsilon, and `epsilon` below carries it.
    DeviceBuffer<scalar> yCell;
    DeviceBuffer<label>  f1OneMask;
    DeviceBuffer<label>  nutCalcMask;

    // nut's OWN boundary, for the flux-conditional patches the closure's field assignment does not decide:
    // correctBoundaryConditions evaluates an inletOutlet nut against the flux (valueFraction = neg(phi)),
    // inflow faces taking the inletValue and outflow faces the cell nut just written. `nutIoFaces` is how
    // many such faces the case has; zero leaves nut's boundary exactly as the closure left it.
    DeviceBoundary dbNut;
    int nutIoFaces = 0;
    // ...and which faces correctBoundaryConditions evaluates at all: every patch that is not a wall, not
    // `empty` and not `calculated` (kOmegaSST_cpp.cu:946-984)
    DeviceBuffer<label> nutEvalMask;
    int nutEvalFaces = 0;

    // The TURBULENT INLETS, which OpenFOAM recomputes at every updateCoeffs from U's current patch
    // values: turbulentIntensityKineticEnergyInlet (k = 1.5*(I*|U|)^2) and the mixing-length pair
    // (epsilon = Cmu^0.75*k^1.5/L, omega = sqrt(k)/(Cmu^0.25*L)). The mask CARRIES the kind, as
    // rhoCreateFields.cu:478-495 builds it: 1 = epsilon, 2 = omega.
    DeviceBuffer<label>  turbInletKMask, turbInletEpsMask;
    DeviceBuffer<scalar> turbInletKInt,  turbInletEpsLen;
    bool hasTurbulentInlet = false;

    // per-step scratch
    DeviceBuffer<scalar> nuWall;
    DeviceBuffer<scalar> nutBndIn;
    DeviceBuffer<scalar> nutWallIn;
    gpu::kEpsilonRAS::KEpsilonStages stages;
};

// Uploads the host turbulence block -- its fields AS THEY STAND, so validate() has or has not run --
// and builds the wall data. Refuses what the device closure refuses: a wall function on a patch that
// is not a `wall`.
DeviceInterTurbulence buildDeviceInterTurbulence(
    const cpu::interFoam::InterTurbulence& t,
    const GeometricField<vector>& U,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches,
    bool constructionState = true);

// THE MESH HAS MOVED: every distance the closure holds was measured on the mesh as it stood before,
// and each one is a MeshObject OpenFOAM recomputes on a move. Call it after fvMesh::movePoints and
// after the host block's own moveInterTurbulence, which is what refills t.yCell:
//   wallDist::New(mesh).y()   -- per cell, F1 and F2 (wallDist is an UpdateableMeshObject,
//                                wallDist.C:193-221)
//   nearWallDist              -- per boundary face, every turbulence wall function's y
//                                (nearWallDist::correct, called from fvMesh::movePoints)
//   DeviceWallData            -- the wall faces' y, deltaCoeffs and wall velocity
// The topology is fixed by a move, so every array keeps its length and its face order; this asserts
// that rather than trusting it.
//   the k, epsilon|omega and nut boundary descriptors' patch geometry (deltaCoeffs, |Sf|), from the device mesh `dm`
//                                after its own refresh (deviceRefreshBoundaryGeometry)
void refreshDeviceInterTurbulenceGeometry(
    DeviceInterTurbulence& d,
    const cpu::interFoam::InterTurbulence& t,
    const GeometricField<vector>& U,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches,
    const DeviceMesh& dm);

struct DeviceInterTurbulenceStepInput
{
    // LOCALEULER: the per-cell rDeltaT, which kOmegaSST's two fvm::ddts take (KOmegaSSTInput::
    // rDeltaTCells); the other closures refuse it. Null == 1/deltaT.
    const DeviceBuffer<scalar>* rDeltaT = nullptr;
    const DeviceBuffer<scalar>* Ux = nullptr;
    const DeviceBuffer<scalar>* Uy = nullptr;
    const DeviceBuffer<scalar>* Uz = nullptr;
    const DeviceBuffer<scalar>* phiInt = nullptr;
    const DeviceBuffer<scalar>* phiBnd = nullptr;
    const DeviceBuffer<scalar>* rhoPhiInt = nullptr;
    const DeviceBuffer<scalar>* rhoPhiBnd = nullptr;
    const DeviceBuffer<scalar>* rho = nullptr;
    const DeviceBuffer<scalar>* rhoBnd = nullptr;
    // A PERIODIC PAIR, and the two fluxes on its own faces: the VOLUMETRIC one (phiByRho, which
    // divU takes) and the EQUATION's (which the transport matrix and divPhi take). They are one
    // field in the uniform lineage and two in the variable-density one, exactly as phiInt and
    // phiByRhoInt are. Null = a mesh with no pair.
    DeviceCyclic*               cyc          = nullptr;
    const DeviceBuffer<scalar>* cycPhi       = nullptr;   // volumetric, on the pair
    const DeviceBuffer<scalar>* cycRhoPhi    = nullptr;   // mass, on the pair
    // rho.oldTime(): the density the time step STARTED on
    const DeviceBuffer<scalar>* rhoOld = nullptr;
    const DeviceBuffer<scalar>* nu = nullptr;
    const DeviceBuffer<scalar>* nuBnd = nullptr;
    scalar deltaT = 0;
    // the step's time, at which a table-of-time z0 is evaluated (atmNutkWallFunctionFvPatchScalarField.C:71-72); NaN until
    // the caller sets it, which a case carrying such a z0 refuses
    scalar time = std::numeric_limits<scalar>::quiet_NaN();
    // A MOVING MESH, which the closures' ddt and divU both need: the volumes the cells had BEFORE this
    // step's move (the Euler source takes V0 while the diagonal keeps V) and the mesh flux (divU is
    // the divergence of the ABSOLUTE flux, phi + meshPhi). Null on a mesh that does not move. The HOST
    // closure has carried the pair since it was ported (InterTurbulenceStepInput::V0/meshPhi, gated on
    // waves/waveMakerPiston `pistonSST`); the device arm refused a moving RAS closure until it did too.
    const DeviceBuffer<scalar>* V0 = nullptr;
    // ...and mesh().V00(), for CrankNicolson's moving branch (kEpsilon alone carries it)
    const DeviceBuffer<scalar>* V00 = nullptr;
    const DeviceBuffer<scalar>* meshPhiInt = nullptr;
    const DeviceBuffer<scalar>* meshPhiBnd = nullptr;
    // ...and on the pair's faces, for the same divergence (kEpsilon alone carries it)
    const DeviceBuffer<scalar>* meshPhiIf = nullptr;
    // every solve of the run, in order, for the solver-log gate
    std::vector<cpu::interFoam::LinearSolveRecord>* epsilonLog = nullptr;
    std::vector<cpu::interFoam::LinearSolveRecord>* kLog = nullptr;
    // CrankNicolson: the scheme's clock and rho.oldTime().oldTime() (read in the `density variable`
    // lineage; null in the other, where the ones vector stands in). Null runs the closure's ddt as Euler.
    const cpu::fv::CrankNicolsonClock* cn = nullptr;
    const DeviceBuffer<scalar>* rhoOO = nullptr;
    // fvOptions(k) and fvOptions(epsilon): multiphaseMangrovesTurbulenceModel's -Sp(Cx*Cd*a*N*|U|, .),
    // with U the closure's own -- OpenFOAM looks `U` up when the equation is built. Under kEpsilon
    // only; the case reader refuses the option under any other closure. Null = no such option.
    const DeviceMangroves* mangroves = nullptr;
    // THE STEP'S INDEX and WHETHER THIS IS THE FINAL OUTER CORRECTOR, unset sentinels that the entry
    // refuses -- the closure keys its old-time snapshot on the first and picks <field>Final by the second.
    label timeIndex = -1;
    int   finalIter = -1;
};

// turbulence->correct(), interFoam.C:171.
void deviceCorrectInterTurbulence(
    DeviceInterTurbulence& d,
    const cpu::interFoam::InterTurbulence& t,
    const DeviceInterTurbulenceStepInput& in,
    const DeviceMesh& dm,
    const DeviceVectorBoundary& dbU);

// The device's answer back into the host block: k, epsilon and nut on cells, their patches
// re-evaluated, and nut's patch values as the closure left them.
void downloadDeviceInterTurbulence(
    const DeviceInterTurbulence& d,
    cpu::interFoam::InterTurbulence& t,
    const std::vector<FvPatch>& patches);

} // namespace brae
