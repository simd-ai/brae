#pragma once
// brae's interFoam as a RUNNABLE SOLVER -- the time loop with every component wired to it.
//
// provenance:
//   openfoam: applications/solvers/multiphase/interFoam/interFoam.C:90-176
//   brae:     the stage ORDER is inter_solve_cpp.cuh's runTimeStep, which this fills in; the case-to-
//             fields translation is inter_case_cpp.cuh's buildInterFields, which the gate also calls.
//   tests:    every interFoam gate runs this driver -- tests/interfoam_dambreak_vs_openfoam.sh is the
//             plainest, tests/interfoam_moving_vs_openfoam.sh the widest (24 profiles), and
//             tests/interfoam_refusals.sh holds what it must NOT run.
//
// WHY THE DRIVER OWNS NO NUMERICS. Every stage below is one call into a component that has its own
// gate: alphaEqnStep, momentumPredictor, pressureCorrector, alphaCourantNo, setDeltaTVoF. What this
// file adds is the STATE -- which fields are carried between steps and which are rebuilt -- and that
// is the part interFoam.C itself is mostly about.
//
// THE OLD-TIME SET IS THE CONTENT OF THIS FILE. Four fields are carried from one step to the next and
// each is read by something different:
//
//   alpha1.oldTime()  the sub-cycle's starting value, and RESTORED after it so the PIMPLE outer loop's
//                     second pass starts from the same place (inter_solve_cpp.cuh, note d)
//   U.oldTime()       fvm::ddt(rho, U)'s source, and ddtCorr's interpolated flux
//   rho.oldTime()     fvm::ddt's SOURCE while the diagonal takes the new rho -- they differ by the
//                     density ratio in every cell the interface crossed (inter_ueqn_cpp.cuh, note 1)
//   phi.oldTime()     ddtCorr's stored flux, the half that has no cell-centred representation
//
// Losing any one of them leaves a solver that runs and is wrong in a way no single equation's gate
// would catch, because each is correct in isolation.
#include "cyclic_acmi_cpp.cuh"
#include "cyclic_ami_cpp.cuh"
#include "cf_types.cuh"
#include "inter_case_cpp.cuh"
#include "inter_correct_phi_cpp.cuh"   // CorrectPhiControls, which interMeshUpdate takes
#include "inter_peqn_cpp.cuh"
#include "device_inter_step.cuh"
#include "inter_writer_cpp.cuh"
#include "rigid_body_mesh_motion_cpp.cuh"   // BodyLoad, whose device sums interMeshUpdate passes on
#include <string>

namespace brae {
namespace cpu {
namespace interFoam {

struct RunReport
{
    label  steps        = 0;
    scalar time         = 0;
    scalar deltaT       = 0;
    scalar CoNum        = 0;
    scalar alphaCoNum   = 0;
    scalar alphaMin     = 0;
    scalar alphaMax     = 0;
    scalar maxU         = 0;
    scalar worstDivPhi  = 0;
    scalar alphaMass    = 0;      // sum(alpha*V), which a closed domain must conserve
    // every p_rgh solve of the run, in order: nCorrectors x (nNonOrthogonalCorrectors + 1) per step
    std::vector<PressureSolveRecord> pSolves;
    // ...and every alpha pre-solve: one per sub-cycle per step, and none on a case without MULESCorr
    std::vector<LinearSolveRecord> alphaSolves;
    // ...and the momentum predictor's, per component -- Ux, Uy, Uz -- when the case runs one. A
    // component the mesh does not solve (the empty direction of a 2-D case) stays empty.
    std::vector<LinearSolveRecord> uSolves[3];
    // ...and the closure's two, one each per time step, on a RAS case: epsilon first, as kEpsilon.C
    // solves them
    std::vector<LinearSolveRecord> epsilonSolves;
    // kOmegaSST's first solve in place of epsilon's
    std::vector<LinearSolveRecord> omegaSolves;
    std::vector<LinearSolveRecord> kSolves;
    // ...and, under localEuler, setRDeltaT.H's three Info lines per step, in order, and the field each
    // step ran with -- the rDeltaT OpenFOAM writes at that step's time
    std::vector<SetRDeltaTReport> ltsLog;
    std::vector<std::vector<scalar>> rDeltaTPerStep;
    // fvSolution's cached grad(U): the momentum assemblies that took it (the device loop counts; the gate's
    // witness that a cached run consumed the cache at all)
    long gradUCacheConsumed = 0;
    // ...and, where p_rgh names GAMG, what OpenFOAM prints under its own debug switches: the
    // hierarchy (cells, faces and lduAddressing::band()'s profile per level, the mesh first) and the
    // coarsest-level solve of every V-cycle of every GAMG solve, in order
    struct GamgLevel
    {
        label nCells = 0;
        label nFaces = 0;
        scalar profile = 0;
    };
    std::vector<GamgLevel> gamgLevels;
    std::vector<LinearSolveRecord> gamgCoarsestSolves;
    // ...and every pcorr solve: initCorrectPhi's at the start, then CorrectPhi's after each mesh
    // update under `correctPhi`, one per non-orthogonal pass
    std::vector<LinearSolveRecord> pcorrSolves;
    // WHICH closure produced them. The device loop can run either (BRAE_INTER_HOST_CLOSURE), and a
    // gate comparing the two has to know each arm took the path it is named for.
    bool turbulenceOnDevice = false;
};

// THE MESH A MOVING CASE IS ALLOWED TO MOVE. runInterFoam takes its mesh by const reference, as every
// gate hands it in, and a case whose mesh moves needs the SAME objects mutable -- the points, the
// geometry built from them, and the patches' copies of it, which every patch field references. The
// caller passes them here as well; the driver checks they are the objects it was given and refuses a
// moving case without them, rather than moving a copy the fields cannot see.
struct MutableMesh
{
    PrimitiveMesh* m = nullptr;
    FvGeometry* g = nullptr;
    std::vector<FvPatch>* patches = nullptr;
    // the cyclicACMI pairs cpu::cyclicACMI::setup coupled, rescaled at every step when a `scale` moves
    // their open area with time (the geometry above is what they rescale)
    cpu::cyclicACMI::Interfaces* acmi = nullptr;
    // the cyclicAMI pairs cpu::cyclicAMIFvPatch::setup coupled, whose AMI is recomputed and whose
    // patches are coupled again after every mesh move
    cpu::cyclicAMIFvPatch::Interfaces* ami = nullptr;
};

// fvMesh::init (fvMesh.C:329-363): a start time that holds meshPhi makes the mesh MOVING before its first update.
// initCorrectPhi's CorrectPhi then sees mesh.changing() and runs correctUphiBCs (correctUphiBCs.C:40-62): every
// value-fixing U patch is evaluated, a movingWallVelocity on a wall that has not moved (oldPoints() is the points,
// polyMesh.C:1135-1153) and on a mesh flux that is ZERO at the start, measured (see the definition), so the wall's
// velocity goes to ~0. The body's load at the first corrector reads that U. `meshPhi` is set to the start's flux, zero,
// for the start-up CorrectPhi. Returns false, with `meshPhi` untouched, when the start holds no meshPhi; a start that
// holds one on a mesh with no motion is refused by name.
bool startMeshPhi(
    InterFields& f,
    const DynamicMotionSolverFvMesh* dyn,
    const std::string& startDir,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches,
    SurfaceScalarField& meshPhi);

// interFoam.C:112-149 -- the mesh update at the top of an outer corrector, in OpenFOAM's order:
// mesh.update(), then, if the mesh changed, gh and ghf off the moved centres, the MRF, and under
// `correctPhi` the absolute flux from the face velocity, CorrectPhi, fvc::makeRelative(phi, U) and
// mixture.correct(). Shared so the device loop moves the mesh through the same code the host does
// rather than a second copy of it; it returns without doing anything when `dyn` is null or this is a
// later outer corrector of a case that does not set moveMeshOuterCorrectors.
void interMeshUpdate(
    DynamicMotionSolverFvMesh*             dyn,
    InterFields&                           f,
    const PrimitiveMesh&                   m,
    const FvGeometry&                      g,
    const std::vector<FvPatch>&            patches,
    const MutableMesh*                     mutableMesh,
    cpu::cyclicAMIFvPatch::Interfaces*     amiPairs,
    GamgAgglomerationCache&                gamgCache,
    const CorrectPhiControls&              cpc,
    RunReport&                             rep,
    // the clock of the step being taken: the host advances rep.time before this stage, the device
    // keeps it and carries the new instant separately, so it is passed rather than read off `rep`
    scalar                                 time,
    label                                  timeIndex,
    label                                  outerOfStep,
    label                                  nOuterCorrectors,
    // the CrankNicolson clock, when that is the run's ddt scheme: fvc::meshPhi is the scheme's, and
    // the off-centred mesh flux is rebuilt here at every move. Null under Euler.
    const fv::CrankNicolsonClock*          cn = nullptr,
    // correctPhi.H:11's continuityErrs: fvc::div of the ABSOLUTE flux CorrectPhi leaves, taken before
    // makeRelative. Filled only when the mesh update ran CorrectPhi; the caller adds it to the written
    // cumulativeContErr. Null when nothing writes it.
    std::vector<scalar>*                   correctPhiDivOut = nullptr,
    // the closure's wall-distance wave run elsewhere (PatchWaveRunner): the device loop hands in its GPU wave,
    // so that THIS call -- the one wallDist::movePoints corresponds to, ahead of CorrectPhi -- is the only time
    // a move computes the distance. Null runs the host's wave.
    const PatchWaveRunner* waveRunner = nullptr,
    // the body's load as one reduction on the device (BodyLoad::deviceSums): the device loop hands it in so that
    // the host copies of U and the closure are not brought down for it. Null takes the load from the host fields.
    const decltype(BodyLoad::deviceSums)* bodySums = nullptr);

// fvc::meshPhi(U) (fvcMeshPhi.C:35-45): the mesh flux the ddt scheme named for `ddt(U)` gives, which
// is mesh().phi() under Euler and the off-centred combination under CrankNicolson. Every makeRelative,
// makeAbsolute, movingWallVelocity and divU reads it through here rather than mesh().phi() directly.
const SurfaceScalarField& fvcMeshPhi(
    const DynamicMotionSolverFvMesh& dyn,
    const InterFields& f);

// The time the start directory names -- OpenFOAM's time directories ARE their times. A directory whose
// name is not one cannot tell a loop when it starts, and is refused rather than read as 0. BOTH loops
// start their clock here: the host's did from the day a restart gate existed, the device's started at 0
// whatever the directory said, which no from-zero run can see.
scalar startTimeOf(const std::string& startDir);

// Run `nSteps` of interFoam on a prepared case. Returns the state at the end; `verbose` prints the
// per-step line OpenFOAM's own solver prints.
RunReport runInterFoam(
    const std::string& caseDir,
    const std::string& startDir,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches,
    label nSteps,
    bool verbose = true,
    // The FIELDS at the end, for a gate that has to compare them against
    // OpenFOAM's own. A solver's real output is files; this exists so the
    // comparison does not have to write and re-read them.
    InterFields* fieldsOut = nullptr,
    // OpenFOAM's OWN loop bound, Time::run(): `value() < endTime - 0.5*deltaT`,
    // tested BEFORE setDeltaT with the step the last iteration left in force. With
    // adjustTimeStep a step count alone cannot express it -- deltaT is not known
    // ahead of time -- and brae_interFoam ran damBreak's `endTime 0.004` out to
    // t = 0.054 before this was a parameter. Left at VGREAT, nSteps is the bound,
    // which is what every gate wants.
    scalar endTime = scalar(1.0e300),
    // The pressure corrector's intermediates, for comparing against tools/dumpInterFoam. Null in
    // every production run.
    PressureTaps* pressureTaps = nullptr,
    // see MutableMesh: required by a case whose mesh moves, ignored by one whose mesh does not
    const MutableMesh* mutableMesh = nullptr,
    // the alpha step's own intermediates, for a gate bisecting its pre-solve against its corrector
    AlphaTaps* alphaTaps = nullptr,
    // the time directories, written at OpenFOAM's write times (inter_writer_cpp.cuh); null writes
    // nothing, which is what every gate comparing fields in memory wants
    InterWriter* writer = nullptr);

// ...and the SAME run on the GPU. Every operator, every corrector and every loop is the device code
// gated in tests/test_device_inter_dambreak_alpha.cu, which tracks this host driver on damBreak's own
// mesh to alpha 7.3e-11, U 2.6e-09 relative and p_rgh 6.9e-11 over five steps.
//
// THE HOOKS LIVE HERE AND NOT IN THE GATE, and that is the point. A device path whose boundary
// evaluation is written inside a test is the defect braeInterFoam.cu's own header names: the gate
// proves the step and the driver feeds it something else, with nothing comparing the two. What the
// gate exercises is this function.
//
// WHAT IS STILL ON THE HOST is what has been throughout: the boundary conditions. alpha's patch values
// and its contact angle, fvm::div's per-patch coefficients for the MULESCorr pre-solve, U's patch
// values for the stress and for constrainHbyA, and p_rgh's for the pressure laplacian. Everything that
// scales with the CELL COUNT runs on the device.
RunReport runInterFoamDevice(
    const std::string& caseDir,
    const std::string& startDir,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches,
    label nSteps,
    bool verbose = true,
    InterFields* fieldsOut = nullptr,
    scalar endTime = scalar(1.0e300),
    // The step's intermediates, for a gate comparing the two arms stage by stage. Null in every
    // production run; the LAST step's first corrector is what lands in it.
    DeviceInterStepTaps* tapsOut = nullptr,
    // ...and the same MutableMesh the host driver takes, for a case whose mesh moves: the device loop
    // moves it through the HOST motion solver (the move is a host operation either way) and then
    // refreshes the geometric buffers it uploaded. Null is a static mesh, and a moving case without it
    // is refused rather than run on the mesh as it started.
    const MutableMesh* mutableMesh = nullptr,
    // the time directories, as runInterFoam writes them
    InterWriter* writer = nullptr);

} // namespace interFoam
} // namespace cpu
} // namespace brae
