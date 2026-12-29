// cf gpuPimpleFoam -- transient incompressible PIMPLE solver, single-GPU device-resident. Reads a standard OpenFOAM
// case (controlDict / fvSolution / fvSchemes / transportProperties / turbulenceProperties + start fields) and marches
// the transient loop on the GPU via DeviceSimpleSolver::pimpleStep -- the SAME three composable phases as steady brae
// (momentum predictor / pressure-velocity / turbulence), with the implicit fvm::ddt(U) folded into the predictor.
// Writes standard OpenFOAM time directories.
//
// Scope: Euler/backward/CrankNicolson ddt; laminar, RAS (kEpsilon/realizableKE/kOmegaSST/kOmegaSSTLM/SpalartAllmaras),
// or DES/LES (SA-DDES/IDDES, kOmegaSST-DDES/IDDES, Smagorinsky). Reuses the steady driver's field I/O
// (foam_field_reader/writer) + dict parsing (foam_dict) + turbulence model setup. BOTH the momentum ddt AND the
// turbulence transport ddt (fvm::ddt(k/eps/omega/nuTilda)) are fully implicit + OF-exact -- the turbulence is transient
// URANS/DES, not quasi-steady (see device_simple_foam.cu:294). fvSchemes div/laplacian schemes are parsed; phi output +
// restart, CrankNicolson ddt0 restart, coded (fixedValue/mixed) BCs, and the functionObjects forces and forceCoeffs
// (forces_fo.cuh, every step their controls select) are wired. NOT yet: MRF, fvOptions, adjustTimeStep + maxCo (adaptive
// dt), probes/fieldAverage/sampling/surfaces (each named as NOT run), distributed (multi-GPU) transient. The first three
// are REFUSED at start-up rather than silently skipped (see main).
// Kept a SEPARATE executable (brae_pimpleFoam) so it cannot regress the validated steady brae; `brae` hands
// over to it whenever a case's controlDict says `application pimpleFoam` (solvers/common/solver_dispatch.cuh).
#include "primitive_mesh.cuh"
#include "../common/start_time.cuh"   // OF Time::setControls() startFrom, shared
#include "../common/solver_dispatch.cuh"   // refuseSelectedDictionaries: run directly, this binary refuses what `brae` does
#include "../common/read_surface_field.cuh"   // readSurfaceField / readPhiIfPresent (OF READ_IF_PRESENT)
#include "moving_mesh_write_cpp.cuh"
#include "fv_geometry.cuh"
#include "fv_patch.cuh"
#include "geometric_field.cuh"
#include "foam_field_reader.cuh"
#include "foam_field_writer.cuh"
#include "foam_dict.cuh"
#include "mrf_read.cuh"             // readMRFProperties: only to REFUSE an MRF case (not applied transient yet)
#include "linear_solver_setup.cuh"   // readLinearSolverControls: shared with gpuSimpleFoam/gpuRhoSimpleFoam
#include "dict_audit.cuh"
#include <regex>
#include "scheme_parse.cuh"         // parseFvSchemesControls: shared fvSchemes div/laplacian scheme parse
#include "pimple_controls.cuh"       // parsePimpleDdtScheme, readPimpleAlgorithm: shared with `brae check`
#include "check_setup.cuh"           // `brae check --setup` stops before the first step
#include "turbulence_setup.cuh"    // readTurbulenceModel + readTurbulenceFields (shared with brae)
#include "komega_sst_coeffs.cuh"    // readKOmegaSSTCoeffs
#include "fvc.cuh"
#include "forces.cuh"               // wallForces + forceCoeffs (shared with gpuSimpleFoam)
#include "device_simple_foam.cuh"
#include "inter_phase_time.cuh"   // BRAE_INTER_PHASE_TIME: the motion's host share (off by default)
#include "coded_bc_setup.cuh"       // CodedBCSpec + parseCodedBCs + setupCodedBCs (shared with gpuSimpleFoam)
#include "expr_bc_setup.cuh"        // setupExprBCs: exprFixedValue / exprMixed (shared with gpuSimpleFoam)
#include "acmi_area_scaling.cuh"
#include "solid_body_motion.cuh"
#include "time_instances.cuh"   // findInstance: a solid body's points0 file, refused by name
#include "stage_dump.cuh"
#include "pimple_vcl_motion.cuh"   // ...solved through the shared port of OpenFOAM's solver (below)
#include "velocity_component_laplacian.cuh"   // the SOLVED (Laplace) mesh motion   // OF dynamicMeshDict + solidBody transform
#include "swept_volume.cuh"        // OF meshPhi / makeRelative / movingWallVelocity
#include "time_controls.cuh"   // OF readTimeControls/CourantNo/setInitialDeltaT/setDeltaT
#include "brae_time.cuh"
#include "run_clock.cuh"        // OF Foam::Time's clock under adjustTimeStep (setDeltaT/adjustDeltaT, ++runTime)
#include "time_dict_writer.cuh"  // writeUniformTime: <time>/uniform/time, as OpenFOAM writes it
#include <optional>
#include "fan_pressure.cuh"   // fanPressure: the fan curve + direction, read where caseDir is known
#include "forces_fo.cuh"   // OF functionObjects::forces and forceCoeffs, every step, on the device
#include "wall_shear_stress_fo.cuh"   // OF functionObjects::wallShearStress, on the device
#include "scalar_transport_fo.cuh"   // OF functionObjects::scalarTransport, on the device flux   // OF Time/functionObjectList lifecycle, owned centrally (not per solver)
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>
#include <stdexcept>
#include <algorithm>
#include <string>
#include <utility>
#include <vector>
#include "case_renumbering.cuh"   // BRAE_RENUMBER
#include "pool_steps.cuh"   // what the loop tells the device pool and the host heap; the pool census

using namespace brae;

namespace {

// Time::timeName at the run's timeFormat and timePrecision (start_time.cuh), shared with the writer. This driver's own
// copy formatted %g whatever the case said.
std::string timeName(scalar t)
{
    return openFoamTimeName(static_cast<double>(t));
}

// parsePimpleDdtScheme: pimple_controls.cuh (shared with `brae check`)



// CodedBCSpec + parseCodedBCs + setupCodedBCs now live in coded_bc_setup.cuh (shared with gpuSimpleFoam).

void printUsage()
{
    std::printf(
"brae_pimpleFoam, the GPU-native transient incompressible solver (PIMPLE). Normally reached through `brae`,\n"
"which hands over any case whose controlDict says `application pimpleFoam`.\n\n"
"Usage:\n"
"  brae_pimpleFoam [-case <dir>]  march an OpenFOAM case in time (default: the current directory)\n"
"  brae_pimpleFoam <dir>          same, case directory as a positional argument\n"
"  brae_pimpleFoam --help         show this message\n\n"
"Needs ddtSchemes.default = Euler | backward | CrankNicolson and a PIMPLE dict in fvSolution. Writes standard\n"
"OpenFOAM time directories (U, p, phi, turbulence) that restart seamlessly with startFrom latestTime.\n\n"
"Docs: https://github.com/simd-ai/brae/blob/main/docs/solvers/pimplefoam.md\n");
}

}  // namespace

int main(int argc, char** argv)
try
{
    // Same argument surface as the steady driver, so `brae -case <dir>` forwards here verbatim on dispatch.
    std::string caseDir = ".";
    for (int i = 1; i < argc; ++i)
    {
        const std::string a = argv[i];
        if (a == "--help" || a == "-h")        { printUsage(); return 0; }
        else if (a == "-case" && i + 1 < argc) caseDir = argv[++i];
        else if (a[0] != '-')                  caseDir = a;
    }
    setCaseEnvironment(caseDir);   // FOAM_CASE, before any dictionary is read (argList.C:891-893)
    refuseSelectedDictionaries(caseDir);   // `select` in fvSchemes or fvSolution, as `brae` refuses it (solver_dispatch.cuh)

    // ---- case dictionaries ----
    const FoamDict controlDict = readDict(caseDir + "/system/controlDict");
    const FoamDict fvSolution  = readDict(caseDir + "/system/fvSolution");
    const FoamDict transport   = readDict(caseDir + "/constant/transportProperties");

    // As in the other drivers. turbulenceProperties is deliberately NOT registered: this driver reads it
    // inside an `if (exists(...))` block further down, so it would be destroyed before this scope and the
    // audit would report on a dangling dict.
    DictAuditScope audit;
    audit.add(controlDict, "system/controlDict");
    audit.add(fvSolution,  "system/fvSolution");
    audit.add(transport,   "constant/transportProperties");
    audit.addFvSchemes(caseDir);   // reported at scope exit, once every consumer has run
    scalar ddtOcCoeff = 1.0;
    const DdtScheme ddtScheme  = parsePimpleDdtScheme(caseDir + "/system/fvSchemes", ddtOcCoeff);

    scalar       startTime     = controlDict.scalarOr("startTime", 0.0);   // resolved below for startFrom latestTime (restart)
    // deltaT and the end of the run as OpenFOAM's Time reads them. deltaT is required (TimeIO.C:274, readEntry). Under
    // `stopAt endTime` so is endTime (:342-346); with no stopAt the end is endTime if present, else 0 (:353-356), a run that
    // takes no step; any other stopAt sets GREAT (:350) and stops the run through Time::operator++ (Time.C:1166-1180), which
    // brae does not port. brae ran deltaT 1e-3 and endTime 1 in their place: without deltaT OpenFOAM stops where brae ran,
    // and without stopAt and endTime OpenFOAM runs nothing where brae ran to its 120 s limit (Arrhenius 5811282).
    // CONTROL BRAE_CONTROL_CONTROLDICT_DEFAULTS=1: those substitutions, as before
    static const bool oldTimeDefaults = std::getenv("BRAE_CONTROL_CONTROLDICT_DEFAULTS") != nullptr;
    if (!oldTimeDefaults && !controlDict.found("deltaT"))
    {
        throw std::runtime_error("controlDict has no deltaT, which OpenFOAM requires (TimeIO.C:274)");
    }
    const auto openFoamEndTime = [&controlDict]() -> scalar
    {
        if (!controlDict.found("stopAt"))
        {
            return controlDict.scalarOr("endTime", scalar(0));
        }
        const std::string stopAt = controlDict.wordOr("stopAt", "endTime");
        if (stopAt != "endTime")
        {
            throw std::runtime_error("controlDict says `stopAt " + stopAt + "`: OpenFOAM then ignores endTime and stops through "
                                     "Time::operator++ (writeNow and noWriteNow after the first step, nextWrite at the next "
                                     "write; Time.C:1166-1180), which brae does not port");
        }
        if (!controlDict.found("endTime"))
        {
            throw std::runtime_error("controlDict says `stopAt endTime` and has no endTime, which OpenFOAM then requires "
                                     "(TimeIO.C:346)");
        }
        return controlDict.scalarOr("endTime", scalar(0));
    };
    scalar deltaT              = controlDict.scalarOr("deltaT", 1e-3);   // varies when adjustTimeStep; 1e-3 the control's
    const scalar endTime       = oldTimeDefaults ? controlDict.scalarOr("endTime", 1.0) : openFoamEndTime();
    const std::string writeControl = controlDict.wordOr("writeControl", "timeStep");
    const scalar writeInterval = controlDict.scalarOr("writeInterval", 1e30);
    const int    purgeWrite    = std::max(0, controlDict.intOr("purgeWrite", 0));
    const int    precision     = controlDict.intOr("writePrecision", 16);
    if (deltaT <= 0)          throw std::runtime_error("controlDict deltaT must be > 0.");
    if (oldTimeDefaults && endTime <= startTime) throw std::runtime_error("controlDict endTime must be > startTime.");

    // Physics the STEADY driver applies and this one does not yet: refuse the case rather than march it with the
    // source terms quietly missing (an MRF rotation or an fvOptions source dropped is wrong physics that still
    // produces a plausible-looking field). Same rule the steady driver applies to unsupported fvOptions sources.
    if (readMRFProperties(caseDir + "/constant").active)
        throw std::runtime_error(
            "constant/MRFProperties has an active zone, and brae's transient solver does not apply MRF yet "
            "(the steady solver does). Marching this case would silently drop the rotation.");
    // fvOptions PRE-FLIGHT, before the mesh: refuse what cannot be applied, and any time window brae
    // cannot honour. The sources themselves are read after the geometry (they need cell volumes) and
    // handed to the solver, whose momentum predictor has applied them all along.
    {
        const FvOptionsPreflight pf = preflightFvOptions(caseDir);
        if (!pf.unsupported.empty())
        {
            std::string msg = "fvOptions contains source(s) brae cannot apply (they would be SILENTLY dropped -> wrong physics):";
            for (const auto& u : pf.unsupported) msg += "\n  - " + u;
            throw std::runtime_error(msg);
        }
        for (const auto& w : pf.windows)
            if (w.start > startTime || w.start + w.duration < endTime)
                throw std::runtime_error(
                    "fvOptions source '" + w.name + "' is active only for t in ["
                    + std::to_string(w.start) + ", " + std::to_string(w.start + w.duration)
                    + "], which does not cover this run [" + std::to_string(startTime) + ", "
                    + std::to_string(endTime) + "]. brae applies its fvOptions for the whole run, so it "
                    "would impose this source outside its window. Shorten the run to the window, or "
                    "remove timeStart/duration if the source is meant to be always on.");
    }

    // adjustTimeStep: Courant-limited dt, via the SHARED cfdTools module (OF readTimeControls /
    // CourantNo / setInitialDeltaT / setDeltaT). Previously refused outright, which cost 11 of the 35
    // OpenFOAM pimpleFoam tutorials -- it is the default for transient cases.
    const TimeControls timeControls = TimeControls::read(controlDict);
    // adjustTimeStep runs on OpenFOAM's clock (work package M4, issue #53): the RunClock below, built where the start is
    // resolved, and the loop's CourantNo.H / setDeltaT.H / ++runTime. Until M4 the step sequence was brae's own -- no
    // setDeltaT.H before the first step, no Time::adjustDeltaT.
    // tests/pimple_adjusttimestep_vs_openfoam.sh holds it step by step against OpenFOAM's own log.
    // constant/dynamicMeshDict. Absent -> inactive, so every existing case takes the identical path.
    const MeshMotion meshMotion = readMeshMotion(caseDir);
    // ...and the OTHER motion solver brae has: velocityComponentLaplacian, which SOLVES for the motion
    // instead of prescribing it (movingCone's piston). Both readers return inactive on a dict that names
    // the other one, so exactly one of them can be active.
    VelocityComponentLaplacianMotion vclMotion;
    if (std::filesystem::exists(caseDir + "/constant/dynamicMeshDict"))
        vclMotion = readVelocityComponentLaplacian(readDict(caseDir + "/constant/dynamicMeshDict"));

    // backward and CrankNicolson are ported on a velocityComponentLaplacian mesh: the old-old volumes, the scheme's own mesh
    // flux, a later outer corrector's move and the restart levels (CrankNicolson's ddt0 weighted by V0 and V00, meshPhiCN_0 and
    // fvcDdtUfCorr with ddtCorrDdt0(Uf), CrankNicolsonDdtScheme.C), held against OpenFOAM by
    // tests/pimple_backward_moving_vs_openfoam.sh under backward, CrankNicolson 0.9 and CrankNicolson 1 (before them, backward
    // 2.6e-02 at step 3 and CrankNicolson 0.9 8.8 at step 2, Arrhenius 6147444, 6148418). Under a solid body's motion both run
    // the same code, held by tests/pimple_solid_body_ddt_vs_openfoam.sh (movingCone moved whole, and mixerVesselAMI2D's rotor
    // under backward and CrankNicolson); they were refused there until it did. CrankNicolson's ddtCorr on a moving mesh with a
    // cyclic is refused by name in the solver (DeviceSimpleSolver::pimpleStep).


    // ---- PIMPLE + solver controls (fvSolution) ----
    // the PIMPLE block, every control the run takes from it (pRefCell/pRefValue apart, read below where a reference is needed),
    // in one reader `brae check` calls too (pimple_controls.cuh); its values go to ctl where they always have
    const FoamDict* pimple  = fvSolution.subDict("PIMPLE");
    const PimpleAlgorithm pimpleAlg = readPimpleAlgorithm(fvSolution, meshMotion.active || vclMotion.active);
    const int nOuter   = pimpleAlg.nOuter;
    const int nCorr    = pimpleAlg.nCorr;
    const bool ddtCorrOn = pimpleAlg.ddtCorr;
    const int nNonOrth = pimpleAlg.nNonOrth;
    // The transient driver carries one constant nu. A transportModel other than Newtonian (singlePhaseTransportModel's
    // viscosityModel: TJunctionArrheniusBirdCarreauTransport's ArrheniusBirdCarreau) makes nu a field OpenFOAM
    // recomputes every step, and was run here at the constant nu instead -- the steady driver already refuses it
    // (gpuSimpleFoam.cu), so the same refusal stands here.
    // OpenFOAM requires both entries: viscosityModel::New reads transportModel with dict.get (viscosityModelNew.C:43)
    // and Newtonian reads nu MUST_READ (Newtonian.C:56, dimensionedType.C:102-107). brae defaulted them to Newtonian
    // and 1e-5, which ran a case without a viscosity at a viscosity it never named.
    if (!transport.found("transportModel"))
    {
        throw std::runtime_error(
            "constant/transportProperties has no transportModel entry -- OpenFOAM requires one and stops "
            "(viscosityModelNew.C:43, dict.get<word>(\"transportModel\")); brae will not assume Newtonian.");
    }
    {
        const std::string tModel = transport.wordOr("transportModel", "Newtonian");
        if (tModel != "Newtonian")
        {
            throw std::runtime_error(
                "constant/transportProperties transportModel '" + tModel + "' is not supported -- brae is "
                "Newtonian-only and would silently use a constant nu. Only 'Newtonian' is supported.");
        }
    }
    if (!transport.found("nu"))
    {
        throw std::runtime_error(
            "constant/transportProperties has no nu entry -- OpenFOAM's Newtonian model requires it and "
            "stops (Newtonian.C:56 reads it MUST_READ, dimensionedType.C:102-107); brae will not assume a viscosity.");
    }
    const scalar nu = transport.scalarOr("nu", 1e-5);

    DeviceSimpleControls ctl;
    // dynamicFvMesh's timeControl_ (prefix `update`, dynamicFvMesh.C:50-76): the same port the function objects use
    // (FoTimeControl, timeControl.C read/execute), asked once per mesh.update() call as controlledUpdate asks it
    FoTimeControl meshTimeControl;
    ctl.nu = nu;
    // relaxationFactors come from readRelaxationFactors BELOW (with the turbulence model known). Read here
    // it took epsilon/omega's factor from "k" -- `omega 0.4` was ignored -- skipped the legacy flat form,
    // and had no alpha<=0 guard, where OF's fvMatrix::relax skips relaxation for alpha <= 0.
    // tolerances / relTol / smoothSolver selection come from readLinearSolverControls BELOW, once the
    // turbulence model is known (it picks k+omega vs k+epsilon vs nuTilda). Reading them here read only
    // "k" -- a case with a tighter omega tolerance got the loose one -- and never read relTol or
    // smoothSolver at all, so every transient solve was absolute-tolerance BiCGStab whatever fvSolution said.
    ctl.nNonOrth = nNonOrth;
    ctl.caseDir = caseDir;                                          // AMG-hierarchy cache lives in <caseDir>/constant/polyMesh
    ctl.writeCache = std::getenv("BRAE_MESH_CACHE") != nullptr;     // BRAE_MESH_CACHE=1 -> build the AMG hierarchy ONCE, cache it, reload next run
    // (BRAE_AMG_SA=1 enables smoothed aggregation -- the mesh-independent fast path -- read inside buildAMG; when set at
    //  cache-build time the SA hierarchy is what gets cached, so later runs reload the SA hierarchy directly.)
    // fvSchemes div/laplacian/grad scheme flags (2nd-order div(phi,U) linearUpwind, non-orth correction, limitedLinear
    // turbulence scalars, ...). Same parse as steady brae -> the transient solve honours the case's schemes, not upwind.
    parseFvSchemesControls(caseDir, ctl);

    // ---- turbulence model (constant/turbulenceProperties). Absent -> laminar. ----
    std::string secondName = "epsilon";
    if (std::filesystem::exists(caseDir + "/constant/turbulenceProperties"))
    {
        const FoamDict turbProps = readDict(caseDir + "/constant/turbulenceProperties");
        const std::string simType = turbProps.wordOr("simulationType", "laminar");
        if (simType != "RAS" && simType != "laminar" && simType != "LES")
            throw std::runtime_error("pimpleFoam: unsupported simulationType '" + simType + "' (RAS, LES or laminar).");
        ctl.turbulent = (simType == "RAS" || simType == "LES");   // LES here == SA-DDES (a URANS-based hybrid); readTurbulenceModel sets ctl.des
        // Maxwell is applied here (gpuPimpleFoam.cu:377, :657); the generalized-Newtonian viscosity
        // has no consumer on the transient path.
        readTurbulenceModel(turbProps, ctl, {"pimpleFoam", false, true});
        secondName = ctl.sst ? "omega" : "epsilon";
        // kOmegaSSTLM's ReThetat and gammaInt: this driver leaves lmSchemeRead unset, so deviceKOmegaSSTLMCorrect transports
        // both upwind, `bounded` as div(phi,U) says (device_simple_foam.cu). Any other entry ran as that, without a word;
        // simpleFoam reads them (gpuSimpleFoam.cu transitionScalarScheme), this driver has no gate for that, so it refuses
        if (ctl.lm)
        {
            for (const char* field : {"ReThetat", "gammaInt"})
            {
                const FieldDivScheme fs = parseFieldDivScheme(caseDir, field);
                // linearUpwindV, limitedLinearV and LUST on a scalar are refused inside parseFieldDivScheme
                if (fs.linearUpwind || fs.limited || fs.bounded != ctl.bounded)
                {
                    throw std::runtime_error(std::string("brae: pimpleFoam: kOmegaSSTLM: fvSchemes div(phi,") + field
                                             + ") is not what this driver transports it with: `" + (ctl.bounded ? "bounded " : "")
                                             + "Gauss upwind` (bounded as div(phi,U) is). Name that on div(phi,ReThetat) and "
                                             "div(phi,gammaInt); simpleFoam honours the other schemes on them.");
                }
            }
            // ...and grad(ReThetat), grad(gammaInt), which the corrected laplacian takes (transitionFieldGradRefused)
            const std::string gradWhy = transitionFieldGradRefused(caseDir, /*limited*/false, ctl);
            if (!gradWhy.empty())
            {
                throw std::runtime_error("brae: pimpleFoam: kOmegaSSTLM: fvSchemes gradSchemes: " + gradWhy + ". This driver "
                                         "takes them as Gauss linear, optionally cellLimited <k> (minmod), and computes "
                                         "nothing else; refused rather than run another gradient under the case's name.");
            }
        }
    }

    // fvSolution -> ctl, through the SHARED reader. Must come AFTER the turbulence model is read: it
    // branches on ctl.turbulent/sa/sst to pick which scalar solver dicts to look at. "PIMPLE" is the
    // algorithm dict -- OF's solutionControl reads consistent/nNonOrthogonalCorrectors from the dict
    // named by algorithmName_, "PIMPLE" here (pimpleControl.H:135), not "SIMPLE".
    readLinearSolverControls(fvSolution, secondName, ctl, "PIMPLE");
    readRelaxationFactors(fvSolution, ctl);

    // ---- mesh + start fields ----
    // BRAE_RENUMBER: a static mesh only. A moving one's motion solver, its old volumes and its points files are not
    // carried through the renumbering, and are refused rather than moved in another order.
    if (caseRenumberingRequested() && (meshMotion.active || vclMotion.active))
    {
        throw std::runtime_error("brae: BRAE_RENUMBER=" + renumberMethodSelected() + ": pimpleFoam takes a renumbering on a static "
                                 "mesh only, and this case's mesh moves (constant/dynamicMeshDict): unset BRAE_RENUMBER");
    }
    caseRenumberingTaken() = true;
    PrimitiveMesh m;
    m.read(caseDir + "/constant/polyMesh");
    // ...put into BRAE_RENUMBER's cell order before anything is built from it (case_renumbering.cuh)
    applyCaseRenumbering(m, caseDir + "/constant/polyMesh", "pimpleFoam");
    // a mappedWall is a wall (PrimitiveMesh::runMappedWallsAsWalls)
    m.runMappedWallsAsWalls();
    // constant/polyMesh's points: a solid body's points0 (points0MotionSolver), whatever time the run starts from
    const std::vector<vector> constantPoints = m.points();
    // a gradient this driver takes that resolves to leastSquares: fitted where DeviceSimpleSolver fits it, on a mesh with
    // no coupled interface, and refused by name everywhere else (refuseDeviceDriverLeastSquares). After the mesh read,
    // whose patch types say whether there is one.
    {
        bool coupled = false;
        for (const auto& pi : m.patches())
        {
            coupled = coupled || coupledPatchType(pi.type);
        }
        const bool moving = meshMotion.active || vclMotion.active;
        DeviceDriverLeastSquares scope = deviceDriverLeastSquares(ctl, moving && pimpleAlg.correctPhi, coupled);
        scope.movingMesh = moving;
        refuseDeviceDriverLeastSquares(caseDir, scope, "pimpleFoam");
    }
    // cyclicACMI needs the face areas split by the overlap mask BEFORE cell volumes are computed --
    // the interface's faces are in the mesh twice. buildGeometryPatchesAndAMI is exactly g.build +
    // buildPatches on a mesh without one.
    FvGeometry g;
    std::vector<FvPatch> fvpBuilt;
    // a laminar Stokes case takes a cyclicACMI: buildPatches' refusal is about the k/epsilon transport (laminarStokesCase)
    bool laminarACMI = true;
    if (std::filesystem::exists(caseDir + "/constant/turbulenceProperties"))
    {
        const FoamDict turbPropsACMI = readDict(caseDir + "/constant/turbulenceProperties");
        laminarACMI = laminarStokesCase(&turbPropsACMI);
    }
    {
        std::vector<AMIInterface> amisInit;
        buildGeometryPatchesAndAMI(m, g, fvpBuilt, amisInit, startTime, laminarACMI);
    }
    // not const: a moving mesh rebuilds the patches' geometry in place after every move (rebuildMovedPatches below), and the
    // patch fields hold references to these elements
    std::vector<FvPatch> fvp = std::move(fvpBuilt);
    // fvMesh::movePoints moves the boundary mesh's geometry with the points: the patches' face centres, normals and
    // deltaCoeffs are the moved mesh's from the move on (polyBoundaryMesh::movePoints, fvBoundaryMesh::movePoints). This
    // driver rebuilt the cell and face geometry after a move and kept every patch at the start's, which the next motion
    // solve, the wall distance, the wall functions and the boundary coefficients read. buildPatches is what the start ran
    // after the geometry (buildGeometryPatchesAndAMI's pass 2 on a cyclicACMI mesh), and what the shared mesh runs after a
    // move (dynamic_motion_solver_fv_mesh_cpp.cu). MEASURED (pimpleFoam/laminar/movingCone staged under kOmegaSST, the
    // shared motion solver): the moved points exact at step 1 (1.7e-18) and 4.3e-09 off at step 2, meshPhi 2.5e-04 of its
    // scale, the wall distance after the third move 3.6e-04 per cell; rebuilt, 5.2e-18, 5.3e-13 and 4.9e-14 (Arrhenius
    // 6036789, 6037211); see tests/pimple_moving_mesh_motion_vs_openfoam.sh. CONTROL BRAE_CONTROL_MOVING_PATCHES_STALE=1: the
    // start's patches, as before.
    const auto rebuildMovedPatches = [&]()
    {
        static const bool stale = std::getenv("BRAE_CONTROL_MOVING_PATCHES_STALE") != nullptr;
        if (stale)
        {
            return;
        }
        const std::vector<FvPatch> rebuilt = buildPatches(m, g, false, laminarACMI);
        if (rebuilt.size() != fvp.size())
        {
            throw std::runtime_error("brae: the patch list changed size under a point motion.");
        }
        for (std::size_t pi = 0; pi < rebuilt.size(); ++pi)
        {
            fvp[pi] = rebuilt[pi];
        }
    };
    const label nC = m.nCells();
    // startFrom, via the shared resolver -- the same one the other drivers use, and the behaviour OF
    // puts in Time::setControls() (Time.C:149-188).
    //
    // THIS DRIVER'S OWN COPY WAS WRONG. It tested only `latestTime`, so `startFrom firstTime` fell
    // through to startTime and was silently ignored -- OF resolves both. Found by consolidating three
    // hand-written copies of one behaviour, which is the second such defect in this sweep after phi.
    const StartTime start = resolveStartTime(caseDir, controlDict);
    std::string startStr = start.name;
    startTime = static_cast<scalar>(start.value);
    const std::string fieldDir = caseDir + "/" + startStr;
    // An end that is not after the resolved start (no endTime and no stopAt, or a restart from past the end): OpenFOAM's
    // Time::run() is false from the start (Time.C:784-791), so the run takes no step, executes no functionObject and writes
    // nothing. brae refused it (`endTime must be > startTime`), and a restart past the end rewrote its start directory.
    if (!oldTimeDefaults && !(startTime < endTime - 0.5 * deltaT))
    {
        std::printf("gpuPimpleFoam: the end (%g) is not after the start (%g): no time step to take, as OpenFOAM's Time::run()\n",
                    static_cast<double>(endTime), static_cast<double>(startTime));
        std::printf("End\n");
        return 0;
    }
    // UNDER adjustTimeStep THE LOOP RUNS ON OpenFOAM's CLOCK (work package M4, issue #53): Foam::Time as RunClock carries it
    // (run_clock.cuh, shared with rhoCentralFoam) -- the accumulated value, Time::run, Time::setDeltaT with adjustDeltaT's
    // trimming to the write times, operator++'s write flag and time name -- with deltaT from the start's uniform/time on a
    // restart (Time::setControls). A fixed deltaT keeps this driver's own loop, which already lands on OpenFOAM's times.
    std::optional<RunClock> clock;
    if (TimeControls::read(controlDict).adjustTimeStep)
    {
        clock.emplace(controlDict, fieldDir, startTime);
        deltaT = clock->deltaT();
    }
    // GATE CONTROLS (tests/pimple_adjusttimestep_vs_openfoam.sh), each deliberately wrong, each a piece of the clock this
    // driver ran before M4:
    //   BRAE_CONTROL_PIMPLE_NO_FIRST_SETDELTAT=1  no setDeltaT.H before the first step (only setInitialDeltaT.H)
    //   BRAE_CONTROL_PIMPLE_UNTRIMMED=1           Time::setDeltaT without adjustDeltaT: steps do not land on write times
    const bool controlNoFirstSetDeltaT = std::getenv("BRAE_CONTROL_PIMPLE_NO_FIRST_SETDELTAT") != nullptr;
    const bool controlUntrimmed = std::getenv("BRAE_CONTROL_PIMPLE_UNTRIMMED") != nullptr;
    if (clock && (controlNoFirstSetDeltaT || controlUntrimmed))
        std::printf("  *** CONTROL MODE: %s. This run is deliberately wrong. ***\n",
                    controlNoFirstSetDeltaT ? "no setDeltaT before the first step" : "deltaT not trimmed to the write times");
    auto clockSetDeltaT = [&](scalar dt)
    {
        if (controlUntrimmed) clock->setDeltaTNoAdjust(dt);
        else clock->setDeltaT(dt);
    };
    // A FIXED deltaT keeps OpenFOAM's restart state too. Time::setControls takes the start time from the directory's NAME and
    // the time index from its uniform/time (Time.C:193, 302-307; `value` only feeds a warning, :310-346), and every write
    // writes uniform/time (TimeIO.C:508-555). This driver wrote no uniform/time at a fixed deltaT and counted its steps from
    // 0, so after a restart `writeControl timeStep` and a functionObject's timeStep control fell off OpenFOAM's grid (TJunction
    // from 0.1, interval 30: 0.13 0.16 where OpenFOAM writes 0.12 0.15 0.18), and OpenFOAM restarted from brae's write began
    // at index 0. The index is 0 when the start holds no uniform/time, as OpenFOAM's is.
    // GATE CONTROLS (tests/pimple_fixed_restart_vs_openfoam.sh), each deliberately wrong, each this driver's behaviour before:
    //   BRAE_CONTROL_FIXED_RESTART_INDEX=1   no uniform/time written or read at a fixed deltaT: steps counted from 0, a
    //                                        functionObject's index estimated as startTime/deltaT
    //   BRAE_CONTROL_FIXED_WRITE_ORIGIN=1    runTime writes counted from controlDict's startTime, not the resolved start
    //   BRAE_CONTROL_FINAL_NAME_PRODUCT=1    the final write named startTime + deltaT*steps, not the last step's time
    const bool controlRestartIndex = !clock && std::getenv("BRAE_CONTROL_FIXED_RESTART_INDEX") != nullptr;
    const bool controlWriteOrigin = !clock && std::getenv("BRAE_CONTROL_FIXED_WRITE_ORIGIN") != nullptr;
    const bool controlFinalProduct = !clock && std::getenv("BRAE_CONTROL_FINAL_NAME_PRODUCT") != nullptr;
    if (controlRestartIndex)
    {
        std::printf("  *** CONTROL MODE: no uniform/time written or read at a fixed deltaT. This run is deliberately wrong. ***\n");
    }
    if (controlWriteOrigin)
    {
        std::printf("  *** CONTROL MODE: runTime writes counted from controlDict's startTime. This run is deliberately wrong. ***\n");
    }
    if (controlFinalProduct)
    {
        std::printf("  *** CONTROL MODE: the final write named startTime + deltaT*steps. This run is deliberately wrong. ***\n");
    }
    long startIndex = 0;
    if (!clock && !controlRestartIndex)
    {
        const std::optional<long> savedIndex = readUniformTimeIndex(fieldDir);
        if (savedIndex)
        {
            startIndex = *savedIndex;
            std::printf("  time index %ld at the start (%s/uniform/time)\n", startIndex, startStr.c_str());
        }
    }
    // A MOVED MESH'S RESTART. OpenFOAM reads the mesh's points from the start time's own polyMesh/points (polyMesh's
    // pointsInstance), its faces and patches from constant/polyMesh, and the motion solver's fields and Uf beside them
    // (createUfIfPresent.H); this driver writes them at every write of a moving mesh (writeTimeDirBody). The mesh starts here
    // from those points, its geometry and patches rebuilt before any field is read, as a move would; points0, which a solid
    // body transforms, stays constant/polyMesh's (points0MotionSolver's points0IO without a points0 file).
    // MEASURED on pimpleFoam/laminar/movingCone restarted at step 2 of 4 (Arrhenius 6094537): brae restarted from its own write,
    // or from OpenFOAM's, ran on constant/polyMesh -- the points 1.0e-05 (two steps' displacement) off, meshPhi 1.7e-03, U
    // 5.2e-02 -- and OpenFOAM restarted from brae's write likewise. CONTROL BRAE_CONTROL_MOVING_RESTART_POINTS_UNREAD=1: the
    // start's points not read (constant/polyMesh's), as before.
    // A backward restart reads the levels a moving mesh carries (meshPhi, V0, Uf_0, U_0), or from a run's first write,
    // which carries meshPhi and V0 but neither U_0 nor Uf_0, takes backward's one-level start as OpenFOAM's does; a
    // CrankNicolson restart reads meshPhi, V0, U_0, meshPhiCN_0, ddtCorrDdt0(U) and ddtCorrDdt0(Uf), which its writes carry
    // from the first step, and Uf_0 from the third; each is held against OpenFOAM's restart from the same write by
    // tests/pimple_backward_moving_vs_openfoam.sh. A solid body's restart is the same: solidBodyMotionSolver keeps no state
    // across it (curPoints() transforms points0 at the current time, solidBodyMotionSolver.C:62-82), so it runs under every
    // scheme from the same writes, held by tests/pimple_solid_body_restart_vs_openfoam.sh (refused by name until it did).
    // STILL REFUSED, by name: a restart with no polyMesh/points at its start (a write from before brae wrote them, which
    // OpenFOAM would read from an earlier instance or constant/), a backward restart from a write without meshPhi or V0, or
    // with one of U_0 and Uf_0 alone, and a CrankNicolson restart from a write without one of its levels (no gate holds
    // those), until each is validated. CONTROL BRAE_CONTROL_MOVING_RESTART_ALLOWED=1: run any of them anyway (to measure).
    bool movingRestartPoints = false;
    // OF polyMesh::moving() and oldPoints(): a mesh is moving from its first move, or from a start that carries meshPhi or V0
    // (fvMesh.C:307-368, which then takes V0 as the current volumes); oldPoints is the last move's, or the current points
    // when it has not moved in this run (polyMesh.C:1135-1153). A step that does not update the mesh reads both (meshUpdate).
    bool meshMoving = false;
    std::vector<vector> lastOldPoints;
    // the global time index of the last move (-1: none in this run). A later mesh.update() call in the SAME step that does not
    // move (moveMeshOuterCorrectors under a control that latches, runTime or writeTime) leaves OpenFOAM's mesh flux and wall
    // velocity this step's: fvMesh::phi zeroes only when the time index moved (fvMeshGeometry.C:426-431)
    long lastMoveIndex = -1;
    {
        static const bool allowMovingRestart = std::getenv("BRAE_CONTROL_MOVING_RESTART_ALLOWED") != nullptr;
        static const bool pointsUnread = std::getenv("BRAE_CONTROL_MOVING_RESTART_POINTS_UNREAD") != nullptr;
        const bool moving = meshMotion.active || vclMotion.active;
        const long restartIndex = clock ? static_cast<long>(clock->startTimeIndex()) : startIndex;
        const bool ownPoints = std::filesystem::exists(fieldDir + "/polyMesh/points")
                            || std::filesystem::exists(fieldDir + "/polyMesh/points.gz");
        const bool restart = moving && (restartIndex >= 1 || ownPoints);
        // OF points0IO (points0MotionSolver.C:42-74): a points0 file, found as findInstance finds a mesh file from the start
        // time back to constant, is the solid body's points0 in place of constant/polyMesh's points. brae transforms
        // constant/polyMesh's (only a topology change writes points0), so a case that carries one is refused by name rather
        // than moved from other points.
        if (meshMotion.active)
        {
            const std::string inst = cpu::timePaths::findInstance(caseDir, startStr, startTime, "polyMesh", "points0");
            if (cpu::timePaths::instanceHas(caseDir, inst, "polyMesh", "points0"))
            {
                throw std::runtime_error(
                    "brae: a solid body's motion with a points0 file (" + inst + "/polyMesh/points0). OpenFOAM transforms "
                    "those points (points0MotionSolver::points0IO); brae transforms constant/polyMesh's points only. "
                    "Refused rather than move the mesh from other points.");
            }
        }
        if (restart && !allowMovingRestart)
        {
            std::string why;
            if (!ownPoints)
            {
                why = "it has no polyMesh/points (written before brae wrote a moved mesh's points; OpenFOAM would take an "
                      "earlier time's, or constant/polyMesh's)";
            }
            else if (ddtScheme == DdtScheme::backward)
            {
                const auto has = [&](const char* level)
                {
                    const std::string f = fieldDir + "/" + level;
                    return std::filesystem::exists(f) || std::filesystem::exists(f + ".gz");
                };
                std::string missing;
                for (const char* level : {"meshPhi", "V0"})
                {
                    if (!has(level))
                    {
                        missing += std::string(missing.empty() ? "" : ", ") + level;
                    }
                }
                if (has("U_0") != has("Uf_0"))
                {
                    missing += std::string(missing.empty() ? "" : ", ") + (has("U_0") ? "Uf_0" : "U_0");
                }
                if (!missing.empty())
                {
                    why = "a backward restart of a moving mesh from a write without " + missing
                        + " is not validated (a write carries meshPhi and V0, and U_0 and Uf_0 together from a run's "
                          "second step on)";
                }
            }
            else if (ddtScheme == DdtScheme::CrankNicolson)
            {
                std::string missing;
                for (const char* level : {"meshPhi", "V0", "U_0", "meshPhiCN_0", "ddtCorrDdt0(U)", "ddtCorrDdt0(Uf)"})
                {
                    const std::string f = fieldDir + "/" + level;
                    if (!std::filesystem::exists(f) && !std::filesystem::exists(f + ".gz"))
                    {
                        missing += std::string(missing.empty() ? "" : ", ") + level;
                    }
                }
                if (!missing.empty())
                {
                    why = "a CrankNicolson restart of a moving mesh from a write without " + missing
                        + " is not validated (a write carries meshPhi, V0, U_0, meshPhiCN_0, ddtCorrDdt0(U) and "
                          "ddtCorrDdt0(Uf) from a run's first step on)";
                }
            }
            if (!why.empty())
            {
                throw std::runtime_error(
                    "brae: a moving mesh restarted from " + startStr + " (time index " + std::to_string(restartIndex)
                    + "): " + why + ". Refused: start the moving mesh from its initial time, or from a brae or OpenFOAM "
                    "write that carries the scheme's levels.");
            }
        }
        if (moving && ownPoints && !pointsUnread)
        {
            m.movePoints(PrimitiveMesh::readPointsAt(fieldDir + "/polyMesh"));
            rebuildGeometryWithACMI(m, g, fvp, startTime);
            rebuildMovedPatches();
            movingRestartPoints = true;
            std::printf("  moving mesh: the points from %s/polyMesh/points (a restart; faces and patches from "
                        "constant/polyMesh)\n", startStr.c_str());
        }
        auto present = [&](const std::string& f)
        {
            return std::filesystem::exists(fieldDir + "/" + f) || std::filesystem::exists(fieldDir + "/" + f + ".gz");
        };
        if (moving && (present("meshPhi") || present("V0")))
        {
            meshMoving = true;
            lastOldPoints = m.points();
        }
    }
    // Info's precision: Time sets IOstream::defaultPrecision from writePrecision (Time.C readDict), so OpenFOAM's log lines
    // carry the case's digits
    const int logPrec = std::max(1, controlDict.intOr("writePrecision", 6));
    // exprFixedValue / exprMixed: this driver evaluates them at every update (setupExprBCs below), so the factory builds
    // them
    patchExpressionsEvaluated() = true;
    // a timeVaryingMappedFixedValue U patch with more than one boundaryData time: DeviceSimpleSolver interpolates it at the
    // step's time at every update of U (updateTimeVaryingMappedU), so the reader reads the table on U
    timeVaryingMappedTableFields() = {"U"};
    // ...and a freestream U patch whose freestreamBC is one with a time table: DeviceSimpleSolver re-evaluates it into the
    // refValue at the same updates (updateTimeVaryingMappedU)
    freestreamBCTableFields() = {"U"};
    // ...and the volScalarFields OpenFOAM's pimpleFoam registers, for flowRateInletVelocity's and
    // flowRateOutletVelocity's `rho <name>` (flowRateDensity): MEASURED with local OpenFOAM v2412 on the row
    // fixture (kOmegaSST), at every update of U's patches (a codedFixedValue printing
    // db().sortedNames("volScalarField"))
    registeredScalarFields() = {"(1|A(U))", "k", "k_0", "nu", "nut", "omega", "omega_0", "p"};
    const FieldData<vector> UFd = readField<vector>(fieldDir + "/U");
    // frozen_bc_guard.cuh. U's flag stops OpenFOAM only where U is solved, `if (pimple.momentumPredictor())` (UEqn.H:19-21)
    refuseUseImplicit(UFd, "U", "gpuPimpleFoam", nullptr,
                      pimpleAlg.momentumPredictor ? nullptr
                                                  : "with momentumPredictor off pimpleFoam solves no matrix of U "
                                                    "(UEqn.H:19-21)");
    // fixedMeanOutletInlet's refValue on U is DeviceSimpleSolver's to update (updateFixedMeanU), and so are fixedShearStress's
    // value (updateFixedShearStressU), fluxCorrectedVelocity's evaluate (updateFluxCorrectedU),
    // rotatingPressureInletOutletVelocity's directionMixed value from its refValue (deviceUpdatePressureInletOutletVelocity),
    // and pressurePIDControlInletVelocity's controller (updatePIDControlU),
    // so the factory is told this driver builds them
    // ...and swirlFanVelocity's jump (updateSwirlJump), on a static mesh: on a moving one Uf's face values cross the pair
    // without it (device_simple_foam.cu, the Uf face values), which is not carried
    const bool swirlCarried = !(meshMotion.active || vclMotion.active);
    GeometricField<vector> U = [&]()
    {
        // ...and the opening baffles (updateActiveBaffles; DeviceSimpleSolver::moveMesh refuses them on a moving mesh)
        GenericUpdateScope carried(carriesFixedMeanOutletInlet | carriesFixedShearStress | carriesFluxCorrectedVelocity
                                   | carriesRotatingPiov | carriesPressurePIDControl
                                   | (swirlCarried ? carriesSwirlFanVelocity : 0u) | carriesActiveBaffle);
        return buildField<vector>(UFd, fvp, nC);
    }();
    U.evaluateBoundary();
    // a timeVaryingMappedFixedValue, uniformNormalFixedValue or rotatingWallVelocity patch with a `value` holds it until U's
    // first update (DeviceSimpleSolver::applyMappedStart): createPhi's flux below reads it, as OpenFOAM's does
    startMappedFromValue<vector>(U.boundary);
    FieldData<scalar> pFd = readField<scalar>(fieldDir + "/p");
    // a `table` uniformValue under uniformFixedValue on p, set at every pressure assembly (DeviceSimpleSolver::PTable)
    std::vector<DeviceSimpleSolver::PTable> pTables = DeviceSimpleSolver::takePTables(pFd, fvp, startTime);
    refuseFrozenExpressionBC(pFd, "p", "gpuPimpleFoam");   // frozen_bc_guard.cuh
    refuseUseImplicit(pFd, "p", "gpuPimpleFoam");
    // rotatingTotalPressure's rotation, syringePressure's and plenumPressure's state on p are carried by DeviceSimpleSolver
    // (updateTotalPressure, updatePressureFamilyState), so the factory is told this driver builds them
    GeometricField<scalar> p = [&]()
    {
        // ...and fixedJump, uniformJump and porousBafflePressure on a cyclic pair, whose jump DeviceSimpleSolver carries
        // as a fan's (computeFanJump); p is kinematic, where totalPressure never reads psi (carriesKinematicPressure)
        PressureFamilyScope carried(carriesRotatingTotalPressure | carriesSyringePressure | carriesPlenumPressure
                                    | carriesJumpCyclic | carriesKinematicPressure,
                                    startTime);
        return buildField<scalar>(pFd, fvp, nC);
    }();
    p.evaluateBoundary();
    startMappedFromValue<scalar>(p.boundary);   // ...and p's, until the first pressure assembly
    // THE PRESSURE REFERENCE, which this driver never set. pimpleFoam/createFields.H:34-36 runs
    // setRefCell(p, pimple.dict(), pRefCell, pRefValue) and pEqn.H:13-16,46 then drives adjustPhi and
    // pEqn.setReference off p.needReference() -- exactly as simpleFoam does. DeviceSimpleSolver, which
    // this driver constructs with `ctl`, reads ctl_.needRef at all four of those points
    // (device_simple_foam.cu:2347, 2704, 3164-3170, 3214); with the field left at its default a case
    // whose pressure fixes no value -- every closed or wholly periodic domain, nine of OpenFOAM's own
    // pimpleFoam tutorials among them (LES/decayIsoTurb, LES/periodicHill, laminar/mixerVesselAMI2D,
    // laminar/sloshing2D ...) -- would have run its singular all-Neumann system with neither the flux
    // adjustment nor the reference, and said nothing. The PIMPLE preflight whitelists pRefCell and
    // pRefValue on the stated ground that they are "read only when the pressure needs a reference"
    // (dict_audit.cuh:105-107), which was the condition this omission removed. Found by
    // tools/default_audit.py (the field is set at simpleFoam's site and at the rho drivers', not here).
    // Transcribed from gpuSimpleFoam.cu's block so the two drivers decide it the same way.
    ctl.needRef = true;
    for (const auto& bf : p.boundary)
        if (bf->fixesValue() || bf->bcCategory() == 4)   // fixedValue, or freestreamPressure at outflow
        {
            ctl.needRef = false;
            break;
        }
    // ...and the CONTROL this driver's behaviour before the fix, for the gate that holds it
    // (tests/pimple_pressure_reference_vs_openfoam.sh). An instrument, not a mode.
    if (ctl.needRef && std::getenv("BRAE_NO_PREF"))
    {
        ctl.needRef = false;
        std::printf("  *** BRAE_NO_PREF: the pressure reference is SUPPRESSED (a gate's control). ***\n");
    }
    if (ctl.needRef)
    {
        ctl.pRefCell  = pimple ? (label)pimple->intOr("pRefCell", 0) : 0;
        ctl.pRefValue = pimple ? pimple->scalarOr("pRefValue", 0.0) : 0.0;
        std::printf("  pressure needs reference (no fixedValue-p): pRefCell=%d pRefValue=%.4g\n",
                    (int)ctl.pRefCell, ctl.pRefValue);
        // BRAE_RENUMBER: the case's cell as the run numbers it. CONTROL BRAE_CONTROL_RENUMBER_PREF_UNMAPPED=1: the file's label
        // taken as the run's, for tests/renumber_restart.sh
        if (std::getenv("BRAE_CONTROL_RENUMBER_PREF_UNMAPPED") == nullptr)
        {
            ctl.pRefCell = cellLabelToRunOrder(ctl.pRefCell);
        }
    }
    // phi: on restart READ the previously-written conservative face flux (surfaceScalarField) so the resumed run
    // continues the EXACT flux state (the >=17-digit write makes the phi write->read round-trip bit-identical) -- no
    // first-step continuity transient. The overall restart is seamless to ~1e-10 (nut re-validated at startup, like OF),
    // not literally bit-for-bit. Fresh start / no phi -> recompute from U (fvc::flux).
    SurfaceScalarField phi;
    const std::string phiPath = fieldDir + "/phi";
    if (std::filesystem::exists(phiPath))
    {
        phi = readSurfaceField(phiPath, fvp, m.nInternalFaces());
        std::printf("gpuPimpleFoam: read phi from %s (restart flux)\n", phiPath.c_str());
    }
    else
        phi = fvc::flux(U, m, g, fvp);

    // kLowReWallFunction, the atmospheric epsilon/omega wall functions and nutTabulatedWallFunction: DeviceSimpleSolver
    // sets them (updateKLowReWall, DeviceWallData::wfAtmZ0, deviceBoundaryNutTabulated), so the factory builds them here;
    // it carries nutkRoughWallFunction's history too (applyNutkRoughWall), so selectNutWall takes that one
    TurbulenceFields tf;
    {
        WallFunctionScope wallFunctions(carriesKLowRe | carriesAtmEpsilonOmega | carriesNutTabulated | carriesNutkRough
                                        | carriesWallBlending);
        tf = readTurbulenceFields(fieldDir, fvp, nC, ctl, secondName, U, nullptr, false,
                                  /*copiedKMaintained=*/true, /*useImplicitDriver=*/"gpuPimpleFoam");
    }
    startMappedFromValue<scalar>(tf.k.boundary);     // ...and the turbulence fields', until their own equations
    startMappedFromValue<scalar>(tf.eps.boundary);

    // Whether the coupled-patch flux above survives into the solver: the ctor rebuilds cyc_/ami_ phi from
    // U (right for a fresh start), so a restart has to put the stored values back over the top of it.
    const bool phiHadCoupledValues = std::filesystem::exists(phiPath);
    // PIMPLE/momentumPredictor: OF assembles UEqn either way (rAU/HbyA come from it) and only skips the
    // SOLVE. Default true, as pimpleControl's.
    {
        ctl.momentumPredictor = pimpleAlg.momentumPredictor;
        if (!ctl.momentumPredictor)
            std::printf("  PIMPLE momentumPredictor off: UEqn is assembled (rAU/HbyA) but not solved\n");
    }
    // PIMPLE loop contract (OF pimpleControl::read). Defaults are OpenFOAM's, not brae's convenience:
    // turbOnFinalIterOnly TRUE, solveFlow TRUE, SIMPLErho FALSE.
    {
        ctl.turbOnFinalIterOnly = pimpleAlg.turbOnFinalIterOnly;
        ctl.solveFlow           = pimpleAlg.solveFlow;
        ctl.simpleRho           = pimpleAlg.simpleRho;
        ctl.moveMeshOuterCorrectors = pimpleAlg.moveMeshOuterCorrectors;
        if (ctl.moveMeshOuterCorrectors)
            std::printf("  PIMPLE moveMeshOuterCorrectors on: the mesh moves before EVERY outer corrector\n");
        // dynamicFvMesh::controlledUpdate -- OF's timeControl with the "update" prefix. Read here, where
        // ctl exists, rather than beside the motion-solver parse further up.
        if (std::filesystem::exists(caseDir + "/constant/dynamicMeshDict"))
        {
            const FoamDict dmd = readDict(caseDir + "/constant/dynamicMeshDict");
            // timeControl::read (timeControl.C:118-160): an absent updateControl is `timeStep`, not `always`, and
            // timeStep's interval is a label, default 0 (every step). Defaulted to `always`, a dictionary giving
            // updateInterval 2 alone moved the mesh on every step where OpenFOAM moves it on every second.
            // CONTROL BRAE_CONTROL_UPDATE_DEFAULT_ALWAYS=1: the absent control read as `always`, as before.
            static const bool updateDefaultAlways = std::getenv("BRAE_CONTROL_UPDATE_DEFAULT_ALWAYS") != nullptr;
            ctl.meshUpdateControl = dmd.wordOr("updateControl", updateDefaultAlways ? "always" : "timeStep");
            const scalar interval = dmd.scalarOr("updateInterval", 0.0);
            ctl.meshUpdateInterval = static_cast<int>(interval);
            // Every control OpenFOAM names (timeControl.C:40-52) is read and executed by FoTimeControl but clockTime and
            // cpuTime, which fire on the machine's elapsed time and are refused by name. Before, only `always` and
            // `timeStep` moved the mesh, and any other word fell through the step's test as false: the mesh never moved
            // and nothing said so (found by the private port of #160; refused by name from #164).
            // CONTROL BRAE_CONTROL_UPDATE_CONTROL_UNCHECKED=1: no refusal, the mesh moved under always/timeStep only.
            static const bool updateControlUnchecked = std::getenv("BRAE_CONTROL_UPDATE_CONTROL_UNCHECKED") != nullptr;
            if ((meshMotion.active || vclMotion.active) && !updateControlUnchecked)
            {
                const bool labelInterval = ctl.meshUpdateControl == "timeStep" || ctl.meshUpdateControl == "writeTime"
                                        || ctl.meshUpdateControl == "outputTime";
                if (labelInterval && interval != std::floor(interval))
                {
                    throw std::runtime_error("brae: dynamicMeshDict updateInterval " + std::to_string((double)interval)
                                             + " under updateControl " + ctl.meshUpdateControl + " is not a whole number; "
                                             "OpenFOAM reads it as a label (timeControl.C:147) and stops on it.");
                }
                FoamDict updateDict = dmd;
                if (updateDefaultAlways && !dmd.found("updateControl"))
                {
                    updateDict.leaves.push_back({"updateControl", {"always"}});
                }
                const std::string why = meshTimeControl.read(updateDict, "update");
                if (!why.empty())
                {
                    throw std::runtime_error("brae: dynamicMeshDict " + why + "; refusing rather than moving the mesh on "
                                             "other steps than OpenFOAM's.");
                }
            }
            // timeControl::always(): `always`, or timeStep with an interval of at most one
            if (ctl.meshUpdateControl != "always"
                && !(ctl.meshUpdateControl == "timeStep" && ctl.meshUpdateInterval <= 1))
                std::printf("  dynamicMeshDict updateControl %s interval %g\n",
                            ctl.meshUpdateControl.c_str(), (double)interval);
        }
        if (!ctl.turbOnFinalIterOnly)
            std::printf("  PIMPLE turbOnFinalIterOnly off: turbulence corrected on EVERY outer corrector\n");
        if (!ctl.solveFlow) std::printf("  PIMPLE solveFlow off: the momentum/pressure solve is skipped\n");
        // residualControl: outer-loop convergence (readPimpleAlgorithm: each entry a field name or pattern whose
        // sub-dict carries both `tolerance` and `relTol`); the solver tests it (outerCriteriaSatisfied).
        {
            for (const PimpleAlgorithm::ResidualControl& e : pimpleAlg.residualControl)
            {
                DeviceSimpleControls::OuterResidualControl o;
                o.field  = e.field;
                o.absTol = e.absTol;
                o.relTol = e.relTol;
                ctl.outerResidualControl.push_back(o);
            }
            if (!ctl.outerResidualControl.empty())
            {
                std::printf("  PIMPLE residualControl:");
                for (const auto& o : ctl.outerResidualControl)
                    std::printf(" %s(tol=%.3g relTol=%.3g)", o.field.c_str(), (double)o.absTol, (double)o.relTol);
                std::printf("\n");
            }
        }
    }
    // PIMPLE/correctPhi: OF createDyMControls.H defaults it to mesh.dynamic(), i.e. ON whenever a motion
    // solver is active. brae mirrors that -- a case that moves its mesh and says nothing gets the
    // projection, as it does in OpenFOAM, and a case that says `correctPhi no` opts out.
    {
        ctl.correctPhi = pimpleAlg.correctPhi;
        if (ctl.correctPhi)
            std::printf("  PIMPLE correctPhi on: phi is rebuilt from Uf and projected divergence-free after each mesh move\n");
        // pcorr's and pcorrFinal's solver, preconditioner and smoother, which correctPhi announces it does not run.
        // CONTROL BRAE_CONTROL_PCORR_SOLVER_UNANNOUNCED=1: not read, no notice.
        static const bool pcorrUnannounced = std::getenv("BRAE_CONTROL_PCORR_SOLVER_UNANNOUNCED") != nullptr;
        if (ctl.correctPhi && pcorrUnannounced)
        {
            std::printf("CONTROL BRAE_CONTROL_PCORR_SOLVER_UNANNOUNCED INJECTED: pcorr's solver entries are not read\n");
        }
        else if (ctl.correctPhi)
        {
            const FoamDict* solvers = fvSolution.subDict("solvers");
            auto asked = [&](const std::string& f)
            {
                const FoamDict* s = solvers ? solvers->subDict(f) : nullptr;
                if (!s)
                {
                    return std::string();
                }
                const std::string solver = s->wordOr("solver", "");
                const FoamDict* pd = s->subDict("preconditioner");
                const std::string prec = pd ? pd->wordOr("preconditioner", "") : s->wordOr("preconditioner", "");
                const std::string smoother = s->wordOr("smoother", "");
                if (solver == "PCG" && prec == "diagonal")
                {
                    return std::string();
                }
                return "'" + solver + "'" + (prec.empty() ? std::string() : " with preconditioner '" + prec + "'")
                     + (smoother.empty() ? std::string() : " with smoother '" + smoother + "'");
            };
            ctl.pcorrAsked = asked("pcorr");
            ctl.pcorrFinalAsked = asked("pcorrFinal");
        }
    }
    // PREFLIGHT the algorithm block before anything is built. Every control brae intends to honour has
    // been read by this point, so whatever is left in PIMPLE is a control it would ignore -- and an
    // ignored algorithm control is a different algorithm, not a smaller one. See
    // preflightAlgorithmControls: this is the check that would have caught turbOnFinalIterOnly.
    preflightAlgorithmControls(fvSolution, "PIMPLE");
    // the start's geometry, against OpenFOAM's writeCellVolumes / writeCellCentres and the face weights (diagnosis)
    if (stageDumpActive())
    {
        std::vector<scalar> cx(g.C().size());
        std::vector<scalar> cy(g.C().size());
        std::vector<scalar> cz(g.C().size());
        for (std::size_t i = 0; i < g.C().size(); ++i)
        {
            cx[i] = g.C()[i].x;
            cy[i] = g.C()[i].y;
            cz[i] = g.C()[i].z;
        }
        stageDump("stage_geom_V", g.V());
        stageDump("stage_geom_Cx", cx);
        stageDump("stage_geom_Cy", cy);
        stageDump("stage_geom_Cz", cz);
        stageDump("stage_geom_magSf", g.magSf());
        stageDump("stage_geom_weights", g.weights());
    }
    tellSimpleSolverCase(true, meshMotion.active || vclMotion.active || hasACMITimeScale(m), fieldDir, ctl, secondName);
    DeviceSimpleSolver solver(m, g, fvp, U, p, phi, ctl,
                              (ctl.turbulent && !ctl.les) ? &tf.k : nullptr, (ctl.turbulent && !ctl.sa && !ctl.les) ? &tf.eps : nullptr,
                              ctl.turbulent ? &tf.nut : nullptr, ctl.lm ? &tf.ReThetat : nullptr, ctl.lm ? &tf.gammaInt : nullptr);
    // swirlFanVelocity's first calcFanJump reads p's pair as constructed: a jump cyclic's `value` from the file
    solver.setSwirlStartPressure(DeviceSimpleSolver::jumpPatchStartValues(pFd, fvp));
    // p's faces that p.relax() leaves at its blend until the next solve, and a fixedFluxPressure's `value` until the first
    solver.setHeldPressureFaces(pFd, fvp);
    solver.setDdtCorr(ddtCorrOn);

    // Maxwell viscoelastic stress: sigma is a TRANSPORTED symmTensor field with its own initial
    // condition, read here and handed to the solver as its six components -- which is how it is solved
    // (OF's fvSymmTensorMatrix is segregated too). Written back at every output time like any other
    // transported field; a restart that resumed a Newtonian sigma = 0 would be a different problem.
    std::vector<GeometricField<scalar>> sigmaComp;
    if (ctl.maxwell)
    {
        const std::string sigPath = fieldDir + "/sigma";
        if (!std::filesystem::exists(sigPath) && !std::filesystem::exists(sigPath + ".gz"))
            throw std::runtime_error(
                "brae: laminar model Maxwell needs a `sigma` field in " + fieldDir +
                ". OpenFOAM reads it MUST_READ for the same reason: the viscoelastic stress is a state "
                "variable, not something the solver can start from nothing.");
        const FieldData<symmTensor> sfd = readField<symmTensor>(sigPath);
        for (int k = 0; k < 6; ++k)
            sigmaComp.push_back(buildField<scalar>(symmTensorComponent(sfd, k), fvp, nC));
        for (GeometricField<scalar>& f : sigmaComp) f.evaluateBoundary();
        solver.setMaxwellSigma(sigmaComp, fvp, g);
    }

    // fvOptions. The momentum sources themselves live in solveMomentumPredictor, which pimpleStep already
    // calls, so this driver only ever had to READ them and hand them over -- it refused instead, which
    // cost pimpleFoam/laminar/planarPoiseuille and pimpleFoam/LES/periodicPlaneChannel.
    //
    // The TIME WINDOW: OF's cellSetOption is active only for timeStart <= t <= timeStart + duration
    // (cellSetOptionI.H:43-52), and marching a windowed source outside its window is exactly the silent
    // wrong physics the refusal existed to prevent. brae bakes every source into one set of buffers, so it cannot switch an
    // individual one on and off mid-run: a window that does not cover the whole run is refused, and one
    // that does is applied unconditionally, which is the same thing OF computes.
    FvOptionsData fvo;
    {
        std::map<std::string, std::vector<label>> fvoZones;
        {
            std::ifstream a(caseDir + "/system/fvOptions"), b(caseDir + "/constant/fvOptions");
            if (a.good() || b.good()) fvoZones = readCellZones(caseDir + "/constant/polyMesh");
        }
        fvo = readFvOptions(caseDir, fvoZones, g.V(), nC, g.C());
        // the fvOptions forms this driver is not gated on against OpenFOAM (its windows are refused below)
        for (const std::string& w : fvOptionsNotGated(fvo, "pimpleFoam", false, startTime, endTime))
            fvo.unsupported.push_back(w);
        // meanVelocityForce's constructor reads its gradient from the start's uniform/<name>Properties when the file exists
        // (meanVelocityForce.C:104-117), and correct() writes it there at every write time (:49-73, 186). brae read none and
        // started from 0: on LES/periodicHill/transient, restarted from steadyState's 1500 (gradient 65.5961), the first
        // step's Ux initial residual was 8.35e-05 against OpenFOAM's 5.71e-05, Uy and Uz agreeing to 4 digits. CONTROL
        // BRAE_CONTROL_MVF_GRADIENT_UNREAD=1: the file is not read, the gradient starts from 0, as before
        static const bool mvfGradientUnread = std::getenv("BRAE_CONTROL_MVF_GRADIENT_UNREAD") != nullptr;
        if (!mvfGradientUnread)
        {
            readMeanVelocityForceGradient(fieldDir, fvo);
        }
        if (mvfGradientUnread)
        {
            std::printf("  *** CONTROL MODE: meanVelocityForce's gradient not read from the start. This run is deliberately "
                        "wrong. ***\n");
        }
        if (!fvo.unsupported.empty())
        {
            std::string msg = "fvOptions contains source(s) brae cannot apply (they would be SILENTLY dropped -> wrong physics):";
            for (const auto& u : fvo.unsupported) msg += "\n  - " + u;
            throw std::runtime_error(msg);
        }
        for (const auto& w : fvo.windows)
            if (w.start > startTime || w.start + w.duration < endTime)
                throw std::runtime_error(
                    "fvOptions source '" + w.name + "' is active only for t in ["
                    + std::to_string(w.start) + ", " + std::to_string(w.start + w.duration)
                    + "], which does not cover this run [" + std::to_string(startTime) + ", "
                    + std::to_string(endTime) + "]. brae applies its fvOptions for the whole run, so it "
                    "would impose this source outside its window. Shorten the run to the window, or "
                    "remove timeStart/duration if the source is meant to be always on.");
    }

    if (!fvo.empty())
    {
        solver.setFvOptions(fvo);
        if (fvo.rotor.active)
            solver.setRotorDisk(buildDeviceRotorDisk(fvo.rotor, g.C(), g.Sf(), m.owner(), m.neighbour(), m.nInternalFaces()));
        std::printf("  fvOptions: %d source(s)%s%s%s%s%s%s%s\n", fvo.count, fvo.hasMomentum ? " momentum" : "",
                    fvo.porActive ? " DarcyForchheimer-porosity" : "", fvo.mvfActive ? " meanVelocityForce" : "",
                    fvo.limUActive ? " limitVelocity" : "", fvo.adActive ? " actuationDiskSource" : "",
                    fvo.rotor.active ? " rotorDiskSource" : "", fvo.vdcActive ? " velocityDampingConstraint" : "");
    }
    else std::printf("  No finite volume options present\n");

    // OF createUfIfPresent.H -- the face velocity is constructed at case setup when the mesh is dynamic,
    // before any motion. fvc::ddtCorr's Uf form needs it; without motion there is no Uf and OF uses the
    // phi.oldTime() form instead.
    if (meshMotion.active || vclMotion.active)
    {
        solver.enableUf();
        // ...and DEShybrid's width, which its momentum equation reads as the last turbulence correction left it
        solver.holdDesHybridWidth();
    }
    // ...and READ_IF_PRESENT: the start time's Uf when it has one, which a moving mesh's write carries -- correctPhi's flux after
    // the first restarted move is Sf & Uf, and ddtCorr's Uf form reads its old level. CONTROL
    // BRAE_CONTROL_MOVING_RESTART_UF_UNREAD=1: Uf interpolated from U, as before.
    if (meshMotion.active || vclMotion.active)
    {
        static const bool ufUnread = std::getenv("BRAE_CONTROL_MOVING_RESTART_UF_UNREAD") != nullptr;
        bool ufRead = false;
        const SurfaceVectorField Uf = readUfIfPresent(fieldDir, fvp, m.nInternalFaces(), SurfaceVectorField{}, &ufRead, true);
        if (ufRead && !ufUnread)
        {
            solver.setFaceVelocity(Uf, fvp);
            std::printf("  Uf read from %s/Uf\n", startStr.c_str());
        }
        // ...and the rest of a moving start as OpenFOAM reads it: meshPhi (fvMesh.C:329-350), the mesh flux the first step ages
        // into mesh.phi().oldTime() (backward's meshPhi blends it); V0 (fvMesh.C:306-325), with V00 made from it; and Uf_0
        // (readOldTimeIfPresent), the old level the first step ages into the old-old one, which backward's fvc::ddtCorr reads.
        // brae read none of them, which a restart under Euler does not use. CONTROL BRAE_CONTROL_MOVING_RESTART_LEVELS_UNREAD=1:
        // none read, as before.
        static const bool levelsUnread = std::getenv("BRAE_CONTROL_MOVING_RESTART_LEVELS_UNREAD") != nullptr;
        const auto has = [&fieldDir](const std::string& name)
        {
            return std::filesystem::exists(fieldDir + "/" + name) || std::filesystem::exists(fieldDir + "/" + name + ".gz");
        };
        if (!levelsUnread && has("meshPhi"))
        {
            const SurfaceScalarField mpf = readSurfaceField(fieldDir + "/meshPhi", fvp, m.nInternalFaces(), true);
            std::vector<scalar> flat(mpf.internal);
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                const std::vector<scalar>& b = pi < mpf.boundary.size() ? mpf.boundary[pi] : std::vector<scalar>{};
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    flat.push_back(static_cast<std::size_t>(i) < b.size() ? b[static_cast<std::size_t>(i)] : scalar(0));
                }
            }
            if (flat.size() != static_cast<std::size_t>(m.nFaces()))
            {
                throw std::runtime_error("gpuPimpleFoam: " + fieldDir + "/meshPhi holds " + std::to_string(flat.size())
                                         + " values for " + std::to_string(m.nFaces()) + " faces");
            }
            solver.setMeshPhiRead(flat);
            std::printf("  meshPhi read from %s/meshPhi\n", startStr.c_str());
        }
        if (!levelsUnread && has("V0"))
        {
            solver.setOldVolumesRead(readInternalScalarField(fieldDir + "/V0", static_cast<std::size_t>(nC)));
            std::printf("  V0 read from %s/V0\n", startStr.c_str());
        }
        if (!levelsUnread && ufRead && !ufUnread && (ddtScheme == DdtScheme::backward || ddtScheme == DdtScheme::CrankNicolson)
            && has("Uf_0"))
        {
            solver.setFaceVelocity(readSurfaceVectorField(fieldDir + "/Uf_0", fvp, m.nInternalFaces(), true), fvp, true);
            std::printf("  Uf_0 read from %s/Uf_0\n", startStr.c_str());
        }
        // ...and phi_0, which phi's constructor reads whatever the scheme and the start (createPhi.H, READ_IF_PRESENT;
        // GeometricField.C:120, 130-166) and which OpenFOAM then writes at every write, as the flux the previous step left
        // (DeviceSimpleSolver::setPhiOldCarried). CONTROL BRAE_CONTROL_MOVING_PHI0_UNCARRIED=1: kept and written whether or
        // not the start holds it.
        static const bool phi0Uncarried = std::getenv("BRAE_CONTROL_MOVING_PHI0_UNCARRIED") != nullptr;
        if (has("phi_0") || phi0Uncarried)
        {
            solver.setPhiOldCarried();
            const std::string from = has("phi_0") ? "read from " + startStr + "/phi_0"
                                                  : std::string("*** CONTROL BRAE_CONTROL_MOVING_PHI0_UNCARRIED: not in the start ***");
            std::printf("  phi_0 %s: written at every write as the flux the previous step left\n", from.c_str());
        }
        for (const char* c : {"BRAE_CONTROL_MOVING_PHI0_STATIC_RULE", "BRAE_CONTROL_MOVING_PHI0_FACE_FLUX"})
        {
            if (std::getenv(c) != nullptr)
            {
                std::printf("  *** CONTROL %s: phi_0 on this moving mesh written as before. This run is deliberately wrong. ***\n", c);
            }
        }
    }
    if (phiHadCoupledValues)
    {
        std::vector<std::pair<label, std::vector<scalar>>> ifPhi;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            if (isCoupledInterfaceType(fvp[pi].type) && !phi.boundary[pi].empty())
                ifPhi.push_back({(label)pi, phi.boundary[pi]});
        solver.setInterfacePatchFlux(ifPhi);
    }
    // uniformTotalPressure p0(t). OF samples p0_->value(t) at construction with the CURRENT
    // time and again in every updateCoeffs (uniformTotalPressureFvPatchScalarField.C:73,149),
    // so the tables are handed over before the first step and re-evaluated per step inside the
    // solver. Without this the parsed table sat unused and p0 stayed frozen at its seed --
    // measured on pimpleFoam/RAS/TJunction as inlet p FALLING 9.32 -> 8.62 where the table asks
    // for 13.09 -> 15.11, i.e. a case that runs and silently ignores the prescribed ramp.
    solver.setTimeVaryingP0(DeviceSimpleSolver::collectTimeVaryingP0(pFd, fvp));
    solver.setPTables(std::move(pTables));
    // fanPressure: the curve lives in the case (often an external file), so it is read here rather than in
    // the field parser, which has no case directory. Empty for every case that has no fan patch.
    {
        std::vector<DeviceSimpleSolver::FanPressure> fans = collectFanPressure(caseDir, fieldDir, fvp);
        if (!fans.empty())
            std::printf("  fanPressure: %zu patch(es), fan curve with %zu points\n",
                        fans.size(), fans.front().curve.size());
        solver.setFanPressure(std::move(fans));
    }
    {
        // fixedMean on a turbulence field is refused (collectFixedMean), on the fields the model READS and no others:
        // OpenFOAM's model opens only its own (nut for an algebraic LES, eddyViscosity.C:64-67; nuTilda and nut for
        // Spalart-Allmaras; k, its second field and nut for the two-equation models), so a laminar case's leftover 0/k,
        // or an omega beside a kEpsilon, cannot stop it -- and was read, and could stop brae, here.
        std::vector<std::string> modelRead;
        if (ctl.turbulent && ctl.les)
        {
            modelRead = {"nut"};
        }
        else if (ctl.turbulent && ctl.sa)
        {
            modelRead = {"nuTilda", "nut"};
        }
        else if (ctl.turbulent)
        {
            modelRead = {"k", secondName, "nut"};
        }
        std::vector<DeviceSimpleSolver::FixedMean> fm =
            collectFixedMean(fieldDir, fvp, modelRead);   // U's: updateFixedMeanU
        if (!fm.empty()) std::printf("  fixedMean: %zu pressure patch(es)\n", fm.size());
        solver.setFixedMean(std::move(fm));
    }
    solver.setTime(startTime);   // seed p0 at the START time, as OF's constructor does
    // OF re-evaluates the turbulent-inlet BCs every updateCoeffs; give the solver the per-face masks so it
    // refreshes them each iteration instead of freezing the set-up value.
    solver.setTurbulentInlets(tf.turbInletMasks.tiMask, tf.turbInletMasks.tiIntensity,
                              tf.turbInletMasks.mlMask, tf.turbInletMasks.mlLength,
                                  tf.turbInletMasks.mlCmu);
    solver.setDdtScheme(ddtScheme, ddtOcCoeff);
    // an advective U patch forms its coefficients by the scheme U's own name looks up -- mesh.ddtScheme("U"), not the
    // ddt(U) the momentum equation's term asks for (advectiveFvPatchField.C:180-183) -- so it is resolved apart. On a moving
    // mesh the flux it reads and its patch geometry move with the mesh, which is not ported: refused by name
    if (solver.hasAdvective())
    {
        if (meshMotion.active || vclMotion.active)
        {
            throw std::runtime_error("brae: an advective U patch on a moving mesh is not ported (the flux it reads and its "
                                     "patch geometry move with the mesh). Refusing rather than running it on the static "
                                     "form.");
        }
        // CONTROL BRAE_CONTROL_ADVECTIVE_DDT_DEFAULT=1: the default entry, whatever U's name finds
        static const bool advDdtDefault = std::getenv("BRAE_CONTROL_ADVECTIVE_DDT_DEFAULT") != nullptr;
        const std::string advDdt = ddtSchemeFor(caseDir, advDdtDefault ? "default" : "U");
        solver.setAdvectiveDdtScheme(advDdt);
        std::printf("  advective U patch(es): ddt scheme `%s` (the entry `U` looks up)\n", advDdt.c_str());
    }
    // uniformDensityHydrostaticPressure and rotatingTotalPressure p patches: the device holds the values (the rotation)
    // the classes formed on the face centres the mesh starts with, where OpenFOAM's updateCoeffs reads patch().Cf() as it
    // moves (uniformDensityHydrostaticPressureFvPatchScalarField.C:126-142, rotatingTotalPressureFvPatchScalarField.C:
    // 108-119). Refused by name on a moving mesh
    if (meshMotion.active || vclMotion.active)
    {
        for (const auto& b : p.boundary)
        {
            if (dynamic_cast<const UniformDensityHydrostaticPressurePatchField*>(b.get()))
            {
                throw std::runtime_error("brae: a uniformDensityHydrostaticPressure p patch on a moving mesh is not ported "
                                         "(its values are formed once, on the face centres the mesh starts with).");
            }
            if (dynamic_cast<const RotatingTotalPressurePatchField*>(b.get()))
            {
                throw std::runtime_error("brae: a rotatingTotalPressure p patch on a moving mesh is not ported (its "
                                         "rotation is formed on the face centres the mesh starts with).");
            }
            // ...and syringePressure's and plenumPressure's state, integrated from phi's patch values, which on a moving
            // mesh are the flux relative to the faces (fvc::makeRelative) at one point of the step and absolute at
            // another: not verified, refused by name
            if (dynamic_cast<const SyringePressurePatchField*>(b.get())
                || dynamic_cast<const PlenumPressurePatchField*>(b.get()))
            {
                throw std::runtime_error("brae: a syringePressure or plenumPressure p patch on a moving mesh is not "
                                         "ported (its state is integrated from phi, whose relative form on a moving mesh "
                                         "is not verified here).");
            }
        }
    }
    // turbulentDigitalFilterInlet U patches: FSM's correlation coefficients follow deltaT under adjustTimeStep; the digital
    // filter's do not, which OpenFOAM's constructor warns about and runs (turbulentDigitalFilterInletFvPatchField.C:277-283).
    // On a moving mesh the patch the box was built on moves: not ported, refused by name
    if (solver.hasDfmInlet())
    {
        if (meshMotion.active || vclMotion.active)
        {
            throw std::runtime_error("brae: a turbulentDigitalFilterInlet U patch on a moving mesh is not ported (its "
                                     "virtual plane and AMI are built once on the patch as it is).");
        }
        solver.setDfmAdjustTimeStep(clock.has_value());
        if (clock.has_value())
        {
            std::printf("  NOTICE turbulentDigitalFilterInlet: under adjustTimeStep the digital filter keeps the kernels of "
                        "its first step; OpenFOAM warns \"Varying time-step computations are not supported by the digital "
                        "filter method\" and runs the same (the forward-stepwise method recomputes its coefficients)\n");
        }
    }
    // CrankNicolson RESTART: if the previous run wrote the ddt0 fields (present in the restart time dir), reload them and
    // prime the time state so the FIRST resumed step is full CN using the exact stored old ddt -> seamless (like OF's
    // DDt0Field). Fresh start / no ddt0 file -> ddt0 stays 0 and the first step Euler-bootstraps, exactly as before.
    if (ddtScheme == DdtScheme::CrankNicolson && std::filesystem::exists(fieldDir + "/ddt0(U)")) {
        solver.setUddt0(buildField<vector>(readField<vector>(fieldDir + "/ddt0(U)"), fvp, nC).internal);
        if (ctl.turbulent && !ctl.les) {
            const std::string kn = ctl.sa ? "nuTilda" : "k";
            if (std::filesystem::exists(fieldDir + "/ddt0(" + kn + ")"))
                solver.setKddt0(buildField<scalar>(readField<scalar>(fieldDir + "/ddt0(" + kn + ")"), fvp, nC).internal);
            if (!ctl.sa && std::filesystem::exists(fieldDir + "/ddt0(" + secondName + ")"))
                solver.setE2ddt0(buildField<scalar>(readField<scalar>(fieldDir + "/ddt0(" + secondName + ")"), fvp, nC).internal);
            if (ctl.lm) {
                if (std::filesystem::exists(fieldDir + "/ddt0(ReThetat)")) solver.setReThetatddt0(buildField<scalar>(readField<scalar>(fieldDir + "/ddt0(ReThetat)"), fvp, nC).internal);
                if (std::filesystem::exists(fieldDir + "/ddt0(gammaInt)")) solver.setGammaIntddt0(buildField<scalar>(readField<scalar>(fieldDir + "/ddt0(gammaInt)"), fvp, nC).internal);
            }
        }
        // deltaT0 at the first restarted step is Time's deltaTSave_: controlDict's deltaT, or uniform/time's under
        // adjustTimeStep (Time.C:196, 294-299, 1059)
        solver.setCnRestart(clock ? clock->deltaT() : deltaT);
        std::printf("gpuPimpleFoam: read CrankNicolson ddt0 from %s (seamless CN restart)\n", fieldDir.c_str());
    }
    // backward RESTART. The first restarted step's time index is 2 or more, so backwardDdtScheme takes its full form there
    // (deltaT0_(vf) is GREAT only while timeIndex < 2, backwardDdtScheme.C:62-71), with the old-old levels OpenFOAM read:
    // <field>_0 from the start directory, or copies of the fields as read without it (DeviceSimpleSolver::setOldLevelsRestart).
    // brae took Euler's form on that step with no ddtCorr: 0.32 (U) from OpenFOAM's continuous run at the first restarted
    // step of pimpleFoam/RAS/pitzDaily, from OpenFOAM's own write as from brae's (Arrhenius 5811282). A start whose index is 0
    // (no uniform/time) is a cold start for OpenFOAM too, and is left to the first-step bootstrap.
    // ...and the same for CrankNicolson, whose fvmDdt asks for the old-old level unconditionally, when the start carries its
    // state (ddt0(U)): OpenFOAM then evaluates ddt0 on the first restarted step from the levels it read. Without ddt0(U) the
    // DDt0Fields are created zero on that step (CrankNicolsonDdtScheme::ddt0_) and the restart is a cold CrankNicolson start.
    // CONTROL BRAE_CONTROL_BACKWARD_NO_OLD_READ=1 (either scheme): no old levels and no deltaT0, as before
    {
        const long firstIndex = clock ? static_cast<long>(clock->startTimeIndex()) : startIndex;
        static const bool noOldRead = std::getenv("BRAE_CONTROL_BACKWARD_NO_OLD_READ") != nullptr;
        const auto present = [&fieldDir](const std::string& name)
        {
            const std::string path = fieldDir + "/" + name;
            return std::filesystem::exists(path) || std::filesystem::exists(path + ".gz");
        };
        const bool cnState = ddtScheme == DdtScheme::CrankNicolson && present("ddt0(U)");
        if ((ddtScheme == DdtScheme::backward || cnState) && firstIndex >= 1 && !noOldRead)
        {
            // the levels carried across, and a refusal for any other: OpenFOAM's first restarted step reads every <field>_0 in
            // the start (a tracer's, kOmegaSSTLM's, sigma's, a moving mesh's Uf_0), and brae would run those from copies
            std::set<std::string> carried = {"U_0", "phi_0"};
            if (meshMotion.active || vclMotion.active)
            {
                carried.insert("Uf_0");   // read beside Uf (above)
                if (cnState)
                {
                    carried.insert("meshPhiCN_0");   // CrankNicolson's mesh-flux DDt0Field, read below
                }
            }
            const std::string turbName = ctl.sa ? std::string("nuTilda") : std::string("k");
            const bool turbLevels = ctl.turbulent && !ctl.les;
            if (turbLevels)
            {
                carried.insert(turbName + "_0");
                if (!ctl.sa)
                {
                    carried.insert(secondName + "_0");
                }
            }
            std::vector<std::string> uncarried;
            for (const auto& e : std::filesystem::directory_iterator(fieldDir))
            {
                std::string n = e.path().filename().string();
                if (n.size() > 3 && n.compare(n.size() - 3, 3, ".gz") == 0)
                {
                    n.resize(n.size() - 3);
                }
                if (n.size() > 2 && n.compare(n.size() - 2, 2, "_0") == 0 && !carried.count(n))
                {
                    uncarried.push_back(n);
                }
            }
            if (!uncarried.empty())
            {
                std::string names;
                for (const std::string& n : uncarried)
                {
                    names += (names.empty() ? "" : ", ") + n;
                }
                throw std::runtime_error("gpuPimpleFoam: the start " + fieldDir + " holds " + names + ", the old time level of a "
                                         "field brae does not carry across a backward restart; OpenFOAM's first restarted step "
                                         "reads it");
            }
            DeviceSimpleSolver::OldLevelsRestart r;
            std::string read;
            if (present("U_0"))
            {
                const FieldData<vector> U0d = readField<vector>(fieldDir + "/U_0");
                // U_0 carries U's patch types, fixedMeanOutletInlet's among them (U's own build above)
                GeometricField<vector> U0f = [&]()
                {
                    GenericUpdateScope carried(carriesFixedMeanOutletInlet | carriesFixedShearStress
                                               | carriesFluxCorrectedVelocity | carriesRotatingPiov | carriesPressurePIDControl
                                               | (swirlCarried ? carriesSwirlFanVelocity : 0u) | carriesActiveBaffle);
                    return buildField<vector>(U0d, fvp, nC);
                }();
                r.U0 = U0f.internal;
                // ...and its patch values, which the old-old level is at the first restarted step: on every face under
                // backward and CrankNicolson (their fvc::ddtCorr), else on an advective patch. They are what OpenFOAM's constructors leave: a
                // patch that writes a value keeps the file's; wedge (value NO_READ, then evaluate: wedgeFvPatchField.C:80-93),
                // symmetry, symmetryPlane, slip (basicSymmetryFvPatchField.C:62-67) and zeroGradient (NO_READ, then
                // extrapolateInternal: zeroGradientFvPatchField.C:53-55) take theirs from U_0's cells. brae builds those
                // classes without values (zeros), so they are evaluated here. Measured on a static movingCone under backward
                // restarted from its third step: 7.3e-7 of p unevaluated, against 4.9e-10 for OpenFOAM's own restart from
                // brae's write. CONTROL BRAE_CONTROL_RESTART_U0_BOUNDARY_UNEVALUATED=1: left as built.
                if (solver.hasAdvective() || solver.twoOldLevels())
                {
                    static const bool unevaluated = std::getenv("BRAE_CONTROL_RESTART_U0_BOUNDARY_UNEVALUATED") != nullptr;
                    if (!unevaluated)
                    {
                        U0f.evaluateBoundaryWhere(
                            [&](std::size_t pi)
                            {
                                const PatchFieldData<vector>* d = findPatchEntry(U0d, fvp[pi]);
                                const std::string& t = d ? d->type : fvp[pi].type;
                                return t == "wedge"
                                    || t == "symmetry"
                                    || t == "symmetryPlane"
                                    || t == "slip"
                                    || t == "zeroGradient";
                            });
                    }
                    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                    {
                        if (isCoupledInterfaceType(fvp[pi].type))
                        {
                            continue;
                        }
                        const std::vector<vector>& v = U0f.boundary[pi]->value();
                        for (label i = 0; i < fvp[pi].size; ++i)
                        {
                            r.U0Boundary.push_back(static_cast<std::size_t>(i) < v.size() ? v[static_cast<std::size_t>(i)]
                                                                                           : vector{0, 0, 0});
                        }
                    }
                }
                read += " U_0";
            }
            if (present("phi_0"))
            {
                const SurfaceScalarField phi0 = readSurfaceField(fieldDir + "/phi_0", fvp, m.nInternalFaces(), true);
                r.phi0Internal = phi0.internal;
                for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                {
                    if (!isCoupledInterfaceType(fvp[pi].type) && pi < phi0.boundary.size())
                    {
                        r.phi0Boundary.insert(r.phi0Boundary.end(), phi0.boundary[pi].begin(), phi0.boundary[pi].end());
                    }
                    else if (pi < phi0.boundary.size() && !phi0.boundary[pi].empty())
                    {
                        r.phi0Interface.push_back({static_cast<label>(pi), phi0.boundary[pi]});
                    }
                }
                read += " phi_0";
            }
            if (turbLevels && present(turbName + "_0"))
            {
                // k_0 carries k's patch types, copiedFixedValue's among them (readTurbulenceFields)
                GenericUpdateScope carried(carriesCopiedFixedValue);
                r.k0 = buildField<scalar>(readField<scalar>(fieldDir + "/" + turbName + "_0"), fvp, nC).internal;
                read += " " + turbName + "_0";
            }
            if (turbLevels && !ctl.sa && present(secondName + "_0"))
            {
                r.e20 = buildField<scalar>(readField<scalar>(fieldDir + "/" + secondName + "_0"), fvp, nC).internal;
                read += " " + secondName + "_0";
            }
            // runTime.deltaT0() at the first restarted step: deltaTSave_, which is controlDict's deltaT, or uniform/time's deltaT
            // under adjustTimeStep (Time.C:196, 294-299, 1059); the deltaT0 uniform/time holds is overwritten before it is read
            r.deltaT0 = clock ? clock->deltaT() : deltaT;
            r.startIndex = firstIndex;
            // CONTROL BRAE_CONTROL_BACKWARD_RESTART_DELTAT0_STORED=1: uniform/time's deltaT0, which Time::operator++ overwrites
            static const bool storedDeltaT0 = std::getenv("BRAE_CONTROL_BACKWARD_RESTART_DELTAT0_STORED") != nullptr;
            if (storedDeltaT0 && (std::filesystem::exists(fieldDir + "/uniform/time")
                                  || std::filesystem::exists(fieldDir + "/uniform/time.gz")))
            {
                std::printf("  *** CONTROL MODE: the restart's deltaT0 from uniform/time. This run is deliberately wrong. ***\n");
                r.deltaT0 = readDict(fieldDir + "/uniform/time").scalarOr("deltaT0", r.deltaT0);
            }
            solver.setOldLevelsRestart(r);
            // CrankNicolson's ddtCorr fields, read as a pair (OpenFOAM writes them together): a field read so is evaluated on
            // the first restarted step with both coefficients 1 + ocCoeff (DeviceSimpleSolver::setCnCorrRestart)
            static const bool cnNoCorrRestart = std::getenv("BRAE_CONTROL_CN_NO_CORR_RESTART") != nullptr;
            // ...on a moving mesh ddtCorrDdt0(U) and ddtCorrDdt0(Uf), the face velocity's (fvcDdtUfCorr)
            const bool cnMoving = meshMotion.active || vclMotion.active;
            const std::string cnFlux = cnMoving ? "ddtCorrDdt0(Uf)" : "ddtCorrDdt0(phi)";
            if (cnState && !cnNoCorrRestart)
            {
                const bool hasU = present("ddtCorrDdt0(U)");
                const bool hasPhi = present(cnFlux);
                if (hasU != hasPhi)
                {
                    throw std::runtime_error("gpuPimpleFoam: the start " + fieldDir + " holds " +
                                             (hasU ? "ddtCorrDdt0(U) without " + cnFlux : cnFlux + " without ddtCorrDdt0(U)") +
                                             "; OpenFOAM writes them together");
                }
                if (present(cnMoving ? "ddtCorrDdt0(phi)" : "ddtCorrDdt0(Uf)"))
                {
                    throw std::runtime_error("gpuPimpleFoam: the start " + fieldDir + " holds "
                                             + std::string(cnMoving ? "ddtCorrDdt0(phi)" : "ddtCorrDdt0(Uf)")
                                             + ", which OpenFOAM's CrankNicolson writes on a "
                                             + std::string(cnMoving ? "static" : "moving") + " mesh; this one is "
                                             + std::string(cnMoving ? "moving" : "static"));
                }
                if (hasU)
                {
                    const FieldData<vector> fdU = readField<vector>(fieldDir + "/ddtCorrDdt0(U)");
                    GeometricField<vector> fU = buildField<vector>(fdU, fvp, nC);
                    const std::vector<vector> cells = fU.internal;
                    // A constraint patch (wedge, symmetry, symmetryPlane) is written without a value and evaluated from the
                    // field's cells by its constructor (wedgeFvPatchField.C:80-93, basicSymmetryFvPatchField.C:62-67), as U_0's
                    // are above; fvc::ddtCorr's interpolate reads it on the patch's faces, whose coupling coefficient a
                    // constraint patch does not zero (ddtScheme.C:173-185). brae took zeros there. CONTROL
                    // BRAE_CONTROL_CN_RESTART_DDT0_BOUNDARY_UNEVALUATED=1: zeros, as before.
                    static const bool ddt0Unevaluated =
                        std::getenv("BRAE_CONTROL_CN_RESTART_DDT0_BOUNDARY_UNEVALUATED") != nullptr;
                    const auto evaluatedOnRead = [&fvp](std::size_t pi)
                    {
                        const std::string& t = fvp[pi].type;
                        return t == "wedge"
                            || t == "symmetry"
                            || t == "symmetryPlane";
                    };
                    if (!ddt0Unevaluated)
                    {
                        fU.evaluateBoundaryWhere(evaluatedOnRead);
                    }
                    std::vector<vector> bnd;
                    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                    {
                        if (isCoupledInterfaceType(fvp[pi].type))
                        {
                            continue;
                        }
                        const std::size_t n = static_cast<std::size_t>(fvp[pi].size);
                        const PatchFieldData<vector>* pd = nullptr;
                        for (const auto& b : fdU.boundary)
                        {
                            if (b.name == fvp[pi].name)
                            {
                                pd = &b;
                            }
                        }
                        if ((!pd || !pd->hasValue) && !ddt0Unevaluated && evaluatedOnRead(pi))
                        {
                            const std::vector<vector>& v = fU.boundary[pi]->value();
                            if (v.size() != n)
                            {
                                throw std::runtime_error("gpuPimpleFoam: ddtCorrDdt0(U)'s " + fvp[pi].type + " patch "
                                                         + fvp[pi].name + " evaluated to " + std::to_string(v.size())
                                                         + " values for " + std::to_string(n) + " faces");
                            }
                            bnd.insert(bnd.end(), v.begin(), v.end());
                        }
                        else if (!pd || !pd->hasValue)
                        {
                            bnd.insert(bnd.end(), n, vector{0, 0, 0});
                        }
                        else if (pd->valueUniform)
                        {
                            bnd.insert(bnd.end(), n, pd->uniformValue);
                        }
                        else if (pd->values.size() == n)
                        {
                            bnd.insert(bnd.end(), pd->values.begin(), pd->values.end());
                        }
                        else
                        {
                            throw std::runtime_error("gpuPimpleFoam: ddtCorrDdt0(U)'s patch " + fvp[pi].name + " has " +
                                                     std::to_string(pd->values.size()) + " values for " + std::to_string(n) +
                                                     " faces");
                        }
                    }
                    if (cnMoving)
                    {
                        // its pair values too: a file without them is refused by name (the reader; brae's writes before
                        // the pair's were carried lack them)
                        const SurfaceVectorField dUf = readSurfaceVectorField(fieldDir + "/ddtCorrDdt0(Uf)", fvp,
                                                                              m.nInternalFaces(),
                                                                              !std::getenv("BRAE_CONTROL_CN_RESTART_PAIR_DUFDT0_ZERO"));
                        solver.setCnCorrUfRestart(cells, bnd, dUf, fvp, firstIndex);
                        std::printf("gpuPimpleFoam: CrankNicolson restart: read ddtCorrDdt0(U) and ddtCorrDdt0(Uf)\n");
                    }
                    else
                    {
                        const SurfaceScalarField dphi = readSurfaceField(fieldDir + "/ddtCorrDdt0(phi)", fvp, m.nInternalFaces(), true);
                        std::vector<scalar> dphiBnd;
                        std::vector<std::pair<label, std::vector<scalar>>> dphiIf;
                        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                        {
                            if (!isCoupledInterfaceType(fvp[pi].type) && pi < dphi.boundary.size())
                            {
                                dphiBnd.insert(dphiBnd.end(), dphi.boundary[pi].begin(), dphi.boundary[pi].end());
                            }
                            else if (pi < dphi.boundary.size() && !dphi.boundary[pi].empty())
                            {
                                dphiIf.push_back({static_cast<label>(pi), dphi.boundary[pi]});
                            }
                        }
                        solver.setCnCorrRestart(cells, bnd, dphi.internal, dphiBnd, dphiIf, firstIndex);
                        std::printf("gpuPimpleFoam: CrankNicolson restart: read ddtCorrDdt0(U) and ddtCorrDdt0(phi)\n");
                    }
                }
            }
            // CrankNicolson's mesh-flux DDt0Field on a moving mesh (CrankNicolsonDdtScheme::meshPhi), read so with
            // startTimeIndex -2 and evaluated at the first restarted step (DeviceSimpleSolver::schemeMeshPhi)
            if (cnState && cnMoving && !cnNoCorrRestart && present("meshPhiCN_0"))
            {
                const SurfaceScalarField mpf = readSurfaceField(fieldDir + "/meshPhiCN_0", fvp, m.nInternalFaces(), true);
                std::vector<scalar> flat(mpf.internal);
                for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                {
                    const std::vector<scalar>& b = pi < mpf.boundary.size() ? mpf.boundary[pi] : std::vector<scalar>{};
                    for (label i = 0; i < fvp[pi].size; ++i)
                    {
                        flat.push_back(static_cast<std::size_t>(i) < b.size() ? b[static_cast<std::size_t>(i)] : scalar(0));
                    }
                }
                if (flat.size() != static_cast<std::size_t>(m.nFaces()))
                {
                    throw std::runtime_error("gpuPimpleFoam: " + fieldDir + "/meshPhiCN_0 holds " + std::to_string(flat.size())
                                             + " values for " + std::to_string(m.nFaces()) + " faces");
                }
                solver.setCnMeshPhi0Read(flat, firstIndex);
                std::printf("gpuPimpleFoam: CrankNicolson restart: read meshPhiCN_0\n");
            }
            std::printf("gpuPimpleFoam: %s restart at time index %ld: old-old levels from%s%s, deltaT0 %g\n",
                        cnState ? "CrankNicolson" : "backward", firstIndex,
                        read.empty() ? " the fields as read" : read.c_str(), read.empty() ? "" : " (the rest copies of the fields)",
                        static_cast<double>(r.deltaT0));
        }
    }
    // codedFixedValue / codedMixed on U / p / turbulence scalars -> NVRTC device kernel per coded patch (compiled once;
    // applied each step in the momentum predictor). Runs fully on the GPU -- no host-side per-step BC evaluation.
    setupCodedBCs(solver, fieldDir, fvp, ctl, secondName, "gpuPimpleFoam");
    setupExprBCs(solver, fieldDir, fvp, ctl, secondName, "gpuPimpleFoam");

    std::printf("gpuPimpleFoam: deltaT=%g endTime=%g ddt=%s nOuterCorrectors=%d nCorrectors=%d nNonOrth=%d nu=%g "
                "turbulence=%s nCells=%d\n\n",
                (double)deltaT, (double)endTime, ddtScheme == DdtScheme::backward ? "backward" : ddtScheme == DdtScheme::CrankNicolson ? "CrankNicolson" : "Euler",
                nOuter, nCorr, nNonOrth, (double)nu,
                !ctl.turbulent ? "laminar" : ctl.les ? "Smagorinsky (LES)" : ctl.iddes ? (ctl.sst ? "kOmegaSSTIDDES" : "SpalartAllmarasIDDES") : ctl.sa ? "SpalartAllmaras" : ctl.sst ? (ctl.lm ? "kOmegaSSTLM" : "kOmegaSST") : "kEpsilon",
                nC);

    // ---- write cadence (Foam::Time: writeControl timeStep|runTime + writeInterval + purgeWrite FIFO) ----

    // Write cadence from Time's WriteControl, as OF does (TimeIO.C:277). This driver's own
    // isWriteTime lambda was measured identical to the shared one over 8 controlDict cases x 40
    // steps -- including runTime float accumulation and a non-zero-startTime restart -- before
    // being removed. Unlike its startFrom copy, which had silently lost `firstTime`.
    // Everything a functionObject can need already exists at this point in this driver, so the registry
    // is populated immediately. The lookups still happen on first execute() -- that indirection is what
    // lets the steady drivers build Time at start-up, and costs nothing here.
    ObjectRegistry timeRegistry;
    timeRegistry.store("mesh", &m);
    timeRegistry.store("geometry", &g);
    timeRegistry.store("patches", &fvp);
    timeRegistry.store("solver", &solver);

    // OF points0: transformed absolutely each step; constant/polyMesh's whatever time the run starts from (points0IO without a
    // points0 file). CONTROL BRAE_CONTROL_SOLID_BODY_POINTS0_FROM_START=1: the start's points instead (a restart's written ones).
    static const bool points0FromStart = std::getenv("BRAE_CONTROL_SOLID_BODY_POINTS0_FROM_START") != nullptr;
    if (points0FromStart)
    {
        std::printf("  *** CONTROL BRAE_CONTROL_SOLID_BODY_POINTS0_FROM_START: points0 the start's points. This run is "
                    "deliberately wrong. ***\n");
    }
    const std::vector<vector> points0 = points0FromStart ? m.points() : constantPoints;
    std::vector<label> movingPts;                     // empty => whole mesh (OF moveAllCells_)
    if (meshMotion.active)
    {
        const auto zones = readCellZones(caseDir + "/constant/polyMesh");
        const auto it = zones.find(meshMotion.cellZone);
        if (it == zones.end())
            throw std::runtime_error("brae: dynamicMeshDict cellZone '" + meshMotion.cellZone +
                "' is not in constant/polyMesh/cellZones; brae will not guess which cells move.");
        movingPts = movingPointIDs(m, it->second);
        std::printf("  mesh motion: %zu of %d points move (cellZone '%s', %zu cells)\n",
                    movingPts.size(), (int)m.nPoints(), meshMotion.cellZone.c_str(), it->second.size());
    }
    // velocityComponentLaplacian state: the cell field being solved (its previous solution is the next
    // solve's initial guess, as OF's cellMotionU_ is) and the cell->point weights, which are pure
    // geometry and therefore rebuilt after every move.
    GeometricField<scalar> cellMotionU;
    VolPointInterpolation vpi;
    std::vector<std::pair<label, scalar>> vclConstraints;
    std::unique_ptr<PimpleVclMotion> vclSolver;
    // a moving body's faces for its load on the device (DeviceSimpleSolver::bodyForcePatchSums), kept across updates
    DeviceForceFaces bodyFaces;
    std::vector<label> bodySelected;
    if (vclMotion.active)
    {
        const std::string mpPath = fieldDir + "/" + vclMotion.fieldName;
        if (!std::filesystem::exists(mpPath) && !std::filesystem::exists(mpPath + ".gz"))
            throw std::runtime_error(
                std::string("brae: ") + (vclMotion.solver.empty() ? "velocityComponentLaplacian" : vclMotion.solver) +
                " needs the point-motion field '" + vclMotion.fieldName +
                "' in " + fieldDir + " -- it carries the prescribed wall motion, which is the whole "
                "boundary condition of the motion equation.");
        // the driver's own copy's state, built for its control arm only: its builders refuse every point condition but
        // fixedValue, uniformFixedValue, slip/symmetry/zeroGradient and empty by name, which stopped the shared solver's
        // timeVaryingUniformFixedValue and zeroFixedValue before it ran (tests/bc_rows/rows_point.py)
        static const bool ownMotion = std::getenv("BRAE_CONTROL_VCL_MOTION_OWN") != nullptr;
        if (ownMotion && vclMotion.displacementForm)
        {
            throw std::runtime_error("brae: BRAE_CONTROL_VCL_MOTION_OWN runs the driver's own velocityComponentLaplacian, "
                                     "which is not a displacement solver; " + vclMotion.solver + " runs the shared port "
                                     "alone.");
        }
        if (ownMotion && vclMotion.vectorForm)
        {
            throw std::runtime_error("brae: BRAE_CONTROL_VCL_MOTION_OWN runs the driver's own velocityComponentLaplacian, "
                                     "which has no vector form; velocityLaplacian runs the shared port alone.");
        }
        if (ownMotion)
        {
            const FieldData<scalar> pmFd = readField<scalar>(mpPath);
            cellMotionU = buildCellMotionField(pmFd, fvp, nC);
            vclConstraints = pointMotionConstraints(m, fvp, pmFd);
        }
        vpi.build(m, g, fvp);
        // The motion itself is the shared port of OpenFOAM's solver (fvMotionSolver/.../componentVelocity/laplacian, gated
        // against OpenFOAM on movingCone by tests/rho_central_moving_vs_openfoam.sh): cellMotionU<c> solved with the case's
        // own fvSolution entry and laplacian scheme, cellMotion's face average of the point field, the point patches written
        // back in patch order, twoDCorrectPoints on a wedge. This driver ran a copy of its own (velocity_component_laplacian.cuh)
        // that solved at a fixed tolerance 1e-9 whatever the entry said, and never put a wedge's points back on its planes.
        // MEASURED (pimpleFoam/laminar/movingCone staged under kOmegaSST, every laplacian uncorrected, every solve at 1e-12):
        // with the driver's copy the moved points were 9.4e-09 from OpenFOAM's after the first step (it moves 5e-06) and
        // meshPhi 1.9e-03 of its scale; with this one 1.7e-18 and 2.1e-13 (Arrhenius 6036789); see
        // tests/pimple_moving_mesh_motion_vs_openfoam.sh. CONTROL BRAE_CONTROL_VCL_MOTION_OWN=1: the driver's own copy, as before.
        if (!ownMotion)
        {
            vclSolver = std::make_unique<PimpleVclMotion>(caseDir, fieldDir, m, g, fvp);
        }
        if (vclMotion.displacementForm)
        {
            // sixDoFRigidBodyMotionSolver.C:116-149 writes motionScale into the start time at its construction
            vclSolver->writeConstructionFields(fieldDir, startStr, std::max(controlDict.intOr("writePrecision", 6), 1), fvp);
            std::printf("  mesh motion: %s%s\n", vclMotion.solver.c_str(),
                        vclSolver->needsBodyLoad() ? ", the body's load one reduction on the device per update" : "");
        }
        else if (vclMotion.vectorForm)
        {
            std::printf("  mesh motion: velocityLaplacian\n");
        }
        else
        {
            std::printf("  mesh motion: velocityComponentLaplacian, component %c, diffusivity (%g %g %g)\n",
                        "xyz"[vclMotion.cmpt], vclMotion.diffusivity.x, vclMotion.diffusivity.y,
                        vclMotion.diffusivity.z);
        }
    }
    std::vector<char> mwvPatch(fvp.size(), 0);
    if (meshMotion.active || vclMotion.active)
    {
        // OF's boundaryField keys are keyTypes: a literal name, or a REGEX. The field reader already
        // resolves them that way, so U's patch fields are built correctly -- but this detection compared
        // the dictionary key to the patch name as a plain string, so a case that groups its patches
        //     "(RUBLADE.*|RUHUB)" { type movingWallVelocity; ... }
        // had the right boundary condition on the field and no moving-wall velocity assigned to it.
        // On RAS/axialTurbine that left the rotating runner's blade and hub walls carrying exactly zero
        // flux where OpenFOAM carries +-5e-05 per face, and it is invisible from the outside: the patch
        // type in the written output is right, because the FIELD was right all along.
        //
        // Same rule as FoamDict's lookup: a literal match wins, otherwise the LAST matching regex.
        const FieldData<vector> uFdM = readField<vector>(fieldDir + "/U");
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            const std::string* hit = nullptr;
            for (const auto& b : uFdM.boundary)
                if (b.name == fvp[pi].name) { hit = &b.type; break; }      // literal wins
            if (!hit)
                for (const auto& b : uFdM.boundary)
                {
                    try
                    {
                        if (compileFoamRegex(b.name).match(fvp[pi].name)) hit = &b.type;
                    }
                    catch (const std::exception&) {}                     // a name that is not a regex
                }
            if (hit && *hit == "movingWallVelocity") mwvPatch[pi] = 1;
        }
        std::printf("  mesh motion: solidBody on cellZone '%s'\n", meshMotion.cellZone.c_str());
    }

    std::vector<ScalarTransportFO*> scalarTransports;
    std::vector<std::pair<std::string, FunctionObjectList::Factory>> foTypes;
    foTypes.emplace_back(
        "scalarTransport",
        [&](const std::string& foName, const FoamDict& fd) -> std::unique_ptr<FunctionObject>
        {
            // tracer::parseTracerSpec, the builder the OF-mirror's tracer shares (scalar_transport_spec.cuh): a
            // non-constant D, a scheme or gradient the tracer does not carry, or a solver brae has not ported is
            // declined by name, and the tracer is not solved
            tracer::TracerSpec spec;
            if (!tracer::parseTracerSpec(foName, fd, caseDir, fvSolution, spec))
            {
                return nullptr;
            }
            const std::string fieldPath = fieldDir + "/" + spec.field;
            auto fo = std::make_unique<ScalarTransportFO>(std::move(spec), fieldPath, caseDir, timeRegistry);
            scalarTransports.push_back(fo.get());
            return fo;
        });
    // OF functionObjects::forces and ::forceCoeffs (forces_fo.cuh): run every step their controls select, written under
    // postProcessing/ as OpenFOAM writes them
    const ForcesContext forcesCtx = forcesContext(caseDir, timeRegistry, controlDict);
    foTypes.emplace_back(
        "forces",
        [&](const std::string& foName, const FoamDict& fd) -> std::unique_ptr<FunctionObject>
        {
            return ForcesFO::make(foName, fd, false, forcesCtx);
        });
    foTypes.emplace_back(
        "forceCoeffs",
        [&](const std::string& foName, const FoamDict& fd) -> std::unique_ptr<FunctionObject>
        {
            return ForcesFO::make(foName, fd, true, forcesCtx);
        });
    // OF functionObjects::wallShearStress (wall_shear_stress_fo.cuh): on the boundary fields forces reads, the field written into
    // the time's directory and the patches' min and max under postProcessing/, as OpenFOAM writes them
    const WallShearStressContext wssCtx = wallShearStressContext(caseDir, timeRegistry, controlDict);
    foTypes.emplace_back(
        "wallShearStress",
        [&](const std::string& foName, const FoamDict& fd) -> std::unique_ptr<FunctionObject>
        {
            return WallShearStressFO::make(foName, fd, wssCtx);
        });
    Time time(controlDict, nullptr, 0, foTypes);
    // OpenFOAM's tracer takes fvm::ddt(s) under the case's own scheme (scalarTransport.C:341). Under CrankNicolson that
    // carries the stored ddt0(s), evaluated once a time step (CrankNicolsonDdtScheme.C:176-185); ScalarTransportFO keeps
    // a ddt0 level nothing evaluates, so the pairing is refused by name. BRAE_CONTROL_TRACER_CN_UNREFUSED=1 runs it, the
    // gate's witness that the refusal is needed (tests/tracer_default_vs_openfoam.sh).
    if (ddtScheme == DdtScheme::CrankNicolson && !scalarTransports.empty() &&
        std::getenv("BRAE_CONTROL_TRACER_CN_UNREFUSED") == nullptr)
    {
        throw std::runtime_error("ddtSchemes default CrankNicolson with a scalarTransport function object: the tracer's "
                                 "CrankNicolson ddt0 is not carried, so brae does not run the pairing");
    }
    time.setRunStart(startStr, startTime);
    if (!clock)
    {
        // Time::operator++ measures runTime writes from the RESOLVED start (Time.C:1121: value() - startTime_); this
        // WriteControl had controlDict's startTime, so a restart from 0.1 wrote at its first step, 0.101
        if (!controlWriteOrigin)
        {
            time.writeControl().setStartTime(startTime);
        }
        if (!controlRestartIndex)
        {
            time.setStartIndex(startIndex);
        }
    }
    // The last completed step of a fixed-deltaT run: its accumulated time and absolute index, what its uniform/time and the
    // final write's name carry (the loop's `t` has already moved past endTime when the loop ends)
    scalar tDone = startTime;
    long indexDone = startIndex;

    auto writeTimeDirBody = [&](const std::string& tname, bool finalWrite) {
        const std::string outDir = caseDir + "/" + tname;
        std::filesystem::create_directories(outDir);
        // scalarTransport tracers: OpenFOAM's field is NO_WRITE (scalarTransport.C:66-67) and only the object's write()
        // writes it, after its execute (:379-389), which ScalarTransportFO::write does: each step's tracer is solved at
        // the next Time::loop(), after this write. Here only at the final write, after Time::end()'s last execute.
        // BRAE_CONTROL_TRACER_WRITE_BEFORE_SOLVE: every write, the previous step's tracer, as before.
        if (finalWrite || tracer::tracerWriteBeforeSolve())
        {
            for (ScalarTransportFO* st : scalarTransports)
            {
                if (st->ready())
                {
                    st->writeTo(outDir);
                }
            }
        }
        std::error_code ec;
        if (std::filesystem::exists(fieldDir + "/include"))
            std::filesystem::copy(fieldDir + "/include", outDir + "/include",
                std::filesystem::copy_options::recursive | std::filesystem::copy_options::overwrite_existing, ec);
        // a cyclicAMI patch's evaluated value, as cyclicAMIFvPatchField::write writes it (DeviceSimpleSolver::amiPatchValues)
        using AmiF = DeviceSimpleSolver::AmiValueField;
        const auto amiU = solver.amiPatchValuesU(fvp);
        // a codedMixed patch's refValue, refGradient and valueFraction as its snippet last set them (codedMixedWriteEntries)
        auto codedU = codedMixedWriteEntries<vector>(solver, 0, precision);
        // ...and fixedShearStress's tau, pressurePIDControlInletVelocity's entries and state (UPatchStateEntries)
        for (const auto& se : solver.UPatchStateEntries(precision))
        {
            codedU[se.first] += se.second;
        }
        const auto codedK = codedMixedWriteEntries<scalar>(solver, 2, precision);
        const auto codedE = codedMixedWriteEntries<scalar>(solver, 3, precision);
        // ...and a swirlFanVelocity pair its evaluated value, the owner's jump and entries (writeSwirlFanPatchEntry)
        const auto swirlU = solver.swirlPatchValues(fvp);
        for (const auto& se : solver.swirlWriteEntries(precision))
        {
            codedU[se.first] += se.second;
        }
        writeVolField(fieldDir + "/U", outDir + "/U", solver.U(), fvp, precision, solver.UBoundary(), nullptr,
                      codedU.empty() ? nullptr : &codedU, nullptr, swirlU.empty() ? nullptr : &swirlU,
                      amiU.empty() ? nullptr : &amiU);
        // a fan pair's patches carry their own jump and evaluated value (writeFanPatchEntry)
        const auto fanP = solver.fanPatchValues(fvp);
        // ...and a fixedFluxPressure patch its `gradient`, the one constrainPressure last set, before its value, as
        // fixedGradientFvPatchField::write orders them. Without it a restart (OpenFOAM's or brae's) begins from a zero
        // gradient: the dictionary constructor takes the file's gradient only beside its value
        // (fixedFluxPressureFvPatchScalarField.C, readGradientEntry/readValueEntry).
        std::map<std::string, std::string> pExtra;
        for (const auto& fg : solver.fixedFluxPressureGradients(fvp))
        {
            const std::vector<scalar>& g = fg.second;
            bool uniform = !g.empty();
            for (const scalar v : g)
            {
                uniform = uniform && v == g.front();
            }
            std::ostringstream os;
            os << std::setprecision(precision);
            os << "        gradient        ";
            writeFieldValue(os, uniform, uniform ? g.front() : scalar(0), g);
            pExtra[fg.first] = os.str();
        }
        // ...and a syringePressure or plenumPressure patch the state the solver advanced
        for (const auto& se : solver.pressureFamilyStateEntries())
        {
            pExtra[se.first] += se.second;
        }
        // ...and a codedMixed patch its state
        for (const auto& ce : codedMixedWriteEntries<scalar>(solver, 1, precision))
        {
            pExtra[ce.first] += ce.second;
        }
        const auto amiP = solver.amiPatchValues(AmiF::p, fvp);
        writeVolField(fieldDir + "/p", outDir + "/p", solver.p(), fvp, precision, solver.pBoundary(), nullptr,
                      pExtra.empty() ? nullptr : &pExtra, nullptr, fanP.empty() ? nullptr : &fanP, amiP.empty() ? nullptr : &amiP);
        // phi is the restart-critical conservative flux -> write it LOSSLESS (>=17 = double max_digits10) so its
        // write->read round-trip is bit-identical (16 sig figs loses the last bit) and a restart resumes the EXACT flux
        // with no continuity transient. The viz fields (U/p/turbulence) keep the user's writePrecision.
        {
            // ...and that includes the COUPLED patches: a cyclic/AMI face's flux is on the interface, not
            // in phiBoundary, so leaving it out made the restart rebuild it from U instead of resuming it.
            std::map<std::string, std::vector<scalar>> ifPhi;
            for (auto& b : solver.interfacePatchFlux())
                if (b.first >= 0 && b.first < (label)fvp.size()) ifPhi[fvp[b.first].name] = std::move(b.second);
            writeSurfaceField(outDir + "/phi", solver.phiInternal(), solver.phiBoundary(), fvp,
                              std::max(precision, 17), "[0 3 -1 0 0 0 0]", ifPhi);
        }
        // A MOVING MESH'S STATE, as OpenFOAM writes it at every write (fvMesh::writeObject, the motion solver's AUTO_WRITE
        // fields, createUfIfPresent's Uf): polyMesh/points, meshPhi, Uf, and velocityComponentLaplacian's cellMotionU<c> and
        // pointMotionU<c>. A restart -- brae's (the start above) or OpenFOAM's -- starts from them; without them both ran on
        // constant/polyMesh. CONTROL BRAE_CONTROL_MOVING_WRITE_STATE_OFF=1: none written, as before.
        if (meshMotion.active || vclMotion.active)
        {
            static const bool stateOff = std::getenv("BRAE_CONTROL_MOVING_WRITE_STATE_OFF") != nullptr;
            if (!stateOff)
            {
                writeMovedPoints(outDir, tname, precision, m.points());
                const SurfaceScalarField mp = solver.meshPhiField(fvp);
                if (!mp.internal.empty())
                {
                    std::vector<scalar> flat;
                    std::map<std::string, std::vector<scalar>> coupledMp;
                    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                    {
                        const std::vector<scalar>& b = mp.boundary[pi];
                        if (isCoupledInterfaceType(fvp[pi].type))
                        {
                            coupledMp[fvp[pi].name] = b;
                            continue;
                        }
                        // an empty patch holds no value; its slots keep writeSurfaceField's layout
                        for (label i = 0; i < fvp[pi].size; ++i)
                        {
                            flat.push_back(i < static_cast<label>(b.size()) ? b[static_cast<std::size_t>(i)] : scalar(0));
                        }
                    }
                    writeSurfaceField(outDir + "/meshPhi", mp.internal, flat, fvp, precision, "[0 3 -1 0 0 0 0]", coupledMp,
                                      "meshPhi");
                }
                // CrankNicolson's mesh-flux DDt0Field, AUTO_WRITE from its creation (CrankNicolsonDdtScheme::ddt0_)
                if (solver.cnMeshPhi0Created())
                {
                    const std::vector<scalar>& c0 = solver.cnMeshPhi0();
                    const std::size_t nIF = static_cast<std::size_t>(m.nInternalFaces());
                    std::vector<scalar> c0Int(c0.begin(), c0.begin() + static_cast<std::ptrdiff_t>(std::min(nIF, c0.size())));
                    std::vector<scalar> c0Bnd;
                    std::map<std::string, std::vector<scalar>> c0Coupled;
                    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                    {
                        const std::size_t st = static_cast<std::size_t>(fvp[pi].start);
                        const std::size_t n = static_cast<std::size_t>(fvp[pi].size);
                        std::vector<scalar> b;
                        if (st + n <= c0.size())
                        {
                            b.assign(c0.begin() + static_cast<std::ptrdiff_t>(st), c0.begin() + static_cast<std::ptrdiff_t>(st + n));
                        }
                        if (isCoupledInterfaceType(fvp[pi].type))
                        {
                            c0Coupled[fvp[pi].name] = b;
                            continue;
                        }
                        for (std::size_t i = 0; i < n; ++i)
                        {
                            c0Bnd.push_back(fvp[pi].type != "empty" && i < b.size() ? b[i] : scalar(0));
                        }
                    }
                    writeSurfaceField(outDir + "/meshPhiCN_0", c0Int, c0Bnd, fvp, std::max(precision, 17), "[0 3 -1 0 0 0 0]",
                                      c0Coupled, "meshPhiCN_0");
                }
                const SurfaceVectorField uf = solver.faceVelocity(fvp);
                if (!uf.internal.empty())
                {
                    writeSurfaceVectorField(outDir + "/Uf", uf.internal, uf.boundary, fvp, precision, "[0 1 -1 0 0 0 0]", "Uf");
                }
                // a moving mesh's restart levels, written as OpenFOAM writes them: V0 once V00 has been asked for
                // (fvMesh.C:1110-1114; under Euler, after a restart from a write that held V0), Uf_0 once it has an old level
                // of its own (GeometricField::storeOldTime). CONTROL
                // BRAE_CONTROL_BACKWARD_NO_OLD_WRITE=1 (above): neither, as before.
                static const bool noMovingOldWrite = std::getenv("BRAE_CONTROL_BACKWARD_NO_OLD_WRITE") != nullptr;
                const std::vector<scalar> v0 = solver.oldVolumesForWrite();
                if (!noMovingOldWrite && !v0.empty())
                {
                    writeInternalScalarFieldRaw(outDir + "/V0", "V0", "[0 3 0 0 0 0 0]", v0, precision);
                }
                if (!noMovingOldWrite && solver.faceVelocityOldWritten())
                {
                    const SurfaceVectorField uf0 = solver.faceVelocity(fvp, true);
                    writeSurfaceVectorField(outDir + "/Uf_0", uf0.internal, uf0.boundary, fvp, precision, "[0 1 -1 0 0 0 0]",
                                            "Uf_0");
                }
                if (vclSolver)
                {
                    vclSolver->writeFields(outDir, tname, precision, fvp);
                }
            }
        }
        if (ctl.maxwell)
        {
            const std::vector<std::vector<scalar>> sc = solver.maxwellSigma();
            std::vector<symmTensor> sig(static_cast<std::size_t>(nC));
            for (label c = 0; c < nC; ++c)
                sig[c] = symmTensor{sc[0][c], sc[1][c], sc[2][c], sc[3][c], sc[4][c], sc[5][c]};
            writeVolField(fieldDir + "/sigma", outDir + "/sigma", sig, fvp, precision);
        }
        const auto amiK = solver.amiPatchValues(AmiF::k, fvp);
        const auto amiE = solver.amiPatchValues(AmiF::eps, fvp);
        const auto amiN = solver.amiPatchValues(AmiF::nut, fvp);
        const std::map<std::string, std::vector<scalar>>* amiKp = amiK.empty() ? nullptr : &amiK;
        const std::map<std::string, std::vector<scalar>>* amiEp = amiE.empty() ? nullptr : &amiE;
        const std::map<std::string, std::vector<scalar>>* amiNp = amiN.empty() ? nullptr : &amiN;
        if (ctl.les) {   // pure LES Smagorinsky: only the algebraic sub-grid nut (no k/epsilon/omega/nuTilda field)
            writeVolField(fieldDir + "/nut",     outDir + "/nut",     solver.nut(), fvp, precision, solver.nutBoundary(),
                          nullptr, nullptr, nullptr, nullptr, amiNp);
        } else if (ctl.sa) {
            writeVolField(fieldDir + "/nuTilda", outDir + "/nuTilda", solver.k(),   fvp, precision, solver.nuTildaBoundary(),
                          nullptr, codedK.empty() ? nullptr : &codedK, nullptr, nullptr, amiKp);
            writeVolField(fieldDir + "/nut",     outDir + "/nut",     solver.nut(), fvp, precision, solver.nutBoundary(),
                          nullptr, nullptr, nullptr, nullptr, amiNp);
        } else if (ctl.turbulent) {
            writeVolField(fieldDir + "/k",          outDir + "/k",          solver.k(),   fvp, precision, solver.kBoundary(),
                          nullptr, codedK.empty() ? nullptr : &codedK, nullptr, nullptr, amiKp);
            writeVolField(fieldDir + "/" + secondName, outDir + "/" + secondName, solver.eps(), fvp, precision, solver.epsBoundary(),
                          nullptr, codedE.empty() ? nullptr : &codedE, nullptr, nullptr, amiEp);
            writeVolField(fieldDir + "/nut",        outDir + "/nut",        solver.nut(), fvp, precision, solver.nutBoundary(),
                          nullptr, nullptr, nullptr, nullptr, amiNp);
            if (ctl.lm) {
                writeVolField(fieldDir + "/ReThetat", outDir + "/ReThetat", solver.ReThetat(), fvp, precision);
                writeVolField(fieldDir + "/gammaInt", outDir + "/gammaInt", solver.gammaInt(), fvp, precision);
            }
        }
        if (solver.isCrankNicolson()) {
            // CrankNicolson stored old ddt (ddt0) per transported variable -> LOSSLESS (>=17) so a restart resumes the
            // EXACT recurrence (seamless CN restart, like OF's registered DDt0Field). No 0/ template -> writeVolFieldRaw.
            const int p17 = std::max(precision, 17);
            writeVolFieldRaw(outDir + "/ddt0(U)", "ddt0(U)", "[0 1 -2 0 0 0 0]", solver.Uddt0(), fvp, p17);
            if (ctl.turbulent && !ctl.les) {
                const std::string kn = ctl.sa ? "nuTilda" : "k";
                // a ddt0 field carries its field's dimensions over time (DDt0Field, dims/dimTime): written dimensionless, OpenFOAM
                // could not restart from brae's write ("Different dimensions for '(a - b)'", pitzDaily, Arrhenius 5865894)
                const char* kDims = ctl.sa ? "[0 2 -2 0 0 0 0]" : "[0 2 -3 0 0 0 0]";
                const char* sDims = secondName == "omega" ? "[0 0 -2 0 0 0 0]" : "[0 2 -4 0 0 0 0]";
                writeVolFieldRaw(outDir + "/ddt0(" + kn + ")", "ddt0(" + kn + ")", kDims, solver.kddt0(), fvp, p17);
                if (!ctl.sa)
                    writeVolFieldRaw(outDir + "/ddt0(" + secondName + ")", "ddt0(" + secondName + ")", sDims, solver.e2ddt0(), fvp, p17);
                if (ctl.lm) {
                    writeVolFieldRaw(outDir + "/ddt0(ReThetat)", "ddt0(ReThetat)", "[0 0 -1 0 0 0 0]", solver.reThetatddt0(), fvp, p17);
                    writeVolFieldRaw(outDir + "/ddt0(gammaInt)", "ddt0(gammaInt)", "[0 0 -1 0 0 0 0]", solver.gammaIntddt0(), fvp, p17);
                }
            }
            // CrankNicolson's ddtCorr fields, AUTO_WRITE from their creation (CrankNicolsonDdtScheme::ddt0_): a restart reads
            // them and evaluates them on its first step. CONTROL BRAE_CONTROL_CN_NO_CORR_RESTART=1: neither written nor read
            static const bool cnNoCorrRestart = std::getenv("BRAE_CONTROL_CN_NO_CORR_RESTART") != nullptr;
            if (solver.cnCorrCreated() && !cnNoCorrRestart)
            {
                writeVolFieldRaw(outDir + "/ddtCorrDdt0(U)", "ddtCorrDdt0(U)", "[0 1 -2 0 0 0 0]", solver.cnCorrDdt0U(), fvp, p17,
                                 solver.cnCorrDdt0UBoundary());
                if (solver.cnCorrOnFaceVelocity())
                {
                    const SurfaceVectorField dUf = solver.cnCorrDUfdt0Field(fvp);
                    writeSurfaceVectorField(outDir + "/ddtCorrDdt0(Uf)", dUf.internal, dUf.boundary, fvp, p17, "[0 1 -2 0 0 0 0]",
                                            "ddtCorrDdt0(Uf)");
                }
                else
                {
                    // its cyclic and cyclicAMI patch values too: a coupled fvsPatchField writes `value` and reads it MUST_READ
                    // (coupledFvsPatchField.C:106-110, .H:89), so a write without them is one OpenFOAM cannot restart from
                    std::map<std::string, std::vector<scalar>> ifDphi;
                    for (auto& b : solver.cnCorrDphidt0Interface())
                    {
                        if (b.first >= 0 && b.first < (label)fvp.size())
                        {
                            ifDphi[fvp[b.first].name] = std::move(b.second);
                        }
                    }
                    writeSurfaceField(outDir + "/ddtCorrDdt0(phi)", solver.cnCorrDphidt0Internal(), solver.cnCorrDphidt0Boundary(),
                                      fvp, p17, "[0 3 -2 0 0 0 0]", ifDphi, "ddtCorrDdt0(phi)");
                }
            }
        }
        // phi_0 on a moving mesh: OpenFOAM's only when the start held it, the flux the previous step left, under every scheme
        // (DeviceSimpleSolver::setPhiOldCarried). CONTROL BRAE_CONTROL_MOVING_PHI0_STATIC_RULE=1: the static mesh's rule below
        // with its values (Sf & Uf_0 here), as before. CONTROL BRAE_CONTROL_MOVING_PHI0_FACE_FLUX=1: written when the start held
        // it, with the values of before.
        static const bool phi0StaticRule = std::getenv("BRAE_CONTROL_MOVING_PHI0_STATIC_RULE") != nullptr;
        static const bool phi0FaceFlux = std::getenv("BRAE_CONTROL_MOVING_PHI0_FACE_FLUX") != nullptr;
        const bool movingPhiOld = (meshMotion.active || vclMotion.active) && !phi0StaticRule;
        if (movingPhiOld && solver.phiOldCarried())
        {
            std::map<std::string, std::vector<scalar>> ifPhi0;
            for (auto& b : phi0FaceFlux ? solver.interfacePatchFluxOld() : solver.interfacePatchFluxCarried())
            {
                if (b.first >= 0 && b.first < (label)fvp.size())
                {
                    ifPhi0[fvp[b.first].name] = std::move(b.second);
                }
            }
            writeSurfaceField(outDir + "/phi_0", phi0FaceFlux ? solver.phiOldInternal() : solver.phiCarriedInternal(),
                              phi0FaceFlux ? solver.phiOldBoundary() : solver.phiCarriedBoundary(), fvp, std::max(precision, 17),
                              "[0 3 -1 0 0 0 0]", ifPhi0, "phi_0");
        }
        if (solver.twoOldLevels())
        {
            // backward's and CrankNicolson's old time levels, written as OpenFOAM writes them (DeviceSimpleSolver::isBackward):
            // U_0, phi_0 (backward: asked for by fvc::ddtCorr alone on a static mesh, so only with it on; CrankNicolson: from the
            // step after ddtCorr creates phi's old-old level, cnPhiOldWritten), and the transported turbulence fields' _0.
            // Without them a restart cannot continue the run: brae restarted against brae continuous was 0.32 (U) at the
            // first restarted step on pimpleFoam/RAS/pitzDaily, and OpenFOAM's own restart is exact (Arrhenius 5811282).
            // Under backward, from the run's second step (DeviceSimpleSolver::oldLevelsWritten).
            // CONTROL BRAE_CONTROL_BACKWARD_NO_OLD_WRITE=1: none written, as before
            static const bool noOldWrite = std::getenv("BRAE_CONTROL_BACKWARD_NO_OLD_WRITE") != nullptr;
            if (!noOldWrite && solver.oldLevelsWritten())
            {
                // a codedMixed or exprMixed patch's refValue, refGradient and valueFraction: the current ones, which the
                // solver holds; the old level's own (the last update of the step before) is not stored
                const auto codedU0 = codedMixedWriteEntries<vector>(solver, 0, precision);
                writeVolField(fieldDir + "/U", outDir + "/U_0", solver.Uold(), fvp, precision, solver.UoldBoundary(),
                              nullptr, codedU0.empty() ? nullptr : &codedU0, "U_0");
                if (!movingPhiOld && (solver.isBackward() ? solver.ddtCorrOn() : solver.cnPhiOldWritten()))
                {
                    std::map<std::string, std::vector<scalar>> ifPhi0;
                    for (auto& b : solver.interfacePatchFluxOld())
                    {
                        if (b.first >= 0 && b.first < (label)fvp.size())
                        {
                            ifPhi0[fvp[b.first].name] = std::move(b.second);
                        }
                    }
                    writeSurfaceField(outDir + "/phi_0", solver.phiOldInternal(), solver.phiOldBoundary(), fvp,
                                      std::max(precision, 17), "[0 3 -1 0 0 0 0]", ifPhi0, "phi_0");
                }
                if (ctl.sa)
                {
                    const auto codedK0 = codedMixedWriteEntries<scalar>(solver, 2, precision);
                    writeVolField(fieldDir + "/nuTilda", outDir + "/nuTilda_0", solver.kOld(), fvp, precision,
                                  solver.kOldBoundary(), nullptr, codedK0.empty() ? nullptr : &codedK0, "nuTilda_0");
                }
                else if (ctl.turbulent && !ctl.les)
                {
                    const auto codedK0 = codedMixedWriteEntries<scalar>(solver, 2, precision);
                    const auto codedE0 = codedMixedWriteEntries<scalar>(solver, 3, precision);
                    writeVolField(fieldDir + "/k", outDir + "/k_0", solver.kOld(), fvp, precision, solver.kOldBoundary(),
                                  nullptr, codedK0.empty() ? nullptr : &codedK0, "k_0");
                    writeVolField(fieldDir + "/" + secondName, outDir + "/" + secondName + "_0", solver.e2Old(), fvp, precision,
                                  solver.e2OldBoundary(), nullptr, codedE0.empty() ? nullptr : &codedE0,
                                  (secondName + "_0").c_str());
                }
            }
        }
        std::printf("written %s\n", outDir.c_str());
        // purgeWrite, from Time's WriteControl -- measured identical to this driver's copy and
        // purging at the same point (immediately after the write).
        // <time>/uniform/time, as OpenFOAM writes it (Time::writeObject): what a restart's Time::setControls reads its deltaT,
        // deltaT0 and index from under adjustTimeStep -- brae's own restart (RunClock) and OpenFOAM's alike
        if (clock)
            writeUniformTime(caseDir, tname, static_cast<double>(clock->value()), clock->timeIndex(),
                             static_cast<double>(clock->deltaT()), static_cast<double>(clock->deltaT0()), precision);
        else if (!controlRestartIndex)
        {
            // at a fixed deltaT OpenFOAM's deltaT0 is deltaT: Time::operator++ sets deltaT0_ = deltaTSave_ = deltaT_
            writeUniformTime(
                caseDir,
                tname,
                static_cast<double>(tDone),
                indexDone,
                static_cast<double>(deltaT),
                static_cast<double>(deltaT),
                precision);
        }
        // meanVelocityForce's state, <time>/uniform/<name>Properties with gradP0_ + dGradP_ (meanVelocityForce.C:49-73),
        // which a restart reads (above). Written with the dictionary's ascii header as uniform/time is. CONTROL
        // BRAE_CONTROL_MVF_GRADIENT_UNREAD=1 writes none either, as before
        static const bool mvfGradientUnwritten = std::getenv("BRAE_CONTROL_MVF_GRADIENT_UNREAD") != nullptr;
        if (solver.mvfActive() && !mvfGradientUnwritten)
        {
            writeMeanVelocityForceGradient(outDir, tname, fvo.mvfName, solver.mvfGradP(), precision);
        }
        time.writeControl().recordWritten(caseDir, tname);
    };

    // BRAE_PHASE_TIME: each time directory's write, the benchmark protocol's E (run_timing.cuh)

    const bool timingMaster = true;

    auto writeTimeDir = [&](const std::string& tname, bool finalWrite)

    {

        if (!RunTiming::on())

        {

            writeTimeDirBody(tname, finalWrite);

            return;

        }

        RunTiming::drain();

        const double w0 = RunTiming::now();

        writeTimeDirBody(tname, finalWrite);

        RunTiming::drain();

        if (timingMaster) std::printf("brae-timing write %s %.6f\n", tname.c_str(), RunTiming::now() - w0);

    };

    // ---- transient time loop ----
    const scalar tEnd = endTime + 0.5 * deltaT;
    long timeIndex = 0;
    std::string lastWritten;
    // Time drives the functionObject lifecycle; the transient loop keeps its own time-valued
    // advancement, which is a genuinely different shape from the steady solvers' iteration index and is
    // not worth restructuring for this. loop() fires start()/execute() at OF's points.
    // A Courant-adapted run has no fixed step count, so cap the loop generously and let `t <= tEnd`
    // end it; with a fixed dt this is the exact count as before.
    {
        // OF Time::run tests `value() < endTime - 0.5*deltaT` and operator++ ACCUMULATES the value
        // (Time.C:785, :1067). The rounded quotient disagrees at ratio n + 0.5: at startTime 0 /
        // endTime 1 / deltaT 0.4 real OpenFOAM runs 2 steps and this spelling gave 3.
        const long nSteps = openFoamNSteps(static_cast<double>(startTime),
                                           static_cast<double>(tEnd),
                                           static_cast<double>(deltaT));
        time.setSteps(static_cast<int>(timeControls.adjustTimeStep ? std::max(nSteps, 1L)*1000 : nSteps));
    }
    // OF setInitialDeltaT: start AT the requested Courant number rather than ramping to it.
    // Device-side, and it INCLUDES the coupled-interface flux the host path silently omitted. Returns
    // two scalars per call instead of copying the whole internal and boundary flux arrays back every
    // step of an adaptive run. See DeviceSimpleSolver::courantNumbers.
    auto courant = [&]() { return solver.courantNumbers(deltaT); };
    if (clock)
    {
        // pimpleFoam.C:98-99 before the loop: CourantNo.H, then setInitialDeltaT.H -- which acts only on a run from its
        // first time (runTime.timeIndex() == 0, so not on a restart whose uniform/time carries an index) and only when
        // CoNum > SMALL, and then through runTime.setDeltaT, i.e. WITH adjustDeltaT's trimming
        const CourantNumbers c0 = courant();
        std::printf("Courant Number mean: %.*g max: %.*g\n", logPrec, c0.meanCoNum, logPrec, c0.CoNum);
        if (clock->timeIndex() == 0 && c0.CoNum > timeControlSmall())
            clockSetDeltaT(setInitialDeltaT(clock->deltaT(), c0.CoNum, timeControls));
        deltaT = clock->deltaT();
    }
    // Does any cyclicACMI carry a time `scale`? Then the geometry is rebuilt every step even on a
    // static mesh; without one, a static mesh keeps the single setup-time build it always had.
    const bool acmiTimeScale = hasACMITimeScale(m);
    // `brae check --setup`: everything above is the run's own setup; stop before its first step, with the Courant numbers the
    // first step starts from at the case's deltaT
    if (cli::checkSetupDone("pimpleFoam"))
    {
        const CourantNumbers c = courant();
        std::printf("brae check --setup: Courant number at the start, deltaT %g: mean %g max %g\n", deltaT, c.meanCoNum, c.CoNum);
        return 0;
    }
    // nut's patch values as turbulence->validate() leaves them (pimpleFoam.C:110, before the time loop): correctNut on
    // the fields as read, the walls' velocities and the mesh as they are before the first move. The first step's momentum
    // equation reads them; pimpleStep holds them until its turbulence correction. brae made them at that first assembly,
    // after the move: on movingCone's piston, a movingWallVelocity wall whose file value is (0 0 0) and whose cells are at
    // rest, OpenFOAM's wall nut is 0 there, while brae's took the moved wall's (1 0 0), and U was 2.6e-05 from OpenFOAM after
    // step 1, 2.1e-11 with the wall's velocity left out (Arrhenius 6228508). CONTROL
    // BRAE_CONTROL_NUT_BOUNDARY_AT_FIRST_ASSEMBLY=1: made at the first assembly, as before.
    if (std::getenv("BRAE_CONTROL_NUT_BOUNDARY_AT_FIRST_ASSEMBLY") == nullptr)
    {
        solver.validateNutBoundary();
    }
    // BRAE_PHASE_TIME: start-up to here (the benchmark protocol's B) and the loop's wall time (run_timing.cuh)
    double loopStart = 0;
    if (RunTiming::on())
    {
        RunTiming::drain();
        loopStart = RunTiming::now();
        if (timingMaster) std::printf("brae-timing startup %.6f\n", RunTiming::sinceProcessStart());
    }
    interPhase::start();
    poolStatsAt("start-up", false);
    // the host heap's free pages back to the kernel at the loop's start, and after its first step
    hostTrim();
    time.setReportTiming(timingMaster);
    // The loop's clock. A fixed deltaT: the time accumulated by this driver's own `t += deltaT`, stopping past endTime, as
    // before. adjustTimeStep: OpenFOAM's (pimpleFoam.C:121-139) -- Time::run, CourantNo.H on the flux the last step left,
    // setDeltaT.H through Time::setDeltaT (adjustDeltaT), ++runTime -- every step, the first included.
    scalar t = startTime;
    for (;;) {
        if (clock)
        {
            if (!clock->run()) break;
            const CourantNumbers c = courant();
            std::printf("Courant Number mean: %.*g max: %.*g\n", logPrec, c.meanCoNum, logPrec, c.CoNum);
            if (!(controlNoFirstSetDeltaT && clock->timeIndex() == clock->startTimeIndex()))
                clockSetDeltaT(setDeltaT(clock->deltaT(), c.CoNum, timeControls));
            std::printf("deltaT = %.*g\n", logPrec, static_cast<double>(clock->deltaT()));
            ++*clock;
            deltaT = clock->deltaT();
            t = clock->value();
        }
        else
        {
            t += deltaT;
            if (!(t <= tEnd)) break;
        }
        if (!time.loop()) break;
        ++timeIndex;
        solver.setTime(t);   // feed the current time to any codedFixedValue snippet's `t`
        // runTime.timeIndex() of this step, which backward's first-step fvc::ddtCorr reads (DeviceSimpleSolver::setTimeIndex)
        solver.setTimeIndex(clock ? static_cast<long>(clock->timeIndex()) : startIndex + timeIndex);
        // ...which syringePressure and plenumPressure advance their state by, with this step's deltaT
        solver.setPressureFamilyClock(clock ? static_cast<long>(clock->timeIndex()) : startIndex + timeIndex, deltaT);
        // This step's write decision, taken once (Time::operator++ sets writeTime_ before the step): the mesh's
        // `updateControl writeTime` reads it before the solve, the write after it, and the fixed-step path's runTime
        // branch latches its index, so it must not be asked twice.
        // writeControl timeStep counts OpenFOAM's absolute index (Time.C:1112: timeIndex_ % writeInterval)
        const bool stepWrites = clock ? clock->writeTime()
                                      : time.writeControl().isWriteTime(static_cast<int>(startIndex + timeIndex), t);
        // OF pimpleFoam.C:139-160 -- the mesh update is INSIDE the PIMPLE outer loop, guarded by
        // `pimple.firstIter() || moveMeshOuterCorrectors`. So it is a callback handed to pimpleStep
        // rather than a block that runs before it: with moveMeshOuterCorrectors set, every outer
        // corrector re-moves the mesh and re-assembles on the new geometry. points0 (the ORIGINAL
        // positions) are transformed by an absolute function of t, never the current points -- OF's
        // points0MotionSolver does the same, and transforming incrementally would compound round-off.
        //
        // dynamicFvMesh::controlledUpdate gates the whole thing on updateControl/updateInterval; with
        // the default `always` this fires every step, which is what every brae case has used so far.
        const auto meshUpdate = [&](int /*outerIter*/)
        {
        // timeControl's timeStep counts runTime.timeIndex(), which a restart continues from its uniform/time index
        // (timeControl.C:190-191: intInterval_ <= 1 || !(time_.timeIndex() % intInterval_)); counting this run's own steps
        // moved the mesh on other steps than OpenFOAM's after a restart from an index the interval does not divide, and an
        // interval of 0 never moved it. CONTROL BRAE_CONTROL_LOCAL_UPDATE_INDEX=1: this run's steps, as before.
        static const bool localUpdateIndex = std::getenv("BRAE_CONTROL_LOCAL_UPDATE_INDEX") != nullptr;
        const long updateIndex = localUpdateIndex ? static_cast<long>(timeIndex)
                               : (clock ? static_cast<long>(clock->timeIndex()) : startIndex + timeIndex);
        // dynamicFvMesh::controlledUpdate: timeControl_.execute() on THIS call (timeControl.C:169-268), so under
        // moveMeshOuterCorrectors a control that latches (runTime, writeTime) fires on the first corrector only.
        static const bool updateControlUnchecked = std::getenv("BRAE_CONTROL_UPDATE_CONTROL_UNCHECKED") != nullptr;
        bool doUpdate = false;
        if (updateControlUnchecked)
        {
            doUpdate = (ctl.meshUpdateControl == "always")
                    || (ctl.meshUpdateControl == "timeStep"
                        && (ctl.meshUpdateInterval <= 1 || (updateIndex % ctl.meshUpdateInterval) == 0));
        }
        else
        {
            // CONTROL BRAE_CONTROL_UPDATE_RUNTIME_GLOBAL_ORIGIN=1: runTime's interval counted from time 0, not from this
            // run's start time (timeControl.C:210-225 takes time_.startTime(), which a restart moves).
            // CONTROL BRAE_CONTROL_UPDATE_ONCE_PER_STEP=1: the control asked once a step and its answer reused for every
            // corrector, where controlledUpdate asks it on every mesh.update() call.
            static const bool runTimeGlobalOrigin = std::getenv("BRAE_CONTROL_UPDATE_RUNTIME_GLOBAL_ORIGIN") != nullptr;
            static const bool oncePerStep = std::getenv("BRAE_CONTROL_UPDATE_ONCE_PER_STEP") != nullptr;
            static long askedIndex = -1;
            static bool askedAnswer = false;
            if (oncePerStep && askedIndex == updateIndex)
            {
                doUpdate = askedAnswer;
            }
            else
            {
                FoStep step;
                step.timeIndex = static_cast<int>(updateIndex);
                step.time = t;
                step.startTime = runTimeGlobalOrigin ? scalar(0) : startTime;
                step.endTime = endTime;
                step.deltaT = deltaT;
                step.writeTime = stepWrites;
                doUpdate = meshTimeControl.fires(step);
                askedIndex = updateIndex;
                askedAnswer = doUpdate;
            }
        }
        if (!doUpdate)
        {
            // A STEP THAT DOES NOT UPDATE A MOVING MESH. OpenFOAM's mesh is still moving there: mesh.phi() is zero
            // (fvMesh::phi, the time index moved without a move), the old volumes are the last move's, and
            // movingWallVelocity::updateCoeffs evaluates Up from the last move's old points against the current ones with
            // Un = 0 -- the wall's tangential velocity from that move (zero after a restart, whose old points are the
            // current ones). And mesh.changing() is still true -- dynamicMotionSolverFvMesh never clears polyMesh's moving
            // flag (only its AMI and refining variants call moving(false)) -- so pimpleFoam.C runs its changing-mesh block:
            // phi = Sf & Uf, CorrectPhi, makeRelative. This driver kept the last move's mesh flux and wall velocity and ran
            // no correctPhi. MEASURED on pimpleFoam/laminar/movingCone with updateInterval 2: see
            // tests/pimple_mesh_update_interval_vs_openfoam.sh. CONTROL BRAE_CONTROL_NONUPDATE_STEP_AS_BEFORE=1: the last
            // move's mesh flux and wall velocity kept and no correctPhi, as before.
            static const bool nonUpdateAsBefore = std::getenv("BRAE_CONTROL_NONUPDATE_STEP_AS_BEFORE") != nullptr;
            // A later corrector of a step that has moved: the flux and wall velocity stay the move's, and pimpleFoam.C's
            // changing-mesh block runs again (mesh.changing() is true). CONTROL BRAE_CONTROL_NONUPDATE_SAME_STEP_ZEROED=1:
            // that corrector handled as a new step without a move (the mesh flux zeroed, Un = 0).
            static const bool sameStepZeroed = std::getenv("BRAE_CONTROL_NONUPDATE_SAME_STEP_ZEROED") != nullptr;
            if (meshMoving && !nonUpdateAsBefore && !sameStepZeroed && lastMoveIndex == updateIndex
                && (meshMotion.active || vclMotion.active))
            {
                if (ctl.correctPhi)
                {
                    solver.correctPhi(fvp, ctl.nNonOrth);
                }
                return;
            }
            if (meshMoving && !nonUpdateAsBefore && (meshMotion.active || vclMotion.active))
            {
                solver.zeroMeshPhi(m.nFaces(), deltaT);
                // fvc::meshPhi(U): zero under Euler; backward's -c*mesh.phi().oldTime(), the last move's flux, is not
                const std::vector<scalar> stepPhi = solver.schemeMeshPhi();
                for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                {
                    if (!mwvPatch[pi]) continue;
                    const std::vector<vector> Uw = movingWallVelocity(
                        m, fvp[pi].start, fvp[pi].size, lastOldPoints, m.points(), stepPhi, g.Sf(), g.magSf(), deltaT);
                    solver.setPatchVelocity(static_cast<label>(pi), Uw);
                }
                solver.refreshWallData(m, g, fvp);
                if (ctl.correctPhi)
                {
                    solver.correctPhi(fvp, ctl.nNonOrth);   // pimpleFoam.C: mesh.changing(), after U's boundary
                }
            }
            return;
        }
        // polyMesh::movePoints keeps the old points of the step's first move at a later one in the same step
        // (curMotionTimeIndex_, polyMesh.C:1194-1213): the swept volumes, the mesh flux and movingWallVelocity's Up of a
        // moveMeshOuterCorrectors move are the whole step's. brae took the points the last corrector left. CONTROL
        // BRAE_CONTROL_OUTER_MOVE_OLD_POINTS_CURRENT=1: the current points, as before.
        static const bool outerOldPointsCurrent = std::getenv("BRAE_CONTROL_OUTER_MOVE_OLD_POINTS_CURRENT") != nullptr;
        const bool laterMove = lastMoveIndex == updateIndex && !outerOldPointsCurrent && !lastOldPoints.empty();
        if (meshMotion.active)
        {
            const std::vector<vector> curPts = m.points();
            const std::vector<vector> oldPoints = laterMove ? lastOldPoints : curPts;
            // Only the zone's points move (OF zoneMotion + solidBodyMotionSolver::curPoints). Moving
            // the whole mesh instead would rotate the stationary half of the domain with the rotor.
            const std::vector<vector> newPoints =
                curPoints(points0, curPts, movingPts, meshMotion.motion, t);
            m.movePoints(newPoints);
            rebuildGeometryWithACMI(m, g, fvp, t);        // host geometry (+ACMI split at time t), then device
            rebuildMovedPatches();
            solver.moveMesh(m, g, fvp, oldPoints, newPoints, deltaT);
            // fvc::meshPhi(U), the flux movingWallVelocity takes the wall's normal velocity from
            const std::vector<scalar> mp = solver.schemeMeshPhi();
            meshMoving = true;
            lastOldPoints = oldPoints;
            lastMoveIndex = updateIndex;

            // movingWallVelocity: Uwall from the motion, written into the patch refValue. OF assigns it
            // in updateCoeffs() at the same point -- after the move, before assembly.
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (!mwvPatch[pi]) continue;
                const std::vector<vector> Uw = movingWallVelocity(
                    m, fvp[pi].start, fvp[pi].size, oldPoints, newPoints, mp, g.Sf(), g.magSf(), deltaT);
                solver.setPatchVelocity(static_cast<label>(pi), Uw);
            }

            // ...and the wall distance, recomputed on the moved mesh as OpenFOAM's wallDist::movePoints does
            solver.refreshWallDistance(m, g, fvp);
            solver.refreshLesGeometry(m, g, fvp);   // the LES width and vanDriest's wall distance
            // ...and the wall-function geometry, which is a function of the mesh just as much as the AMI
            // weights are. It is rebuilt LAST so it picks up the movingWallVelocity assignment above.
            solver.refreshWallData(m, g, fvp);
            if (ctl.correctPhi) solver.correctPhi(fvp, ctl.nNonOrth);   // OF pimpleFoam.C, after the move
        }
        else if (vclMotion.active)
        {
            // OF pimpleFoam calls mesh.update() at the same place: the motion is SOLVED on the mesh as
            // it stands, then the points move, then everything geometric is rebuilt.
            const std::vector<vector> oldPoints = laterMove ? lastOldPoints : m.points();
            // a body's load: forces::calcForcesMoments on the device, on the mesh as it stands (before this move), one
            // reduction an update (sixDoFRigidBodyMotionSolver.C:238-247)
            const PimpleBodySums bodySums = [&](const std::vector<label>& bodyPatches,
                                                const vector&             CofR,
                                                scalar                    pRef,
                                                scalar                    rhoP,
                                                scalar                    rhoV)
            {
                return solver.bodyForcePatchSums(bodyFaces, bodySelected, bodyPatches, fvp, rhoP, rhoV, pRef, CofR);
            };
            // BRAE_INTER_PHASE_TIME: the motion's host share of a step (the point displacement is solved on the host
            // and the whole geometry uploaded at every move)
            std::optional<interPhase::Nested> ph;
            ph.emplace("motion: point displacement (host)");
            const std::vector<vector> newPoints = vclSolver
                ? vclSolver->newPoints(t, deltaT, solver.motionFinalIteration(), updateIndex, bodySums, m, g, fvp)
                : velocityComponentLaplacianPoints(vclMotion, m, g, fvp, cellMotionU, vpi, vclConstraints, deltaT);
            ph.reset();
            ph.emplace("motion: points and geometry (host)");
            m.movePoints(newPoints);
            rebuildGeometryWithACMI(m, g, fvp, t);
            rebuildMovedPatches();
            ph.reset();
            ph.emplace("motion: moveMesh (geometry upload)");
            const std::vector<scalar> mpRaw = solver.moveMesh(m, g, fvp, oldPoints, newPoints, deltaT);
            ph.reset();
            // fvc::meshPhi(U), the flux movingWallVelocity takes the wall's normal velocity from
            const std::vector<scalar> mp = solver.schemeMeshPhi();
            meshMoving = true;
            lastOldPoints = oldPoints;
            lastMoveIndex = updateIndex;
            // the moved points and the mesh flux, against OpenFOAM's <time>/polyMesh/points and meshPhi (diagnosis)
            if (stageDumpActive())
            {
                // one set per move, numbered from 1, so a run of several steps keeps each step's
                static int vclMove = 0;
                const std::string sfx = "_" + std::to_string(++vclMove);
                std::vector<scalar> px(newPoints.size());
                std::vector<scalar> py(newPoints.size());
                std::vector<scalar> pz(newPoints.size());
                for (std::size_t i = 0; i < newPoints.size(); ++i)
                {
                    px[i] = newPoints[i].x;
                    py[i] = newPoints[i].y;
                    pz[i] = newPoints[i].z;
                }
                stageDump("stage_points_x" + sfx, px);
                stageDump("stage_points_y" + sfx, py);
                stageDump("stage_points_z" + sfx, pz);
                stageDump("stage_meshPhi" + sfx, mpRaw);
            }
            // movingWallVelocity: the wall's own velocity comes from how far ITS faces moved, and on
            // this solver that is the whole driving force -- movingCone has no inlet, the piston IS the
            // flow. Same call the solidBody branch makes, for the same reason.
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (!mwvPatch[pi]) continue;
                const std::vector<vector> Uw = movingWallVelocity(
                    m, fvp[pi].start, fvp[pi].size, oldPoints, newPoints, mp, g.Sf(), g.magSf(), deltaT);
                solver.setPatchVelocity(static_cast<label>(pi), Uw);
            }
            vpi.build(m, g, fvp);          // the weights are geometry: the mesh just changed
            solver.refreshWallDistance(m, g, fvp);   // OF wallDist::movePoints
            solver.refreshLesGeometry(m, g, fvp);   // the LES width and vanDriest's wall distance
            solver.refreshWallData(m, g, fvp);
            // OF pimpleFoam.C: correctPhi runs AFTER the mesh move and after U's boundary has been
            // refreshed -- correctUphiBCs reads the moving-wall velocity this step just assigned.
            if (ctl.correctPhi) solver.correctPhi(fvp, ctl.nNonOrth);
        }
        // A cyclicACMI `scale` makes the interface open area a function of TIME, so it changes even
        // when nothing moves (TJunctionSwitching's mesh is static and its branch closes between
        // t = 0.2 and t = 0.3). Same rebuild as the moving path, with the points held fixed -- so the
        // mesh flux is identically zero and only the interface areas and AMI weights change.
        else if (acmiTimeScale)
        {
            const std::vector<vector> pts = m.points();
            rebuildGeometryWithACMI(m, g, fvp, t);
            solver.moveMesh(m, g, fvp, pts, pts, deltaT);
            solver.refreshWallData(m, g, fvp);
        }
        };   // meshUpdate
        const bool anyMotion = meshMotion.active || vclMotion.active || acmiTimeScale;
        // wallDist updateInterval other than 1 (the default) or 0 on a moving mesh: refused here, before the first step
        // (DeviceSimpleSolver::refreshWallDistance)
        if ((meshMotion.active || vclMotion.active) && (ctl.sst || ctl.sa)
            && ctl.wallDistUpdateInterval != 0 && ctl.wallDistUpdateInterval != 1)
        {
            throw std::runtime_error("brae: fvSchemes wallDist updateInterval " + std::to_string(ctl.wallDistUpdateInterval)
                                     + " on a moving mesh is not ported (1, the default, and 0 are).");
        }
        const DeviceSimpleResidual r =
            solver.pimpleStep(deltaT, nOuter, nCorr, anyMotion ? meshUpdate : std::function<void(int)>());
        poolPhase("output");
        const std::string tn = clock ? clock->timeName() : timeName(t);
        std::printf("Time = %s\n  Ux %.3e  Uy %.3e  Uz %.3e  p %.3e  contLocal %.3e  contGlobal %.3e\n",
                    tn.c_str(), r.Ux, r.Uy, r.Uz, r.p, r.contLocal, r.contGlobal);
        if (!std::getenv("BRAE_ALLOW_NONFINITE")
            && !(std::isfinite(r.p) && std::isfinite(r.Ux) && std::isfinite(r.Uy) && std::isfinite(r.Uz)))
            throw std::runtime_error("solution diverged: non-finite residual at Time = " + tn + ". Reduce deltaT (CFL).");
        if (!clock)
        {
            tDone = t;
            indexDone = startIndex + timeIndex;
        }
        // the step just solved, which the functionObjects execute on at the next Time::loop() (or Time::end()): under
        // adjustTimeStep the clock's value, deltaT and absolute index (Time::setStep).
        // CONTROL BRAE_CONTROL_FO_STEP_ESTIMATED=1: the start plus steps times controlDict's deltaT, as before
        static const bool foStepEstimated = std::getenv("BRAE_CONTROL_FO_STEP_ESTIMATED") != nullptr;
        if (clock && !foStepEstimated)
        {
            time.setStep(clock->value(), clock->deltaT(), static_cast<long>(clock->timeIndex()));
        }
        const bool isWrite = stepWrites;   // taken before the step; indexDone == startIndex + timeIndex here
        if (isWrite) { writeTimeDir(tn, false); lastWritten = tn; time.write(); }
        poolStatsAtStepEnd(static_cast<long>(timeIndex));
        poolStepEnd();
        hostTrimAfterFirstStep();
    }
    // brae writes the final state below when the cadence did not; OpenFOAM does not, so it is not noted as a write time
    // named from the last completed step's accumulated time, which the cadence wrote under: startTime + deltaT*steps is
    // another double, so at timePrecision 18 TJunction's run to 0.2 wrote its final state twice, as 0.20000000000000015
    // and 0.200000000000000011
    const std::string finalName = clock ? clock->timeName()
                                : controlFinalProduct ? timeName(startTime + deltaT * (scalar)timeIndex)
                                                      : timeName(tDone);
    time.end();   // OF Time.C:790-802: a final execute() so the last step is seen, then end()
    interPhase::mark("pimpleFoam time loop, writes included");
    interPhase::report(static_cast<long>(timeIndex));
    if (RunTiming::on())
    {
        RunTiming::drain();
        if (timingMaster) std::printf("brae-timing loop %.6f %ld\n", RunTiming::now() - loopStart, static_cast<long>(timeIndex));
    }
    // ...only once a step has been taken: a run that took none writes nothing, as OpenFOAM's
    if (timeIndex > 0 && finalName != lastWritten) writeTimeDir(finalName, true);
    poolStatsAt("loop end", true);
    return 0;
}
catch (const std::exception& e)
{
    std::fprintf(stderr, "gpuPimpleFoam error: %s\n", e.what());
    return 1;
}
