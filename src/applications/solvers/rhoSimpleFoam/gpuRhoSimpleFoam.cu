// brae_rhoSimpleFoam -- steady COMPRESSIBLE SIMPLE, single-GPU device-resident.
//
// Reads a standard OpenFOAM rhoSimpleFoam case and runs the whole loop on the GPU via
// DeviceSimpleSolver::rhoSimpleStep -- the same three composable phases the steady and PIMPLE solvers
// use, with the energy equation and the thermo update inserted:
//
//     UEqn -> EEqn -> pEqn -> thermo.correct() -> rho.relax() -> turbulence
//
// Scope today is SUBSONIC, perfectGas + hConst + (sutherland | const), laminar. Anything outside that is
// refused at start-up rather than run with the wrong physics -- see readThermoCoeffs, which rejects an
// unsupported thermoType by name, and the transonic check below.
//
//   brae_rhoSimpleFoam -case <caseDir>
//
// Note on p: this solver reads ABSOLUTE pressure in Pa, not the kinematic p/rho the incompressible
// solvers use. A case copied from simpleFoam with p in m2/s2 will run and give nonsense, so the
// dimensions line is checked.

#include "check_setup.cuh"           // `brae check --setup` stops before the first step
#include "primitive_mesh.cuh"
#include "acmi_area_scaling.cuh"
#include "../common/read_surface_field.cuh"   // OF READ_IF_PRESENT for phi on restart
#include "fv_geometry.cuh"
#include "fv_patch.cuh"
#include "geometric_field.cuh"
#include "foam_field_reader.cuh"
#include "foam_field_writer.cuh"
#include "foam_dict.cuh"
#include "../common/solver_dispatch.cuh"   // readDdtSchemeWord
#include "fvc.cuh"
#include "device_simple_foam.cuh"
#include "thermo_parse.cuh"
#include "rho_simple_controls.cuh"
#include "turbulence_setup.cuh"   // readTurbulenceModel + readTurbulenceFields (shared with simpleFoam/pimpleFoam)
#include "patch_entry_lookup.cuh"   // findPatchEntry: OF patch/group/regex resolution
#include "brae_notice.cuh"   // noticeIgnored/Approximated/Defaulted: never drop an input silently
#include "start_time.cuh"   // OF startFrom latestTime/firstTime (shared with simpleFoam)
#include "residual_control.cuh"   // OF simpleControl::criteriaSatisfied (shared with simpleFoam)
#include "dict_audit.cuh"   // name every dict entry brae read and then ignored
#include "write_control.cuh"   // OF writeControl/writeInterval/purgeWrite cadence (shared with simpleFoam)
#include "brae_time.cuh"   // OF Time/functionObjectList lifecycle, owned centrally (not per solver)
#include "scalar_transport_fo.cuh"   // OF functionObjects::scalarTransport, on the device flux
#include "rhoSimpleFoamDriver_cpp.cuh"   // the OF-mirror host path this binary hands over to on request
#include "rhoSimpleFoamDriver.cuh"       // ...and the same solver on the device modules
#include "mrf_read.cuh"          // readCellZones (shared with the incompressible driver)
#include "fv_options.cuh"       // OF fv::options: the SAME framework the incompressible driver uses
#include "of_residual_log.cuh"   // BRAE_OF_LOG=1: OF-format per-solve residuals, for iteration-by-iteration diffing
#include "scheme_parse.cuh"        // parseFvSchemesControls
#include "radiationP1_cpp.cuh"      // the radiation fvOption's P1 model: read and refused here, run on the device
#include "device_P1.cuh"
#include "time_dict_writer.cuh"         // readUniformTimeIndex: the radiation model's runTime.timeIndex() at a restart
#include "linear_solver_setup.cuh" // readLinearSolverControls + readEnergySolverControls (shared with gpuSimpleFoam)
#include "coded_bc_setup.cuh"       // setupCodedBCs, codedMixedWriteEntries (shared with gpuSimpleFoam and gpuPimpleFoam)
#include "expr_bc_setup.cuh"        // setupExprBCs: exprFixedValue / exprMixed (shared with gpuSimpleFoam and gpuPimpleFoam)
#include "fan_pressure.cuh"           // collectFanPressure: fanPressure's curve and direction (shared with gpuSimpleFoam)
#include "pool_steps.cuh"   // what the loop tells the device pool and the host heap; the pool census
#include <cstdio>
#include <chrono>
#include <filesystem>   // READ_IF_PRESENT probe for rho
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>
#include <map>
#include <stdexcept>
#include <filesystem>
#include <cmath>
#include <algorithm>

using namespace brae;

namespace
{

// The pair each coupled thermal condition samples (unit TBAF), resolved as its mappedPatchBase resolves it: the mesh patch's
// own (turbulentTemperatureCoupledBaffleMixed, turbulentTemperatureRadCoupledMixed and humidityTemperatureCoupledMixed
// refCast it, and stop when the patch is not one), or thermalBaffle1D's, built from its T entry with NEARESTPATCHFACE and
// no offset (thermalBaffle1DFvPatchScalarField.C:98, mappedPatchBase.C:1424-1494). The sample patch is the entry's
// samplePatch, or the other patch of its coupleGroup (coupleGroupIdentifier::findOtherPatchID: the group's two patches in
// this mesh), its faces matched by nearestPatchFace (DeviceSimpleSolver::nearestPatchFaces: a collocated face). The
// neighbour's T must be the same condition (each refCasts it). thermalBaffle1D's owner, the lower patch index, holds the
// solid, its thickness and qs; the other side takes them through its map (:190-291).
void coupleThermalPatches(
    std::vector<ThermalPatch>& thermal,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& fvp,
    const std::vector<label>& bndOffsetOfPatch)
{
    const std::vector<PatchInfo>& infos = m.patches();
    for (ThermalPatch& tp : thermal)
    {
        if (!isCoupledThermalKind(tp.kind))
        {
            continue;
        }
        const std::size_t pi = static_cast<std::size_t>(tp.patchIndex);
        const std::string who = "brae: T patch '" + tp.name + "' (" + tp.type + "): ";
        const PatchInfo& own = infos[pi];
        // the patch itself, its sampling replaced below where the condition carries its own
        PatchInfo sample = own;
        std::string group;
        if (tp.kind == ThermalPatchKind::baffle1D)
        {
            // thermalBaffle1D's mappedPatchBase is its entry's, not the mesh patch's: no offset, whatever the mesh says
            sample.mappedOther.clear();
            sample.mappedOffsetMode.clear();
            sample.hasMappedOffset = false;
            sample.mappedOffsets.clear();
            sample.hasMappedOffsets = false;
            sample.hasMappedDistance = false;
            sample.mappedSampleMode = "nearestPatchFace";
            sample.mappedSampleRegion = tp.sampleRegion;
            sample.mappedSamplePatch = tp.samplePatch;
            group = tp.coupleGroup;
        }
        else
        {
            const std::string meshType = own.meshType.empty() ? own.type : own.meshType;
            if (meshType != "mappedWall" && meshType != "mappedPatch")
            {
                throw std::runtime_error(who + "patch type '" + meshType + "' not type 'mappedPatchBase' (the "
                                         "condition's constructor stops there, e.g. turbulentTemperatureCoupledBaffle"
                                         "MixedFvPatchScalarField.C:109-117).");
            }
            group = own.mappedCoupleGroup;
        }
        // sampleRegion() resolves through the coupleGroup when the region is not given, and sets the sample patch to the
        // group's other patch (mappedPatchBaseI.H:42-63); samplePatch() otherwise, falling back to the group (:68-90)
        std::string samplePatch = sample.mappedSamplePatch;
        if (!group.empty() && (sample.mappedSampleRegion.empty() || samplePatch.empty()))
        {
            std::vector<std::size_t> members;
            // the group's patches as groupPatchIDs holds them: a group that is also a patch's name dropped
            // (coupleGroupIdentifier.C:52-66, polyBoundaryMesh.C:93-103), so a patch then is in no such group
            for (std::size_t q = 0; q < infos.size(); ++q)
            {
                const std::vector<std::string> gs = lookupGroups(infos, infos[q]);
                if (std::find(gs.begin(), gs.end(), group) != gs.end())
                {
                    members.push_back(q);
                }
            }
            if (std::find(members.begin(), members.end(), pi) == members.end())
            {
                throw std::runtime_error(who + "Patch " + tp.name + " should be in patchGroup " + group
                                         + " (coupleGroupIdentifier::findOtherPatchID).");
            }
            if (members.size() != 2)
            {
                throw std::runtime_error(who + "couple patchGroup " + group + " has " + std::to_string(members.size())
                                         + " patches in this mesh; brae takes the pair in one mesh (a group of one "
                                         "patch samples another region, a multi-region solver's).");
            }
            samplePatch = infos[members[0] == pi ? members[1] : members[0]].name;
        }
        else if (samplePatch.empty())
        {
            throw std::runtime_error(who + "Supply either a patchName or a coupleGroup (mappedPatchBaseI.H:72-79).");
        }
        sample.type = "mappedPatch";
        sample.mappedSamplePatch = samplePatch;
        // nearestPatchFaces takes a region of this mesh only, which a coupleGroup resolved in it is
        if (!group.empty())
        {
            sample.mappedSampleRegion.clear();
        }
        tp.nbrMap = DeviceSimpleSolver::nearestPatchFaces(m, g, fvp[pi], sample, fvp);
        std::size_t nbrPi = fvp.size();
        for (std::size_t q = 0; q < fvp.size(); ++q)
        {
            if (fvp[q].name == samplePatch)
            {
                nbrPi = q;
            }
        }
        tp.nbrThermal = -1;
        for (std::size_t k = 0; k < thermal.size(); ++k)
        {
            if (static_cast<std::size_t>(thermal[k].patchIndex) == nbrPi)
            {
                tp.nbrThermal = static_cast<label>(k);
            }
        }
        if (tp.nbrThermal < 0 || thermal[static_cast<std::size_t>(tp.nbrThermal)].type != tp.type)
        {
            throw std::runtime_error(who + "its neighbour patch '" + samplePatch + "' carries "
                                     + (tp.nbrThermal < 0 ? std::string("another condition on T")
                                                          : "`" + thermal[static_cast<std::size_t>(tp.nbrThermal)].type
                                                            + "`")
                                     + "; OpenFOAM refCasts the neighbour's T to this condition and stops otherwise.");
        }
        tp.nbrPatchIndex = static_cast<label>(nbrPi);
        tp.nbrOffset = bndOffsetOfPatch[nbrPi];
        tp.nbrFaces = fvp[nbrPi].size;
    }
    // thermalBaffle1D: the owner's solid, thickness and qs on both sides
    for (ThermalPatch& tp : thermal)
    {
        if (tp.kind != ThermalPatchKind::baffle1D)
        {
            continue;
        }
        tp.owner = tp.patchIndex < tp.nbrPatchIndex;
        const ThermalPatch& o = tp.owner ? tp : thermal[static_cast<std::size_t>(tp.nbrThermal)];
        const std::string who = "brae: T patch '" + o.name + "' (" + o.type + "): ";
        if (o.thickness.size() != static_cast<std::size_t>(o.nFaces))
        {
            throw std::runtime_error(who + "Field thickness has not been specified for patch " + o.name
                                     + " (thermalBaffle1DFvPatchScalarField.C:233-240).");
        }
        if (!o.solidGiven)
        {
            throw std::runtime_error(who + "the owner of the pair carries no solid (transport, thermodynamics, "
                                     "equationOfState, specie), which OpenFOAM constructs from its entry (:205).");
        }
    }
    for (ThermalPatch& tp : thermal)
    {
        if (tp.kind != ThermalPatchKind::baffle1D || tp.owner)
        {
            continue;
        }
        const ThermalPatch& o = thermal[static_cast<std::size_t>(tp.nbrThermal)];
        const std::size_t n = static_cast<std::size_t>(tp.nFaces);
        tp.thickness.resize(n);
        tp.qs.resize(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            const std::size_t j = static_cast<std::size_t>(tp.nbrMap[i]);
            tp.thickness[i] = o.thickness[j];
            tp.qs[i] = o.qs[j];
        }
        tp.solidPower = o.solidPower;
        tp.solidKappa = o.solidKappa;
        tp.solidN0 = o.solidN0;
        tp.solidTref = o.solidTref;
    }
}

// A patch of the rho file whose value the registered rho holds for the whole run. createFields.H:12-23 reads rho with its
// file's conditions; pEqn.H:105 `rho = thermo.rho()` is GeometricField::operator= (GeometricField.C:1361-1394), whose
// boundary assignment a fixedValue ignores (fixedValueFvPatchField.H:202-217, every operator= empty), and pEqn.H:109
// rho.relax() is operator==(prevIter + alpha*(rho - prevIter)) (GeometricField.C:1089-1096), the held value blended
// with itself. Nothing in rhoSimpleFoam calls rho.correctBoundaryConditions(), so fixedRho's updateCoeffs never runs
// either. A plain fixedValue was assigned thermo's rho_b like a calculated patch. MEASURED with local OpenFOAM v2412 on
// the bc_rows rho fixture (tests/bc_rows/rows_defx.py, fixedValue-rho): the inlet written at iteration 20 is `fixedValue;
// uniform 1.5`, and 1.1589 (thermo's rho_b) where the same file says calculated.
// CONTROL BRAE_CONTROL_FIXED_VALUE_RHO_ASSIGNED=1: fixedValue assigned thermo's rho_b, as before
bool heldRhoPatch(const std::string& type)
{
    static const bool fixedValueAssigned = std::getenv("BRAE_CONTROL_FIXED_VALUE_RHO_ASSIGNED") != nullptr;
    return type == "fixedRho" || (type == "fixedValue" && !fixedValueAssigned);
}

} // namespace

int main(int argc, char** argv)
{
    try
    {
        // BRAE_SETUP_TIMING=1: elapsed seconds at each set-up milestone. Set-up is a long sequence of
        // one-off steps and when one hangs there is nothing in the log between the dictionary notices and
        // the first iteration to say which -- measured on gasMixing/injectorPipe, which sat in set-up for
        // over 12 minutes on a 74650-cell snappyHexMesh with no output at all.
        const auto t0__ = std::chrono::steady_clock::now();
        const bool timeSetup__ = (std::getenv("BRAE_SETUP_TIMING") != nullptr);
        auto mark__ = [&](const char* what)
        {
            if (!timeSetup__) return;
            const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0__).count();
            std::fprintf(stderr, "  [setup %7.2fs] %s\n", dt, what);
        };
        std::string caseDir = ".";
        for (int i = 1; i < argc; ++i)
        {
            const std::string a = argv[i];
            if (a == "-case" && i + 1 < argc) caseDir = argv[++i];
            // A POSITIONAL case directory, which every other brae solver accepts (gpuSimpleFoam.cu,
            // gpuPimpleFoam.cu) and this one did not: `brae myCase` dispatches here with argv forwarded
            // verbatim, and the case name was then dropped and the run silently made in the CURRENT
            // directory -- a different case, or a "no polyMesh" abort with the user's argument in hand.
            else if (!a.empty() && a[0] != '-') caseDir = a;
        }
        setCaseEnvironment(caseDir);   // FOAM_CASE, before any dictionary is read (argList.C:891-893)
        refuseSelectedDictionaries(caseDir);   // `select` in fvSchemes or fvSolution, as `brae` refuses it (solver_dispatch.cuh)

        // THE OF-MIRROR PATH, opt-in. `application rhoSimpleFoam` routes to this binary, whose body
        // below is the PRE-MIRROR implementation; the mirror is the re-port under this directory that
        // the gates measure (rhoCreateFields_cpp / rhoSimpleFoam_cpp, driven by
        // rhoSimpleFoamDriver_cpp). Selected exactly as the incompressible rebuild is
        // (BRAE_SIMPLEFOAM_V2, gpuSimpleFoam.cu), and like it, it REFUSES a case outside its envelope
        // by name rather than falling back here -- a silent fallback would report the mirror's name
        // over the old path's answer. Repointing the registry at the mirror is the later, gate-earned
        // step.
        // `1` runs the host reference (every module in C++, the gated ground truth); `cuda` runs the
        // same solver with the device modules doing the arithmetic. Both share the case parse, the
        // loop, the write cadence and the refusals -- only the equations move.
        if (const char* mirror = std::getenv("BRAE_RHOSIMPLEFOAM_MIRROR"))
        {
            const std::string sel(mirror);
            if (sel == "1" || sel == "cpu")  return cpu::rhoSimple::runMirror(caseDir);
            if (sel == "cuda" || sel == "2")
            {
                return gpu::rhoSimple::runMirrorCuda(caseDir);
            }
            if (!sel.empty())
                throw std::runtime_error(
                    "BRAE_RHOSIMPLEFOAM_MIRROR is '" + sel + "'; it selects which OF-mirror arm runs "
                    "and takes `1`/`cpu` (the host reference) or `cuda` (the device modules). Refusing "
                    "rather than falling through to the pre-mirror driver under a mirror request.");
        }

        const FoamDict controlDict = readDict(caseDir + "/system/controlDict");
        mark__("controlDict read");
        const FoamDict fvSolution = readDict(caseDir + "/system/fvSolution");
        mark__("fvSolution read");
        // Read here rather than at its point of use so the audit guard below can outlive it -- the guard
        // holds pointers and must be destroyed BEFORE the dicts it reports on.
        const FoamDict turbProps = readDict(caseDir + "/constant/turbulenceProperties");

        // E5: report on EVERY exit, refusals included. Declared after all three dicts so it is destroyed
        // first. The two stock tutorials most worth auditing (aerofoilNACA0012, angledDuct) both refuse on
        // fvOptions, so before this they were the only cases never audited.
        DictAuditScope audit;
        audit.add(controlDict, "system/controlDict");
        audit.addFvSchemes(caseDir);   // reported at scope exit, once every consumer has run
        audit.add(fvSolution, "system/fvSolution");
        audit.add(turbProps, "constant/turbulenceProperties");

        // Time at START-UP, before anything can refuse: the functionObject report must reach a user
        // whose case dies on an unsupported thermo or turbulence model. This placement is only possible
        // because the objects resolve their dependencies from the registry LATE (OF's arrangement) --
        // while they captured DeviceSimpleSolver& at construction, Time had to follow the solver.
        ObjectRegistry timeRegistry;
        mark__("turbulenceProperties read");
        const ThermoCoeffs tc = readThermoCoeffs(caseDir, &fvSolution);
        mark__("thermo read");   // share the dict so dict_audit sees these lookups
        const RhoSimpleControls rc = readRhoSimpleControls(fvSolution, tc.internalEnergy);

        PrimitiveMesh m;
        m.read(caseDir + "/constant/polyMesh");
        // A mappedWall is a wall (PrimitiveMesh::runMappedWallsAsWalls); the boundary file's type stays in meshType for the
        // coupled thermal conditions that sample through it (coupleThermalPatches)
        m.runMappedWallsAsWalls();
        mark__("mesh read");
        FvGeometry g;
        // cyclicACMI splits the coincident interface faces' areas before cell volumes are computed;
        // on a mesh without one this is exactly g.build + buildPatches.
        std::vector<FvPatch> fvpBuilt;
        // ...once: a scale that changes with time is refused (refuseACMITimeVaryingScale)
        refuseACMITimeVaryingScale(m, "rhoSimpleFoam");
        {
            std::vector<AMIInterface> amisInit;
            buildGeometryPatchesAndAMI(m, g, fvpBuilt, amisInit, 0, laminarStokesCase(&turbProps));
        }
        mark__("geometry built");
        const std::vector<FvPatch> fvp = std::move(fvpBuilt);
        const label nC = m.nCells();
        timeRegistry.store("mesh", &m);
        timeRegistry.store("geometry", &g);
        timeRegistry.store("patches", &fvp);

        // C6: startFrom was ignored here -- the start directory was hardcoded to "0", so `startFrom
        // latestTime` (the standard way to CONTINUE a compressible run) silently restarted from scratch
        // and then converged to a perfectly good answer, having discarded the restart.
        mark__("patches built");
        const StartTime start = resolveStartTime(caseDir, controlDict);
        const std::string startName = start.name;
        const std::string t0 = caseDir + "/" + startName;
        // The ABSOLUTE time this run begins at. endTime is absolute too (OF's Time::run() tests
        // value() < endTime - 0.5*deltaT), so the run length is endTime - startTime -- see the loop.
        const scalar tStart = static_cast<scalar>(start.value);
        // Neither this path nor its step maintains a per-step boundary (fanPressure: gpuPimpleFoam's collect* are not
        // wired here) or evaluates an `expression` uniformValue on p; each would hold its file `value` for the
        // whole run. Refused by name where the type still exists (frozen_bc_guard.cuh). The coded pair is maintained on
        // U, p, k and epsilon|omega (setupCodedBCs below, in rhoSimpleStep's momentum assembly, as gpuSimpleFoam's), and
        // refused on T, whose energy assembly runs no snippet. CONTROL BRAE_CONTROL_RHO_CODED_UNWIRED=1: refused on every
        // field, as before. BRAE_CONTROL_RHO_PER_STEP_UNGUARDED=1: the per-step guard off, as before. An
        // `expression` on T is evaluated at the EEqn (DeviceSimpleSolver::evaluateTExpressions, bound below).
        const bool perStepGuard = std::getenv("BRAE_CONTROL_RHO_PER_STEP_UNGUARDED") == nullptr;
        const char* const frozenWho = "rhoSimpleFoam's default device path";
        // exprFixedValue / exprMixed: this path evaluates them at every update (setupExprBCs below), so the factory builds
        // them; CONTROL BRAE_CONTROL_RHO_CODED_UNWIRED=1 refuses them with the coded pair
        static const bool codedUnwired = std::getenv("BRAE_CONTROL_RHO_CODED_UNWIRED") != nullptr;
        patchExpressionsEvaluated() = !codedUnwired;
        // a timeVaryingMappedFixedValue U patch with more than one boundaryData time: DeviceSimpleSolver interpolates it at
        // the iteration's time at every update of U (updateTimeVaryingMappedU), so the reader reads the table on U
        timeVaryingMappedTableFields() = {"U"};
        // ...and a freestream U patch whose freestreamBC is one with a time table: DeviceSimpleSolver re-evaluates it into the
        // refValue at the same updates (updateTimeVaryingMappedU)
        freestreamBCTableFields() = {"U"};
        // ...and the volScalarFields OpenFOAM's rhoSimpleFoam registers, for flowRateInletVelocity's and
        // flowRateOutletVelocity's `rho <name>` (flowRateDensity): MEASURED with local OpenFOAM v2412 on the
        // row fixture (heRhoThermo, kOmegaSST), at every update of U's patches (a codedFixedValue printing
        // db().sortedNames("volScalarField"))
        registeredScalarFields() = {
            "(1|A(U))", "T", "alphat", "e", "k", "nut", "omega", "p", "pPrevIter", "rho", "rhoPrevIter",
            "thermo:alpha", "thermo:mu", "thermo:psi", "thermo:rho"
        };
        // ...of which DeviceSimpleSolver hands the update heRhoThermo's thermo:rho as it stands there (thermoRhoBoundary,
        // which refuses it under a psiThermo)
        carriedDensityFields() = {"thermo:rho"};
        const FieldData<vector> UFd = readField<vector>(t0 + "/U");
        const FieldData<scalar> pFd = readField<scalar>(t0 + "/p");
        const FieldData<scalar> TFd = readField<scalar>(t0 + "/T");
        refuseEnergyTypeOnT(TFd, frozenWho);
        refuseCalculatedT(TFd, m.patches(), frozenWho);
        if (perStepGuard)
        {
            // the mapped family on U, re-sampled by DeviceSimpleSolver as on simpleFoam's path (updateMappedInlets,
            // updateOutletMappedU). CONTROL BRAE_CONTROL_MAPPED_UNMAINTAINED=1: refused, as before
            const bool mappedMaintained = std::getenv("BRAE_CONTROL_MAPPED_UNMAINTAINED") == nullptr;
            // the synthetic-turbulence inlets on U: DeviceSimpleSolver draws them once an iteration at rhoSimpleStep's
            // momentum assembly (updateDfmInlets), by the iteration's clock the loop below hands it (setSteadyInletClock)
            refuseFrozenPerStepBC(UFd, "U", frozenWho, /*codedMaintained=*/!codedUnwired, /*fluxVelocityMaintained=*/true,
                                  /*fanMaintained=*/false, /*fixedMeanMaintained=*/false,
                                  /*mappedMaintained=*/mappedMaintained, /*advectiveMaintained=*/false,
                                  /*turbulentInletMaintained=*/true);
            // swirlFlowRateInletVelocity divides its normal velocity by rho_b at every updateCoeffs under this solver's
            // mass flux (swirlFlowRateInletVelocityFvPatchVectorField.C:178-184): DeviceSimpleSolver::updateSwirlFlowRateMassU
            // fixedMean on p: DeviceSimpleSolver::updateFixedMean at the pressure assembly, p.relax()'s blend after it.
            // A fan on p: its jump at every pressure assembly and at pEqn.H:100-103's evaluate, from the mass flux over rho's
            // patch value (DeviceSimpleSolver::computeFanJump, jumpPairRho). fanPressure: its p0 shifted by the curve at
            // gSum(phi/rho) wherever updateTotalPressure runs (setFanPressure below)
            refuseFrozenPerStepBC(pFd, "p", frozenWho, !codedUnwired, /*fluxVelocityMaintained=*/false,
                                  /*fanMaintained=*/true, /*fixedMeanMaintained=*/true);
            // ...and outletMappedUniformInletHeatAddition on T, updated at the EEqn (DeviceSimpleSolver::updateTHeatAddition);
            // the factory builds no other member of the family on a scalar
            refuseFrozenPerStepBC(TFd, "T", frozenWho, /*codedMaintained=*/false, /*fluxVelocityMaintained=*/false,
                                  /*fanMaintained=*/false, /*fixedMeanMaintained=*/false,
                                  /*mappedMaintained=*/mappedMaintained);
        }
        refuseFrozenExpressionBC(pFd, "p", frozenWho);
        // `useImplicit true` on the fields rhoSimpleFoam solves (refuseUseImplicit has where OpenFOAM reads it): U, whose
        // momentum solve runs whatever momentumPredictor says (UEqn.H:19) and stops on it (fvMatrixSolve.C:116-120); p,
        // whose pEqn/pcEqn solve assembles the patch (pEqn.H:44, :72, pcEqn.H:52, :83); T, whose flags he takes
        // (heThermo.C:86) for the EEqn's assembled solve (EEqn.H:26), but for turbulentTemperatureRadCoupledMixed, whose
        // useImplicit this path carries (ThermalPatch::useImplicit, DeviceSimpleSolver::setThermalPatches), and
        // fixedIncidentRadiation, which never reads the flag (refuseUseImplicit). G: where the radiation model is read.
        // k, epsilon, omega and nut: readTurbulenceFields' guard. rho and alphat: below, where they are read. They were
        // read past before (unit VFUI)
        refuseUseImplicit(UFd, "U", frozenWho);
        refuseUseImplicit(pFd, "p", frozenWho);
        refuseUseImplicit(TFd, "T", frozenWho, "compressible::turbulentTemperatureRadCoupledMixed");
        // BRAE_CONTROL_EXPRESSION_FROZEN=1: T's expression is not bound and its patch holds the file `value`, as before
        // this path evaluated it (tests/rho_default_t_expression_vs_openfoam.sh's control)
        const bool tExprFrozen = std::getenv("BRAE_CONTROL_EXPRESSION_FROZEN") != nullptr;
        // evaluateTExpressions carries uniformFixedValue's `uniformValue` only; an expression under another type
        // keeps the refusal
        for (const auto& b : TFd.boundary)
        {
            if (b.hasPatchExpr && b.type != "uniformFixedValue" && !tExprFrozen)
            {
                throw std::runtime_error(std::string("brae: ") + frozenWho + " builds T patch '" + b.name + "' of type '"
                                         + b.type + "' with an `expression` uniformValue and never evaluates it; it "
                                         "evaluates one under uniformFixedValue only. Refusing rather than holding the "
                                         "patch at its `value`.");
            }
        }
        // uniformFixedValue on T with a `table` uniformValue: OpenFOAM evaluates it at every updateCoeffs
        // (uniformFixedValueFvPatchField.C:171-182), which this path does where it evaluates T's expressions (setTTables,
        // bound below). Claimed here, so the factory builds the patch as the fixed value it is between evaluations: the
        // file's `value`, or without one the table at the start time, as the dictionary constructor evaluates it
        // (uniformFixedValueFvPatchField.C:69-76). It refused the table by name before (Arrhenius 6698956). CONTROL
        // BRAE_CONTROL_RHO_T_TABLE_FROZEN=1: built at that value and never evaluated again.
        static const bool tTableFrozen = std::getenv("BRAE_CONTROL_RHO_T_TABLE_FROZEN") != nullptr;
        FieldData<scalar> TFdBuild = readField<scalar>(t0 + "/T");
        for (auto& b : TFdBuild.boundary)
        {
            if (b.type == "uniformFixedValue" && b.hasUniformValueTable && b.unsupportedFunction1 == "table")
            {
                b.unsupportedFunction1.clear();
                if (!b.hasValue)
                {
                    b.valueUniform = true;
                    b.uniformValue = b.uniformValueTable.value(static_cast<scalar>(start.value));
                    b.hasValue = true;
                }
            }
        }
        // maxwellSlipU's valueFraction is recomputed at U's updates by DeviceSimpleSolver::updateMaxwellSlipU (bound below),
        // and fixedShearStress's value (updateFixedShearStressU), fluxCorrectedVelocity's evaluate (updateFluxCorrectedU)
        // and rotatingPressureInletOutletVelocity's directionMixed value from its refValue
        // (deviceUpdatePressureInletOutletVelocity) are made there too, so the factory is told this driver builds them;
        // supersonicFreestream's refValue and valueFraction too (updateSupersonicFreestreamU),
        // pressurePIDControlInletVelocity's controller on the mass flux (updatePIDControlU), the opening baffles'
        // open fraction and areas (updateActiveBaffles), and swirlFanVelocity's jump under the mass flux
        // (updateSwirlJump; setCompressible refuses what it does not form)
        GeometricField<vector> U = [&]()
        {
            MaxwellSlipScope carried;
            GenericUpdateScope genericCarried(carriesFixedShearStress | carriesFluxCorrectedVelocity | carriesRotatingPiov
                                              | carriesSupersonicFreestream | carriesPressurePIDControl
                                              | carriesActiveBaffle | carriesSwirlFanVelocity);
            return buildField<vector>(UFd, fvp, nC);
        }();
        // totalPressure's high-speed branch (psi named), rotatingTotalPressure's rotation, syringePressure's and
        // plenumPressure's state on p are carried by DeviceSimpleSolver (updateTotalPressure with setTotalPressurePsi below,
        // updatePressureFamilyState), so the factory is told this driver builds them
        GeometricField<scalar> p = [&]()
        {
            // ...and fan, fixedJump, uniformJump and porousBafflePressure on a cyclic pair (computeFanJump; what the mass
            // flux needs of the last and the first is refused by name at setCompressible where it is not formed), and
            // outletMachNumberPressure's value (updateOutletMachP)
            PressureFamilyScope carried(carriesTotalPressurePsi | carriesRotatingTotalPressure | carriesSyringePressure
                                        | carriesPlenumPressure | carriesJumpCyclic | carriesOutletMachNumber, tStart);
            // ...and fixedMeanOutletInlet's refValue on p, updated with fixedMean's (setGenericUpdates)
            GenericUpdateScope genericCarried(carriesFixedMeanOutletInlet);
            return buildField<scalar>(pFd, fvp, nC);
        }();
        // T's thermal conditions (wallHeatTransfer, externalWallHeatFluxTemperature, lumpedMassWallTemperature,
        // totalFlowRateAdvectiveDiffusive, totalTemperature, inletOutletTotalTemperature) are recomputed at every EEqn
        // assembly by DeviceSimpleSolver::updateThermalPatches (bound below), so the factory is told this driver builds them
        GeometricField<scalar> T = [&]()
        {
            ThermalPatchScope carried;
            // ...and the coupled ones of unit TBAF (thermalBaffle1D, turbulentTemperatureCoupledBaffleMixed,
            // turbulentTemperatureRadCoupledMixed, humidityTemperatureCoupledMixed), the same way over their pair
            ThermalCouplingScope coupled;
            return buildField<scalar>(TFdBuild, fvp, nC);
        }();
        U.evaluateBoundary();
        p.evaluateBoundary();
        T.evaluateBoundary();
        // a uniformNormalFixedValue, rotatingWallVelocity or timeVaryingMappedFixedValue patch on U or p with a `value` holds
        // it until the field's first update (fvPatchField::startFromValue; DeviceSimpleSolver::applyMappedStart at the first
        // momentum and pressure assemblies, the shared ones rhoSimpleStep runs): OpenFOAM's dictionary constructors read the
        // value and evaluate only without one (uniformNormalFixedValueFvPatchVectorField.C:56-63,
        // rotatingWallVelocityFvPatchVectorField.C:63-67), so compressibleCreatePhi.H's flux and validate()'s grad(U) read it,
        // and the first fvMatrix on the field replaces it (fvMatrix.C:396). This driver evaluated it here, as simpleFoam's
        // did before. T is not handed over at an update on this path, so it keeps its evaluate. MEASURED on the bc_rows
        // rhoSimpleFoam/rotatingWallVelocity row: nut 7.8e-06 from OpenFOAM's at iteration 20 with the evaluated value from
        // the start, 2.8e-12 with the file's (Arrhenius 6706493, 6708647). CONTROLS (in the patches):
        // BRAE_CONTROL_START_VALUE_EVALUATED=1, BRAE_CONTROL_MAPPED_AT_CONSTRUCTION=1.
        startMappedFromValue<vector>(U.boundary);
        startMappedFromValue<scalar>(p.boundary);
        // ...and T's uniformFixedGradient and uniformMixed patches with a `value` (fvPatchField::keepsFileValue), which
        // OpenFOAM's dictionary constructors read (uniformFixedGradientFvPatchField.C:74-81, uniformMixedFvPatchField.C
        // :111-118) and its thermo is built on (heThermo.C:79): the energy boundary holds he of that value until the first
        // energy solve (DeviceSimpleSolver::holdEnergyStart, below). MEASURED on the bc_rows rhoSimpleFoam/
        // uniformFixedGradient row (T's top, uniformGradient 2000, value 350): k 8.9e-05 from OpenFOAM at iteration 20 with
        // T evaluated from the start, and OpenFOAM's own plain fixedGradient on the same entries 2.9e-12 from that brae run
        // (Arrhenius 6712045, a local v2412 run); held, 2.9e-12 (6715316), and uniformMixed's two T arms 2.8e-12 (6715584).
        // CONTROL BRAE_CONTROL_START_VALUE_EVALUATED=1: evaluated, as before (8.927e-05 and 1.669e-04 again, 6715593).
        startHeldFromValue<scalar>(T.boundary);

        // Initial density, so the starting flux is a MASS flux like every later one. Without this the
        // first pressure equation sees a volumetric phiHbyA and the first iteration is inconsistent.
        //
        // OF createFields.H builds rho with IOobject::READ_IF_PRESENT:
        //     volScalarField rho(IOobject("rho", runTime.timeName(), mesh, READ_IF_PRESENT, AUTO_WRITE),
        //                        thermo.rho());
        // so a restart resumes the STORED density -- which carries rho.relax()'s history and is NOT
        // reproducible from p/(R*T). Only visible when rho is actually relaxed: with relaxRho = 1 the
        // stored and recomputed densities are identical, which is why every rho-1.0 duct in validation/
        // is blind to this. On naca0012 (rho 0.01), 5 iterations restarted from OF's 100/, reading vs
        // recomputing is worth 4131x on rho, 1381x on p, 583x on U, 155x on T -- validation/
        // restart_vs_openfoam.sh, which carries that comparison as its own negative control.
        //
        // Both HALVES matter: the internal field feeds th.rho (what phiHbyA interpolates) and the
        // boundary feeds rhoBndP_ (NOT rhoBnd_, which is thermo.rho() at the boundary and stays live).
        const std::string rhoPath = t0 + "/rho";
        const bool haveRhoFile = std::filesystem::exists(rhoPath);
        GeometricField<scalar> rhoIO;
        FieldData<scalar> rhoFd;
        if (haveRhoFile)
        {
            // fixedRho holds its value on this path (DeviceSimpleSolver::setFixedRho, below)
            FixedRhoScope fixedRho;
            rhoFd = readField<scalar>(rhoPath);
            refuseUseImplicit(rhoFd, "rho", frozenWho, nullptr,
                              "rhoSimpleFoam solves no matrix of rho (createFields.H:12-23 reads it, pEqn.H:105 and "
                              "pcEqn.H:118 assign it)");
            rhoIO = buildField<scalar>(rhoFd, fvp, nC);
            // every other condition whose operator= is empty (the fixedValue and mixed families, mixedFvPatchField.H:
            // 303-317) is held by `rho = thermo.rho()` too (heldRhoPatch), at whatever its own construction set, which
            // brae does not reproduce for it: refused by name rather than assigned thermo's rho_b
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                const PatchFieldData<scalar>* e = findPatchEntry(rhoFd.boundary, fvp[pi]);
                if (e && rhoIO.boundary[pi] && !rhoIO.boundary[pi]->ofAssignmentWritesValue() && e->type != "fixedRho"
                    && e->type != "fixedValue")
                {
                    throw std::runtime_error("brae: rho patch '" + fvp[pi].name + "' is `" + e->type + "`, whose "
                                             "assignment is empty: OpenFOAM's `rho = thermo.rho()` leaves it as its "
                                             "construction set it for the whole run (pEqn.H:105, fixedValueFvPatchField.H:"
                                             "202-217, mixedFvPatchField.H:303-317). brae holds fixedValue and fixedRho; "
                                             "this one is not ported.");
                }
                // a held fixedValue as OpenFOAM constructs it, its value the file's (fvPatchField's dictionary
                // constructor reads `value`): brae's FixedValuePatchField fills its value at evaluate() only, and the seeds
                // below and setFixedRho read it before any. MEASURED on Arrhenius (job 6818533, the bc_rows fixedValue-rho
                // row): unevaluated, the held inlet rho was 0 and T diverged to NaN by iteration 20
                if (e && e->type == "fixedValue" && heldRhoPatch(e->type))
                {
                    rhoIO.boundary[pi]->evaluate(rhoIO.internal);
                }
            }
        }

        // OF createFields.H: `volScalarField rho(IOobject(..., READ_IF_PRESENT, ...), thermo.rho())`.
        // thermo.rho() -- NOT p/(R*T). They coincide only for a perfect gas; for `properties liquid` the
        // thermo density is the NSRDS rho(T) correlation and has no pressure dependence at all.
        //
        // THIS SEEDS TWO THINGS, AND BOTH WERE WRONG ON THE LIQUID PATH: the flowRateInletVelocity patch
        // (gSum(rho*magSf) below) and the initial mass flux fvc::rhoFlux(rho0, U, ...). squareBendLiq
        // ships no 0/rho, so rho0 fell back to the gas EOS and gave 1e5/(287.058*300) = 1.1612 kg/m3 --
        // air -- against water's 994.51. Measured as an inlet velocity, and hence a grad(U) at the 400
        // inlet cells, exactly 861.174x OF's, which is 1000/1.1612 to seven digits.
        std::vector<scalar> rho0(nC);
        if (haveRhoFile) rho0 = rhoIO.internal;
        else if (tc.model == ThermoModel::liquidH2O)
            for (label i = 0; i < nC; ++i)
                rho0[i] = H2OLiquid::rho(std::min(std::max(T.internal[i], H2OLiquid::Tt), H2OLiquid::Tc));
        else for (label i = 0; i < nC; ++i) rho0[i] = p.internal[i] / (tc.R * T.internal[i]);

        // Flat boundary half in DeviceBoundary order (patch order = DeviceMesh bndCell order), empty on
        // a fresh start so revalidateAfterThermo() takes OF's thermo.rho() fallback.
        std::vector<scalar> rhoBnd0;
        // An empty patch's faces take the cell's rho, what thermo's boundary rho holds there in brae's flat boundary arrays
        // (an empty p and T evaluate to the cell): OpenFOAM's emptyFvPatchField is zero-sized, so the file carries no values,
        // and brae's EmptyPatchField is built zero-filled to the patch's size (fvPatchField(p)). Those zeros became the
        // registered rho's (rhoBndP_) on every empty face of a restart, where Ekp's p_b/rho_b divides by them: on
        // validation/naca0012 restarted from OpenFOAM's 100 with phi and rho read (validation/restart_vs_openfoam.sh), T was
        // NaN and U 3.4e+10 after five iterations (Arrhenius 6304580). CONTROL BRAE_CONTROL_RHO_SEED_EMPTY_ZERO=1: the zeros,
        // as before.
        static const bool seedEmptyZero = std::getenv("BRAE_CONTROL_RHO_SEED_EMPTY_ZERO") != nullptr;
        // ...and a coupled pair's faces take none: the flat boundary arrays run over the non-coupled patches only
        // (buildDeviceBoundary), and a seed carrying the pair's faces too was the wrong size, so revalidateAfterThermo
        // dropped it for thermo's rho(p_b, T_b) at the read state, which is not the registered rho the file holds (that
        // is thermo.rho() of the EEqn before the last pressure solve, relaxed). MEASURED on the bc rows' rhoSimpleFoam
        // fixedJump baffle restarted at step 10: the registered rho on the inlet was 1.15919535676 at step 11 against the
        // file's and the continuous run's 1.15933350713 (1.2e-04), on the walls 1.5e-04 (Arrhenius 6798411). CONTROL
        // BRAE_CONTROL_RHO_RESTART_RHO_BOUNDARY_THERMO=1: no seed, thermo's rho on the boundary, as before.
        static const bool restartRhoBoundaryThermo = std::getenv("BRAE_CONTROL_RHO_RESTART_RHO_BOUNDARY_THERMO") != nullptr;
        if (haveRhoFile)
        {
            for (std::size_t pi = 0; pi < rhoIO.boundary.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                const std::vector<scalar>& v = rhoIO.boundary[pi]->value();
                if (fvp[pi].type == "empty" && !seedEmptyZero)
                {
                    for (label i = 0; i < fvp[pi].size; ++i)
                    {
                        const label c = fvp[pi].faceCells[static_cast<std::size_t>(i)];
                        rhoBnd0.push_back(rhoIO.internal[static_cast<std::size_t>(c)]);
                    }
                }
                else
                {
                    rhoBnd0.insert(rhoBnd0.end(), v.begin(), v.end());
                }
            }
        }

        // ...and its PATCH values, which createFields.H's `rho` carries too: the file's on a restart, thermo.rho()'s
        // otherwise, the equation of state at p's and T's patch values as constructed (a totalPressure inlet's
        // `value`, a fixed T's). They weight the two things seeded from rho below, flowRateInletVelocity's
        // gSum(rho*magSf) and the first flux. An empty patch takes none (it has no flux), nor a coupled one the flux
        // interpolates across; a coupled interface this driver keeps uncoupled takes the interpolated density it
        // took before. CONTROL BRAE_CONTROL_RHO_FLUX_CELL_DENSITY=1: the adjacent cell's density in both, and the first
        // flux interpolate(rho)*flux(U), as before.
        const bool rhoFluxCellDensity = std::getenv("BRAE_CONTROL_RHO_FLUX_CELL_DENSITY") != nullptr;
        const SurfaceScalarField rho0Interp = fvc::interpolate(rho0, m, g, fvp);
        std::vector<std::vector<scalar>> rho0Patch(fvp.size());
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (fvp[pi].coupled || fvp[pi].type == "empty")
            {
                continue;
            }
            if (isCoupledInterfaceType(fvp[pi].type))
            {
                rho0Patch[pi] = rho0Interp.boundary[pi];
                continue;
            }
            const std::size_t n = static_cast<std::size_t>(fvp[pi].size);
            const std::vector<scalar>& pb = p.boundary[pi]->value();
            const std::vector<scalar>& Tb = T.boundary[pi]->value();
            const std::vector<scalar>* rb = haveRhoFile ? &rhoIO.boundary[pi]->value() : nullptr;
            if (pb.size() != n || Tb.size() != n || (rb && rb->size() != n))
            {
                throw std::runtime_error("brae: patch '" + fvp[pi].name + "' carries " + std::to_string(pb.size()) + " p, "
                                         + std::to_string(Tb.size()) + " T and " + std::to_string(rb ? rb->size() : n)
                                         + " rho values for its " + std::to_string(n) + " faces; the first flux needs "
                                         "the registered rho on every one");
            }
            rho0Patch[pi].resize(n);
            for (std::size_t i = 0; i < n; ++i)
            {
                if (rb)
                {
                    rho0Patch[pi][i] = (*rb)[i];
                }
                else if (tc.model == ThermoModel::liquidH2O)
                {
                    rho0Patch[pi][i] = H2OLiquid::rho(std::min(std::max(Tb[i], H2OLiquid::Tt), H2OLiquid::Tc));
                }
                else
                {
                    rho0Patch[pi][i] = pb[i] / (tc.R * Tb[i]);
                }
            }
        }

        // flowRateInletVelocity, seeded with the REGISTERED density -- OF's ordering, reproduced.
        //
        // createFields.H builds `rho` (line 12) BEFORE `U` (line 26), so when OF constructs the patch and
        // evaluate()s it, updateCoeffs() finds the registered rho and takes
        //     if (db().foundObject<volScalarField>(rhoName_)) updateValues(rhop);
        // i.e. the REAL patch density. `rhoInlet` is the OTHER branch, reached only when no rho field is
        // registered -- rhoSimpleFoam always registers one, so OF never uses it here. squareBend's
        // `rhoInlet 0.5` is even commented "Guess for rho", and OF ignores it.
        //
        // brae reads U before p and T, so at construction it had no density and fell back to rhoInlet.
        // Measured on squareBend: avgU 467.9 against OF's 611.7, ratio 1.3074, and the inlet momentum
        // boundaryCoeffs 0.765x OF's while every internalCoeff matched to 8 s.f.
        //
        // ONLY WHERE THE CASE GAVE NO `value`. OpenFOAM's dict constructor is
        //     if (!this->readValueEntry(dict)) { evaluate(...); }
        // (flowRateInletVelocityFvPatchVectorField.C:93-97) -- the file's `value` wins outright, and the
        // computed avgU replaces it only at the first updateCoeffs, which is INSIDE the momentum matrix
        // constructor and therefore AFTER compressibleCreatePhi.H has already built phi from the seeded U.
        // Re-seeding unconditionally moved brae's initial flux away from OpenFOAM's. Measured on
        // validation/rhoFR against real OpenFOAM at tolerance 1e-14 / relTol 0, by the seed alone:
        //     no `value` (OF evaluates too)     U 4.8e-12 at t=1,  1.1e-11 at t=20   <- this driver's floor
        //     `value uniform (5 0 0)` (shipped) U 6.5e-06,         1.5e-06
        //     `value uniform (0 0 0)`           U 2.7e-02,         6.5e-03
        // the last being OpenFOAM's own angledDuctExplicitFixedCoeff tutorial's entry, so it is a live
        // configuration and not a synthetic seed. OpenFOAM's own seeded and unseeded answers differ by
        // exactly 6.5e-06 too, so what brae was computing with a `value` was OpenFOAM's answer WITHOUT one.
        //
        // The rho below is the registered rho's PATCH value (rho0Patch), what OpenFOAM's updateValues sums
        // (.C:217-220), and the initial flux below weights U_b by the same one. It was the adjacent cell's in
        // both, which kept the product rho*U_b at the prescribed mdot/A (with T's inlet at 600 K against a
        // 300 K interior brae seeded 5.168 and OpenFOAM 10.336, every field within 2.7e-12) -- keep them paired.
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (U.boundary[pi]->bcCategory() != 9) continue;          // 9 = mass-form flowRateInletVelocity
            if (U.boundary[pi]->flowRateHadValue()) continue;         // the case's `value` is OF's answer here
            const scalar mdot = U.boundary[pi]->flowRateValue();
            scalar sumRhoA = 0.0;
            for (label i = 0; i < fvp[pi].size; ++i)
            {
                const label c = fvp[pi].faceCells[i];
                const scalar rhoF = rhoFluxCellDensity ? rho0[c] : rho0Patch[pi][static_cast<std::size_t>(i)];
                sumRhoA += rhoF * fvp[pi].magSf[i];                   // gSum(rho*magSf), OF updateValues()
            }
            if (sumRhoA <= 0.0) continue;
            const scalar avgU = -mdot / sumRhoA;
            std::vector<vector> v(fvp[pi].size);
            for (label i = 0; i < fvp[pi].size; ++i) v[i] = avgU * fvp[pi].nf[i];
            U.boundary[pi]->setValue(v);
        }

        // OF compressibleCreatePhi.H builds phi with IOobject::READ_IF_PRESENT, so a restart resumes the
        // stored conservative MASS flux; rhoFlux(rho0,U) is only OF's fresh-start fallback. Recomputing it
        // unconditionally began every restart from a flux the pressure equation had never corrected.
        // The fresh start's flux is linearInterpolate(rho*U) & mesh.Sf() (compressibleCreatePhi.H): the product interpolated
        // on an internal face, not interpolate(rho)*interpolate(U), and rho_b*U_b on a patch face, rho_b the registered rho's
        // (rho0Patch). brae weighted every boundary face by its cell's density. MEASURED on validation/rhoTP from 0 (S3 of
        // tests/rho_update_points_vs_openfoam.sh, totalPressure p0 100200 and pressureInletOutletVelocity on the inlet),
        // every solve pinned, against OpenFOAM's instrumented rhoSimpleFoam (tools/dumpPEqn): the flux the first momentum
        // assembly is convected by 2.0e-03 off on every inlet face, exactly 100200/100000, every other face within 6e-16,
        // and U 1.4e-03 off after the predictor (Arrhenius 6301685).
        SurfaceScalarField phiStart;
        if (rhoFluxCellDensity)
        {
            phiStart = fvc::rhoFlux(rho0, U, m, g, fvp);
        }
        else
        {
            std::vector<vector> rhoU(static_cast<std::size_t>(nC));
            for (label c = 0; c < nC; ++c)
            {
                rhoU[static_cast<std::size_t>(c)] = rho0[static_cast<std::size_t>(c)] * U.internal[static_cast<std::size_t>(c)];
            }
            std::vector<std::vector<vector>> rhoUPatch(fvp.size());
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (rho0Patch[pi].empty())
                {
                    continue;
                }
                const std::vector<vector>& ub = U.boundary[pi]->value();
                rhoUPatch[pi].resize(rho0Patch[pi].size());
                for (std::size_t i = 0; i < rho0Patch[pi].size(); ++i)
                {
                    rhoUPatch[pi][i] = rho0Patch[pi][i] * ub[i];
                }
            }
            phiStart = fvc::flux(rhoU, rhoUPatch, m, g, fvp);
        }
        // ...read strictly first, to know whether every coupled pair's face flux came with it (a coupled fvsPatchField's
        // `value` is MUST_READ, coupledFvsPatchField.H:89): only then is the pair's flux restored after the solver is
        // built (below), as gpuSimpleFoam does. A write without it is read as before. One read in the usual case.
        bool phiPairsValued = false;
        const SurfaceScalarField phi = [&]()
        {
            const std::string phiPath = t0 + "/phi";
            if (std::filesystem::exists(phiPath) || std::filesystem::exists(phiPath + ".gz"))
            {
                try
                {
                    SurfaceScalarField strict = readSurfaceField(phiPath, fvp, m.nInternalFaces(), true);
                    phiPairsValued = true;
                    return strict;
                }
                catch (const std::runtime_error&)
                {
                    // a pair with no value, or any other defect, which the plain read below reports again
                }
            }
            return readPhiIfPresent(t0, fvp, m.nInternalFaces(), std::move(phiStart));
        }();

        // Resolve pMaxFactor/pMinFactor into absolute limits the way OF does: the reference is taken from
        // the p BOUNDARY values (pressureControl.C scans p.boundaryField() over patches that fix a value).
        // Without a fixed-pressure patch OF errors out and tells the user to give pMax/pMin directly, so
        // brae does the same rather than inventing a reference from the internal field.
        {
            RhoSimpleControls& rcm = const_cast<RhoSimpleControls&>(rc);
            if (rcm.pMaxFactor > 0.0 || rcm.pMinFactor > 0.0)
            {
                // OF scans ONLY the patches that FIX a value (pressureControl.C:75-77:
                // `if (pbf[patchi].fixesValue())`), because pMaxFactor/pMinFactor scale a KNOWN reference
                // pressure -- a zeroGradient or calculated patch carries whatever the field currently
                // holds there, which is not a reference at all. brae scanned every patch, so on a case
                // with a non-uniform initial p the zeroGradient patches dragged the reference and the
                // limits came out different from OF's. Identical on a uniform initial p, which is why
                // every gate agreed.
                scalar pRefMax = -1e300;
                scalar pRefMin = 1e300;
                for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                {
                    if (!p.boundary[pi]->fixesValue()) continue;
                    const std::vector<scalar>& bv = p.boundary[pi]->value();
                    for (scalar v : bv)
                    {
                        pRefMax = std::max(pRefMax, v);
                        pRefMin = std::min(pRefMin, v);
                    }
                }
                if (pRefMax <= -1e299)
                {
                    throw std::runtime_error(
                        "brae: SIMPLE/pMaxFactor or pMinFactor given, but NO pressure patch fixes a value, "
                        "so there is no reference pressure to scale. OpenFOAM refuses the same case "
                        "(pressureControl.C: \"pressure limits are not set\"). Specify absolute pMax/pMin "
                        "instead, or give the case a fixedValue pressure patch.");
                }
                if (rcm.pMaxFactor > 0.0) { rcm.pMaxLimit = pRefMax * rcm.pMaxFactor; rcm.limitMaxP = true; }
                if (rcm.pMinFactor > 0.0) { rcm.pMinLimit = pRefMin * rcm.pMinFactor; rcm.limitMinP = true; }
                std::printf("brae_rhoSimpleFoam: pressureControl limits p to [%g, %g] Pa\n",
                            rcm.limitMinP ? rcm.pMinLimit : -1e300,
                            rcm.limitMaxP ? rcm.pMaxLimit : 1e300);
            }
        }

        DeviceSimpleControls ctl;
        // The pressure needs a reference iff NO p patch fixes the value -- otherwise the all-Neumann
        // system is singular. gpuSimpleFoam has always done this scan; the compressible driver never did,
        // so needRef stayed at its default false and a closed compressible domain (all walls, or
        // fixedFluxPressure everywhere) would solve a singular pressure equation with no reference and
        // no adjustPhi. Same rule as the incompressible driver: a fixedValue p, or a freestreamPressure
        // (bcCategory 4, fixedValue on outflow), references the pressure.
        ctl.needRef = true;
        for (const auto& bf : p.boundary)
            if (bf->fixesValue() || bf->bcCategory() == 4)
            {
                ctl.needRef = false;
                break;
            }
        if (ctl.needRef)
        {
            // rc already carries these, read from the SIMPLE sub-dict by readRhoSimpleControls.
            ctl.pRefCell = rc.pRefCell;
            ctl.pRefValue = rc.pRefValue;
        }
        // ctl.nu is the KINEMATIC viscosity [m^2/s]; tc.mu0 is DYNAMIC [Pa s]. Assigning one to the other
        // was a units error off by rho -- ~1.2x for air at STP, but rho spans 0.87..1.16 even on the small
        // heated duct and far more on a real compressible case.
        //
        // The old comment said "only the seed matters", and that was true until E5: with `turbulence on`
        // the per-iteration solve overwrites nut from th_.mu, so the bad seed washes out in one iteration
        // and no gate could see it. With OF's `RAS { turbulence off; }` the model never runs, so the
        // startup correctNut IS the answer -- and its F2 (arg2 = max(2*sqrt(k)/(betaStar*omega*y),
        // 500*nu/(y^2*omega))) then uses mu as nu, activating the Bradshaw limiter where OF leaves it
        // inactive. Measured on rhoTI with the switch off: 40 inlet-column cells wrong by 75%.
        //
        // Seeded from the case's OWN initial state rather than a constant. Still a single scalar where OF
        // has a field -- validateTurbulence() runs before the thermo is seeded, so a per-cell nu is not
        // available there. Tracked as E7.
        {
            scalar rhoMean = 0.0;
            for (label i = 0; i < nC; ++i) rhoMean += p.internal[i] / (tc.R * T.internal[i]);
            rhoMean = (nC > 0) ? rhoMean / static_cast<scalar>(nC) : scalar(1);
            ctl.nu = tc.mu0 / rhoMean;
        }
        // B1: the transonic branch (phid, the phiHbyA subtraction, implicit fvm::div(phid,p) folded into
        // the pressure matrix, pEqn.relax(), and a BiCGStab solve because the resulting matrix is not
        // symmetric). It ran behind a refusal until it could be shown right on a case that discriminates.
        //
        // The refusal is now LIFTED, on this evidence:
        //   * squareBend -- the actual tutorial B1 exists for, Mach ~0.96, transonic AND consistent
        //     (SIMPLEC) -- converges in 160 iterations against OF's 156 and agrees to
        //     p 1.8e-03, U 1.4e-03, T 6.0e-04, rho 1.6e-03, k 7.4e-03, epsilon 8.3e-03, nut 4.9e-03.
        //     Gate `transonic_vs_openfoam`.
        //   * a low-Mach compressible duct converges in 105 against OF's 104 (p 7.0e-09, T 1.8e-07).
        //     That case does NOT discriminate -- the subsonic branch gives the same answer to 1e-11 --
        //     so it only shows the branch does not BREAK a subsonic case. It is not the evidence here.
        //
        // What actually made squareBend work was NOT a transonic fix. It diverged (contGlobal -2.83e+02
        // at iteration 1, NaN by 50) because of defects in the SHARED compressible path -- most recently
        // the thermo-type-dependent rho update below. The transonic assembly had been right for a while
        // behind an unrelated bug, which is the argument for fixing the chain before trusting a branch.
        const_cast<RhoSimpleControls&>(rc).rhoLagsPressure = tc.rhoThermoType;   // heRhoThermo rho timing
        ctl.transonic = rc.transonic;   // B1: OF pEqn.H transonic branch (guarded above)
        parseFvSchemesControls(caseDir, ctl);

        // Turbulence, through the SAME readers simpleFoam and pimpleFoam use, so a compressible case gets
        // exactly the model selection, coefficient set and wall-function guards an incompressible one does.
        // (turbProps itself is read above, next to the other dicts, so the audit guard can hold it.)
        const std::string simType = turbProps.wordOr("simulationType", "laminar");
        if (simType != "RAS" && simType != "laminar")
            throw std::runtime_error("brae: unsupported simulationType '" + simType + "' for rhoSimpleFoam (RAS or laminar)");
        ctl.turbulent = (simType == "RAS");
        // COMPRESSIBLE legacy: rhoSimpleStep applies the generalized-Newtonian nu
        // (device_simple_foam.cu:3540) and the boundary muEff arm at :1319 is its compressible half.
        readTurbulenceModel(turbProps, ctl, {"rhoSimpleFoam (legacy)", true, true});
        // A RAS model's equations take fvm::ddt(alpha, rho, k) (kEpsilon.C:254, 275) whatever the solver, so a ddtSchemes
        // default other than steadyState makes them pseudo-transient (gasMixing/injectorPipe ships Euler). This path's
        // rhoSimpleStep carries no time derivative; the OF-mirror arms do (BRAE_RHOSIMPLEFOAM_MIRROR, the closures' ddt
        // with rho.oldTime()). Refused here rather than run steady with a notice.
        if (ctl.turbulent)
        {
            const std::string ddtWord = readDdtSchemeWord(caseDir + "/system/fvSchemes");
            if (!ddtWord.empty() && ddtWord != "steadyState")
            {
                throw std::runtime_error("brae: fvSchemes ddtSchemes default '" + ddtWord + "' with a RAS model on "
                                         "rhoSimpleFoam's default device path: OpenFOAM's turbulence equations take "
                                         "fvm::ddt(alpha, rho, k|epsilon|omega) under it, which this path does not carry. "
                                         "The OF-mirror arms do (BRAE_RHOSIMPLEFOAM_MIRROR=1 or cuda). Refusing rather "
                                         "than run them steady.");
            }
        }
        // kOmegaSST and kEpsilon are both rho-weighted (every RHS term, the diffusivity, the volumetric
        // divU and the per-face wall nu). SA and the kOmegaSST variants are not, so they stay refused:
        // running one down the incompressible path converges to a wrong answer rather than failing.
        // Standard kEpsilon = not SST, not SA, not realizableKE. realizableKE stays refused because its
        // epsilon reaction is a DIFFERENT expression (deviceEpsReactionRealizable, strain-based) that has
        // NOT been rho-weighted -- accepting it here would run an unweighted reaction and converge wrong.
        const bool keStandard = !ctl.sst && !ctl.sa && !ctl.keCoeffs.realizable;
        // kOmegaSSTLM sets ctl.sst=true (it IS kOmegaSST plus the gamma-ReThetat transition
        // transport), so it sailed through the guard below and ran as PLAIN SST -- the transition
        // equations exist only on the incompressible drivers (ctl.lm is consulted nowhere in this
        // file). A laminar-turbulent transition case run fully turbulent converges to the wrong nut
        // everywhere the flow should still be laminar.
        if (ctl.turbulent && ctl.lm)
            throw std::runtime_error(
                "brae: rhoSimpleFoam does not port kOmegaSSTLM -- the gamma-ReThetat transition "
                "equations are wired on the incompressible drivers only, and running the underlying "
                "kOmegaSST without them is a different model. Refusing rather than ignoring the "
                "transition.");
        if (ctl.turbulent && !ctl.sst && !keStandard)
            throw std::runtime_error(
                "brae: rhoSimpleFoam supports kOmegaSST and kEpsilon so far. SpalartAllmaras and "
                "realizableKE are not rho-weighted, and running one down the incompressible path gives a "
                "converged wrong answer, so they are refused instead.");
        // A gradient this path takes that resolves to leastSquares is refused by name (refuseDeviceDriverLeastSquares,
        // fitNone below): it ran Gauss linear there with a warning. Beyond grad(p), grad(U), the turbulence fields' and the
        // gradients linearUpwind entries name, the energy's gradient is taken by its limitedLinear limiter and its corrected
        // laplacian, the kinetic term's by its own limitedLinear limiter (EEqn.H: K for h, Ekp for e). The OF-mirror arms
        // fit them all.
        {
            bool coupled = false;
            for (const auto& pi : m.patches())
            {
                coupled = coupled || coupledPatchType(pi.type);
            }
            DeviceDriverLeastSquares scope = deviceDriverLeastSquares(ctl, false, coupled);
            // DeviceSimpleSolver's least-squares fit is gated on pimpleFoam and simpleFoam, not on rhoSimpleStep: this path
            // refuses every gradient that resolves to leastSquares, and the OF-mirror arms, which are gated, fit them
            scope.fitNone = true;
            if (ctl.limitedHe || ctl.nonOrth)   // the correction flux, not the coefficients (solver_controls.cuh)
            {
                scope.gaussOnly.push_back(tc.internalEnergy ? "grad(e)" : "grad(h)");
            }
            if (ctl.limitedKin)
            {
                scope.gaussOnly.push_back(tc.internalEnergy ? "grad(Ekp)" : "grad(K)");
            }
            refuseDeviceDriverLeastSquares(caseDir, scope,
                                           "rhoSimpleFoam (default path; the OF-mirror, BRAE_RHOSIMPLEFOAM_MIRROR=1 or "
                                           "cuda, computes leastSquares)");
        }
        // EEqn.H looks div(phi,he) and div(phi,K|Ekp) up under the energy's own names; OpenFOAM stops at Time = 1 where
        // no entry or default gives one (schemesLookupDetail.C:76-89). CONTROL BRAE_CONTROL_ENERGY_DIV_NAME_UNCHECKED=1
        if (std::getenv("BRAE_CONTROL_ENERGY_DIV_NAME_UNCHECKED") != nullptr)
        {
            std::printf("CONTROL BRAE_CONTROL_ENERGY_DIV_NAME_UNCHECKED INJECTED: div(phi,h|e) and div(phi,K|Ekp) "
                        "are read under either energy form's names\n");
        }
        else
        {
            const auto divs = fvSchemesStatements(caseDir, "divSchemes");
            const std::string form = tc.internalEnergy ? "sensibleInternalEnergy" : "sensibleEnthalpy";
            // a quoted key is hashed by its own text too, so "div(phi,K)" is found by name first (dictionarySearch.C:272-278,
            // dictionary.C:684). CONTROL BRAE_CONTROL_ENERGY_DIV_QUOTED_UNMATCHED=1: matched as a regex only
            static const bool quotedUnmatched = [] {
                const bool on = std::getenv("BRAE_CONTROL_ENERGY_DIV_QUOTED_UNMATCHED") != nullptr;
                if (on) std::printf("CONTROL BRAE_CONTROL_ENERGY_DIV_QUOTED_UNMATCHED INJECTED: a quoted divSchemes key "
                                    "is matched as a regex only, not by its own text\n");
                return on;
            }();
            for (const char* key : tc.internalEnergy ? std::vector<const char*>{"div(phi,e)", "div(phi,Ekp)"}
                                                     : std::vector<const char*>{"div(phi,h)", "div(phi,K)"})
            {
                std::string v = resolveGradSchemeEntry(divs, key);
                bool named = false;
                std::string byName;
                for (const auto& d : divs)
                {
                    if (d.first == key || (!quotedUnmatched && d.first == "\"" + std::string(key) + "\""))
                    {
                        byName = d.second;   // the last one written, as a repeated keyword replaces the first
                        named = true;
                    }
                }
                if (named) v = byName;
                if (v.empty() || v == "none")
                    throw std::runtime_error("brae: rhoSimpleFoam: fvSchemes divSchemes has no '" + std::string(key)
                                             + "' entry, which the " + form + " energy equation looks up (EEqn.H); "
                                             "OpenFOAM stops at Time = 1 on this case, \"Entry '" + std::string(key)
                                             + "' not found in dictionary \"system/fvSchemes/divSchemes\"\" "
                                             "(dictionary.C:363-366). The other energy form's entries do not stand "
                                             "in for it.");
            }
        }

        // div(phi,h|e) linearUpwind is HONOURED: measured against OF on the heated duct it agrees to
        // 8.2e-7, i.e. as well as upwind does. An earlier measurement said otherwise (7.1e-2) and was
        // wrong -- it used a one-line fvSchemes, which the old line-based parser let leak the energy
        // scheme onto div(phi,U). The parser now splits on statements, so layout cannot do that.
        //
        // Turbulence-scalar linearUpwind is HONOURED here. That opt-out was inherited from gpuSimpleFoam
        // on an unmeasured claim ("linearUpwind degrades k/omega vs OF"); measured on this path it is the
        // DOWNGRADE that is the error. validation/luturb_vs_openfoam.sh (the rhoSST duct with
        // div(phi,k|omega) = linearUpwind) against OF v2412, converged fields:
        //     honoured : k 2.0e-06   omega 3.2e-06   nut 8.1e-07
        //     upwind   : k 6.8e-03   omega 8.9e-03   nut 1.6e-02
        // so running upwind against a case that asked for linearUpwind cost 1.6% on nut.
        //
        // gpuSimpleFoam keeps its guard for a DIFFERENT reason -- pitzDaily SST diverges from a cold start
        // with linearUpwind on k -- and that is a convergence-path problem, not this discretisation: ONE
        // iteration from OF's own converged pitzDaily state agrees to 1.6e-06 on k. See the note there.
        // BRAE_SCALAR_LINEARUPWIND=0 forces upwind as an escape hatch.
        if (const char* luEnv = std::getenv("BRAE_SCALAR_LINEARUPWIND"))
        {
            if (std::atoi(luEnv) == 0) { ctl.luK = false; ctl.luEps = false; }
        }

        // fvOptions, read through the SAME framework the incompressible driver uses (readFvOptions +
        // solver.setFvOptions). OF's fv::options is not a per-solver feature: every solver calls the same
        // three hooks -- fvOptions(...) as an equation source, fvOptions.constrain(eqn), and
        // fvOptions.correct(field) -- and rhoSimpleFoam differs from simpleFoam only in that its momentum
        // source is rho-weighted (fvOptions(rho, U) vs fvOptions(U)) and it has energy hooks as well.
        // So this reuses the framework rather than adding a compressible copy of it.
        //
        // Anything the reader recognises but cannot apply still REFUSES: the reason the compressible driver
        // used to reject the whole file was that dropping a source silently converges to a different
        // problem, and that argument is unchanged for the sources brae does not implement.
        std::map<std::string, std::vector<label>> fvoZones;
        {
            std::ifstream fa(caseDir + "/system/fvOptions"), fb(caseDir + "/constant/fvOptions");
            if (fa.good() || fb.good()) fvoZones = readCellZones(caseDir + "/constant/polyMesh");
        }
        // takeRadiation: the `radiation` source is this driver's (enableRadiation below), not an unsupported one
        FvOptionsData fvo = readFvOptions(caseDir, fvoZones, g.V(), nC, g.C(), true);
        // the fvOptions forms this driver is not gated on against OpenFOAM, and the time windows it does not switch
        for (const std::string& w : fvOptionsNotGated(fvo, "rhoSimpleFoam", true, tStart, controlDict.scalarOr("endTime", 1000)))
            fvo.unsupported.push_back(w);
        // the windows' state the solver's sources hold, '1' per window on (fvOptionsWindowOff); empty until the loop
        std::string fvoWindowState;
        // a rotorDisk is read, and this driver hands none to its solver (setRotorDisk): refused with the rest
        if (const std::string why = rotorDiskNotApplied(fvo, "rhoSimpleFoam"); !why.empty())
            fvo.unsupported.push_back(why);
        if (const std::string why = darcyForchheimerNotApplied(fvo, "rhoSimpleFoam"); !why.empty())
            fvo.unsupported.push_back(why);
        if (fvo.radiation.size() > 1)
        {
            throw std::runtime_error("brae: fvOptions names " + std::to_string(fvo.radiation.size()) + " radiation "
                                     "sources; OpenFOAM would build a model for each and add each Sh to the energy. "
                                     "This driver runs one. Refused.");
        }
        if (!fvo.unsupported.empty())
        {
            std::string msg = "brae: fvOptions contains source(s) brae cannot apply (they would be SILENTLY "
                              "dropped -> wrong physics):";
            for (const auto& u : fvo.unsupported) msg += "\n  - " + u;
            msg += "\nRemove/disable them, or use a supported form. Supported on the compressible solver: "
                   "limitTemperature, explicitPorositySource[fixedCoeff], "
                   "vectorSemiImplicitSource, limitVelocity, velocityDampingConstraint; "
                   "selectionMode all|cellZone.";
            throw std::runtime_error(msg);
        }

        // MRF: REFUSED on this solver, because it is not merely unimplemented -- it was invisible.
        //
        // The compressible driver includes mrf_read.cuh only for readCellZones and never opens
        // constant/MRFProperties, so a case with an active rotating zone ran with NO rotation at all and
        // said nothing. That is the same shape as the defects this port keeps turning up: an input read
        // off disk by nobody, producing a converged and plausible field.
        //
        // Implementing it is not a copy of the incompressible path either. OF's UEqn.H here is
        // `MRF.DDt(rho, U)` -- MRFZoneList.C:210, the DENSITY-WEIGHTED overload -- while brae's
        // deviceMrfCoriolis takes no rho at all. Reusing the incompressible term would silently drop that
        // weighting, which on a compressible rotating case is wrong in proportion to the density ratio.
        //
        // No rhoSimpleFoam tutorial ships MRFProperties, so nothing regresses by refusing; the point is
        // that the next case to try it gets an error instead of a wrong answer.
        if (readMRFProperties(caseDir + "/constant").active)
            throw std::runtime_error(
                "brae: constant/MRFProperties has an active zone, and brae's COMPRESSIBLE solver does not "
                "apply MRF yet. OpenFOAM's rhoSimpleFoam UEqn.H uses the density-weighted MRF.DDt(rho, U) "
                "(MRFZoneList.C:210); brae's Coriolis term is not density-weighted, so running this case "
                "would silently drop both the rotation and its rho weighting. Refused rather than solved "
                "with the wrong physics.");

        const std::string second = ctl.sst ? "omega" : "epsilon";
        readRelaxationFactors(fvSolution, ctl, false);   // shared; adds the alpha<=0 guard this copy lacked

        // fvSolution -> ctl, through the SHARED reader. This driver previously read only tolP/tolU/tolKE
        // by hand and silently dropped relTol{P,U,KE}, consistent (SIMPLEC), nNonOrthogonalCorrectors,
        // the smoothSolver selection and the perf knobs -- see linear_solver_setup.cuh.
        // A TRANSONIC pressure is solved by Jacobi-preconditioned BiCGStab (device_simple_foam.cu, the transonic
        // branch of the pressure solve: the matrix is not symmetric), so the notice names that, not the PCG with
        // GAMG the symmetric pressure runs. It used to name PCG/GAMG on squareBend, which brae does not run there.
        SolverRunsAs runsAs;
        if (rc.transonic)
        {
            runsAs.pSolver = "PBiCGStab";
            runsAs.pPrecon = "diagonal";
        }
        readLinearSolverControls(fvSolution, second, ctl, "SIMPLE", "", runsAs);
        const EnergySolverControls eSolve = readEnergySolverControls(fvSolution, tc.internalEnergy);

        TurbulenceFields tf;
        // kLowReWallFunction, the atmospheric epsilon/omega wall functions and nutTabulatedWallFunction: DeviceSimpleSolver
        // sets them (updateKLowReWall, DeviceWallData::wfAtmZ0, deviceBoundaryNutTabulated), so the factory builds them here;
        // it carries nutkRoughWallFunction's history too (applyNutkRoughWall), so selectNutWall takes that one
        if (ctl.turbulent)
        {
            WallFunctionScope wallFunctions(carriesKLowRe | carriesAtmEpsilonOmega | carriesNutTabulated | carriesNutkRough
                                            | carriesWallBlending);
            tf = readTurbulenceFields(t0, fvp, nC, ctl, second, U, perStepGuard ? frozenWho : nullptr,
                                      !codedUnwired, /*copiedKMaintained=*/true);
        }

        // Per-boundary-face Prt from 0/alphat. OF keeps two DIFFERENT turbulent Prandtl numbers in one
        // case: alphatWallFunction reads its own from the patch (default 0.85) while the turbulence model
        // uses the one from its coeffs dict (default 1.0). Using either one everywhere is wrong somewhere.
        std::vector<scalar> prtFace;
        // alphat's thermal conditions, per boundary face in prtFace's order (DeviceSimpleSolver::setAlphatThermal):
        // compressible::alphatJayatillekeWallFunction and convectiveHeatTransfer, their coefficients, and alphat's patch
        // values as read, the value both laws lag at validate()
        std::vector<label> alphatKind;
        std::vector<AlphatJayatillekeCase> alphatJay;
        std::vector<scalar> alphatConvL;
        std::vector<scalar> alphatRead;
        bool anyAlphatThermal = false;
        if (ctl.turbulent)
        {
            FieldData<scalar> alphatFd;
            bool haveAlphat = true;
            try { alphatFd = readField<scalar>(t0 + "/alphat"); }
            catch (const std::exception&) { haveAlphat = false; }
            if (haveAlphat)
            {
                refuseUseImplicit(alphatFd, "alphat", frozenWho, nullptr,
                                  "alphat is the turbulence model's diffusivity, never a solved matrix's field");
            }
            FieldData<scalar> nutFd;
            bool haveNut = false;

            for (const FvPatch& q : fvp)
            {
                if (isCoupledInterfaceType(q.type)) continue;   // DeviceBoundary skips these
                const std::size_t pi = static_cast<std::size_t>(&q - fvp.data());
                label kind = alphatThermalNone;
                AlphatJayatillekeCase jayCase;
                scalar convL = 0;
                scalar prt = tc.Prt;   // the MODEL's Prt away from an alphat wall function
                // OF-style resolution (exact name, then group, then regex) -- NOT `pb.name == q.name`.
                // squareBend* key this entry as "(?i).*walls" against a patch literally called `walls`,
                // so exact matching missed it and Prt silently reverted to the model default 1.0 instead
                // of the wall function's 0.85: wall alphat, and the wall heat flux, ~15% low.
                if (haveAlphat)
                {
                    const PatchFieldData<scalar>* pb = findPatchEntry(alphatFd.boundary, q);
                    if (pb && (pb->type == "compressible::alphatWallFunction" || pb->type == "alphatWallFunction"))
                        prt = pb->Prt;
                    // compressible::alphatJayatillekeWallFunction: Jayatilleke's law of the wall heat flux
                    // (alphatJayatillekeWallFunctionFvPatchScalarField.C:220-324) with its own Prt, kappa and E (:179-181)
                    // and the yPlus nut's patch gives (:63-92). Before it was carried this driver wrote rho*nut/Prt under
                    // its name: alphat 6.2e-03 off OpenFOAM on the bc_rows row's wall (Arrhenius 6727374). The yPlus is
                    // nutkWallFunction's only; mag(snGrad U) is formed as deltaCoeffs*|U_wall - U_cell|, so U must fix
                    // its value there
                    else if (pb && pb->type == "compressible::alphatJayatillekeWallFunction")
                    {
                        if (!haveNut)
                        {
                            nutFd = readField<scalar>(t0 + "/nut");
                            haveNut = true;
                        }
                        const PatchFieldData<scalar>* nb = findPatchEntry(nutFd.boundary, q);
                        if (!nb || nb->type != "nutkWallFunction")
                            throw std::runtime_error(
                                "brae: alphat patch '" + q.name + "' is compressible::alphatJayatillekeWallFunction over a nut "
                                "patch of type `" + (nb ? nb->type : std::string("(none)")) + "`; this driver carries its "
                                "yPlus from nutkWallFunction only (nutkWallFunctionFvPatchScalarField.C:243-292). Refused.");
                        if (!U.boundary[pi]->fixesValue())
                            throw std::runtime_error(
                                "brae: alphat patch '" + q.name + "' is compressible::alphatJayatillekeWallFunction and its U "
                                "condition does not fix the value; this driver forms mag(snGrad U) as "
                                "deltaCoeffs*|U_wall - U_cell|. Refused.");
                        kind = alphatThermalJayatilleke;
                        prt = pb->Prt;
                        jayCase.Prt = pb->Prt;
                        jayCase.kappa = pb->hasWfKappa ? pb->wfKappa : scalar(0.41);
                        jayCase.E = pb->hasWfE ? pb->wfE : scalar(9.8);
                        // pow025 (Scalar.H:368-371) and yPlusLam of nut's own patch coefficients (nutkWallFunction::yPlus,
                        // nutkWallFunctionFvPatchScalarField.C:273-274; wallFunctionCoefficients.C:73-79)
                        WallFunctionCoeffs nc;
                        nc.Cmu = nb->hasWfCmu ? nb->wfCmu : scalar(0.09);
                        nc.kappa = nb->hasWfKappa ? nb->wfKappa : scalar(0.41);
                        nc.E = nb->hasWfE ? nb->wfE : scalar(9.8);
                        jayCase.nutCmu25 = std::sqrt(std::sqrt(nc.Cmu));
                        jayCase.nutYPlusLam = nc.yPlusLam();
                    }
                    // convectiveHeatTransfer sets the patch to a flat-plate heat-transfer coefficient from the turbulence
                    // model's alphaEff(patchi), alphat_b included (convectiveHeatTransferFvPatchScalarField.C:106-158):
                    // on alphat it feeds on itself. Before it was carried this driver wrote rho*nut/Prt there under its
                    // name: OpenFOAM's alphat on the bc_rows rho fixture's patch 3.8e+14 at iteration 20, brae's 4.8e-04
                    // (Arrhenius 6748490). L is a required entry (:77)
                    else if (pb && pb->type == "convectiveHeatTransfer")
                    {
                        if (!pb->hasConvectiveL)
                            throw std::runtime_error(
                                "brae: alphat patch '" + q.name + "' is convectiveHeatTransfer with no scalar `L` (a required "
                                "entry, convectiveHeatTransferFvPatchScalarField.C:77). Refused.");
                        kind = alphatThermalConvective;
                        convL = pb->convectiveL;
                    }
                    else if (pb && pb->type.find("WallFunction") != std::string::npos)
                        throw std::runtime_error(
                            "brae: alphat patch '" + q.name + "' is " + pb->type + ", which this driver does not carry "
                            "(it has compressible::alphatWallFunction, compressible::alphatJayatillekeWallFunction and "
                            "convectiveHeatTransfer). Refusing rather than run alphat = rho*nut/Prt under its name.");
                    if (kind != alphatThermalNone && !pb->hasValue)
                        throw std::runtime_error(
                            "brae: alphat patch '" + q.name + "' is " + pb->type + " with no `value`; both thermal laws lag "
                            "alphat's own patch value from the first update on. Refused.");
                    anyAlphatThermal = anyAlphatThermal || (kind != alphatThermalNone && q.size > 0);
                    for (label i = 0; i < q.size; ++i)
                    {
                        const bool perFace = pb && pb->values.size() == static_cast<std::size_t>(q.size);
                        alphatRead.push_back(!pb ? scalar(0)
                                                 : (perFace ? pb->values[static_cast<std::size_t>(i)] : pb->uniformValue));
                    }
                }
                else
                {
                    alphatRead.insert(alphatRead.end(), static_cast<std::size_t>(q.size), scalar(0));
                }
                prtFace.insert(prtFace.end(), static_cast<std::size_t>(q.size), prt);
                alphatKind.insert(alphatKind.end(), static_cast<std::size_t>(q.size), kind);
                alphatJay.insert(alphatJay.end(), static_cast<std::size_t>(q.size), jayCase);
                alphatConvL.insert(alphatConvL.end(), static_cast<std::size_t>(q.size), convL);
            }
        }

        // a scalar (TimeIO.C:346): `endTime 20.7;` runs 21 steps of 1 (Time.C:785). CONTROL BRAE_CONTROL_STEADY_END_PREFIX=1:
        // truncated to an integer, as before
        const bool endPrefix = std::getenv("BRAE_CONTROL_STEADY_END_PREFIX") != nullptr;
        if (endPrefix)
        {
            std::printf("CONTROL BRAE_CONTROL_STEADY_END_PREFIX INJECTED: endTime truncated to an integer; this run's "
                        "numbers are deliberately wrong\n");
        }
        const scalar endTime = endPrefix ? scalar(static_cast<int>(controlDict.scalarOr("endTime", 1000)))
                                         : controlDict.scalarOr("endTime", 1000);

        mark__("fields+controls read");
        tellSimpleSolverCase(false, false, t0, ctl, second);
        DeviceSimpleSolver solver(m, g, fvp, U, p, phi, ctl,
                                  ctl.turbulent ? &tf.k : nullptr,
                                  ctl.turbulent ? &tf.eps : nullptr,
                                  ctl.turbulent ? &tf.nut : nullptr);
        // uniformTotalPressure p0(t). OF samples p0_->value(t) at construction with the CURRENT
        // time and again in every updateCoeffs (uniformTotalPressureFvPatchScalarField.C:73,149),
        // so the tables are handed over before the first step and re-evaluated per step inside the
        // solver. Without this the parsed table sat unused and p0 stayed frozen at its seed --
        // measured on pimpleFoam/RAS/TJunction as inlet p FALLING 9.32 -> 8.62 where the table asks
        // for 13.09 -> 15.11, i.e. a case that runs and silently ignores the prescribed ramp.
        // ...and a restart's coupled interface flux: the constructor rebuilds the pair's flux from rho*U, where OpenFOAM's
        // createPhi reads the written one. MEASURED on the bc rows' cyclic baffle (kOmegaSST), rhoSimpleFoam restarted at
        // step 10 against OpenFOAM restarted: 1.756e-05 (U) rebuilt and 1.756e-05 restored, so the restart's remaining
        // gap is not this flux. CONTROL BRAE_CONTROL_STEADY_CYCLIC_PHI_REBUILT=1: rebuilt, and not written, as before
        static const bool cyclicPhiRebuilt = std::getenv("BRAE_CONTROL_STEADY_CYCLIC_PHI_REBUILT") != nullptr;
        if (phiPairsValued && !cyclicPhiRebuilt)
        {
            std::vector<std::pair<label, std::vector<scalar>>> ifPhi;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type) && !phi.boundary[pi].empty())
                {
                    ifPhi.push_back({static_cast<label>(pi), phi.boundary[pi]});
                }
            }
            if (!ifPhi.empty())
            {
                solver.setInterfacePatchFlux(ifPhi);
                std::printf("  restart: the coupled interface flux restored from the written phi (%zu patches)\n",
                            ifPhi.size());
            }
        }
        // a fan's or porousBafflePressure's `value` on its owner patch, which their constructors read (fanFvPatchField.C:
        // 121-124, porousBafflePressureFvPatchField.C:78-84) and rho's start on the pair is formed from
        // (DeviceSimpleSolver::revalidateAfterThermo)
        {
            std::vector<std::pair<label, std::vector<scalar>>> pStart;
            for (const PatchFieldData<scalar>& pd : pFd.boundary)
            {
                if ((pd.type != "fan" && pd.type != "porousBafflePressure") || !pd.hasValue)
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
                        pStart.push_back({static_cast<label>(pi), std::move(v)});
                    }
                }
            }
            solver.setJumpPairStartPressure(pStart);
        }
        // swirlFanVelocity's first calcFanJump reads p's pair as constructed, a jump cyclic's `value` from the file (as
        // gpuSimpleFoam's), and rho's start on the pair is formed from it (revalidateAfterThermo)
        solver.setSwirlStartPressure(DeviceSimpleSolver::jumpPatchStartValues(pFd, fvp));
        solver.setTimeVaryingP0(DeviceSimpleSolver::collectTimeVaryingP0(pFd, fvp));
        // fanPressure: the curve and direction, read where the case directory is known, as gpuSimpleFoam reads them;
        // updateTotalPressure shifts p0 by the curve at the patch's volumetric rate, the mass flux over rho's patch values
        // (fanPressureFvPatchScalarField.C:148-221)
        {
            std::vector<DeviceSimpleSolver::FanPressure> fans = collectFanPressure(caseDir, t0, fvp);
            if (!fans.empty())
            {
                std::printf("  fanPressure: %zu patch(es), fan curve with %zu points\n",
                            fans.size(),
                            fans.front().curve.size());
            }
            solver.setFanPressure(std::move(fans));
        }
        solver.setTime(tStart);   // seed p0 at the START time, as OF's constructor does
        timeRegistry.store("solver", &solver);   // from here the functionObjects can resolve
        // codedFixedValue / codedMixed on U, p, k and epsilon|omega: an NVRTC device kernel per coded patch, run at
        // rhoSimpleStep's momentum assembly (solveMomentumPredictor), as gpuSimpleFoam does
        if (!codedUnwired)
        {
            setupCodedBCs(solver, t0, fvp, ctl, second, "gpuRhoSimpleFoam");
            setupExprBCs(solver, t0, fvp, ctl, second, "gpuRhoSimpleFoam");
        }

        // he boundary: built from the case's 0/T, then converted. brae never reads a 0/he, exactly as OF
        // never asks a user to write one.
        DeviceBoundary dbT = buildDeviceBoundary(T, fvp, g);
        DeviceBoundary dbHe = buildDeviceBoundary(T, fvp, g);
        // The liquid energy form needs p at the FACES (e = h(T) - p/rho(T)); the gas form ignores it.
        // Flattened in DeviceBoundary order (patch order = DeviceMesh bndCell order), as for rhoBnd0.
        DeviceBuffer<scalar> pBndD;
        if (tc.model == ThermoModel::liquidH2O)
        {
            std::vector<scalar> pb;
            for (const auto& pf : p.boundary)
                pb.insert(pb.end(), pf->value().begin(), pf->value().end());
            pBndD.copyFrom(pb);
        }
        deviceEnergyBoundaryFromT(dbT, tc, dbHe, pBndD.size() ? &pBndD : nullptr);
        // he of the file's T on T's held patches (startHeldFromValue above), on the device boundary's layout, converted as
        // the energy boundary's reference values are
        std::vector<label> heldTIdx;
        std::vector<scalar> heldHe;
        {
            DeviceBoundary dbTv = buildDeviceBoundary(T, fvp, g);
            std::vector<scalar> tv = dbTv.refValue.host();
            // ...and T's inletOutlet patches (uniformInletOutlet's constant form is one, finishGenericEntry): OpenFOAM's
            // dictionary constructors keep the file's `value` with valueFraction 0 (inletOutletFvPatchField.C:64-85,
            // uniformInletOutletFvPatchField.C:66-75), the thermo is built on it (heThermo.C:79), and the flux switch first
            // runs in the first EEqn assembly (mixedEnergyFvPatchScalarField.C:118). The energy boundary seeded those faces
            // at fixedValue(inletValue) (device_boundary.cuh, ioStored), so createFields' rho_b and the first flux took
            // the inletValue's. MEASURED on the bc_rows rhoSimpleFoam/uniformInletOutlet T_inlet arm (uniformInletValue
            // 330, value 300): phi 1.000e-01 from OpenFOAM's at iteration 1, everywhere (rho_b of 330 K for 300 K), and U
            // 3.681e-03 at iteration 20 (Arrhenius 6725371, 6724525). CONTROL BRAE_CONTROL_T_INLETOUTLET_START_INLETVALUE=1:
            // the inletValue from the start, as before.
            static const bool ioStartInletValue = std::getenv("BRAE_CONTROL_T_INLETOUTLET_START_INLETVALUE") != nullptr;
            label off = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                const bool ioHeld = !ioStartInletValue && T.boundary[pi]->isInletOutlet();
                if (T.boundary[pi]->startHeldToEvaluate() || ioHeld)
                {
                    const std::vector<scalar>& v = T.boundary[pi]->value();
                    for (label i = 0; i < fvp[pi].size; ++i)
                    {
                        heldTIdx.push_back(off + i);
                        tv[static_cast<std::size_t>(off + i)] = v[static_cast<std::size_t>(i)];
                    }
                }
                off += fvp[pi].size;
            }
            if (!heldTIdx.empty())
            {
                dbTv.refValue.copyFrom(tv);
                DeviceBoundary dbHev = buildDeviceBoundary(T, fvp, g);
                deviceEnergyBoundaryFromT(dbTv, tc, dbHev, pBndD.size() ? &pBndD : nullptr);
                const std::vector<scalar> hv = dbHev.refValue.host();
                for (const label j : heldTIdx)
                {
                    heldHe.push_back(hv[static_cast<std::size_t>(j)]);
                }
            }
        }
        // OF re-evaluates the turbulent-inlet BCs every updateCoeffs; give the solver the per-face
        // masks so it refreshes them each iteration instead of freezing the set-up value.
        solver.setTurbulentInlets(tf.turbInletMasks.tiMask, tf.turbInletMasks.tiIntensity,
                                  tf.turbInletMasks.mlMask, tf.turbInletMasks.mlLength,
                                  tf.turbInletMasks.mlCmu);
        // OF fvPatchField::fixesValue(), captured BEFORE any per-face inletOutlet resolution: bcType 1 is
        // fixedValue, and only there is T prescribed rather than derived. Those faces must keep T_b exact
        // and have he_b rebuilt from the live p_b every correct() -- for a liquid under
        // sensibleInternalEnergy, e = h(T) - p/rho(T), so an he_b converted once at set-up goes stale the
        // moment the pressure moves.
        //
        // NOTE mixedFvPatchField::fixesValue() is also true in OF, so inletOutlet counts as
        // temperature-authoritative there too; brae still blends that patch in he-space and inverts. The
        // difference is second order (the blend is between two nearby temperatures) and is NOT covered
        // here -- only bcType 1 is claimed.
        {
            const std::vector<label>  tType = dbT.bcType.host();
            const std::vector<scalar> tRef  = dbT.refValue.host();
            if (tType.size() == tRef.size())
            {
                std::vector<label> fixMask(tType.size());
                for (std::size_t i = 0; i < tType.size(); ++i) fixMask[i] = (tType[i] == 1) ? 1 : 0;
                solver.setFixedBoundaryT(fixMask, tRef);
            }
        }
        // ...and the faces heRhoThermo::calculate inverts, those whose T patch does not fix its value (heRhoThermo.C:112-136);
        // calculated and extrapolatedCalculated fix it in OpenFOAM (calculatedFvPatchField.H:158)
        // TbStart: T_b as read on those faces, the seed of the thermo's construction (thermoConstructBoundary)
        std::vector<scalar> TbStart;
        {
            std::vector<label> inverted;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                const bool fixes = T.boundary[pi]->fixesValue() || T.boundary[pi]->bcCategory() == 2
                                || dynamic_cast<const ExtrapolatedCalculatedPatchField<scalar>*>(T.boundary[pi].get());
                inverted.insert(inverted.end(), static_cast<std::size_t>(fvp[pi].size), fixes ? 0 : 1);
                const std::vector<scalar>& tb = T.boundary[pi]->value();
                if (tb.size() == static_cast<std::size_t>(fvp[pi].size)) TbStart.insert(TbStart.end(), tb.begin(), tb.end());
            }
            if (inverted.size() == static_cast<std::size_t>(dbT.n)) solver.setInvertedBoundaryT(inverted);
        }
        mark__("solver constructed");
        solver.setCompressible(tc, rc, std::move(dbHe));
        solver.setTotalPressurePsi(DeviceSimpleSolver::collectTotalPressurePsi(pFd, fvp));
        solver.setTotalPressureThermoRho(DeviceSimpleSolver::collectTotalPressureThermoRho(pFd, fvp));
        solver.holdEnergyStart(heldTIdx, heldHe);
        mark__("setCompressible done");
        // T's `expression` patches: the function T's patch parsed, its fvPatch, and its first face in the flat
        // boundary arrays, which run over the non-coupled patches in mesh order (buildDeviceBoundary)
        if (!tExprFrozen)
        {
            std::vector<DeviceSimpleSolver::TExpressionPatch> tExpr;
            label off = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (const PatchExprFunction1* fn = T.boundary[pi]->patchExpression())
                {
                    DeviceSimpleSolver::TExpressionPatch e;
                    e.bndOffset = off;
                    e.fvp = &fvp[pi];
                    e.fn = fn;
                    tExpr.push_back(e);
                }
                if (!isCoupledInterfaceType(fvp[pi].type)) off += fvp[pi].size;
            }
            solver.setTExpressions(tExpr);
        }
        if (!tTableFrozen)
        {
            std::vector<DeviceSimpleSolver::TTablePatch> tTables;
            label off = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                const PatchFieldData<scalar>* e = findPatchEntry(TFdBuild.boundary, fvp[pi]);
                if (e && e->type == "uniformFixedValue" && e->hasUniformValueTable && !isCoupledInterfaceType(fvp[pi].type))
                {
                    DeviceSimpleSolver::TTablePatch tp;
                    tp.bndOffset = off;
                    tp.nFaces = fvp[pi].size;
                    tp.fn = e->uniformValueTable;
                    tTables.push_back(tp);
                }
                if (!isCoupledInterfaceType(fvp[pi].type)) off += fvp[pi].size;
            }
            solver.setTTables(tTables);
        }
        // the thermal conditions on T, each with its own entry read again and its first face in the flat boundary arrays
        {
            std::vector<ThermalPatch> thermal;
            std::vector<label> offsets(fvp.size(), 0);
            label off = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                offsets[pi] = off;
                const PatchFieldData<scalar>* e = findPatchEntry(TFdBuild.boundary, fvp[pi]);
                if (e && (isThermalPatchType(e->type) || isThermalCouplingType(e->type)))
                {
                    thermal.push_back(readThermalPatch(*e, fvp[pi], off, T.boundary[pi]->value()));
                    thermal.back().patchIndex = static_cast<label>(pi);
                }
                off += fvp[pi].size;
            }
            coupleThermalPatches(thermal, m, g, fvp, offsets);
            // fixedIncidentRadiation looks the radiation model up (lookupObject<radiationModel>("radiationProperties"),
            // fixedIncidentRadiationFvPatchScalarField.C:154-155) and takes its absorption-emission model's e() on the
            // patch (:157-160): constantAbsorptionEmission's e, uniform (eDisp 0 + eCont). Without the radiation fvOption
            // the lookup fails, and noRadiation has no absorption-emission model (unallocated autoPtr): OpenFOAM stops both
            for (ThermalPatch& tp : thermal)
            {
                if (tp.kind != ThermalPatchKind::fixedIncidentRadiation)
                {
                    continue;
                }
                const radiation::RadiationProperties rp =
                    radiation::readRadiationProperties(caseDir, !fvo.radiation.empty());
                if (rp.model != "P1")
                {
                    const std::string why = fvo.radiation.empty()
                        ? "the case has no radiation fvOption, and OpenFOAM's lookup of the model fails"
                        : "its model is none, which has no absorption-emission model";
                    throw std::runtime_error("brae: T patch '" + tp.name + "' is fixedIncidentRadiation, which reads the "
                                             "radiation model's emissivity (fixedIncidentRadiationFvPatchScalarField.C:"
                                             "154-160); " + why + ". Refused.");
                }
                tp.radiationEmissivity = rp.emissivity;
            }
            // a condition naming a radiative flux reads that field's patch values by name (lookupPatchField, e.g.
            // externalWallHeatFluxTemperatureFvPatchScalarField.C:317-321): the P1 model registers qr (P1.C:66-77), and
            // brae hands the conditions that one; any other name, or no P1 model, is refused here, before the run
            for (const ThermalPatch& tp : thermal)
            {
                for (const std::string* name : {&tp.qrName, &tp.qrNbrName})
                {
                    if (*name == "none")
                    {
                        continue;
                    }
                    if (*name != "qr")
                    {
                        throw std::runtime_error("brae: T patch '" + tp.name + "' (" + tp.type + ") names the radiative "
                                                 "flux `" + *name + "`; brae hands these conditions the radiation model's "
                                                 "qr only. Refused.");
                    }
                    if (fvo.radiation.empty()
                        || radiation::readRadiationProperties(caseDir, true).model != "P1")
                    {
                        throw std::runtime_error("brae: T patch '" + tp.name + "' (" + tp.type + ") names the radiative "
                                                 "flux qr, which only the radiation model registers (P1.C:66-77); the case "
                                                 "has no P1 radiation fvOption. Refused.");
                    }
                }
            }
            // pPrevIter is registered where p is a relaxed field (solutionControlTemplates.C:36-53, solution.C:320-327),
            // which kappaMethod lookup may then name
            solver.setThermalPatches(std::move(thermal), fieldRelaxation(fvSolution, "p").on);
        }
        // ...and maxwellSlipU on U, by the same offsets
        {
            std::vector<DeviceSimpleSolver::MaxwellSlipPatch> maxwell;
            label off = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                const auto* ms = dynamic_cast<const MaxwellSlipUPatchField*>(U.boundary[pi].get());
                if (ms)
                {
                    DeviceSimpleSolver::MaxwellSlipPatch mp;
                    mp.name = fvp[pi].name;
                    mp.bndOffset = off;
                    mp.nFaces = fvp[pi].size;
                    mp.accommodationCoeff = ms->accommodationCoeff();
                    mp.thermalCreep = ms->thermalCreep();
                    mp.Uwall = ms->Uwall();
                    mp.value = ms->readValue();
                    // thermal creep's fvc::grad(T) (maxwellSlipUFvPatchVectorField.C:170-180) is formed Gauss linear
                    const std::string gT = resolveGradSchemeEntry(fvSchemesStatements(caseDir, "gradSchemes"), "grad(T)");
                    if (mp.thermalCreep && gT != "Gauss linear")
                    {
                        throw std::runtime_error("brae: U patch '" + mp.name + "' (maxwellSlipU): gradSchemes resolves "
                                                 "grad(T) to `" + gT + "`; its thermal creep takes fvc::grad(T) "
                                                 "(maxwellSlipUFvPatchVectorField.C:170-180), which this port forms Gauss "
                                                 "linear only.");
                    }
                    maxwell.push_back(std::move(mp));
                }
                off += fvp[pi].size;
            }
            solver.setMaxwellSlip(std::move(maxwell));
        }
        // outletMappedUniformInletHeatAddition on T (unit MAP2): its faces, its outlet's and the outlet's areas, in the flat
        // boundary arrays as above; updated where the expressions are (DeviceSimpleSolver::updateTHeatAddition)
        {
            std::vector<label> start(fvp.size(), -1);
            label off = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                start[pi] = off;
                off += fvp[pi].size;
            }
            std::vector<DeviceSimpleSolver::THeatAdditionPatch> heat;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                const auto* h = dynamic_cast<const OutletHeatAdditionPatchField*>(T.boundary[pi].get());
                if (!h)
                {
                    continue;
                }
                std::size_t oi = fvp.size();
                for (std::size_t pj = 0; pj < fvp.size(); ++pj)
                {
                    if (fvp[pj].name == h->outletPatch())
                    {
                        oi = pj;
                    }
                }
                if (oi == fvp.size() || start[oi] < 0 || start[pi] < 0)
                {
                    throw std::runtime_error("brae: outletMappedUniformInletHeatAddition patch '" + fvp[pi].name
                                             + "': Unable to find outlet patch " + h->outletPatch() + " among the "
                                             "uncoupled patches (OpenFOAM stops on a missing one, .C:144-149).");
                }
                DeviceSimpleSolver::THeatAdditionPatch e;
                e.bndOffset = start[pi];
                e.nFaces = fvp[pi].size;
                e.outletOffset = start[oi];
                e.outletFaces = fvp[oi].size;
                for (label i = 0; i < fvp[oi].size; ++i)
                {
                    e.outletMagSf.push_back(g.magSf()[fvp[oi].start + i]);
                }
                e.Q = h->Q();
                e.TMin = h->TMin();
                e.TMax = h->TMax();
                heat.push_back(std::move(e));
            }
            solver.setTHeatAddition(heat);
        }
        solver.setAlphatPrt(prtFace);
        if (anyAlphatThermal)
        {
            solver.setAlphatThermal(alphatKind, alphatJay, alphatConvL, alphatRead);
        }
        // Hand the parsed options to the solver. Reading them and NOT doing this is precisely the silent
        // drop the old refusal existed to prevent -- and it is what happened on the first attempt here:
        // the file parsed, the case ran, and limitTemperature with min=280/max=300 let T reach 314.5.
        if (!fvo.empty())
        {
            solver.setFvOptions(fvo);
            std::printf("  fvOptions: %d source(s)%s%s%s%s%s\n", fvo.count,
                        fvo.limTActive ? " limitTemperature" : "",
                        fvo.fixTActive ? " fixedTemperatureConstraint" : "",
                        fvo.porActive  ? " explicitPorositySource" : "",
                        fvo.hasMomentum ? " momentum" : "",
                        fvo.limUActive ? " limitVelocity" : "");
        }
        solver.setEnergySolver(eSolve.tol, eSolve.relTol, eSolve.useGS, eSolve.norm);
        // the radiation fvOption (radiation.C:48-63): radiationModel::New(T) on constant/radiationProperties; the case's
        // `fields` is not read (fieldNames_ is thermo's he). P1 runs on the device; `none` (and an absent
        // radiationProperties) is noRadiation, whose Sh is zero, so nothing is added. Every other model and submodel is
        // refused by name by the reader (radiation_properties.cuh, radiationP1_cpp.cu).
        bool radiationOn = false;
        if (!fvo.radiation.empty())
        {
            const radiation::RadiationProperties radProps = radiation::readRadiationProperties(caseDir, true);
            if (radProps.model == "P1")
            {
                const radiation::P1Model radHost = radiation::readP1Model(caseDir, t0, radProps, m, g, fvp);
                const FieldData<scalar> Gfd = readField<scalar>(t0 + "/G");
                // `useImplicit true` on G: the Marshak conditions never read it (refuseUseImplicit); a fixedValue or
                // zeroGradient G patch does, and P1's G solve would assemble it (fvScalarMatrix.C:189-214)
                refuseUseImplicit(Gfd, "G", "brae rhoSimpleFoam");
                // RADIATION WITH A GAMG ENTRY ON U, THE ENERGY OR THE TURBULENCE IS REFUSED. brae runs such an entry
                // as PBiCGStab with a diagonal preconditioner (readLinearSolverControls' notice), and with radiation
                // that substitution is not a reliable stand-in for GAMG. MEASURED on squareBend with P1 and qr-coupled
                // walls, the case's own tolerances: OpenFOAM v2412 with GAMG converges (50 iterations), and so does
                // OpenFOAM with brae's transonic pressure form (PBiCGStab, diagonal) when U/e/k/epsilon keep GAMG;
                // OpenFOAM itself with U/e/k/epsilon on PBiCGStab diagonal fails at iteration 17, and brae diverges
                // the same way. With every solve tight the two codes agree to 2.6e-6, so the equations are not
                // the cause. The stock squareBend, without radiation, keeps the substitution: it converges to
                // OpenFOAM's answer (transonic_vs_openfoam). The user's decision of 2026-12-18: refuse what is not
                // reliable.
                {
                    const FoamDict* sv = fvSolution.subDict("solvers");
                    const std::vector<std::string> fields = {"U", tc.internalEnergy ? "e" : "h", "k", second};
                    for (const std::string& f : fields)
                    {
                        const FoamDict* sf = sv ? sv->subDict(f) : nullptr;
                        if (sf && sf->wordOr("solver", "") == "GAMG")
                        {
                            throw std::runtime_error(
                                "brae rhoSimpleFoam: system/fvSolution solves " + f + " with GAMG, and the case "
                                "runs radiation (P1). brae runs a GAMG entry on " + f + " as PBiCGStab with a "
                                "diagonal preconditioner, and with radiation that substitution diverges where "
                                "OpenFOAM's GAMG converges (OpenFOAM itself fails the same way with it). Name a "
                                "solver brae carries for " + f + ": PBiCGStab, or smoothSolver.");
                        }
                    }
                }
                solver.enableRadiation(radHost, Gfd, m, fvp);
                radiationOn = true;
                std::printf("  radiation: fvOption '%s', P1 (solverFreq %d), G by PCG/DIC on the device\n",
                            fvo.radiation.front().c_str(), radProps.solverFreq);
            }
            else
            {
                std::printf("  radiation: fvOption '%s', model none (noRadiation: no source)\n",
                            fvo.radiation.front().c_str());
            }
        }

        // Seed the thermo: T from the case, he from T, then one thermo.correct() so rho/psi/mu/alpha are
        // consistent before the first momentum predictor, and rhoPrev so the first relax has a partner.
        DeviceThermo& th = solver.thermo();
        th.T.copyFrom(T.internal);
        deviceThermoHeFromT(th, tc, &solver.pDevice());
        try
        {
            deviceThermoCorrect(th, solver.pDevice(), tc);
            solver.thermoConstructBoundary(TbStart);
        }
        catch (const ThermoTStop& e)
        {
            throw std::runtime_error(e.line("rhoSimpleFoam", "the thermo's construction", controlDict.intOr("writePrecision", 6)));
        }
        // OF createFields.H: `volScalarField rho(IOobject("rho", ...), thermo.rho())`. rho is initialised
        // from thermo.rho() as its OWN statement, because hePsiThermo::calculate never writes a rho --
        // psiThermo has no rho_ field at all. Folding this into the correct() call is what the old
        // deviceThermoUpdate did, and it is exactly the conflation that made picking `updateRho` a guess.
        // Seed the THERMO's rho_ too: heRhoThermo::calculate() would normally have written it, but the
        // first correct() above ran before any pressure solve, so both densities start from the same
        // state -- exactly as OF's createFields.H leaves them.
        deviceThermoRho(th, solver.pDevice(), tc, th.rho);
        // READ_IF_PRESENT: the stored field overrides thermo.rho() on a restart. Written AFTER the call
        // above so the thermo's own rho_ still starts from the correct()ed state -- OF keeps `rho` and
        // `thermo.rho()` as two distinct fields and only the former is read back.
        if (haveRhoFile) th.rho.copyFrom(rhoIO.internal);
        // BRAE_DUMP_INIT=<dir>: the INITIALIZED thermo state, before any equation is solved. Step 6 of
        // the liquid bring-up -- "the solver started" is not the same claim as "the solver started from
        // OpenFOAM's state", and the difference is what decides whether an iteration-1 failure is the
        // equation or the initial condition.
        if (const char* initDir = std::getenv("BRAE_DUMP_INIT"))
        {
            std::error_code iec;
            std::filesystem::create_directories(initDir, iec);
            auto dumpv = [&](const char* nm, const std::vector<scalar>& v)
            {
                std::ofstream o(std::string(initDir) + "/" + nm);
                o.precision(17);
                o << "n " << v.size() << " 1\n";
                for (scalar x : v) o << x << '\n';
            };
            dumpv("init_T",   th.T.host());
            dumpv("init_he",  th.he.host());
            dumpv("init_p",   solver.pDevice().host());
            dumpv("init_rhoThermo", th.rhoThermo.host());
            dumpv("init_rhoSolver", th.rho.host());
            if (th.CpField.size()) dumpv("init_Cp", th.CpField.host());
            if (th.kappa.size())   dumpv("init_kappa", th.kappa.host());
            dumpv("init_mu",    th.mu.host());
            dumpv("init_alpha", th.alpha.host());
            {   // grad(U) on the initial U: same input OF's `postProcess -func grad(U) -time 0` sees.
                const std::vector<scalar> gu = solver.gradUField();
                std::ofstream o(std::string(initDir) + "/init_gradU");
                o.precision(17);
                o << "n " << gu.size() << " 1\n";
                for (scalar x : gu) o << x << '\n';
            }
            dumpv("init_Tb",   solver.TBoundary());
            dumpv("init_rhob", solver.rhoBoundary());
            // THE PATCH MANIFEST, without which the boundary dumps above are just a flat list of numbers.
            // A comparison script had to guess where each patch started, and a wrong guess degraded to
            // comparing NOTHING and reporting perfect agreement -- which is exactly what happened to
            // step 6's "boundary matches OF to 0.00e+00". Emitting name and face count per patch, in the
            // same order and with the same cyclic/cyclicAMI exclusions DeviceBoundary applies, lets the
            // gate assert it found every patch it expected and compared every face it found.
            {
                std::ofstream o(std::string(initDir) + "/init_patches");
                o << "# name nFaces type   (DeviceBoundary order; cyclic/cyclicAMI excluded)\n";
                for (const auto& q : fvp)
                {
                    if (isCoupledInterfaceType(q.type)) continue;
                    o << q.name << ' ' << q.size << ' ' << q.type << '\n';
                }
            }
            {   // cell centres, so a failing-cell list can be located in space without another tool
                const std::vector<vector>& CC = g.C();
                std::ofstream o(std::string(initDir) + "/init_C");
                o.precision(17);
                o << "n " << CC.size() << " 3\n";
                for (const vector& v : CC) o << v.x << ' ' << v.y << ' ' << v.z << '\n';
            }
            std::printf("brae: wrote initialized thermo state to %s\n", initDir);
        }
        deviceRhoSeedPrev(th);
        // E7: OF validates the turbulence model AFTER the thermo is constructed; brae's solver ctor did it
        // before, so correctNut ran against a placeholder inlet density. Redo it now that rho is real.
        mark__("pre-revalidate");
        solver.revalidateAfterThermo(haveRhoFile && !restartRhoBoundaryThermo ? &rhoBnd0 : nullptr);
        // fixedRho and fixedValue on the rho file's patches: the registered rho holds their values for the whole run
        // (heldRhoPatch, setFixedRho)
        if (haveRhoFile)
        {
            std::vector<label> faces;
            std::vector<scalar> values;
            label off = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                const PatchFieldData<scalar>* e = findPatchEntry(rhoFd.boundary, fvp[pi]);
                if (e && heldRhoPatch(e->type))
                {
                    const std::vector<scalar>& v = rhoIO.boundary[pi]->value();
                    for (label i = 0; i < fvp[pi].size; ++i)
                    {
                        faces.push_back(off + i);
                        values.push_back(v[static_cast<std::size_t>(i)]);
                    }
                }
                off += fvp[pi].size;
            }
            solver.setFixedRho(std::move(faces), std::move(values));
        }

        // What brae RESOLVED from the case, not what the dict says. A relaxation factor silently left at
        // 1.0 is invisible in the fields and fatal on a stiff case.
        std::printf("brae_rhoSimpleFoam: solve  relTol p=%g U=%g k/%s=%g e|h=%g   tol p=%g U=%g e|h=%g   "
                    "GS U=%d k=%d %s=%d e|h=%d   SIMPLEC=%d nNonOrth=%d\n",
                    ctl.relTolP, ctl.relTolU, second.c_str(), ctl.relTolKE, eSolve.relTol,
                    ctl.tolP, ctl.tolU, eSolve.tol,
                    (int)ctl.gsU, (int)ctl.gsK, second.c_str(), (int)ctl.gsEps, (int)eSolve.useGS,
                    (int)ctl.consistent, ctl.nNonOrth);
        std::printf("brae_rhoSimpleFoam: relax  p=%g U=%g e|h=%g k=%g %s=%g rho=%g   pLimit=[%g, %g]\n",
                    ctl.relaxP, ctl.relaxU, rc.relaxHe, ctl.relaxK, second.c_str(), ctl.relaxEps, tc.relaxRho,
                    rc.limitMinP ? rc.pMinLimit : -1.0, rc.limitMaxP ? rc.pMaxLimit : -1.0);
        mark__("revalidate done");
        std::printf("brae_rhoSimpleFoam: %ld cells, subsonic %s, R=%.3f Cp=%.1f\n",
                    (long)nC, ctl.turbulent ? (ctl.sst ? "kOmegaSST" : "kEpsilon") : "laminar", tc.R, tc.Cp);

        // C5: SIMPLE residualControl. The compressible driver had none at all -- it always ran to endTime,
        // so a case asking to stop at p 1e-4 burned every remaining iteration and, more importantly, brae
        // reported a different iteration count than OF for the same input while claiming to run the same
        // case. OF's rule (empty dict never converges; `achieved && checked`) lives in the shared
        // ResidualControl, and its dict lookup is regex-aware, which matters here: every stock tutorial
        // writes its turbulence criteria as a pattern, e.g. `"(k|omega|e)" 1e-4`.
        const FoamDict* simpleDict = fvSolution.subDict("SIMPLE");
        // SIMPLE/momentumPredictor: simpleControl reads it (solutionControl.C:48-49, a Switch, so a word that is not
        // one stops the read), and rhoSimpleFoam's UEqn.H:19 then solves the momentum equation whatever it says --
        // unlike simpleFoam's UEqn.H:19-24. Read here for that refusal, and so the unread audit does not list an entry
        // this driver follows exactly; the momentum solve does not depend on it
        // (tests/simple_momentum_predictor_vs_openfoam.py, rhoSimpleFoam arm).
        if (simpleDict)
        {
            (void)simpleDict->switchOr("momentumPredictor", true);
        }
        ResidualControl resControl(simpleDict ? simpleDict->subDict("residualControl") : nullptr);
        // OF names the energy field by the case's own energy variable; the solve reports it as "he".
        const std::string heName = tc.internalEnergy ? "e" : "h";
        std::printf("  residualControl=%s\n", resControl.active() ? "on" : "off");

        // OF controlDict write cadence. dict_audit found that this driver read NONE of writeControl /
        // writeInterval / purgeWrite / deltaT / stopAt: it wrote exactly one time directory, at the end,
        // so a case asking to write every N iterations silently got nothing until convergence. The policy
        // is shared with gpuSimpleFoam (write_control.cuh); only the payload below is solver-specific.
        WriteControl wc(controlDict);

        // OF owns functionObjects in Time (Time.C:469) and drives read/start/execute/end itself, so a
        // solver cannot forget them. brae had no such class: gpuSimpleFoam.cu:744 hand-searched
        // `functions` for forceCoeffs and nothing else, and THIS driver never read `functions` at all --
        // so on gasMixing/injectorPipe (which ships scalarTransport, sampling and abort) every
        // functionObject was silently skipped. Adopted here first because rhoSimpleFoam had no support
        // to regress; simpleFoam and pimpleFoam migrate onto the same class next.
        // OF's runtime selection table, brae's equivalent: the factory is handed to Time, which
        // registers it before read() -- so read() builds what it recognises and reports only what
        // genuinely has no implementation.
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
                const std::string fieldPath = t0 + "/" + spec.field;
                auto fo = std::make_unique<ScalarTransportFO>(std::move(spec), fieldPath, caseDir, timeRegistry);
                scalarTransports.push_back(fo.get());
                return fo;
            });
        // Time values are measured from where this run actually STARTS, which `startFrom latestTime`
        // can make different from controlDict's startTime.
        wc.setStartTime(tStart);
        const std::string wsrc = t0 + "/";
        // The vol fields' digits: the case's writePrecision, which Time makes IOstream's default precision (TimeIO.C:
        // 375-390), where it asks more than the 12 this writer always wrote. A restart reads them back: MEASURED on the bc
        // rows' rhoSimpleFoam fixedJump baffle (writePrecision 17) restarted at step 10, U, p, T, rho, k, omega and nut were
        // 1e-12 (relative L2) from the continuous run's at step 11, the 12 digits' rounding (Arrhenius 6798411). Under 12 it
        // keeps 12, as before, where OpenFOAM writes fewer (etc/controlDict:37 its 6). CONTROL
        // BRAE_CONTROL_RHO_WRITE_PRECISION_12=1: 12 whatever the case asks, as before.
        static const bool writePrecision12 = std::getenv("BRAE_CONTROL_RHO_WRITE_PRECISION_12") != nullptr;
        const int volPrecision = writePrecision12 ? 12 : std::max(12, controlDict.intOr("writePrecision", 12));
        // the write's time value and runTime.timeIndex(), which uniform/time records (set by each call below)
        double writeValue = 0;
        long writeIndexAbs = 0;
        const int timePrecision = controlDict.intOr("writePrecision", 6);
        auto writeTimeDir = [&](const std::string& tname, bool finalWrite)
        {
            const std::string outDir = caseDir + "/" + tname;
            std::filesystem::create_directories(outDir);
            // uniform/time first, as Time::writeTimeDict does before the objects (TimeIO.C:508-539): its index is what a
            // restart from this write -- brae's or OpenFOAM's -- resumes runTime.timeIndex() from (Time.C:302-307). This
            // driver wrote none, so a restart from its own write counted from 0 where OpenFOAM's from its write resumes
            // the index. deltaT0 is deltaT: a steady run's step never changes
            writeUniformTime(caseDir, tname, writeValue, writeIndexAbs, static_cast<double>(wc.deltaT()),
                             static_cast<double>(wc.deltaT()), timePrecision);
            // scalarTransport tracers: OpenFOAM's field is NO_WRITE (scalarTransport.C:66-67) and only the object's
            // write() writes it, after its execute (:379-389), which ScalarTransportFO::write does. Here only at the
            // final write, after Time::end()'s last execute. BRAE_CONTROL_TRACER_WRITE_BEFORE_SOLVE: every write, before
            // the object has run, as before.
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
            // A cyclicAMI, cyclicACMI or cyclicPeriodicAMI patch's `value`, as cyclicAMIFvPatchField::write and
            // cyclicACMIFvPatchField::write write it: the patch evaluated on the field's final cells (coupledFvPatchField::
            // evaluate, DeviceSimpleSolver::amiPatchValues). p and rho are relaxed at the tail of the iteration (pEqn.H:70,
            // :95), and relax ends in correctLocalBoundaryConditions, which re-evaluates a coupled patch from the result's
            // cells; T is thermo's, from he's patch value, the coupled evaluation of he, linear in T under hConst. This
            // path wrote the template's entry: no value at all on a cyclicAMI (OpenFOAM writes one), the start value on a
            // cyclicACMI, whose field cannot be read without one (cyclicACMIFvPatchField.C:92-124). CONTROL
            // BRAE_CONTROL_AMI_TEMPLATE_VALUES=1: the template, as before. rho too: OpenFOAM's written rho on the
            // tests/bc_rows cyclicACMI fixture is the evaluation of its written cells to 3.7e-12, where the EOS at the
            // written p and T patch values is 9.6e-06 off it (Arrhenius 6724678).
            using AmiF = DeviceSimpleSolver::AmiValueField;
            const auto amiU = solver.amiPatchValuesU(fvp);
            const auto amiP = solver.amiPatchValues(AmiF::p, fvp);
            const auto amiT = solver.amiPatchValues(th.T, fvp);
            const auto amiRho = solver.amiPatchValues(th.rho, fvp);
            // a codedMixed patch's refValue, refGradient and valueFraction as its snippet last set them (codedMixedWriteEntries)
            auto codedU = codedMixedWriteEntries<vector>(solver, 0, volPrecision);
            // ...and fixedShearStress's tau, pressurePIDControlInletVelocity's entries and state (UPatchStateEntries)
            for (const auto& se : solver.UPatchStateEntries(volPrecision))
            {
                codedU[se.first] += se.second;
            }
            // ...and a maxwellSlipU patch the entries maxwellSlipUFvPatchVectorField::write emits before the value
            // (.C:195-216), the refValue and valueFraction as its last update left them (the names it reads are this
            // solver's own, which writeEntryIfDifferent leaves out; the factory refuses curvature on)
            for (std::size_t i = 0; i < solver.maxwellSlipPatches().size(); ++i)
            {
                const DeviceSimpleSolver::MaxwellSlipPatch& mp = solver.maxwellSlipPatches()[i];
                std::vector<scalar> vf;
                std::vector<vector> ref;
                solver.maxwellSlipState(i, vf, ref);
                // Field::writeEntry writes `uniform` when every value is the first (Field.C, uniform())
                auto uniformOf = [](const std::vector<vector>& v)
                {
                    bool u = !v.empty();
                    for (const vector& x : v)
                    {
                        u = u && x.x == v.front().x && x.y == v.front().y && x.z == v.front().z;
                    }
                    return u;
                };
                auto uniformScalar = [](const std::vector<scalar>& v)
                {
                    bool u = !v.empty();
                    for (const scalar x : v)
                    {
                        u = u && x == v.front();
                    }
                    return u;
                };
                std::ostringstream os;
                os << std::setprecision(volPrecision);
                os << "        accommodationCoeff " << mp.accommodationCoeff << ";\n";
                os << "        Uwall           ";
                writeFieldValue(os, uniformOf(mp.Uwall), mp.Uwall.empty() ? vector{0, 0, 0} : mp.Uwall.front(), mp.Uwall);
                os << "        thermalCreep    " << (mp.thermalCreep ? "true" : "false") << ";\n";
                os << "        curvature       false;\n";
                os << "        refValue        ";
                writeFieldValue(os, uniformOf(ref), ref.empty() ? vector{0, 0, 0} : ref.front(), ref);
                os << "        valueFraction   ";
                writeFieldValue(os, uniformScalar(vf), vf.empty() ? scalar(0) : vf.front(), vf);
                codedU[mp.name] += os.str();
            }
            // ...and a swirlFanVelocity pair its evaluated value, the owner's jump and entries (writeSwirlFanPatchEntry)
            const auto swirlU = solver.swirlPatchValues(fvp);
            for (const auto& se : solver.swirlWriteEntries(volPrecision))
            {
                codedU[se.first] += se.second;
            }
            writeVolField(wsrc + "U", outDir + "/U", solver.U(), fvp, volPrecision, solver.UBoundary(), nullptr,
                          codedU.empty() ? nullptr : &codedU, nullptr, swirlU.empty() ? nullptr : &swirlU,
                          amiU.empty() ? nullptr : &amiU);
            {
                // a fixedFluxPressure patch writes the `gradient` constrainPressure last set, before its value
                // (fixedGradientFvPatchField::write), as gpuPimpleFoam's writer does: a restart, OpenFOAM's or brae's, takes the
                // file's gradient beside its value (fixedFluxPressureFvPatchScalarField.C, readGradientEntry/readValueEntry)
                // and starts from zero without it
                std::map<std::string, std::string> pExtra;
                for (const auto& fg : solver.fixedFluxPressureGradients(fvp))
                {
                    const std::vector<scalar>& gr = fg.second;
                    bool uniform = !gr.empty();
                    for (const scalar v : gr)
                    {
                        uniform = uniform && v == gr.front();
                    }
                    std::ostringstream os;
                    os << std::setprecision(17);
                    os << "        gradient        ";
                    writeFieldValue(os, uniform, uniform ? gr.front() : scalar(0), gr);
                    pExtra[fg.first] = os.str();
                }
                // ...and a syringePressure or plenumPressure patch the state the solver advanced
                for (const auto& se : solver.pressureFamilyStateEntries())
                {
                    pExtra[se.first] += se.second;
                }
                // ...and a codedMixed patch its state
                for (const auto& ce : codedMixedWriteEntries<scalar>(solver, 1, volPrecision))
                {
                    pExtra[ce.first] += ce.second;
                }
                // ...and a jump cyclic's patches (fan, fixedJump, uniformJump, porousBafflePressure) their own jump and
                // evaluated value (writeFanPatchEntry, writeJumpCyclicPatchEntry)
                const auto fanP = solver.fanPatchValues(fvp);
                writeVolField(wsrc + "p", outDir + "/p", solver.p(), fvp, volPrecision, solver.pBoundary(), nullptr,
                              pExtra.empty() ? nullptr : &pExtra, nullptr, fanP.empty() ? nullptr : &fanP,
                              amiP.empty() ? nullptr : &amiP);
            }
            {
                std::vector<scalar> Tout(nC);
                th.T.copyTo(Tout);
                // fixedIncidentRadiation writes the gradient its last update set (fixedGradientFvPatchField::write,
                // fixedIncidentRadiationFvPatchScalarField.C:192), the start file's until the first update; externalWall
                // HeatFluxTemperature naming qr and thermalBaffle1D their qr state, qrPrevious, which their constructors
                // read back (externalWallHeatFluxTemperatureFvPatchScalarField.C:139-149, :524-530, written with qr
                // named; thermalBaffle1DFvPatchScalarField.C:125-128, :435, always).
                // CONTROL BRAE_CONTROL_THERMAL_QRPREVIOUS_UNWRITTEN=1: qrPrevious left out, a restart starts it at zero
                static const bool qrPreviousUnwritten = std::getenv("BRAE_CONTROL_THERMAL_QRPREVIOUS_UNWRITTEN") != nullptr;
                const auto entry = [&](
                    std::ostringstream& os,
                    const char* key,
                    const std::vector<scalar>& v)
                {
                    bool uniform = true;
                    for (const scalar x : v)
                    {
                        uniform = uniform && x == v.front();
                    }
                    os << key;
                    writeFieldValue(os, uniform, uniform ? v.front() : scalar(0), v);
                };
                std::map<std::string, std::string> TExtra;
                for (const ThermalPatch& tp : solver.thermalPatches())
                {
                    std::ostringstream os;
                    os << std::setprecision(volPrecision);
                    if (tp.kind == ThermalPatchKind::fixedIncidentRadiation && !tp.lastGradient.empty())
                    {
                        entry(os, "        gradient        ", tp.lastGradient);
                    }
                    const bool ewhf = tp.kind == ThermalPatchKind::externalPower
                                   || tp.kind == ThermalPatchKind::externalFlux
                                   || tp.kind == ThermalPatchKind::externalCoefficient;
                    const bool qrState = (ewhf && tp.qrName != "none") || tp.kind == ThermalPatchKind::baffle1D;
                    if (qrState && !tp.qrPrevious.empty() && !qrPreviousUnwritten)
                    {
                        entry(os, "        qrPrevious      ", tp.qrPrevious);
                    }
                    // externalWallHeatFluxTemperature's mixed state, as its last update left it, which a restart's
                    // constructor reads back and relaxation lerps from (:532-535, :151-162)
                    if (ewhf && !tp.mixedRefValue.empty())
                    {
                        entry(os, "        refValue        ", tp.mixedRefValue);
                        entry(os, "        refGradient     ", tp.mixedRefGrad);
                        entry(os, "        valueFraction   ", tp.mixedValueFraction);
                    }
                    if (!os.str().empty())
                    {
                        TExtra[tp.name] = os.str();
                    }
                }
                writeVolField(wsrc + "T", outDir + "/T", Tout, fvp, volPrecision, solver.TBoundary(), nullptr,
                              TExtra.empty() ? nullptr : &TExtra, nullptr, nullptr, amiT.empty() ? nullptr : &amiT);
            }
            {
                // rho, so the gate can compare the EOS result directly rather than inferring it from p and T.
                // 0/T is only a TEMPLATE for the FoamFile header here -- the identity, the dimensions and every
                // boundary entry are declared, not inherited. Written from T alone, rho came out as `object T`,
                // dimensions of temperature, an inlet density of 300 and (once B5 landed) a fixedGradient
                // density of 20000 kg/m^4, all of which OF reads back without complaint.
                // a held patch of the rho file (fixedRho, fixedValue) keeps its type, as OpenFOAM writes the field it read
                std::map<std::string, std::string> rhoTypes;
                for (const FvPatch& fp : fvp)
                {
                    const PatchFieldData<scalar>* e = findPatchEntry(rhoFd.boundary, fp);
                    if (e && heldRhoPatch(e->type))
                    {
                        rhoTypes[fp.name] = e->type;
                    }
                }
                const DerivedFieldSpec rhoSpec{"rho", "dimensions      [1 -3 0 0 0 0 0];", nullptr,
                                               rhoTypes.empty() ? nullptr : &rhoTypes};
                std::vector<scalar> rhoOut(nC);
                th.rho.copyTo(rhoOut);
                // the registered rho's patch values, which OpenFOAM writes (createFields.H:12-23, pEqn.H:105-110), not
                // thermo's (registeredRhoBoundary). CONTROL BRAE_CONTROL_RHO_WRITE_THERMO_BOUNDARY=1: thermo's, as before.
                static const bool rhoWriteThermo = std::getenv("BRAE_CONTROL_RHO_WRITE_THERMO_BOUNDARY") != nullptr;
                writeVolField(wsrc + "T", outDir + "/rho", rhoOut, fvp, volPrecision,
                              rhoWriteThermo ? solver.rhoBoundary() : solver.registeredRhoBoundary(), &rhoSpec, nullptr,
                              nullptr, nullptr, amiRho.empty() ? nullptr : &amiRho);
            }
            if (ctl.turbulent)
            {
                const auto amiK = solver.amiPatchValues(AmiF::k, fvp);
                const auto amiE = solver.amiPatchValues(AmiF::eps, fvp);
                const auto amiN = solver.amiPatchValues(AmiF::nut, fvp);
                const auto codedK = codedMixedWriteEntries<scalar>(solver, 2, volPrecision);
                const auto codedE = codedMixedWriteEntries<scalar>(solver, 3, volPrecision);
                writeVolField(wsrc + "k", outDir + "/k", solver.k(), fvp, volPrecision, solver.kBoundary(), nullptr,
                              codedK.empty() ? nullptr : &codedK, nullptr, nullptr, amiK.empty() ? nullptr : &amiK);
                // the 2nd turbulence scalar shares one slot: omega on kOmegaSST, epsilon on kEpsilon
                writeVolField(wsrc + second, outDir + "/" + second, solver.eps(), fvp, volPrecision, solver.epsBoundary(), nullptr,
                              codedE.empty() ? nullptr : &codedE, nullptr, nullptr, amiE.empty() ? nullptr : &amiE);
                writeVolField(wsrc + "nut", outDir + "/nut", solver.nut(), fvp, volPrecision, solver.nutBoundary(), nullptr, nullptr,
                              nullptr, nullptr, amiN.empty() ? nullptr : &amiN);
                // alphat: the compressible eddy diffusivity is MUST_READ and AUTO_WRITE (EddyDiffusivity.C:72-86), so
                // OpenFOAM writes it beside nut at every write, as the last correctNut left it (EddyDiffusivity.C:37-38):
                // rho*nut/Prt in the cells, the patches DeviceSimpleSolver::alphatBoundary. This path never wrote it.
                // CONTROL BRAE_CONTROL_RHO_ALPHAT_NOT_WRITTEN=1: not written, as before.
                static const bool alphatNotWritten = std::getenv("BRAE_CONTROL_RHO_ALPHAT_NOT_WRITTEN") != nullptr;
                const bool alphatTemplate = std::filesystem::exists(wsrc + "alphat")
                                         || std::filesystem::exists(wsrc + "alphat.gz");
                if (alphatTemplate && !alphatNotWritten)
                {
                    const std::vector<scalar> alphatB = solver.alphatBoundary();
                    if (alphatB.empty())
                    {
                        throw std::runtime_error("brae: rhoSimpleFoam's default device path has no alphat patch values to "
                                                 "write (no nut patch values or no per-face Prt); refusing rather than "
                                                 "echoing the start directory's.");
                    }
                    std::vector<scalar> alphatOut(nC);
                    th.alphat.copyTo(alphatOut);
                    // ...and a cyclicAMI's `value`, the patch evaluated on alphat's cells as correctNut leaves it
                    // (alphat_.correctBoundaryConditions(), EddyDiffusivity.C:37-38), as k's and nut's above. This
                    // wrote the template's (uniform 0): measured on the bc rows' cyclicAMI cut under RAS, 9.7e-01 on
                    // the pair against OpenFOAM's. CONTROL BRAE_CONTROL_AMI_TEMPLATE_VALUES=1: the template, as before
                    const auto amiAlphat = solver.amiPatchValues(th.alphat, fvp);
                    writeVolField(wsrc + "alphat", outDir + "/alphat", alphatOut, fvp, volPrecision, alphatB, nullptr, nullptr,
                                  nullptr, nullptr, amiAlphat.empty() ? nullptr : &amiAlphat);
                }
            }
            // the P1 model's AUTO_WRITE fields (P1.C:53-93): G (its patches' values; the template keeps each patch's own
            // entries), qr (READ_IF_PRESENT: the start's file as the template where there is one, calculated otherwise)
            // and a_ (calculated, uniform a after the first calculate, zero before)
            if (radiationOn)
            {
                const radiation::DeviceP1& rad = *solver.radiationModel();
                writeVolField(wsrc + "G", outDir + "/G", rad.GCells(), fvp, volPrecision, rad.GPatchValues());
                const bool qrTemplate = std::filesystem::exists(wsrc + "qr");
                const DerivedFieldSpec qrSpec{"qr", "dimensions      [1 0 -3 0 0 0 0];", nullptr, nullptr};
                writeVolField(qrTemplate ? wsrc + "qr" : wsrc + "G", outDir + "/qr", rad.qrCells(), fvp, volPrecision,
                              rad.qrPatchValues(), qrTemplate ? nullptr : &qrSpec);
                const DerivedFieldSpec aSpec{"a", "dimensions      [0 -1 0 0 0 0 0];", nullptr, nullptr};
                const std::vector<scalar> aCells(static_cast<std::size_t>(nC), rad.a());
                const std::vector<scalar> aPatch(rad.qrPatchValues().size(), rad.a());
                writeVolField(wsrc + "G", outDir + "/a", aCells, fvp, volPrecision, aPatch, &aSpec);
            }
            // phi, so a restart RESUMES the conservative mass flux instead of rebuilding it. OF's
            // compressibleCreatePhi.H pairs READ_IF_PRESENT with AUTO_WRITE; brae read it (see
            // read_surface_field.cuh) but never wrote it, so a brae->brae restart always fell back to
            // interpolate(rho*U)&Sf -- a DIFFERENT field from the corrected phi, which is exactly the
            // discrepancy the phi read was added to remove. Dimensions are the compressible MASS flux
            // [1 0 -1 0 0 0 0] (kg/s), not the incompressible volumetric default.
            // 17 digits, whatever the vol fields use: this field is read back to seed a restart, so it
            // wants an exact double round-trip rather than display precision.
            // ...with the coupled pairs' face fluxes, which phi's coupled patches write as their `value` and the restart
            // above restores (none under BRAE_CONTROL_STEADY_CYCLIC_PHI_REBUILT, as before)
            static const bool cyclicPhiUnwritten = std::getenv("BRAE_CONTROL_STEADY_CYCLIC_PHI_REBUILT") != nullptr;
            std::map<std::string, std::vector<scalar>> ifPhi;
            for (auto& b : solver.interfacePatchFlux())
            {
                if (!cyclicPhiUnwritten && b.first >= 0 && b.first < static_cast<label>(fvp.size()))
                {
                    ifPhi[fvp[b.first].name] = std::move(b.second);
                }
            }
            writeSurfaceField(outDir + "/phi", solver.phiInternal(), solver.phiBoundary(), fvp,
                              17, "[1 0 -1 0 0 0 0]", ifPhi);
            std::printf("written %s/{U,p,T,rho,phi%s}\n", outDir.c_str(),
                        ctl.turbulent ? (ctl.sst ? ",k,omega,nut,alphat" : ",k,epsilon,nut,alphat") : "");
            wc.recordWritten(caseDir, tname);
        };

        // endTime is ABSOLUTE, not a run length. OF's Time::run() tests `value() < endTime - 0.5*deltaT`,
        // so a case restarted at 10 with endTime 20 runs TEN more steps and finishes at 20. brae looped
        // `iter <= endTime` from 1, which on that restart ran TWENTY steps and finished at 30 -- silently
        // changing the iteration count, the write times, and any comparison of a restarted run against a
        // continuous one. Only correct when startTime is 0, which is why every fresh-start case hid it.
        // OF Time::run tests `value() < endTime - 0.5*deltaT` and operator++ ACCUMULATES the value
        // (Time.C:785, :1067). std::lround on the quotient disagrees at ratio n + 0.5: measured, real
        // OpenFOAM runs 2 steps at startTime 0 / endTime 1 / deltaT 0.4 where lround gives 3.
        const long nSteps = openFoamNSteps(static_cast<double>(tStart),
                                           static_cast<double>(endTime),
                                           static_cast<double>(wc.deltaT()));
        if (nSteps < 1)
            throw std::runtime_error(
                "controlDict endTime (" + [&] { char b[40]; std::snprintf(b, sizeof b, "%g", double(endTime)); return std::string(b); }()
                + ") is not beyond the start time (" + startName + "): there is nothing to run. endTime is an ABSOLUTE time, not a number of "
                "iterations -- on a restart set it past the time you are restarting from.");
        Time time(controlDict, &wc, static_cast<int>(nSteps), foTypes);
        // runTime.timeIndex() at the start: the start's uniform/time index (Time.C:302-307), 0 without that file, as
        // OpenFOAM keeps setTime(startTime_, 0)'s. Time takes it for writeControl timeStep's switch and the
        // functionObjects' index; the radiation model's solverFreq counts it (below)
        const std::optional<long> startIndexRead = readUniformTimeIndex(t0);
        const long startIndex = startIndexRead.value_or(0);
        time.setStartIndex(startIndex);
        // OpenFOAM's scalarTransport on a mass flux solves fvm::ddt(rho, s) + fvm::div(phi, s) - fvm::laplacian(D, s)
        // (scalarTransport.C:319) under the case's ddt default; rhoSimpleStep's solvePassiveScalar carries none. The RAS
        // refusal above covers a turbulent case; this covers a laminar one.
        if (!scalarTransports.empty())
        {
            const std::string ddtWord = readDdtSchemeWord(caseDir + "/system/fvSchemes");
            if (!ddtWord.empty() && ddtWord != "steadyState")
            {
                throw std::runtime_error("brae: fvSchemes ddtSchemes default '" + ddtWord + "' with a scalarTransport "
                                         "function object on rhoSimpleFoam's default device path: OpenFOAM's tracer "
                                         "equation takes fvm::ddt(rho, s) under it, which this path does not carry. "
                                         "Refusing rather than solve the tracer steady.");
            }
        }

        int nIter = static_cast<int>(nSteps);
        bool converged = false;
        scalar cumulativeCont = 0;   // OF's "cumulative =" in the continuity-error line
        // `brae check --setup`: everything above is the run's own setup; stop before its first iteration
        if (cli::checkSetupDone("rhoSimpleFoam")) return 0;
        poolStatsAt("start-up", false);
        // the host heap's free pages back to the kernel at the loop's start, and after its first step
        hostTrim();
        // runTime.timeIndex() as OpenFOAM carries it across a restart, which the radiation model's solverFreq counts
        // (radiationModel.C:235): the start's index (startIndex above) plus the iterations run. brae's time.timeIndex()
        // counts from the restart (1 at iteration 11), so under solverFreq 3 its solves fell on 13, 16 and 19 where
        // OpenFOAM's fall on 12, 15 and 18: the solverFreq arm of tests/bc_rows/rows_radiation.py restarted at iteration 10
        // ended 5.9e-04 from OpenFOAM's restart on qr (Arrhenius 6894703)
        while (time.loop())
        {
            const int iter = time.timeIndex();
            clearTurbulenceReport();
            // the iteration's time, as runTime holds it inside simple.loop(): what T's expressions read
            solver.setExpressionTime(time.timeValue(), time.deltaT());
            // ...and what every boundary sampling a Function1 of time reads in its updateCoeffs: uniformTotalPressure's p0
            // (uniformTotalPressureFvPatchScalarField.C:151), surfaceNormalFixedValue's ramp, a coded snippet's t.
            // gpuSimpleFoam's loop advances it; this one set it at the start time only, so a p0 table ran frozen at p0(0):
            // bc row rhoSimpleFoam/uniformTotalPressure_forms, brae 3.2e-12 from that wrong form and 5.1e-02 from
            // OpenFOAM (U inlet; Arrhenius 6724051). CONTROL BRAE_CONTROL_SIMPLE_TIME_FROZEN=1: the start time throughout
            static const bool simpleTimeFrozen = std::getenv("BRAE_CONTROL_SIMPLE_TIME_FROZEN") != nullptr;
            if (!simpleTimeFrozen)
            {
                solver.setTime(time.timeValue());
            }
            // ...and the iteration's index and deltaT, which syringePressure and plenumPressure advance their state by
            solver.setPressureFamilyClock(time.timeIndex(), time.deltaT());
            // ...and which the synthetic-turbulence inlets on U draw by, once an iteration (simpleControl::loop's runTime++)
            solver.setSteadyInletClock(time.timeIndex(), time.deltaT());
            // ...and by which each fvOptions source with a time window is on or off: cellSetOption::isActive asks
            // inTimeLimits of the time's value each time a source is requested (cellSetOption.C:385, cellSetOptionI.H:
            // 43-52), steady or not. The set-up applied every source; where a window opens or closes the sources are read
            // again without the ones it holds off. CONTROL BRAE_CONTROL_FVOPTIONS_STEADY_WINDOW_IGNORED=1: every source at
            // every iteration, as before
            if (!fvo.windows.empty() && !fvoptions_detail::steadyWindowIgnored())
            {
                std::string state;
                const std::set<std::string> off = fvOptionsWindowOff(fvo.windows, time.timeValue(), state);
                if (fvoWindowState.empty())
                {
                    fvoWindowState.assign(fvo.windows.size(), '1');
                }
                if (state != fvoWindowState)
                {
                    const FvOptionsData now = readFvOptions(caseDir, fvoZones, g.V(), nC, g.C(), true, &off);
                    solver.resetFvOptions(now);
                    std::printf("  fvOptions at time %g: %d source(s) on, %zu held off by their time window\n",
                                static_cast<double>(time.timeValue()), now.count, off.size());
                    fvoWindowState = state;
                }
            }
            // ...and which the radiation model's solverFreq counts (radiationModel.C:235)
            solver.setRadiationTimeIndex(startIndex + static_cast<long>(iter));
            const DeviceSimpleResidual r = [&]()
            {
                try
                {
                    return solver.rhoSimpleStep();
                }
                catch (const ThermoTStop& e)
                {
                    throw std::runtime_error(e.line("rhoSimpleFoam", "Time = " + time.timeName(), timePrecision));
                }
            }();
            poolPhase("output");
            poolStatsAtStepEnd(static_cast<long>(iter));
            poolStepCount();
            hostTrimAfterFirstStep();
            // OF prints a cumulative continuity error; brae's residual carries the per-step one.
            cumulativeCont += r.contGlobal;
            printOfResidualLog(iter, r, cumulativeCont);   // no-op unless BRAE_OF_LOG=1
            if (iter % 50 == 0 || iter == 1)
            {
                // OF prints the TIME NAME (rhoSimpleFoam.C's runTime.timeName()), not the iteration
                // index. They coincide only at startTime 0 with deltaT 1, which every fixture in
                // validation/ is -- the blind spot that hid the same thing on the V2 driver until
                // queue item 39. brae::Time already carries the name.
                std::printf("Time = %s   Ux %.4e  p %.4e  contGlobal %.4e\n",
                            time.timeName().c_str(), r.Ux, r.p, r.contGlobal);
            }
            resControl.beginIteration();
            // U is gated on Ux alone, matching gpuSimpleFoam: brae tracks no solved-directions mask, so the
            // out-of-plane component of a 2D/empty or wedge case carries a degenerate residual that would
            // wrongly block convergence on every 2D case.
            // EVERY criterion is evaluated, with no short circuit and no early break. OF does the same:
            // solutionControl loops the whole residualControl_ list and ANDs the outcomes, because each
            // entry also has to be COUNTED -- its `checked` flag is what stops an empty or unmatched dict
            // from declaring convergence on nothing.
            //
            // `a && b` skips b whenever a is false, so on any iteration where p had not yet converged the
            // U / e / turbulence targets were never looked up at all. The converged DECISION was the same
            // (false either way), but the criteria were never counted and dict_audit correctly reported
            // residualControl/U, /e and /(k|epsilon) as entries brae never read.
            bool achieved = resControl.ok(r.p,  "p");
            achieved      = resControl.ok(r.Ux, "U") && achieved;   // U gated on Ux alone (see below)
            // The ENERGY, from the residual struct. correctTurbulence() clears the shared report store
            // before the turbulence solves, so the EEqn's entry is gone by the time the loop below runs --
            // `residualControl { e 1e-3; }` was therefore never evaluated and never counted.
            achieved      = resControl.ok(r.he, heName) && achieved;
            for (const auto& e : turbulenceReport())
                achieved = resControl.ok(e.perf.initialResidual, e.field == "he" ? heName : e.field) && achieved;
            if (resControl.converged(achieved)) { converged = true; nIter = iter; time.stop(); break; }
            // Intermediate write. Skipped on the last iteration, which the final write below covers.
            const scalar tval = wc.timeValue(iter);
            if (time.writeTime())
            {
                writeValue = static_cast<double>(tval);
                writeIndexAbs = startIndex + iter;
                writeTimeDir(WriteControl::timeName(tval), false);
            }
        }
        time.end();   // OF Time.C:801 -- final time step
        poolStatsAt("loop end", true);
        std::printf(converged ? "SIMPLE solution converged in %d iterations\n"
                              : "SIMPLE reached endTime (%d iterations)\n", nIter);

        // Always write the final (converged / endTime) state, as OF's writeAndEnd does. Named from the
        // TIME VALUE, not the iteration count, so a case with deltaT != 1 gets OF's directory names.
        const std::string finalName = WriteControl::timeName(wc.timeValue(nIter));
        writeValue = static_cast<double>(wc.timeValue(nIter));
        writeIndexAbs = startIndex + nIter;
        writeTimeDir(finalName, true);
        std::printf("brae_rhoSimpleFoam: wrote %s\n", (caseDir + "/" + finalName).c_str());
        return 0;
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
