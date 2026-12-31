// cf gpuSimpleFoam, steady incompressible SIMPLE solver, single-GPU device-resident. Reads the case dicts
// (controlDict / fvSolution / transportProperties / turbulenceProperties) and start fields, runs the whole
// SIMPLE(+kEpsilon) loop on the GPU via DeviceSimpleSolver (U/p/phi/k/eps/nut never leave the device between
// iterations), and writes the converged fields when fvSolution residualControl is met or controlDict endTime
// is reached. The momentum is the faithful incompressible stress div(phi,U)-laplacian(nuEff,U)-div(nuEff*
// dev2(T(grad U))); the pressure uses the device AMG-PCG. Mirrors the host brae_simpleFoam control flow.
//
//   brae -case <caseDir>
#include <iomanip>
#include "io_precision.cuh"   // setIOPrecision: OF ties every Info line to writePrecision
#include "bound_report.cuh"   // printBounding: Foam::bound's message, one formatter for both arms
#include "primitive_mesh.cuh"
#include "acmi_area_scaling.cuh"
#include "fv_geometry.cuh"
#include "fv_patch.cuh"
#include "geometric_field.cuh"
#include "foam_field_reader.cuh"
#include "foam_field_writer.cuh"
#include "forces.cuh"
#include "mrf_read.cuh"
#include "MRF_cpp.cuh"   // cpu::MRF: MRFZoneList as OpenFOAM reads and classifies it
#include "fv_options.cuh"
#include "turbulent_inlet.cuh"
#include "solution_health.cuh"
#include "memory_probe.cuh"   // BRAE_MEMORY_PROBE: memory at fixed iterations, host_smoother_memory's reading
#include "turb_blowup.cuh"
#include "foam_dict.cuh"
#include "dict_audit.cuh"
#include "scheme_parse.cuh"
#include "linear_solver_setup.cuh"   // readLinearSolverControls (shared with gpuRhoSimpleFoam)   // parseFvSchemesControls: shared fvSchemes div/laplacian scheme parse (steady + transient)
#include "pool_steps.cuh"   // hostTrim, poolStepCount: what the loop tells the device pool and the host heap
#include "solver_dispatch.cuh"   // dispatchSolver + execSibling: route to the solver / component that owns the work
#include "brae_cli.cuh"        // brae --version | solvers | capabilities | check | run: the command line
#include "simpleFoamV2.cuh"      // the rebuilt path + its envelope guard (BRAE_SIMPLEFOAM_V2)
#include "simpleControl_cpp.cuh"  // applyToField: residualControl's names matched as OpenFOAM matches them
#include "benchmark.cuh"         // brae benchmark [sample]: the standard workload, pulled from the template repo
#include "turbulence_setup.cuh"   // readTurbulenceModel + readTurbulenceFields (shared with pimpleFoam)
#include "sweep_cases.cuh"   // brae -cases c1 c2 ...: multi-GPU mesh/parameter study (orchestrator mode)
#include "../common/read_surface_field.cuh"   // OF READ_IF_PRESENT for phi on restart
#include "fvc.cuh"
#include "device_simple_foam.cuh"
#include "coded_bc_setup.cuh"         // CodedBCSpec + parseCodedBCs + setupCodedBCs (shared with gpuPimpleFoam)
#include "expr_bc_setup.cuh"          // setupExprBCs: exprFixedValue / exprMixed (shared with gpuPimpleFoam)
#include "frozen_bc_guard.cuh"
#include "fan_pressure.cuh"   // fanPressure: the fan curve + direction, read where caseDir is known
#include "brae_time.cuh"
#include "time_dict_writer.cuh"   // uniform/time: written at each write, its index read back at a restart
#include "forces_fo.cuh"   // OF functionObjects::forces and forceCoeffs, every step, on the device
#include "wall_shear_stress_fo.cuh"   // OF functionObjects::wallShearStress, on the device
#include "scalar_transport_fo.cuh"   // OF functionObjects::scalarTransport, on the device flux   // OF Time/functionObjectList lifecycle, owned centrally (not per solver)

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <chrono>
#include <deque>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <fstream>
#include <sstream>
#include <vector>
#include "start_time.cuh"   // openFoamNSteps: OF Time::run's own step count
#include "case_renumbering.cuh"   // BRAE_RENUMBER

using namespace brae;

// simpleFoam builds its mesh as a dynamicFvMesh (simpleFoam.C:87, createDynamicFvMesh.H) and moves it at the top of
// every iteration (simpleFoam.C:103, mesh.controlledUpdate()). A constant/dynamicMeshDict selects the class by its
// `dynamicFvMesh` word (dynamicFvMeshNew.C:53-57); without the file the mesh is a staticFvMesh (:112). brae's
// simpleFoam does not move a mesh: on the boundary-row channel turned at 0.01 rad/s by solidBody rotatingMotion it
// solved on the unmoved mesh, p 1.03 from OpenFOAM's at iteration 20 (measured 2026-12-18). Refused by name until the
// motion is ported. CONTROL BRAE_CONTROL_SIMPLE_MOTION_IGNORED=1: unrefused, as before
static void refuseSimpleFoamMeshMotion(const std::string& caseDir)
{
    if (std::getenv("BRAE_CONTROL_SIMPLE_MOTION_IGNORED") != nullptr)
    {
        return;
    }
    const std::string path = caseDir + "/constant/dynamicMeshDict";
    if (!std::filesystem::exists(path))
    {
        return;
    }
    const FoamDict dict = readDict(path);
    const std::string type = dict.wordOr("dynamicFvMesh", "");
    if (type == "staticFvMesh")
    {
        return;
    }
    if (type.empty())
    {
        throw std::runtime_error("brae: simpleFoam: constant/dynamicMeshDict has no `dynamicFvMesh` entry, which "
                                 "OpenFOAM stops on (dynamicFvMeshNew.C:57).");
    }
    throw std::runtime_error("brae: simpleFoam: constant/dynamicMeshDict selects `dynamicFvMesh " + type + "`, which "
                             "OpenFOAM's simpleFoam moves at the top of every iteration (simpleFoam.C:87, :103); brae's "
                             "simpleFoam does not move the mesh. Refusing rather than solving on the unmoved mesh: "
                             "remove the file, or select `dynamicFvMesh staticFvMesh;`, in both codes' case to compare "
                             "them.");
}

// kOmegaSSTLM's two transition scalars take the case's own convection scheme, each its own entry (kOmegaSSTLM.C:537
// fvm::div(alphaRhoPhi, ReThetat_), :573 gammaInt_'s). This driver ran both upwind, `bounded` as div(phi,U) said,
// whatever they named: on T3A's `bounded Gauss linearUpwind grad` k was 6.8e-03 from OpenFOAM by iteration 5 and
// gammaInt 8.8e-03 by 60 (tight solves, OpenFOAM's sweep order), where with both upwind in both codes the fields are
// 1.6e-08 apart through iteration 30. deviceKOmegaSSTLMCorrect transports the two with one scheme -- upwind, limitedLinear 1, or
// linearUpwind on a Gauss linear gradient, cellLimited or not, each field's own -- so anything else is refused by name.
// CONTROL BRAE_CONTROL_LM_SCALARS_UPWIND=1: both upwind, `bounded` from div(phi,U), as before.
static void transitionScalarScheme(
    const std::string& caseDir,
    DeviceSimpleControls& ctl)
{
    if (std::getenv("BRAE_CONTROL_LM_SCALARS_UPWIND") != nullptr)
    {
        std::printf("CONTROL BRAE_CONTROL_LM_SCALARS_UPWIND INJECTED: ReThetat and gammaInt are transported upwind; "
                    "this run's numbers are deliberately wrong\n");
        return;
    }
    const FieldDivScheme re = parseFieldDivScheme(caseDir, "ReThetat");
    const FieldDivScheme ga = parseFieldDivScheme(caseDir, "gammaInt");
    std::string why;
    if (re.bounded != ga.bounded || re.limited != ga.limited || re.linearUpwind != ga.linearUpwind
        || (re.limited && re.coeff != ga.coeff))
    {
        why = "the two name different schemes, and this driver transports them with one";
    }
    else if (re.limited && re.coeff != 1.0)
    {
        why = "this driver's limitedLinear on them is `limitedLinear 1`";
    }
    else if (re.linearUpwind)
    {
        // each one's linearUpwind takes the gradient it names (linearUpwind.C:70-82), cellLimited where that entry says
        const auto grads = fvSchemesStatements(caseDir, "gradSchemes");
        const std::pair<std::string, scalar*> lu[2] = {{re.luGradName, &ctl.gradReThetatLULimitK},
                                                       {ga.luGradName, &ctl.gradGammaIntLULimitK}};
        for (const auto& [name, limitK] : lu)
        {
            FieldGradScheme fg;
            fg.raw = resolveGradSchemeEntry(grads, name);
            classifyGradScheme(fg);
            *limitK = transitionGradUnlimited() ? 0.0 : fg.cellLimitK;
            if (why.empty() && !transitionGradUnlimited() && (fg.raw.empty() || !deviceDriverGaussUncomputed(fg.raw, false).empty()))
            {
                why = "their linearUpwind's gradient `" + name + "` resolves to `" + fg.raw + "`, and this driver "
                      "takes it as Gauss linear, cellLimited <k> or not";
            }
        }
    }
    if (!why.empty())
    {
        throw std::runtime_error("brae: simpleFoam: kOmegaSSTLM: fvSchemes div(phi,ReThetat) and div(phi,gammaInt): "
                                 + why + ". This driver transports ReThetat and gammaInt with one scheme, upwind, "
                                 "limitedLinear 1 or linearUpwind on a Gauss linear gradient; name one of them, the "
                                 "same, on both.");
    }
    ctl.lmSchemeRead = true;
    ctl.boundedLM = re.bounded;
    ctl.limitedLM = re.limited;
    ctl.luLM = re.linearUpwind;
}

// kOmegaSSTLM's grad(ReThetat) and grad(gammaInt) where the two equations take them (transitionFieldGradRefused); every
// driver that runs the model calls it once its schemes are read
static void transitionFieldGrads(
    const std::string& caseDir,
    DeviceSimpleControls& ctl,
    const char* app)
{
    const std::string why = transitionFieldGradRefused(caseDir, ctl.lmSchemeRead && ctl.limitedLM, ctl);
    if (!why.empty())
    {
        throw std::runtime_error(std::string("brae: ") + app + ": kOmegaSSTLM: fvSchemes gradSchemes: " + why + ". This "
                                 "driver takes them as Gauss linear, optionally cellLimited <k> (minmod), and computes "
                                 "nothing else; refused rather than run another gradient under the case's name.");
    }
}

static void printUsage()
{
    std::printf(
"brae %s, a GPU-native, OpenFOAM-compatible CFD solver. Reads a standard OpenFOAM case and writes standard time\n"
"directories; the whole solve runs on the GPU.\n\n"
"Solvers (picked from the case's controlDict `application`, so `brae` is the only command you type):%s\n"
"Any other application stops at start-up rather than run the case with the wrong solver.\n\n"
"Usage:\n"
"  brae [-case <dir>] | brae <dir>  solve an OpenFOAM case (default: the current directory)\n"
"  brae run -case <dir>             the same, spelled as a command\n"
"  brae check -case <dir> [--setup] read the case's dictionaries, fields and mesh the way a run does and report what\n"
"                                   brae would run, approximate or refuse, without solving. --setup also sets the case\n"
"                                   up on the GPU (mesh, fields, boundary conditions, device arrays) and stops there.\n"
"                                   exit 0 supported, 1 supported with notices, 2 refused, 3 not a case\n"
"  brae solvers                     the solvers this build has, on one GPU and on several\n"
"  brae capabilities [--json]       what this build accepts in a case (solvers, turbulence models, boundary\n"
"                                   conditions, schemes, linear solvers, mesh, time, known limitations), read from the\n"
"                                   tables the code checks cases against\n"
"  brae --version                   version, commit, CUDA, GPU architectures, the multi-GPU layer if installed\n"
"  mpirun -np N brae -case <dir> -parallel\n"
"                                   several GPUs: handed to the multi-GPU layer (brae-mgpu) when it is installed next\n"
"                                   to brae; refused otherwise\n"
"  brae -partition [-case <dir>]    build + cache the mesh and AMG hierarchy, then exit (no solve)\n"
"  brae -cases <d1> <d2> ...        run several cases at once, one per GPU (mesh/parameter study)\n"
"  brae benchmark [sample]          run the standard workload, writes brae-benchmark.json\n"
"  brae benchmark --list            the samples published at github.com/simd-ai/brae-bench\n"
"  brae node register|status|unregister\n"
"                                   join this machine to the Brae network (needs brae-agent)\n"
"  brae --help                      show this message\n\n"
"Command words and case directories: benchmark, node and job are reserved words; run, check, solvers and capabilities\n"
"are commands unless a case directory of that name is here, which then runs as a case, as it always has (brae says so).\n"
"A case directory called 'node' or 'benchmark' is addressed as `brae -case node`; any case as `brae -case <dir>`.\n\n"
"A case is a standard OpenFOAM directory (0/ constant/ system/, ASCII or binary mesh). No decomposePar\n"
"needed on one GPU. With -cases, extra cases queue as GPUs free up.\n\n"
"Environment:\n"
"  BRAE_GPUS=N        override the detected GPU count (for -cases)\n"
"  BRAE_JOBS=N        how many cases to run at once with -cases (default: number of GPUs)\n"
"  BRAE_PCG_DEVICE=0  disable the device-resident PCG (on by default)\n"
"  BRAE_AMG_FP32=0    use the FP64 AMG preconditioner instead of FP32 (on by default)\n\n"
"Docs and benchmarks: https://github.com/simd-ai/brae\n",
        // the list is the registry's own (solver_dispatch.cuh): written out here it named two of four solvers
        braeVersionString(), braeSolverList().c_str());
}

int main(int argc, char** argv)
{
    try
    {
        // `brae --version`, and the commands -- solvers, capabilities, check, run -- wherever a case directory of the same name does
        // not claim the word first (cli::isCommand). `run` and `check --setup` on a case this binary solves carry on below with the
        // command word dropped, so they run exactly the code `brae -case <dir>` runs.
        if (argc > 1 && (std::string(argv[1]) == "--version" || std::string(argv[1]) == "-version")) return cli::version();
        static std::vector<std::string> keptArgs;
        static std::vector<char*> keptArgv;
        if (cli::isCommand(argc, argv))
        {
            const std::string word = argv[1];
            if (word == "solvers") return cli::solversCommand();
            if (word == "capabilities") return cli::capabilitiesCommand(argc, argv);
            if (word == "check")
            {
                const int code = cli::checkCommand(argc, argv);
                if (code != -1) return code;
                keptArgs = {argv[0], "-case", cli::caseOf(argc, argv, 2)};
            }
            else
            {
                keptArgs.assign(argv, argv + argc);
                keptArgs.erase(keptArgs.begin() + 1);
            }
            for (std::string& a : keptArgs) keptArgv.push_back(a.data());
            keptArgv.push_back(nullptr);
            argc = static_cast<int>(keptArgs.size());
            argv = keptArgv.data();
        }
        // Subcommands. ONLY these three leading words are reserved -- everything else is a case directory, so
        // `brae myCase` is untouched. A case actually named `node`, `benchmark` or `job` is reached with -case.
        if (argc > 1 && argv[1][0] != '-')
        {
            const std::string word = argv[1];
            if (word == "benchmark")
            {
                std::vector<std::string> rest(argv + 2, argv + argc);
                std::error_code ec;
                const std::filesystem::path self = std::filesystem::read_symlink("/proc/self/exe", ec);
                return bench::runBenchmark(rest, ec ? std::string("brae") : self.string());
            }
            if (word == "node")
            {
                // The node service is a separate, CUDA-free binary; `brae` is only the front door to it.
                std::vector<std::string> args(argv + 1, argv + argc);
                execSibling("brae-agent", args, "node subcommand -> brae-agent", "`brae node` (the node service)");
            }
            if (word == "job")
            {
                // `brae job run`, not `brae run`. A bare `run` was tried and tests/brae_subcommands.sh
                // refused it, correctly: a case directory called `run` is commonplace, and the rule here is
                // that only reserved words are subcommands and everything else is a case. Stealing `run`
                // would have made `brae run` mean different things in different directories.
                std::vector<std::string> args(argv + 1, argv + argc);
                execSibling("brae-agent", args, "job subcommand -> brae-agent", "`brae job` (submitting work)");
            }
        }
        for (int i = 1; i < argc; ++i)
        {
            const std::string h = argv[i];
            if (h == "--help" || h == "-h")
            {
                printUsage();
                return 0;
            }
        }
        // -cases c1 c2 ... : run several cases at once, one per GPU (mesh/parameter study). The parent
        // orchestrates (forks one child `brae -case cX` per GPU, no CUDA here); a plain -case is unaffected.
        for (int i = 1; i < argc; ++i)
            if (std::string(argv[i]) == "-cases")
            {
                std::vector<std::string> sweep;
                for (int j = i + 1; j < argc && argv[j][0] != '-'; ++j)
                    sweep.push_back(argv[j]);
                if (!sweep.empty()) return braesweep::runSweepCases(sweep);
            }
        // -parallel (the OpenFOAM convention): the distributed DEVICE path, one rank per GPU.
        //   mpirun -np N brae -case <dir> -parallel
        // Gated on the flag rather than on Pstream::nProcs() so a plain `brae -case ...` never initialises
        // MPI -- which also keeps the -cases fork orchestrator above clear of it.
        // -parallel (multi-GPU) is OUT OF SCOPE; the distributed solver lives in legacy/ and is not built.
        // REFUSE rather than fall through to the single-GPU path: under `mpirun -np N` that would run N
        // redundant identical solves, each writing over the others' time directories.
        for (int i = 1; i < argc; ++i)
            if (std::string(argv[i]) == "-parallel" && !cli::mgpuSibling().empty())
            {
                // the multi-GPU layer, when installed next to brae: exec'd directly (not through execSibling, whose
                // one-hand-over guard would stop brae-mgpu choosing its own solver), each MPI rank alike
                const std::string mgpu = cli::mgpuSibling();
                std::fprintf(stderr, "brae: -parallel -> %s (the multi-GPU layer)\n", mgpu.c_str());
                std::vector<char*> av(argv, argv + argc);
                av[0] = const_cast<char*>(mgpu.c_str());
                av.push_back(nullptr);
                execv(mgpu.c_str(), av.data());
                throw std::runtime_error("cannot start " + mgpu);
            }
        for (int i = 1; i < argc; ++i)
            if (std::string(argv[i]) == "-parallel")
                throw std::runtime_error(
                    "brae: -parallel (multi-GPU) needs the multi-GPU layer, brae-mgpu, installed next to brae, and this "
                    "install has none. Run brae single-GPU without -parallel (and without mpirun).");
        std::string caseDir = ".";
        bool partition = false;                              // -partition: build mesh + AMG caches, then exit (no solve)
        for (int i = 1; i < argc; ++i)
        {
            const std::string a = argv[i];
            if (a == "-case" && i + 1 < argc)
                caseDir = argv[++i];
            else if (a == "-partition")
                partition = true;
            else if (a[0] != '-')
                caseDir = a;
        }
        setCaseEnvironment(caseDir);   // FOAM_CASE, before any dictionary is read (argList.C:891-893)
        // The case names its solver (controlDict `application`), so `brae` is the only command a user types: this
        // executable keeps the steady cases and hands the others to the brae solver that owns them, before any dict
        // read or CUDA init. -partition is solver-agnostic prep (mesh + AMG cache) and always runs here.
        // Registry + rules: solvers/common/solver_dispatch.cuh.
        if (!partition) dispatchSolver(caseDir, argc, argv);
        if (!partition)
        {
            refuseSimpleFoamMeshMotion(caseDir);
        }
        // -partition skips the dispatch, which names the solver: the caches are the case's solver's, read as it reads
        // its files. CONTROL BRAE_CONTROL_PARTITION_EXECUTABLE_UNSET=1: left unnamed, as before
        else if (std::getenv("BRAE_CONTROL_PARTITION_EXECUTABLE_UNSET"))
        {
            std::printf("CONTROL BRAE_CONTROL_PARTITION_EXECUTABLE_UNSET INJECTED: -partition reads the case without the "
                        "solver's name; this run's numbers are deliberately wrong\n");
            std::fflush(stdout);
        }
        else
        {
            setExecutableFromControlDict(caseDir + "/system/controlDict");
            setExecutableEnvironment(readDict(caseDir + "/system/controlDict").wordHeadOr("application", ""));
        }

        // The REBUILT simpleFoam (UEqn.cu + pEqn.cu + simpleFoam.cu), selected with BRAE_SIMPLEFOAM_V2=1.
        // It covers a strict subset of what the code below runs, so it is opt-in -- but once selected it
        // either runs the case or REFUSES with the reason. It must never quietly fall through to the old
        // solver: a user who asked for the new path and silently got the old one cannot tell from the
        // output which algorithm produced their answer, and that is the failure mode this rebuild exists
        // to remove. Hence no try/catch here.
        if (!partition && gpu::simpleFoamV2Selected())
        {
            gpu::runSimpleFoamV2(caseDir);
            return 0;
        }

        // -partition is cf's analogue of OF decomposePar: do the one-time prep (parse mesh + build AMG hierarchy) and
        // persist it to constant/polyMesh/.brae_mesh|amgcache, so the actual run reloads it warm. Forces the cache write.
        if (partition) setenv("BRAE_MESH_CACHE", "1", 1);

        // controls from the case dictionaries
        const FoamDict controlDict = readDict(caseDir + "/system/controlDict");
        setIOPrecision(controlDict.intOr("writePrecision", 6));   // OF TimeIO.C:375-383

        const FoamDict fvSolution  = readDict(caseDir + "/system/fvSolution");
        const FoamDict transport   = readDict(caseDir + "/constant/transportProperties");
        const FoamDict turbProps   = readDict(caseDir + "/constant/turbulenceProperties");

        // Report every dictionary entry read off disk and then ignored, on EVERY exit including a
        // refusal. Declared AFTER the dicts so it is destroyed FIRST -- it holds pointers to them.
        // Until now this ran only in gpuRhoSimpleFoam, so the incompressible solvers had no unread-entry
        // reporting at all: an input this driver parsed and never applied was invisible.
        DictAuditScope audit;
        audit.add(controlDict, "system/controlDict");
        audit.add(fvSolution,  "system/fvSolution");
        audit.add(transport,   "constant/transportProperties");
        audit.add(turbProps,   "constant/turbulenceProperties");
        audit.addFvSchemes(caseDir);   // reported at scope exit, once every consumer has run

        // Account for controlDict.functions at STARTUP, not after the run: a case that refuses on an
        // unsupported model must still be told which of its functionObjects brae will not honour.


        // startFrom is resolved by Time, as OF does in Time::setControls() (Time.C:149-188). This
        // driver carried its own copy of that scan; measured identical to the shared one on an
        // adversarial directory (numeric dir without U, non-integer time, 0.orig) before removing it.
        Time time(caseDir, controlDict, {}, {}, {}, false);   // startFrom resolves here; functionObjects are read below, once
        std::string startStr = time.startName();
        // OF `restore0Dir` convention (NOT a solver fallback): tutorials needing a mesh-prep step (snappyHexMesh /
        // setFields / changeDictionary, e.g. motorBike) ship the flow fields in <startTime>.orig, because
        // snappyHexMesh writes mesh-level fields (cellLevel/pointLevel/...) INTO <startTime>. OpenFOAM's Allrun copies
        // 0.orig -> 0 before solving; cf does exactly the same SETUP step here (only when <startTime> has no U), so the
        // solver then reads <startTime> identically to OF, behaviour unchanged vs OF, no read-from-.orig special case.
        {
            namespace fs = std::filesystem;
            std::error_code ec;
            const std::string d0 = caseDir + "/" + startStr, dOrig = d0 + ".orig";
            const bool haveU = fs::exists(d0 + "/U") || fs::exists(d0 + "/U.gz");
            if (!haveU && (fs::exists(dOrig + "/U") || fs::exists(dOrig + "/U.gz")))
            {
                std::fprintf(stderr, "brae: %s/U not found -> restoring %s/* into %s (OpenFOAM restore0Dir convention)\n",
                             d0.c_str(), dOrig.c_str(), d0.c_str());
                fs::create_directories(d0, ec);
                for (const auto& e : fs::directory_iterator(dOrig, ec))
                    fs::copy(e.path(), d0 + "/" + e.path().filename().string(),
                             fs::copy_options::overwrite_existing | fs::copy_options::recursive, ec);
            }
        }
        const std::string fieldDir = caseDir + "/" + startStr;   // solver reads <startTime> exactly as in OpenFOAM
        // runTime.timeIndex() at the start: the start's uniform/time index (Time.C:302-307), 0 without that file, as
        // OpenFOAM keeps setTime(startTime_, 0)'s; Time takes it for writeControl timeStep's switch (writeIndex) and the
        // functionObjects' index
        const long startIndex = readUniformTimeIndex(fieldDir).value_or(0);
        time.setStartIndex(startIndex);

        // Time owns the functionObject lifecycle, as OF's Foam::Time does: the loop below never mentions
        // functionObjects, which is what stops a solver from being able to forget them. Placed here --
        // after the start directory resolves, but still BEFORE mesh, geometry and solver -- so the report
        // reaches a case that refuses later, while the objects resolve those dependencies from the
        // registry on first execute(). forces and forceCoeffs run every step, as OpenFOAM's (forces_fo.cuh).
        ObjectRegistry timeRegistry;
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
        time.readFunctionObjects(controlDict, foTypes);
        // a scalar to OpenFOAM's Time (TimeIO.C:346), not a label: `endTime 2e1;` is 20 and `endTime 20.7;` runs 21
        // steps of 1 (Time::run, Time.C:785). CONTROL BRAE_CONTROL_STEADY_END_PREFIX=1: the iterations counted from its
        // integer prefix, as before (2 and 20)
        const bool endPrefix = std::getenv("BRAE_CONTROL_STEADY_END_PREFIX") != nullptr;
        if (endPrefix)
        {
            std::printf("CONTROL BRAE_CONTROL_STEADY_END_PREFIX INJECTED: endTime read through its integer prefix; this "
                        "run's numbers are deliberately wrong\n");
        }
        controlDict.refuseBlockValue("endTime");
        const auto* endEntry  = controlDict.find("endTime");
        const scalar endTime  = !endEntry || endEntry->empty() ? scalar(1000)
                              : endPrefix ? scalar(std::stoi(endEntry->back())) : controlDict.scalarOr("endTime", 1000);
        const int   precision = controlDict.intOr("writePrecision", 16);

        DeviceSimpleControls ctl;
        ctl.caseDir = caseDir;
        // The AMG hierarchy cache is WRITTEN by default, as interFoam's is (device_inter_pressure_step.cu): the
        // hierarchy is a function of the mesh alone and the file is keyed on it (amgHierarchySignature), so the
        // next run on this case reads it instead of agglomerating again. BRAE_AMG_CACHE=0 neither reads nor
        // writes one (device_simple_foam.cu); BRAE_MESH_CACHE=1, or -partition above, still asks for it too.
        {
            const char* amgCache = std::getenv("BRAE_AMG_CACHE");
            const bool amgCacheOff = amgCache && std::atoi(amgCache) == 0;
            ctl.writeCache = std::getenv("BRAE_MESH_CACHE") != nullptr || !amgCacheOff;
        }
        // OpenFOAM requires both entries: viscosityModel::New reads transportModel with dict.get (viscosityModelNew.C:43)
        // and Newtonian reads nu MUST_READ (Newtonian.C:56, dimensionedType.C:102-107). brae defaulted them to Newtonian
        // and 1e-5, which ran a case without a viscosity at a viscosity it never named.
        if (!transport.found("transportModel"))
        {
            throw std::runtime_error(
                "constant/transportProperties has no transportModel entry -- OpenFOAM requires one and stops "
                "(viscosityModelNew.C:43, dict.get<word>(\"transportModel\")); brae will not assume Newtonian.");
        }
        // brae is Newtonian-only; a non-Newtonian transportModel has no top-level nu, so it would silently run with
        // the default constant nu (the wrong viscosity for a shear-thinning/thickening fluid). Fail loud instead.
        {
            const std::string tModel = transport.wordOr("transportModel", "Newtonian");
            if (tModel != "Newtonian")
                throw std::runtime_error("constant/transportProperties transportModel '" + tModel + "' is not"
                    " supported -- brae is Newtonian-only and would silently use a constant nu. Only 'Newtonian' is supported.");
        }
        if (!transport.found("nu"))
        {
            throw std::runtime_error(
                "constant/transportProperties has no nu entry -- OpenFOAM's Newtonian model requires it and "
                "stops (Newtonian.C:56 reads it MUST_READ, dimensionedType.C:102-107); brae will not assume a viscosity.");
        }
        ctl.nu = transport.scalarOr("nu", 1e-5);
        // read schemes: div(phi,U) "bounded" -> -Sp(div(phi),.); "linearUpwind" -> deferred gradient correction;
        // laplacian/snGrad "corrected" -> non-orthogonal correction (nonOrthDeltaCoeffs implicit + corrVec.grad explicit).
        parseFvSchemesControls(caseDir, ctl);
        const std::string simType = turbProps.wordOr("simulationType", "laminar");
        ctl.turbulent = (simType == "RAS");
        if (simType != "RAS" && simType != "laminar")
            throw std::runtime_error("brae: unsupported simulationType '" + simType + "' (RAS or laminar)");
        // INCOMPRESSIBLE: gnPowerLaw is consumed only by rhoSimpleStep and by the `compressible_`
        // branch of the boundary muEff (device_simple_foam.cu:3540, :1319), neither of which this arm
        // reaches -- so it read the model, printed its coefficients and ran Stokes. Maxwell it does run
        // (:841 correctMaxwell, :1150, :1340-1352, none of them compressibility-guarded).
        readTurbulenceModel(turbProps, ctl, {"simpleFoam (legacy)", false, true});
        if (ctl.lm)
        {
            transitionScalarScheme(caseDir, ctl);
            transitionFieldGrads(caseDir, ctl, "simpleFoam");
        }

        // linearUpwind on k, epsilon and omega is HONOURED as the case names it, as it is on nuTilda, on pimpleFoam and
        // on rhoSimpleFoam (the user's decision of 2026-12-21). It ran as upwind here, under a WARNING, as a guard against
        // a cold-start NaN on pitzDaily kOmegaSST "where OpenFOAM converges". Localised against OpenFOAM's own
        // iterations -- the stock pitzDaily from cold, linearUpwind on both scalars, tight solves in OpenFOAM's sweep
        // order (tests/simple_scalar_linearupwind_vs_openfoam.py):
        //   - brae follows OpenFOAM to 1e-11 per iteration on kEpsilon, RNGkEpsilon, realizableKE and kOmegaSST, and
        //     INTO OpenFOAM's own blow-up where it has one: kEpsilon at iteration 17 (`bounding epsilon, min:
        //     -4.47693865e+21` in both), RNGkEpsilon at 152 (`bounding k, min: -9.0554e+08` in both).
        //   - kOmegaSST does not converge in OpenFOAM either: its residuals stall at ~1e-3 with omega bounded most
        //     iterations, and OpenFOAM against itself with p's tolerance 1e-14 for 1e-13 parts at the same iteration
        //     (~175) and at the same rate as brae and OpenFOAM do.
        //   - the NaN the guard was written against was Foam::bound's average counting a 2-D mesh's empty faces
        //     (fixed in boundField, kEpsilon.cu): with that defect back (BRAE_CONTROL_BOUND_EMPTY=1) the stock case
        //     stops at iteration 400 where OpenFOAM converges at 357; without it brae converges at 362.
        //   - the default path's colour sweeps take another trajectory, and on kOmegaSST it can reach a state OpenFOAM's
        //     own iteration diverges from: pitzDaily refined to 1.76M cells, from cold, the tutorial's solves, stops at
        //     iteration 4 (omega to 3.37e+21), and OpenFOAM's next iteration from brae's iteration-3 state goes to
        //     3.36e+21; OpenFOAM's own trajectory does not pass there. The divergence detector stops such a run.
        // CONTROL BRAE_CONTROL_SIMPLE_SCALAR_LU_AS_UPWIND=1: the two-equation models run upwind under the case's
        // linearUpwind, as the release did (nuTilda keeps its scheme, as it did).
        if (!ctl.sa && std::getenv("BRAE_CONTROL_SIMPLE_SCALAR_LU_AS_UPWIND") != nullptr)
        {
            ctl.luK = false;
            ctl.luEps = false;
        }

        readRelaxationFactors(fvSolution, ctl, false);   // shared: solvers/common/linear_solver_setup.cuh

        // fvSolution -> ctl, through the SHARED reader in solvers/common/linear_solver_setup.cuh.
        // This used to be an inline copy here; the compressible driver was ported from it and silently
        // dropped fifteen of these controls. One reader means a new driver gets the whole set or none.
        const std::string second = ctl.sst ? "omega" : "epsilon";
        // THE COLOUR RULE is asked for unless BRAE_SIMPLE_CASE_SOLVER=1 (the exact gates set it); the solver
        // decides per field whether it applies and prints the line that is true, so the reader leaves
        // nuTilda's smoother line to it.
        ctl.colourWhereGaussSeidel = std::getenv("BRAE_SIMPLE_CASE_SOLVER") == nullptr;
        SolverRunsAs runsAs;
        runsAs.turbulenceSmootherNoticedByCaller = ctl.colourWhereGaussSeidel;
        readLinearSolverControls(fvSolution, second, ctl, "SIMPLE", "", runsAs);

        const FoamDict* simple = fvSolution.subDict("SIMPLE");
        // SIMPLE/momentumPredictor, read by solutionControl with default true (solutionControl.C:48-49, a Switch).
        // simpleFoam's UEqn.H:13-24 assembles and relaxes UEqn either way, rAU and HbyA come from it, and solves it
        // only `if (simple.momentumPredictor())`; the device step skips just the solve (solveMomentumPredictor). This
        // driver never read the entry, so `momentumPredictor no` printed `[unread]` and the predictor ran anyway: on
        // the bc_rows simpleFoam fixture 9.439e-02 (p) from OpenFOAM's `no` after 20 iterations, exactly OpenFOAM's `yes`;
        // honoured, 1.564e-12 (Arrhenius 6724237, tests/simple_momentum_predictor_vs_openfoam.py). rhoSimpleFoam's
        // UEqn.H:19 solves unconditionally, so its drivers do not take this.
        // CONTROL BRAE_CONTROL_SIMPLE_MOMENTUM_PREDICTOR_ALWAYS=1: the predictor solved whatever the case says, as before.
        ctl.momentumPredictor = simple ? simple->switchOr("momentumPredictor", true) : true;
        if (std::getenv("BRAE_CONTROL_SIMPLE_MOMENTUM_PREDICTOR_ALWAYS") != nullptr)
        {
            ctl.momentumPredictor = true;
        }
        if (!ctl.momentumPredictor)
        {
            std::printf("  SIMPLE momentumPredictor off: UEqn is assembled and relaxed (rAU, HbyA) but not solved\n");
        }
        const FoamDict* resCtl = simple ? simple->subDict("residualControl") : nullptr;
        const bool hasRC = (resCtl != nullptr);
        // each name a wordRe DETECT, quoted or not (solutionControl.C:69, wordReI.H:286-290), a field's target the
        // first entry in the file whose name matches it (applyToField, solutionControl.C:142-157). CONTROL
        // BRAE_CONTROL_SIMPLE_RESIDUAL_LOOKUP=1: each target looked up as a dictionary key, as before
        static const bool rcLookup = std::getenv("BRAE_CONTROL_SIMPLE_RESIDUAL_LOOKUP") != nullptr;
        if (rcLookup)
        {
            std::printf("CONTROL BRAE_CONTROL_SIMPLE_RESIDUAL_LOOKUP INJECTED: residualControl targets looked up as "
                        "dictionary keys; this run's numbers are deliberately wrong\n");
        }
        std::vector<std::pair<std::string, scalar>> rcList;
        if (resCtl && !rcLookup)
        {
            for (const auto& leaf : resCtl->leaves)
            {
                if (leaf.second.empty()) continue;
                resCtl->queried.insert(leaf.first);
                rcList.emplace_back(leaf.first, resCtl->scalarOr(leaf.first, -1));   // get<scalar> (solutionControl.C:73)
            }
        }
        const auto rcTarget = [&](const std::string& f) -> scalar
        {
            if (!resCtl) return -1;
            if (rcLookup) return resCtl->scalarOr(f, -1);
            const label i = cpu::applyToField(rcList, f);
            return i < 0 ? scalar(-1) : rcList[static_cast<std::size_t>(i)].second;
        };
        const scalar rcP = rcTarget("p"), rcU = rcTarget("U");
        // ...and the transported turbulence fields' targets, read HERE rather than at the convergence test.
        // The test reads a field's target only once p and U have passed, so a run that never got there --
        // the boxy5 UAV's 1000 iterations, targets 1e-6 -- ended with `SIMPLE/residualControl/nuTilda` in
        // the unread notice although the test does gate on it. Same lookup, same values, read once.
        std::map<std::string, scalar> rcTurb;
        if (resCtl && ctl.turbulent && !ctl.les)
        {
            std::vector<std::string> names;
            if (ctl.sa)       names = {"nuTilda"};
            else if (ctl.sst) names = {"k", "omega"};
            else              names = {"k", "epsilon"};
            if (ctl.lm)
            {
                names.push_back("ReThetat");
                names.push_back("gammaInt");
            }
            for (const std::string& f : names) rcTurb[f] = rcTarget(f);
        }
        // consistent / nNonOrthogonalCorrectors / bodyForce are read by readLinearSolverControls above.

        // The model readTurbulenceModel selected, by its own name: this line read `(kEpsilon)` for every
        // turbulent case that was not kOmegaSST, Spalart-Allmaras included.
        const std::string modelTag = ctl.turbulent ? " (" + ctl.modelName + ")" : std::string();
        std::printf("brae (device-resident) | case=%s | %s%s | nu=%.3g\n",
                    caseDir.c_str(),
                    simType.c_str(),
                    modelTag.c_str(),
                    ctl.nu);
        std::printf("  relax U=%.2g p=%.2g | tol p=%.1g U=%.1g | endTime=%g | residualControl=%s\n",
                    ctl.relaxU, ctl.relaxP, ctl.tolP, ctl.tolU, endTime, hasRC ? "on" : "off");
        std::printf("  schemes: bounded(U=%d,k=%d,eps=%d) linearUpwind(U)=%d nonOrth(corrected)=%d nonOrthLimit=%.3g consistent(SIMPLEC)=%d limitedLinear(k=%d,eps=%d) linearUpwind(k=%d,eps=%d)\n",
                    ctl.bounded, ctl.boundedK, ctl.boundedEps, ctl.linearUpwind, ctl.nonOrth, ctl.nonOrthLimit, ctl.consistent, ctl.limitedK, ctl.limitedEps, ctl.luK, ctl.luEps);
        std::printf("  grad(U) cellLimited k=%.3g (0=unlimited)\n", ctl.gradULimitK);
        // What the turbulence closures take for grad(k|nuTilda) and grad(epsilon|omega), each its own entry, and for
        // the gradients the two linearUpwind entries name. A gate reads this line to see the entries were read.
        if (ctl.turbulent)
            std::printf("  turbulence gradients cellLimited (0=unlimited): grad(%s)=%.3g grad(%s)=%.3g "
                        "linearUpwind(k|nuTilda)=%.3g linearUpwind(epsilon|omega)=%.3g\n",
                        ctl.sa ? "nuTilda" : "k", ctl.gradKLimitK, ctl.sst ? "omega" : "epsilon", ctl.gradEpsLimitK,
                        ctl.gradKLULimitK, ctl.gradEpsLULimitK);
        std::printf("  linear solver (GaussSeidel from fvSolution; else BiCGStab): U=%d k|nuTilda=%d eps|omega=%d\n", ctl.gsU, ctl.gsK, ctl.gsEps);

        // mesh + start fields (single GPU: read directly, no decomposition)
        const bool timeStartup = std::getenv("BRAE_TIME_STARTUP") != nullptr;
        auto _tsClk = std::chrono::high_resolution_clock::now();
        auto _tsLap = [&](const char* what)
        {
            if (timeStartup)
            {
                auto n = std::chrono::high_resolution_clock::now();
                std::fprintf(stderr, "[startup] %-22s %6.2f s\n", what, std::chrono::duration<double>(n-_tsClk).count());
                _tsClk = n;
            }
        };
        // BRAE_RENUMBER: taken here, on the mesh refuseSimpleFoamMeshMotion left static
        caseRenumberingTaken() = true;
        PrimitiveMesh m;
        m.read(caseDir + "/constant/polyMesh");
        // ...put into BRAE_RENUMBER's cell order before anything is built from it (case_renumbering.cuh)
        applyCaseRenumbering(m, caseDir + "/constant/polyMesh", "simpleFoam");
        // a mappedWall is a wall (PrimitiveMesh::runMappedWallsAsWalls)
        m.runMappedWallsAsWalls();
        _tsLap("mesh read");
        FvGeometry g;
        // cyclicACMI splits the coincident interface faces' areas before cell volumes are computed;
        // on a mesh without one this is exactly g.build + buildPatches.
        std::vector<FvPatch> fvpBuilt;
        // ...once: a scale that changes with time is refused (refuseACMITimeVaryingScale)
        refuseACMITimeVaryingScale(m, "simpleFoam");
        {
            std::vector<AMIInterface> amisInit;
            buildGeometryPatchesAndAMI(m, g, fvpBuilt, amisInit, 0, laminarStokesCase(&turbProps));
        }
        _tsLap("geometry build");
        const std::vector<FvPatch> fvp = std::move(fvpBuilt);
        timeRegistry.store("mesh", &m);
        timeRegistry.store("geometry", &g);
        timeRegistry.store("patches", &fvp);
        const label nC = m.nCells();

        // This driver maintains the coded pair per step (setupCodedBCs below), fanPressure (collectFanPressure below), the
        // fan's jump (DeviceSimpleSolver::computeFanJump) and fixedMean on U, but NOT fixedMean on p -- collectFixedMean is
        // wired in gpuPimpleFoam only -- so it would freeze at the file `value`. Refuse it here, where the type still exists.
        // exprFixedValue / exprMixed: this driver evaluates them at every update (setupExprBCs below), so the factory
        // builds them
        patchExpressionsEvaluated() = true;
        // a timeVaryingMappedFixedValue U patch with more than one boundaryData time: DeviceSimpleSolver interpolates it at
        // the iteration's time at every update of U (updateTimeVaryingMappedU), so the reader reads the table on U
        timeVaryingMappedTableFields() = {"U"};
        // ...and a freestream U patch whose freestreamBC is one with a time table: DeviceSimpleSolver re-evaluates it into the
        // refValue at the same updates (updateTimeVaryingMappedU)
        freestreamBCTableFields() = {"U"};
        // ...and the volScalarFields OpenFOAM's simpleFoam registers, for flowRateInletVelocity's and
        // flowRateOutletVelocity's `rho <name>` (flowRateDensity): MEASURED with local OpenFOAM v2412 on the
        // row fixture (kOmegaSST), at every update of U's patches (a codedFixedValue printing
        // db().sortedNames("volScalarField"))
        registeredScalarFields() = {"(1|A(U))", "k", "nu", "nut", "omega", "p"};
        FieldData<vector> UFd = readField<vector>(fieldDir + "/U");
        // U's flag stops OpenFOAM only where U is solved, `if (simple.momentumPredictor())` (UEqn.H:19-21)
        refuseUseImplicit(UFd, "U", "gpuSimpleFoam", nullptr,
                          ctl.momentumPredictor ? nullptr
                                                : "with momentumPredictor off simpleFoam solves no matrix of U "
                                                  "(UEqn.H:19-21)");
        // fixedMean on U: DeviceSimpleSolver::updateFixedMeanU at U's updateCoeffs
        // the mapped family on U: DeviceSimpleSolver re-samples it at every updateCoeffs OpenFOAM runs (updateMappedInlets,
        // updateOutletMappedU), as on pimpleFoam's path. CONTROL BRAE_CONTROL_MAPPED_UNMAINTAINED=1: refused, as before
        const bool mappedMaintained = std::getenv("BRAE_CONTROL_MAPPED_UNMAINTAINED") == nullptr;
        // the synthetic-turbulence inlets on U: DeviceSimpleSolver draws them once an iteration at the momentum assembly
        // (updateDfmInlets), by the iteration's clock the loop below hands it (setSteadyInletClock)
        refuseFrozenPerStepBC(UFd, "U", "gpuSimpleFoam", /*codedMaintained=*/true, /*fluxVelocityMaintained=*/true,
                              /*fanMaintained=*/false, /*fixedMeanMaintained=*/true, /*mappedMaintained=*/mappedMaintained,
                              /*advectiveMaintained=*/false, /*turbulentInletMaintained=*/true);
        // surfaceNormalFixedValue's `ramp` (simpleCar's airIntake): this driver applies it at every update of U
        // (DeviceSimpleSolver::updateNormalRamps, on the time the loop below hands the solver each iteration), so the
        // reader's refusal is lifted here, on that type only, and the patch starts at ramp(startTime) as OpenFOAM's
        // constructor does.
        const scalar startTimeValue = static_cast<scalar>(std::strtod(startStr.c_str(), nullptr));
        for (auto& b : UFd.boundary)
        {
            if (b.type == "surfaceNormalFixedValue" && b.hasRamp && b.unsupportedFunction1 == "ramp")
            {
                b.unsupportedFunction1.clear();
            }
        }
        // fixedMeanOutletInlet's refValue on U is DeviceSimpleSolver's to update (updateFixedMeanU), and so are
        // fixedShearStress's value (updateFixedShearStressU), fluxCorrectedVelocity's evaluate (updateFluxCorrectedU),
        // rotatingPressureInletOutletVelocity's directionMixed value from its refValue (deviceUpdatePressureInletOutletVelocity),
        // pressurePIDControlInletVelocity's controller (updatePIDControlU) and the opening baffles' open fraction and areas
        // (updateActiveBaffles), so the factory is told this driver builds them
        GeometricField<vector> U = [&]()
        {
            GenericUpdateScope carried(carriesFixedMeanOutletInlet | carriesFixedShearStress | carriesFluxCorrectedVelocity
                                       | carriesRotatingPiov | carriesPressurePIDControl | carriesSwirlFanVelocity
                                       | carriesActiveBaffle);
            return buildField<vector>(UFd, fvp, nC);
        }();
        std::vector<DeviceSimpleSolver::NormalRamp> normalRamps;
        {
            label start = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;   // DeviceBoundary order skips these
                }
                for (const auto& b : UFd.boundary)
                {
                    if (b.name != fvp[pi].name || b.type != "surfaceNormalFixedValue" || !b.hasRamp)
                    {
                        continue;
                    }
                    auto* sn = dynamic_cast<SurfaceNormalFixedValuePatchField*>(U.boundary[pi].get());
                    if (!sn)
                    {
                        throw std::runtime_error("brae: patch " + fvp[pi].name + " was read as a ramped "
                                                 "surfaceNormalFixedValue but not built as one.");
                    }
                    DeviceSimpleSolver::NormalRamp e;
                    e.start = start;
                    e.count = fvp[pi].size;
                    e.f = b.rampFunction1;
                    e.base = sn->formUnramped();
                    sn->setRampFactor(e.f.value(startTimeValue));
                    normalRamps.push_back(std::move(e));
                    break;
                }
                start += fvp[pi].size;
            }
        }
        U.evaluateBoundary();
        // a timeVaryingMappedFixedValue, uniformNormalFixedValue or rotatingWallVelocity patch with a `value` holds it until
        // U's first update (DeviceSimpleSolver::applyMappedStart); the start-up flux reads it, as OpenFOAM's createPhi does
        startMappedFromValue<vector>(U.boundary);
        FieldData<scalar> pFd = readField<scalar>(fieldDir + "/p");
        // a `table` uniformValue under uniformFixedValue on p, set at every pressure assembly (DeviceSimpleSolver::PTable)
        std::vector<DeviceSimpleSolver::PTable> pTables =
            DeviceSimpleSolver::takePTables(pFd, fvp, static_cast<scalar>(std::strtod(startStr.c_str(), nullptr)));
        // fan and fanPressure are kept here: the pressure corrector updates a fan's jump (computeFanJump) and fanPressure's
        // p0 (setFanPressure, below) where OpenFOAM's updateCoeffs runs
        refuseFrozenPerStepBC(pFd, "p", "gpuSimpleFoam", true, /*fluxVelocityMaintained=*/false, /*fanMaintained=*/true);
        refuseFrozenExpressionBC(pFd, "p", "gpuSimpleFoam");
        refuseUseImplicit(pFd, "p", "gpuSimpleFoam");
        // rotatingTotalPressure's rotation, syringePressure's and plenumPressure's state on p are carried by
        // DeviceSimpleSolver (updateTotalPressure, updatePressureFamilyState), so the factory is told this driver builds them
        GeometricField<scalar> p = [&]()
        {
            // ...and p is kinematic, where totalPressure never reads psi (carriesKinematicPressure)
            PressureFamilyScope carried(carriesRotatingTotalPressure | carriesSyringePressure | carriesPlenumPressure
                                        | carriesJumpCyclic | carriesKinematicPressure,
                                        startTimeValue);
            return buildField<scalar>(pFd, fvp, nC);
        }();
        p.evaluateBoundary();
        startMappedFromValue<scalar>(p.boundary);   // ...and p's, until the first pressure assembly
        // pressure needs a reference iff NO p patch fixes the value (singular all-Neumann system, e.g. closed
        // lid-driven cavity / fixedFluxPressure-walled domains). Then adjustPhi + pEqn.setReference (OF needReference).
        ctl.needRef = true;
        // a fixedValue-p OR a freestreamPressure (outletInlet, cat 4: fixedValue at outflow) references the pressure.
        for (const auto& bf : p.boundary)
            if (bf->fixesValue() || bf->bcCategory() == 4)
            {
                ctl.needRef = false;
                break;
            }
        if (ctl.needRef)
        {
            ctl.pRefCell  = simple ? (label)simple->intOr("pRefCell", 0) : 0;
            ctl.pRefValue = simple ? simple->scalarOr("pRefValue", 0.0) : 0.0;
            std::printf("  pressure needs reference (no fixedValue-p): pRefCell=%d pRefValue=%.4g\n",
                        (int)ctl.pRefCell, ctl.pRefValue);
            // BRAE_RENUMBER: the case's cell as the run numbers it. CONTROL BRAE_CONTROL_RENUMBER_PREF_UNMAPPED=1: the file's label
            // taken as the run's, for tests/renumber_restart.sh
            if (std::getenv("BRAE_CONTROL_RENUMBER_PREF_UNMAPPED") == nullptr)
            {
                ctl.pRefCell = cellLabelToRunOrder(ctl.pRefCell);
            }
        }
        // OF createPhi.H:45 builds phi with IOobject::READ_IF_PRESENT, so a restart RESUMES the stored
        // flux instead of rebuilding it. A converged SIMPLE phi is NOT fvc::flux(U): it carries the
        // Rhie-Chow pressure correction, so rebuilding discards that and restarts from a different
        // state than OF would. Measured on validation/channel, restart-at-30 vs continuous-to-60:
        // U 7.85e-06 / p 2.08e-05 relative, against a restart-to-restart reproducibility floor of
        // 9.5e-12 -- six orders above noise, so not round-off.
        //
        // Identical to the defect already fixed for the compressible driver; this driver simply never
        // received it, which is what carrying three copies of the same behaviour costs.
        bool phiWasRead = false;
        // ...and whether every coupled pair's face flux came with it: a coupled fvsPatchField's `value` is MUST_READ
        // (coupledFvsPatchField.H:89), and the strict read refuses a pair without one, where the plain read leaves it
        // zero. A brae write made before this driver wrote the cyclic flux (cyclicAMI only) is such a file; it is read
        // as before, and its restart keeps the pair's flux rebuilt from U (below). One read in the usual case.
        bool phiPairsValued = false;
        SurfaceScalarField phi = [&]()
        {
            const std::string phiPath = fieldDir + "/phi";
            if (std::filesystem::exists(phiPath) || std::filesystem::exists(phiPath + ".gz"))
            {
                try
                {
                    SurfaceScalarField strict = readSurfaceField(phiPath, fvp, m.nInternalFaces(), true);
                    phiWasRead = true;
                    phiPairsValued = true;
                    return strict;
                }
                catch (const std::runtime_error&)
                {
                    // a pair with no value, or any other defect, which the plain read below reports again
                }
            }
            return readPhiIfPresent(fieldDir, fvp, m.nInternalFaces(), fvc::flux(U, m, g, fvp), &phiWasRead);
        }();

        const std::string secondName = ctl.sst ? "omega" : "epsilon";   // the 2nd turbulence scalar
        // a gradient this driver takes that resolves to leastSquares: fitted where DeviceSimpleSolver fits it, on a mesh
        // with no coupled interface, and refused by name everywhere else (refuseDeviceDriverLeastSquares)
        {
            bool coupled = false;
            for (const auto& pi : m.patches())
            {
                coupled = coupled || coupledPatchType(pi.type);
            }
            refuseDeviceDriverLeastSquares(caseDir, deviceDriverLeastSquares(ctl, false, coupled), "simpleFoam");
        }
        // kLowReWallFunction, the atmospheric epsilon/omega wall functions and nutTabulatedWallFunction: DeviceSimpleSolver
        // sets them (updateKLowReWall, DeviceWallData::wfAtmZ0, deviceBoundaryNutTabulated), so the factory builds them here;
        // it carries nutkRoughWallFunction's history too (applyNutkRoughWall), so selectNutWall takes that one
        TurbulenceFields tf;
        {
            WallFunctionScope wallFunctions(carriesKLowRe | carriesAtmEpsilonOmega | carriesNutTabulated | carriesNutkRough
                                            | carriesWallBlending);
            tf = readTurbulenceFields(fieldDir, fvp, nC, ctl, secondName, U,
                                      "gpuSimpleFoam", true, /*copiedKMaintained=*/true);
        }
        startMappedFromValue<scalar>(tf.k.boundary);     // ...and the turbulence fields', until their own equations
        startMappedFromValue<scalar>(tf.eps.boundary);

        // MRF as MRFZone reads and classifies it (MRFZone.C:48-193, :543-596), after createPhi.H (createFields.H:29, :45).
        // CONTROL BRAE_CONTROL_MRF_LEGACY_FACES=1: mrf_zone.cuh's classification and mrfCorrectBoundaryVelocity instead
        static const bool mrfLegacyFaces = std::getenv("BRAE_CONTROL_MRF_LEGACY_FACES") != nullptr;
        MRFConfig mrfCfg;
        MRFZone mrfZone;
        std::vector<cpu::MRF::Zone> mrfZones;
        if (mrfLegacyFaces)
        {
            std::printf("CONTROL BRAE_CONTROL_MRF_LEGACY_FACES INJECTED: mrf_zone.cuh's MRF face classification\n");
            mrfCfg = readMRFProperties(caseDir + "/constant");
        }
        else
        {
            // the set-up `brae check` runs too, so the two refuse alike
            mrfZones = cpu::MRF::setUpSimpleFoamZones(caseDir, m, fvp, UFd.boundary);
            for (const cpu::MRF::Zone& z : mrfZones)
            {
                std::printf("  MRF: cellZone %s, Omega (%.4g %.4g %.4g), origin (%.4g %.4g %.4g), %zu cells, %zu internal "
                            "faces\n", z.cellZone.c_str(), z.Omega.x, z.Omega.y, z.Omega.z, z.origin.x, z.origin.y,
                            z.origin.z, z.cells.size(), z.internalFaces.size());
            }
        }
        if (mrfCfg.active)
        {
            const auto zones = readCellZones(caseDir + "/constant/polyMesh");
            const auto it = zones.find(mrfCfg.cellZone);
            std::vector<label> zoneCells = (it != zones.end()) ? it->second : std::vector<label>{};
            if (zoneCells.empty())
            {
                // A named zone that isn't in cellZones is almost always a typo (or a binary/unparsed zone): the
                // old silent whole-mesh fallback then turned the ENTIRE domain into a rotating frame. Refuse that,
                // and report the zones that ARE present -- EXCEPT for the explicit 'all' convention (deliberate
                // whole-domain rotation, e.g. rotatingCylinders), which we honour but announce loudly.
                if (mrfCfg.cellZone == "all")
                {
                    std::printf("  MRF: cellZone 'all' -> rotating the WHOLE mesh (%d cells)\n", nC);
                    zoneCells.resize(nC);
                    for (label c = 0; c < nC; ++c) zoneCells[c] = c;
                }
                else
                {
                    std::string avail;
                    for (const auto& z : zones) avail += (avail.empty() ? "" : ", ") + z.first;
                    throw std::runtime_error(
                        std::string("MRF cellZone '") + mrfCfg.cellZone
                        + "' not found or empty in constant/polyMesh/cellZones (available: "
                        + (avail.empty() ? std::string("<none>") : avail)
                        + "). Refusing to silently rotate the ENTIRE domain -- fix the 'cellZone' name in"
                          " constant/MRFProperties (use 'all' for deliberate whole-mesh rotation).");
                }
            }
            mrfZone = buildMRFZone(m, zoneCells, mrfCfg.axis, mrfCfg.omega, mrfCfg.origin);
            mrfCorrectBoundaryVelocity(U, mrfZone, g, fvp, mrfCfg.nonRotatingPatches);   // in-zone walls -> Omega x r
            phi = fvc::flux(U, m, g, fvp);                                               // re-flux (absolute; setMRF makes it relative)
            std::printf("  MRF: cellZone=%s omega=%.4g axis=(%.2g %.2g %.2g) origin=(%.2g %.2g %.2g) nonRotating=%zu zoneCells=%zu\n",
                        mrfCfg.cellZone.c_str(), mrfCfg.omega, mrfCfg.axis.x, mrfCfg.axis.y, mrfCfg.axis.z,
                        mrfCfg.origin.x, mrfCfg.origin.y, mrfCfg.origin.z, mrfCfg.nonRotatingPatches.size(), zoneCells.size());
        }

        // device-resident SIMPLE loop
        _tsLap("fields + patches");
        tellSimpleSolverCase(false, false, fieldDir, ctl, secondName);
        DeviceSimpleSolver solver(m, g, fvp, U, p, phi, ctl,
                                  ctl.turbulent ? &tf.k : nullptr, (ctl.turbulent && !ctl.sa) ? &tf.eps : nullptr, ctl.turbulent ? &tf.nut : nullptr,
                                  ctl.lm ? &tf.ReThetat : nullptr, ctl.lm ? &tf.gammaInt : nullptr,
                                  phiWasRead);
        // swirlFanVelocity's first calcFanJump reads p's pair as constructed: a jump cyclic's `value` from the file
        solver.setSwirlStartPressure(DeviceSimpleSolver::jumpPatchStartValues(pFd, fvp));
        // p's faces that p.relax() leaves at its blend until the next solve, and a fixedFluxPressure's `value` until the first
        solver.setHeldPressureFaces(pFd, fvp);
        // ...and a restart's cyclic interface flux, as gpuPimpleFoam puts it back: the constructor rebuilds the pair's flux
        // from U (right for a fresh start), where OpenFOAM's createPhi reads the written one (READ_IF_PRESENT), the
        // conservative flux the previous run ended with. MEASURED on the bc rows' cyclic baffle, simpleFoam restarted at
        // step 10 against OpenFOAM restarted: rebuilt from U, 5.7e-07 (fixedJump), 1.1e-03 (fan), 5.6e-01
        // (porousBafflePressure, whose jump reads that flux); restored from a write that left the pair's flux out (read
        // as zeros), 2.4e-02, 6.8e-01, 5.0e+00; restored from the written flux, 9.2e-12, 5.1e-12, 9.9e-11.
        // CONTROL BRAE_CONTROL_STEADY_CYCLIC_PHI_REBUILT=1: rebuilt from U, and not written, as before
        static const bool cyclicPhiRebuilt = std::getenv("BRAE_CONTROL_STEADY_CYCLIC_PHI_REBUILT") != nullptr;
        if (phiWasRead && phiPairsValued && !cyclicPhiRebuilt)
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
        // uniformTotalPressure p0(t). OF samples p0_->value(t) at construction with the CURRENT
        // time and again in every updateCoeffs (uniformTotalPressureFvPatchScalarField.C:73,149),
        // so the tables are handed over before the first step and re-evaluated per step inside the
        // solver. Without this the parsed table sat unused and p0 stayed frozen at its seed --
        // measured on pimpleFoam/RAS/TJunction as inlet p FALLING 9.32 -> 8.62 where the table asks
        // for 13.09 -> 15.11, i.e. a case that runs and silently ignores the prescribed ramp.
        // The solver's constructor ran validateTurbulence(), which is OpenFOAM's model-constructor
        // bound(k_, kMin_) / bound(<second>_, <second>Min_). Drain it HERE: OpenFOAM emits that line
        // before its first "Time =" line, while the loop's drain below pairs each report with the
        // field's own "Solving for" line -- a construction-time report has none, so it sat in the store
        // and printed under iteration 1's k solve, one iteration late.
        for (const auto& b : boundingReports())
            printBounding(b.field.c_str(), b.minValue, b.maxValue, b.average);
        clearBoundingReports();
        solver.setTimeVaryingP0(DeviceSimpleSolver::collectTimeVaryingP0(pFd, fvp));
        solver.setPTables(std::move(pTables));
        solver.setNormalRamps(std::move(normalRamps));
        // fanPressure: the curve and direction, read here where the case directory is known, as gpuPimpleFoam reads them;
        // updateTotalPressure shifts p0 by the curve at the patch's flow rate at every pressure assembly
        // (fanPressureFvPatchScalarField.C:148-221). Refused by the frozen guard on this driver before
        {
            std::vector<DeviceSimpleSolver::FanPressure> fans = collectFanPressure(caseDir, fieldDir, fvp);
            if (!fans.empty())
            {
                std::printf("  fanPressure: %zu patch(es), fan curve with %zu points\n", fans.size(),
                            fans.front().curve.size());
            }
            solver.setFanPressure(std::move(fans));
        }
        solver.setTime(static_cast<scalar>(std::strtod(startStr.c_str(), nullptr)));   // seed p0 at the START time, as OF's constructor does
        timeRegistry.store("solver", &solver);   // from here the functionObjects can resolve
        _tsLap("solver ctor (incl AMG)");
        if (partition)   // caches written by the mesh read + the AMG build above; done, like decomposePar finishing.
        {
            std::printf("brae -partition: mesh + AMG hierarchy cached to %s/constant/polyMesh/ (.brae_meshcache + .brae_amgcache).\n"
                        "  Run the solve normally; it will reload them warm.\n", caseDir.c_str());
            return 0;
        }
        if (mrfCfg.active) solver.setMRF(mrfZone, m, g, mrfCfg.nonRotatingPatches);
        if (!mrfZones.empty()) solver.setMRFZones(mrfZones, m, g);

        // codedFixedValue / codedMixed on U / p / turbulence scalars -> NVRTC device kernel per coded patch (compiled
        // once; applied each SIMPLE iteration in the momentum predictor). The snippet's time is the iteration's (the loop
        // below advances it, setTime). Fully device-resident.
        setupCodedBCs(solver, fieldDir, fvp, ctl, secondName, "gpuSimpleFoam");
        setupExprBCs(solver, fieldDir, fvp, ctl, secondName, "gpuSimpleFoam");

        // fvOptions (system/fvOptions or constant/fvOptions), if present (else an empty no-op list)
        // Read cellZones only when an fvOptions file exists (avoids touching cellZones on cases that have none,
        // and a binary cellZones, which readCellZones does not parse).
        std::map<std::string, std::vector<label>> fvoZones;
        {
            std::ifstream a(caseDir + "/system/fvOptions"), b(caseDir + "/constant/fvOptions");
            if (a.good() || b.good()) fvoZones = readCellZones(caseDir + "/constant/polyMesh");
        }
        FvOptionsData fvo = readFvOptions(caseDir, fvoZones, g.V(), nC, g.C());
        // the fvOptions forms this driver is not gated on against OpenFOAM, and the time windows it does not switch
        for (const std::string& w : fvOptionsNotGated(fvo, "simpleFoam", true, startTimeValue,
                                                      controlDict.scalarOr("endTime", 1000)))
            fvo.unsupported.push_back(w);
        // the windows' state the solver's sources hold, '1' per window on (fvOptionsWindowOff); empty until the loop
        std::string fvoWindowState;
        // meanVelocityForce's gradient from the start's uniform/<name>Properties, as its constructor reads it whatever the
        // solver (meanVelocityForce.C:104-117), and written at every write time below. simpleFoam read none and wrote none:
        // pimpleFoam/LES/periodicHill/steadyState, which hands its gradient to the transient, wrote nothing to hand over, and
        // a restart started from 0 (tests/simple_mvf_gradient_vs_openfoam.sh). CONTROL BRAE_CONTROL_MVF_GRADIENT_UNREAD=1:
        // neither read nor written, as before
        static const bool mvfGradientUnread = std::getenv("BRAE_CONTROL_MVF_GRADIENT_UNREAD") != nullptr;
        if (!mvfGradientUnread)
        {
            readMeanVelocityForceGradient(fieldDir, fvo);
        }
        else
        {
            std::printf("  *** CONTROL MODE: meanVelocityForce's gradient neither read nor written. This run is deliberately "
                        "wrong. ***\n");
        }
        if (!fvo.unsupported.empty())   // fail loud rather than run a valid-looking case with a silently-dropped source
        {
            std::string msg = "fvOptions contains source(s) brae cannot apply (they would be SILENTLY dropped -> wrong physics):";
            for (const auto& u : fvo.unsupported) msg += "\n  - " + u;
            msg += "\nRemove/disable them, or use a supported form. Supported: vectorSemiImplicitSource,"
                   " explicitPorositySource[DarcyForchheimer], meanVelocityForce, limitVelocity,"
                   " actuationDiskSource[Froude], rotorDisk, velocityDampingConstraint; selectionMode all|cellZone.";
            throw std::runtime_error(msg);
        }
        // OF re-evaluates the turbulent-inlet BCs every updateCoeffs; give the solver the per-face masks
        // so it refreshes them each iteration instead of freezing the set-up value.
        //
        // THIS IS NOT AN fvOptions CONCERN, and sitting inside the `if (!fvo.empty())` below meant a case
        // with no fvOptions never got it -- the intensity-based k inlet and the mixing-length
        // epsilon/omega inlet stayed at whatever the file's `value` entry said for the whole run. The
        // OpenFOAM tutorials write `value $internalField` there, so on pipeCyclic that was k = 1 against
        // the 0.0038-0.0067 the 5% intensity implies: a 200x inlet that fed the entrance region and
        // decayed only by the pipe exit (wall-cell k 31x OpenFOAM's at x<1.3, 1.02x at x>8.7).
        solver.setTurbulentInlets(tf.turbInletMasks.tiMask, tf.turbInletMasks.tiIntensity,
                                  tf.turbInletMasks.mlMask, tf.turbInletMasks.mlLength,
                                  tf.turbInletMasks.mlCmu);
        if (!fvo.empty())
        {
            solver.setFvOptions(fvo);
            if (fvo.rotor.active)   // build the BEM rotor geometry from the mesh (cell centres + face areas) and hand it over
                solver.setRotorDisk(buildDeviceRotorDisk(fvo.rotor, g.C(), g.Sf(), m.owner(), m.neighbour(), m.nInternalFaces()));
            std::printf("  fvOptions: %d source(s)%s%s%s%s%s%s%s%s\n", fvo.count, fvo.hasMomentum ? " momentum" : "",
                        fvo.porActive ? " DarcyForchheimer-porosity" : "", fvo.mvfActive ? " meanVelocityForce" : "",
                        fvo.limUActive ? " limitVelocity" : "", fvo.adActive ? " actuationDiskSource" : "",
                        fvo.rotor.active ? " rotorDiskSource" : "", fvo.vdcActive ? " velocityDampingConstraint" : "",
                        (!fvo.scaSu.empty() || !fvo.scaSp.empty()) ? " scalar(WARN: turbulence-field sources read but not yet applied per-model)" : "");
        }
        else
        {
            std::printf("  No finite volume options present\n");   // OF createFvOptions.H message
        }
        // OF simpleControl::criteriaSatisfied: an unlisted field is not a criterion, and a run only
        // converges if at least one criterion was ACTUALLY checked (see solvers/common/residual_control.cuh).
        int rcChecked = 0;
        TurbBlowup turbBlowup;   // sum|turb| tripwire; see solvers/common/turb_blowup.cuh
        HealthAdmissible healthSecond;   // solvers/common/solution_health.cuh
        const char* const healthLog = std::getenv("BRAE_HEALTH_LOG");
        // TEST CONTROL: <field>:<kind>:<iteration>, DeviceSimpleFoam::corruptForTest
        std::string corruptField;
        std::string corruptKind;
        long corruptIter = -1;
        if (const char* e = std::getenv("BRAE_TEST_CORRUPT"))
        {
            const std::string t(e);
            const std::size_t a = t.find(':');
            const std::size_t b = t.rfind(':');
            if (a == std::string::npos || b == a)
            {
                throw std::runtime_error("BRAE_TEST_CORRUPT wants <field>:<kind>:<iteration>");
            }
            corruptField = t.substr(0, a);
            corruptKind = t.substr(a + 1, b - a - 1);
            corruptIter = std::atol(t.c_str() + b + 1);
        }
        auto ok = [&](scalar res, scalar ctlv) { if (ctlv < 0) return true; ++rcChecked; return res < ctlv; };
        // OF controlDict write cadence: writeControl / writeInterval / purgeWrite (ported from Foam::Time)
        const std::string writeControl = controlDict.wordOr("writeControl", "timeStep");
        const scalar writeInterval = controlDict.scalarOr("writeInterval", 1e30);   // OF default GREAT -> only the final state
        const int    purgeWrite    = std::max(0, controlDict.intOr("purgeWrite", 0));
        const scalar deltaT        = controlDict.scalarOr("deltaT", 1.0);
        // ddtSchemes on this steady solver. simpleFoam's UEqn has no ddt, but OpenFOAM's turbulence models construct
        // fvm::ddt of every field they transport whatever the solver, so `default Euler` is a real term in those equations
        // (DeviceSimpleSolver::setSteadyTurbulenceDdt), with controlDict's deltaT -- which OpenFOAM requires (TimeIO.C:274).
        // Any other scheme, or a per-field entry, is refused by name rather than run as a different equation.
        {
            const std::string fvs = caseDir + "/system/fvSchemes";
            const std::string ddtWord = readDdtSchemeWord(fvs);
            std::string block;
            try
            {
                const std::string b = fvSchemesBlock(readFvSchemesMerged(fvs), "ddtSchemes");
                if (!b.empty())
                {
                    block = b.substr(1);
                }
            }
            catch (...)
            {
            }
            if (block.find("ddt(") != std::string::npos)
            {
                throw std::runtime_error("brae: fvSchemes ddtSchemes names a per-field entry on the steady solver simpleFoam; only "
                                         "its `default` is read here (steadyState, or Euler for the turbulence equations). "
                                         "Refusing rather than give that field another scheme.");
            }
            if (ddtWord == "Euler")
            {
                if (!controlDict.found("deltaT"))
                {
                    throw std::runtime_error("brae: fvSchemes ddtSchemes default Euler on simpleFoam needs controlDict's deltaT: "
                                             "it is the turbulence equations' time step, and OpenFOAM requires the entry.");
                }
                if (ctl.maxwell)
                {
                    throw std::runtime_error("brae: fvSchemes ddtSchemes default Euler with the laminar Maxwell model on "
                                             "simpleFoam: OpenFOAM's stress equation takes fvm::ddt(sigma), which this steady "
                                             "step does not carry. Refusing rather than run it steady.");
                }
                // OpenFOAM's scalarTransport solves fvm::ddt(s) + fvm::div(phi, s) - fvm::laplacian(D, s) under the same
                // default (scalarTransport.C:341); the steady step's solvePassiveScalar drops the ddt.
                if (!scalarTransports.empty())
                {
                    throw std::runtime_error("brae: fvSchemes ddtSchemes default Euler with a scalarTransport function "
                                             "object on simpleFoam: OpenFOAM's tracer equation takes fvm::ddt(s) under it, "
                                             "which this steady step does not carry for the tracer. Refusing rather than "
                                             "solve the tracer steady.");
                }
                solver.setSteadyTurbulenceDdt(DdtScheme::Euler, deltaT);
            }
            else if (!ddtWord.empty() && ddtWord != "steadyState")
            {
                throw std::runtime_error("brae: fvSchemes ddtSchemes default '" + ddtWord + "' on the steady solver simpleFoam: "
                                         "OpenFOAM's turbulence equations take it (fvm::ddt), and this steady step carries "
                                         "steadyState and Euler only. Refusing rather than run them as another equation.");
            }
        }
        // The RESOLVED start, not controlDict's startTime: `startFrom latestTime` can make them differ,
        // and every time value below is measured from the start. Taking the dict's value made a run
        // restarted from 10 name its output 1, 2, 3... -- overwriting the case's own early history.
        const scalar startTimeVal  = static_cast<scalar>(std::strtod(startStr.c_str(), nullptr));
        // Write cadence comes from Time, which owns the WriteControl -- as OF does in
        // Time::operator++ / TimeIO.C:277. This driver carried its own isWriteTime lambda; it was
        // measured identical to the shared one over 8 controlDict cases x 40 steps (including
        // runTime float accumulation and a non-zero-startTime restart) before being removed.
        const std::string wsrc = fieldDir + "/";
        // the write's time value and runTime.timeIndex(), which uniform/time records (set by each call below)
        double writeValue = 0;
        long writeIndexAbs = 0;
        auto writeTimeDirBody = [&](const std::string& tname, bool finalWrite)   // reconstruct + write one time directory
        {
            const std::string outDir = caseDir + "/" + tname;
            std::filesystem::create_directories(outDir);
            // uniform/time first, as Time::writeTimeDict does before the objects (TimeIO.C:508-539): its index is what a
            // restart from this write -- brae's or OpenFOAM's -- resumes runTime.timeIndex() from (Time.C:302-307). This
            // driver wrote none. deltaT0 is deltaT: a steady run's step never changes
            writeUniformTime(caseDir, tname, writeValue, writeIndexAbs, static_cast<double>(deltaT),
                             static_cast<double>(deltaT), controlDict.intOr("writePrecision", 6));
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
            // The written fields keep the source field's `#include "include/..."` directives (resolved relative to the
            // time dir). Copy the startTime include/ dir alongside so OpenFOAM readers (paraFoam, postProcess, foamToVTK)
            // resolve them, otherwise the field points at a nonexistent <time>/include/ and fails to load.
            {
                std::error_code ec2;
                if (std::filesystem::exists(fieldDir + "/include"))
                    std::filesystem::copy(fieldDir + "/include", outDir + "/include",
                        std::filesystem::copy_options::recursive | std::filesystem::copy_options::overwrite_existing, ec2);
            }
            // phi, so a brae->brae restart RESUMES the corrected flux. OF's createPhi.H pairs
            // READ_IF_PRESENT with AUTO_WRITE; reading it without writing it leaves every restart
            // falling back to fvc::flux(U), which is the very field the read exists to avoid.
            // INCOMPRESSIBLE dimensions: volumetric flux [0 3 -1 0 0 0 0], not the compressible
            // driver's mass flux [1 0 -1 0 0 0 0].
            // ...and that includes the cyclicAMI patches' face fluxes, which phi's cyclicAMI patch writes and which live
            // on the interface, not in phiBoundary. Without them a restart, brae's or OpenFOAM's, began from a flux
            // rebuilt from U on those faces (the constructor restores them when the file carries them). CONTROL
            // BRAE_CONTROL_SIMPLE_AMI_PHI_UNWRITTEN=1: phi written without them, as before.
            static const bool amiPhiUnwritten = std::getenv("BRAE_CONTROL_SIMPLE_AMI_PHI_UNWRITTEN") != nullptr;
            // ...and the cyclic pairs' face fluxes, which phi's cyclic patch writes as its `value` (OpenFOAM's restart reads
            // it, MUST_READ) and which a brae restart now restores (above): written with the AMI's, unless the AMI control
            // is set. CONTROL BRAE_CONTROL_STEADY_CYCLIC_PHI_REBUILT=1: the cyclic pairs' left out, as before
            static const bool cyclicPhiUnwritten = std::getenv("BRAE_CONTROL_STEADY_CYCLIC_PHI_REBUILT") != nullptr;
            std::map<std::string, std::vector<scalar>> ifPhi;
            for (auto& b : solver.interfacePatchFlux())
            {
                if (b.first < 0 || b.first >= static_cast<label>(fvp.size()))
                {
                    continue;
                }
                const bool ami = fvp[b.first].type == "cyclicAMI";
                if ((ami && !amiPhiUnwritten) || (!ami && !cyclicPhiUnwritten))
                {
                    ifPhi[fvp[b.first].name] = std::move(b.second);
                }
            }
            writeSurfaceField(outDir + "/phi", solver.phiInternal(), solver.phiBoundary(), fvp,
                              17, "[0 3 -1 0 0 0 0]", ifPhi);
            // A cyclicAMI patch's `value`, as cyclicAMIFvPatchField::write writes it: the patch evaluated on the field's
            // final cells (DeviceSimpleSolver::amiPatchValues). p is field-relaxed here, and that is the same value:
            // GeometricField::relax is operator==(prevIter() + alpha*(*this - prevIter())), and every field operator ends
            // in correctLocalBoundaryConditions (GeometricFieldFunctionsM.C), which with localConsistency on, v2412's
            // default (etc/controlDict), re-evaluates a coupled patch from the result's cells (coupledFvPatchField.H,
            // evaluateLocal). CONTROL BRAE_CONTROL_AMI_TEMPLATE_VALUES=1: the template written, as before.
            using AmiF = DeviceSimpleSolver::AmiValueField;
            const auto amiU = solver.amiPatchValuesU(fvp);
            const auto amiP = solver.amiPatchValues(AmiF::p, fvp);
            const auto amiK = solver.amiPatchValues(AmiF::k, fvp);
            const auto amiE = solver.amiPatchValues(AmiF::eps, fvp);
            const auto amiN = solver.amiPatchValues(AmiF::nut, fvp);
            const std::map<std::string, std::vector<scalar>>* amiKp = amiK.empty() ? nullptr : &amiK;
            const std::map<std::string, std::vector<scalar>>* amiEp = amiE.empty() ? nullptr : &amiE;
            const std::map<std::string, std::vector<scalar>>* amiNp = amiN.empty() ? nullptr : &amiN;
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
            writeVolField(wsrc + "U", outDir + "/U", solver.U(), fvp, precision, solver.UBoundary(), nullptr,
                          codedU.empty() ? nullptr : &codedU, nullptr, swirlU.empty() ? nullptr : &swirlU,
                          amiU.empty() ? nullptr : &amiU);
            // ...and a fixedFluxPressure patch its `gradient`, the one constrainPressure last set, before its value, as
            // fixedGradientFvPatchField::write orders them and as the transient driver writes it (#126). Without it a
            // restart, OpenFOAM's or brae's, begins from the face cells' value and a zero gradient: the dictionary
            // constructor takes the file's gradient only beside its value (fixedFluxPressureFvPatchScalarField.C).
            // CONTROL BRAE_CONTROL_STEADY_FFP_NO_GRADIENT=1: no gradient written, as before
            static const bool ffpNoGradient = std::getenv("BRAE_CONTROL_STEADY_FFP_NO_GRADIENT") != nullptr;
            std::map<std::string, std::string> pExtra;
            if (!ffpNoGradient)
            {
                for (const auto& fg : solver.fixedFluxPressureGradients(fvp))
                {
                    const std::vector<scalar>& gr = fg.second;
                    bool uniform = !gr.empty();
                    for (const scalar v : gr)
                    {
                        uniform = uniform && v == gr.front();
                    }
                    std::ostringstream os;
                    os << std::setprecision(precision);
                    os << "        gradient        ";
                    writeFieldValue(os, uniform, uniform ? gr.front() : scalar(0), gr);
                    pExtra[fg.first] = os.str();
                }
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
            // ...and a jump cyclic's patches (fan, fixedJump, uniformJump, porousBafflePressure) their own jump and evaluated
            // value, as pimpleFoam's writes them (writeFanPatchEntry, writeJumpCyclicPatchEntry)
            const auto fanP = solver.fanPatchValues(fvp);
            writeVolField(wsrc + "p", outDir + "/p", solver.p(), fvp, precision, solver.pBoundary(), nullptr,
                          pExtra.empty() ? nullptr : &pExtra, nullptr, fanP.empty() ? nullptr : &fanP,
                          amiP.empty() ? nullptr : &amiP);
            if (ctl.sa)   // one-equation: the k slot holds nuTilda
            {
                writeVolField(wsrc + "nuTilda", outDir + "/nuTilda", solver.k(),   fvp, precision, solver.nuTildaBoundary(),
                              nullptr, codedK.empty() ? nullptr : &codedK, nullptr, nullptr, amiKp);
                writeVolField(wsrc + "nut",     outDir + "/nut",     solver.nut(), fvp, precision, solver.nutBoundary(),
                              nullptr, nullptr, nullptr, nullptr, amiNp);
            }
            else if (ctl.turbulent)
            {
                writeVolField(wsrc + "k", outDir + "/k", solver.k(), fvp, precision, solver.kBoundary(),
                              nullptr, codedK.empty() ? nullptr : &codedK, nullptr, nullptr, amiKp);
                writeVolField(wsrc + secondName, outDir + "/" + secondName, solver.eps(), fvp, precision, solver.epsBoundary(),
                              nullptr, codedE.empty() ? nullptr : &codedE, nullptr, nullptr, amiEp);
                writeVolField(wsrc + "nut", outDir + "/nut", solver.nut(), fvp, precision, solver.nutBoundary(),
                              nullptr, nullptr, nullptr, nullptr, amiNp);
                if (ctl.lm)   // kOmegaSSTLM transition fields
                {
                    writeVolField(wsrc + "ReThetat", outDir + "/ReThetat", solver.ReThetat(), fvp, precision);
                    writeVolField(wsrc + "gammaInt", outDir + "/gammaInt", solver.gammaInt(), fvp, precision);
                }
            }
            if (solver.mvfActive() && !mvfGradientUnread)
            {
                writeMeanVelocityForceGradient(outDir, tname, fvo.mvfName, solver.mvfGradP(), precision);
            }
            std::printf("written %s/{U,p%s}\n", outDir.c_str(),
                        ctl.turbulent ? (ctl.sa ? ",nuTilda,nut" : ctl.sst ? ",k,omega,nut" : ",k,epsilon,nut") : "");
            // purgeWrite, from Time's WriteControl. This driver's copy was measured identical over 6
            // FIFO cases (disabled / keep-1 / keep-2 / never-exceeds / repeated tname / non-integer
            // names), and all three copies purged at the SAME point -- immediately after the write --
            // so consolidating changes no filesystem side effect.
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

        // endTime is ABSOLUTE, not a run length. OF's Time::run() tests `value() < endTime - 0.5*deltaT`,
        // so a case restarted at 10 with endTime 20 runs TEN more steps and finishes at 20. Looping
        // `iter <= endTime` from 1 ran TWENTY and finished at 30 -- silently changing the iteration
        // count, the write times, and any comparison of a restarted run against a continuous one. Only
        // correct when startTime is 0, which is why every fresh-start case hid it.
        // OF Time::run tests `value() < endTime - 0.5*deltaT` and operator++ ACCUMULATES the value
        // (Time.C:785, :1067). std::lround on the quotient disagrees at ratio n + 0.5 -- measured, real
        // OpenFOAM runs 2 steps at startTime 0 / endTime 1 / deltaT 0.4 where lround gives 3.
        const long nSteps = openFoamNSteps(static_cast<double>(startTimeVal),
                                           static_cast<double>(endTime),
                                           static_cast<double>(deltaT));
        if (nSteps < 1)
            throw std::runtime_error(
                "controlDict endTime (" + [&] { char b[40]; std::snprintf(b, sizeof b, "%g", double(endTime)); return std::string(b); }() + ") is not beyond the start time ("
                + startStr + "): there is nothing to run. endTime is an ABSOLUTE time, not a number of "
                "iterations -- on a restart set it past the time you are restarting from.");
        int iter = 0;
        bool converged = false;
        const auto _runStart = std::chrono::high_resolution_clock::now();          // for OpenFOAM-style ExecutionTime
        double _cumCont = 0.0;                                                     // cumulative continuity error (OF continuityErrs.H)
        time.setSteps(static_cast<int>(nSteps));
        // BRAE_POOL_STATS=1: the device pool after start-up, after the first iterations and every 25th -- its
        // footprint, the bytes in use and their peak, and which phase asked the driver for what
        detail::devicePool().report("start-up");
        // the host heap's free pages back to the kernel at the loop's start, and after its first step
        hostTrim();
        // BRAE_MEMORY_PROBE: the memory the run holds at fixed iterations (solvers/common/memory_probe.cuh)
        MemoryProbe memProbe;
        memProbe.startUp();
        // `brae check --setup`: everything above is the run's own setup; stop before its first iteration
        if (cli::checkSetupDone("simpleFoam")) return 0;
        // nut's patch values as turbulence->validate() leaves them (simpleFoam.C:92, before the loop): correctNut on the
        // fields as read, U's patch values the file's (GeometricField.C:500-535 evaluates nothing on reading). The first
        // momentum assembly reads them (divDevReff's nuEff) and step() holds them until its turbulence correction, as
        // pimpleFoam's driver has (gpuPimpleFoam.cu, validateNutBoundary). Made at that first assembly instead, a
        // `calculated` nut patch took fvc::grad(U) with U's first update already applied: on the bc_rows channel's
        // flowRateInletVelocity inlet (volumetricFlowRate 0.3 over 0.025 m2, value (10 0 0)), p 5.0e-04 from OpenFOAM at
        // iteration 20 where pimpleFoam's row is 1.2e-11 (Arrhenius 6698956). CONTROL
        // BRAE_CONTROL_NUT_BOUNDARY_AT_FIRST_ASSEMBLY=1: made at the first assembly, as before; the legacy update points
        // (BRAE_CONTROL_STEADY_UPDATE_POINTS_LEGACY=1) keep that too, as they hold nothing.
        if (std::getenv("BRAE_CONTROL_NUT_BOUNDARY_AT_FIRST_ASSEMBLY") == nullptr
            && std::getenv("BRAE_CONTROL_STEADY_UPDATE_POINTS_LEGACY") == nullptr)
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
        time.setReportTiming(timingMaster);
        while (!converged && time.loop())
        {
            iter = time.timeIndex();
            // The iteration's time, which every boundary sampling a Function1 of time reads in its updateCoeffs
            // (OpenFOAM's runTime++ comes before the assembly): surfaceNormalFixedValue's ramp, uniformTotalPressure's
            // p0, a coded snippet's t. The driver set it once, at the start time, and never advanced it. CONTROL
            // BRAE_CONTROL_SIMPLE_TIME_FROZEN=1: the start time throughout, as before.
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
                    FvOptionsData now = readFvOptions(caseDir, fvoZones, g.V(), nC, g.C(), false, &off);
                    if (!mvfGradientUnread)
                    {
                        readMeanVelocityForceGradient(fieldDir, now);
                    }
                    solver.resetFvOptions(now);
                    if (now.rotor.active)
                    {
                        solver.setRotorDisk(buildDeviceRotorDisk(now.rotor, g.C(), g.Sf(), m.owner(), m.neighbour(),
                                                                 m.nInternalFaces()));
                    }
                    std::printf("  fvOptions at time %g: %d source(s) on, %zu held off by their time window\n",
                                static_cast<double>(time.timeValue()), now.count, off.size());
                    fvoWindowState = state;
                }
            }
            const DeviceSimpleResidual r = solver.step();
            detail::devicePool().phase("output");
            if (iter <= 3 || iter == 5 || iter == 10 || iter % 25 == 0)
            {
                const std::string when = "iter " + std::to_string(iter);
                detail::devicePool().report(when.c_str());
                if (iter == 2) detail::devicePool().reportLive(when.c_str());
            }
            {
                // OpenFOAM-style per-iteration report: Time, per-field solver residuals, continuity, turbulence, ExecutionTime.
                const double _et = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - _runStart).count();
                const double cl = (double)deltaT * r.contLocal, cg = (double)deltaT * r.contGlobal;
                _cumCont += cg;
                // The SOLVER NAME in this line is brae's own, not OpenFOAM's, and that is deliberate.
                // The line is otherwise OpenFOAM's format so a log can be diffed against one, but the
                // prefix used to read `smoothSolver:` and `GAMG:` whatever brae actually ran -- a log
                // asserting a capability the code does not have, which is the defect class this repo has
                // already paid for once. brae's symGaussSeidel IS OpenFOAM's sweep now
                // (device_sym_gauss_seidel.cuh), so the name is honest; its p solver is still an
                // AMG-preconditioned PCG, announced as a substitution by the shared reader
                // (solvers/common/linear_solver_setup.cuh). Every gate that parses
                // this log matches on `Solving for <field>, Initial residual = ...` and none anchors on
                // the prefix, so naming it honestly costs nothing.
                // Naming WHICH GaussSeidel, because OF has two in that family and they are different
                // solvers: GaussSeidelSmoother.C sweeps ascending only. A log that said
                // "symGaussSeidel" for both would be asserting a capability again.
                const std::string uSolvName = solver.momentumSolverName();
                const char* uSolv = uSolvName.c_str();
                // OF prints the TIME NAME (simpleFoam.C:100, runTime.timeName()), not the iteration
                // index. The two coincide only at startTime 0 with deltaT 1, which every fixture in
                // validation/ happens to be -- the same blind spot that hid it on the V2 driver until
                // queue item 39. brae::Time already carries the name, and this driver already NAMES its
                // output directory with it; only the log line was still counting.
                std::printf("Time = %s\n\n", time.timeName().c_str());
                // One line per component OpenFOAM SOLVED, in order. A component polyMesh::solutionD()
                // knocked out is never solved (fvMatrixSolve.C:164) and OpenFOAM's log carries no line
                // for it, so neither does this one -- a 2D case now prints Ux and Uy and stops, and a
                // log diff against OpenFOAM lines up.
                const scalar uInit[3]  = {r.Ux, r.Uy, r.Uz};
                const scalar uFinal[3] = {r.UxFinal, r.UyFinal, r.UzFinal};
                const int    uIters[3] = {r.UxIters, r.UyIters, r.UzIters};
                for (int kk = 0; kk < 3; ++kk)
                    if (r.solvedU[kk] > 0)
                        std::printf("%s:  Solving for U%c, Initial residual = %g, Final residual = %g, No Iterations %d\n",
                                    uSolv, "xyz"[kk], uInit[kk], uFinal[kk], uIters[kk]);
                std::printf("AMG-PCG:  Solving for p, Initial residual = %g, Final residual = %g, No Iterations %d\n"
                            "time step continuity errors : sum local = %g, global = %g, cumulative = %g\n",
                            r.p, r.pFinal, r.pIters, cl, cg, _cumCont);
                // The PRECONDITIONER is part of the name here, for the reason the smoother variant is:
                // "Jacobi-BiCGStab" over a DILU- or Neumann-preconditioned solve asserts a capability
                // the solve does not have, and this line is what a reader compares against OpenFOAM's
                // own `DILUPBiCGStab: Solving for ...`. ctl.diluKE / ctl.polyDegKE are the same fields
                // the solve reads, so the label cannot drift from it.
                char kSolvBuf[64];
                const char* kSolv;
                if (ctl.gsK && solver.colourTurbulence())
                {
                    // the colour rule runs the case-order path's smoother (decideColourRule)
                    const bool sym = ctl.gsKESym;
                    kSolv = sym ? "smoothSolver[colourSymGaussSeidel]" : "smoothSolver[colourGaussSeidel]";
                }
                else if (ctl.gsK)
                {
                    kSolv = ctl.gsKESym ? "smoothSolver[symGaussSeidel]" : "smoothSolver[GaussSeidel]";
                }
                else if (ctl.diluKE)
                {
                    kSolv = "DILUPBiCGStab";
                }
                else if (ctl.polyDegKE > 1)
                {
                    std::snprintf(kSolvBuf, sizeof(kSolvBuf), "Neumann%d-BiCGStab", ctl.polyDegKE);
                    kSolv = kSolvBuf;
                }
                else
                {
                    kSolv = "Jacobi-BiCGStab";
                }
                // ReThetat and gammaInt on their own entries (TransitionSolve), Krylov ones preconditioned as k is, a
                // sweep in colour order under the colour rule; under BRAE_CONTROL_LM_SOLVE_KE on omega's rule
                static const bool lmSolveKE = std::getenv("BRAE_CONTROL_LM_SOLVE_KE") != nullptr;
                auto transitionSolv = [&](const DeviceSimpleControls::TransitionSolve& t) -> const char*
                {
                    const bool gs = lmSolveKE ? ctl.gsEps : t.gs;
                    const bool sym = lmSolveKE ? ctl.gsKESym : t.gsSymmetric;
                    if (gs && solver.colourTurbulence())
                        return sym ? "smoothSolver[colourSymGaussSeidel]" : "smoothSolver[colourGaussSeidel]";
                    if (gs)
                        return sym ? "smoothSolver[symGaussSeidel]" : "smoothSolver[GaussSeidel]";
                    return ctl.diluKE ? "DILUPBiCGStab" : "Jacobi-BiCGStab";
                };
                for (const auto& e : turbulenceReport())   // Solving for omega/k/epsilon/... in solve order, like OF
                {
                    const char* solv = e.field == "ReThetat" ? transitionSolv(ctl.reThetatSolve)
                                     : e.field == "gammaInt" ? transitionSolv(ctl.gammaIntSolve) : kSolv;
                    std::printf("%s:  Solving for %s, Initial residual = %g, Final residual = %g, No Iterations %d\n",
                                solv, e.field.c_str(), e.perf.initialResidual, e.perf.finalResidual,
                                e.perf.nIterations);
                    // ...and Foam::bound's line immediately after that field's own solve line, which is
                    // where OpenFOAM emits it: bound() is called between the two solves in the model's
                    // correct(), so a real OF log reads "Solving for epsilon" / "bounding epsilon" /
                    // "Solving for k" / "bounding k". Nothing is printed when the guard did not fire.
                    for (const auto& b : boundingReports())
                        if (b.field == e.field)
                            printBounding(b.field.c_str(), b.minValue, b.maxValue, b.average);
                }
                // Emptied by whoever DRAINED it, which is the one rule that holds for every driver: a
                // clear inside a model's correct() reached only the closure that has one, so this path
                // -- which is what the tutorial gates run -- accumulated and reprinted every prior line
                // on every iteration.
                clearBoundingReports();
                std::printf("ExecutionTime = %.2f s  ClockTime = %.0f s\n\n", _et, _et);
            }
            // NaN/divergence guard: a non-finite momentum/pressure residual means the solve blew up (FP32 overflow,
            // singular pressure, turbulence blow-up, or an under-stabilised case). Without this the loop runs to
            // endTime (ok(NaN,tol) is always false -> never "converges") and WRITES the NaN field as the solution.
            // Abort loudly and write nothing. Opt out (e.g. to inspect the field) with BRAE_ALLOW_NONFINITE=1.
            if (!std::getenv("BRAE_ALLOW_NONFINITE")
                && !(std::isfinite(r.p) && std::isfinite(r.Ux) && std::isfinite(r.Uy) && std::isfinite(r.Uz)))
                throw std::runtime_error(
                    "solution diverged: non-finite residual at iteration " + std::to_string(iter)
                    + " (p=" + std::to_string(r.p) + " Ux=" + std::to_string(r.Ux)
                    + " Uy=" + std::to_string(r.Uy) + " Uz=" + std::to_string(r.Uz) + "). Likely causes:"
                    + " too-loose relaxation, a high-non-orthogonality mesh, a singular pressure system, or"
                    + " turbulence blow-up. No field written. Set BRAE_ALLOW_NONFINITE=1 to continue anyway.");
            // Turbulence blow-up that stays FINITE. The check above only catches NaN/Inf, and a diverging
            // k-omega pair need not get there: measured on pitzDaily with linearUpwind on BOTH scalars,
            // omega reached 1e42 with k pinned at its 1e-15 floor, U stayed bounded (nut collapses, so the
            // flow just goes near-laminar), every residual stayed finite, and the run marched to endTime and
            // WROTE the fields reporting success. That is worse than a crash -- the output looks plausible.
            //
            // Growth is measured against the first iteration rather than an absolute value, so the bar is
            // independent of mesh size and of the case's units -- but crossing the bar is NOT on its own
            // divergence. A violent start-up transient crosses it and recovers, and real OpenFOAM goes
            // through the same excursion on the case that exposed this. The tripwire therefore requires the
            // excursion to PERSIST; see solvers/common/turb_blowup.cuh for the measurements behind that.
            if (!std::getenv("BRAE_ALLOW_NONFINITE") && ctl.turbulent)
            {
                if (turbBlowup.update(solver.turbSumMag(), (int)iter))
                    throw std::runtime_error(turbBlowup.message((int)iter));
            }
            if ((long)iter == corruptIter)
            {
                solver.corruptForTest(corruptField, corruptKind);
            }
            // The fields and every residual, not only p's and U's: see solvers/common/solution_health.cuh.
            if (!std::getenv("BRAE_ALLOW_NONFINITE"))
            {
                std::string why;
                for (const auto& e : turbulenceReport())
                {
                    if (why.empty()) why = healthResidual(e.field, e.perf.initialResidual, (int)iter);
                    if (why.empty()) why = healthResidual(e.field + " (final)", e.perf.finalResidual, (int)iter);
                }
                const std::vector<HealthField> fields = solver.healthFields();
                for (const HealthField& f : fields)
                {
                    // BRAE_HEALTH_LOG: the reductions the detector judges, every field, every iteration
                    if (healthLog)
                    {
                        std::printf("health: field %s iteration %ld min %.6e max %.6e mean %.6e\n",
                                    f.name,
                                    (long)iter,
                                    (double)f.min,
                                    (double)f.max,
                                    (double)f.mean);
                    }
                    if (why.empty()) why = healthField(f, (int)iter);
                }
                if (why.empty() && ctl.turbulent && !ctl.sa)
                {
                    const SecondFieldLimit& lim = secondFieldLimit();
                    for (const HealthField& f : fields)
                    {
                        const bool second = std::string(f.name) == "epsilon|omega|nuTilda";
                        if (!second) continue;
                        if (healthLog)
                        {
                            std::printf("health: %s max %.6e limit %.6e ratio %.3e\n", ctl.sst ? "omega" : "epsilon", (double)f.max, (double)lim.limit, lim.limit > 0 ? (double)(f.max / lim.limit) : 0.0);
                        }
                        if (lim.limit > 0 && healthSecond.update(f.max, lim.limit))
                        {
                            why = healthSecond.message(ctl.sst ? "omega" : "epsilon", (int)iter);
                        }
                    }
                }
                if (!why.empty())
                {
                    throw std::runtime_error("solution diverged: " + why + ". No field written. Set BRAE_ALLOW_NONFINITE=1 to continue anyway.");
                }
            }
            // OF residualControl: also gate on every turbulence field (k/epsilon/omega/nuTilda) that lists a target.
            // Previously ONLY p and Ux were checked, so a turbulent case could report "converged" with k/epsilon
            // still far from tol -- the substantive bug this fixes. Unlisted fields have target -1 -> ok() ignores
            // them (OF).
            //
            // U is gated on cmptMax over the components OpenFOAM SOLVED, which is what
            // solutionControl::maxTypeResidual compares (solutionControl.C:230-232) with a skipped
            // component's SolverPerformance left default-constructed at Zero. Gating on Ux alone was
            // wrong whenever Uy's initial residual is the larger -- it stops at a different iteration
            // from OpenFOAM -- and gating on all three unconditionally is the opposite error, because a
            // knocked-out direction's residual is degenerate (T3A's Uz sat at 6.8e-01 forever). The mask
            // is what makes the max the right one.
            rcChecked = 0;
            scalar uMax = 0.0;
            {
                const scalar uInit[3] = {r.Ux, r.Uy, r.Uz};
                for (int kk = 0; kk < 3; ++kk)
                    if (r.solvedU[kk] > 0) uMax = std::max(uMax, uInit[kk]);
            }
            converged = hasRC && ok(r.p, rcP) && ok(uMax, rcU);
            if (converged)
                for (const auto& e : turbulenceReport())
                {
                    const auto it = rcTurb.find(e.field);
                    const scalar target = (it != rcTurb.end()) ? it->second : rcTarget(e.field);
                    if (!ok(e.perf.initialResidual, target)) { converged = false; break; }
                }
            // OF's `checked` safety: `residualControl { }`, or a dict naming only fields brae does not
            // check, must NOT report convergence. Without this brae stopped after ONE iteration and wrote
            // a plausible-looking field set (simpleControl.C:51-57).
            converged = converged && rcChecked > 0;
            const scalar tval = startTimeVal + (scalar)iter * deltaT;               // OF time value at this step
            if (!converged && iter != nSteps
                && time.writeControl().isWriteTime(static_cast<int>(time.writeIndex(iter)), tval))
            {
                writeValue = static_cast<double>(tval);
                writeIndexAbs = startIndex + iter;
                writeTimeDir(WriteControl::timeName(tval), false);
                time.write();   // OF splits write() from execute(); this driver owns its own cadence
            }
            memProbe.iteration(iter);
            poolStepCount();
            hostTrimAfterFirstStep();
        }
        // OpenFOAM writes this last step when it is a write time or the run converged (writeAndEnd); brae writes it below whatever
        // the cadence. A functionObject under writeControl writeTime fires on OpenFOAM's writes, so those are what is noted
        {
            const int last = converged ? time.timeIndex() : static_cast<int>(nSteps);
            const scalar tlast = startTimeVal + (scalar)last * deltaT;
            if (converged || time.writeControl().isWriteTime(static_cast<int>(time.writeIndex(last)), tlast)) time.write();
        }
        time.end();   // OF Time.C:790-802: a final execute() so the last step is seen, then end()
        if (RunTiming::on())
        {
            RunTiming::drain();
            if (timingMaster) std::printf("brae-timing loop %.6f %ld\n", RunTiming::now() - loopStart, static_cast<long>(iter));
        }
        memProbe.loopEnd(iter);
        detail::devicePool().report("loop end");
        detail::devicePool().reportClasses("loop end");
        // timeIndex() is the iteration that ran, so no -1: the for-loop this replaced incremented past it.
        const int nIter = converged ? time.timeIndex() : static_cast<int>(nSteps);
        std::printf(converged ? "SIMPLE solution converged in %d iterations\n"
                              : "SIMPLE reached endTime (%d iterations)\n", nIter);

        // BRAE_DUMP_PHI: write the conservative face flux, the one quantity that carries between SIMPLE
        // iterations and is not in any written cell field. Diagnostic only.
        if (std::getenv("BRAE_DUMP_PHI"))
        {
            const std::vector<scalar> phiI = solver.phiInternal();
            FILE* fp = std::fopen(std::getenv("BRAE_DUMP_PHI"), "w");
            if (fp)
            {
                for (std::size_t i = 0; i < phiI.size(); ++i) std::fprintf(fp, "%.17g\n", phiI[i]);
                std::fclose(fp);
            }
        }
        // BRAE_DUMP_CONTINUITY: localise the per-cell continuity imbalance R[c]=sum_f phi_f and bucket sum|R| by
        // region (wall-adjacent / farfield-adjacent / interior) to find WHERE continuity fails to close.
        if (std::getenv("BRAE_DUMP_CONTINUITY"))
        {
            const std::vector<scalar> phiI = solver.phiInternal(), phiB = solver.phiBoundary();
            std::vector<scalar> R(nC, 0.0);
            for (label f = 0; f < m.nInternalFaces(); ++f)
            {
                R[m.owner()[f]] += phiI[f];
                R[m.neighbour()[f]] -= phiI[f];
            }
            {
                label bi = 0;
                for (const auto& pp : fvp)
                    for (label i = 0; i < pp.size; ++i)
                        R[pp.faceCells[i]] += phiB[bi++];
            }
            std::vector<int> tag(nC, 0);   // 0=interior 1=wall-adjacent 2=farfield(patch)-adjacent
            for (const auto& pp : fvp)
            {
                const int t = (pp.type == "wall") ? 1 : (pp.type == "patch" ? 2 : 0);
                if (t)
                    for (label i = 0; i < pp.size; ++i)
                        tag[pp.faceCells[i]] = std::max(tag[pp.faceCells[i]], t);
            }
            double sAll = 0, sW = 0, sF = 0, sI = 0, mx = 0;
            label mxc = 0;
            for (label c = 0; c < nC; ++c)
            {
                const double a = std::fabs(R[c]);
                sAll += a;
                if (tag[c] == 1) sW += a;
                else if (tag[c] == 2) sF += a;
                else sI += a;
                if (a > mx) { mx = a; mxc = c; }
            }
            const double inv = sAll > 0 ? 100.0 / sAll : 0.0;
            std::printf("CONTINUITY: sum|div phi|=%.4e  max=%.4e @cell %d  | region share: wall=%.1f%% farfield=%.1f%% interior=%.1f%%\n",
                        sAll, mx, (int)mxc, sW * inv, sF * inv, sI * inv);
            std::vector<label> idx(nC);
            for (label c = 0; c < nC; ++c)
                idx[c] = c;
            const label topN = std::min<label>(12, nC);
            std::partial_sort(idx.begin(), idx.begin() + topN, idx.end(), [&](label a, label b){ return std::fabs(R[a]) > std::fabs(R[b]); });
            std::printf("  top cells (|imbalance|, tag, centroid):\n");
            for (label q = 0; q < topN; ++q)
            {
                const label c = idx[q];
                const vector cc = g.C()[c];
                std::printf("    cell %6d  |R|=%.3e  tag=%d  C=(%.4f %.4f %.4f)\n", (int)c, std::fabs(R[c]), tag[c], cc.x, cc.y, cc.z);
            }
        }

        if (std::getenv("BRAE_DUMP_Y") && ctl.turbulent)   // cell wall distance stats vs OF wallDist (SA destruction ~ 1/y^2)
        {
            const std::vector<scalar> yv = solver.cellY();
            if (!yv.empty())
            {
                double mn = 1e300, mx = 0, sm = 0;
                for (scalar v : yv)
                {
                    mn = std::min(mn, (double)v);
                    mx = std::max(mx, (double)v);
                    sm += v;
                }
                std::printf("cellY: min=%.4e max=%.4e mean=%.4e (n=%zu)\n", mn, mx, sm / yv.size(), yv.size());
            }
        }

        // always write the final (converged / endTime) state; matches OF's writeAndEnd, and feeds purgeWrite
        writeValue = static_cast<double>(startTimeVal + (scalar)nIter * deltaT);
        writeIndexAbs = startIndex + nIter;
        writeTimeDir(WriteControl::timeName(startTimeVal + (scalar)nIter * deltaT), true);
        const std::vector<vector> Ug = solver.U();   // converged fields, reused by the force calculation below
        const std::vector<scalar> pg = solver.p();

        // forces on wall patches (OF functionObjects::forces; kinematic, rhoInf=1). Validated vs OF (ctest forces).
        if (ctl.turbulent)
        {
            std::vector<std::string> walls;
            for (const auto& q : fvp)
                if (q.type == "wall") walls.push_back(q.name);
            if (!walls.empty())
            {
                for (label c = 0; c < nC; ++c)
                    U.internal[c] = Ug[c];   // converged fields -> evaluate wall BCs
                p.internal = pg;
                U.evaluateBoundary();
                p.evaluateBoundary();
                const scalar wCmu   = ctl.sst ? ctl.ksstCoeffs.betaStar : ctl.keCoeffs.Cmu;
                const scalar wKappa = ctl.sst ? ctl.ksstCoeffs.kappa    : ctl.keCoeffs.kappa;
                const scalar wE     = ctl.sst ? ctl.ksstCoeffs.E        : ctl.keCoeffs.E;
                // the wall nut the device closure made last (nutBndAll_, every wall function under its own patch's
                // coefficients), the value the forces functionObject reads (forcePatchSums): forces.C:219-233 takes
                // devRhoReff from the model's nuEff on the patch, its solved nut. The host nutkWallFunction under the model's Cmu, kappa and E
                // printed another force where a wall wrote its own coefficients, or was atmNutk's rough law. Velocity
                // wall laws (SA-Spalding, nutUSpalding/nutUBlended) went through the device's own wall nut before.
                // CONTROL BRAE_CONTROL_FORCES_PRINT_HOST_NUT=1: the host nutk law under the model's coefficients again
                const bool hostNutControl = std::getenv("BRAE_CONTROL_FORCES_PRINT_HOST_NUT") != nullptr;
                const bool velNutWall = ctl.sa || ctl.nutWall != NutWall::Nutk;
                const std::vector<scalar> devNutWall = hostNutControl ? (velNutWall ? solver.nutWall()
                                                                                    : std::vector<scalar>())
                                                                      : solver.nutBoundary();
                const std::vector<scalar>* nwb = devNutWall.empty() ? nullptr : &devNutWall;
                if (hostNutControl)
                {
                    std::printf("*** CONTROL MODE: the end-of-run forces print takes the host nutkWallFunction under the "
                                "model's Cmu, kappa and E, not the device's wall nut. This print is deliberately wrong. ***\n");
                }
                // the control's k-based wall nut under the walls' own blender, as the device closure ran it
                // (selectNutWall, turbulence_setup.cuh): without it a `blending binomial` case printed the stepwise nut
                const ForceResult F = wallForces(U,
                                                 p,
                                                 solver.k(),
                                                 ctl.nu,
                                                 m,
                                                 g,
                                                 fvp,
                                                 walls,
                                                 1.0,
                                                 0.0,
                                                 vector{0,0,0},
                                                 wCmu,
                                                 wKappa,
                                                 wE,
                                                 nwb,
                                                 nullptr,
                                                 ctl.nutBlend);
                std::printf("forces (walls, rhoInf=1):  pressure=(%.5e %.5e %.5e)  viscous=(%.5e %.5e %.5e)  total=(%.5e %.5e %.5e)\n",
                            F.pressure.x, F.pressure.y, F.pressure.z, F.viscous.x, F.viscous.y, F.viscous.z, F.total().x, F.total().y, F.total().z);

            }
        }
        memProbe.end(nIter);
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "brae ERROR: %s\n", e.what());
        return 1;
    }
    return 0;
}
