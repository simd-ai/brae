#pragma once
// The `brae` command line's own commands -- `brae --version`, `brae solvers`, `brae capabilities`, `brae check`, `brae run` -- and
// the rule that decides when a leading word is one of them and when it is a case directory.
//
// Every list printed here is a list the compiled code checks a case against: braeSolvers (the dispatch table),
// patchFieldTypeNames (the boundary-condition factory's), divSchemeRules (parseFvSchemesControls'), rasModelNames / lesModelNames
// / lesDeltaNames (readTurbulenceModel's), pimpleDdtSchemeNames (brae_pimpleFoam's). Nothing is typed out a second time here, so
// what `brae capabilities` says and what a run accepts cannot drift apart. What no table carries (the linear-solver policy, the
// known approximations) is stated as a policy with the place in the code that applies it.
//
// `brae check -case D` reads the case's own dictionaries through the same functions a run calls, collects every refusal instead
// of stopping at the first, and reports the notices a run would print. `--setup` goes further: it runs the case's solver through
// its whole setup (mesh, fields, every boundary condition, the device arrays) and stops before the first step.
//
// The multi-GPU layer is a separate program (brae-mgpu, the private build). `brae` links none of it: it hands `-parallel` runs to
// it and asks it for its own capabilities, when it is installed next to brae.

#include "solver_dispatch.cuh"
#include "scheme_parse.cuh"
#include "turbulence_setup.cuh"
#include "linear_solver_setup.cuh"
#include "dict_audit.cuh"
#include "start_time.cuh"
#include "solid_body_motion.cuh"   // readMeshMotion: what pimpleFoam refuses of a dynamicMeshDict
#include "velocity_component_laplacian.cuh"   // readVelocityComponentLaplacian: pimpleFoam's other motion solver
#include "mrf_read.cuh"            // readMRFProperties: pimpleFoam's refusal of an active zone
#include "MRF_cpp.cuh"             // setUpSimpleFoamZones: simpleFoam's MRF set-up
#include "fv_options.cuh"          // readFvOptions: what every solver here refuses of an fvOptions
#include "patch_entry_lookup.cuh"  // findPatchEntry: the entry a patch takes, the solver's rule
#include "pimple_controls.cuh"
#include "fv_patch_field.cuh"
#include "foam_field_reader.cuh"
#include "foam_dict.cuh"
#include "check_setup.cuh"

#include <cuda_runtime.h>
#include <algorithm>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

// brae_build_info.cpp: the release, the commit and where it came from, and the CUDA architectures, set at configure
const char* braeVersionString();
const char* braeGitCommit();
const char* braeCommitOrigin();
const char* braeCudaArchs();

namespace brae {
namespace cli {

// ---- the command words -------------------------------------------------------------------------------------------------------

// The words `brae` takes as commands besides the reserved benchmark / node / job. A case directory of the same name stays a case
// (isCommand below), so none of these takes a case path away from anyone.
inline const std::vector<std::string>& commandWords()
{
    static const std::vector<std::string> w = {"run", "check", "solvers", "capabilities"};
    return w;
}

inline bool isCaseDirectory(const std::string& path)
{
    std::error_code ec;
    return std::filesystem::is_regular_file(std::filesystem::path(path) / "system" / "controlDict", ec);
}

// Is argv[1] a command? A command word followed by an option (`brae run -case D`, `brae capabilities --json`) always is. A bare
// command word is a command unless a case directory of that name is here: then it is that case, as it always was (brae <dir>),
// and brae says so. Decided by the arguments and that one directory test alone, so the same command line in the same directory
// always means the same thing, and an existing case path is never read as a command.
inline bool isCommand(int argc, char** argv)
{
    if (argc < 2) return false;
    const std::string w = argv[1];
    if (!listHas(commandWords(), w)) return false;
    if (argc > 2 && argv[2][0] == '-') return true;
    if (isCaseDirectory(w))
    {
        std::fprintf(stderr, "brae: './%s' is a case directory, so `brae %s` runs that case, as it always has. The command is "
                             "`brae %s -case <dir>`%s.\n", w.c_str(), w.c_str(), w.c_str(),
                     (w == "solvers" || w == "capabilities") ? " (or with --json)" : "");
        return false;
    }
    return true;
}

// The case of a command line: the last `-case <dir>`, else the last bare word after the command, else the current directory.
inline std::string caseOf(int argc, char** argv, int first)
{
    std::string c = ".";
    for (int i = first; i < argc; ++i)
    {
        const std::string a = argv[i];
        if (a == "-case" && i + 1 < argc)
            c = argv[++i];
        else if (a == "-np" && i + 1 < argc)
            ++i;   // `check -parallel -np N`: the rank count, not a case
        else if (!a.empty() && a[0] != '-')
            c = a;
    }
    return c;
}

inline bool hasFlag(int argc, char** argv, int first, const char* flag)
{
    for (int i = first; i < argc; ++i)
        if (std::string(argv[i]) == flag) return true;
    return false;
}

// ---- the multi-GPU sibling ---------------------------------------------------------------------------------------------------

// brae-mgpu next to this binary, "" when this install has none
inline std::string mgpuSibling()
{
    std::error_code ec;
    const std::filesystem::path self = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (ec) return "";
    const std::filesystem::path s = self.parent_path() / "brae-mgpu";
    return std::filesystem::exists(s, ec) ? s.string() : std::string();
}

// A command's standard output, "" on failure
// what cmd printed, or "" when it exited non-zero -- unless keepOnFailure: `brae-mgpu check` exits 1 on a notice and 2 on a
// refusal, and its lines ARE the answer then (brief #15: dropping them made every multi-GPU check of the official DrivAer case read
// "gave no answer")
inline std::string captureCommand(
    const std::string& cmd,
    bool keepOnFailure = false)
{
    std::string out;
    FILE* p = popen(cmd.c_str(), "r");
    if (!p) return out;
    char buf[4096];
    std::size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, p)) > 0) out.append(buf, n);
    if (pclose(p) != 0 && !keepOnFailure) return "";
    return out;
}

// ---- --version ---------------------------------------------------------------------------------------------------------------

inline int version()
{
    int rt = 0;
    int drv = 0;
    cudaRuntimeGetVersion(&rt);
    cudaDriverGetVersion(&drv);
    // where the commit came from (CMakeLists.txt): git at configure, the packer's BRAE_SOURCE_COMMIT in a source tarball, or
    // neither
    const std::string origin = braeCommitOrigin();
    if (origin == "stamp")
        std::printf("brae %s (commit %s, stamped in the source tree's BRAE_SOURCE_COMMIT)\n", braeVersionString(), braeGitCommit());
    else if (origin == "none")
        std::printf("brae %s (commit unknown: no git and no BRAE_SOURCE_COMMIT at configure)\n", braeVersionString());
    else
        std::printf("brae %s (commit %s at configure)\n", braeVersionString(), braeGitCommit());
    std::printf("  CUDA runtime %d.%d, built for CUDA %d.%d, device code for architectures %s\n", rt / 1000, (rt % 1000) / 10,
                CUDART_VERSION / 1000, (CUDART_VERSION % 1000) / 10, braeCudaArchs());
    if (drv > 0)
        std::printf("  CUDA driver supports up to %d.%d\n", drv / 1000, (drv % 1000) / 10);
    else
        std::printf("  CUDA driver: none found (brae needs one to run a case; these commands do not)\n");
    std::printf("  arithmetic: FP64 throughout\n");
    const std::string sib = mgpuSibling();
    if (sib.empty())
        std::printf("  multi-GPU layer: not installed (brae-mgpu next to brae)\n");
    else
    {
        std::string v = captureCommand("'" + sib + "' --version 2>/dev/null");
        while (!v.empty() && (v.back() == '\n' || v.back() == '\r')) v.pop_back();
        std::printf("  multi-GPU layer: %s\n", v.empty() ? (sib + " (did not report a version)").c_str() : v.c_str());
    }
    return 0;
}

// ---- the capability registry -------------------------------------------------------------------------------------------------

// One thing brae can be asked to do, as a case would ask for it. status: validated (a named gate holds it against OpenFOAM),
// implemented (in the code, no gate of its own named here), experimental (an opt-in path, off unless an environment variable asks
// for it), approximated (runs a near-equivalent and says so), refused (named so the refusal can say why). mode: "1 GPU", "multi-GPU"
// or both.
struct Capability
{
    std::string category;
    std::string name;
    std::string status;
    std::string solvers;
    std::string mode;
    std::string note;
    std::string gate;
};

// The gates that hold a capability against OpenFOAM, by "category/name". Each is a registered test (tests/brae_cli.sh holds every
// name here to `ctest -N`); a capability without one is reported as implemented, never as validated.
inline const std::map<std::string, std::string>& validationGates()
{
    static const std::map<std::string, std::string> g = {
        {"solver/simpleFoam", "simple_ahmed_limited_vs_openfoam simple_sst_start_vs_openfoam"},
        {"solver/pimpleFoam", "simple_ahmed_limited_vs_openfoam pimple_run"},
        {"solver/rhoSimpleFoam", "rho_simple_step_cuda rho_angledduct_structural"},
        {"solver/interFoam", "interfoam_dambreak_vs_openfoam interfoam_ras_dambreak_vs_openfoam"},
        {"turbulence/kOmegaSST", "simple_ahmed_limited_vs_openfoam"},
        {"turbulence/kEpsilon", "simple_ahmed_limited_vs_openfoam"},
        {"turbulence/SpalartAllmaras", "simple_ahmed_limited_vs_openfoam"},
        {"turbulence/kOmegaSSTDDES", "gpu_ksstddes"},
        {"turbulence/kOmegaSSTIDDES", "gpu_ksstiddes"},
        {"turbulence/SpalartAllmarasDDES", "gpu_saddes"},
        {"turbulence/SpalartAllmarasIDDES", "gpu_saiddes"},
        {"snGrad/limited [corrected] <psi>", "simple_ahmed_limited_vs_openfoam"},
        {"snGrad/corrected", "simple_ahmed_limited_vs_openfoam"},
        {"snGrad/uncorrected", "simple_scalar_uncorrected_vs_openfoam"},
        {"ddt/backward", "ddt_corr_backward"},
        {"ddt/Euler", "simple_ahmed_limited_vs_openfoam"},
        {"boundary condition/nutUSpaldingWallFunction", "simple_ahmed_limited_vs_openfoam"},
        {"boundary condition/nutkWallFunction", "simple_ahmed_limited_vs_openfoam"},
        {"boundary condition/kqRWallFunction", "simple_ahmed_limited_vs_openfoam"},
        {"boundary condition/omegaWallFunction", "simple_ahmed_limited_vs_openfoam"},
        {"boundary condition/epsilonWallFunction", "simple_ahmed_limited_vs_openfoam"},
        {"boundary condition/inletOutlet", "simple_ahmed_limited_vs_openfoam"},
        {"boundary condition/noSlip", "simple_ahmed_limited_vs_openfoam"},
        {"boundary condition/fixedValue", "simple_ahmed_limited_vs_openfoam"},
        {"boundary condition/zeroGradient", "simple_ahmed_limited_vs_openfoam"},
        {"div scheme/U linearUpwind", "simple_ahmed_limited_vs_openfoam"},
        {"div scheme/k limitedLinear", "simple_ahmed_limited_vs_openfoam"},
        {"div scheme/epsilon|omega limitedLinear", "simple_ahmed_limited_vs_openfoam"},
        {"div scheme/nuTilda limitedLinear", "simple_ahmed_limited_vs_openfoam"},
        {"div scheme/k linearUpwind", "simple_scalar_linearupwind_vs_openfoam"},
        {"div scheme/epsilon|omega linearUpwind", "simple_scalar_linearupwind_vs_openfoam"},
        {"div scheme/nuTilda linearUpwind", "simple_scalar_linearupwind_vs_openfoam"},
    };
    return g;
}

inline Capability cap(const std::string& category, const std::string& name, const std::string& status, const std::string& solvers,
                      const std::string& mode, const std::string& note)
{
    Capability c{category, name, status, solvers, mode, note, ""};
    const auto it = validationGates().find(category + "/" + name);
    if (it != validationGates().end())
    {
        c.gate = it->second;
        if (c.status == "implemented") c.status = "validated";
    }
    return c;
}

// The multi-GPU layer's own entries, as `brae-mgpu capabilities --lines` prints them (category|name|status|solvers|note, one a
// line), each marked multi-GPU; none when brae-mgpu is not installed or does not answer.
inline std::vector<Capability> mgpuCapabilities()
{
    std::vector<Capability> out;
    const std::string sib = mgpuSibling();
    if (sib.empty()) return out;
    std::istringstream in(captureCommand("'" + sib + "' capabilities --lines 2>/dev/null"));
    std::string line;
    while (std::getline(in, line))
    {
        std::vector<std::string> f;
        std::string cell;
        std::istringstream ls(line);
        while (std::getline(ls, cell, '|')) f.push_back(cell);
        if (f.size() < 5) continue;
        Capability c{f[0], f[1], f[2], f[3], "multi-GPU", f[4], f.size() > 5 ? f[5] : ""};
        out.push_back(c);
    }
    return out;
}

inline std::vector<Capability> capabilities()
{
    std::vector<Capability> v;
    const std::string legacy3 = "simpleFoam pimpleFoam rhoSimpleFoam";
    // solvers: the dispatch table
    for (const BraeSolver& s : braeSolvers())
        v.push_back(cap("solver", s.application, "implemented", s.application, "1 GPU",
                        std::string(s.what) + "; executable " + s.exe + (s.transient ? ", transient" : ", steady")));
    // turbulence: readTurbulenceModel's lists
    for (const std::string& m : rasModelNames())
        v.push_back(cap("turbulence", m, "implemented", m == "kOmegaSSTLM" ? "simpleFoam pimpleFoam" : legacy3, "1 GPU",
                        "RAS (rhoSimpleFoam's mirror: kEpsilon and kOmegaSST only; interFoam: kEpsilon and kOmegaSST)"));
    for (const std::string& m : lesModelNames())
    {
        const bool plainDes = (m == "kOmegaSSTDES" || m == "SpalartAllmarasDES");
        v.push_back(cap("turbulence", m, "implemented", "pimpleFoam", "1 GPU",
                        plainDes ? "LES; plain DES, no DDES delay (SpalartAllmarasDES.C:137-150, kOmegaSSTDES.C:115-122)"
                                 : "LES"));
    }
    // which models readTurbulenceModel takes each delta under
    const std::map<std::string, std::string> deltaUse = {
        {"cubeRootVol", "Smagorinsky, WALE, DES and DDES; the IDDES models stop on it, as OpenFOAM's do"},
        {"maxDeltaxyz", "DES and DDES; refused under Smagorinsky and WALE; the IDDES models stop on it, as OpenFOAM's do"},
        {"IDDESDelta", "the IDDES models, hmax maxDeltaxyz or maxDeltaxyzCubeRoot; refused under the others"}};
    for (const std::string& d : lesDeltaNames())
        v.push_back(cap("LES delta", d, "implemented", "pimpleFoam", "1 GPU", deltaUse.at(d)));
    v.push_back(cap("turbulence", "laminar (Stokes)", "implemented", "simpleFoam pimpleFoam rhoSimpleFoam interFoam", "1 GPU",
                    "Maxwell and generalizedNewtonian powerLaw per solver (readLaminarModel's envelope)"));
    // boundary conditions: the factory's list
    for (const std::string& t : patchFieldTypeNames())
    {
        const bool refused = listHas(patchFieldTypesAlwaysRefused(), t);
        std::string note = "one factory for every solver (fv_patch_field.cuh)";
        // simpleFoam updates fanPressure and fixedMean on U per step, and refuses fixedMean on p (gpuSimpleFoam.cu's
        // refuseFrozenPerStepBC calls)
        if (t == "fixedMean") note = "refused by simpleFoam on p (built once, never updated per step); updated on U";
        if (refused) note = "named so its refusal can say why; not implemented";
        // advective: rebuilt every updateCoeffs from the old-time patch values, which gpuPimpleFoam's device path does, and
        // interFoam's device loop for advective and acousticWaveTransmissive (rhoCentralFoam runs both on p, its own list)
        const bool advFamily = t == "advective" || t == "acousticWaveTransmissive";
        if (advFamily) note = "on U under pimpleFoam and interFoam, on p under rhoCentralFoam; refused elsewhere";
        // the synthetic-turbulence inlets: drawn once a time index by DeviceSimpleSolver (simpleFoam, pimpleFoam,
        // rhoSimpleFoam's default path), by interFoam's two loops and by rhoCentralFoam's CUDA arm
        // (turbulent_inlet_draws_cpp.cuh)
        const bool synthetic = t == "turbulentDigitalFilterInlet" || t == "turbulentDFSEMInlet" || t == "turbulentInlet";
        if (synthetic) note = "on U only; refused by the other solvers and on any other field";
        // the mapped family: re-sampled by DeviceSimpleSolver, which runs these three solvers' default paths
        // (unit MAP2: the mixed pair, the internal-value pair and mappedVelocityFlux too), and by rhoCentralFoam's CUDA arm
        // (rhoCentralMappedBCs.cuh)
        const bool mappedFamily = t == "mapped" || t == "mappedField" || t == "mappedFlowRate"
                               || t == "outletMappedUniformInlet" || t == "mappedMixed" || t == "mappedMixedField"
                               || t == "mappedFixedInternalValue" || t == "mappedFixedPushedInternalValue"
                               || t == "mappedVelocityFlux";
        if (mappedFamily) note = "on U only; interFoam's device loop on a static mesh, the internal-value pair under "
                                 "Euler or localEuler only; refused by the other solvers and on any other field";
        const bool thermal = isThermalPatchType(t);
        if (thermal) note = "on T only, recomputed where the energy equation updates T's patches; refused by the other "
                            "solvers";
        // the coupled thermal conditions: rhoSimpleFoam's default path and rhoCentralFoam's CUDA arm
        // (thermalCouplingCarried); fixedRho: rhoSimpleFoam's default path only (fixedRhoCarried)
        const bool coupledThermal = isThermalCouplingType(t);
        if (coupledThermal) note = "on T only, the baffle pair in one mesh; rhoCentralFoam on a laminar case; refused by "
                                   "the other solvers";
        if (t == "fixedRho") note = "on rho under rhoSimpleFoam only, its value held; refused by the other solvers";
        // maxwellSlipU: recomputed at U's updates by rhoSimpleFoam's driver; rhoCentralFoam builds its own
        const bool maxwell = t == "maxwellSlipU";
        if (maxwell) note = "on U only; rhoSimpleFoam with curvature off, rhoCentralFoam its own; refused by the other "
                            "solvers";
        // the Mach-number pair: set at p's and U's updates by rhoSimpleFoam's and rhoCentralFoam's drivers
        // (carriesOutletMachNumber, carriesSupersonicFreestream)
        const bool machPair = t == "outletMachNumberPressure" || t == "supersonicFreestream";
        if (machPair) note = t == "outletMachNumberPressure" ? "on p only, a perfect gas; refused by the other solvers"
                                                             : "on U only, a perfect gas; refused by the other solvers";
        // ...and the heat-addition inlet, on T under rhoSimpleFoam's default path
        const bool heatAddition = t == "outletMappedUniformInletHeatAddition";
        if (heatAddition) note = "on T only; refused by the other solvers";
        // the wall functions DeviceSimpleSolver's closures set (WallFunctionScope in the three drivers it runs),
        // interFoam's device closure (kLowReWallFunction and nutTabulatedWallFunction under kOmegaSST), and all but
        // atmEpsilonWallFunction rhoCentralFoam's compressible kOmegaSST closure
        const bool wallFnScoped = isDeviceSimpleWallFunction(t);
        const bool wallFnInter = wallFnScoped;
        const bool wallFnCentral = wallFnScoped && t != "atmEpsilonWallFunction";
        if (wallFnScoped) note = (wallFnInter && wallFnCentral)
                                     ? "set by the closure of simpleFoam, pimpleFoam, rhoSimpleFoam, interFoam's device "
                                       "loop and rhoCentralFoam's CUDA arm; refused by the other solvers"
                               : wallFnInter ? "set by the closure of simpleFoam, pimpleFoam, rhoSimpleFoam and interFoam's "
                                               "device loop; refused by the other solvers"
                                             : "set by the closure of simpleFoam, pimpleFoam, rhoSimpleFoam and "
                                               "rhoCentralFoam's CUDA arm; refused by the other solvers";
        // ...and the velocity conditions DeviceSimpleSolver updates (simpleFoam, pimpleFoam, rhoSimpleFoam's default path),
        // which the factory refuses on the solvers whose loops do not carry them (GenericUpdateCarried)
        const bool simpleDriversU = t == "fixedShearStress" || t == "fluxCorrectedVelocity";
        if (simpleDriversU) note = "on U only; interFoam's device loop, fluxCorrectedVelocity laminar only; "
                                   "rhoCentralFoam's CUDA arm, fixedShearStress on a viscous case";
        const bool pid = t == "pressurePIDControlInletVelocity";
        if (pid) note = "on U only; interFoam's device loop; rhoSimpleFoam's driver and rhoCentralFoam's CUDA arm under "
                        "their mass flux, with `rho rho`";
        const bool rotatingPiov = t == "rotatingPressureInletOutletVelocity";
        if (rotatingPiov) note = "on U only, a constant omega; rhoCentralFoam's CUDA arm on a static mesh";
        // swirlFanVelocity: its jump formed by DeviceSimpleSolver (simpleFoam, pimpleFoam, rhoSimpleFoam) and interFoam
        // (GenericUpdateScope)
        const bool swirl = t == "swirlFanVelocity";
        if (swirl) note = "on U only: a 2-D case whose swirl lies along the empty direction, over a translational cyclic, "
                          "p carrying no field relaxation factor; rhoSimpleFoam under SIMPLEC (`consistent yes`) and "
                          "heRhoThermo; refused by rhoCentralFoam";
        // the thermal conditions on alphat that the compressible RAS closure sets at correctNut (alphat_wall_function.cuh)
        const bool alphatThermal = t == "compressible::alphatJayatillekeWallFunction" || t == "convectiveHeatTransfer";
        if (alphatThermal) note = "on alphat only, set at correctNut by rhoSimpleFoam's driver and rhoCentralFoam's "
                                  "compressible RAS closure; refused by the other solvers";
        // the opening baffles: their open fraction and areas moved by DeviceSimpleSolver, interFoam's device loop and
        // rhoCentralFoam's CUDA arm (GenericUpdateScope)
        const bool openingBaffle = t == "activeBaffleVelocity" || t == "activePressureForceBaffleVelocity";
        if (openingBaffle) note = "on U only, on a wall over a cyclic pair, on a static mesh; interFoam and "
                                 "rhoCentralFoam laminar only";
        v.push_back(cap("boundary condition", t, refused ? "refused" : "implemented",
                        refused ? "" : (swirl ? "simpleFoam pimpleFoam rhoSimpleFoam interFoam"
                                     : openingBaffle ? "simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam"
                                     : alphatThermal ? "rhoSimpleFoam rhoCentralFoam"
                                     : coupledThermal ? "rhoSimpleFoam rhoCentralFoam"
                                     : simpleDriversU ? "simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam"
                                     : pid ? "simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam"
                                     : (wallFnInter && wallFnCentral)
                                         ? "simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam"
                                     : wallFnInter ? "simpleFoam pimpleFoam rhoSimpleFoam interFoam"
                                     : wallFnCentral ? "simpleFoam pimpleFoam rhoSimpleFoam rhoCentralFoam"
                                     : rotatingPiov ? "simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam"
                                     : advFamily ? "pimpleFoam interFoam rhoCentralFoam"
                                        : (synthetic ? "simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam"
                                                     : (mappedFamily ? "simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam"
                                                                     : wallFnScoped ? "simpleFoam pimpleFoam rhoSimpleFoam"
                                                                     : (heatAddition ? "rhoSimpleFoam rhoCentralFoam"
                                                                                     : ((thermal || maxwell || machPair)
                                                                                            ? "rhoSimpleFoam rhoCentralFoam"
                                                                                            : "all"))))),
                        "1 GPU", note));
    }
    // div schemes: parseFvSchemesControls' rules
    for (const DivSchemeRule& r : divSchemeRules())
    {
        for (const std::string& s : r.exact)
            v.push_back(cap("div scheme", std::string(r.label) + " " + s, "implemented", legacy3, "1 GPU",
                            "div(phi," + std::string(r.label) + ") Gauss " + s + ", bounded or not"));
        for (const std::string& s : r.approximated)
        {
            // refused on the three drivers (deviceDriverDivURefused); accepted by the parse for the rhoSimpleFoam mirror
            if (std::string(r.label) == "U" && s == "limitedLinear") continue;
            v.push_back(cap("div scheme", std::string(r.label) + " " + s, "approximated", legacy3, "1 GPU",
                            "run as a near-equivalent, with a brae WARNING (not OpenFOAM to the bit)"));
        }
    }
    v.push_back(cap("div scheme", "U limitedLinear", "refused", legacy3, "1 GPU",
                    "by name at start-up: no vector limitedLinear on these drivers (it ran as upwind); the rhoSimpleFoam "
                    "OF-mirror arms compute it"));
    // kOmegaSSTLM's transition scalars: simpleFoam reads their entries (transitionScalarScheme), pimpleFoam does not
    v.push_back(cap("div scheme", "ReThetat|gammaInt upwind, limitedLinear 1, linearUpwind", "implemented", "simpleFoam",
                    "1 GPU", "kOmegaSSTLM: one scheme for the two, linearUpwind on a Gauss linear gradient, cellLimited "
                    "or not; anything else refused by name at start-up"));
    v.push_back(cap("div scheme", "ReThetat|gammaInt", "refused", "pimpleFoam", "1 GPU",
                    "kOmegaSSTLM: both run `Gauss upwind`, `bounded` as div(phi,U) says; any other entry is refused at start-up"));
    // snGrad / laplacian: readSnGrad's four
    for (const char* s : {"corrected", "uncorrected", "orthogonal", "limited [corrected] <psi>"})
        v.push_back(cap("snGrad", s, "implemented", legacy3, "1 GPU",
                        "laplacianSchemes and snGradSchemes; one snGrad for every laplacian; any other word is refused"));
    // ddt
    v.push_back(cap("ddt", "steadyState", "implemented", "simpleFoam rhoSimpleFoam", "1 GPU", "steady solvers"));
    for (const std::string& d : pimpleDdtSchemeNames())
        v.push_back(cap("ddt", d, "implemented", "pimpleFoam", "1 GPU", "parsePimpleDdtScheme (pimple_controls.cuh)"));
    v.push_back(cap("ddt", "Euler / backward / CrankNicolson / localEuler", "implemented", "interFoam", "1 GPU",
                    "interFoam's own reader (inter_case_cpp.cu)"));
    // linear solvers: a policy, not a table
    v.push_back(cap("linear solver", "p, p_rgh: any entry", "approximated", "all", "1 GPU",
                    "brae runs its AMG-preconditioned PCG to the entry's tolerance and relTol, whatever solver it names, and says "
                    "so (NOTICE [approximated]); the policy in CLAUDE.md"));
    v.push_back(cap("linear solver", "pcorr, pcorrFinal: any entry but PCG with diagonal", "approximated", "pimpleFoam",
                    "1 GPU", "correctPhi runs Jacobi-PCG (PCG with diagonal) to the entry's tolerance, relTol, maxIter and "
                    "minIter, whatever solver it names, and says so (NOTICE [approximated])"));
    v.push_back(cap("linear solver", "pcorr, pcorrFinal: any entry", "approximated", "interFoam", "1 GPU",
                    "the device loop runs its AMG-preconditioned PCG whatever solver the entry names and says so ('pcorr: ... "
                    "asks for'); the host arm, and BRAE_PRESSURE_CASE_SOLVER=1, run the case's own"));
    v.push_back(cap("linear solver", "U, k, epsilon, omega, nuTilda: smoothSolver GaussSeidel|symGaussSeidel", "implemented",
                    legacy3, "1 GPU", "OpenFOAM's sweep, its stopping rule (tolerance, relTol, maxIter, minIter, nSweeps)"));
    v.push_back(cap("linear solver", "U, k, epsilon, omega, nuTilda: any other entry", "approximated", legacy3, "1 GPU",
                    "brae's PBiCGStab (DILU honoured) to the entry's criteria, with a NOTICE"));
    // gradients
    v.push_back(cap("grad scheme", "Gauss linear, cellLimited Gauss linear <k>", "implemented", legacy3, "1 GPU",
                    "grad(p) and grad(pcorr) unlimited only: a limiter there is refused by name"));
    v.push_back(cap("grad scheme", "leastSquares, cellLimited leastSquares <k>", "implemented", "simpleFoam pimpleFoam", "1 GPU",
                    "fitted on grad(p), grad(U), the turbulence fields' and linearUpwind's named gradients, limited only "
                    "where the Gauss one is, on a mesh with no coupled interface; refused by name elsewhere (coupled "
                    "meshes, pure LES, kOmegaSSTLM) and on rhoSimpleFoam's default path"));
    v.push_back(cap("grad scheme", "any other base or limiter (cellMDLimited, faceLimited, faceMDLimited, Gauss pointLinear, ...)",
                    "refused", legacy3, "1 GPU",
                    "by name at start-up on grad(p), grad(U), grad(pcorr), the gradient div(phi,U)'s linearUpwind or LUST "
                    "names, the turbulence fields' gradients (kOmegaSSTLM's ReThetat and gammaInt included) and the "
                    "gradient each turbulence field's linearUpwind names"));
    // mesh and parallel
    v.push_back(cap("mesh", "polyMesh ascii / binary / gzip", "implemented", "all", "1 GPU", "cellZones ascii and binary"));
    v.push_back(cap("mesh", "cyclic, cyclicAMI", "implemented", "all", "1 GPU", "simpleFoamV2 refuses coupled patches"));
    v.push_back(cap("mesh", "cyclicACMI", "refused", "all", "1 GPU",
                    "by name at start-up (fv_patch.cu), except on a laminar Stokes case and on interFoam's host loop "
                    "(a coincident pair)"));
    v.push_back(cap("parallel", "-parallel (processor patches, decomposition)", mgpuSibling().empty() ? "refused" : "implemented",
                    "", "multi-GPU", mgpuSibling().empty() ? "this install has no multi-GPU layer (brae-mgpu)"
                                                         : "handed to brae-mgpu; its entries follow"));
    // opt-in solver paths: off unless asked for, never chosen by a case's own settings
    v.push_back(cap("solver path", "simpleFoam V2 driver", "experimental", "simpleFoam", "1 GPU",
                    "BRAE_SIMPLEFOAM_V2=1; refuses coupled patches; no [unread] report"));
    v.push_back(cap("solver path", "rhoSimpleFoam OF-mirror", "experimental", "rhoSimpleFoam", "1 GPU",
                    "BRAE_RHOSIMPLEFOAM_MIRROR=1 (host) or cuda; the CPU-first re-port"));
    // time and restart
    v.push_back(cap("time", "startFrom startTime | latestTime | firstTime", "implemented", "all", "1 GPU",
                    "a restart reads phi when written (READ_IF_PRESENT); <startTime>.orig restored when <startTime> has no U"));
    // known numerical limitations that are not one table's entry
    v.push_back(cap("limitation", "unread-entry audit", "implemented", "simpleFoam pimpleFoam rhoSimpleFoam", "1 GPU",
                    "interFoam and simpleFoamV2 print no [unread] report"));
    for (const Capability& c : mgpuCapabilities()) v.push_back(c);
    return v;
}

inline std::string jsonEsc(const std::string& s)
{
    std::string o;
    for (const char c : s)
    {
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if (c == '\n') o += "\\n";
        else if (static_cast<unsigned char>(c) < 0x20) o += ' ';
        else o += c;
    }
    return o;
}

inline int capabilitiesCommand(int argc, char** argv)
{
    const std::vector<Capability> v = capabilities();
    if (hasFlag(argc, argv, 2, "--json"))
    {
        std::printf("{\n  \"brae\": \"%s\",\n  \"commit\": \"%s\",\n  \"capabilities\": [\n", braeVersionString(), braeGitCommit());
        for (std::size_t i = 0; i < v.size(); ++i)
            std::printf("    {\"category\": \"%s\", \"name\": \"%s\", \"status\": \"%s\", \"solvers\": \"%s\", \"mode\": \"%s\", "
                        "\"note\": \"%s\", \"gate\": \"%s\"}%s\n",
                        jsonEsc(v[i].category).c_str(), jsonEsc(v[i].name).c_str(), jsonEsc(v[i].status).c_str(),
                        jsonEsc(v[i].solvers).c_str(), jsonEsc(v[i].mode).c_str(), jsonEsc(v[i].note).c_str(),
                        jsonEsc(v[i].gate).c_str(), i + 1 < v.size() ? "," : "");
        std::printf("  ]\n}\n");
        return 0;
    }
    std::printf("brae %s capabilities: what this build accepts in a case, from the tables the code checks cases against.\n"
                "status: validated (a named gate holds it against OpenFOAM) | implemented | experimental (opt-in, off by default) | "
                "approximated (a near-equivalent, announced) | refused (named, not run)\n", braeVersionString());
    std::string cat;
    for (const Capability& c : v)
    {
        if (c.category != cat)
        {
            cat = c.category;
            std::printf("\n%s\n", cat.c_str());
        }
        std::printf("  %-12s %-44s %-9s %s%s%s%s\n", c.status.c_str(), c.name.c_str(), c.mode.c_str(),
                    c.solvers.empty() ? "" : ("[" + c.solvers + "] ").c_str(), c.note.c_str(),
                    c.gate.empty() ? "" : "  gate: ", c.gate.c_str());
    }
    return 0;
}

inline int solversCommand()
{
    std::printf("brae %s solvers (picked from the case's controlDict `application`):\n\n", braeVersionString());
    std::printf("  %-16s %-20s %-10s %-14s %s\n", "application", "executable", "1 GPU", "multi-GPU", "what");
    const std::vector<Capability> m = mgpuCapabilities();
    for (const BraeSolver& s : braeSolvers())
    {
        std::string multi = "no";
        for (const Capability& c : m)
            if (c.category == "solver" && c.name == s.application) multi = c.status;
        if (m.empty()) multi = "not installed";
        const auto it = validationGates().find(std::string("solver/") + s.application);
        std::printf("  %-16s %-20s %-10s %-14s %s\n", s.application, s.exe,
                    it != validationGates().end() ? "validated" : "yes", multi.c_str(), s.what);
    }
    std::printf("\nAny other application is refused at start-up rather than run with the wrong solver. Multi-GPU runs "
                "(-parallel) are the brae-mgpu layer's%s.\n", mgpuSibling().empty() ? ", which this install does not have" : "");
    return 0;
}

// ---- check -------------------------------------------------------------------------------------------------------------------

// Everything written to stderr between start() and stop(): the NOTICE and WARNING lines the parsers print
class StderrCapture
{
public:
    void start()
    {
        std::fflush(stderr);
        saved_ = dup(2);
        tmp_ = std::tmpfile();
        if (tmp_) dup2(fileno(tmp_), 2);
    }
    std::string stop()
    {
        std::fflush(stderr);
        std::string out;
        if (saved_ >= 0)
        {
            dup2(saved_, 2);
            close(saved_);
            saved_ = -1;
        }
        if (tmp_)
        {
            std::rewind(tmp_);
            char buf[4096];
            std::size_t n;
            while ((n = std::fread(buf, 1, sizeof buf, tmp_)) > 0) out.append(buf, n);
            std::fclose(tmp_);
            tmp_ = nullptr;
        }
        return out;
    }

private:
    int saved_ = -1;
    FILE* tmp_ = nullptr;
};

struct CheckReport
{
    struct Line
    {
        std::string topic;
        std::string verdict;   // ok, notice, refused, error
        std::string text;
    };
    std::vector<Line> lines;
    void add(const std::string& topic, const std::string& verdict, const std::string& text) { lines.push_back({topic, verdict, text}); }
    bool any(const std::string& verdict) const
    {
        for (const Line& l : lines)
            if (l.verdict == verdict) return true;
        return false;
    }
};

// Runs one step of the check: a throw is the step's refusal, each NOTICE / WARNING line it printed is a notice, and what it
// returns is its line when it passes
template <typename F>
inline void checkStep(CheckReport& r, const std::string& topic, F&& f)
{
    StderrCapture cap;
    cap.start();
    std::string err;
    std::string okText;
    try
    {
        okText = f();
    }
    catch (const std::exception& e)
    {
        err = e.what();
    }
    const std::string printed = cap.stop();
    std::istringstream in(printed);
    std::string line;
    while (std::getline(in, line))
        if (line.find("NOTICE") != std::string::npos || line.find("WARNING") != std::string::npos)
            r.add(topic, "notice", line);
    if (!err.empty())
        r.add(topic, "refused", err);
    else
        r.add(topic, "ok", okText);
}

// The class word of an OpenFOAM field file's header, "" if it has none
inline std::string fieldClass(const std::string& path)
{
    std::ifstream f(path);
    std::string head(4096, '\0');
    f.read(&head[0], static_cast<std::streamsize>(head.size()));
    head.resize(static_cast<std::size_t>(f.gcount()));
    const std::size_t c = head.find("class");
    if (c == std::string::npos) return "";
    std::istringstream ls(head.substr(c + 5));
    std::string w;
    ls >> w;
    while (!w.empty() && w.back() == ';') w.pop_back();
    return w;
}

inline int checkCommand(int argc, char** argv)
{
    const std::string caseDir = caseOf(argc, argv, 2);
    const bool setup = hasFlag(argc, argv, 2, "--setup");
    // THE EXECUTION MODE THE RUN WILL USE. `-parallel` is the multi-GPU layer (brae-mgpu), whose distributed drivers refuse inputs
    // the single-GPU path runs: check passed occDrivAerStaticMesh while brae-mgpu refused its velocityDampingConstraint at run
    // time (brief #14). In that mode the layer's own check is run and merged below, and --setup is its set-up on every rank.
    const bool parallel = hasFlag(argc, argv, 2, "-parallel");
    int np = 0;
    for (int i = 2; i + 1 < argc; ++i)
        if (std::string(argv[i]) == "-np") np = std::atoi(argv[i + 1]);
    std::printf("brae check %s%s\n", caseDir.c_str(), parallel ? " -parallel (multi-GPU)" : "");
    if (!isCaseDirectory(caseDir))
    {
        std::printf("  [error]   %s has no system/controlDict: not an OpenFOAM case\nverdict: CASE ERROR\n", caseDir.c_str());
        return 3;
    }
    setCaseEnvironment(caseDir);   // FOAM_CASE, as the solver will have it (argList.C:891-893)
    setExecutableFromControlDict(caseDir + "/system/controlDict");   // FOAM_EXECUTABLE, as the dispatch sets it (argList.C:895-896)
    CheckReport r;
    FoamDict controlDict;
    const BraeSolver* solver = nullptr;
    checkStep(r, "solver", [&]() {
        controlDict = readDict(caseDir + "/system/controlDict");
        const SolverDecision d = decideSolver(caseDir, controlDict);
        solver = d.row;
        // in -parallel the run is brae-mgpu's: its own mgpu-solver line below says whether it carries the application
        const std::string mode = parallel ? std::string(" (multi-GPU: brae-mgpu, its mgpu-solver line below)")
                                          : std::string(" (") + solver->exe + ", 1 GPU)";
        return std::string(solver->application) + mode + ": " + solver->what;
    });
    const std::string app = solver ? solver->application : "";
    const bool legacyFamily = (app == "simpleFoam" || app == "pimpleFoam" || app == "rhoSimpleFoam");
    const std::string mgpu = parallel ? mgpuSibling() : std::string();
    if (parallel && mgpu.empty())
        r.add("mode", "refused", "-parallel needs the multi-GPU layer, brae-mgpu, installed next to brae; this install has none");
    else if (parallel)
        r.add("mode", "ok", "multi-GPU: " + mgpu + (np > 0 ? ", " + std::to_string(np) + " ranks" : ", ranks from decomposeParDict"));
    else
        r.add("mode", "ok", "one GPU (brae -case); -parallel checks the multi-GPU layer");

    // the mesh: its patches, as the boundary file names them -- name, type and inGroups, what the solver's field reader
    // resolves each boundaryField entry against (findPatchEntry)
    struct CheckPatch
    {
        std::string              name;
        std::string              type;
        std::vector<std::string> inGroups;
        std::string              meshType;  // empty: `type`, the boundary file's own (lookupGroups)
    };
    std::vector<CheckPatch> meshPatches;
    checkStep(r, "mesh", [&]() {
        std::ifstream f(caseDir + "/constant/polyMesh/boundary");
        if (!f) throw std::runtime_error("no constant/polyMesh/boundary");
        // without its comments, which OpenFOAM's lexer drops: a comment holding a "(" before the list was taken for it
        const std::string text = stripFoamComments(std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>()));
        // the patch list: `name { ... }` entries at depth 1 of the list's parentheses, after the FoamFile header
        std::size_t i = text.find("FoamFile");
        i = (i == std::string::npos) ? 0 : text.find('}', i) + 1;
        i = text.find('(', i);
        if (i == std::string::npos) throw std::runtime_error("constant/polyMesh/boundary has no patch list");
        std::map<std::string, int> kinds;
        int n = 0;
        std::size_t k = i + 1;
        std::string word;
        bool afterSpace = true;
        while (k < text.size())
        {
            const char c = text[k];
            if (c == '{')
            {
                // the patch body, to its matching brace
                int depth = 1;
                const std::size_t open = k;
                while (++k < text.size() && depth > 0)
                {
                    if (text[k] == '{') ++depth;
                    if (text[k] == '}') --depth;
                }
                const std::string patchBody = text.substr(open, k - open);
                std::string type;
                const std::size_t t = patchBody.find("type");
                if (t != std::string::npos)
                {
                    std::istringstream ls(patchBody.substr(t + 4));
                    ls >> type;
                    while (!type.empty() && type.back() == ';') type.pop_back();
                }
                CheckPatch cp;
                cp.name = word;
                cp.type = type;
                // inGroups N(a b) or (a b)
                const std::size_t g = patchBody.find("inGroups");
                if (g != std::string::npos)
                {
                    const std::size_t lp = patchBody.find('(', g);
                    const std::size_t rp = patchBody.find(')', lp == std::string::npos ? g : lp);
                    if (lp != std::string::npos && rp != std::string::npos)
                    {
                        std::istringstream gs(patchBody.substr(lp + 1, rp - lp - 1));
                        std::string grp;
                        while (gs >> grp) cp.inGroups.push_back(grp);
                    }
                }
                meshPatches.push_back(cp);
                ++kinds[type];
                ++n;
                word.clear();
                afterSpace = true;
                continue;
            }
            if (c == ')') break;
            // a patch's name is the last token before its `{`
            if (std::isspace(static_cast<unsigned char>(c)))
            {
                afterSpace = true;
            }
            else
            {
                if (afterSpace)
                    word.clear();
                afterSpace = false;
                word += c;
            }
            ++k;
        }
        if (n == 0) throw std::runtime_error("constant/polyMesh/boundary lists no patch");
        // a group named as a patch is no group to the lookups (lookupGroups, polyBoundaryMesh.C:93-103)
        {
            const std::vector<CheckPatch> read = meshPatches;
            for (CheckPatch& cp : meshPatches) cp.inGroups = lookupGroups(read, cp);
        }
        if (kinds.count("processor"))
            throw std::runtime_error("processor patches: a decomposed mesh needs the multi-GPU layer (brae-mgpu)");
        std::string list;
        for (const auto& e : kinds) list += (list.empty() ? "" : ", ") + std::to_string(e.second) + " " + e.first;
        return std::to_string(n) + " patches (" + list + ")";
    });

    // the turbulence model, through readTurbulenceModel, as the solver's main calls it
    std::string second = "epsilon";
    DeviceSimpleControls turbCtl;   // the model as read, for the leastSquares refusal below
    bool turbRead = false;          // ...and whether it was read: the boundary step skips no field on a model it could not read
    if (legacyFamily)
    {
        checkStep(r, "turbulence", [&]() {
            const FoamDict tp = readDict(caseDir + "/constant/turbulenceProperties");
            const std::string simType = tp.wordOr("simulationType", "laminar");
            const bool allowed = (app == "pimpleFoam") ? (simType == "RAS" || simType == "LES" || simType == "laminar")
                                                       : (simType == "RAS" || simType == "laminar");
            if (!allowed) throw std::runtime_error("simulationType '" + simType + "' is not one " + app + " runs");
            DeviceSimpleControls checkCtl;
            checkCtl.caseDir = caseDir;
            checkCtl.turbulent = (simType == "RAS" || simType == "LES");
            readTurbulenceModel(tp, checkCtl, {app.c_str(), app == "rhoSimpleFoam", true});
            if (checkCtl.sst) second = "omega";
            turbCtl = checkCtl;
            turbRead = true;
            return simType + (checkCtl.modelName.empty() ? std::string() : " " + checkCtl.modelName);
        });
    }

    // fvSchemes and fvSolution, through parseFvSchemesControls, pimpleFoam's ddt reader and readLinearSolverControls
    if (legacyFamily)
    {
        checkStep(r, "fvSchemes", [&]() {
            // the turbulence model read above, which says which gradients the driver takes (parseFvSchemesControls reads
            // none of it, so the order is the drivers' in effect)
            DeviceSimpleControls checkCtl = turbCtl;
            checkCtl.caseDir = caseDir;
            parseFvSchemesControls(caseDir, checkCtl);
            if (app == "pimpleFoam" || app == "simpleFoam")
            {
                bool coupled = false;
                for (const CheckPatch& p : meshPatches)
                {
                    coupled = coupled || coupledPatchType(p.type);
                }
                // pcorr is solved by pimpleFoam's correctPhi on a moving mesh only, as gpuPimpleFoam decides it
                bool solvesPcorr = false;
                bool moving = false;
                if (app == "pimpleFoam")
                {
                    const std::string dmd = caseDir + "/constant/dynamicMeshDict";
                    moving = readMeshMotion(caseDir).active
                        || (std::filesystem::exists(dmd) && readVelocityComponentLaplacian(readDict(dmd)).active);
                    bool correctPhi = moving;
                    try
                    {
                        correctPhi = readPimpleAlgorithm(readDict(caseDir + "/system/fvSolution"), moving).correctPhi;
                    }
                    catch (const std::exception&)
                    {
                        // the fvSolution step names what is wrong there; the default stands here
                    }
                    solvesPcorr = moving && correctPhi;
                }
                DeviceDriverLeastSquares scope = deviceDriverLeastSquares(checkCtl, solvesPcorr, coupled);
                scope.movingMesh = moving;
                refuseDeviceDriverLeastSquares(caseDir, scope,
                                               app.c_str());
            }
            if (app == "pimpleFoam")
            {
                scalar oc = 1.0;
                parsePimpleDdtScheme(caseDir + "/system/fvSchemes", oc);
            }
            return std::string("every scheme is one brae implements");
        });
        checkStep(r, "fvSolution", [&]() {
            const FoamDict fvSolution = readDict(caseDir + "/system/fvSolution");
            DeviceSimpleControls checkCtl;
            checkCtl.caseDir = caseDir;
            const std::string algo = (app == "pimpleFoam") ? "PIMPLE" : "SIMPLE";
            readLinearSolverControls(fvSolution, second, checkCtl, algo);
            if (app == "pimpleFoam")
            {
                // pimpleFoam's own reads of the block come first, or its audit names the controls the run takes as unread. A
                // dynamicMeshDict only moves correctPhi's default, which is read either way.
                readPimpleAlgorithm(fvSolution, std::filesystem::exists(caseDir + "/constant/dynamicMeshDict"));
                preflightAlgorithmControls(fvSolution, "PIMPLE");
            }
            return std::string("every solver entry and the ") + algo + " controls are read";
        });
    }
    else if (solver)
    {
        r.add("fvSchemes", "notice", app + " reads its fvSchemes and fvSolution with its own reader: `brae check --setup` runs it");
    }

    // fvOptions, through readFvOptions, the reader every solver here calls: a source it cannot apply -- an unsupported type, a
    // velocityDampingConstraint with no UMax or a selection it does not implement, a zone the mesh does not have -- is refused by
    // name, as the solver refuses it at its set-up. The reader takes cell volumes and centres for a few sources' coefficients;
    // check has no geometry, so it hands arrays the size of the mesh's cells (zero centres, unit volumes), and their values are
    // not reported.
    if (legacyFamily && (std::filesystem::exists(caseDir + "/system/fvOptions") || std::filesystem::exists(caseDir + "/constant/fvOptions")))
    {
        checkStep(r, "fvOptions", [&]() {
            std::map<std::string, std::vector<label>> zones = readCellZones(caseDir + "/constant/polyMesh");
            // a case not meshed yet has no zones to look in: each zone a source names is taken as found and empty, so a zone
            // the mesh lacks is the run's refusal, not check's
            if (!std::filesystem::exists(caseDir + "/constant/polyMesh/faces") &&
                !std::filesystem::exists(caseDir + "/constant/polyMesh/faces.gz"))
            {
                const std::string p = std::filesystem::exists(caseDir + "/system/fvOptions") ? caseDir + "/system/fvOptions"
                                                                                            : caseDir + "/constant/fvOptions";
                std::vector<const FoamDict*> todo{};
                const FoamDict d = readDict(p);
                todo.push_back(&d);
                while (!todo.empty())
                {
                    const FoamDict* x = todo.back();
                    todo.pop_back();
                    for (const auto& l : x->leaves)
                        if (l.first == "cellZone" && l.second.size() == 1) zones.emplace(l.second[0], std::vector<label>{});
                    for (const auto& s : x->subs) todo.push_back(&s.second);
                }
            }
            label n = 0;
            for (const auto& z : zones)
                for (const label c : z.second)
                    n = std::max(n, c + 1);
            // the mesh's cell count, so a source on every cell or on a cellSet selects the run's cells: the owner file's
            // `nCells:` note, else the mesh read; a mesh check cannot read keeps the zones' size
            const std::string poly = caseDir + "/constant/polyMesh";
            if (std::filesystem::exists(poly + "/owner") || std::filesystem::exists(poly + "/owner.gz"))
            {
                std::ifstream f(poly + "/owner");
                std::string head(4096, '\0');
                f.read(&head[0], static_cast<std::streamsize>(head.size()));
                head.resize(static_cast<std::size_t>(f.gcount()));
                const std::size_t at = head.find("nCells:");
                if (at != std::string::npos)
                    n = std::max(n, static_cast<label>(std::atol(head.c_str() + at + 7)));
                else
                    try
                    {
                        PrimitiveMesh m;
                        m.read(poly);
                        n = std::max(n, m.nCells());
                    }
                    catch (const std::exception&) {}
            }
            const std::vector<scalar> V(static_cast<std::size_t>(n), scalar(1));
            const std::vector<vector> C(static_cast<std::size_t>(n), vector{0, 0, 0});
            const FvOptionsData fo = readFvOptions(caseDir, zones, V, n, C);
            std::vector<std::string> refused = fo.unsupported;
            // the forms the driver is not gated on, and the steady drivers' windows they do not switch (fvOptionsNotGated)
            if (app == "simpleFoam" || app == "rhoSimpleFoam" || app == "pimpleFoam")
            {
                const char* v2 = std::getenv("BRAE_SIMPLEFOAM_V2");
                const std::string driver = app == "simpleFoam" && v2 && v2[0] == '1' ? "simpleFoamV2" : app;
                const scalar start = static_cast<scalar>(resolveStartTime(caseDir, controlDict).value);
                for (const std::string& w : fvOptionsNotGated(fo, driver, app != "pimpleFoam", start,
                                                              controlDict.scalarOr("endTime", 1000)))
                    refused.push_back(w);
            }
            if (app == "rhoSimpleFoam")   // the rhoSimpleFoam drivers' refusal of a rotorDisk they do not apply
            {
                const std::string why = rotorDiskNotApplied(fo, "rhoSimpleFoam");
                if (!why.empty()) refused.push_back(why);
            }
            // and of a DarcyForchheimer porosity, which only the host mirror (BRAE_RHOSIMPLEFOAM_MIRROR=1) applies
            const char* mirrorEnv = std::getenv("BRAE_RHOSIMPLEFOAM_MIRROR");
            const std::string mirror = mirrorEnv ? mirrorEnv : "";
            if (app == "rhoSimpleFoam" && mirror != "1" && mirror != "cpu")
            {
                const std::string why = darcyForchheimerNotApplied(fo, "rhoSimpleFoam");
                if (!why.empty()) refused.push_back(why);
            }
            if (!refused.empty())
            {
                std::string all;
                for (const std::string& u : refused) all += "\n              " + u;
                throw std::runtime_error(std::to_string(refused.size()) + " fvOptions source(s) brae cannot apply:" + all);
            }
            std::string what = std::to_string(fo.count) + " source(s)";
            if (fo.vdcActive)
                what += std::string(", velocityDampingConstraint UMax ") + std::to_string(fo.vdcUMax) +
                        (fo.vdcAll ? " on every cell" : " on " + std::to_string(fo.vdcCells.size()) + " zone cells");
            return what;
        });
    }

    // MRF: simpleFoam's own set-up on the mesh and the start time's U, so check refuses what the solver refuses; on a case
    // with no mesh yet, its read alone. pimpleFoam applies none, and refuses an active zone at its setup.
    if ((app == "simpleFoam" || app == "pimpleFoam") && std::filesystem::exists(caseDir + "/constant/MRFProperties"))
    {
        checkStep(r, "MRF", [&]() {
            if (app == "pimpleFoam")
            {
                if (readMRFProperties(caseDir + "/constant").active)
                    throw std::runtime_error("constant/MRFProperties has an active zone, and pimpleFoam does not apply MRF");
                return std::string("no active zone");
            }
            const std::vector<cpu::MRF::ZoneSpec> specs = cpu::MRF::readSimpleFoamZones(caseDir + "/constant");
            if (specs.empty()) return std::string("no active zone");
            const std::string what = "one rotating zone, cellZone " + specs.front().cellZone;
            const std::string poly = caseDir + "/constant/polyMesh";
            if (!std::filesystem::exists(poly + "/owner") && !std::filesystem::exists(poly + "/owner.gz"))
                return what + "; its faces are classified once the case has a mesh";
            PrimitiveMesh m;
            m.read(poly);
            m.runMappedWallsAsWalls();
            // the patches' addressing as buildPatches gives the solver, without the geometry no check reads
            std::vector<FvPatch> patches;
            for (const PatchInfo& pi : m.patches())
            {
                FvPatch ap;
                ap.name = pi.name;
                ap.type = pi.type;
                ap.meshType = pi.meshType.empty() ? pi.type : pi.meshType;
                ap.inGroups = lookupGroups(m.patches(), pi);
                ap.start = pi.start;
                ap.size = pi.size;
                ap.faceCells.assign(m.owner().begin() + pi.start, m.owner().begin() + pi.start + pi.size);
                patches.push_back(std::move(ap));
            }
            const std::string start = resolveStartTime(caseDir, controlDict).name;
            const FieldData<vector> U = readField<vector>(caseDir + "/" + start + "/U");
            const std::vector<cpu::MRF::Zone> zones = cpu::MRF::setUpSimpleFoamZones(caseDir, m, patches, U.boundary);
            std::size_t moving = 0;
            for (const auto& f : zones.front().includedFaces) moving += f.size();
            return what + ": " + std::to_string(zones.front().cells.size()) + " cells, " + std::to_string(moving)
                   + " boundary face(s) moving with the frame";
        });
    }

    // the mesh's motion, through the reader pimpleFoam calls (solid_body_motion.cuh). check passed occDrivAerRotMesh's
    // dynamicMultiMotionSolverFvMesh, which the solver then refused at its setup: the two disagreed (2026-11-10).
    if (app == "pimpleFoam" && std::filesystem::exists(caseDir + "/constant/dynamicMeshDict"))
    {
        checkStep(r, "motion", [&]() {
            const MeshMotion mm = readMeshMotion(caseDir);
            return mm.active ? std::string("solid-body motion of cellZone ") + mm.cellZone
                             : std::string("constant/dynamicMeshDict moves nothing this reader names; --setup reads the "
                                           "solver's other motion readers");
        });
    }

    // every field's boundary conditions at the start time, through the solvers' own field reader and the factory's list
    checkStep(r, "boundary", [&]() {
        const std::string start = resolveStartTime(caseDir, controlDict).name;
        const std::string dir = caseDir + "/" + start;
        if (!std::filesystem::is_directory(dir)) throw std::runtime_error("no start directory " + dir);
        int fields = 0;
        int entries = 0;
        int unusedEntries = 0;
        int unreadFields = 0;
        std::vector<std::string> refused;
        // ONLY the turbulence fields the case's model reads. readTurbulenceFields (turbulence_setup.cuh) reads nut alone
        // under an algebraic LES model, nuTilda and nut under the Spalart-Allmaras family, k, epsilon|omega and nut under
        // a two-equation model (kOmegaSSTLM adds ReThetat and gammaInt), and none on a laminar case -- as OpenFOAM's models
        // construct theirs MUST_READ (SpalartAllmarasBase.C:316-328 nuTilda_, eddyViscosity.C:60-72 nut_; no k_ in either).
        // Check read every file in the start directory, so LES/surfaceMountedCube/fullCase (SpalartAllmarasIDDES) was
        // refused on 0/k's timeVaryingMappedFixedValue inlet, whose boundaryData holds no k: a field neither code opens.
        // Any other field is still checked.
        std::set<std::string> turbulenceRead;
        if (turbRead && turbCtl.turbulent)
        {
            if (turbCtl.les)
            {
                turbulenceRead = {"nut"};
            }
            else if (turbCtl.sa)
            {
                turbulenceRead = {"nuTilda", "nut"};
            }
            else
            {
                turbulenceRead = {"k", second, "nut"};
                if (turbCtl.lm)
                {
                    turbulenceRead.insert("ReThetat");
                    turbulenceRead.insert("gammaInt");
                }
            }
        }
        const std::set<std::string> turbulenceNames = {"k", "epsilon", "omega", "nuTilda", "nut", "ReThetat", "gammaInt",
                                                       "kl", "kt", "f", "v2", "q", "zeta"};
        for (const auto& e : std::filesystem::directory_iterator(dir))
        {
            if (!e.is_regular_file()) continue;
            const std::string path = e.path().string();
            const std::string cls = fieldClass(path);
            std::vector<std::pair<std::string, std::string>> types;
            const std::string field = e.path().filename().string();
            if (turbRead && turbulenceNames.count(field) && !turbulenceRead.count(field))
            {
                ++unreadFields;
                continue;
            }
            // ONLY the entries a mesh patch resolves to, by the solver's own rule (findPatchEntry: name, group, regex): an
            // entry no patch takes is never built, by OpenFOAM or by brae. occDrivAerStaticMesh's fields #includeEtc
            // caseDicts/setConstraintTypes, whose cyclicSlip, processor, overset ... entries check refused on a mesh that has
            // none of those patches. A patch no entry covers stops both codes -- but an empty one.
            auto resolve = [&](const auto& boundary) {
                if (meshPatches.empty())
                {
                    for (const auto& b : boundary) types.emplace_back(b.name, b.type);
                    return;
                }
                std::set<const void*> taken;
                for (const CheckPatch& mp : meshPatches)
                {
                    // an empty patch that no entry names, by its own name or a literal group, is given an empty patch
                    // field before any pattern is tried (GeometricBoundaryField.C:274-292); only another patch with no
                    // entry stops OpenFOAM (:314-336). pimpleFoam/laminar/movingCone's fields carry none for `axis`, and
                    // check refused the case its solver runs.
                    if (mp.type == "empty" && !literalPatchEntry(boundary, mp))
                    {
                        types.emplace_back(mp.name, "empty");
                        continue;
                    }
                    const auto* b = findPatchEntry(boundary, mp);
                    if (!b)
                    {
                        refused.push_back(field + " " + mp.name + ": no boundaryField entry covers this patch, where OpenFOAM "
                                          "stops: \"Cannot find patchField entry for " + (mp.type == "cyclic" ? "cyclic " : "")
                                          + mp.name + "\" "
                                          "(GeometricBoundaryField.C:313-337)");
                        continue;
                    }
                    if (taken.insert(static_cast<const void*>(b)).second) types.emplace_back(b->name, b->type);
                }
                unusedEntries += static_cast<int>(boundary.size()) - static_cast<int>(taken.size());
            };
            if (cls == "volVectorField")
                resolve(readField<vector>(path).boundary);
            else if (cls == "volScalarField")
                resolve(readField<scalar>(path).boundary);
            else
                continue;
            ++fields;
            for (const auto& t : types)
            {
                ++entries;
                const bool known = isPatchFieldTypeName(t.second);
                const bool always = listHas(patchFieldTypesAlwaysRefused(), t.second);
                // simpleFoam refuses fixedMean on p alone: it updates fixedMean on U and fanPressure per step
                // (gpuSimpleFoam.cu's refuseFrozenPerStepBC calls)
                const bool frozen = (app == "simpleFoam") && t.second == "fixedMean" && field == "p";
                // the advective pair: on U under pimpleFoam and interFoam, on p under rhoCentralFoam (rhoCentralControls.cu)
                const bool advPair = t.second == "advective" || t.second == "acousticWaveTransmissive";
                const bool advPairRun = ((app == "pimpleFoam" || app == "interFoam") && field == "U")
                                     || (app == "rhoCentralFoam" && field == "p");
                const bool advective = (advPair && !advPairRun)
                                    || ((t.second == "turbulentDigitalFilterInlet" || t.second == "turbulentDFSEMInlet"
                                         || t.second == "turbulentInlet")
                                        && ((app != "pimpleFoam" && app != "simpleFoam" && app != "rhoSimpleFoam"
                                             && app != "interFoam" && app != "rhoCentralFoam")
                                            || field != "U"))
                                    || ((t.second == "mapped" || t.second == "mappedField" || t.second == "mappedFlowRate"
                                         || t.second == "outletMappedUniformInlet" || t.second == "mappedMixed"
                                         || t.second == "mappedMixedField" || t.second == "mappedFixedInternalValue"
                                         || t.second == "mappedFixedPushedInternalValue"
                                         || t.second == "mappedVelocityFlux")
                                        && ((app != "pimpleFoam" && app != "simpleFoam" && app != "rhoSimpleFoam"
                                             && app != "interFoam" && app != "rhoCentralFoam")
                                            || field != "U"))
                                    || (t.second == "outletMappedUniformInletHeatAddition"
                                        && ((app != "rhoSimpleFoam" && app != "rhoCentralFoam") || field != "T"));
                // the wall functions DeviceSimpleSolver's closures set: built only under its three drivers (WallFunctionScope),
                // interFoam's device closure (all but nutTabulatedWallFunction) and rhoCentralFoam's compressible RAS
                // closure (all but atmEpsilonWallFunction: it runs kOmegaSST only, compressibleRAS_cpp.cu)
                const bool wallFnScoped = isDeviceSimpleWallFunction(t.second)
                                       && app != "simpleFoam" && app != "pimpleFoam" && app != "rhoSimpleFoam"
                                       && app != "interFoam"
                                       && !(app == "rhoCentralFoam" && t.second != "atmEpsilonWallFunction");
                // the thermal conditions on alphat: set at correctNut by rhoSimpleFoam's driver (DeviceSimpleSolver::
                // updateAlphatThermal) and rhoCentralFoam's compressible RAS closure (WallFunctionScope, compressibleRAS_cpp.cu)
                const bool alphatThermal = (t.second == "compressible::alphatJayatillekeWallFunction"
                                            || t.second == "convectiveHeatTransfer")
                                        && ((app != "rhoCentralFoam" && app != "rhoSimpleFoam") || field != "alphat");
                // the thermal conditions: built only where the driver recomputes them (thermalPatchesCarried)
                const bool thermal = isThermalPatchType(t.second)
                                  && ((app != "rhoSimpleFoam" && app != "rhoCentralFoam") || field != "T");
                // ...and the coupled thermal conditions on T, under rhoSimpleFoam and rhoCentralFoam, and fixedRho on rho,
                // under rhoSimpleFoam only
                const bool coupledThermal = (isThermalCouplingType(t.second)
                                             && ((app != "rhoSimpleFoam" && app != "rhoCentralFoam") || field != "T"))
                                         || (t.second == "fixedRho" && (app != "rhoSimpleFoam" || field != "rho"));
                // ...and maxwellSlipU, on U where rhoSimpleFoam's driver recomputes it or rhoCentralFoam builds its own
                const bool maxwell = t.second == "maxwellSlipU"
                                  && ((app != "rhoSimpleFoam" && app != "rhoCentralFoam") || field != "U");
                // ...and the Mach-number pair, outletMachNumberPressure on p and supersonicFreestream on U, under the same two
                const bool machPair = ((t.second == "outletMachNumberPressure" && field != "p")
                                       || (t.second == "supersonicFreestream" && field != "U")
                                       || ((t.second == "outletMachNumberPressure" || t.second == "supersonicFreestream")
                                           && app != "rhoSimpleFoam" && app != "rhoCentralFoam"));
                // ...and swirlFanVelocity, on U where its jump is formed (carriesSwirlFanVelocity)
                const bool swirl = t.second == "swirlFanVelocity"
                                && ((app != "simpleFoam" && app != "pimpleFoam" && app != "interFoam"
                                     && app != "rhoSimpleFoam")
                                    || field != "U");
                // ...and the opening baffles, on U where DeviceSimpleSolver, interFoam's device loop or
                // rhoCentralFoam's CUDA arm moves their areas (carriesActiveBaffle)
                const bool openingBaffle = (t.second == "activeBaffleVelocity"
                                           || t.second == "activePressureForceBaffleVelocity")
                                       && ((app != "simpleFoam" && app != "pimpleFoam" && app != "rhoSimpleFoam"
                                            && app != "interFoam" && app != "rhoCentralFoam")
                                           || field != "U");
                if (!known || always || frozen || advective || thermal || coupledThermal || maxwell || machPair
                    || wallFnScoped || swirl || alphatThermal || openingBaffle)
                    refused.push_back(field + " " + t.first + ": '" + t.second + "'" +
                                      (!known ? " is not a boundary condition brae implements"
                                              : always ? " is named but not implemented"
                                              : advPair ? " is ported for U under pimpleFoam and interFoam and for p under "
                                                          "rhoCentralFoam only"
                                              : advective ? " is ported for U under pimpleFoam only (the mapped family: "
                                                            "simpleFoam, pimpleFoam, rhoSimpleFoam, interFoam and rhoCentralFoam; the "
                                                            "heat-addition inlet: T under rhoSimpleFoam and rhoCentralFoam; "
                                                            "the synthetic-turbulence inlets: "
                                                            "those three, interFoam and rhoCentralFoam)"
                                              : thermal ? " is ported for T under rhoSimpleFoam and rhoCentralFoam only"
                                              : coupledThermal ? (t.second == "fixedRho"
                                                                      ? " is ported for rho under rhoSimpleFoam only"
                                                                      : " is ported for T under rhoSimpleFoam and "
                                                                        "rhoCentralFoam only")
                                              : alphatThermal ? " is ported for alphat under rhoSimpleFoam and "
                                                                "rhoCentralFoam only"
                                              : maxwell ? " is ported for U under rhoSimpleFoam and rhoCentralFoam only"
                                              : machPair ? (t.second == "outletMachNumberPressure"
                                                                ? " is ported for p under rhoSimpleFoam and rhoCentralFoam "
                                                                  "only"
                                                                : " is ported for U under rhoSimpleFoam and rhoCentralFoam "
                                                                  "only")
                                              : swirl ? " is ported for U under simpleFoam, pimpleFoam, rhoSimpleFoam and "
                                                        "interFoam only"
                                              : openingBaffle ? " is ported for U under simpleFoam, pimpleFoam, "
                                                               "rhoSimpleFoam, interFoam and rhoCentralFoam only"
                                              : wallFnScoped ? (t.second == "atmEpsilonWallFunction"
                                                                    ? " is ported under simpleFoam, pimpleFoam, "
                                                                      "rhoSimpleFoam and interFoam only"
                                                                    : " is ported under simpleFoam, pimpleFoam, "
                                                                      "rhoSimpleFoam, interFoam and rhoCentralFoam only")
                                                       : " is built once and never updated by simpleFoam"));
            }
        }
        if (!refused.empty())
        {
            std::string all;
            for (const std::string& s : refused) all += "\n              " + s;
            throw std::runtime_error(std::to_string(refused.size()) + " of " + std::to_string(entries) +
                                     " patch entries refused:" + all);
        }
        return std::to_string(fields) + " fields at time " + start + ", " + std::to_string(entries) +
               " patch entries, every type one the factory implements" +
               (unusedEntries ? " (" + std::to_string(unusedEntries) + " entries no patch takes, not built)" : std::string()) +
               (unreadFields ? " (" + std::to_string(unreadFields) + " turbulence field(s) the model does not read, not built)"
                             : std::string());
    });

    // the multi-GPU layer's own rules for the case, in its lines (brae-mgpu check: the solver, the decomposition, what the
    // distributed step refuses, a rank's memory), merged into this report
    if (parallel && !mgpu.empty())
    {
        const std::string out = captureCommand("'" + mgpu + "' check -case '" + caseDir + "'" + (np > 0 ? " -np " + std::to_string(np) : "")
                                                   + " 2>&1",
                                               true);
        std::istringstream ls(out);
        std::string line;
        int merged = 0;
        while (std::getline(ls, line))
        {
            const std::size_t a = line.find('[');
            const std::size_t b = line.find(']', a == std::string::npos ? 0 : a);
            if (a == std::string::npos || b == std::string::npos || line.compare(0, 2, "  ") != 0) continue;
            std::string verdict = line.substr(a + 1, b - a - 1);
            while (!verdict.empty() && verdict.back() == ' ') verdict.pop_back();
            std::istringstream rest(line.substr(b + 1));
            std::string topic;
            rest >> topic;
            std::string text;
            std::getline(rest, text);
            const std::size_t t0 = text.find_first_not_of(' ');
            r.add(topic, verdict, t0 == std::string::npos ? std::string() : text.substr(t0));
            ++merged;
        }
        if (merged == 0)
            r.add("mgpu", "refused", "brae-mgpu check gave no answer: " + out.substr(0, 200));
    }

    // the GPU this machine has (the check itself needs none)
    {
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0)
            r.add("GPU", "notice", "no CUDA GPU visible here: brae check needs none, brae run needs one");
        else
        {
            cudaDeviceProp p{};
            cudaGetDeviceProperties(&p, 0);
            r.add("GPU", "ok", std::to_string(n) + " x " + p.name + ", sm_" + std::to_string(p.major) + std::to_string(p.minor) + ", " +
                                   std::to_string(p.totalGlobalMem >> 30) + " GiB");
        }
    }

    // ONE GPU's memory against the case's cell count (the multi-GPU layer's own estimate a rank is in its memory line). The figures
    // are measured, not modelled (brief #15, Arrhenius 5117734, the device pool's own count): occDrivAerStaticMesh's 65,334,765
    // cells (kOmegaSST, SIMPLEC, 3.1 faces a cell) set up at a peak of 76.568 GiB, 1,258 bytes a cell, and its first step asked for
    // more than 94.6 GiB of the GH200's 95 and stopped out of memory in the momentum matrix's assembly: more than 1,555 bytes a
    // cell in the pool, with 0.6 GiB held outside it (the CUDA context and libraries: 95.000 GiB less 94.100 in use less 0.291
    // free). A lower bound, so a case past it is refused and one below it is not promised to fit. Without the 0.6 GiB the line
    // called the very case that ran out "within 20%" (94.6 of 95 GiB, Arrhenius 5121678).
    if (!parallel && app == "simpleFoam")
    {
        constexpr double setupBytesPerCell = 1258.0;
        constexpr double stepBytesPerCellAtLeast = 1555.0;
        constexpr double outsidePoolGiB = 0.6;
        std::ifstream f(caseDir + "/constant/polyMesh/owner");
        std::string head(4096, '\0');
        f.read(&head[0], static_cast<std::streamsize>(head.size()));
        head.resize(static_cast<std::size_t>(f.gcount()));
        const std::size_t at = head.find("nCells:");
        std::error_code ec;
        const auto ownerBytes = std::filesystem::file_size(caseDir + "/constant/polyMesh/owner", ec);
        // no `note "... nCells:N ..."` header (OpenFOAM's writers put one; some generated meshes have none): a mesh whose owner
        // file is under 100 MB (some 10M faces in ascii) is far below any GPU's memory, one above is not judged
        if (at == std::string::npos && !ec && ownerBytes < 100000000)
            r.add("memory", "ok", "no cell count in the owner file's header; a small mesh (owner " + std::to_string(ownerBytes / 1000000)
                                  + " MB): no estimate needed");
        else if (at == std::string::npos)
            r.add("memory", "notice", "the cell count is not in the owner file's header: no estimate");
        else
        {
            const double cells = std::atof(head.c_str() + at + 7);
            const double gib = 1073741824.0;
            const double setupGiB = cells * setupBytesPerCell / gib;
            const double stepGiB = cells * stepBytesPerCellAtLeast / gib + outsidePoolGiB;
            int n = 0;
            cudaDeviceProp p{};
            const bool gpu = cudaGetDeviceCount(&n) == cudaSuccess && n > 0 && cudaGetDeviceProperties(&p, 0) == cudaSuccess;
            const double have = gpu ? static_cast<double>(p.totalGlobalMem) / gib : 0.0;
            char t[600];
            std::snprintf(t, sizeof t, "%.0f cells: the set-up about %.1f GiB and the first step more than %.1f GiB (1,258 and more than "
                          "1,555 bytes a cell and 0.6 GiB outside the pool, measured on occDrivAerStaticMesh's 65.3M cells, kOmegaSST "
                          "SIMPLEC)%s", cells, setupGiB,
                          stepGiB, gpu ? (", this GPU has " + std::to_string(static_cast<int>(have)) + " GiB").c_str() : "");
            if (gpu && stepGiB > have)
                r.add("memory", "refused", std::string(t) + ": it does not fit on one GPU -- run it on several with -parallel");
            else if (!gpu)
                r.add("memory", "notice", std::string(t) + ": no GPU here to hold it against");
            else if (stepGiB > 0.8 * have)
                r.add("memory", "notice", std::string(t) + ": within 20% of this GPU's memory, where the step's peak is not measured");
            else
                r.add("memory", "ok", t);
        }
    }

    for (const CheckReport::Line& l : r.lines)
        std::printf("  [%-7s] %-11s %s\n", l.verdict.c_str(), l.topic.c_str(), l.text.c_str());
    int code = 0;
    if (r.any("refused"))
    {
        std::printf("verdict: REFUSED -- brae would stop on this case; nothing was run\n");
        code = 2;
    }
    else if (r.any("notice"))
    {
        std::printf("verdict: SUPPORTED WITH NOTICES -- brae runs the case and says what it runs differently\n");
        code = 1;
    }
    else
        std::printf("verdict: SUPPORTED\n");
    if (setup && code < 2 && parallel && !mgpu.empty())
    {
        // every rank of the caller's launch (`mpirun -np N brae check -case D -parallel --setup`) sets its partition up in brae-mgpu
        // and stops before the first step, saying its own GPU's memory
        std::fflush(stdout);
        setenv("BRAE_CHECK_SETUP", "1", 1);
        std::vector<std::string> args = {mgpu, "-case", caseDir};
        std::vector<char*> av;
        for (std::string& a : args) av.push_back(a.data());
        av.push_back(nullptr);
        execv(mgpu.c_str(), av.data());
        std::printf("--setup: cannot start %s\n", mgpu.c_str());
        return 2;
    }
    if (setup && code < 2 && solver)
    {
        // Only a solver path that stops before its first step under BRAE_CHECK_SETUP (check_setup.cuh) is handed the case: any
        // other would ignore the variable and RUN it. simpleFoamV2 and rhoSimpleFoam's mirror are such paths, and interFoam.
        static const std::vector<std::string> stops = {"simpleFoam", "pimpleFoam", "rhoSimpleFoam"};
        const char* v2 = std::getenv("BRAE_SIMPLEFOAM_V2");
        const char* mirror = std::getenv("BRAE_RHOSIMPLEFOAM_MIRROR");
        if (!listHas(stops, app) || (app == "simpleFoam" && v2 && *v2 && std::string(v2) != "0")
            || (app == "rhoSimpleFoam" && mirror && *mirror))
        {
            std::printf("--setup: not run: %s on this path does not stop before its first step yet, so setting it up would "
                        "run it\n", app.c_str());
            return code;
        }
        // the solver's own setup, to the first step: every conditional refusal and the device memory
        std::fflush(stdout);
        setenv("BRAE_CHECK_SETUP", "1", 1);
        std::vector<std::string> args = {"-case", caseDir};
        std::istringstream la(solver->launchArgs);
        std::string w;
        while (la >> w) args.push_back(w);
        if (selfExecutableName() == solver->exe) return -1;   // this binary sets the case up: main carries on
        execSibling(solver->exe, args, "check --setup -> " + std::string(solver->exe), std::string("cases using ") + app);
    }
    return code;
}

}  // namespace cli
}  // namespace brae
