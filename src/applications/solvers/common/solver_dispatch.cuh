#pragma once
#include "io_precision.cuh"   // setIOPrecision: OF ties every Info line to writePrecision
#include "brae_notice.cuh"
// Which brae solver owns a case -- the one place that maps an OpenFOAM case to a brae executable.
//
// `brae` is the single command a user types; the case itself names the solver it wants, in controlDict's
// `application` entry, exactly as OpenFOAM does. This header holds that registry: one row per solver brae
// implements. Adding a solver (rhoSimpleFoam, potentialFoam, ...) is one row plus its executable -- no new
// branching in the drivers.
//
// Selection, in order:
//   1. controlDict `application` names a registered solver -> that solver runs it (in-process if it IS this
//      executable, otherwise exec the sibling binary with the same argv).
//   2. controlDict `application` names something brae does not implement -> stop and say so, listing what brae
//      does have. brae never guesses a solver: a wrong one is a silently wrong answer.
//   3. controlDict has no `application` (hand-written cases) -> fall back to the case's fvSchemes ddtSchemes,
//      which still says steady (steadyState) or transient, and pick the registered solver of that kind.
// A case whose `application` disagrees with its ddtSchemes (application simpleFoam + Euler, say) is a case
// error, not something to paper over, so that stops too.
#include "foam_dict.cuh"   // readDict, readFileExpanded
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>   // getenv/setenv: the one-hand-over-per-run guard
#include <cstring>
#include <filesystem>
#include <fstream>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>   // execv/execvp: hand the case to the solver that owns it

namespace brae {

struct BraeSolver
{
    const char* application;   // OF controlDict `application` this row claims
    const char* exe;           // brae executable that runs it
    bool        transient;     // marches in time (ddtSchemes.default != steadyState)
    const char* what;          // one-line description, shown when a case asks for a solver brae lacks
    // Arguments the launcher ADDS when it hands a case over, "" for none. interFoam's executable holds two
    // time loops -- the host reference its gates compare with OpenFOAM, and the GPU one -- and takes the GPU
    // one by name (`-device`). `brae` is the GPU command, so its hand-over asks for it. FOUND 2026-10-08 by
    // running `brae` on laminar/damBreak: the row was there, the case was handed over, and it ran on the CPU.
    const char* launchArgs;
};

// The registry. Every row has the same shape, including the steady one: `brae` is the launcher AND the steady
// solver's executable, which is a fact about today's build, not a rule the dispatcher should know. It finds out
// by comparing the chosen row's executable with the binary that is actually running (selfExecutableName below)
// -- so the steady case costs no extra process, and the day the steady solver moves into its own binary, only
// this table changes.
inline const std::vector<BraeSolver>& braeSolvers()
{
    static const std::vector<BraeSolver> reg = {
        {"simpleFoam", "brae",            false, "steady incompressible, RAS/laminar", ""},
        {"pimpleFoam", "brae_pimpleFoam", true,  "transient incompressible, URANS/DES/LES/laminar", ""},
        {"rhoSimpleFoam", "brae_rhoSimpleFoam", false, "steady compressible (subsonic, laminar, perfectGas+hConst)", ""},
        {"interFoam", "brae_interFoam", true,
         "transient two-phase VoF, laminar/RAS/LES; moving and refining meshes, waves", "-device"},
        {"rhoCentralFoam", "brae_rhoCentralFoam", true,
         "EXPERIMENTAL transient density-based compressible (Kurganov/Tadmor); inviscid, laminar or "
         "kOmegaSST, Euler or LTS, static or velocityComponentLaplacian motion, single GPU", ""},
    };
    return reg;
}

// Filename of the running binary, "" if it cannot be determined (then nothing matches and the chosen solver is
// exec'd, which is the safe direction -- the loop guard in execSolver catches a misconfiguration).
inline std::string selfExecutableName()
{
    std::error_code ec;
    const std::filesystem::path self = std::filesystem::read_symlink("/proc/self/exe", ec);
    return ec ? std::string() : self.filename().string();
}

// ddtSchemes.default in system/fvSchemes, its repeated blocks merged; "" if the case has no readable ddtSchemes block.
// Read from the text's top-level block, so a sub-dictionary's ddtSchemes or `default` is not the file's.
inline std::string readDdtSchemeWord(const std::string& fvSchemesPath)
{
    std::string text;
    try { text = readFvSchemesMerged(fvSchemesPath); } catch (...) { return ""; }
    const std::vector<std::string> blk = topLevelBlocks(text, "ddtSchemes");
    if (blk.empty()) return "";
    for (const auto& st : topLevelStatements(blk.front()))
    {
        if (st.first == "default" || st.first == "\"default\"")
        {
            if (statementIsDictionary(st.second))
            {
                throw schemeDictionaryRefusal("ddtSchemes", st.first);
            }
            return st.second.substr(0, st.second.find(' '));
        }
    }
    return "";
}

// The solvers brae has, formatted for an error message.
inline std::string braeSolverList()
{
    std::string s;
    for (const BraeSolver& e : braeSolvers())
    {
        s += "\n    ";
        s += e.application;
        s.append(std::max<std::size_t>(1, 16 - std::strlen(e.application)), ' ');
        s += e.what;
    }
    return s;
}

// Replace this process with a sibling brae executable, forwarding `args` as its argv[1..]. Prefers the binary
// next to this one, so a build tree runs its own components and an install runs the installed set; falls back to
// PATH. Never returns on success. This is the ONE exec path in brae -- solver hand-over and the `brae node`
// subcommand both come through here.
[[noreturn]] inline void execSibling(const std::string& exe, const std::vector<std::string>& args,
                                     const std::string& message, const std::string& target)
{
    // One hand-over per run. A second one means a renamed binary or a table pointing at the wrong executable, so
    // stop with something readable instead of forking forever.
    if (const char* from = std::getenv("BRAE_DISPATCHED_FROM"))
        throw std::runtime_error(
            std::string("dispatch loop: already handed over to '") + from + "' and now asked for '" + exe +
            "'. Check that " + exe + " is the binary that was meant.");
    setenv("BRAE_DISPATCHED_FROM", exe.c_str(), 1);

    std::string path = exe;
    std::error_code ec;
    const std::filesystem::path self = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (!ec)
    {
        const std::filesystem::path sibling = self.parent_path() / exe;
        if (std::filesystem::exists(sibling, ec)) path = sibling.string();
    }
    std::fprintf(stderr, "brae: %s\n", message.c_str());
    std::vector<char*> av;
    av.push_back(const_cast<char*>(path.c_str()));
    for (const std::string& a : args) av.push_back(const_cast<char*>(a.c_str()));
    av.push_back(nullptr);
    execv(path.c_str(), av.data());   // the sibling/installed path
    execvp(exe.c_str(), av.data());   // else whatever is on PATH
    throw std::runtime_error(
        "cannot start '" + exe + "', which brae needs for " + target +
        ". Build it with: cmake --build build --target " + exe);
}

// Hand the case to the solver that owns it, forwarding argv unchanged (every driver takes `-case <dir>` and a
// positional case dir).
[[noreturn]] inline void execSolver(const BraeSolver& s, int argc, char** argv, const std::string& why)
{
    std::vector<std::string> args;
    for (int i = 1; i < argc; ++i) args.emplace_back(argv[i]);
    // the row's own arguments, each once: a user who typed one already is not handed it twice
    std::string added;
    {
        const std::string all = s.launchArgs;
        std::size_t at = 0;
        while (at < all.size())
        {
            const std::size_t end = std::min(all.find(' ', at), all.size());
            const std::string one = all.substr(at, end - at);
            at = end + 1;
            if (one.empty())
            {
                continue;
            }
            if (std::find(args.begin(), args.end(), one) == args.end())
            {
                args.push_back(one);
            }
            added += " " + one;
        }
    }
    execSibling(s.exe, args,
                why + " -> " + s.application + " (" + s.exe + added + ")",
                std::string("cases using ") + s.application);
}

// Which solver a case runs, and why, from its controlDict `application` and ddtSchemes.default; throws when brae has no such
// solver or the two contradict each other. Shared by the run (dispatchSolver) and `brae check`, so both decide alike.
struct SolverDecision
{
    const BraeSolver* row = nullptr;
    std::string why;
};

// the solver's name, which a dictionary's `${_${FOAM_EXECUTABLE}}` reads: OpenFOAM's argList sets it unless the
// environment has one (argList.C:895-896)
inline void setExecutableEnvironment(const std::string& application)
{
    if (!application.empty())
    {
        setenv("FOAM_EXECUTABLE", application.c_str(), 0);
    }
}

// controlDict's `application` word, taken from its text before its entries are read, which may name
// `${FOAM_EXECUTABLE}`. CONTROL BRAE_CONTROL_DISPATCH_EXECUTABLE_LATE=1: left unset for that read, as before
inline void setExecutableFromControlDict(const std::string& path)
{
    if (dictControl("BRAE_CONTROL_DISPATCH_EXECUTABLE_LATE", "FOAM_EXECUTABLE is unset for controlDict's first read"))
    {
        return;
    }
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    static const std::regex re("(^|[\\n;{}])[ \\t]*application[ \\t]+([A-Za-z0-9_.+-]+)[ \\t]*;");
    const std::string t = stripFoamComments(ss.str());
    std::smatch m;
    if (std::regex_search(t, m, re))
    {
        setExecutableEnvironment(m[2].str());
    }
}

// A top-level `select <name>` in fvSchemes or fvSolution: OpenFOAM then reads that sub-dictionary in place of the top
// level (schemesLookup.C:105-112, solution.C:149-158); every brae reader reads the top level. Refused, for every solver.
// CONTROL BRAE_CONTROL_SELECT_UNREAD=1 (refuseSelectedDictionary's): the top level read, as before
inline void refuseSelectedDictionaries(const std::string& caseDir)
{
    if (dictControl("BRAE_CONTROL_SELECT_UNREAD", "fvSchemes' and fvSolution's `select` is not read"))
    {
        return;
    }
    for (const char* f : {"fvSchemes", "fvSolution"})
    {
        const std::string path = caseDir + "/system/" + f;
        if (!std::filesystem::exists(path)) continue;
        FoamDict d;
        try { d = readDict(path); }
        catch (const std::exception& e)
        {
            // the reader's own refusal of the top level's `select` (refuseSelectedDictionary) is this one, said now
            if (std::string(e.what()).find("the top level's `select` names") != std::string::npos) throw;
            continue;   // unreadable: the solver's own reader reports it
        }
        for (const auto& lv : d.leaves)
        {
            if (lv.first != "select") continue;
            const std::string name = lv.second.empty() ? std::string() : lv.second.front();
            throw std::runtime_error(
                "system/" + std::string(f) + " has `select " + name + "`: OpenFOAM then reads " + f + " from its `" + name
                + "` sub-dictionary in place of the top level (" + (std::string(f) == "fvSchemes"
                ? "schemesLookup.C:105-112" : "solution.C:149-158") + "); brae reads the top level only. Refused rather "
                "than run the top level's settings.");
        }
    }
}

inline SolverDecision decideSolver(const std::string& caseDir, const FoamDict& controlDict)
{
    refuseSelectedDictionaries(caseDir);
    SolverDecision out;
    const std::string application = controlDict.wordHeadOr("application", "");
    setExecutableEnvironment(application);
    const std::string ddt = readDdtSchemeWord(caseDir + "/system/fvSchemes");
    const bool transientCase = !ddt.empty() && ddt != "steadyState";

    const BraeSolver* chosen = nullptr;
    std::string& why = out.why;
    if (!application.empty())
    {
        for (const BraeSolver& e : braeSolvers())
            if (application == e.application) chosen = &e;
        if (!chosen)
            throw std::runtime_error(
                "controlDict application '" + application + "' is not a solver brae implements yet."
                "\n  brae runs:" + braeSolverList() +
                "\n  brae stops rather than run a case with the wrong solver.");
        // The case names a solver but its ddtSchemes says the other thing -- one of the two is wrong, and
        // guessing which would silently produce the wrong answer.
        // A STEADY solver with a transient ddtSchemes entry is NOT an error in OpenFOAM. simpleFoam's
        // UEqn has no ddt term --
        //     fvm::div(phi, U) + MRF.DDt(U) + turbulence->divDevSigma(U) == fvOptions(U)
        // -- but its turbulence model's equations do (fvm::ddt(alpha, rho, k), kEpsilon.C:254, 275): under Euler they
        // are pseudo-transient with the solver's deltaT. OF's OWN squareBend tutorial ships `application simpleFoam`
        // with `ddtSchemes { default Euler; }`. The steady drivers decide what they carry: simpleFoam takes Euler in
        // the turbulence equations and refuses any other scheme (gpuSimpleFoam.cu); the notice says where it goes.
        if (!ddt.empty() && chosen->transient != transientCase && !chosen->transient)
        {
            noticeIgnored("fvSchemes/ddtSchemes.default",
                          "'" + ddt + "' on the steady solver '" + application + "': the momentum equation has no "
                          "ddt; the turbulence equations take it where the driver carries it (simpleFoam: Euler), "
                          "and the driver refuses it where it does not.");
        }
        // The reverse IS an error: a transient solver with steadyState would silently drop the time
        // derivative, which is a different equation rather than an unused entry.
        else if (!ddt.empty() && chosen->transient != transientCase)
            throw std::runtime_error(
                "controlDict application '" + application + "' is transient, but fvSchemes "
                "ddtSchemes.default is '" + ddt + "'. A transient solver needs "
                "Euler|backward|CrankNicolson; steadyState would drop the time derivative entirely.");
        why = "controlDict application " + application;
    }
    else
    {
        // No `application` entry: the ddt scheme still says steady or transient, so pick that kind of solver.
        for (const BraeSolver& e : braeSolvers())
            if (e.transient == transientCase) { chosen = &e; break; }
        if (!chosen)
            throw std::runtime_error(
                "system/controlDict has no `application` entry and fvSchemes ddtSchemes.default '" + ddt +
                "' matches no brae solver."
                "\n  brae runs:" + braeSolverList());
        why = "no controlDict application, ddtSchemes.default = " + (ddt.empty() ? std::string("(none)") : ddt);
    }

    setExecutableEnvironment(chosen->application);
    out.row = chosen;
    return out;
}

// Route the case to its solver. Returns only when the running binary IS the chosen solver; otherwise it has
// already exec'd the right one, or thrown because brae does not have it.
inline void dispatchSolver(const std::string& caseDir, int argc, char** argv)
{
    setExecutableFromControlDict(caseDir + "/system/controlDict");
    const FoamDict controlDict = readDict(caseDir + "/system/controlDict");
    // OF: Time::readDict -> IOstream::defaultPrecision(writePrecision) -> Sout, which is what Info
    // writes through (TimeIO.C:375-383). Set here because every driver reaches the case through this
    // function, so the one entry cannot be honoured by one arm and dropped by another.
    setIOPrecision(controlDict.intOr("writePrecision", 6));
    const SolverDecision decision = decideSolver(caseDir, controlDict);
    if (selfExecutableName() == decision.row->exe) return;   // already the right binary: solve in this process
    execSolver(*decision.row, argc, argv, decision.why);       // does not return
}

}  // namespace brae
