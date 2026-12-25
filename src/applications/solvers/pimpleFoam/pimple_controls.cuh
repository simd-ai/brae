#pragma once
// pimpleFoam's ddtSchemes.default and its fvSolution PIMPLE block, each read by one function that the run (gpuPimpleFoam.cu) and
// `brae check` both call, so that check's audit of the block (preflightAlgorithmControls) sees the reads the run makes; with the
// ddt names it takes for `brae capabilities`.
#include "device_ddt.cuh"
#include "foam_dict.cuh"
#include "scheme_parse.cuh"   // namedDdtEntriesOffDefault
#include <algorithm>
#include <cctype>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

namespace brae {

// the ddtSchemes.default words parsePimpleDdtScheme takes
inline const std::vector<std::string>& pimpleDdtSchemeNames()
{
    static const std::vector<std::string> n = {"Euler", "backward", "CrankNicolson [<ocCoeff>]", "bounded Euler"};
    return n;
}

// fvSchemes holds multi-token scheme values + $-vars (not a plain key/value dict), so text-parse ddtSchemes.default.
inline DdtScheme parsePimpleDdtScheme(const std::string& fvSchemesPath, scalar& ocCoeff)
{
    ocCoeff = 1.0;                                    // CrankNicolson off-centring; default = pure CN (1)
    // pimpleFoam runs every ddt term on `default`. A `ddt(U)`, `ddt(k)`, ... entry (or a regex one) with another scheme is
    // one OpenFOAM would run that term on (schemesLookupDetail.C:76-89): it was read past, and the term ran on the default
    // with nothing said. Refused by name. An entry equal to the default changes nothing and is accepted
    const std::string suffix = "/system/fvSchemes";
    const std::string caseDir = fvSchemesPath.size() > suffix.size()
                             && fvSchemesPath.compare(fvSchemesPath.size() - suffix.size(), suffix.size(), suffix) == 0
                              ? fvSchemesPath.substr(0, fvSchemesPath.size() - suffix.size())
                              : std::string();
    {
        if (!caseDir.empty())
        {
            const std::vector<std::string> off = namedDdtEntriesOffDefault(caseDir);
            if (!off.empty())
            {
                std::string names;
                for (const std::string& o : off)
                {
                    names += (names.empty() ? "`" : ", `") + o + "`";
                }
                throw std::runtime_error("fvSchemes ddtSchemes " + names + ": a ddt term's own entry, other than the "
                                         "default. OpenFOAM runs that term on it (schemesLookupDetail.C:76-89); pimpleFoam "
                                         "runs every ddt term on `default`, so it is refused rather than run on the default.");
            }
        }
    }
    // CONTROL BRAE_CONTROL_PIMPLE_DDT_TEXT_SCAN=1: the file as written, its first ddtSchemes, the first `default` after it,
    // and a coefficient that is not a number read as 1. Else as the other readers take the file (readFvSchemesText)
    std::vector<std::string> t;
    if (caseDir.empty() || schemeControlOn("BRAE_CONTROL_PIMPLE_DDT_TEXT_SCAN",
                                           "ddtSchemes.default is read from the raw text's first block, any psi taken"))
    {
        std::ifstream f(fvSchemesPath);
        if (!f) throw std::runtime_error("cannot read " + fvSchemesPath);
        const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        const std::size_t blk = text.find("ddtSchemes");
        if (blk == std::string::npos)
            throw std::runtime_error("fvSchemes has no ddtSchemes block (transient pimpleFoam needs Euler|backward).");
        std::size_t d = text.find("default", blk);
        if (d == std::string::npos) throw std::runtime_error("fvSchemes ddtSchemes has no 'default' entry.");
        std::istringstream in(text.substr(d + 7, text.find(';', d) - d - 7));
        for (std::string x; in >> x; ) t.push_back(x);
        if (t.size() > 1 && t[0] == "CrankNicolson")
        {
            try { ocCoeff = std::stod(t[1]); } catch (...) {}
            t.resize(1);
        }
    }
    else
    {
        // the merged ddtSchemes `default`, as schemesLookup reads it (comments gone, repeated blocks merged)
        const std::string blk = fvSchemesBlock(readFvSchemesText(caseDir), "ddtSchemes");
        if (blk.empty())
            throw std::runtime_error("fvSchemes has no ddtSchemes block (transient pimpleFoam needs Euler|backward).");
        const FvSchemeEntry d = fvSchemeEntryNamed(fvSchemesStatementsOf(blk), "default");
        if (!d.found) throw std::runtime_error("fvSchemes ddtSchemes has no 'default' entry.");
        std::istringstream in(d.value);
        for (std::string x; in >> x; ) t.push_back(x);
    }
    t.resize(std::max<std::size_t>(t.size(), 2));
    const std::string w = t[0];
    if (w == "steadyState")
        throw std::runtime_error("fvSchemes ddtSchemes.default = steadyState -> use the steady solver 'brae'.");
    if (w == "bounded")
    {
        // OpenFOAM's boundedDdtScheme wraps the scheme it names and subtracts fvm::Sp(fvc::ddt(one)), which is zero for this
        // incompressible solver: `bounded Euler` is Euler. The word after `bounded` was not read, so `bounded backward` ran
        // Euler under its name; any scheme but Euler after it is refused now.
        const std::string inner = t[1];
        if (inner != "Euler")
            throw std::runtime_error("fvSchemes ddtSchemes.default 'bounded " + inner + "': only 'bounded Euler' is implemented "
                                     "(it is Euler for this incompressible solver); refused rather than run Euler under its name.");
        return DdtScheme::Euler;
    }
    if (w == "backward") return DdtScheme::backward;
    if (w == "Euler")    return DdtScheme::Euler;
    if (w == "CrankNicolson")
    {
        if (t.size() > 2 || !t[1].empty())
        {
            // CrankNicolsonDdtScheme.C:298-321: a number is the coefficient, in [0, 1]; else a Function1 `ocCoeff`
            const std::string& oc = t[1];
            char* e = nullptr;
            const double v = std::strtod(oc.c_str(), &e);
            if (oc.empty() || !std::strchr("0123456789+-.", oc[0]) || *e != '\0')
                throw std::runtime_error("fvSchemes ddtSchemes.default `CrankNicolson " + oc + "...`: OpenFOAM reads a "
                                         "coefficient that is not a number as a Function1 `ocCoeff`, which may vary in time "
                                         "(CrankNicolsonDdtScheme.C:317-322); pimpleFoam runs a constant one, so it is refused.");
            if (v < 0 || v > 1)
                throw std::runtime_error("fvSchemes ddtSchemes.default: Off-centreing coefficient = " + foamScalarName(v)
                                         + " should be >= 0 and <= 1 (CrankNicolsonDdtScheme.C:303-309)");
            ocCoeff = v;
        }
        else if (!caseDir.empty() && !std::getenv("BRAE_CONTROL_PIMPLE_DDT_TEXT_SCAN"))
        {
            throw std::runtime_error("fvSchemes ddtSchemes.default `CrankNicolson` with no off-centring coefficient: OpenFOAM's "
                                     "read of one stops there (attempt to read beyond EOF, CrankNicolsonDdtScheme.C:298); "
                                     "refused rather than run as CrankNicolson 1.");
        }
        return DdtScheme::CrankNicolson;
    }
    throw std::runtime_error("fvSchemes ddtSchemes.default '" + w + "' unsupported (Euler|backward|CrankNicolson|steadyState).");
}

// The fvSolution PIMPLE controls pimpleFoam runs, each with OpenFOAM's default (pimpleControl::read, createDyMControls.H). Read
// together, before preflightAlgorithmControls names what is left. pRefCell and pRefValue are not here: they are read only where the
// pressure needs a reference, where OpenFOAM's setRefCell reads them, and the audit treats them as conditional.
struct PimpleAlgorithm
{
    struct ResidualControl
    {
        std::string field;
        scalar absTol;
        scalar relTol;
    };
    int nOuter = 1;
    int nCorr = 1;
    int nNonOrth = 0;
    bool ddtCorr = true;
    bool momentumPredictor = true;
    bool turbOnFinalIterOnly = true;
    bool solveFlow = true;
    bool simpleRho = false;
    bool moveMeshOuterCorrectors = false;
    bool correctPhi = false;
    std::vector<ResidualControl> residualControl;
};

// `dynamicMesh`: a motion solver is active. correctPhi's default is mesh.dynamic() (createDyMControls.H), and it is applied only
// on a moving mesh.
//
// READ ONCE, where OpenFOAM v2412 re-reads. The run calls this once, before its first time step (gpuPimpleFoam.cu), and holds what
// it returns. OpenFOAM reads the block again at every outer corrector: pimpleControl::loop() starts with read() (pimpleControl.C:200-
// 202), which takes nNonOrthogonalCorrectors, momentumPredictor and residualControl (solutionControl.C:41-117) and solveFlow,
// nOuterCorrectors, nCorrectors, SIMPLErho, turbOnFinalIterOnly, finalOnLastPimpleIterOnly and ddtCorr (pimpleControl.C:41-58)
// from mesh.solutionDict() (solutionControl.C:300-303); readDyMControls.H takes correctPhi and moveMeshOuterCorrectors again at
// every time step (pimpleFoam.C:124). A residualControl entry already held keeps its stored reference and takes the file's
// tolerance and relTol, a new one is appended, and one removed from the file is kept (solutionControl.C:60-117). The dictionary
// itself changes only when its file does and the case sets runTimeModifiable (default false, Time.C:467; TimeIO.C:423): fvSolution
// is READ_MODIFIED and watched (solution.C:190-199, regIOobject.C:297-302), and Time::run() re-reads a modified file at the top of
// every time step (Time.C:815, TimeIO.C:462-505). So with fvSolution unchanged during the run both codes run the same controls; an
// edit made during the run reaches OpenFOAM from its next time step and never reaches brae, which does not re-read
// (runTimeModifiable is not acted on, and dict_audit.cuh does not report it).
inline PimpleAlgorithm readPimpleAlgorithm(
    const FoamDict& fvSolution,
    bool dynamicMesh)
{
    PimpleAlgorithm a;
    const FoamDict* pimple = fvSolution.subDict("PIMPLE");
    if (!pimple)
    {
        a.correctPhi = dynamicMesh;
        return a;
    }
    // each read as getOrDefault<bool> reads it, through Foam::Switch (Switch.C:87-137, :223-241)
    // CONTROL BRAE_CONTROL_PIMPLE_SWITCH_HAND=1: every word but no, false, off and 0 read as on
    const bool hand = schemeControlOn("BRAE_CONTROL_PIMPLE_SWITCH_HAND",
                                      "PIMPLE switches read as on unless no, false, off or 0");
    auto yes = [&](const char* key, bool def)
    {
        if (!hand) return pimple->switchOr(key, def);
        const std::string v = pimple->wordOr(key, def ? "yes" : "no");
        return !(v == "no" || v == "false" || v == "off" || v == "0");
    };
    a.nOuter = std::max(1, pimple->intOr("nOuterCorrectors", 1));
    a.nCorr = std::max(1, pimple->intOr("nCorrectors", 1));
    // CONTROL BRAE_CONTROL_NCORRECTORS_ALIAS=1: `nCOrrectors` read as nCorrectors, over it -- the alias OpenFOAM does not make
    // (tests/pimple_ncorrectors_typo_vs_openfoam.sh)
    if (std::getenv("BRAE_CONTROL_NCORRECTORS_ALIAS") != nullptr && pimple->found("nCOrrectors"))
    {
        a.nCorr = std::max(1, pimple->intOr("nCOrrectors", 1));
    }
    // OF pimpleControl.C:55, default true. pEqn.H guards the whole fvc::ddtCorr term with it.
    a.ddtCorr = yes("ddtCorr", true);
    a.nNonOrth = pimple->intOr("nNonOrthogonalCorrectors", 0);
    // OF assembles UEqn either way (rAU/HbyA come from it) and only skips the SOLVE. Default true, as pimpleControl's.
    a.momentumPredictor = yes("momentumPredictor", true);
    // the PIMPLE loop contract (OF pimpleControl::read): turbOnFinalIterOnly TRUE, solveFlow TRUE, SIMPLErho FALSE
    a.turbOnFinalIterOnly = yes("turbOnFinalIterOnly", true);
    a.solveFlow = yes("solveFlow", true);
    a.simpleRho = yes("SIMPLErho", false);
    a.moveMeshOuterCorrectors = yes("moveMeshOuterCorrectors", false);
    // residualControl: outer-loop convergence, read as solutionControl::read(false) reads it (solutionControl.C:54-115): every
    // entry a dictionary (else "Residual data for <name> must be specified as a dictionary"), whose `tolerance` and `relTol`
    // are both required (dictionary::get)
    if (const FoamDict* rc = pimple->subDict("residualControl"))
    {
        if (!rc->leaves.empty())
            throw std::runtime_error("PIMPLE/residualControl: residual data for " + rc->leaves.front().first
                                     + " must be specified as a dictionary (OpenFOAM solutionControl.C:84-90)");
        for (const auto& e : rc->subs)
        {
            // the entry is read here, by its name (its tolerance and relTol below), and is marked so: the unread-entry audit
            // (dict_audit.cuh) named every entry "whole sub-dictionary never read". A key of the entry other than those two is
            // still named, as it should be: OpenFOAM does not read it either (solutionControl.C:79-81)
            rc->queried.insert(e.first);
            for (const char* key : {"tolerance", "relTol"})
            {
                if (!e.second.found(key))
                    throw std::runtime_error("PIMPLE/residualControl/" + e.first + ": entry '" + key
                                             + "' not found (OpenFOAM reads it with get<scalar>, solutionControl.C:80-81)");
            }
            a.residualControl.push_back({e.first, e.second.scalarOr("tolerance", 0.0), e.second.scalarOr("relTol", 0.0)});
        }
    }
    // READ WHATEVER THE MESH, used only when it changes: createDyMControls.H:4-7 reads it as
    // pimple.dict().getOrDefault("correctPhi", mesh.dynamic()), and pimpleFoam.C:148-160 acts on it only under
    // mesh.changing(). Read only on a dynamic mesh, the entry on a static one went unread and the dictionary audit refused the
    // case (pimpleFoam/laminar/mixerVesselAMI2D staged with staticFvMesh, Arrhenius 5960836), which OpenFOAM runs. CONTROL
    // BRAE_CONTROL_CORRECTPHI_STATIC_UNREAD=1: read on a dynamic mesh only, as before.
    static const bool unreadControl = std::getenv("BRAE_CONTROL_CORRECTPHI_STATIC_UNREAD") != nullptr;
    const bool correctPhiEntry = (dynamicMesh || !unreadControl) && yes("correctPhi", dynamicMesh);
    a.correctPhi = dynamicMesh && correctPhiEntry;
    return a;
}

}  // namespace brae
