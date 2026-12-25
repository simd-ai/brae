// DISPATCH for the rebuilt simpleFoam -- see simpleFoamV2.cuh for why the guard exists.
#include "io_precision.cuh"   // setIOPrecision: OF ties every Info line to writePrecision
#include "bound_report.cuh"   // printBounding: Foam::bound's message, shared with the other drivers
#include "linear_solver_setup.cuh"   // turbPreconFor: the ONE rule for the turbulence preconditioner
#include "simpleFoamV2.cuh"
#include "simpleFoam.cuh"
#include "createFields_cpp.cuh"
#include "frozen_bc_guard.cuh"
#include "simpleControl_cpp.cuh"
#include "linearViscousStress_cpp.cuh"
#include "primitive_mesh.cuh"
#include "fv_geometry.cuh"
#include "fv_patch.cuh"
#include "solution_directions.cuh"
#include "start_time.cuh"     // OF Time::setControls startFrom (Time.C:146-193)
#include "write_control.cuh"  // OF Time::timeName (Time.C:721-728)   // polyMesh::solutionD(): which U components OpenFOAM solves
#include "geometric_field.cuh"
#include "foam_field_reader.cuh"
#include "foam_field_writer.cuh"
#include "foam_dict.cuh"
#include "scheme_parse.cuh"   // readFvSchemesText: fusedGauss -> Gauss
#include "fvc.cuh"
#include "device_mesh.cuh"
#include "device_dilu.cuh"
#include "device_scalar_transport.cuh"   // turbPrecon(): the transported scalars' preconditioner
#include "device_boundary.cuh"
#include "device_kepsilon.cuh"
#include "device_blas.cuh"        // deviceCopy -- the nutLowRe wall zeroing keeps the other faces
#include "turbulence_setup.cuh"   // selectNutWall: the nut wall function the 0/nut BC chooses
#include "device_komega_sst.cuh"    // deviceKOmegaSSTCorrect building blocks + KOmegaSSTCoeffs
#include "komega_sst_coeffs.cuh"
#include "kOmegaSSTLM_cpp.cuh"   // the _cpp reference this port was gated against
#include "realizableKE_cpp.cuh"   // RealizableKECoeffs + readRealizableKECoeffs
#include "SpalartAllmaras_cpp.cuh"
#include "spalart_coeffs.cuh"
#include "MRF_cpp.cuh"
#include "device_MRF.cuh"
#include "mrf_read.cuh"          // readCellZones
#include "fv_options.cuh"        // readFvOptions -> RotorDiskParams
#include "rotor_disk.cuh"
#include "memory_probe.cuh"   // BRAE_MEMORY_PROBE: memory at fixed iterations, host_smoother_memory's reading
#include "fvOptions_cpp.cuh"       // the fvOptions framework + explicitPorositySource    // readKOmegaSSTCoeffs (RAS.kOmegaSSTCoeffs, OF defaults when absent)
#include "cell_wall_dist.cuh"       // cellWallDist: kOmegaSST's F1/F2 need y at every CELL, not just walls
#include "near_wall_dist.cuh"
#include "solver_dispatch.cuh"   // readDdtSchemeWord: the same steady/transient test the dispatcher uses

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <filesystem>
#include <regex>
#include <cmath>
#include <cstring>
#include <sstream>
#include <stdexcept>

// nuEff refresh kernels (see the turbulence hook): the same arithmetic the host loop did, on the device.
constexpr int NUEFF_TPB = 256;
inline int nuEffBlocks(int n) { return (n + NUEFF_TPB - 1) / NUEFF_TPB; }
__global__ void nuEffCellK(int n, brae::scalar nu, const brae::scalar* __restrict__ nut, brae::scalar* __restrict__ out)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c < n) out[c] = nu + nut[c];
}
__global__ void nuEffBndK(int nBnd, int nHave, brae::scalar nu, const brae::scalar* __restrict__ nutB, brae::scalar* __restrict__ out)
{
    const int j = blockIdx.x*blockDim.x + threadIdx.x;
    if (j < nBnd) out[j] = (j < nHave) ? nu + nutB[j] : nu;
}

namespace brae {
namespace gpu {

namespace {

bool fileExists(const std::string& p)
{
    return std::filesystem::exists(p) || std::filesystem::exists(p + ".gz");
}

// The div SCHEME the case asks for on div(phi,U). Returned as the selectable keyword, i.e. the last word
// that is not `Gauss`, `bounded` or a numeric coefficient -- the same rule ofscan's case layer applies.
// Does div(phi,U) carry the `bounded` prefix? OpenFOAM's `bounded Gauss <scheme>` adds
//     - fvm::Sp(fvc::div(phi), U)
// to the momentum equation (boundedConvectionScheme). It vanishes at convergence, where div(phi) -> 0,
// which is exactly why dropping it is invisible in a converged comparison and very visible in the
// approach to it: it is what keeps the equation diagonally dominant while the flux is not yet
// conservative. The rebuilt UEqn does not implement it.
bool divUBounded(const std::string& caseDir);

// The div(phi,U) ENTRY, as OpenFOAM's schemesLookup resolves it: the explicit entry when the dictionary
// has one, else `default` (schemesLookupDetail.C:76-88). Shared by the scheme lookup and the gradient
// lookup below so the two cannot drift apart -- the gradient lookup used to search the WHOLE divSchemes
// block for `linearUpwind <name>`, which takes whichever statement comes first: a case with
// `div(phi,k) bounded Gauss linearUpwind grad(k)` written ABOVE `div(phi,U) bounded Gauss linearUpwind
// grad(U)` was measured reporting grad(k)'s coefficient for div(phi,U).
std::string divUEntry(const std::string& text)
{
    const std::size_t blk = text.find("divSchemes");
    if (blk == std::string::npos) return "";
    const std::size_t open = text.find('{', blk);
    const std::size_t close = text.find('}', open == std::string::npos ? blk : open);
    if (open == std::string::npos) return "";
    const std::string blkText = text.substr(open, (close == std::string::npos ? text.size() : close) - open);
    static const std::regex re(R"(div\(phi,U\)\s*([^;]*);)");
    std::smatch mm;
    if (std::regex_search(blkText, mm, re)) return mm[1].str();
    static const std::regex rd(R"(default\s+([^;]*);)");
    if (std::regex_search(blkText, mm, rd)) return mm[1].str();
    return "";
}


std::string divUScheme(const std::string& caseDir)
{
    std::string text;
    try { text = readFvSchemesText(caseDir); } catch (...) { return ""; }
    const std::string entry = divUEntry(text);
    std::string last;
    std::regex tok(R"([^\s]+)");
    for (std::sregex_iterator it(entry.begin(), entry.end(), tok), e; it != e; ++it)
    {
        const std::string w = it->str();
        if (w == "Gauss" || w == "bounded" || w == "none") continue;
        if (std::regex_match(w, std::regex(R"([-+]?[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?)"))) continue;
        last = w;
        break;      // the FIRST such word is the scheme; anything after is its coefficient
    }
    return last;
}

// div(phi,k) / div(phi,epsilon) / div(phi,omega). The turbulence scalars get their OWN entry, and the
// SST tutorials point it at `bounded Gauss limitedLinear 1` while pitzDaily's kEpsilon asks for plain
// `Gauss upwind`. That is a different MATRIX, not a looser tolerance: measured against OpenFOAM's own
// initial residual on pitzDailySST, running upwind where the case asks for limitedLinear is 8.3x out on
// omega and 82x on k. The entries are usually written through a `$turbulence` macro, which
// readFileExpanded resolves before this sees them.
struct TurbDivScheme
{
    std::string scheme;          // the scheme word: `upwind`, `limitedLinear`, ...
    scalar      coeff = 1.0;     // its coefficient, `limitedLinear 1` -> 1
    bool        bounded = false; // the `bounded` prefix -> -fvm::Sp(fvc::div(phi), var)
    bool        found = false;
    std::string gradName;        // the word straight after `linearUpwind`: the gradient it names (linearUpwind.H:105)
};

TurbDivScheme divTurbScheme(const std::string& caseDir, const std::string& key)
{
    TurbDivScheme out;
    std::string text;
    try { text = readFvSchemesText(caseDir); } catch (...) { return out; }
    const std::size_t blk = text.find("divSchemes");
    if (blk == std::string::npos) return out;
    const std::size_t open = text.find('{', blk);
    if (open == std::string::npos) return out;
    const std::size_t close = text.find('}', open);
    const std::string b = text.substr(open, (close == std::string::npos ? text.size() : close) - open);

    std::string esc;
    for (char c : key)
    {
        if (std::strchr("().[]{}*+?^$|\\", c)) esc += '\\';
        esc += c;
    }
    std::smatch mm;
    std::string entry;
    if (std::regex_search(b, mm, std::regex(esc + R"(\s*([^;]*);)"))) entry = mm[1].str();
    else if (std::regex_search(b, mm, std::regex(R"(default\s+([^;]*);)"))) entry = mm[1].str();
    if (entry.empty()) return out;

    out.found = true;
    static const std::regex tok(R"([^\s]+)");
    for (std::sregex_iterator it(entry.begin(), entry.end(), tok), e; it != e; ++it)
    {
        const std::string w = it->str();
        if (w == "bounded")
        {
            out.bounded = true;
            continue;
        }
        if (w == "Gauss" || w == "none") continue;
        if (std::regex_match(w, std::regex(R"([-+]?[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?)")))
        {
            if (!out.scheme.empty()) out.coeff = std::atof(w.c_str());
            continue;
        }
        if (out.scheme.empty())
        {
            out.scheme = w;
            continue;
        }
        if (out.scheme == "linearUpwind" && out.gradName.empty())
        {
            out.gradName = w;
        }
    }
    return out;
}

// The gradient `linearUpwind` NAMES, resolved through gradSchemes -- and whether it is one we compute.
//
// `div(phi,U) bounded Gauss linearUpwind grad(U);` does not mean "use fvc::grad". linearUpwind's
// constructor reads the word after the scheme (linearUpwind.H, gradSchemeName_(schemeData)) and looks it
// up with mesh.gradScheme(name), which falls back to gradSchemes `default`. brae computes a plain Gauss
// linear gradient; a case naming cellLimited or leastSquares there would get a DIFFERENT correction,
// silently, and this correction does NOT vanish at convergence -- so the answer would simply be wrong.
// Returns the offending scheme word, or empty when the resolved scheme is one brae computes: `Gauss
// linear`, or `cellLimited Gauss linear <k>` -- the limited form is now implemented on both paths
// (cellLimitedGrad_cpp.cu, deviceCellLimitGrad), and `limitK` receives its k when it is.
std::string gradSchemeUnsupported(const std::string& text, const std::string& gradName,
                                 scalar* limitK);   // defined below, shared by both lookups

std::string linearUpwindGradUnsupported(const std::string& caseDir, scalar* limitK)
{
    if (limitK) *limitK = 0.0;
    std::string text;
    try { text = readFvSchemesText(caseDir); } catch (...) { return ""; }

    // 1. the gradient the SCHEME names -- the word straight after it on div(phi,U)'s own stream.
    //
    // This was `std::regex(R"(linearUpwind\s+([^\s;]+))")` searched over the whole divSchemes block, and
    // it had three holes. It cannot match `linearUpwindV grad(U)` (the next character is `V`, not
    // whitespace) or `LUST grad(U)` at all, so both fell back to `default`: measured on staged pitzDaily
    // copies sharing `grad(U) cellLimited Gauss linear 1`, the linearUpwind copy reported the case's
    // coefficient and the linearUpwindV and LUST copies reported nothing, character-for-character
    // identical to a case with no entry. And searching the block rather than the entry takes whichever
    // statement comes first. All three schemes read the name the same way -- linearUpwind.H:105/:117,
    // linearUpwindV.H:117-135, and LUST.H, whose ctor hands the stream straight to linearUpwind -- and
    // no other scheme brae implements reads one at all, so anything else stops here with no gradient
    // rather than reporting `default` under a scheme name that never asked for one.
    std::string gradName;
    {
        const std::string entry = divUEntry(text);
        static const std::regex tokRe(R"([^\s]+)");
        static const std::regex numRe(R"([-+]?[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?)");
        std::string scheme;
        for (std::sregex_iterator it(entry.begin(), entry.end(), tokRe), e; it != e; ++it)
        {
            const std::string w = it->str();
            if (scheme.empty())
            {
                if (w == "Gauss" || w == "bounded" || w == "none") continue;
                if (std::regex_match(w, numRe)) continue;
                scheme = w;
                continue;
            }
            gradName = w;      // the word straight after the scheme is its gradSchemeName_
            break;
        }
        if (scheme != "linearUpwind" && scheme != "linearUpwindV" && scheme != "LUST") return "";
        if (gradName.empty()) gradName = "default";
    }

    // 2-3. that name's entry, classified. Shared with gradUSchemeUnsupported below.
    return gradSchemeUnsupported(text, gradName, limitK);
}


// Steps 2 and 3 of the lookup above, on their own so the `grad(U)` entry can be resolved by the same
// code: OpenFOAM's schemesLookup returns the named entry if the dictionary has it and falls back to
// `default` otherwise (schemesLookupDetail.C:76-88), and the accepted forms are `Gauss linear` and
// `cellLimited Gauss linear <k>`.
std::string gradSchemeUnsupported(const std::string& text, const std::string& gradName, scalar* limitK)
{
    if (limitK) *limitK = 0.0;
    const std::size_t gblk = text.find("gradSchemes");
    if (gblk == std::string::npos) return "";          // no block -> OpenFOAM's default is Gauss linear
    const std::size_t open = text.find('{', gblk);
    if (open == std::string::npos) return "";
    const std::size_t close = text.find('}', open);
    const std::string b = text.substr(open, (close == std::string::npos ? text.size() : close) - open);

    std::string entry;
    {
        // The name contains parentheses (`grad(U)`), so every regex metacharacter in it is escaped rather
        // than pasted in raw -- `grad(U)` as a pattern would match the bare word `gradU`.
        std::string esc;
        for (char c : gradName)
        {
            if (std::strchr("().[]{}*+?^$|\\", c)) esc += '\\';
            esc += c;
        }
        std::smatch mm;
        if (std::regex_search(b, mm, std::regex(esc + R"(\s+([^;]*);)"))) entry = mm[1].str();
        else if (std::regex_search(b, mm, std::regex(R"(default\s+([^;]*);)"))) entry = mm[1].str();
    }
    if (entry.empty()) return "";

    // 3. accept `Gauss linear` and `cellLimited Gauss linear <k>`; anything else is named and refused.
    static const std::regex tok(R"([^\s]+)");
    static const std::regex num(R"([-+]?[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?)");
    bool limited = false;
    for (std::sregex_iterator it(entry.begin(), entry.end(), tok), e; it != e; ++it)
    {
        const std::string w = it->str();
        if (w == "Gauss" || w == "linear") continue;
        if (w == "cellLimited")
        {
            limited = true;
            continue;
        }
        // The coefficient, and ONLY when a limiter claimed it -- a bare number after `Gauss linear`
        // would belong to some other scheme this does not implement.
        if (limited && std::regex_match(w, num))
        {
            if (limitK) *limitK = std::atof(w.c_str());
            continue;
        }
        return w;
    }
    // `cellLimited Gauss linear` with no number is k = 1 in OpenFOAM's stream reading.
    if (limited && limitK && *limitK == 0.0) *limitK = 1.0;
    return "";
}


// The `grad(U)` ENTRY's own limiter -- a DIFFERENT lookup from linearUpwindGradUnsupported's, which
// resolves the word linearUpwind names. On validation/rotorDisk the two differ (`div(phi,U) ...
// linearUpwind unlimited` beside `grad(U) $limited`), so neither can stand in for the other.
//
// This is the gradient every fvc::grad(U) in the solver takes: the closures' strain and production
// (kOmegaSSTBase.C:522 tgradU, kEpsilon.C:237, SpalartAllmarasBase.C:461) and divDevReff's explicit
// dev2 term (linearViscousStress.C:114). All four were running the UNLIMITED Gauss gradient while the
// driver printed the case's cellLimited coefficient. Measured on validation/windAroundBuildingsBox at
// its own converged t=400, limited against unlimited through OpenFOAM's own postProcess grad(U):
// |gradU| relative L2 3.21e+01, the SST/kEpsilon production term GbyNu peak 1.05e-03 against 5.10e-01
// (487x), SpalartAllmaras's Omega 22x, and 34% of the cells carry a clipped gradient.
std::string gradUSchemeUnsupported(const std::string& caseDir, scalar* limitK)
{
    if (limitK) *limitK = 0.0;
    std::string text;
    try { text = readFvSchemesText(caseDir); } catch (...) { return ""; }
    return gradSchemeUnsupported(text, "grad(U)", limitK);
}

// The numeric coefficient a limited scheme carries: the `1` of `limitedLinear 1`. OpenFOAM reads it off
// the scheme stream, so it is the first number after the scheme word. It is NOT cosmetic: twoByk = 2/k
// scales the limiter, and `limitedLinear 0.2` is a materially different scheme from `limitedLinear 1`.
scalar divUSchemeCoeff(const std::string& caseDir, scalar def)
{
    std::string text;
    try { text = readFvSchemesText(caseDir); } catch (...) { return def; }
    const std::size_t blk = text.find("divSchemes");
    if (blk == std::string::npos) return def;
    const std::size_t open = text.find('{', blk);
    if (open == std::string::npos) return def;
    const std::size_t close = text.find('}', open);
    const std::string b = text.substr(open, (close == std::string::npos ? text.size() : close) - open);
    static const std::regex re(R"(div\(phi,U\)\s*([^;]*);)");
    std::smatch mm;
    std::string entry;
    if (std::regex_search(b, mm, re)) entry = mm[1].str();
    else
    {
        static const std::regex rd(R"(default\s+([^;]*);)");
        if (std::regex_search(b, mm, rd)) entry = mm[1].str();
    }
    static const std::regex num(R"([-+]?[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?)");
    std::smatch nm;
    if (std::regex_search(entry, nm, num)) return std::atof(nm[0].str().c_str());
    return def;
}

bool divUBounded(const std::string& caseDir)
{
    std::string text;
    try { text = readFvSchemesText(caseDir); } catch (...) { return false; }
    const std::size_t blk = text.find("divSchemes");
    if (blk == std::string::npos) return false;
    const std::size_t open = text.find('{', blk);
    if (open == std::string::npos) return false;
    const std::size_t close = text.find('}', open);
    const std::string b = text.substr(open, (close == std::string::npos ? text.size() : close) - open);
    static const std::regex re(R"(div\(phi,U\)\s*([^;]*);)");
    std::smatch mm;
    std::string entry;
    if (std::regex_search(b, mm, re)) entry = mm[1].str();
    else
    {
        static const std::regex rd(R"(default\s+([^;]*);)");
        if (std::regex_search(b, mm, rd)) entry = mm[1].str();
    }
    return entry.find("bounded") != std::string::npos;
}

// Does the LAPLACIAN carry the non-orthogonal correction?
//
// The laplacian's OWN scheme decides. `laplacianSchemes { default Gauss linear orthogonal; }` builds an
// orthogonal laplacian whatever `snGradSchemes` says -- snGradSchemes governs EXPLICIT fvc::snGrad, which
// in simpleFoam appears only in the SIMPLEC branch (already refused). An earlier version of this check
// blocked on either block and so refused pitzDailyTurb, a case whose laplacian is orthogonal and which
// the rebuilt path handles exactly.
//
} // anonymous namespace (laplacianScheme has EXTERNAL linkage -- declared in simpleFoamV2.cuh)

// LaplacianScheme is declared in simpleFoamV2.cuh -- hoisted so the parse is unit-testable
// (tests/test_v2_laplacian_parse): the `limited 0` conflation below survived precisely because
// nothing outside this file could call it.

// Both halves of `corrected` are now implemented on both paths (fvm.cuh; UEqn.cu; pEqn.cu), so this READS
// the scheme instead of refusing it. OpenFOAM's default when the word is absent IS corrected, so an absent
// block returns true.
//
// `limited <k>` is limitedSnGrad: it caps the correction against the ORTHOGONAL part of the same snGrad,
//     limiter = min( k*|orth| / ((1 - k)*|corr| + SMALL), 1 )
// so `limited 1` is exactly `corrected` and `limited 0` is `uncorrected`. Implemented in
// fvm::laplacianCorrFlux and gated by tests/limitedsngrad_vs_openfoam.sh; the coefficient is read out
// here rather than refused, because running the UNCAPPED correction under a capped name applies a larger
// correction than the case asked for and does not vanish at convergence.
LaplacianScheme laplacianScheme(const std::string& caseDir)
{
    LaplacianScheme r;
    std::string text;
    try { text = readFvSchemesText(caseDir); } catch (...) { r.corrected = false; return r; }
    const std::size_t blk = text.find("laplacianSchemes");
    if (blk == std::string::npos) return r;                 // absent -> OpenFOAM default is `corrected`
    const std::size_t open = text.find('{', blk);
    if (open == std::string::npos) return r;
    const std::size_t close = text.find('}', open);
    const std::string b = text.substr(open, (close == std::string::npos ? text.size() : close) - open);

    if (b.find("limited") != std::string::npos)
    {
        // OpenFOAM writes it BOTH ways: `limited <k>` and `limited <scheme> <k>` -- turbineSiting has
        // `Gauss linear limited corrected 0.33`, where the coefficient follows the scheme word. Reading
        // only the token straight after `limited` finds "corrected" there and refuses a case brae can run.
        const std::size_t k = b.find("limited");
        std::istringstream ls(b.substr(k + 7));
        scalar coeff = -1.0;
        std::string tok;
        bool got = false;
        while (ls >> tok)
        {
            if (tok.empty()) continue;
            if (tok.back() == ';') tok.pop_back();
            try
            {
                std::size_t used = 0;
                const scalar v = std::stod(tok, &used);
                if (used == tok.size())
                {
                    coeff = v;
                    got = true;
                    break;
                }
            }
            catch (...) { /* a scheme word, e.g. `corrected` -- keep looking */ }
            if (tok == "corrected" || tok == "uncorrected" || tok == "orthogonal") continue;
            break;   // anything else is a scheme this does not implement
        }
        if (!got || coeff < 0.0 || coeff > 1.0)
            r.unsupported = "limited";
        else if (coeff <= 1e-12)
            r.corrected = false;    // `limited 0`: the limiter is identically zero -- `uncorrected`
        else if (std::fabs(coeff - 1.0) > 1e-12)
            r.limitCoeff = coeff;   // `limited 1` needs no limiter at all
        return r;
    }
    if (b.find("uncorrected") != std::string::npos) { r.corrected = false; return r; }
    if (b.find("orthogonal") != std::string::npos && b.find("nonOrthogonal") == std::string::npos)
    { r.corrected = false; return r; }
    return r;   // `corrected` or unspecified
}

namespace {   // reopened

bool switchOn(const FoamDict& d, const std::string& key, bool def)
{
    const auto* v = d.find(key);
    if (!v || v->empty()) return def;
    const std::string& s = v->back();
    if (s == "true" || s == "on" || s == "yes" || s == "y" || s == "1") return true;
    if (s == "false" || s == "off" || s == "no" || s == "n" || s == "0") return false;
    return def;
}

// kOmegaSSTLM's ReThetat or gammaInt on its own entry (kOmegaSSTLM.C:546, :583; solution.C:474-478), lduMatrix::solver's
// defaults where it names none (lduMatrixSolver.C:193-207): "" or why this driver does not solve on the entry as written
std::string v2TransitionSolve(const FoamDict* solvers, const std::string& f, bool diluKE, int polyDegKE,
                              ScalarSolveSettings& out)
{
    const FoamDict* s = solvers ? solvers->subDict(f) : nullptr;
    if (!s)
        return "Entry '" + f + "' not found in dictionary system/fvSolution/solvers (solution.C:474-478)";
    out.stop = ScalarStopRule{s->scalarOr("tolerance", 1e-6), s->scalarOr("relTol", 0.0),
                              static_cast<int>(s->scalarOr("maxIter", 1000)), static_cast<int>(s->scalarOr("minIter", 0))};
    const std::string solver = s->wordOr("solver", "");
    const std::string smoother = s->wordOr("smoother", "");
    const std::string prec = s->wordOr("preconditioner", "");
    out.gs = solver == "smoothSolver" && (smoother == "symGaussSeidel" || smoother == "GaussSeidel");
    out.gsSymmetric = smoother != "GaussSeidel";
    out.nSweeps = out.gs ? static_cast<int>(s->scalarOr("nSweeps", 1)) : 1;
    if (out.gs)
        return out.nSweeps >= 1 ? "" : "solvers/" + f + " nSweeps " + std::to_string(out.nSweeps) + ": this driver's "
                                      "smoothSolver evaluates the residual between sweeps (smoothSolver.C:95-119, :202-209)";
    if (solver.empty())
        return "Entry 'solver' not found in dictionary system/fvSolution/solvers/" + f + " (lduMatrixSolver.C:148)";
    // the Krylov path takes k's preconditioner (turbPrecon, turbPolyDeg): DILU, or the diagonal where k's is Jacobi
    const std::string runs = diluKE ? "DILU" : (polyDegKE == 1 ? "diagonal" : "");
    if (solver == "PBiCGStab" && !runs.empty() && prec == runs)
        return "";
    return "solvers/" + f + " asks `solver " + solver + (smoother.empty() ? "" : "; smoother " + smoother)
         + (prec.empty() ? "" : "; preconditioner " + prec) + "`; this driver solves it with smoothSolver and a "
           "GaussSeidel-family smoother, or with PBiCGStab preconditioned as k is";
}

// OpenFOAM rebuilds these inlets' refValue from U or k, and the model's Cmu, at every updateCoeffs; this driver never
// updates them. CONTROL BRAE_CONTROL_V2_TURB_INLET_UNREFUSED=1: run on the file's value
void refuseUnmaintainedTurbulentInlets(const FieldData<scalar>& fd, const std::string& field)
{
    if (std::getenv("BRAE_CONTROL_V2_TURB_INLET_UNREFUSED"))
    {
        std::printf("CONTROL BRAE_CONTROL_V2_TURB_INLET_UNREFUSED INJECTED: %s's turbulent inlets hold the file's value; "
                    "this run's numbers are deliberately wrong\n", field.c_str());
        std::fflush(stdout);
        return;
    }
    for (const PatchFieldData<scalar>& b : fd.boundary)
    {
        const char* where = b.type == "turbulentIntensityKineticEnergyInlet"
                                ? "turbulentIntensityKineticEnergyInletFvPatchScalarField.C:142"
                          : b.type == "turbulentMixingLengthFrequencyInlet"
                                ? "turbulentMixingLengthFrequencyInletFvPatchScalarField.C:137-148"
                          : b.type == "turbulentMixingLengthDissipationRateInlet"
                                ? "turbulentMixingLengthDissipationRateInletFvPatchScalarField.C:149-159"
                                : nullptr;
        if (where)
        {
            throw std::runtime_error("brae: simpleFoamV2 (BRAE_SIMPLEFOAM_V2=1): " + field + " patch '" + b.name
                                     + "' is " + b.type + ", whose inflow value OpenFOAM rebuilds at every updateCoeffs ("
                                     + where + "); this driver holds the file's value. Refused rather than run on it; "
                                     "the default simpleFoam path updates it.");
        }
    }
}

template <class T>
T v2CellValue(const FieldData<T>& fd, label c)
{
    return (fd.internalUniform || fd.internalField.empty()) ? fd.internalUniformValue
                                                             : fd.internalField[static_cast<std::size_t>(c)];
}

// the face's value as OpenFOAM's dictionary constructor leaves it: the `value` entry, else `fallback` (the cells, or the ref)
template <class T>
T v2StartValue(const PatchFieldData<T>& b, label i, const T& fallback)
{
    if (!b.hasValueEntry)
    {
        return fallback;
    }
    const std::size_t k = static_cast<std::size_t>(i);
    return (b.valueUniform || k >= b.values.size()) ? b.uniformValue : b.values[k];
}

template <class T>
T v2RefValue(const PatchFieldData<T>& b, label i)
{
    const std::size_t k = static_cast<std::size_t>(i);
    return (b.inletUniform || k >= b.inletValues.size()) ? b.inletUniformValue : b.inletValues[k];
}

inline bool v2Same(scalar a, scalar b)
{
    return std::fabs(a - b) <= scalar(1e-12) * std::max(std::fabs(a), std::fabs(b));
}

inline bool v2Same(const vector& a, const vector& b)
{
    const auto mag = [](scalar x, scalar y, scalar z) { return std::sqrt(x*x + y*y + z*z); };
    return mag(a.x - b.x, a.y - b.y, a.z - b.z) <= scalar(1e-12) * std::max(mag(a.x, a.y, a.z), mag(b.x, b.y, b.z));
}

// Does any face start off its cell (againstRef: or off its ref slot)? The face's start is the file's value, else the cells
// (inletOutletFvPatchField.C:81-84, outletInletFvPatchField.C:81-84), else the ref (freestreamVelocity...C:57-60)
template <class T>
bool v2StartOff(const FieldData<T>& fd, const PatchFieldData<T>& b, const FvPatch& p, bool againstCells, bool againstRef,
                bool refWithoutValue)
{
    for (label i = 0; i < p.size; ++i)
    {
        const T cell = v2CellValue(fd, p.faceCells[static_cast<std::size_t>(i)]);
        const T ref = b.hasInletValue ? v2RefValue(b, i) : cell;
        const T v = v2StartValue(b, i, refWithoutValue ? ref : cell);
        if ((againstCells && !v2Same(v, cell)) || (againstRef && !v2Same(v, ref)))
        {
            return true;
        }
    }
    return false;
}

// Is the file's `value` off the face this driver starts from, the condition's own evaluation at construction?
template <class T>
bool v2ValueOffEvaluated(const PatchFieldData<T>& b, const std::vector<T>& evaluated)
{
    for (std::size_t i = 0; b.hasValueEntry && i < evaluated.size(); ++i)
    {
        if (!v2Same(v2StartValue(b, static_cast<label>(i), evaluated[i]), evaluated[i]))
        {
            return true;
        }
    }
    return false;
}

// outletInlet's start off its cells, or off its outletValue on a face whose first flux is out, or anywhere unless
// inflowHeld: an inflow face is zeroGradient at the first update (outletInletFvPatchField.C:124, pos0(phi))
bool v2OutletInletStartOff(const FieldData<vector>& fd, const PatchFieldData<vector>& b, const FvPatch& p,
                           bool inflowHeld)
{
    for (label i = 0; i < p.size; ++i)
    {
        const std::size_t k = static_cast<std::size_t>(i);
        const vector cell = v2CellValue(fd, p.faceCells[k]);
        const vector ref = b.hasInletValue ? v2RefValue(b, i) : cell;
        const vector v = v2StartValue(b, i, cell);
        const bool out = v.x * p.nf[k].x + v.y * p.nf[k].y + v.z * p.nf[k].z >= scalar(0);
        if (!v2Same(v, cell) || (!v2Same(v, ref) && (out || !inflowHeld)))
        {
            return true;
        }
    }
    return false;
}

// a `value` of zero on every face
inline bool v2ZeroValue(const PatchFieldData<scalar>& b)
{
    if (!b.hasValueEntry)
    {
        return false;
    }
    if (b.valueUniform)
    {
        return b.uniformValue == scalar(0);
    }
    for (const scalar v : b.values)
    {
        if (v != scalar(0))
        {
            return false;
        }
    }
    return true;
}

// Is U's `value` off the face this driver starts a gradient condition from, the cells plus the gradient/deltaCoeffs?
bool v2GradientValueOff(const PatchFieldData<vector>& b, const GeometricField<vector>& Uf, const FvPatch& p,
                        std::size_t pi)
{
    const std::vector<vector>* g = Uf.boundary[pi]->refGradPtr();
    if (!b.hasValueEntry || !g || g->size() != static_cast<std::size_t>(p.size))
    {
        return b.hasValueEntry;
    }
    for (label i = 0; i < p.size; ++i)
    {
        const std::size_t k = static_cast<std::size_t>(i);
        const vector& c = Uf.internal[static_cast<std::size_t>(p.faceCells[k])];
        const scalar d = p.deltaCoeffs[k];
        const vector e{c.x + (*g)[k].x / d, c.y + (*g)[k].y / d, c.z + (*g)[k].z / d};
        if (!v2Same(v2StartValue(b, i, e), e))
        {
            return true;
        }
    }
    return false;
}

// the entry OpenFOAM resolves for the patch: its name, a group, the last pattern (patch_entry_lookup.cuh)
template <class T>
const PatchFieldData<T>* v2EntryOf(const FieldData<T>& fd, const FvPatch& p, bool exactKey)
{
    if (!exactKey)
    {
        return findPatchEntry(fd.boundary, p);
    }
    for (const PatchFieldData<T>& b : fd.boundary)
    {
        if (b.name == p.name)
        {
            return &b;
        }
    }
    return nullptr;
}

// Conditions simpleFoam's bc rows measured this driver running off OpenFOAM, refused by name; the default path runs each.
// CONTROL BRAE_CONTROL_V2_UNVALIDATED_UNREFUSED=1: run them, as before
void refuseV2Unvalidated(const std::string& caseDir, const PrimitiveMesh& m, const std::vector<FvPatch>& fvp,
                         const FoamDict& turbProps, const FoamDict& fvSolution, const GeometricField<vector>& Uf,
                         std::vector<std::string>& blockers)
{
    if (std::getenv("BRAE_CONTROL_V2_UNVALIDATED_UNREFUSED"))
    {
        std::printf("CONTROL BRAE_CONTROL_V2_UNVALIDATED_UNREFUSED INJECTED: the conditions this driver runs off "
                    "OpenFOAM are run; this run's numbers are deliberately wrong\n");
        std::fflush(stdout);
        return;
    }
    // CONTROL BRAE_CONTROL_V2_REFUSAL_EXACT_KEY=1: an entry applies to the patch it names only, so a pattern key is skipped
    const bool exactKey = std::getenv("BRAE_CONTROL_V2_REFUSAL_EXACT_KEY") != nullptr;
    // CONTROL BRAE_CONTROL_V2_START_BY_PRESENCE=1: any `value` refuses a held condition, and k, epsilon and omega outletInlet
    // are checked against their cells too
    const bool byPresence = std::getenv("BRAE_CONTROL_V2_START_BY_PRESENCE") != nullptr;
    // CONTROL BRAE_CONTROL_V2_REFUSE_U_RELAX_ZERO=1: U's equation factor <= 0 refused
    const bool relaxZeroRefused = std::getenv("BRAE_CONTROL_V2_REFUSE_U_RELAX_ZERO") != nullptr;
    // CONTROL BRAE_CONTROL_V2_REFUSE_LOWRE=1: epsilonWallFunction's lowReCorrection refused
    const bool lowReRefused = std::getenv("BRAE_CONTROL_V2_REFUSE_LOWRE") != nullptr;
    // CONTROL BRAE_CONTROL_V2_ABL_BY_CLASS=1: every atmospheric inlet refused
    const bool ablByClass = std::getenv("BRAE_CONTROL_V2_ABL_BY_CLASS") != nullptr;
    // CONTROL BRAE_CONTROL_V2_OI_INFLOW_REFUSED=1: outletInlet's inflow faces refused off their outletValue too
    const bool oiInflowRefused = std::getenv("BRAE_CONTROL_V2_OI_INFLOW_REFUSED") != nullptr;
    // CONTROL BRAE_CONTROL_V2_PIOV_BY_CLASS=1: pressureInletOutletVelocity refused whatever its flux
    const bool piovByClass = std::getenv("BRAE_CONTROL_V2_PIOV_BY_CLASS") != nullptr;
    // CONTROL BRAE_CONTROL_V2_SST_IO_BY_CLASS=1: U's inletOutlet refused under the SST at its inletValue too
    const bool sstIoByClass = std::getenv("BRAE_CONTROL_V2_SST_IO_BY_CLASS") != nullptr;
    for (const char* c : {"BRAE_CONTROL_V2_REFUSAL_EXACT_KEY", "BRAE_CONTROL_V2_START_BY_PRESENCE",
                          "BRAE_CONTROL_V2_REFUSE_U_RELAX_ZERO", "BRAE_CONTROL_V2_REFUSE_LOWRE",
                          "BRAE_CONTROL_V2_ABL_BY_CLASS", "BRAE_CONTROL_V2_OI_INFLOW_REFUSED",
                          "BRAE_CONTROL_V2_PIOV_BY_CLASS", "BRAE_CONTROL_V2_SST_IO_BY_CLASS"})
    {
        if (std::getenv(c))
        {
            std::printf("CONTROL %s INJECTED: this driver's start-up refusals as before; this run's verdict is deliberately "
                        "wrong\n", c);
            std::fflush(stdout);
        }
    }
    const std::string tail = "; the default simpleFoam path runs it.";
    const bool ras = turbProps.wordOr("simulationType", "laminar") == "RAS";
    const std::string model = ras ? turbulenceModelWord(turbProps.subDict("RAS"), "RASModel") : std::string("laminar");
    const bool sst = model == "kOmegaSST" || model == "kOmegaSSTLM";
    const bool rke = model == "realizableKE";
    const bool sa = model == "SpalartAllmaras";
    const std::string second = sst ? "omega" : "epsilon";

    for (const PatchInfo& p : m.patches())
    {
        if (p.type == "wedge")
        {
            blockers.push_back("patch `" + p.name + "` is a wedge, which this driver runs off OpenFOAM's rotation of the "
                               "two sides (wedgeFvPatchField.C:121-165)" + tail);
        }
    }

    scalar relaxU = 1.0, relaxP = 1.0;
    if (const FoamDict* rf = fvSolution.subDict("relaxationFactors"))
    {
        if (const FoamDict* eq = rf->subDict("equations"))
        {
            relaxU = eq->scalarOr("U", eq->scalarOr("default", relaxU));
        }
        if (const FoamDict* fl = rf->subDict("fields"))
        {
            relaxP = fl->scalarOr("p", fl->scalarOr("default", relaxP));
        }
    }
    if (relaxZeroRefused && relaxU <= 0.0)
    {
        blockers.push_back("relaxationFactors gives U's equation the factor " + std::to_string(relaxU)
                           + ", which OpenFOAM solves unrelaxed (fvMatrix.C:1104) and this driver runs off it" + tail);
    }

    const FoamDict controlDict = readDict(caseDir + "/system/controlDict");
    const std::string dir = caseDir + "/" + resolveStartTime(caseDir, controlDict).name + "/";
    const auto refuse = [&](const std::string& field, const std::string& patch, const std::string& type,
                            const std::string& why)
    {
        blockers.push_back(field + " patch '" + patch + "' is `" + type + "`" + why + tail);
    };
    const auto typeOf = [](const auto& b) { return b.genericType.empty() ? b.type : b.genericType; };

    // this driver runs no function object; one the default path runs is refused, any other noticed as that path does
    if (const FoamDict* fns = controlDict.subDict("functions"))
    {
        for (const auto& s : fns->subs)
        {
            const std::string type = s.second.wordOr("type", "");
            if (!functionObjectEnabled(s.second))
            {
                continue;
            }
            if (type == "scalarTransport" || type == "forces" || type == "forceCoeffs" || type == "wallShearStress")
            {
                blockers.push_back("controlDict function object '" + s.first + "' is `" + type + "`, which this driver "
                                   "does not run" + tail);
            }
            else
            {
                noticeIgnored("functions/" + s.first, "type '" + type + "' is not implemented, so this functionObject "
                              "is NOT run. OpenFOAM would execute it every time step.");
            }
        }
    }

    if (fileExists(dir + "U"))
    {
        const FieldData<vector> fd = readField<vector>(dir + "U");
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            const FvPatch& p = fvp[pi];
            const PatchFieldData<vector>* e = isCoupledInterfaceType(p.type) ? nullptr : v2EntryOf(fd, p, exactKey);
            if (!e)
            {
                continue;
            }
            const PatchFieldData<vector>& b = *e;
            const std::string t = typeOf(b);
            const bool wall = p.type == "wall";
            if (t == "fixedNormalInletOutletVelocity" || t == "fixedNormalSlip" || t == "partialSlip"
                || t == "permeableAlphaPressureInletOutletVelocity" || t == "pressureInletOutletParSlipVelocity"
                || t == "uniformInletOutlet" || t == "freestream"
                || (piovByClass && t == "pressureInletOutletVelocity"))
            {
                refuse("U", p.name, t, ", which this driver runs off OpenFOAM");
            }
            // their dictionary constructors keep the `value` until the first update (rotatingWallVelocity...C:63,
            // uniformNormalFixedValue...C:60); this driver starts from their evaluation
            else if ((t == "rotatingWallVelocity" || t == "uniformNormalFixedValue" || t == "cylindricalInletVelocity"
                      || t == "swirlInletVelocity")
                     && (byPresence ? b.hasValueEntry : v2ValueOffEvaluated(b, Uf.boundary[pi]->value())))
            {
                refuse("U", p.name, t, " with a `value` off its first update, which OpenFOAM keeps until that update and "
                                       "this driver replaces at the start");
            }
            // ...and these with zero coefficients until it (uniformMixed...C:111, uniformFixedGradient...C:74); the
            // gradient's, a value at the cells plus it, is this driver's start too
            else if (t == "uniformFixedGradient" && (byPresence ? b.hasValueEntry : v2GradientValueOff(b, Uf, p, pi)))
            {
                refuse("U", p.name, t, " with a `value` off its first update, which OpenFOAM keeps until that update "
                                       "and this driver replaces at the start");
            }
            else if (b.hasValueEntry && t == "uniformMixed")
            {
                refuse("U", p.name, t, " with a `value`, which OpenFOAM keeps until the first update and this driver "
                                       "replaces at the start");
            }
            // valueFraction 0 at construction (outletInletFvPatchField.C:79): this driver starts the face fixedValue;
            // reversed, it runs on OpenFOAM laminar and under kEpsilon (p 1.1e-10) and not under the SST (1.0e-01)
            else if (t == "outletInlet"
                     && (oiInflowRefused ? v2StartOff(fd, b, p, true, true, false)
                                         : v2OutletInletStartOff(fd, b, p, model == "laminar" || model == "kEpsilon")))
            {
                refuse("U", p.name, t, " starting off its cells or its outletValue, where OpenFOAM's start is the value "
                                       "at valueFraction 0 and this driver's is not");
            }
            // realizableKE's first correctNut takes rCmu from grad(U) through these faces (realizableKE.C:83, :94)
            else if (rke && (t == "inletOutlet" || t == "outletInlet" || t == "pressureInletOutletVelocity"
                             || t == "freestreamVelocity"))
            {
                refuse("U", p.name, t, " under realizableKE, which this driver runs off OpenFOAM");
            }
            // its value read, at valueFraction 0, is phi's first flux (pressureInletOutletVelocity...C:84, :99); an
            // inflow face later stops the run, as this driver has no directionMixed update for it
            else if (t == "pressureInletOutletVelocity" && v2StartOff(fd, b, p, true, false, false))
            {
                refuse("U", p.name, t, " starting off its cells, where OpenFOAM's first flux takes that start and this "
                                       "driver's does not");
            }
            // under the SST a start at its cells but off its inletValue runs off OpenFOAM too (1.9e-04 at step 20)
            else if (sst && t == "inletOutlet" && (sstIoByClass || v2StartOff(fd, b, p, true, true, false)))
            {
                refuse("U", p.name, t, " under " + model + ", which this driver runs off OpenFOAM starting off its "
                                       "inletValue or its cells");
            }
            // valueFraction 0 at construction (inletOutletFvPatchField.C:79), which phi's first flux reads (createPhi.H)
            else if (t == "inletOutlet" && v2StartOff(fd, b, p, true, false, false))
            {
                refuse("U", p.name, t, " starting off its cells under " + model + ", where OpenFOAM's first flux and "
                                       "grad(U) take that start at valueFraction 0 and this driver's do not");
            }
            // valueFraction 1 at construction, on freestreamValue (freestreamVelocityFvPatchVectorField.C:55-60)
            else if (sst && t == "freestreamVelocity" && v2StartOff(fd, b, p, false, true, true))
            {
                refuse("U", p.name, t, " starting off its freestreamValue under " + model + ", whose first grad(U) "
                                       "OpenFOAM takes from freestreamValue and this driver from the value");
            }
            else if (ras && !sa && wall && t == "slip")
            {
                refuse("U", p.name, t, " on a wall under " + model + ", which this driver runs off OpenFOAM");
            }
        }
    }

    // the atmospheric inlets run only where the bc rows measured this driver on OpenFOAM (kEpsilon, kOmegaSST,
    // laminar): U's beside an epsilon one, U's under kOmegaSST, k's or omega's at initABL false under it are off
    if (fileExists(dir + "U"))
    {
        const FieldData<vector> ufd = readField<vector>(dir + "U");
        FieldData<scalar> kfd, sfd;
        const bool kOn = ras && !sa && fileExists(dir + "k");
        const bool sOn = ras && !sa && fileExists(dir + second);
        if (kOn)
        {
            kfd = readField<scalar>(dir + "k");
        }
        if (sOn)
        {
            sfd = readField<scalar>(dir + second);
        }
        const bool measured = !ras || model == "kEpsilon" || model == "kOmegaSST";
        for (const FvPatch& p : fvp)
        {
            if (isCoupledInterfaceType(p.type))
            {
                continue;
            }
            const PatchFieldData<vector>* ue = v2EntryOf(ufd, p, exactKey);
            const PatchFieldData<scalar>* ke = kOn ? v2EntryOf(kfd, p, exactKey) : nullptr;
            const PatchFieldData<scalar>* se = sOn ? v2EntryOf(sfd, p, exactKey) : nullptr;
            const bool uA = ue && typeOf(*ue) == "atmBoundaryLayerInletVelocity";
            const bool kA = ke && typeOf(*ke) == "atmBoundaryLayerInletK";
            const bool sA = se && (typeOf(*se) == "atmBoundaryLayerInletEpsilon"
                                   || typeOf(*se) == "atmBoundaryLayerInletOmega");
            const std::string off = ", which this driver runs off OpenFOAM";
            const auto init = [](bool on) { return std::string(on ? " at initABL true" : " at initABL false"); };
            if (ablByClass || !measured)
            {
                const std::string why = off + (ablByClass ? std::string() : " under " + model);
                if (uA) refuse("U", p.name, typeOf(*ue), why);
                if (kA) refuse("k", p.name, typeOf(*ke), why);
                if (sA) refuse(second, p.name, typeOf(*se), why);
                continue;
            }
            if (uA && !ue->ablInit)
            {
                refuse("U", p.name, typeOf(*ue), off + init(false));
            }
            else if (uA && sst)
            {
                refuse("U", p.name, typeOf(*ue), off + " under " + model);
            }
            // beside epsilon's at false and k's at true too: 1.2e-03 off with epsilon's value 10 times the inlet's
            else if (uA && ((kA && !ke->ablInit) || sA))
            {
                const bool byK = kA && !ke->ablInit;
                refuse("U", p.name, typeOf(*ue), off + " beside " + (byK ? std::string("k") : second) + "'s `"
                                                 + typeOf(byK ? *ke : *se) + "`" + init(byK ? false : se->ablInit));
            }
            if (sst && kA && !ke->ablInit)
            {
                refuse("k", p.name, typeOf(*ke), off + init(false) + " under " + model);
            }
            // with k's or alone: 1.4e-07 off with omega's value a hundredth of the inlet's
            if (sst && sA && !se->ablInit)
            {
                refuse(second, p.name, typeOf(*se), off + init(false) + " under " + model);
            }
        }
    }

    if (fileExists(dir + "p"))
    {
        const FieldData<scalar> fd = readField<scalar>(dir + "p");
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            const FvPatch& p = fvp[pi];
            const PatchFieldData<scalar>* e = isCoupledInterfaceType(p.type) ? nullptr : v2EntryOf(fd, p, exactKey);
            if (!e)
            {
                continue;
            }
            const PatchFieldData<scalar>& b = *e;
            const std::string t = typeOf(b);
            if (t == "fixedFluxExtrapolatedPressure" || t == "uniformTotalPressure"
                || t == "uniformDensityHydrostaticPressure")
            {
                refuse("p", p.name, t, ", which this driver runs off OpenFOAM");
            }
            else if (b.hasValueEntry && (t == "uniformMixed" || t == "uniformFixedGradient"))
            {
                refuse("p", p.name, t, " with a `value`, which OpenFOAM keeps until the first update and this driver "
                                       "replaces at the start");
            }
            else if (t == "outletInlet" && v2StartOff(fd, b, p, true, true, false))
            {
                refuse("p", p.name, t, " starting off its cells or its outletValue, where OpenFOAM's start is the value "
                                       "at valueFraction 0 and this driver's is not");
            }
            // p.relax() assigns the patches too (GeometricField.C:1089-1095), so a face that turns leaves at the blend
            else if (t == "outletInlet" && relaxP < 1.0)
            {
                refuse("p", p.name, t, " under the p field factor " + std::to_string(relaxP) + ", which this driver runs "
                                       "off OpenFOAM");
            }
        }
    }

    if (ras && model != "SpalartAllmaras")
    {
        for (const std::string& f : {std::string("k"), second})
        {
            if (!fileExists(dir + f))
            {
                continue;
            }
            const FieldData<scalar> fd = readField<scalar>(dir + f);
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                const FvPatch& p = fvp[pi];
                const PatchFieldData<scalar>* e = isCoupledInterfaceType(p.type) ? nullptr : v2EntryOf(fd, p, exactKey);
                if (!e)
                {
                    continue;
                }
                const PatchFieldData<scalar>& b = *e;
                const std::string t = typeOf(b);
                if (t == "freestream")
                {
                    refuse(f, p.name, t, ", which this driver runs off OpenFOAM");
                }
                // a start at the outletValue is OpenFOAM's here, whatever the cells
                else if (t == "outletInlet" && v2StartOff(fd, b, p, byPresence, true, false))
                {
                    refuse(f, p.name, t, " starting off its outletValue, where OpenFOAM's start is the value at "
                                         "valueFraction 0 and this driver's is not");
                }
                else if (lowReRefused && t == "epsilonWallFunction" && b.epsLowRe)
                {
                    refuse(f, p.name, t, " with lowReCorrection, which this driver runs off OpenFOAM");
                }
            }
        }
    }

    // nut is the model's on every face (kEpsilon.C:45, realizableKE.C:83, kOmegaSSTBase.C:123) before the patch's
    // condition: this driver gives the k-based models' walls a wall function only, and realizableKE's other faces the cells'
    if (ras && fileExists(dir + "nut"))
    {
        const FieldData<scalar> fd = readField<scalar>(dir + "nut");
        FieldData<scalar> sfd, ntd;
        const bool haveSecond = !sa && fileExists(dir + second);
        const bool haveNuTilda = sa && fileExists(dir + "nuTilda");
        if (haveSecond)
        {
            sfd = readField<scalar>(dir + second);
        }
        if (haveNuTilda)
        {
            ntd = readField<scalar>(dir + "nuTilda");
        }
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            const FvPatch& p = fvp[pi];
            const PatchFieldData<scalar>* e = isCoupledInterfaceType(p.type) ? nullptr : v2EntryOf(fd, p, exactKey);
            if (!e)
            {
                continue;
            }
            const std::string t = typeOf(*e);
            const PatchFieldData<scalar>* se = haveSecond ? v2EntryOf(sfd, p, exactKey) : nullptr;
            const std::string st = se ? typeOf(*se) : std::string();
            const PatchFieldData<scalar>* ne = haveNuTilda ? v2EntryOf(ntd, p, exactKey) : nullptr;
            if (!sa && p.type == "wall" && !isNutWallFnType(t))
            {
                refuse("nut", p.name, t, " on a wall under " + model + ", whose nut on a wall without a wall function this "
                                     "driver does not evaluate");
            }
            // this driver takes a wall's faces from epsilon's or omega's wall function, where OpenFOAM's nut wall
            // function reads k and y alone (nutkWallFunctionFvPatchScalarField.C:38-75)
            else if (!sa && p.type == "wall" && se && st != "epsilonWallFunction" && st != "omegaWallFunction"
                     && st != "atmEpsilonWallFunction" && st != "atmOmegaWallFunction")
            {
                refuse("nut", p.name, t, " on a wall whose " + second + " is `" + st + "`, where this driver applies "
                                     "no nut wall function");
            }
            else if (rke && p.type != "wall" && t == "calculated")
            {
                refuse("nut", p.name, t, " under realizableKE, whose rCmu*k^2/epsilon on the patch this driver does not "
                                     "evaluate");
            }
            // OpenFOAM runs each SA wall's own (nutLowRe's zero, nutLowReWallFunctionFvPatchScalarField.C:38-42; nutk's
            // from SpalartAllmarasBase.C:394-405); this driver runs Spalding's on every wall
            else if (sa && p.type == "wall" && isNutWallFnType(t) && t != "nutUSpaldingWallFunction")
            {
                refuse("nut", p.name, t, " under SpalartAllmaras, which this driver runs as nutUSpaldingWallFunction");
            }
            // the wall's condition evaluated after the nut = nuTilda*fv1 assignment (SpalartAllmarasBase.C:166-167)
            else if (sa && p.type == "wall" && !isNutWallFnType(t) && t != "calculated" && t != "fixedValue")
            {
                refuse("nut", p.name, t, " on a wall under SpalartAllmaras, whose condition after the nut = "
                                     "nuTilda*fv1 assignment this driver does not evaluate");
            }
            // a fixedValue keeps its value through that assignment (fixedValueFvPatchField.H, operator=); this driver
            // assigns it, which is the value only where both are zero
            else if (sa && p.type == "wall" && t == "fixedValue"
                     && !(v2ZeroValue(*e) && ne && typeOf(*ne) == "fixedValue" && v2ZeroValue(*ne)))
            {
                refuse("nut", p.name, t, " on a wall under SpalartAllmaras with a value or nuTilda off zero, which "
                                     "OpenFOAM keeps and this driver replaces with nuTilda*fv1");
            }
            // off a wall this driver evaluates these after the assignment (deviceNutSAPatches), freestream on its
            // freestreamValue only (freestreamFvPatchField.C:59-71)
            else if (sa && p.type != "wall" && t != "calculated" && t != "fixedValue" && t != "zeroGradient"
                     && t != "symmetry" && t != "symmetryPlane" && t != "empty" && t != "inletOutlet"
                     && !(t == "freestream" && e->inletKey == "freestreamValue"))
            {
                refuse("nut", p.name, t, " under SpalartAllmaras, whose condition after the nut = nuTilda*fv1 assignment "
                                     "this driver does not evaluate");
            }
        }
    }
}

} // namespace


EnvelopeReport simpleFoamV2Envelope(const std::string& caseDir)
{
    EnvelopeReport r;

    const FoamDict fvSolution = readDict(caseDir + "/system/fvSolution");
    const FoamDict turbProps  = readDict(caseDir + "/constant/turbulenceProperties");

    // --- things that change the equations and are not implemented ---------------------------
    // MRF is IMPLEMENTED: correctBoundaryVelocity (UEqn.H:3), DDt (UEqn.H:8) and makeRelative
    // (pEqn.H:5), on the same cpu::MRF::Zone the _cpp reference is gated on. update() is moving-mesh
    // only and inert on a steady static mesh; constrainPressure (pEqn.H:21) is ported, but WITHOUT the
    // MRF.relative term -- pEqn.cu refuses the MRF + fixedFluxPressure combination by name at the call
    // site. What IS still refused here is a zone naming a cellZone the
    // mesh does not carry -- silently applying no rotation there is the failure mode this guards.
    for (const cpu::MRF::ZoneSpec& sp : cpu::MRF::readMRFProperties(caseDir + "/constant"))
    {
        const std::map<std::string, std::vector<label>> zoneMap =
            readCellZones(caseDir + "/constant/polyMesh");
        if (zoneMap.find(sp.cellZone) == zoneMap.end())
            r.blockers.push_back("MRFProperties names cellZone `" + sp.cellZone +
                                 "`, which is not in constant/polyMesh/cellZones. Running would apply "
                                 "no rotation at all rather than the rotation the case asks for.");
    }
    // fvOptions: the FRAMEWORK is ported (dictionary, cellSetOption selection, and `== fvOptions(U)`),
    // and so is explicitPorositySource/DarcyForchheimer. ofscan counts 46 fv::option implementations, so
    // the list is read and any option whose TYPE is not implemented is refused BY NAME -- reading the
    // framework as "fvOptions is supported" would be the silent substitution this guard exists for.
    // Still not implemented for ANY option: fvOptions.constrain(UEqn) and fvOptions.correct(U).
    if (fileExists(caseDir + "/constant/fvOptions") || fileExists(caseDir + "/system/fvOptions"))
    {
        PrimitiveMesh mo;
        bool meshOk = true;
        try { mo.read(caseDir + "/constant/polyMesh"); } catch (...) { meshOk = false; }
        if (meshOk)
        {
            const cpu::fvOptions::OptionList ol = cpu::fvOptions::read(caseDir, mo);
            const std::string bad = ol.firstUnsupported();
            if (!bad.empty())
                r.blockers.push_back("fvOptions declares `" + bad + "`, which the rebuilt path does not "
                                     "implement. Ported: explicitPorositySource/DarcyForchheimer, "
                                     "rotorDiskSource and actuationDiskSource, applied "
                                     "as UEqn.H's `== fvOptions(U)`. OpenFOAM registers 46 fv::option "
                                     "implementations (ofscan: impls option).");
        }
    }

    if (const FoamDict* s = fvSolution.subDict("SIMPLE"))
    {
        // SIMPLEC is implemented (matrixH1 + fvc::snGrad), and so is the constrainPressure pEqn.H
        // calls with rAtU right after (deviceConstrainPressure, gated by ffpi_vs_openfoam).
        (void)s;
    }

    // --- this is the STEADY solver ------------------------------------------------------------
    {
        // NOT a blocker, because it is not one for OpenFOAM either: simpleFoam's UEqn is
        // div(phi,U) + MRF.DDt(U) + divDevReff(U) == fvOptions(U) -- there is no fvm::ddt term, so
        // ddtSchemes is never consulted and the entry is inert. OpenFOAM's OWN squareBend tutorial ships
        // `application simpleFoam` with `ddtSchemes default Euler` and runs it; refusing here blocked a
        // case the reference solver accepts, which is the opposite of matching it.
        const std::string ddt = readDdtSchemeWord(caseDir + "/system/fvSchemes");
        if (!ddt.empty() && ddt != "steadyState")
            r.notices.push_back("ddtSchemes.default is `" + ddt + "`, not steadyState. simpleFoam assembles "
                                "no ddt term, so this entry is inert here -- as it is in OpenFOAM. The run "
                                "is STEADY regardless of what it asks for.");
    }

    // --- the convection scheme ----------------------------------------------------------------
    // The rebuilt UEqn implements OpenFOAM's `upwind` implicit weights. Running a case that asks for
    // limitedLinear/linearUpwind/LUST on those weights would silently solve a different discretisation --
    // which is exactly how brae's LUST implicit-weight defect stayed hidden.
    {
        // `bounded` FIRST: the scheme word after it is still `upwind`, so a guard that only looked at
        // the scheme word accepted `bounded Gauss upwind` and ran it without the Sp term. Measured on
        // pitzDaily: the existing solver's Ux residual fell 1 -> 0.022 over 20 iterations while the
        // rebuilt path plateaued at ~0.5. The term vanishes at convergence, so a converged comparison
        // cannot see it -- which is precisely why the guard has to.
        const LaplacianScheme lap = laplacianScheme(caseDir);
        if (!lap.unsupported.empty())
            r.blockers.push_back("laplacianSchemes asks for `" + lap.unsupported + "`, which caps the "
                                 "non-orthogonal correction against the orthogonal part (limitedSnGrad). "
                                 "Only the uncapped `corrected` is ported; running it would apply a larger "
                                 "correction than the case asked for.");

        const std::string sc = divUScheme(caseDir);
        // OpenFOAM registers 78 surfaceInterpolationSchemes (ofscan: impls surfaceInterpolationScheme).
        // These five are the ones ported and gated; anything else is refused by name.
        if (!sc.empty() && sc != "upwind" && sc != "linearUpwind" && sc != "limitedLinear"
            && sc != "limitedLinearV" && sc != "LUST" && sc != "linearUpwindV")
            r.blockers.push_back("div(phi,U) asks for `" + sc + "`; the rebuilt UEqn implements `upwind`, "
                                 "`linearUpwind`, `linearUpwindV`, `limitedLinear`, `limitedLinearV` and "
                                 "`LUST`. Running it "
                                 "anyway would solve a different discretisation than the case specifies.");
        // LUST reads a gradient name too -- its ctor hands the stream straight to linearUpwind (LUST.H) --
        // so a LUST case naming a gradient brae cannot compute was RUN rather than refused.
        if (sc == "linearUpwind" || sc == "linearUpwindV" || sc == "LUST")
        {
            const std::string bad = linearUpwindGradUnsupported(caseDir, nullptr);
            if (!bad.empty())
                r.blockers.push_back("div(phi,U) is `" + sc + "`, whose named gradient resolves to `" +
                                     bad + "` in gradSchemes; brae computes a plain Gauss linear gradient. "
                                     "This correction does not vanish at convergence, so running it would "
                                     "be wrong rather than merely slower to converge.");
        }
    }

    // The `grad(U)` ENTRY, which is a different lookup from linearUpwind's named gradient and reaches
    // more of the solver: divDevReff's dev2 term and every closure's strain and production all take
    // fvc::grad(U). Blocked on the same terms -- `Gauss linear` and `cellLimited Gauss linear <k>` are
    // computed, anything else would be run as plain Gauss under another limiter's name.
    {
        const std::string bad = gradUSchemeUnsupported(caseDir, nullptr);
        if (!bad.empty())
            r.blockers.push_back("gradSchemes resolves `grad(U)` to `" + bad + "`; brae computes `Gauss "
                                 "linear` and `cellLimited Gauss linear <k>` only. fvc::grad(U) feeds "
                                 "divDevReff's explicit dev2 term and the turbulence closures' strain "
                                 "and production, so running it as plain Gauss would be a different "
                                 "model, not a slower one.");
    }

    // --- turbulence ---------------------------------------------------------------------------
    {
        const std::string simType = turbProps.wordOr("simulationType", "laminar");
        if (simType == "RAS")
        {
            const FoamDict* ras = turbProps.subDict("RAS");
            const std::string model = turbulenceModelWord(ras, "RASModel");
            if (model != "kEpsilon" && model != "kOmegaSST" && model != "realizableKE"
                && model != "SpalartAllmaras" && model != "kOmegaSSTLM")
                r.blockers.push_back("RASModel is `" + model + "`; the rebuilt path wires kEpsilon, "
                                     "realizableKE, kOmegaSST, kOmegaSSTLM and SpalartAllmaras only. "
                                     "OpenFOAM "
                                     "registers 26 incompressible turbulence models (ofscan: impls "
                                     "incompressible::turbulenceModel).");
            // kOmegaSSTBase's F3 and decayControl (kOmegaSSTBase.C:103-113, :584, :609): this closure carries neither, so
            // they are refused as on the default path. CONTROL BRAE_CONTROL_V2_SST_SWITCHES_UNREFUSED=1: run as off
            const bool sstFamily = (model == "kOmegaSST" || model == "kOmegaSSTLM");
            if (sstFamily && std::getenv("BRAE_CONTROL_V2_SST_SWITCHES_UNREFUSED"))
            {
                std::printf("CONTROL BRAE_CONTROL_V2_SST_SWITCHES_UNREFUSED INJECTED: F3 and decayControl run as off; "
                            "this run's numbers are deliberately wrong\n");
                std::fflush(stdout);
            }
            else if (sstFamily)
            {
                try
                {
                    refuseUncarriedSSTSwitches(ras, model + "Coeffs", model);
                }
                catch (const std::runtime_error& e)
                {
                    r.blockers.push_back(e.what());
                }
            }
        }
        else if (simType != "laminar")
        {
            r.blockers.push_back("simulationType is `" + simType + "`; the rebuilt path supports laminar "
                                 "and RAS/kEpsilon only.");
        }

        if (simType == "RAS")
        {
            const FoamDict* ras = turbProps.subDict("RAS");
            const std::string model = turbulenceModelWord(ras, "RASModel");
            // SpalartAllmaras transports nuTilda and names no k or epsilon entry at all.
            std::vector<std::string> keys;
            if (model == "SpalartAllmaras")
            {
                keys.push_back("div(phi,nuTilda)");
            }
            else
            {
                // kOmegaSSTLM transports omega, as the driver below takes it (sstModel = lmModel || ...); keyed
                // to `epsilon` here, an LM case's div(phi,omega) was never checked
                const std::string second = (model == "kOmegaSST" || model == "kOmegaSSTLM") ? "omega" : "epsilon";
                keys.push_back("div(phi,k)");
                keys.push_back("div(phi," + second + ")");
            }
            for (const std::string& key : keys)
            {
                const TurbDivScheme ts = divTurbScheme(caseDir, key);
                // An EMPTY scheme word means the case has no such entry and none was inherited -- a
                // SpalartAllmaras case transports nuTilda and never names div(phi,k). Refusing on that
                // would be refusing a field the model does not solve.
                if (ts.found && !ts.scheme.empty()
                    && ts.scheme != "upwind" && ts.scheme != "limitedLinear"
                    && ts.scheme != "linearUpwind")
                    r.blockers.push_back("`" + key + "` is `" + ts.scheme + "`; the rebuilt turbulence "
                                         "transport implements `upwind`, `limitedLinear` and "
                                         "`linearUpwind` only. Running a different scheme's matrix under "
                                         "this name would be wrong, not merely slower.");
            }

            // The transported fields' own gradients. The driver computes `Gauss linear` or `cellLimited Gauss
            // linear <k>` for grad(<field>), with ONE coefficient for the pair (TurbScalarGradLimits below, its
            // least-squares flags left false), and takes that coefficient for the gradient a `linearUpwind` on
            // the field names; its SpalartAllmaras takes no limiter at all (gradNuTildaLULimitK and
            // gradNuTildaLapLimitK 0). Nothing checked these entries: `grad(k) leastSquares` ran as Gauss
            // linear, and a named gradient limited otherwise than grad(<field>) ran with grad(<field>)'s
            // coefficient, each under the case's name for it (found by default_audit, 2026-12-03).
            // Control BRAE_CONTROL_V2_TURB_GRAD_UNCHECKED=1: the check skipped, as before.
            static const bool turbGradUnchecked = std::getenv("BRAE_CONTROL_V2_TURB_GRAD_UNCHECKED") != nullptr;
            std::string schemesText;
            try
            {
                schemesText = readFvSchemesText(caseDir);
            }
            catch (...)
            {
                schemesText.clear();
            }
            if (!turbGradUnchecked && !schemesText.empty())
            {
                const bool sa = (model == "SpalartAllmaras");
                for (const std::string& key : keys)
                {
                    const std::string field = key.substr(8, key.size() - 9);   // div(phi,<field>)
                    const std::string gradField = "grad(" + field + ")";
                    scalar kField = 0.0;
                    const std::string badField = gradSchemeUnsupported(schemesText,
                                                                       gradField,
                                                                       &kField);
                    if (!badField.empty())
                    {
                        r.blockers.push_back("gradSchemes resolves `" + gradField + "` to `" + badField + "`; the "
                                             "rebuilt turbulence transport computes `Gauss linear` and "
                                             "`cellLimited Gauss linear <k>` only. Running it as Gauss linear "
                                             "would be another gradient under the case's name.");
                    }
                    else if (sa && kField > 0.0)
                    {
                        r.blockers.push_back("gradSchemes limits `" + gradField + "` (cellLimited " +
                                             std::to_string((double)kField) + "); the rebuilt SpalartAllmaras "
                                             "computes grad(nuTilda) unlimited.");
                    }
                    const TurbDivScheme ts = divTurbScheme(caseDir, key);
                    if (ts.scheme != "linearUpwind")
                    {
                        continue;
                    }
                    const std::string named = ts.gradName.empty() ? "default" : ts.gradName;
                    scalar kNamed = 0.0;
                    const std::string badNamed = gradSchemeUnsupported(schemesText,
                                                                       named,
                                                                       &kNamed);
                    if (!badNamed.empty())
                    {
                        r.blockers.push_back("`" + key + "` is linearUpwind on `" + named + "`, which gradSchemes "
                                             "resolves to `" + badNamed + "`; the rebuilt turbulence transport "
                                             "computes `Gauss linear` and `cellLimited Gauss linear <k>` only.");
                    }
                    else if (sa && kNamed > 0.0)
                    {
                        r.blockers.push_back("`" + key + "` is linearUpwind on `" + named + "`, limited (cellLimited " +
                                             std::to_string((double)kNamed) + "); the rebuilt SpalartAllmaras "
                                             "computes that gradient unlimited.");
                    }
                    else if (!sa && badField.empty() && std::fabs(kNamed - kField) > 1e-12)
                    {
                        r.blockers.push_back("`" + key + "` is linearUpwind on `" + named + "` (cellLimited "
                                             "coefficient " + std::to_string((double)kNamed) + ") while `" +
                                             gradField + "` resolves to " + std::to_string((double)kField) +
                                             "; the rebuilt turbulence transport applies grad(" + field +
                                             ")'s coefficient to both.");
                    }
                }
            }
            // kOmegaSSTLM's ReThetat and gammaInt go through div(phi,omega)'s scheme, limitedLinear at 1, on Gauss linear
            // gradients with no limiter. CONTROL BRAE_CONTROL_V2_LM_SCHEMES_UNCHECKED=1: unchecked, as before
            static const bool lmSchemesUnchecked = std::getenv("BRAE_CONTROL_V2_LM_SCHEMES_UNCHECKED") != nullptr;
            if (model == "kOmegaSSTLM" && lmSchemesUnchecked)
            {
                static bool said = false;
                if (!said)
                {
                    said = true;
                    std::printf("CONTROL BRAE_CONTROL_V2_LM_SCHEMES_UNCHECKED INJECTED: ReThetat's and gammaInt's "
                                "fvSchemes are not checked; this run's numbers are deliberately wrong\n");
                    std::fflush(stdout);
                }
            }
            if (model == "kOmegaSSTLM" && !lmSchemesUnchecked && !schemesText.empty())
            {
                const auto spelt = [](const TurbDivScheme& s)
                {
                    char c[32];
                    std::snprintf(c, sizeof(c), " %g", (double)s.coeff);
                    return (s.bounded ? "bounded " : "") + s.scheme + (s.scheme == "limitedLinear" ? c : "");
                };
                const TurbDivScheme om = divTurbScheme(caseDir, "div(phi,omega)");
                const bool corrected = laplacianScheme(caseDir).corrected;
                const auto grads = fvSchemesStatements(caseDir, "gradSchemes");
                for (const std::string f : {"ReThetat", "gammaInt"})
                {
                    const std::string key = "div(phi," + f + ")";
                    const TurbDivScheme ts = divTurbScheme(caseDir, key);
                    if (ts.scheme != om.scheme || ts.bounded != om.bounded
                        || (ts.scheme == "limitedLinear" && ts.coeff != 1.0))
                    {
                        r.blockers.push_back("`" + key + "` is `" + spelt(ts) + "`; the rebuilt kOmegaSSTLM transports "
                                             + f + " with div(phi,omega)'s `" + (om.bounded ? "bounded " : "")
                                             + om.scheme + "`"
                                             + (om.scheme == "limitedLinear" ? " at coefficient 1." : "."));
                    }
                    // grad(<f>) for limitedLinear's limiter and the corrected laplacian, and the one its linearUpwind names
                    std::vector<std::pair<std::string, std::string>> taken;
                    if (corrected || ts.scheme == "limitedLinear")
                    {
                        taken.emplace_back("grad(" + f + ")", "grad(" + f + ")");
                    }
                    if (ts.scheme == "linearUpwind")
                    {
                        taken.emplace_back(ts.gradName, "linearUpwind's gradient `" + ts.gradName + "`");
                    }
                    for (const auto& [g, said] : taken)
                    {
                        const std::string val = resolveGradSchemeEntry(grads, g);
                        if (val.empty() || !deviceDriverGaussUncomputed(val, true).empty())
                        {
                            r.blockers.push_back("kOmegaSSTLM's " + f + ": " + said + " resolves to `" + val + "`; the "
                                                 "rebuilt kOmegaSSTLM takes it as Gauss linear, unlimited.");
                        }
                    }
                }
            }
        }
    }

    // --- coupled patches ----------------------------------------------------------------------
    {
        PrimitiveMesh m;
        try { m.read(caseDir + "/constant/polyMesh"); }
        catch (const std::exception& e)
        {
            r.blockers.push_back(std::string("cannot read the mesh: ") + e.what());
            r.supported = r.blockers.empty();
            return r;
        }
        for (const auto& b : m.patches())
            if (isCoupledInterfaceType(b.type) || b.type == "processor")
                r.blockers.push_back("patch `" + b.name + "` is of coupled type `" + b.type +
                                     "`; the rebuilt components handle no coupled interfaces.");
    }

    // fixedFluxPressure is SUPPORTED here now: the factory builds the real FixedFluxPressurePatchField
    // (which itself refuses any driver that never calls constrainPressure), pEqn.cu runs
    // deviceConstrainPressure at pEqn.H:21, and ffpi_vs_openfoam gates this path against real OpenFOAM
    // on validation/simpleBoxP. The envelope used to refuse the whole case on a raw substring of the
    // 0/p text -- the OVER-BROAD refusal the census called it.

    // --- substitutions that are supported but must be SAID ------------------------------------
    if (const FoamDict* solvers = fvSolution.subDict("solvers"))
        if (const FoamDict* ps = solvers->subDict("p"))
        {
            const std::string sel = ps->wordOr("solver", "");
            if (sel == "GAMG")
                r.notices.push_back("system/fvSolution asks for `GAMG` on p; brae runs an "
                                    "AMG-preconditioned PCG instead. Same operator, different Krylov "
                                    "method and iteration count.");
        }
    // THE SMOOTHER: nothing to announce any more. brae runs a `smoothSolver` with a GaussSeidel-family
    // smoother through deviceSymGaussSeidel, which is OpenFOAM's smoothSolver STOPPING RULE around
    // OpenFOAM's OWN sweep, level-scheduled onto the device (device_sym_gauss_seidel.cuh) -- in whichever
    // of the two variants the case named: symGaussSeidelSmoother.C's ascending-then-descending walk, or
    // GaussSeidelSmoother.C's ascending-only one. tests/gs_ladder holds BOTH to OpenFOAM's own per-sweep
    // residual, at 2.8e-12 and its own ladder respectively.
    //
    // It used to be a MULTICOLOUR sweep for both names, and that was not a difference in cost: on
    // validation/T3A the colour order and the index order stop on opposite sides of the case's own
    // `relTol 0.1; maxIter 10` -- OpenFOAM reaches relTol 0.1 in 4-5 sweeps, the colour order needed 9-10
    // and so always took the cap, and brae limit-cycled at U 3.83e-01 where it now converges in 406
    // iterations at U 6.7e-05 against OpenFOAM's own answer.
    //
    // The turbulence nSweeps notice that stood here is GONE, not silenced: solvers/<field>/nSweeps now
    // reaches the transported scalars' solve (queue item 47), and a case that sets it -- or the smoother
    // variant -- differently on the two fields a model carries is refused by name rather than announced.

    r.supported = r.blockers.empty();
    return r;
}


bool simpleFoamV2Selected()
{
    const char* e = std::getenv("BRAE_SIMPLEFOAM_V2");
    return e && e[0] == '1';
}


namespace { double g_hookSeconds = 0.0; double g_refreshSeconds = 0.0; }

int runSimpleFoamV2(const std::string& caseDir)
{
    const EnvelopeReport env = simpleFoamV2Envelope(caseDir);
    for (const std::string& n : env.notices)
        std::printf("NOTICE (simpleFoam v2): %s\n", n.c_str());
    if (!env.supported)
    {
        std::string msg =
            "BRAE_SIMPLEFOAM_V2=1 selected the rebuilt simpleFoam, but this case is outside what it "
            "implements:\n";
        for (const std::string& b : env.blockers) msg += "  - " + b + "\n";
        msg += "Refusing rather than solving a different problem. Unset BRAE_SIMPLEFOAM_V2 to run the "
               "existing solver.";
        throw std::runtime_error(msg);
    }

    // ---- case setup --------------------------------------------------------------------------
    PrimitiveMesh m;  m.read(caseDir + "/constant/polyMesh");
    // a mappedWall is a wall (mappedWallPolyPatch.H:60-63), as the default path reads it (runMappedWallsAsWalls);
    // CONTROL BRAE_CONTROL_V2_MAPPED_WALL_AS_PATCH=1: left as read, as before
    if (std::getenv("BRAE_CONTROL_V2_MAPPED_WALL_AS_PATCH"))
    {
        std::printf("CONTROL BRAE_CONTROL_V2_MAPPED_WALL_AS_PATCH INJECTED: a mappedWall is read as a plain patch; this "
                    "run's numbers are deliberately wrong\n");
        std::fflush(stdout);
    }
    else
    {
        m.runMappedWallsAsWalls();
    }
    FvGeometry g;     g.build(m);
    const std::vector<FvPatch> fvp = buildPatches(m, g);
    const label nC = m.nCells();

    const FoamDict controlDict = readDict(caseDir + "/system/controlDict");
    setIOPrecision(controlDict.intOr("writePrecision", 6));   // OF TimeIO.C:375-383

    const FoamDict fvSolution  = readDict(caseDir + "/system/fvSolution");
    const FoamDict transport   = readDict(caseDir + "/constant/transportProperties");

    // OpenFOAM requires both entries: viscosityModel::New reads transportModel with dict.get (viscosityModelNew.C:43)
    // and Newtonian reads nu MUST_READ (Newtonian.C:56, dimensionedType.C:102-107). brae defaulted them to Newtonian
    // and 1e-5, which ran a case without a viscosity at a viscosity it never named.
    if (!transport.found("transportModel"))
    {
        throw std::runtime_error(
            "constant/transportProperties has no transportModel entry -- OpenFOAM requires one and stops "
            "(viscosityModelNew.C:43, dict.get<word>(\"transportModel\")); brae will not assume Newtonian.");
    }
    if (transport.wordOr("transportModel", "") != "Newtonian")
    {
        throw std::runtime_error("constant/transportProperties transportModel '" + transport.wordOr("transportModel", "")
                                 + "' is not supported -- brae is Newtonian-only. Only 'Newtonian' is supported.");
    }
    if (!transport.found("nu"))
    {
        throw std::runtime_error(
            "constant/transportProperties has no nu entry -- OpenFOAM's Newtonian model requires it and "
            "stops (Newtonian.C:56 reads it MUST_READ, dimensionedType.C:102-107); brae will not assume a viscosity.");
    }
    const scalar nu = transport.scalarOr("nu", 1e-5);
    const FoamDict* simpleDict = fvSolution.subDict("SIMPLE");

    // OF Time::setControls (Time.C:146-193): only `startFrom startTime` reads the dict entry;
    // `latestTime` scans the case's own numeric time directories and starts from the LAST. This returned
    // the literal "0", so a case restarted that way silently reread the initial field -- measured on
    // simpleBoxIO staged with 0/ and 7/ and endTime 10, real OpenFOAM starts at 7 and takes 3 steps
    // while this took 10 from 0. resolveStartTime is the helper the legacy driver already uses, so the
    // two paths cannot disagree about which directory a case restarts from.
    const StartTime start = resolveStartTime(caseDir, controlDict);
    const std::string startTime = start.name;
    const scalar startTimeVal = static_cast<scalar>(start.value);
    cpu::SimpleFields f = cpu::createFields(caseDir + "/" + startTime, simpleDict, m, g, fvp);

    cpu::SimpleControlDict cd = cpu::readSimpleControl(fvSolution);
    cpu::SimpleControl ctl(cd);

    // OF relaxes a FIELD only when the case NAMES a factor: GeometricField::relax() starts at
    // `scalar relaxCoeff = 1` and applies one only `if (mesh().relaxField(name, relaxCoeff))`, which is
    // `found(name) || found("default")` (solution.C:320-327). These defaulted to 0.7/0.3 instead, so a
    // case with no `relaxationFactors/fields` entry -- backwardFacingStep2D is one, as most SIMPLEC
    // cases are -- had its pressure correction cut to 0.3 of what OpenFOAM applies. Measured: after one
    // iteration that left p at 8.47 against OpenFOAM's 28.07 and |U| at 4.51 against 14.72, a ratio of
    // 3.31 = 1/0.3, and it cost roughly 3x the iterations to converge (V2 needed 3000 to reach the
    // agreement OpenFOAM has at ~1000). This is the same "the case NAMES a factor, not the factor is
    // below 1" rule the tree already applies to EQUATION relaxation, on the field side.
    scalar relaxU = 1.0, relaxP = 1.0;
    if (const FoamDict* rf = fvSolution.subDict("relaxationFactors"))
    {
        // `default` is part of the same lookup in OpenFOAM, so a case that names only a default gets it.
        if (const FoamDict* eq = rf->subDict("equations"))
            relaxU = eq->scalarOr("U", eq->scalarOr("default", relaxU));
        if (const FoamDict* fl = rf->subDict("fields"))
            relaxP = fl->scalarOr("p", fl->scalarOr("default", relaxP));
    }
    // SAID, not assumed. The other drivers print their relaxation and this one printed nothing, so the
    // 0.3 it was applying to a case that names no field factor was invisible in the log.
    std::printf("  relaxation: U %g (equations), p %g (fields)%s\n", (double)relaxU, (double)relaxP,
                relaxP == 1.0 ? "  -- the case names none, so OpenFOAM relaxes p not at all" : "");

    // endTime is an ABSOLUTE TIME and deltaT is the step between iterations -- not a run length and not
    // a count. Time::run() tests `value() < endTime_ - 0.5*deltaT_` (Time.C:785) and Time::operator++
    // advances the value by deltaT (Time.C:1067). This read endTime as the iteration COUNT and never
    // read deltaT at all: a restart at 269 with `endTime 1000` ran 1000 iterations where OpenFOAM runs
    // 731, and it invalidated a whole afternoon of restart measurements before anyone noticed
    // (REFUSALS.md item 39). Measured against real OpenFOAM on simpleBoxIO with residualControl emptied:
    // startTime 5 / endTime 8 / deltaT 1 -> OpenFOAM 3 iterations (Time = 6, 7, 8) against this driver's
    // 8; startTime 0 / endTime 2.5 / deltaT 0.5 -> OpenFOAM 5 ending at 2.5/ against 2 ending at 2/.
    const scalar endTimeVal = controlDict.scalarOr("endTime", 100);
    const scalar deltaT     = controlDict.scalarOr("deltaT", 1.0);
    if (deltaT <= 0.0)
        throw std::runtime_error(
            "controlDict deltaT = " + std::to_string(static_cast<double>(deltaT))
            + ". OpenFOAM advances the time by deltaT every iteration (Time.C:1067), so a non-positive "
              "step never reaches endTime.");
    // OF's own inequality, stepped OF's own way, rather than a rounded quotient: the two disagree at
    // (endTime - startTime)/deltaT = n + 0.5. Measured with startTime 0 / endTime 1 / deltaT 0.4 (ratio
    // exactly 2.5): OpenFOAM runs 2 iterations where std::lround gives 3. Accumulating deltaT rather
    // than multiplying it also reproduces OpenFOAM's own rounding drift.
    const label nSteps = static_cast<label>(openFoamNSteps(static_cast<double>(startTimeVal),
                                                          static_cast<double>(endTimeVal),
                                                          static_cast<double>(deltaT)));
    if (nSteps < 1)
        throw std::runtime_error(
            "controlDict endTime (" + WriteControl::timeName(endTimeVal) + ") is not beyond the start "
            "time (" + startTime + "): there is nothing to run. endTime is an ABSOLUTE time, not a "
            "number of iterations -- on a restart set it past the time you are restarting from.");
    // SAID, not assumed. The driver printed nothing about how long it was going to run, which is how an
    // 8-iteration run of a 3-iteration case went unnoticed.
    std::printf("  time: startTime %s, endTime %s, deltaT %g -> %d iterations\n",
                startTime.c_str(), WriteControl::timeName(endTimeVal).c_str(),
                static_cast<double>(deltaT), static_cast<int>(nSteps));

    // ---- MRF ---------------------------------------------------------------------------------
    // HOOK 1, UEqn.H:3 -- MRF.correctBoundaryVelocity(U). It runs HERE, before the device boundary is
    // built, because the included patch faces take the frame velocity Omega x (Cf - origin) and that
    // value has to be in the field the DeviceVectorBoundary is built from. brae's noSlip is a fixedValue
    // whose matrix coefficients come from its live value, exactly as OpenFOAM's does, so the assignment
    // reaches internalCoeffs/boundaryCoeffs.
    std::vector<cpu::MRF::Zone>  mrfZones;
    std::vector<DeviceMRFZone>   dMrf;
    {
        const std::vector<cpu::MRF::ZoneSpec> specs = cpu::MRF::readMRFProperties(caseDir + "/constant");
        if (!specs.empty())
        {
            const std::map<std::string, std::vector<label>> zoneMap =
                readCellZones(caseDir + "/constant/polyMesh");
            for (const cpu::MRF::ZoneSpec& sp : specs)
            {
                const auto it = zoneMap.find(sp.cellZone);
                if (it == zoneMap.end())
                    throw std::runtime_error(
                        "simpleFoam v2: MRF cellZone `" + sp.cellZone +
                        "` is not in constant/polyMesh/cellZones.");
                mrfZones.push_back(cpu::MRF::buildZone(sp, it->second, m, fvp));
            }
            cpu::MRF::correctBoundaryVelocity(f.U, mrfZones, fvp);
            for (const cpu::MRF::Zone& z : mrfZones)
            {
                dMrf.push_back(buildDeviceMRFZone(z, m, g, fvp));
            }
            std::printf("  MRF: %zu zone(s)", mrfZones.size());
            for (const cpu::MRF::Zone& z : mrfZones)
            {
                std::printf("   Omega (%.4g %.4g %.4g) over %zu cells",
                            z.Omega.x, z.Omega.y, z.Omega.z, z.cells.size());
            }
            std::printf("\n");
        }
    }

    // ---- device state ------------------------------------------------------------------------
    const DeviceMesh dm = buildDeviceMesh(m, g, fvp);
    // NOT const: the freestream family's per-face valueFraction is recomputed every iteration from the
    // flow angle, which writes into these (deviceUpdateMixedFreestream).
    DeviceVectorBoundary dbU = buildDeviceVectorBoundary(f.U, fvp, g);
    DeviceBoundary dbP = buildDeviceBoundary(f.p, fvp, g);
    // Does any patch actually carry a mixed BC? Only then is the per-step update worth running.
    bool hasMixedBC = false;
    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
    {
        if (f.U.boundary[pi]->bcCategory() == 5 || f.p.boundary[pi]->bcCategory() == 5) hasMixedBC = true;
    }

    // ---- flowRateInletVelocity ---------------------------------------------------------------
    // OpenFOAM recomputes this inlet inside every momentum matrix constructor and ASSIGNS the patch
    // value there (flowRateInletVelocityFvPatchVectorField.C:195-196), so the case file's `value` is a
    // seed that survives only until the first assembly. V2 had no flowRate code AT ALL and no refusal
    // either, so such an inlet stayed at that seed for the whole run: measured on validation/incFR
    // against real simpleFoam, seed (5 0 0) against OpenFOAM's 5.166, U 1.10e-02 at iteration 1 growing
    // to 3.28e-02 -- a case simply running at the wrong flow rate, silently.
    //
    // THE DIVISOR. simpleFoam registers no volScalarField `rho`, so OpenFOAM's updateCoeffs takes either
    // the volumetric branch (:208-210, rho is literally one{}) or the rhoInlet constant (:233); the live
    // density branch (:215-220) is unreachable here. Both are constant over the run, which is why one
    // scalar per patch is enough -- but it is still applied every iteration, where OpenFOAM applies it.
    std::vector<DeviceBuffer<scalar>> frMask;
    std::vector<scalar>               frAvgU;
    DeviceBuffer<scalar>              frNx, frNy, frNz;
    {
        std::vector<scalar> nx, ny, nz;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type)) continue;
            for (label i = 0; i < fvp[pi].size; ++i)
            {
                nx.push_back(fvp[pi].nf[i].x);
                ny.push_back(fvp[pi].nf[i].y);
                nz.push_back(fvp[pi].nf[i].z);
            }
        }
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (!f.U.boundary[pi]->isFlowRateInlet()) continue;
            const bool   isMass   = f.U.boundary[pi]->flowRateIsMass();
            const scalar rhoInlet = f.U.boundary[pi]->flowRateRhoInlet();
            // OpenFOAM FatalErrors on a mass rate it cannot divide (.C:225-231), and with `rhoInlet 0`
            // it divides by zero and writes inf/nan while exiting 0 -- checked on this fixture. Neither
            // is a run worth producing, so both are refused by name.
            if (isMass && !(rhoInlet > 0.0))
                throw std::runtime_error(
                    std::string("brae (simpleFoam v2): flowRateInletVelocity on patch '") + fvp[pi].name
                    + "' gives a massFlowRate, and simpleFoam registers no density field to divide it by. "
                      "OpenFOAM needs a positive `rhoInlet` here and fails without one "
                      "(flowRateInletVelocityFvPatchVectorField.C:225-231); with `rhoInlet 0` it divides "
                      "by zero and writes inf. Supply a positive rhoInlet, or use volumetricFlowRate.");
            std::vector<scalar> mask(nx.size(), scalar(0));
            scalar sumRhoA = 0.0;
            label bi = 0;
            for (std::size_t pj = 0; pj < fvp.size(); ++pj)
            {
                if (isCoupledInterfaceType(fvp[pj].type)) continue;
                for (label i = 0; i < fvp[pj].size; ++i, ++bi)
                    if (pj == pi)
                    {
                        mask[static_cast<std::size_t>(bi)] = fvp[pj].magSf[i];
                        sumRhoA += (isMass ? rhoInlet : scalar(1)) * fvp[pj].magSf[i];
                    }
            }
            if (!(sumRhoA > 0.0)) continue;
            frMask.emplace_back();
            frMask.back().copyFrom(mask);
            frAvgU.push_back(-f.U.boundary[pi]->flowRateValue() / sumRhoA);
        }
        if (!frMask.empty()) { frNx.copyFrom(nx); frNy.copyFrom(ny); frNz.copyFrom(nz); }
    }

    SolverFields gf;
    {
        std::vector<scalar> ux(nC), uy(nC), uz(nC);
        for (label c = 0; c < nC; ++c)
        { ux[c] = f.U.internal[c].x; uy[c] = f.U.internal[c].y; uz[c] = f.U.internal[c].z; }
        gf.Ux.copyFrom(ux); gf.Uy.copyFrom(uy); gf.Uz.copyFrom(uz);
        gf.p.copyFrom(f.p.internal);
        gf.phiInt.copyFrom(f.phi.internal);
        std::vector<scalar> pb;
        for (const auto& v : f.phi.boundary) for (scalar x : v) pb.push_back(x);
        pb.resize(dm.nBndFaces, 0.0);
        gf.phiBnd.copyFrom(pb);
    }
    // pressureInletOutletVelocity runs here as zeroGradient, OpenFOAM's form on outflow only (valueFraction
    // neg(phi)*(I - nn), pressureInletOutletVelocityFvPatchVectorField.C:180): a face's inflow stops the run
    std::vector<std::pair<std::size_t, std::size_t>> piovFaces;   // (boundary slot, patch)
    {
        std::size_t bi = 0;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type)) continue;
            const bool piov =
                dynamic_cast<const PressureInletOutletVelocityPatchField<vector>*>(f.U.boundary[pi].get()) != nullptr;
            for (label i = 0; i < fvp[pi].size; ++i, ++bi)
                if (piov) piovFaces.emplace_back(bi, pi);
        }
    }
    const bool piovRunOn = std::getenv("BRAE_CONTROL_V2_UNVALIDATED_UNREFUSED") != nullptr;
    const auto piovInflowStop = [&](label it)
    {
        if (piovFaces.empty() || piovRunOn) return;
        const std::vector<scalar> pb = gf.phiBnd.host();
        for (const auto& fp : piovFaces)
            if (fp.first < pb.size() && pb[fp.first] < scalar(0))
                throw std::runtime_error("brae (simpleFoam v2): U patch '" + fvp[fp.second].name + "' is "
                    "`pressureInletOutletVelocity` with an inflow face at iteration " + std::to_string(it) + ", whose "
                    "directionMixed update this driver does not run; the default simpleFoam path runs it.");
    };

    const FoamDict turbProps = readDict(caseDir + "/constant/turbulenceProperties");
    const bool ras = (turbProps.wordOr("simulationType", "laminar") == "RAS");

    std::vector<scalar> nuEffC(nC, nu);
    std::vector<std::vector<scalar>> nuEffB(fvp.size());
    for (std::size_t pi = 0; pi < fvp.size(); ++pi) nuEffB[pi].assign(fvp[pi].size, nu);
    const SurfaceScalarField nuFace = cpu::effectiveFaceViscosity(nuEffC, nuEffB, m, g, fvp);

    std::vector<scalar> nuBndFlat;
    for (const auto& v : nuEffB) for (scalar x : v) nuBndFlat.push_back(x);
    nuBndFlat.resize(dm.nBndFaces, nu);

    DeviceBuffer<scalar> dNuCell(nuEffC), dNuFace(nuFace.internal), dNuBnd(nuBndFlat);

    std::vector<label> takeU, adjustable;
    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        for (label i = 0; i < fvp[pi].size; ++i)
        {
            takeU.push_back(f.U.boundary[pi]->assignable() ? 0 : 1);
            // adjustPhi's predicate needs BOTH halves (adjustPhi.C:59): mixed fixesValue() is TRUE
            // and inletOutlet inherits it, so fixesValue alone marked an inletOutlet outlet as FIXED
            // outflow -- deviceAdjustPhi then had nothing adjustable and refused a case OpenFOAM
            // solves (measured on simpleBoxIO: "adjustable mass outflow 0.000000"). The rho mirror's
            // mask builder (rhoCreateFields.cu) had it right; this one predates it.
            adjustable.push_back(
                (f.U.boundary[pi]->fixesValue() && !f.U.boundary[pi]->isInletOutlet()) ? 0 : 1);
        }
    takeU.resize(dm.nBndFaces, 0);
    adjustable.resize(dm.nBndFaces, 0);
    DeviceBuffer<label> dTakeU(takeU), dAdjust(adjustable);

    // ---- turbulence: k-epsilon on the device, behind the driver's hook ------------------------
    //
    // The hook exists so the driver never names a model (that is what made the old solver a god object).
    // Everything the model needs is set up here and captured; the driver only knows that SOMETHING runs
    // at the end of the iteration, which is where simpleFoam.C:94 calls turbulence->correct().
    //
    // The hook also owns the nuEff REFRESH. The driver reads nuEff through pointers, so updating those
    // buffers here is what makes the coupling lagged in the right direction: iteration n+1's momentum
    // equation sees the nut this correct() just produced, and nothing else in the loop has to know.
    GeometricField<scalar> kF, epsF, nutF;
    DeviceBuffer<scalar> dK, dEps, dNut;
    DeviceWallData wall;
    DeviceBoundary dbK, dbEps, dbNut;
    DeviceBuffer<label> bndIsWall;
    DeviceBuffer<scalar> bndY;
    // THE NUT WALL FUNCTION THE CASE ASKS FOR. This driver had no selector at all: refreshBoundaryNut
    // ran the k-based deviceBoundaryNut whatever 0/nut said, and every turbulence correct() below was
    // handed `nutWall = 0` (nutk) for its near-wall production. So a nutUBlendedWallFunction case got
    // BOTH the wall viscosity and the near-wall G0 from the wrong formula -- measured on
    // backwardFacingStep2D as a wall nut of 0.000e+00 where the dispatching path gives up to 1.5e-01.
    // Derived through the SAME selectNutWall the other drivers use (turbulence_setup.cuh), so the two
    // cannot disagree about what the case asked for.
    NutWall v2NutWall = NutWall::Nutk;
    scalar relaxK = 0.7, relaxEps = 0.7;
    scalar relaxReThetat = 0.0, relaxGammaInt = 0.0;   // kOmegaSSTLM's, each under its own name; 0 is unrelaxed
    // k/epsilon linear-solver settings, read from fvSolution below. Declared here because the turbulence
    // hook is a lambda defined above that point and captures them by reference; it does not run until the
    // outer loop, by which time they are set.
    scalar tolKE = 1e-10, relTolKE = 0.0;
    bool   gsKE  = false;
    // kOmegaSSTLM's ReThetat and gammaInt, each on its own entry (v2TransitionSolve); null runs k's rule
    ScalarSolveSettings v2ReThetatSolve{}, v2GammaIntSolve{};
    const ScalarSolveSettings* v2ReThetatEntry = nullptr;
    const ScalarSolveSettings* v2GammaIntEntry = nullptr;
    // div(phi,k) / div(phi,<second>): scheme, its coefficient as the device's twoByk, and `bounded`.
    bool   limitedK = false, limitedEps = false;
    bool   boundedK = false, boundedEps = false;
    // `Gauss linearUpwind grad(<var>)` on the turbulence scalar: upwind's MATRIX plus a deferred gradient
    // correction. Module 2 reads it; declared here with the rest of the scheme state.
    bool   linearUpwindK = false, linearUpwindEps = false;
    // The case's laplacianScheme, read ONCE here because both the turbulence hook and the momentum /
    // pressure equations need it. OpenFOAM applies it to every laplacian in the case, the turbulence
    // ones included; this driver applied it only to momentum and pressure.
    bool   nonOrthLaplacian = false;
    scalar snGradLimitK = 0.0;
    {
        const LaplacianScheme lapS = laplacianScheme(caseDir);
        nonOrthLaplacian = lapS.corrected;
        snGradLimitK     = lapS.limitCoeff;
    }
    // ...and the closures' laplacians, which took the whole correction under `limited corrected <psi>` (limitedSnGrad.C:48-58):
    // the cap in the closures' convention, 1 for `corrected` (this path's `limited 0` is uncorrected, nonOrthLaplacian false)
    const scalar closureLapLimit = (snGradLimitK > scalar(0) && snGradLimitK < scalar(1)) ? snGradLimitK : scalar(1);
    // The `grad(U)` ENTRY's limiter coefficient, read once here because everything that takes
    // fvc::grad(U) needs it: divDevReff's explicit dev2 term (linearViscousStress.C:114), the closures'
    // strain and production (kOmegaSSTBase.C:522, kEpsilon.C:237, SpalartAllmarasBase.C:461), the
    // startup correctNut, and the SST's `calculated` nut boundary. Every one of them ran the UNLIMITED
    // gradient while the driver printed the case's coefficient. NOT the same lookup as
    // linearUpwindGradUnsupported's, which resolves the word linearUpwind names -- on rotorDisk they
    // differ. Any unsupported form is refused by the envelope above, so a nonzero here is a coefficient
    // brae computes.
    scalar gradUSchemeLimit = 0.0;
    gradUSchemeUnsupported(caseDir, &gradUSchemeLimit);
    const scalar gradUCaseLimit = gradUSchemeLimit;
    scalar gradUDivDevLimit = gradUSchemeLimit;
    // BRAE_CONTROL_GRADU_LIMIT_IGNORED, closure_gradlimit_vs_openfoam's CONTROL and deliberately wrong: the
    // case's grad(U) limiter dropped again, as this driver ran before 2026-09-04 -- `1` at every site,
    // `closure` in the closures only (strain, production, the start-up correctNut, the SST's calculated nut
    // boundary), `divdev` in divDevReff's dev2 term only. The setup line still prints the case's
    // coefficient, as the defect did.
    if (const char* c = std::getenv("BRAE_CONTROL_GRADU_LIMIT_IGNORED"))
    {
        const std::string which(c);
        if (which != "1" && which != "closure" && which != "divdev")
        {
            throw std::runtime_error("brae: BRAE_CONTROL_GRADU_LIMIT_IGNORED=" + which
                                     + " is none of 1, closure, divdev.");
        }
        if (which != "divdev")
        {
            gradUSchemeLimit = 0.0;
        }
        if (which != "closure")
        {
            gradUDivDevLimit = 0.0;
        }
        std::printf("brae CONTROL: BRAE_CONTROL_GRADU_LIMIT_IGNORED=%s, the case's grad(U) limiter dropped in %s\n",
                    which.c_str(),
                    which == "1" ? "divDevReff and the closures" : (which == "closure" ? "the closures"
                                                                                       : "divDevReff"));
    }
    // The TRANSPORTED scalars' own `grad(<var>)` entries, which feed their limitedLinear weight, their
    // linearUpwind correction and the non-orthogonal laplacian correction. brae carries ONE coefficient
    // for the pair, so a case that limits them differently is refused by name rather than run with
    // whichever one was read first. windAroundBuildingsBox limits all three at 1.
    // Declared here so the turbulence hook can capture it; RESOLVED below, once the model is known --
    // the two entries to compare are the two variables the model actually transports, and `grad(omega)`
    // means nothing to a kEpsilon case.
    scalar gradScalarSchemeLimit = 0.0;
    // fvSolution solvers/<field>/nSweeps for the TRANSPORTED turbulence scalars. brae holds ONE value
    // for the pair the model carries, so a case that sets them differently is refused rather than run
    // with whichever was read first.
    int nSweepsKE = 1;
    // fvSolution's `preconditioner DILU` on U and on the transported pair (item 74). One level schedule
    // per mesh serves both; null keeps the diagonal, which is what this driver always ran.
    bool diluU = false, diluKE = false;
    int  polyDegKE = 1;                 // the Neumann series' degree; 1 == plain Jacobi
    // ...and WHICH of OF's two GaussSeidel smoothers the pair named. symGaussSeidelSmoother.C sweeps up
    // then back down; GaussSeidelSmoother.C sweeps up ONLY. Different smoothers, one value for the pair.
    bool gsKESym = true;
    scalar twoBykK = 2.0, twoBykEps = 2.0;
    bool   sstModel = false;
    // OF RAS/turbulence: false freezes the model (correct() returns immediately). Declared here so the
    // turbulence hook can capture it; read below, once the RAS dictionary is in hand.
    bool   turbulenceOn = true;
    // SpalartAllmaras transports ONE scalar, nuTilda, and rides the k slot; the epsilon slot is unused.
    bool   saModel = false;
    // kOmegaSSTLM rides the kOmegaSST slots (omega in the `epsilon` slot) and adds two transported
    // scalars of its own plus gammaIntEff, which is NOT read from a file: OpenFOAM constructs it zero.
    bool   lmModel = false;
    DeviceBuffer<scalar> dReThetat, dGammaInt, dGammaIntEff;
    DeviceBoundary       dbReThetat, dbGammaInt;
    KOmegaSSTLMCoeffs lmCoeffs;
    cpu::SA::Coeffs saCoeffs;
    // nutUSpaldingWallFunction faces, and their wall distance. See where they are built for why the mask
    // is keyed off nut's BC rather than the patch type.
    bool   hasSpaldingWall = false;
    DeviceBuffer<label>  spaldingIsWall;
    DeviceBuffer<scalar> spaldingY;
    SpaldingFaceControls spaldingControls;   // each nutUSpaldingWallFunction patch's own tolerance and maxIter, per boundary face
    NutWallFaceCoeffs nutFaceCo;   // each nut wall function patch's own Cmu, kappa, E and nutUBlended's n, per boundary face
    std::string secondField = "epsilon";
    KOmegaSSTCoeffs sstCoeffs;
    KEpsilonCoeffs  keCoeffs;
    DeviceBuffer<scalar> dY;             // cell wall distance -- kOmegaSST's F1/F2 need it per CELL

    // OpenFOAM prints an Initial residual for every turbulence solve; comparing those against its log is
    // how this path is checked against the oracle (tests/boundary_nut_vs_openfoam.sh).
    const bool printTurbResid = std::getenv("BRAE_TURB_RESID") != nullptr;

    // atmNutkWallFunction parameters, read from 0/nut's own boundary below (OF decides the wall model
    // per BC, not per turbulence model).
    AtmNutkWall atmNutk;

    // nut at boundary FACES, read twice per outer iteration: once as the k/epsilon patch diffusivity
    // (before the solve) and once for the momentum nuEff (after it). Declared out here with the rest of
    // the hook's state because the `if (ras)` block below only FILLS it -- the hook itself runs later.
    bool hasNutCalc = false;
    bool keNut = false;
    DeviceBuffer<label>  nutCalcMask;
    DeviceBuffer<scalar> nb, nutKb, nutEb, sstGradU;
    // SA's nut = nuTilda*fv1 field assignment, kept apart from nb so nb can carry the previous wall nut
    // into the Spalding warm start.
    DeviceBuffer<scalar> saNutAssigned;
    // SpalartAllmaras: the mode and ref of each face's own nut condition off a wall (deviceNutSAPatches)
    DeviceBuffer<label> saNutMode;
    DeviceBuffer<scalar> saNutRef;
    bool saNutOwn = false;
    // CONTROL BRAE_CONTROL_V2_SA_NUT_HELD=1: with no Spalding wall the boundary nut stays as read, as before
    const bool saNutHeld = std::getenv("BRAE_CONTROL_V2_SA_NUT_HELD") != nullptr;
    // CONTROL BRAE_CONTROL_V2_TURB_IO_LAGGED=1: the closures' inletOutlet faces keep the loop head's flux, as before
    const bool turbIoLagged = std::getenv("BRAE_CONTROL_V2_TURB_IO_LAGGED") != nullptr;
    if (turbIoLagged)
    {
        std::printf("CONTROL BRAE_CONTROL_V2_TURB_IO_LAGGED INJECTED: the turbulence fields' inletOutlet faces switch on "
                    "the previous iteration's flux; this run's numbers are deliberately wrong\n");
        std::fflush(stdout);
    }
    // CONTROL BRAE_CONTROL_V2_LM_IO_UNSWITCHED=1: ReThetat's and gammaInt's inletOutlet faces keep their start, as before
    const bool lmIoUnswitched = std::getenv("BRAE_CONTROL_V2_LM_IO_UNSWITCHED") != nullptr;
    if (lmIoUnswitched)
    {
        std::printf("CONTROL BRAE_CONTROL_V2_LM_IO_UNSWITCHED INJECTED: ReThetat's and gammaInt's inletOutlet faces never "
                    "switch on the flux; this run's numbers are deliberately wrong\n");
        std::fflush(stdout);
    }
    auto refreshBoundaryNut = [&]()
    {
        if (keNut)
        {
            deviceBCValue(dbK, dK, nutKb);
            deviceBCValue(dbEps, dEps, nutEb);
        }
        // SpalartAllmaras does NOT go through the k-based wall nut: its wall treatment is
        // nutUSpaldingWallFunction, and its non-wall faces take the nut = nuTilda*fv1 field assignment.
        // Running deviceBoundaryNut first would overwrite nb with cell values, destroying the previous
        // WALL nut that Spalding's Newton warm-starts from -- OpenFOAM seeds it from nut_ itself, and
        // seeding from the adjacent cell instead leaves the wall 14% out at convergence.
        if (!saModel && (v2NutWall == NutWall::Spalding || v2NutWall == NutWall::Blended)
            && nb.size() != static_cast<std::size_t>(dm.nBndFaces))
        {
            // The first uTau iteration starts from the nut as read (nutUSpaldingWallFunctionFvPatchScalarField.C:135,
            // nutUBlendedWallFunctionFvPatchScalarField.C:95); CONTROL BRAE_CONTROL_V2_WALL_NUT_ZERO_SEED=1: from zero
            if (std::getenv("BRAE_CONTROL_V2_WALL_NUT_ZERO_SEED"))
            {
                std::printf("CONTROL BRAE_CONTROL_V2_WALL_NUT_ZERO_SEED INJECTED: the wall nut iteration starts from zero; "
                            "this run's numbers are deliberately wrong\n");
                std::fflush(stdout);
            }
            else
            {
                std::vector<scalar> nb0;
                for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                {
                    if (isCoupledInterfaceType(fvp[pi].type)) continue;
                    const std::vector<scalar>& fb = nutF.boundary[pi]->value();
                    nb0.insert(nb0.end(), fb.begin(), fb.end());
                }
                nb0.resize(dm.nBndFaces, 0.0);
                nb.copyFrom(nb0);
            }
        }
        // The BC's own function, not the k-based one for everything. Each kernel rewrites every WALL
        // face and leaves the rest to the branch below, exactly as the dispatching driver does.
        if (!saModel && v2NutWall == NutWall::Spalding)
        {
            SpalartAllmarasCoeffs dsp;
            dsp.kappa = keCoeffs.kappa;
            dsp.E     = keCoeffs.E;
            deviceBoundaryNutSpalding(dbU, bndIsWall, bndY, gf.Ux, gf.Uy, gf.Uz,
                                      dNut, nu, dsp, nb, spaldingControls, nullptr, nullptr, &nutFaceCo);
        }
        else if (!saModel && v2NutWall == NutWall::Blended)
            deviceBoundaryNutBlended(dbU, bndIsWall, bndY, gf.Ux, gf.Uy, gf.Uz, dNut, nu,
                                     keCoeffs.kappa, keCoeffs.E, nb, nullptr, nullptr, &nutFaceCo);
        else if (!saModel && v2NutWall == NutWall::NutU)
            deviceBoundaryNutU(dbU, bndIsWall, bndY, gf.Ux, gf.Uy, gf.Uz, dNut, nu,
                               keCoeffs.kappa, keCoeffs.E, nb, nullptr, nullptr, WallBlender{}, &nutFaceCo);
        else if (!saModel)
        deviceBoundaryNut(dbNut, bndIsWall, bndY, dK, dNut, nu, nb,
                          keCoeffs, atmNutk,
                          /*nuFace*/nullptr,
                          keNut ? &nutCalcMask : nullptr,
                          keNut ? &nutKb : nullptr,
                          keNut ? &nutEb : nullptr,
                          WallBlender{}, &nutFaceCo);
        // nutLowReWallFunction: calcNut() is Zero UNCONDITIONALLY on every model. The k-based branch
        // above still runs in full so the calculated/inlet faces keep their values; only the WALL faces
        // are then zeroed, which is what OpenFOAM writes there.
        if (!saModel && v2NutWall == NutWall::LowRe && bndIsWall.size() == nb.size())
        {
            DeviceBuffer<scalar> keepNb;
            deviceCopy(keepNb, nb);
            cudaCheck(cudaMemsetAsync(nb.data(), 0, nb.size()*sizeof(scalar), cudaStreamPerThread),
                      "v2 nutLowRe wall nut");
            deviceSelectFixedFlux(bndIsWall, keepNb, nb);   // non-wall faces keep what they had
        }

        // SpalartAllmaras: nut_ = nuTilda*fv1 is a FIELD ASSIGNMENT, so EVERY boundary face takes
        // nuTilda's own patch value -- not the adjacent cell's, which is what deviceBoundaryNut leaves
        // there for a non-wall patch. Measured on airFoil2D: the outlet's nuEff was 2.88e-01 away from
        // what the nut field itself carried, on a nut of order 1e-03. Same defect class as kEpsilon's
        // DkEff(patchi) and the SST's; SA just reaches it through a different expression.
        // Into its OWN buffer, not into nb: nb still holds the previous iteration's wall nut, and the
        // Spalding Newton below warm-starts from it exactly as OpenFOAM does. Overwriting nb here cold-
        // started that iteration at ~0 (nuTilda is fixedValue ZERO at a wall) and its 10 iterations with a
        // 1% early-out then landed on 4.86e-06 where OpenFOAM has 4.55e-03 -- a thousandfold.
        if (saModel)
        {
            // nb carries the previous iteration's boundary nut -- the Spalding seed. Seeded once from
            // the nut field the case shipped, exactly what OpenFOAM starts from.
            if (nb.size() != static_cast<std::size_t>(dm.nBndFaces))
            {
                std::vector<scalar> nb0;
                for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                {
                    if (isCoupledInterfaceType(fvp[pi].type)) continue;
                    const std::vector<scalar>& fb = nutF.boundary[pi]->value();
                    nb0.insert(nb0.end(), fb.begin(), fb.end());
                }
                nb0.resize(dm.nBndFaces, 0.0);
                nb.copyFrom(nb0);
            }
            DeviceBuffer<scalar> ntB;
            deviceBCValue(dbK, dK, ntB);
            deviceNutSABoundary(ntB, nullptr, nu, saCoeffs.Cv1, saNutAssigned);
            if (saNutOwn)
            {
                deviceNutSAPatches(saNutMode, saNutRef, dbK.faceCell, dNut, gf.phiBnd, saNutAssigned);
            }
            // with no Spalding wall nothing below writes nb, which held the nut as read (1.0 off on the outlet)
            if (!hasSpaldingWall && !saNutHeld)
            {
                deviceCopy(nb, saNutAssigned);
            }
        }

        // ...and THEN correctBoundaryConditions(): correctNut writes nut_ = nuTilda*fv1, and nuTilda is
        // fixedValue ZERO at a wall -- so the assignment leaves the wall with NO eddy viscosity. OF then
        // runs correctBoundaryConditions(), and nutUSpaldingWallFunction overwrites that from Spalding's
        // law (~4.5e-03 on airFoil2D). Measured on the host reference, taking the assignment instead cost
        // 268x on U, 598x on p and 35x on nuTilda end to end.
        if (saModel && hasSpaldingWall)
        {
            SpalartAllmarasCoeffs dsaW;
            dsaW.kappa = saCoeffs.nutKappa;
            dsaW.E     = saCoeffs.E;
            // The kernel rewrites EVERY face: wall faces from Spalding's law seeded by whatever nb
            // already holds, and every other face from `nutFile` -- or, without it, from the adjacent
            // CELL, which would discard the field assignment.
            deviceBoundaryNutSpalding(dbU, spaldingIsWall, spaldingY, gf.Ux, gf.Uy, gf.Uz,
                                      dNut, nu, dsaW, nb, spaldingControls, nullptr, &saNutAssigned, &nutFaceCo);
        }

        // kOmegaSST's `calculated` patches carry a1*k_b/max(a1*om_b, b1*F2_b*sqrt(S2_b)) -- a different
        // expression from kEpsilon's Cmu*k_b^2/eps_b, and one that needs the BOUNDARY F2 and S2 (hence
        // the boundary gradU). Overwrites those faces only; walls keep the wall-function value above.
        // The tutorials ship the inlet as `calculated; value uniform 0`, so without this a run started
        // from 0/ carries zero eddy viscosity on the inlet for its whole length.
        if (sstModel && hasNutCalc)
        {
            deviceBCValue(dbK, dK, nutKb);
            deviceBCValue(dbEps, dEps, nutEb);
            deviceGradU(dm, dbU, gf.Ux, gf.Uy, gf.Uz, sstGradU);
            // cellLimitedGrad limits the INTERIOR and rebuilds the boundary from it
            // (cellLimitedGrad.C:224-226), so a limited interior against an unlimited boundary would be
            // neither scheme. backwardFacingStep2D ships `calculated` nut on two patches, which is
            // exactly where that would show.
            if (gradUSchemeLimit > 0.0)
                deviceCellLimitGradU(dm, dbU, gf.Ux, gf.Uy, gf.Uz, sstGradU, gradUSchemeLimit);
            deviceSSTNutBoundary(dbU, nutKb, nutEb, dY, nullptr, nu,
                                 sstGradU, static_cast<int>(nC), gf.Ux, gf.Uy, gf.Uz,
                                 nutCalcMask, sstCoeffs, dNut, nb);
        }
    };

    StepInput in;
    in.mrf = dMrf.empty() ? nullptr : &dMrf;
    // The momentum components OpenFOAM SOLVES, from the same EMPTY patches polyMesh::calcDirections
    // reads (polyMesh.C:75-118). Derived here, where the patches are, because gpu::simpleStep sees only
    // the DeviceMesh and cannot recover a patch type from it. Wedge patches are deliberately not
    // consulted: they knock out geometricD_ only (polyMesh.C:128-141), so an axisymmetric case still
    // solves all three.
    {
        const SolutionDirections sd = solutionDirections(fvp);
        for (int cmpt = 0; cmpt < 3; ++cmpt) in.solutionD[cmpt] = sd.d[cmpt];
        if (!sd.valid(0) || !sd.valid(1) || !sd.valid(2))
            std::printf("  empty patches knock out a solution direction: U is solved in (%s%s%s) only, "
                        "as fvMatrix<vector>::solveSegregated does\n",
                        sd.valid(0) ? "x" : "", sd.valid(1) ? "y" : "", sd.valid(2) ? "z" : "");
    }
    if (ras)
    {
        // kOmegaSST's second transport variable is omega, and brae holds it in the same slot epsilon
        // uses -- the fused device correct() for each model takes that slot and knows what it means.
        // `ras` here is the simulationType switch, not the dict -- the RAS sub-dictionary is re-fetched.
        const FoamDict* rasDict = turbProps.subDict("RAS");
    // The same three floors the shared reader takes, through the same function -- this driver parses
    // turbulenceProperties itself, and a key read only by the shared parser is a key this driver
    // silently ignores (turbulence_setup.cuh, readTurbulenceMinima has why that is one function).
    readTurbulenceMinima(rasDict, keCoeffs.kMin, keCoeffs.epsilonMin, sstCoeffs.omegaMin);
    sstCoeffs.kMin = keCoeffs.kMin;
        // OF's RAS `turbulence` switch (RASModel.C:70, getOrDefault<Switch>("turbulence", true)). `off`
        // does NOT mean laminar: every model's correct() returns immediately on it (kEpsilon.C:216,
        // kOmegaSSTBase.C:502, kOmegaSSTLM.C:602, SpalartAllmarasBase.C:442) while the model still
        // exists, so k / epsilon|omega / nuTilda and the transition scalars keep the values they were
        // constructed with, and nut is whatever validate() -- which simpleFoam.C:92 calls BEFORE the
        // loop, and which is correctNut() -- made of them. The momentum equation then runs on that
        // frozen eddy viscosity for the whole run.
        //
        // This was read by turbulence_setup.cuh and announced there as "the model is FROZEN", but the
        // only consumer of that flag was the LEGACY driver (device_simple_foam.cu). This driver corrected
        // the turbulence anyway, so the notice asserted the opposite of what ran.
        {
            const std::string sw = rasDict ? rasDict->wordOr("turbulence", "true") : "true";
            turbulenceOn = !(sw == "off" || sw == "no" || sw == "false" || sw == "0");
            if (!turbulenceOn)
                std::printf("  RAS turbulence %s: the model is FROZEN -- correct() is not run, so k, "
                            "epsilon|omega|nuTilda keep their initial values and momentum uses the nut "
                            "validate() built from them. This is NOT simulationType laminar.\n",
                            sw.c_str());
        }
        lmModel  = turbulenceModelWord(rasDict, "RASModel") == "kOmegaSSTLM";
        // The LM model IS kOmegaSST plus the transition transport, so every kOmegaSST path below is
        // taken as well -- the two flags are deliberately not exclusive.
        sstModel = lmModel || (turbulenceModelWord(rasDict, "RASModel") == "kOmegaSST");
        // realizableKE rides the SAME fused device kEpsilon through KEpsilonCoeffs::realizable: variable
        // Cmu, the strain-based epsilon production and the C2*eps^2/(k + sqrt(nu*eps)) destruction are
        // all selected by that flag, so this is a coefficient change and not a second model path.
        if (turbulenceModelWord(rasDict, "RASModel") == "realizableKE")
        {
            keCoeffs.realizable = true;
            RealizableKECoeffs rc;
            readRealizableKECoeffs(rasDict, rc);
            keCoeffs.A0 = rc.A0;  keCoeffs.C2 = rc.C2;
            keCoeffs.sigmaK = rc.sigmak;  keCoeffs.sigmaEps = rc.sigmaEps;
            keCoeffs.kappa = rc.kappa;  keCoeffs.E = rc.E;
        }
        else
        {
            // ...and the STANDARD model's own coefficients, which this driver never read: it read
            // `realizableKECoeffs` above and nothing for plain kEpsilon, so a case naming
            // `kEpsilonCoeffs { Cmu 0.12; }` ran OpenFOAM's 0.09 under its own name. The same reader
            // the legacy driver and rhoSimpleFoam use (turbulence_setup.cuh).
            readKEpsilonCoeffsDict(rasDict, keCoeffs);
        }
        saModel = turbulenceModelWord(rasDict, "RASModel") == "SpalartAllmaras";
        if (saModel) cpu::SA::readCoeffs(rasDict, saCoeffs);

        // SpalartAllmaras has no k and no epsilon: nuTilda is the whole model, and it rides the k slot
        // exactly as it does in the _cpp reference. Reading a `k` that the case does not ship would fail
        // before the model ever ran.
        secondField = sstModel ? "omega" : "epsilon";
        const std::string firstField = saModel ? "nuTilda" : "k";
        // The transported scalars' own `grad(<var>)` entries, resolved for the variables THIS model
        // carries. brae holds ONE coefficient for the pair, so a case that limits them differently is
        // refused by name rather than run with whichever was read first. Resolved here and not with
        // grad(U) above because `grad(omega)` is not a question a kEpsilon case answers.
        {
            std::string txt;
            try { txt = readFvSchemesText(caseDir); } catch (...) { txt.clear(); }
            if (!txt.empty())
            {
                gradSchemeUnsupported(txt, "grad(" + firstField + ")", &gradScalarSchemeLimit);
                if (!saModel)
                {
                    scalar k2 = 0.0;
                    gradSchemeUnsupported(txt, "grad(" + secondField + ")", &k2);
                    if (std::fabs(k2 - gradScalarSchemeLimit) > 1e-12)
                        throw std::runtime_error(
                            "brae: gradSchemes resolves `grad(" + firstField + ")` and `grad("
                            + secondField + ")` to different cellLimited coefficients ("
                            + std::to_string((double)gradScalarSchemeLimit) + " and "
                            + std::to_string((double)k2) + "). This driver carries one coefficient for "
                            "the transported pair, so running would apply one variable's limiter under "
                            "the other's name.");
                }
                if (gradScalarSchemeLimit > 0.0)
                    std::printf("  gradSchemes grad(%s)/grad(%s): cellLimited Gauss linear %g\n",
                                firstField.c_str(), secondField.c_str(), (double)gradScalarSchemeLimit);
            }
        }
        // V2 maintains NO per-step boundary (fixedMean, fanPressure, coded) -- the legacy driver's
        // NVRTC and collect* hooks live in DeviceSimpleSolver, which this path does not use. Check the
        // types here, where they still exist; buildField erases them (frozen_bc_guard.cuh).
        const FieldData<scalar> kFd = readField<scalar>(caseDir + "/" + startTime + "/" + firstField);
        refuseFrozenPerStepBC(kFd, firstField, "simpleFoamV2", false);
        refuseFrozenExpressionBC(kFd, firstField, "simpleFoamV2");
        refuseUnmaintainedTurbulentInlets(kFd, firstField);
        kF   = buildField<scalar>(kFd, fvp, nC);
        std::vector<scalar> wallCmu, wallKappa, wallE, wallBeta1;   // each wall function patch's own, for the wall data
        if (!saModel)
        {
            const FieldData<scalar> eFd = readField<scalar>(caseDir + "/" + startTime + "/" + secondField);
            refuseFrozenPerStepBC(eFd, secondField, "simpleFoamV2", false);
            refuseFrozenExpressionBC(eFd, secondField, "simpleFoamV2");
            refuseUnmaintainedTurbulentInlets(eFd, secondField);
            epsF = buildField<scalar>(eFd, fvp, nC);
            wallFunctionPatchCoeffs(fvp, eFd, epsF, secondField, keCoeffs, wallCmu, wallKappa, wallE, wallBeta1);
        }
        const FieldData<scalar> nutFd = readField<scalar>(caseDir + "/" + startTime + "/nut");
        refuseFrozenPerStepBC(nutFd, "nut", "simpleFoamV2", false);
        refuseFrozenExpressionBC(nutFd, "nut", "simpleFoamV2");
        nutF = buildField<scalar>(nutFd, fvp, nC);
        // SpalartAllmaras assigns nut = nuTilda*fv1, then evaluates each patch's condition (SpalartAllmarasBase.C:166-167):
        // off a wall, fixedValue's value, zeroGradient's cell, and inletOutlet's or freestream's ref on an inflow face
        if (saModel)
        {
            // CONTROL BRAE_CONTROL_V2_SA_NUT_ASSIGNED=1: every face keeps the assignment, as before
            const bool assignedOnly = std::getenv("BRAE_CONTROL_V2_SA_NUT_ASSIGNED") != nullptr;
            if (assignedOnly)
            {
                std::printf("CONTROL BRAE_CONTROL_V2_SA_NUT_ASSIGNED INJECTED: SpalartAllmaras' nut patches keep "
                            "nuTilda*fv1 whatever their condition; this run's numbers are deliberately wrong\n");
                std::fflush(stdout);
            }
            if (saNutHeld)
            {
                std::printf("CONTROL BRAE_CONTROL_V2_SA_NUT_HELD INJECTED: with no Spalding wall SpalartAllmaras' "
                            "boundary nut stays as read; this run's numbers are deliberately wrong\n");
                std::fflush(stdout);
            }
            std::vector<label> md;
            std::vector<scalar> rf;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                const PatchFieldData<scalar>* e = fvp[pi].type == "wall" ? nullptr : findPatchEntry(nutFd.boundary, fvp[pi]);
                const std::string t = !e ? std::string() : e->genericType.empty() ? e->type : e->genericType;
                const label m = assignedOnly ? 0 : t == "fixedValue" ? 1
                                : (t == "zeroGradient" || t == "symmetry" || t == "symmetryPlane") ? 2
                                : (t == "inletOutlet" || t == "freestream") ? 3 : 0;
                // a fixedValue's own value from its entry: the patch field holds it only once evaluated
                const std::size_t nF = static_cast<std::size_t>(fvp[pi].size);
                const std::vector<scalar> v
                    = m == 1 ? (e->valueUniform ? std::vector<scalar>(nF, e->uniformValue) : e->values)
                    : m == 3 ? nutF.boundary[pi]->refValues() : std::vector<scalar>{};
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    md.push_back(m);
                    rf.push_back(i < static_cast<label>(v.size()) ? v[static_cast<std::size_t>(i)] : scalar(0));
                    saNutOwn = saNutOwn || m != 0;
                }
            }
            saNutMode.copyFrom(md);
            saNutRef.copyFrom(rf);
        }
        // atmNutkWallFunction: the ATMOSPHERIC rough-wall nut, nut = nu*(y+*kappa/log(max(Edash,1+1e-4)) - 1)
        // with Edash built from the surface roughness z0. Running it as the smooth nutkWallFunction is not a
        // small error on a terrain case -- z0 IS the terrain, and the whole boundary layer hangs off it.
        // brae carries ONE z0 for the solver, so two different roughnesses have to be refused rather than
        // averaged into a landscape the case never described.
        for (const PatchFieldData<scalar>& pb : nutFd.boundary)
        {
            if (pb.type != "atmNutkWallFunction") continue;
            // one z0 for every face: a nonuniform list or a table of time (which the default driver runs per face and per
            // step) is refused by name rather than run as the reader's uniform default
            if (pb.unsupportedFunction1.rfind("z0", 0) == 0)
                throw std::runtime_error(
                    "brae: 0/nut patch " + pb.name + " is atmNutkWallFunction with `" + pb.unsupportedFunction1 + "`; this "
                    "driver applies one uniform z0 to every rough wall. Refusing rather than run another roughness.");
            if (atmNutk.on && std::fabs(pb.ablZ0 - atmNutk.z0) > 1e-12*std::max<scalar>(atmNutk.z0, pb.ablZ0))
                throw std::runtime_error(
                    "brae: 0/nut has atmNutkWallFunction patches with different roughness lengths (z0 "
                    + std::to_string(atmNutk.z0) + " and " + std::to_string(pb.ablZ0) + "). This driver applies "
                    "one z0 to every rough wall, so running would give patches a roughness the case does "
                    "not ask for.");
            atmNutk.on       = true;
            atmNutk.z0       = pb.ablZ0;
            atmNutk.boundNut = pb.atmBoundNut;
        }
        if (atmNutk.on)
            std::printf("  nut wall function: atmNutkWallFunction (rough, z0=%g, boundNut=%s)\n",
                        (double)atmNutk.z0, atmNutk.boundNut ? "true" : "false");
        selectNutWall(nutFd, fvp, saModel, saModel ? "SpalartAllmaras" : (sstModel ? "kOmegaSST" : "kEpsilon"),
                      v2NutWall, atmNutk);
        // each nut wall's own Cmu, kappa, E (wallFunctionCoefficients.C:73-78) and nutUBlended's n, as the default path's;
        // CONTROL BRAE_CONTROL_V2_NUT_FACE_COEFFS_MODEL=1: the model's on every wall, as before
        if (std::getenv("BRAE_CONTROL_V2_NUT_FACE_COEFFS_MODEL"))
        {
            std::printf("CONTROL BRAE_CONTROL_V2_NUT_FACE_COEFFS_MODEL INJECTED: the nut wall functions take the model's "
                        "Cmu, kappa and E on every wall; this run's numbers are deliberately wrong\n");
            std::fflush(stdout);
        }
        else
        {
            // the scalars each call is handed: saCoeffs' kappa and E for SpalartAllmaras' Spalding law, keCoeffs' otherwise
            std::vector<scalar> fCmu25, fKappa, fE, fYpl, fN;
            WallFunctionCoeffs modelWc;
            modelWc.Cmu = keCoeffs.Cmu;
            modelWc.kappa = saModel ? saCoeffs.nutKappa : keCoeffs.kappa;
            modelWc.E = saModel ? saCoeffs.E : keCoeffs.E;
            const scalar modelCmu25 = std::pow(modelWc.Cmu, 0.25);
            const scalar modelYpl = modelWc.yPlusLam();
            bool facesAreModel = true;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                const WallFunctionCoeffs& nwc = nutF.boundary[pi]->wallCoeffs();
                const NutWallLawSpec* law = nutF.boundary[pi]->nutWallLaw();
                const scalar n = (law && law->kind == static_cast<int>(NutWall::Blended)) ? law->blendN : scalar(4);
                const scalar c25 = std::pow(nwc.Cmu, 0.25);
                const scalar ypl = nwc.yPlusLam();
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    fCmu25.push_back(c25);
                    fKappa.push_back(nwc.kappa);
                    fE.push_back(nwc.E);
                    fYpl.push_back(ypl);
                    fN.push_back(n);
                }
                if (fvp[pi].size > 0)
                {
                    facesAreModel = facesAreModel && nwc.kappa == modelWc.kappa && nwc.E == modelWc.E
                                    && (saModel || (c25 == modelCmu25 && ypl == modelYpl && n == scalar(4)));
                }
            }
            if (!fCmu25.empty() && !facesAreModel)
            {
                nutFaceCo.Cmu25.copyFrom(fCmu25);
                nutFaceCo.kappa.copyFrom(fKappa);
                nutFaceCo.E.copyFrom(fE);
                nutFaceCo.yPlusLam.copyFrom(fYpl);
                nutFaceCo.blendedN.copyFrom(fN);
            }
        }
        kF.evaluateBoundary();
        if (!saModel) epsF.evaluateBoundary();
        nutF.evaluateBoundary();

        // MUST_READ in OpenFOAM: kOmegaSSTLM refuses to construct without them, and there is no default.
        if (lmModel)
        {
            GeometricField<scalar> reF =
                buildField<scalar>(readField<scalar>(caseDir + "/" + startTime + "/ReThetat"), fvp, nC);
            GeometricField<scalar> giF =
                buildField<scalar>(readField<scalar>(caseDir + "/" + startTime + "/gammaInt"), fvp, nC);
            reF.evaluateBoundary();
            giF.evaluateBoundary();
            dReThetat.copyFrom(reF.internal);
            dGammaInt.copyFrom(giF.internal);
            dbReThetat = buildDeviceBoundary(reF, fvp, g);
            dbGammaInt = buildDeviceBoundary(giF, fvp, g);
            // gammaIntEff starts at ZERO, as OpenFOAM constructs it -- so the first outer iteration has
            // no turbulent production at all. Seeding it to 1 would make the first iteration fully
            // turbulent and move where transition lands.
            dGammaIntEff.copyFrom(std::vector<scalar>(nC, 0.0));
            std::printf("  kOmegaSSTLM (Langtry-Menter transition): + ReThetat + gammaInt transport, "
                        "gammaIntEff seeded at 0 as OpenFOAM constructs it\n");
        }

        // k's and epsilon|omega's inletOutlet faces hold their STORED values until the loop's first flux switch
        // (DeviceBoundary::ioStored, the closures' seed): validate()'s correctNut below and the nuEff seed after it
        // read them, and OpenFOAM's correctNut reads the patch values as read, nothing having evaluated them.
        // Built without the seed, an outlet's k and epsilon stood at their inletValue there, which a start from
        // rest cannot see (the field is the inletValue) and a restart can: windAroundBuildingsBox one iteration
        // from OpenFOAM's t=400 (JUPITER job 2669843) held U's matrix to 1e-16 of OpenFOAM's and its source 3.0e-01
        // off in z, on the outlet's 200 cells alone, then U 7.6e-05 and p 2.9e-03 where the legacy driver is
        // 2.6e-16 and 1.9e-12. BRAE_IO_STORED=0 restores the inletValue seed: the gate's control.
        dK.copyFrom(kF.internal); dNut.copyFrom(nutF.internal);
        dbK   = buildDeviceBoundary(kF,   fvp, g, /*storedIoSeed=*/true);
        dbNut = buildDeviceBoundary(nutF, fvp, g);
        if (!saModel)
        {
            // the default path's DeviceSimpleSolver holds omega's fixedInternalValue cells; this rebuild does not
            refuseFixedInternalValue<scalar>(epsF.boundary, fvp, secondField, "brae simpleFoam's rebuild path");
            dEps.copyFrom(epsF.internal);
            dbEps = buildDeviceBoundary(epsF, fvp, g, /*storedIoSeed=*/true);
        }

        // OF fills nut by FIELD ASSIGNMENT (nut_ = Cmu*sqr(k_)/epsilon_), which writes the BOUNDARY from
        // the boundary k and epsilon; correctBoundaryConditions() then leaves a `calculated` patch alone.
        // So such a patch carries Cmu*k_b^2/eps_b, NOT the adjacent cell value -- and that boundary nut is
        // what sets the patch diffusivity DkEff(patchi)/DepsilonEff(patchi) in the k and epsilon
        // laplacians. Measured on pitzDaily: the inlet's nut_b is 8.52e-04 against a cell value 12x
        // larger, and taking the cell value put 90.5% of the whole epsilon residual on that one patch --
        // the 10x baseline against OpenFOAM's own log. realizableKE's nut carries a variable rCmu and the
        // SST's is a different expression again, so only kEpsilon may evaluate it this way.
        {
            std::vector<label> cm;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;

                // A non-wall `fixedValue` nut is PINNED by the case -- conventionally to 0 -- and must not
                // be lumped in with `calculated`, which means "correctNut filled this in".
                const bool calc = (fvp[pi].type != "wall") && (nutF.boundary[pi]->bcCategory() == 2);
                if (calc) hasNutCalc = true;
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    cm.push_back(calc ? 1 : 0);
                }
            }
            if (hasNutCalc) nutCalcMask.copyFrom(cm);
            // ...and kEpsilon is the only model it is, so NOT Spalart-Allmaras either: SA's nut is nuTilda*fv1,
            // assigned on every face below, and an SA case has no epsilon boundary to evaluate. With a
            // `calculated` nut patch -- the boxy5 UAV's inlet_front -- this
            // asked dbEps (no faces) for its values and the zero-block launch stopped the run: `bcValue: invalid
            // configuration argument`. airFoil2D's far-field nut is `freestream`, so no SA gate ever got here.
            keNut = hasNutCalc && !sstModel && !keCoeffs.realizable && !saModel;
        }

        // Wall geometry for the wall functions. wallU is the patch velocity; a static mesh with no
        // movingWallVelocity means the field's own boundary value is what the solver imposes.
        std::vector<std::vector<vector>> wallU(fvp.size());
        for (std::size_t pi = 0; pi < fvp.size(); ++pi) wallU[pi] = f.U.boundary[pi]->value();
        wall = buildDeviceWallData(m, g, fvp, wallU);
        // the walls' own coefficients, as the default path fills them; without, the omega wall function took the model's
        // beta1 (omegaWallFunctionFvPatchScalarField.C:222, :408). CONTROL BRAE_CONTROL_V2_WALL_COEFFS_MODEL=1: without
        if (std::getenv("BRAE_CONTROL_V2_WALL_COEFFS_MODEL"))
        {
            std::printf("CONTROL BRAE_CONTROL_V2_WALL_COEFFS_MODEL INJECTED: the wall functions take the model's Cmu, kappa, "
                        "E and beta1, not their patch's; this run's numbers are deliberately wrong\n");
            std::fflush(stdout);
        }
        else
        {
            fillEpsilonWallCoeffs(wall, fvp, {}, wallCmu, wallKappa, wallE, wallBeta1);
        }
        // each epsilon wall's own lowReCorrection (epsilonWallFunctionFvPatchScalarField.C:242, :338, :414), as the
        // default path fills it; without, every wall ran it off. CONTROL BRAE_CONTROL_V2_WALL_LOWRE_OFF=1: without
        if (!saModel && secondField == "epsilon")
        {
            if (std::getenv("BRAE_CONTROL_V2_WALL_LOWRE_OFF"))
            {
                std::printf("CONTROL BRAE_CONTROL_V2_WALL_LOWRE_OFF INJECTED: every epsilon wall function runs "
                            "lowReCorrection off; this run's numbers are deliberately wrong\n");
                std::fflush(stdout);
            }
            else
            {
                std::vector<WallBlender> blenders;
                std::vector<char> lowRes;
                wallBlendLists(epsF, false, blenders, lowRes);
                fillWallBlend(wall, fvp, {}, false, blenders, lowRes);
            }
        }

        if (sstModel)
        {
            // F1/F2 blend on the wall distance at EVERY cell (kOmegaSSTBase.C), not the near-wall face
            // distance the wall functions use. Two different quantities with the same symbol in OpenFOAM.
            dY.copyFrom(cellWallDist(m, g, fvp));
            // kOmegaSSTLM's SST constants and its own from one coeffDict, kOmegaSSTLMCoeffs (RASModel.C:72).
            // CONTROL BRAE_CONTROL_SST_LM_COEFFS_SST_NAME=1: the SST constants from kOmegaSSTCoeffs
            static const bool lmCoeffsSstName = std::getenv("BRAE_CONTROL_SST_LM_COEFFS_SST_NAME") != nullptr;
            if (lmModel && lmCoeffsSstName)
            {
                std::printf("CONTROL BRAE_CONTROL_SST_LM_COEFFS_SST_NAME INJECTED: kOmegaSSTLM's SST constants come from "
                            "kOmegaSSTCoeffs; this run's numbers are deliberately wrong\n");
                std::fflush(stdout);
            }
            readKOmegaSSTCoeffs(turbProps.subDict("RAS"), sstCoeffs,
                                (lmModel && !lmCoeffsSstName) ? "kOmegaSSTLMCoeffs" : "kOmegaSSTCoeffs");
            if (lmModel) readKOmegaSSTLMCoeffs(turbProps.subDict("RAS"), lmCoeffs);
        }
        // SA needs the same CELL wall distance: dTilda is y everywhere, not only near the wall.
        if (saModel) dY.copyFrom(cellWallDist(m, g, fvp));

        {
            const std::vector<std::vector<scalar>> yW = nearWallDist(m, g, fvp);
            std::vector<label> isW; std::vector<scalar> yv;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;

                // OpenFOAM keys the epsilon/omega wall treatment on the BC TYPE, not on the mesh patch
                // type: createAveragingWeights counts the faces whose epsilon field carries an
                // epsilonWallFunction (epsilonWallFunctionFvPatchScalarField.C:100-118). The two coincide
                // on pitzDaily, where the walls carry the wall function, so keying on `type == "wall"`
                // looked right for a long time. They do NOT coincide on simpleCar: its 0/epsilon sets
                // "(body|upperWall|lowerWall)" to epsilonWallFunction but then a trailing ".*" entry
                // overrides it to zeroGradient -- last matching regex wins, in OpenFOAM and here alike --
                // so OpenFOAM applies NO wall function there and brae was applying one on three patches.
                // That was a real defect, but it is NOT the whole of the 50% simpleCar disagreement: with
                // it fixed that case's epsilon residual is still 127x OpenFOAM's, and 76% of what remains
                // now sits in the INTERIOR, so the rest of the cause is not a boundary treatment at all.
                // SpalartAllmaras has no epsilon field and no epsilon wall function: the wall treatment
                // it needs is on nut (nutUSpaldingWallFunction), not on the transported scalar, so the
                // epsilon-wall mask is simply empty here.
                const bool isWall = !saModel && epsF.boundary[pi]->isTurbulenceWallFunction();
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    isW.push_back(isWall ? 1 : 0);
                    yv.push_back(isWall ? yW[pi][i] : 0.0);
                }
            }
            bndIsWall.copyFrom(isW);
            spaldingControls = spaldingFaceControls(nutF, fvp);

            // SpalartAllmaras puts its wall treatment on NUT, not on the transported scalar: a wall
            // carrying nutUSpaldingWallFunction recomputes nut from Spalding's law every correctNut.
            // Keyed off nut's own BC, exactly as the host reference is.
            if (saModel)
            {
                std::vector<label> spW;
                std::vector<scalar> spY;
                for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                {
                    if (isCoupledInterfaceType(fvp[pi].type)) continue;
                    const bool sp = nutF.boundary[pi]->isNutUSpalding();
                    if (sp) hasSpaldingWall = true;
                    for (label i = 0; i < fvp[pi].size; ++i)
                    {
                        spW.push_back(sp ? 1 : 0);
                        spY.push_back(sp ? yW[pi][i] : 0.0);
                        if (sp && i == 0 && std::getenv("BRAE_DUMP_NUEFF"))
                            std::printf("  [wallY] patch %s face0: nearWallDist %.6e   1/deltaCoeffs %.6e\n",
                                        fvp[pi].name.c_str(), yW[pi][i], 1.0 / fvp[pi].deltaCoeffs[i]);
                    }
                }
                if (hasSpaldingWall)
                {
                    spaldingIsWall.copyFrom(spW);
                    spaldingY.copyFrom(spY);
                }
            }
            bndY.copyFrom(yv);
        }

        if (const FoamDict* rf = fvSolution.subDict("relaxationFactors"))
            if (const FoamDict* eq = rf->subDict("equations"))
            {
                relaxK   = eq->scalarOr("k", relaxK);
                relaxEps = eq->scalarOr(secondField, relaxEps);   // `omega` under kOmegaSST
            }
        // The factors above against the lookup OpenFOAM's fvMatrix::relax() makes (fvMatrix.C:1250-1263 with
        // solution.C:379-418): the field's name, by regex, in equations{} (or in a flat relaxationFactors with neither
        // fields{} nor equations{}, solution.C:62-104), else `default`, else none and the equation is not relaxed; a
        // factor <= 0 is not applied either (fvMatrix.C:1102-1107). This opt-in path reads the name alone, 0.7 where it
        // is absent, and nuTilda's from k's entry. Where the two give different factors the case is refused (the
        // user's decision of 2026-12-18: an opt-in path refuses what it does not carry); the default simpleFoam path
        // makes OpenFOAM's lookup (readRelaxationFactors)
        {
            const FoamDict* rf = fvSolution.subDict("relaxationFactors");
            const FoamDict* eqs = rf ? rf->subDict("equations") : nullptr;
            const FoamDict* src = eqs ? eqs : ((rf && !rf->subDict("fields")) ? rf : nullptr);
            std::vector<std::pair<std::string, scalar>> slots;
            slots.emplace_back(firstField, relaxK);
            if (!saModel)
            {
                slots.emplace_back(secondField, relaxEps);
            }
            for (const auto& sl : slots)
            {
                const std::string key = !src ? std::string()
                                             : (src->find(sl.first) ? sl.first
                                                                    : (src->find("default") ? std::string("default")
                                                                                            : std::string()));
                const scalar of = key.empty() ? scalar(0) : src->scalarOr(key, 0);
                if (!key.empty() && of > 0 && of == sl.second)
                {
                    continue;
                }
                throw std::runtime_error(
                    "brae: simpleFoamV2 (BRAE_SIMPLEFOAM_V2=1): fvSolution relaxationFactors gives " + sl.first + " "
                    + (key.empty() ? std::string("no factor, so OpenFOAM solves its equation unrelaxed")
                                   : (of > 0 ? "the factor " + std::to_string(of) + " (entry `" + key + "`)"
                                             : "a factor <= 0 (entry `" + key + "`), so OpenFOAM solves it unrelaxed"))
                    + " (fvMatrix.C:1250-1263, solution.C:379-418), and this opt-in path would relax it by "
                    + std::to_string(sl.second) + ": it reads `" + (saModel ? std::string("k") : sl.first)
                    + "` alone and takes 0.7 where it is absent. The default simpleFoam path (BRAE_SIMPLEFOAM_V2 "
                      "unset) runs it. Refusing rather than relaxing by another factor.");
            }
            // ReThetat and gammaInt each under its own name (kOmegaSSTLM.C:544, :581), readRelaxationFactors's lookup.
            // CONTROL BRAE_CONTROL_LM_RELAX_OMEGA=1: both with omega's factor, named or not, as before
            if (lmModel)
            {
                const auto own = [&](const std::string& name)
                {
                    scalar f = 1.0;
                    relaxLookup(src, name, f);
                    return (relaxEquationNamed(src, name, f) && f > 0) ? f : scalar(0);
                };
                relaxReThetat = own("ReThetat");
                relaxGammaInt = own("gammaInt");
                if (std::getenv("BRAE_CONTROL_LM_RELAX_OMEGA") != nullptr)
                {
                    std::printf("CONTROL BRAE_CONTROL_LM_RELAX_OMEGA INJECTED: ReThetat and gammaInt are relaxed with "
                                "omega's factor; this run's numbers are deliberately wrong\n");
                    relaxReThetat = relaxGammaInt = relaxEps;
                }
                std::printf("  kOmegaSSTLM relaxation: ReThetat %g, gammaInt %g (0: unrelaxed)\n",
                            (double)relaxReThetat, (double)relaxGammaInt);
            }
        }

        // div(phi,k) and div(phi,<second>) carry their own scheme; the envelope above has already
        // refused anything but upwind and limitedLinear. limitedLinear's device form takes
        // twoByk = 2/coeff, and reduces to upwind at limiter 0, so upwind stays bit-identical.
        {
            const TurbDivScheme tk =
                divTurbScheme(caseDir, saModel ? "div(phi,nuTilda)" : "div(phi,k)");
            const TurbDivScheme te = saModel ? TurbDivScheme{}
                                             : divTurbScheme(caseDir, "div(phi," + secondField + ")");
            limitedK    = (tk.scheme == "limitedLinear");
            limitedEps  = (te.scheme == "limitedLinear");
            // linearUpwind keeps upwind's matrix and adds a deferred gradient correction, so it is a
            // separate flag rather than another value of the same one.
            linearUpwindK   = (tk.scheme == "linearUpwind");
            linearUpwindEps = (te.scheme == "linearUpwind");
            twoBykK     = 2.0 / std::max(tk.coeff, static_cast<scalar>(1e-15));
            twoBykEps   = 2.0 / std::max(te.coeff, static_cast<scalar>(1e-15));
            boundedK    = tk.bounded;
            boundedEps  = te.bounded;
            if (saModel)
                std::printf("  div(phi,nuTilda): %s%s\n",
                            tk.bounded ? "bounded " : "",
                            tk.scheme.empty() ? "upwind" : tk.scheme.c_str());
            else
                std::printf("  div(phi,k): %s%s   div(phi,%s): %s%s\n",
                            tk.bounded ? "bounded " : "", tk.scheme.empty() ? "upwind" : tk.scheme.c_str(),
                            secondField.c_str(),
                            te.bounded ? "bounded " : "", te.scheme.empty() ? "upwind" : te.scheme.c_str());
        }

        // turbulence->validate() (simpleFoam.C:92), which is NOT a no-op: eddyViscosity::validate() is
        // correctNut(), so OpenFOAM enters its FIRST momentum assembly with nut rebuilt from the initial
        // k and omega rather than with whatever 0/nut holds. The tutorials ship `nut uniform 0`; on T3A
        // correctNut gives 1.8e-04 against nu 1.5e-05, so reading the file left brae's first momentum
        // equation THIRTEEN TIMES less viscous than OpenFOAM's -- a laminar first iteration under a
        // turbulent name. Measured against tools/dumpSimpleFoam at iteration 1: nuEff 9.2e-01, the
        // momentum diagonal 3.6e-01, rAU 3.8e-01, HbyA 4.9e-02. With this in place all four read 1e-13,
        // and one whole SIMPLEC step from OpenFOAM's converged field agrees to 8e-09 on the velocity
        // increment and 2.7e-07 on the pressure increment.
        //
        // The strain takes the case's own `grad(U)` scheme, exactly as the per-iteration correct() below
        // now does -- kOmegaSSTBase.C:132 is correctNut(2*magSqr(symm(fvc::grad(U)))), and fvc::grad
        // resolves the gradSchemes entry. Startup and the loop have to agree, so these move together.
        //
        // BEFORE validate(), because OpenFOAM bounds in the MODEL CONSTRUCTOR and validate() is a
        // separate later call: kEpsilon.C:182-183, kOmegaSSTBase.C:438-439, realizableKE.C:211-212,
        // kOmega.C:151-152, all `bound(k_, kMin_)` then `bound(<second>_, <second>Min_)`. So OpenFOAM's
        // correctNut below already sees bounded fields, and its first momentum matrix carries a nut
        // built from them. brae bounded only inside correct(), so a case whose 0/k or 0/epsilon sits
        // under the floor built nut from the file's value and entered iteration 1 on it.
        //
        // ORDER IS OpenFOAM'S -- k first. bound() replaces a NEGATIVE cell with its neighbours' average
        // rather than clamping it, so bounding the second scalar first would hand the k pass a
        // different field. SpalartAllmaras is excluded on purpose: its bound(nuTilda_, 0) exists only
        // in correct() (SpalartAllmarasBase.C:487), the constructor has none. kOmegaSSTLM likewise
        // bounds ReThetat and gammaInt only in correct() (kOmegaSSTLM.C:548, :585); the k and omega it
        // does bound here come from its kOmegaSST base.
        // BRAE_CTOR_BOUND=0 skips it -- the fail-proof for
        // tests/bound_at_construction_vs_openfoam.sh. Without a switch the gate's control needs a
        // rebuild, and a gate whose control is never run is a gate nobody has seen fail.
        if (ras && !saModel && !(std::getenv("BRAE_CTOR_BOUND") && std::string(std::getenv("BRAE_CTOR_BOUND")) == "0"))
        {
            deviceBoundField(dm, dK, keCoeffs.kMin, "k", &dbK);
            deviceBoundField(dm, dEps,
                             sstModel ? sstCoeffs.omegaMin : keCoeffs.epsilonMin,
                             sstModel ? "omega" : "epsilon",
                             &dbEps);
            // Printed HERE rather than queued: OpenFOAM emits the constructor's line before its first
            // "Time =" line, and the loop's drain below pairs each report with that field's own
            // "Solving for" line -- a construction-time report has none to pair with, so leaving it in
            // the store would have printed it under iteration 1's k solve, an iteration too late.
            for (const auto& b : boundingReports())
                printBounding(b.field.c_str(), b.minValue, b.maxValue, b.average);
            clearBoundingReports();
        }

        if (ras)
        {
            if (sstModel)
            {
                // correctNut(2*magSqr(symm(grad(U)))): nut = a1*k/max(a1*omega, b1*F23*sqrt(S2)),
                // kOmegaSSTBase.C. dEps carries omega on this model.
                DeviceBuffer<scalar> gradU, S2, F2;
                deviceGradU(dm, dbU, gf.Ux, gf.Uy, gf.Uz, gradU);
                if (gradUSchemeLimit > 0.0)
                    deviceCellLimitGradU(dm, dbU, gf.Ux, gf.Uy, gf.Uz, gradU, gradUSchemeLimit);
                deviceS2(gradU, static_cast<int>(nC), S2);
                deviceF2(dK, dEps, dY, nu, sstCoeffs, F2);
                deviceNutSST(dK, dEps, F2, S2, sstCoeffs, dNut);
            }
            else if (saModel)
            {
                // SpalartAllmaras::correctNut: nut = nuTilda*fv1(nuTilda/nu). nuTilda rides dK.
                deviceNutSA(dK, nu, saCoeffs.Cv1, dNut);
            }
            else if (keCoeffs.realizable)
            {
                DeviceBuffer<scalar> gradU, rCmu, magS;
                deviceGradU(dm, dbU, gf.Ux, gf.Uy, gf.Uz, gradU);
                if (gradUSchemeLimit > 0.0)
                    deviceCellLimitGradU(dm, dbU, gf.Ux, gf.Uy, gf.Uz, gradU, gradUSchemeLimit);
                deviceRealizableStrain(gradU, dK, dEps, keCoeffs.A0, static_cast<int>(nC), rCmu, magS);
                deviceRealizableNut(rCmu, dK, dEps, dNut);
            }
            else
            {
                deviceNut(dK, dEps, dNut, keCoeffs);   // kEpsilon: nut = Cmu*k^2/epsilon
            }
        }

        // Seed nuEff from the nut validate() has just rebuilt, so iteration 1 already uses it.
        {
            refreshBoundaryNut();
            const std::vector<scalar> nutC = dNut.host(), nutB = nb.host();
            for (label c = 0; c < nC; ++c) nuEffC[c] = nu + nutC[c];
            std::size_t j = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                for (label i = 0; i < fvp[pi].size; ++i, ++j)
                    if (j < nutB.size()) nuEffB[pi][i] = nu + nutB[j];
            }
            const SurfaceScalarField nf2 = cpu::effectiveFaceViscosity(nuEffC, nuEffB, m, g, fvp);
            dNuCell.copyFrom(nuEffC);
            dNuFace.copyFrom(nf2.internal);
            std::vector<scalar> flat;
            for (const auto& v : nuEffB) for (scalar x : v) flat.push_back(x);
            flat.resize(dm.nBndFaces, nu);
            dNuBnd.copyFrom(flat);

            // What the driver seeds nuEff's BOUNDARY with, against what the field itself carries. They
            // are the same quantity by two routes -- the wall-function recomputation here, and whatever
            // the previous correctNut left on nut -- and any gap is an input difference, not an assembly
            // one (the two momentum assemblies are bit-identical; see tests/ueqn_localize.cu).
            if (std::getenv("BRAE_DUMP_NUEFF"))
            {
                const std::vector<label> hm = spaldingIsWall.host();
                label nW = 0;
                for (label v : hm) nW += v;
                std::printf("  [nuEff] saModel %d  hasSpaldingWall %d  spalding faces %d of %zu\n",
                            (int)saModel, (int)hasSpaldingWall, (int)nW, hm.size());
                for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                {
                    if (isCoupledInterfaceType(fvp[pi].type)) continue;
                    const std::vector<scalar>& fb = nutF.boundary[pi]->value();
                    scalar mx = 0;
                    for (label i = 0; i < fvp[pi].size; ++i)
                        mx = std::fmax(mx, std::fabs(nuEffB[pi][i] - (nu + fb[i])));
                    scalar dmx = 0, fmx = 0;
                    for (label i = 0; i < fvp[pi].size; ++i)
                    {
                        dmx = std::fmax(dmx, nuEffB[pi][i] - nu);
                        fmx = std::fmax(fmx, fb[i]);
                    }
                    std::printf("  [nuEff] patch %-14s (%-7s) driver nut max %.6e  field nut max %.6e"
                                "  max|diff| %.6e\n",
                                fvp[pi].name.c_str(), fvp[pi].type.c_str(), dmx, fmx, mx);
                }
            }
        }

        in.correct = [&]()
        {
            // Phase timing, on demand: the wall-clock investigation needed to know how much of an outer
            // iteration is the turbulence hook (which round-trips nut to the host) versus the solve.
            const auto tHook0 = std::chrono::steady_clock::now();
            clearTurbulenceReport();
            // OF: every model's correct() opens with `if (!turbulence_) return;`. Not a shortcut -- the
            // frozen fields and the nut validate() built from them are what the momentum equation is
            // supposed to see for the whole run.
            if (!turbulenceOn) return;
            // their inletOutlet faces switch on this iteration's flux, after pEqn: updateCoeffs runs when the equation
            // is assembled (fvMatrix.C:396, inletOutletFvPatchField.C:124), not with U's at the loop head
            if (ras && !turbIoLagged)
            {
                deviceUpdateInletOutlet(dbK, gf.phiBnd);
                if (!saModel) deviceUpdateInletOutlet(dbEps, gf.phiBnd);
            }
            // Solver settings from the CASE, exactly as for U and p. This was hardcoded to tol=1e-10
            // with relTol 0 and BiCGStab, so k and epsilon were driven to near machine precision every
            // outer iteration while the case asks for 1e-05 / relTol 0.1 / symGaussSeidel. Measured: the
            // turbulence hook was 168 ms of a ~300 ms outer iteration on 440k cells -- 56% of the run --
            // and almost none of that was the nuEff host copy (6 ms); it was over-solving these two.
            //
            // ONE rule for both fields of the pair, from k's entry alone (the reader below reads no other), at
            // the old cap: a known gap of this driver (kUnreadEntryMaxIter). The legacy driver takes each
            // field's own entry.
            const ScalarStopRule v2PairStop{tolKE, relTolKE, kUnreadEntryMaxIter, 0};
            // This driver resolves ONE coefficient for grad(k) and grad(epsilon|omega) and refuses a case that limits
            // them differently (above), so the two field slots are exact. Its linearUpwind takes the same one, as it
            // did before the closures split the slots: whether that matches the gradient the div entries name is
            // this driver's own question, not answered here.
            TurbScalarGradLimits v2GradLim;
            v2GradLim.kField = gradScalarSchemeLimit;
            v2GradLim.eField = gradScalarSchemeLimit;
            v2GradLim.kLU    = gradScalarSchemeLimit;
            v2GradLim.eLU    = gradScalarSchemeLimit;
            if (saModel)
            {
                // SpalartAllmarasBase::correct(): chi/fv1/fv2/ft2 -> Stilda -> the nuTilda transport
                // (div - laplacian(DnuTildaEff) - Cb2/sigmaNut*magSqr(grad) == Cb1*Stilda*nuTilda
                // - Sp(Cw1*fw*nuTilda/d^2)) -> bound(nuTilda, 0) -> correctNut. nuTilda rides dK.
                SpalartAllmarasCoeffs dsa;
                dsa.sigmaNut = saCoeffs.sigmaNut;
                dsa.kappa    = saCoeffs.kappa;
                dsa.Cb1      = saCoeffs.Cb1;
                dsa.Cb2      = saCoeffs.Cb2;
                dsa.Cw2      = saCoeffs.Cw2;
                dsa.Cw3      = saCoeffs.Cw3;
                dsa.Cv1      = saCoeffs.Cv1;
                dsa.Cs       = saCoeffs.Cs;
                dsa.E        = saCoeffs.E;
                deviceSpalartAllmarasCorrect(dm, dbU, dbK, gf.Ux, gf.Uy, gf.Uz,
                                             dK, dNut, dY, gf.phiInt, gf.phiBnd,
                                             nu, relaxK, v2PairStop,
                                             boundedK, limitedK, twoBykK,
                                             dsa, /*checkEvery*/1,
                                             // SpalartAllmaras's own laplacian takes the case's scheme
                                             // too. validation/airFoil2D names
                                             // `div(phi,nuTilda) bounded Gauss linearUpwind grad(nuTilda)`
                                             // beside `laplacianSchemes default Gauss linear corrected`,
                                             // and sa_cuda_vs_openfoam bounds nuTilda at 3e-02 with U at
                                             // 3e-04 -- so this false was live on a gated fixture.
                                             linearUpwindK, nonOrthLaplacian, gsKE,
                                             /*ami*/nullptr, /*cyc*/nullptr, /*ntDdt*/{},
                                             /*des*/false, /*iddes*/false, /*hmax*/nullptr,
                                             /*hwn*/nullptr, /*lesDelta*/nullptr, /*wallN*/nullptr,
                                             // fvc::grad(U) through the case's own scheme, which SA's
                                             // Omega is built from (SpalartAllmarasBase.C:103, :461).
                                             gradUSchemeLimit,
                                             // solvers/nuTilda/nSweeps -- validation/airFoil2D really
                                             // does ship `nSweeps 2` here.
                                             nSweepsKE, gsKESym,
                                             /*gradNuTildaLULimitK*/0.0, /*gradNuTildaLapLimitK*/0.0,
                                             /*releaseGradUMemo*/false,
                                             closureLapLimit);   // `limited corrected <psi>` on nuTilda
            }
            else if (sstModel)
            {
                // Mirrors kOmegaSSTBase::correct(): GbyNu0 -> F1/F2/CDkOmega/S2 -> omega eqn (loose solve,
                // omega-wall setValues) -> bound -> k eqn -> bound -> correctNut (Bradshaw limiter).
                deviceKOmegaSSTCorrect(dm, wall, dbEps, dbK, dbU, gf.Ux, gf.Uy, gf.Uz,
                                       dK, dEps, dNut, dY, gf.phiInt, gf.phiBnd,
                                       nu, relaxEps, relaxK, v2PairStop, v2PairStop,
                                       boundedK, boundedEps,
                                       limitedK, limitedEps, twoBykK, twoBykEps,
                                       sstCoeffs, /*keCheckEvery*/1,
                                       // The case's OWN turbulence div and laplacian schemes. These were
                                       // hardcoded off while the setup line above printed what the case
                                       // asked for -- so a case naming `linearUpwind` or `corrected` got
                                       // upwind and orthogonal. On the _cpp reference honouring
                                       // linearUpwind was worth a factor of 12 on T3A's end-to-end error.
                                       linearUpwindK, linearUpwindEps,
                                       // The case's own `grad(U)` scheme, which OpenFOAM's tgradU
                                       // takes (kOmegaSSTBase.C:522). This was a hardcoded 0.0 while
                                       // the driver printed the case's coefficient: on
                                       // windAroundBuildingsBox the production term GbyNu peaks at
                                       // 5.10e-01 unlimited against 1.05e-03 limited, a factor 487.
                                       nonOrthLaplacian, gradUSchemeLimit, gsKE, gsKE,
                                       /*ami*/nullptr, /*cyc*/nullptr,
                                       // kOmegaSSTLM: F1 = max(F1, F3), Pk *= gammaIntEff and
                                       // epsilonByk *= clamp(gammaIntEff, 0.1, 1). Null on plain SST.
                                       lmModel ? dGammaIntEff.data() : nullptr,
                                       static_cast<int>(v2NutWall), atmNutk,   // near-wall G0 uses the BC-chosen wall nut
                                       /*kDdt*/{}, /*sDdt*/{},
                                       /*des*/false, /*iddes*/false, /*hmax*/nullptr, /*hwn*/nullptr,
                                       /*rho*/nullptr, /*muLam*/nullptr,
                                       /*nuWallFace*/nullptr, /*rhoBnd*/nullptr,
                                       // DkEff(patchi)/DomegaEff(patchi) = alphaK(F1)*nut_b + nu, from
                                       // nut's OWN boundary rather than the interpolated cell value.
                                       &nb,
                                       /*muBnd*/nullptr,
                                       // `grad(k)`/`grad(omega)`, the transported scalars' own entries.
                                       v2GradLim,
                                       /*fvoKMask*/nullptr, /*fvoKVal*/nullptr,
                                       /*fvoEMask*/nullptr, /*fvoEVal*/nullptr,
                                       /*lesDelta*/nullptr,
                                       // solvers/k|omega/nSweeps -- the case's own sweep count.
                                       nSweepsKE, gsKESym,
                                       closureLapLimit);   // `limited corrected <psi>` on k and omega

            // OF kOmegaSSTLM::correct() runs kOmegaSST::correct() FIRST and the transition transport
            // SECOND, so k and omega always advance on the PREVIOUS iteration's gammaIntEff. Reversing
            // these two lines is a different (more implicit) scheme.
            if (lmModel)
            {
                // nut's patch values as correctNut leaves them, for the transition diffusivities (kOmegaSSTLM.C:538, :574).
                refreshBoundaryNut();
                // their inletOutlet faces switch on this flux too, as each equation is assembled (kOmegaSSTLM.C:534, :570)
                if (!lmIoUnswitched)
                {
                    deviceUpdateInletOutlet(dbReThetat, gf.phiBnd);
                    deviceUpdateInletOutlet(dbGammaInt, gf.phiBnd);
                }
                deviceKOmegaSSTLMCorrect(dm, dbU, dbReThetat, dbGammaInt, gf.Ux, gf.Uy, gf.Uz,
                                         dK, dEps, dNut, dY, dReThetat, dGammaInt, dGammaIntEff,
                                         gf.phiInt, gf.phiBnd, nu, lmCoeffs, relaxReThetat, relaxGammaInt, tolKE, relTolKE,
                                         /*keCheckEvery*/1, boundedEps, nonOrthLaplacian, gsKE,
                                         /*ami*/nullptr, /*cyc*/nullptr, /*reDdt*/{}, /*giDdt*/{},
                                         limitedEps, linearUpwindEps, gsKESym,
                                         closureLapLimit,   // `limited corrected <psi>` on ReThetat and gammaInt
                                         /*gradULeastSq*/false, &nb,
                                         v2ReThetatEntry, v2GammaIntEntry, gradUSchemeLimit);
            }
            }
            else
            deviceKEpsilonCorrect(dm, wall, dbEps, dbK, dbU, gf.Ux, gf.Uy, gf.Uz,
                                  dK, dEps, dNut, gf.phiInt, gf.phiBnd,
                                  nu, relaxEps, relaxK, v2PairStop, v2PairStop,
                                  boundedK, boundedEps,
                                  limitedK, limitedEps, twoBykK, twoBykEps,
                                  keCoeffs, /*keCheckEvery*/1,
                                  // The case's OWN turbulence div and laplacian schemes. These were three
                                  // hardcoded `false`s while the SST call forty lines above forwarded the
                                  // very same variables, and while the driver printed what the case asked
                                  // for. Measured on validation/pitzDaily at 1000 iterations with every
                                  // linear solve pinned: brae reproduced the SUBSTITUTED equations to
                                  // eleven digits (U 1.29e-11, k 3.01e-11 against OpenFOAM run with
                                  // upwind + orthogonal) while sitting U 5.98e-03 / k 2.08e-02 from
                                  // OpenFOAM running the case's own dictionary -- a ratio of 4.6e+08. The
                                  // written k, epsilon, nut, U and p were BYTE-IDENTICAL with
                                  // `linearUpwind` and with `upwind` on div(phi,k), 5 iterations of 5.
                                  linearUpwindK, linearUpwindEps, nonOrthLaplacian,
                                  gsKE, gsKE,
                                  /*ami*/nullptr, /*cyc*/nullptr,
                                  static_cast<int>(v2NutWall), atmNutk,   // near-wall G0 uses the BC-chosen wall nut
                                  /*kDdt*/{}, /*eDdt*/{},
                                  /*rho*/nullptr, /*muLam*/nullptr,
                                  /*rhoBnd*/nullptr, /*nuWallFace*/nullptr,
                                  // DkEff(patchi)/DepsilonEff(patchi) from nut's OWN boundary.
                                  &nb,
                                  /*muBnd*/nullptr,
                                  v2GradLim,
                                  // kEpsilon::correct builds GbyNu from fvc::grad(U) (kEpsilon.C:237),
                                  // which resolves the case's `grad(U)` entry. These three arguments
                                  // used to fall through to their defaults, so the limiter never
                                  // reached the production term at all.
                                  gradUSchemeLimit,
                                  /*fvoKMask*/nullptr, /*fvoKVal*/nullptr,
                                  /*fvoEMask*/nullptr, /*fvoEVal*/nullptr,
                                  // solvers/k|epsilon/nSweeps -- the case's own sweep count.
                                  nSweepsKE, gsKESym,
                                  closureLapLimit);   // `limited corrected <psi>` on k and epsilon

            // OpenFOAM prints an Initial residual for every turbulence solve, and comparing those against
            // its log is how this path is checked against the oracle. Off unless asked for, so that the
            // gates that parse this log keep seeing the output they were written against.
            for (const ScalarSolveEntry& e : turbulenceReport())
            {
                if (printTurbResid)
                {
                    std::printf("    Solving for %s, Initial residual = %.9e, No Iterations %d\n",
                                e.field.c_str(), e.perf.initialResidual, e.perf.nIterations);
                }
                // Foam::bound's own line, immediately after that field's solve line -- where OpenFOAM
                // emits it, since bound() runs between the two solves in the model's correct(). NOT
                // under printTurbResid: that switch hides brae's residual lines so the gates parsing
                // this log keep seeing what they were written against, while `bounding <field>` is a
                // diagnostic OpenFOAM prints unconditionally and only when the guard actually fires.
                for (const auto& b : boundingReports())
                    if (b.field == e.field)
                        printBounding(b.field.c_str(), b.minValue, b.maxValue, b.average);
            }
            // Emptied by whoever DRAINED it. This driver never drained at all, so every report the
            // closures pushed accumulated for the whole run and none of them was ever printed.
            clearBoundingReports();

            const auto tRefresh0 = std::chrono::steady_clock::now();
            // nuEff for the NEXT iteration: nu + nut, with the boundary value from the wall function --
            // NOT the owner cell's. That distinction is the defect that once made boundary viscosity
            // 2000x too small; deviceBoundaryNut is what applies the wall function per face.
            // kOmegaSSTLM made it before its transition solve, and nothing since has moved nut, k or U
            if (!lmModel)
            {
                refreshBoundaryNut();
            }

            // nuEff = nu + nut on the DEVICE, where nut already lives. This used to pull nut and its
            // boundary to the host, add nu in a CPU loop, interpolate to the faces on the host and
            // upload three whole fields back -- 3.6-6.6 ms of every outer iteration on the flat plate,
            // most of it the three pageable uploads (each a stream sync). Every number is the same:
            // the cell value is `nu + nut[c]` in that order; the face value is fvc::interpolate's
            // `w*own + (1-w)*nei` (fvc.cu:203), which is the expression device_fvc.cu:24 evaluates in
            // the same order; the boundary value is `nu + nut_b` over the non-coupled boundary faces
            // in patch order -- the layout nb already has -- and `nu` beyond it, exactly as the host
            // `flat.resize(nBndFaces, nu)` padded. Gated by the momentum matrix to the bit.
            nuEffCellK<<<nuEffBlocks(nC), NUEFF_TPB>>>(nC, nu, dNut.data(), dNuCell.data());
            deviceInterpolate(dm, dNuCell, dNuFace);
            dNuBnd.resize(dm.nBndFaces);
            nuEffBndK<<<nuEffBlocks(dm.nBndFaces), NUEFF_TPB>>>(dm.nBndFaces, static_cast<int>(nb.size()), nu,
                                                    nb.data(), dNuBnd.data());
            cudaCheck(cudaGetLastError(), "nuEff refresh");
            const auto tNow = std::chrono::steady_clock::now();
            g_hookSeconds    += std::chrono::duration<double>(tNow - tHook0).count();
            g_refreshSeconds += std::chrono::duration<double>(tNow - tRefresh0).count();
        };
    }

    in.nuEffCell = &dNuCell; in.nuEffFace = &dNuFace; in.nuEffBndFace = &dNuBnd;
    in.relaxU = relaxU; in.relaxP = relaxP;

    // ---- linear-solver controls, from the case ------------------------------------------------
    // These were HARDCODED at tolerance 1e-10 / relTol 0, which is four to five orders tighter than any
    // case asks for. SIMPLE deliberately solves each inner system LOOSELY -- pitzDaily says
    // `relTol 0.1` -- because the outer iteration is what converges, not the inner solve. Ignoring that
    // does not give a wrong answer, it gives the right answer for roughly ten times the linear-algebra
    // work: measured 614 fine-grid SpMV per SIMPLE iteration against the existing solver's 62.
    //
    // maxIter and minIter follow OpenFOAM's lduMatrix::solver defaults (1000 and 0) and are READ FROM
    // EACH FIELD'S OWN ENTRY, because lduMatrix::solver::readControls does (lduMatrixSolver.C:190-208)
    // and because an `maxIter 10` in a case is a cap on the ANSWER, not a performance hint: two solvers
    // stopped by a cap hold two different residuals. This used to read maxIter from the `p` entry alone
    // and hand it to the momentum solve as well: validation/T3A caps
    // `"(U|k|omega|gammaInt|ReThetat)"` at 10 and says nothing about p, so brae ran U at 1000 against
    // OpenFOAM's 10. Honouring it does NOT change T3A's fate -- measured cold, iteration 100 reads
    // 2.53e-02 against 2.58e-02 before, and the case still leaves its basin by 200. The 5.2e-04 that an
    // earlier experiment saw came from capping `p` at 10, which OpenFOAM does not do; that is a lead
    // about brae's pressure step, not a fidelity fix, and it is not applied here.
    if (const FoamDict* solvers = fvSolution.subDict("solvers"))
    {
        // every solve here divides by the normFactor, so `norm none` on a field it solves is refused by name
        {
            std::vector<std::string> solved{"p", "U"};
            if (ras && turbulenceOn)
            {
                solved.push_back(saModel ? "nuTilda" : "k");
                if (!saModel)
                {
                    solved.push_back(sstModel ? "omega" : "epsilon");
                }
                if (lmModel)
                {
                    solved.push_back("ReThetat");
                    solved.push_back("gammaInt");
                }
            }
            for (const std::string& f : solved)
            {
                refuseSolverNormNone(solvers->subDict(f), f, "simpleFoam (V2)");
            }
        }
        // subDict resolves OpenFOAM regex keys, so `"(U|k|epsilon|omega|f|v2)"` is found by "U".
        if (const FoamDict* sp = solvers->subDict("p"))
        {
            in.tolP     = sp->scalarOr("tolerance", in.tolP);
            in.relTolP  = sp->scalarOr("relTol", 0.0);
            in.maxIterP = static_cast<int>(sp->scalarOr("maxIter", 1000));
            in.minIterP = static_cast<int>(sp->scalarOr("minIter", 0));
        }
        // p's V-cycle in double, as OpenFOAM's GAMG runs: the single one rounds a 1e-11 change in the far-field nut on
        // airFoil2D into 2.8e-08 in U where OpenFOAM moves 1.1e-11. CONTROL BRAE_CONTROL_V2_AMG_FP32=1: single, as before
        in.amgDoubleCycle = std::getenv("BRAE_CONTROL_V2_AMG_FP32") == nullptr;
        if (!in.amgDoubleCycle)
        {
            std::printf("CONTROL BRAE_CONTROL_V2_AMG_FP32 INJECTED: p's AMG V-cycle runs in single precision; this run's "
                        "numbers are deliberately wrong\n");
            std::fflush(stdout);
        }
        // k and epsilon take their own entry, which in most tutorials is the same regex key as U's.
        // The TRANSPORTED field's own entry, not the literal "k". SpalartAllmaras has no k, so this
        // block was skipped entirely on an SA case and tolerance, relTol and the smoothSolver selection
        // all stayed at brae's defaults -- validation/airFoil2D asks for `smoothSolver` with a
        // GaussSeidel smoother and `nSweeps 2` on nuTilda and got Jacobi-BiCGStab at brae's own
        // tolerance, silently. `subDict` resolves OpenFOAM's regex keys, so a case writing
        // `"(U|k|omega)"` is still found by whichever name the model carries.
        const FoamDict* sk = solvers->subDict(saModel ? "nuTilda" : "k");
        if (sk)
        {
            tolKE    = sk->scalarOr("tolerance", tolKE);
            relTolKE = sk->scalarOr("relTol", 0.0);
            gsKE     = (sk->wordOr("solver", "") == "smoothSolver" &&
                        (sk->wordOr("smoother", "") == "symGaussSeidel" ||
                         sk->wordOr("smoother", "") == "GaussSeidel"));
            // nSweeps for the transported scalars. `subDict` resolves OpenFOAM's regex keys, so a case
            // writing `"(U|k|omega)"` is found by either name; the cross-check below therefore only
            // fires when the case really did give the two fields separate entries with different
            // values. A NEGATIVE nSweeps is refused for the same reason as on U: smoothSolver.C:96-119
            // deletes the convergence test and reports a residual of ZERO, which residualControl reads
            // as converged.
            const std::string firstFld  = saModel ? "nuTilda" : "k";
            const std::string secondFld = sstModel ? "omega" : "epsilon";
            gsKESym = (sk->wordOr("smoother", "") != "GaussSeidel");
            // THE SHARED RULE (solvers/common/linear_solver_setup.cuh, turbPreconFor). This driver used
            // to decide here: `preconditioner == "DILU"`, hatched on BRAE_DILU rather than the
            // BRAE_DILU_KE every other driver reads, and with no notion of the Neumann series -- so a V2
            // case naming GAMG on the pair kept the bare diagonal that item 78 removed everywhere else,
            // and the two copies of the policy had already drifted apart in three ways. One function,
            // two callers.
            {
                const TurbPreconChoice ch = turbPreconFor(solvers, fvSolution, firstFld, gsKE);
                diluKE = ch.dilu;
                polyDegKE = ch.polyDeg;
            }
            nSweepsKE = static_cast<int>(sk->scalarOr("nSweeps", 1));
            if (nSweepsKE < 0)
                throw std::runtime_error(
                    "system/fvSolution asks for `nSweeps " + std::to_string(nSweepsKE) + "` on "
                    + firstFld + ". A negative nSweeps is OpenFOAM's FIXED-SWEEP mode "
                    "(smoothSolver.C:96-119): it deletes the convergence test and reports a residual of "
                    "zero, which residualControl reads as converged. brae has no such mode.");
            if (nSweepsKE < 1) nSweepsKE = 1;
            if (!saModel)
                if (const FoamDict* ss = solvers->subDict(secondFld))
                {
                    if (gsKE && (ss->wordOr("smoother", "") != "GaussSeidel") != gsKESym)
                        throw std::runtime_error(
                            "system/fvSolution names a `GaussSeidel` smoother on one of " + firstFld
                            + " / " + secondFld + " and `symGaussSeidel` on the other. Those are "
                              "different OpenFOAM smoothers -- GaussSeidelSmoother.C sweeps ascending "
                              "only, symGaussSeidelSmoother.C also sweeps back -- and this driver "
                              "carries one smoother for the transported pair, so running would apply "
                              "one field's setting under the other's name.");
                    const int n2 = static_cast<int>(ss->scalarOr("nSweeps", 1));
                    if (n2 != nSweepsKE)
                        throw std::runtime_error(
                            "system/fvSolution sets `nSweeps` to " + std::to_string(nSweepsKE) + " on "
                            + firstFld + " and " + std::to_string(n2) + " on " + secondFld
                            + ". This driver carries one sweep count for the transported pair, so "
                              "running would apply one field's smoothSolver setting under the other's "
                              "name.");
                }
            if (keCoeffs.realizable)
            std::printf("  RASModel realizableKE: variable Cmu (A0=%g C2=%g sigmaEps=%g)\n",
                        keCoeffs.A0, keCoeffs.C2, keCoeffs.sigmaEps);
        std::printf("  k/epsilon solves: tol=%.1e relTol=%.3g  solver=%s\n",
                    tolKE, relTolKE,
                    gsKE ? (gsKESym ? "smoothSolver + symGaussSeidel (OpenFOAM's own sweep, level-scheduled)"
                                    : "smoothSolver + GaussSeidel (ascending only, OpenFOAM's own sweep)")
                         : (diluKE ? "DILUPBiCGStab"
                                   : polyDegKE > 1
                                        ? ("PBiCGStab preconditioned with a degree-"
                                           + std::to_string(polyDegKE)
                                           + " truncated Neumann series (the case names none)").c_str()
                                        : "diagonalPBiCGStab"));
        }
        // CONTROL BRAE_CONTROL_LM_SOLVE_KE=1: both on k's rule, at kUnreadEntryMaxIter, unrefused
        if (lmModel && std::getenv("BRAE_CONTROL_LM_SOLVE_KE"))
        {
            std::printf("CONTROL BRAE_CONTROL_LM_SOLVE_KE INJECTED: ReThetat and gammaInt are solved on k's rule; this "
                        "run's numbers are deliberately wrong\n");
        }
        else if (lmModel)
        {
            const char* names[2] = {"ReThetat", "gammaInt"};
            ScalarSolveSettings* settings[2] = {&v2ReThetatSolve, &v2GammaIntSolve};
            const ScalarSolveSettings** entries[2] = {&v2ReThetatEntry, &v2GammaIntEntry};
            for (int q = 0; q < 2; ++q)
            {
                const std::string why = v2TransitionSolve(solvers, names[q], diluKE, polyDegKE, *settings[q]);
                if (!why.empty())
                    throw std::runtime_error("brae: simpleFoam (V2): kOmegaSSTLM: " + why + "; refused rather than "
                                             "solved otherwise");
                *entries[q] = settings[q];
            }
        }
        if (const FoamDict* su = solvers->subDict("U"))
        {
            in.tolU     = su->scalarOr("tolerance", in.tolU);
            in.relTolU  = su->scalarOr("relTol", 0.0);
            in.maxIterU = static_cast<int>(su->scalarOr("maxIter", 1000));
            in.minIterU = static_cast<int>(su->scalarOr("minIter", 0));
            // nSweeps (smoothSolver.C:78, default 1). A NEGATIVE value is a different solver, not a
            // tuning of this one: smoothSolver.C:96-119 smooths -nSweeps times with no normFactor, no
            // residual and no convergence test, and reports a residual of ZERO -- which residualControl
            // then reads as converged (measured on validation/airFoil2D: "SIMPLE solution converged in
            // 1 iterations"). Substituting a convergence-tested loop there would change how many outer
            // iterations the whole run takes, i.e. the answer, so it is refused rather than approximated.
            const int nSweepsU = static_cast<int>(su->scalarOr("nSweeps", 1));
            if (nSweepsU < 0)
                throw std::runtime_error(
                    "system/fvSolution asks for `nSweeps " + std::to_string(nSweepsU) + "` on U. A "
                    "negative nSweeps is OpenFOAM's FIXED-SWEEP mode (smoothSolver.C:96-119): it deletes "
                    "the convergence test and reports a residual of zero, which residualControl reads as "
                    "converged. brae has no such mode, and running its convergence-tested loop instead "
                    "would change how many SIMPLE iterations the case takes.");
            in.nSweepsU = (nSweepsU > 0) ? nSweepsU : 1;
            // OpenFOAM's SELECTION, exactly: `solver smoothSolver` + a GaussSeidel-family smoother.
            // The selection is matched; the ALGORITHM is not -- brae's sweep is multicolour where
            // OpenFOAM's is index order (see the envelope notice above, and device_amg.cuh). Anything
            // else (PBiCG[Stab], GAMG, ...) keeps Jacobi-BiCGStab, announced below as the substitution
            // it is.
            const std::string usolv = su->wordOr("solver", "");
            const std::string usm   = su->wordOr("smoother", "");
            // fvSolution solvers/U/preconditioner. OpenFOAM's PBiCGStab is a preconditioned BiCGStab and
            // the tutorials ask for DILU; this driver ran Jacobi and announced it, while the compressible
            // mirror has honoured the entry since queue item 27 (it measured k at 5.4e-09 from OpenFOAM
            // under Jacobi against 8.4e-12 under DILU, on assembled systems agreeing to 1e-11 -- the gap
            // was the stopping point, not the discretisation). BRAE_DILU=0/1 overrides in both directions.
            diluU = su->wordOr("preconditioner", "") == "DILU";
            if (const char* e = std::getenv("BRAE_DILU")) diluU = std::atoi(e) != 0;
            in.uSymGaussSeidel = (usolv == "smoothSolver" &&
                                  (usm == "symGaussSeidel" || usm == "GaussSeidel"));
            // WHICH of the two: GaussSeidelSmoother.C sweeps ascending only.
            in.uGaussSeidelSymmetric = (usm != "GaussSeidel");
            if (!in.uSymGaussSeidel && !usolv.empty())
            {
                const std::string want = su->wordOr("preconditioner", "");
                if (usolv == "PBiCGStab" && diluU && (want.empty() || want == "DILU"))
                    std::printf("  U: PBiCGStab preconditioned with DILU, as system/fvSolution asks\n");
                else
                    std::printf("NOTICE (simpleFoam v2): system/fvSolution asks for `%s`%s on U; brae runs "
                                "a BiCGStab preconditioned with %s instead. Same matrix, different Krylov "
                                "method and iteration count.\n", usolv.c_str(),
                                want.empty() ? "" : (" + `" + want + "`").c_str(), diluU ? "DILU" : "the diagonal");
            }
        }
    }
    // minIter is printed beside maxIter because it is the same kind of statement: a floor on how far the
    // solve runs, read from the field's own entry, and a case that sets one has said something about the
    // answer it wants.
    std::printf("  linear solves: p tol=%.1e relTol=%.3g maxIter=%d minIter=%d   "
                "U tol=%.1e relTol=%.3g maxIter=%d minIter=%d\n",
                in.tolP, in.relTolP, in.maxIterP, in.minIterP,
                in.tolU, in.relTolU, in.maxIterU, in.minIterU);
    // Both are pure execution strategy -- same matrix, same stopping criterion -- so they are on by
    // default and env-overridable for A/B measurement rather than being case settings.
    // The AMG hierarchy is already reused across ITERATIONS (SolverWorkspace::amgBuilt); this reuses it
    // across RUNS. Opt-in, because it writes a file into the case.
    if (const char* e = std::getenv("BRAE_AMG_CACHE"))
        if (e[0] == '1') in.amgCacheDir = caseDir + "/constant/polyMesh";
    if (const char* e = std::getenv("BRAE_VCYCLE_GRAPH")) in.captureVcycle = (e[0] == '1');
    if (const char* e = std::getenv("BRAE_PCG_CHECK_EVERY")) in.pcgCheckEvery = std::max(1, std::atoi(e));
    std::printf("  pressure: V-cycle graph %s, residual read every %d PCG iteration(s)\n",
                in.captureVcycle ? "ON" : "off", in.pcgCheckEvery);
    // ---- fvOptions: upload the porous zone ----------------------------------------------------
    // The device kernel takes DIAGONAL d/f and applies the 0.5 itself, so the RAW f goes across and a
    // ROTATED coordinate system has to be refused rather than silently flattened -- dropping the
    // off-diagonals of a rotated D would apply the resistance along the wrong axes.
    DevicePorosity porosity;
    {
        const cpu::fvOptions::OptionList ol = cpu::fvOptions::read(caseDir, m);
        for (const auto& o : ol.options)
        {
            if (!o.active || !o.unsupported.empty()) continue;
            if (o.rotorDisk || o.actuationDisk) continue;   // built below, from readFvOptions + the mesh
            const scalar offD = std::fabs(o.D.xy) + std::fabs(o.D.xz) + std::fabs(o.D.yz)
                              + std::fabs(o.D.yx) + std::fabs(o.D.zx) + std::fabs(o.D.zy);
            const scalar offF = std::fabs(o.F.xy) + std::fabs(o.F.xz) + std::fabs(o.F.yz)
                              + std::fabs(o.F.yx) + std::fabs(o.F.zx) + std::fabs(o.F.zy);
            const scalar sc = std::fabs(o.D.xx) + std::fabs(o.D.yy) + std::fabs(o.D.zz) + 1.0;
            if (offD + offF > 1e-10*sc)
                throw std::runtime_error(
                    "fvOptions `" + o.name + "`: the DarcyForchheimer coordinateSystem is rotated, so D "
                    "and F have off-diagonal entries. The device porosity kernel takes diagonal "
                    "coefficients only; refusing rather than dropping them.");
            porosity.active = true;
            porosity.cells.copyFrom(o.cells);
            porosity.d = vector{o.D.xx, o.D.yy, o.D.zz};
            // F already carries the 0.5 (calcTransformModelData); the kernel applies it again, so the
            // RAW f is what it wants back.
            porosity.f = vector{2.0*o.F.xx, 2.0*o.F.yy, 2.0*o.F.zz};
            std::printf("  fvOptions `%s`: explicitPorositySource/DarcyForchheimer on %d cells, "
                        "d=(%.4g %.4g %.4g)\n", o.name.c_str(), (int)o.cells.size(),
                        porosity.d.x, porosity.d.y, porosity.d.z);
        }
    }
    in.porosity  = porosity.active ? &porosity : nullptr;

    // rotorDiskSource. The parameters come from readFvOptions (the same reader the shipped solver uses)
    // and the per-cell geometry from the mesh. The force itself is the blade-element calculation gated
    // against OpenFOAM's own reported drag/lift/AOA in tests/rotordisk_vs_openfoam.sh.
    DeviceRotorDisk     rotor;
    DeviceActuationDisk actuationDisk;
    {
        std::map<std::string, std::vector<label>> rzones;
        {
            std::ifstream a(caseDir + "/constant/polyMesh/cellZones");
            std::ifstream b(caseDir + "/constant/polyMesh/cellZones.gz");
            if (a.good() || b.good()) rzones = readCellZones(caseDir + "/constant/polyMesh");
        }
        const FvOptionsData fvo = readFvOptions(caseDir, rzones, g.V(), nC, g.C());
        // A source brae recognises by name but cannot apply here would otherwise run as if it were not
        // in the case at all -- a turbine site with no turbines converges perfectly well.
        if (!fvo.unsupported.empty())
        {
            std::string msg = "brae: fvOptions this driver cannot apply:";
            for (const std::string& u : fvo.unsupported) msg += "\n  - " + u;
            throw std::runtime_error(msg);
        }
        if (fvo.rotor.active)
        {
            rotor = buildDeviceRotorDisk(fvo.rotor, g.C(), g.Sf(), m.owner(), m.neighbour(),
                                         m.nInternalFaces());
            std::printf("  fvOptions rotorDisk: %d cells, rMax %.4g, omega %.4g rad/s, %d blades\n",
                        rotor.n, rotor.rMax, rotor.omega, (int)rotor.nBlades);
        }
        if (fvo.adActive)
        {
            actuationDisk = buildDeviceActuationDisk(fvo, dm.V, nC);
            for (std::size_t di = 0; di < actuationDisk.disks.size(); ++di)
            {
                const auto& d = actuationDisk.disks[di];
                std::printf("  fvOptions actuationDisk %zu: area %.4g, a %.6g, disk volume %.6g, "
                            "%d monitor cell(s)\n", di + 1, d.area, d.a, d.vtot, (int)d.nmon);
            }
        }
    }
    in.rotor         = rotor.active ? &rotor : nullptr;
    in.actuationDisk = actuationDisk.active ? &actuationDisk : nullptr;

    in.nuLaminar = nu;
    // The gradSchemes `grad(U)` entry, a SEPARATE lookup from linearUpwind's named gradient above. It is
    // printed on its own line because the two can differ (validation/rotorDisk) and because the single
    // line this replaced named the SCHEME while carrying linearUpwind's value -- the display string
    // asserting a capability the code did not have.
    in.gradUSchemeLimitK = gradUDivDevLimit;
    if (gradUCaseLimit > 0.0)
        std::printf("  gradSchemes grad(U): cellLimited Gauss linear %g "
                    "(fvc::grad(U): divDevReff + the closures)\n", gradUCaseLimit);

    std::printf("  U solver: %s\n",
                // "as the case asks" was the display string this line used to carry, and it was the
                // shared-capability-notice defect: the SELECTION is the case's, the sweep order is not.
                in.uSymGaussSeidel ? (in.uGaussSeidelSymmetric
                                        ? "smoothSolver + symGaussSeidel (OpenFOAM's own sweep, level-scheduled)"
                                        : "smoothSolver + GaussSeidel (ascending only, OpenFOAM's own sweep)")
                                   : "Jacobi-BiCGStab");
    in.momentumPredictor = cd.momentumPredictor;
    in.nNonOrthogonalCorrectors = cd.nNonOrthogonalCorrectors;
    in.pRefCell = f.pRefCell; in.pRefValue = f.pRefValue;
    in.takeUAtBoundary = &dTakeU; in.adjustable = &dAdjust;
    in.consistent = cd.consistent;
    if (in.consistent)
        std::printf("  SIMPLE/consistent: SIMPLEC, rAtU = 1/(1/rAU - UEqn.H1())\n");
    // `bounded Gauss <scheme>`: -fvm::Sp(fvc::div(phi), U), implemented on both paths and matched to
    // 2.9e-16 (tests/test_ueqn_cuda.cu), so it is READ rather than refused.
    {
        const std::string sc = divUScheme(caseDir);
        in.scheme = sc == "linearUpwind"   ? cpu::DivScheme::linearUpwind
                  : sc == "linearUpwindV"  ? cpu::DivScheme::linearUpwindV
                  : sc == "limitedLinear"  ? cpu::DivScheme::limitedLinear
                  : sc == "limitedLinearV" ? cpu::DivScheme::limitedLinearV
                  : sc == "LUST"           ? cpu::DivScheme::LUST
                                           : cpu::DivScheme::upwind;
        in.linearUpwind = (in.scheme == cpu::DivScheme::linearUpwind);
        in.schemeCoeff = divUSchemeCoeff(caseDir, 1.0);
        // The gradient linearUpwind NAMES: `cellLimited Gauss linear <k>` limits it, and the envelope
        // above has already refused any other resolution. Measured on windAroundBuildings, running the
        // plain Gauss gradient where the case names cellLimited leaves the momentum residual 272x
        // OpenFOAM's own instead of 1.4x -- the correction does not vanish at convergence.
        linearUpwindGradUnsupported(caseDir, &in.gradULimitK);
        if (in.gradULimitK > 0.0)
            std::printf("  div(phi,U) %s's named gradient: cellLimited Gauss linear %g\n",
                        sc.empty() ? "linearUpwind" : sc.c_str(), in.gradULimitK);
        std::printf("  div(phi,U) scheme: %s", sc.empty() ? "upwind" : sc.c_str());
        if (in.scheme == cpu::DivScheme::limitedLinear || in.scheme == cpu::DivScheme::limitedLinearV)
            std::printf(" %g", in.schemeCoeff);
        std::printf("\n");
    }
    in.bounded = divUBounded(caseDir);
    if (in.bounded) std::printf("  div(phi,U) is bounded: applying -fvm::Sp(fvc::div(phi), U)\n");

    // The non-orthogonal correction, both halves: nonOrthDeltaCoeffs in the implicit coefficients and the
    // deferred correction in the source, in the momentum equation and the pressure equation alike. Matched
    // to the reference to 5e-16 (tests/test_ueqn_cuda.cu, tests/test_peqn_cuda.cu) and gated against real
    // OpenFOAM on a non-orthogonal mesh (tests/nonorth_vs_openfoam.sh), so it is READ rather than refused.
    {
        in.correctedLaplacian = nonOrthLaplacian;
        in.snGradLimitCoeff   = snGradLimitK;
        if (snGradLimitK > 0.0)
            std::printf("  laplacianSchemes: `limited %g corrected` -- the non-orthogonal correction is "
                        "capped against the orthogonal part\n", snGradLimitK);
    }
    std::printf("  laplacianSchemes: non-orthogonal correction %s\n",
                in.correctedLaplacian ? "ON (`corrected`)" : "OFF (`uncorrected`/`orthogonal`)");

    // ONE TIME DIRECTORY, written the way OpenFOAM writes one. Called wherever Time::operator++ would
    // have set writeTime (see wc below) and on residualControl convergence, where simpleControl::loop
    // calls runTime.writeAndEnd() (simpleControl.C:152). It used to run exactly once, after the loop,
    // whatever controlDict said: a 1000-iteration T3A run with `writeInterval 500` wrote 1000/ and
    // nothing else where OpenFOAM writes 500 and 1000 -- and a run that stopped at an endTime that is
    // NOT a write time wrote that time, which OpenFOAM does not (Time::run() has no end-of-run write;
    // only writeTime_ and writeAndEnd write). Both halves are gated by tests/write_cadence_vs_openfoam.
    auto writeTimeDir = [&](const std::string& tname)
    {
        const std::string outDir = caseDir + "/" + tname;
        std::filesystem::create_directories(outDir);
        const std::string src = caseDir + "/" + startTime;

        const std::vector<scalar> pOut = gf.p.host();
        const std::vector<scalar> ux = gf.Ux.host(), uy = gf.Uy.host(), uz = gf.Uz.host();
        std::vector<vector> UOut(nC);
        for (label c = 0; c < nC; ++c) UOut[c] = {ux[c], uy[c], uz[c]};

        // THE SOLVED BOUNDARY VALUES, not the start directory's. Every call here used to omit
        // writeVolField's `computedBoundary` argument, which makes it ECHO the template it read -- so a
        // V2 time directory carried the 0/ boundary on every patch the solve had moved. Measured on
        // backwardFacingStep2D: the walls' nut came out `value uniform 0` (the 0/ placeholder) where
        // the legacy driver writes the solved `nonuniform List<scalar>`, i.e. the wall function's
        // viscosity was absent from the output. A restart from such a directory restarts from the wrong
        // state, and any wall post-processing reads a zero that was never the answer.
        DeviceBuffer<scalar> pB, uxB, uyB, uzB;
        deviceBCValue(dbP, gf.p, pB);
        deviceBCValue(dbU.comp[0], gf.Ux, uxB);
        deviceBCValue(dbU.comp[1], gf.Uy, uyB);
        deviceBCValue(dbU.comp[2], gf.Uz, uzB);
        const std::vector<scalar> hpB = pB.host();
        const std::vector<scalar> hxB = uxB.host(), hyB = uyB.host(), hzB = uzB.host();
        std::vector<vector> UB(hxB.size());
        for (std::size_t i = 0; i < hxB.size(); ++i) UB[i] = vector{hxB[i], hyB[i], hzB[i]};

        writeVolField<scalar>(src + "/p", outDir + "/p", pOut, fvp, 16, hpB);
        writeVolField<vector>(src + "/U", outDir + "/U", UOut, fvp, 16, UB);
        // phi: createPhi.H registers it AUTO_WRITE, so every OpenFOAM time directory carries the
        // continuity-satisfying flux and a restart resumes from it (createPhi reads it READ_IF_PRESENT).
        // Without this a brae time directory could not be restarted from -- by OpenFOAM or by brae --
        // without recomputing phi from U, which is the fresh-start fallback, not the corrected flux.
        // DeviceBoundary skips coupled patches, which is exactly the layout writeSurfaceField takes.
        writeSurfaceField(outDir + "/phi", gf.phiInt.host(), gf.phiBnd.host(), fvp, 16);
        if (ras)
        {
            // SpalartAllmaras transports nuTilda in the k slot and has no second field.
            const std::string first = saModel ? "nuTilda" : "k";
            DeviceBuffer<scalar> kB;
            deviceBCValue(dbK, dK, kB);
            writeVolField<scalar>(src + "/" + first, outDir + "/" + first, dK.host(), fvp, 16, kB.host());
            if (!saModel)
            {
                DeviceBuffer<scalar> eB;
                deviceBCValue(dbEps, dEps, eB);
                writeVolField<scalar>(src + "/" + secondField, outDir + "/" + secondField,
                                      dEps.host(), fvp, 16, eB.host());
            }
            // nut's boundary is NOT a BC evaluation: the wall faces carry what the wall function
            // computed, which is exactly what `nb` holds (deviceBoundaryNut writes the whole boundary
            // there). Evaluating dbNut instead would put the `calculated` placeholder back on the walls.
            writeVolField<scalar>(src + "/nut", outDir + "/nut", dNut.host(), fvp, 16,
                                  nb.size() ? nb.host() : std::vector<scalar>());
            // kOmegaSSTLM's two transported scalars are AUTO_WRITE too (kOmegaSSTLM.C:439, :453). They
            // were solved every iteration and never written, so no LM case could be restarted from
            // brae's output and no gate could compare them -- and OpenFOAM's own gammaInt carries the
            // clearest period-2 signature of any field in T3A's transient.
            if (lmModel)
            {
                DeviceBuffer<scalar> rB, gB;
                deviceBCValue(dbReThetat, dReThetat, rB);
                deviceBCValue(dbGammaInt, dGammaInt, gB);
                writeVolField<scalar>(src + "/ReThetat", outDir + "/ReThetat", dReThetat.host(), fvp, 16, rB.host());
                writeVolField<scalar>(src + "/gammaInt", outDir + "/gammaInt", dGammaInt.host(), fvp, 16, gB.host());
            }
        }
        // The second field is `omega` under kOmegaSST; the file was always written under its right name,
        // but this line claimed `epsilon` for every model.
        const std::string turbFields =
            ras ? (saModel ? std::string(",nuTilda,nut")
                           : ",k," + secondField + ",nut" + (lmModel ? std::string(",ReThetat,gammaInt") : std::string()))
                : std::string();
        std::printf("written %s/{U,p,phi%s}\n", outDir.c_str(), turbFields.c_str());
    };
    // The case's own cadence, exactly the object the legacy driver reads: writeControl / writeInterval /
    // purgeWrite from controlDict (Foam::Time::operator++, TimeIO.C purgeWrite), measured from the
    // RESOLVED start so a `startFrom latestTime` restart names its output from where it restarted.
    WriteControl wc(controlDict);
    wc.setStartTime(startTimeVal);
    std::string lastWritten;

    // The DILU factorisation's level schedule: built once per mesh (it depends only on the addressing),
    // refreshed per solve inside the solver. Held here so it outlives every step that references it.
    DeviceDilu dilu;
    if (diluU || diluKE) dilu = buildDeviceDilu(m.owner(), m.neighbour(), m.nCells());
    in.preconU = (diluU && dilu.valid) ? &dilu : nullptr;
    // turbPrecon() is process-wide and the legacy driver sets it too, so write it EITHER WAY: what this
    // run means, not what some earlier construction left behind.
    turbPrecon() = (diluKE && dilu.valid) ? &dilu : nullptr;
    turbPolyDeg() = (diluKE && dilu.valid) ? 1 : polyDegKE;     // same reason: write it either way

    // ---- the freestream family's stored values (StepInput::fsUbGrad and the hooks) -------------------
    // U's and p's patch values as read -- OpenFOAM's mixed constructor keeps the file's `value`
    // (freestreamVelocityFvPatchVectorField.C:55-58) and so does the host field -- then kept where OpenFOAM
    // evaluates them. Only with a freestream patch (a wedge's category 5 is geometry, not one), and not under
    // the control BRAE_CONTROL_FREESTREAM_REEVALUATE=1, which re-derives Up from the cells once an iteration as
    // this driver did before. The default driver's arrangement (device_simple_foam.cu, UbStored_).
    bool hasFreestream = false;
    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
    {
        if ((f.U.boundary[pi]->bcCategory() == 5 && !f.U.boundary[pi]->wedgeFaceT())
         || f.p.boundary[pi]->bcCategory() == 5)
        {
            hasFreestream = true;
        }
    }
    const bool fsStored = hasFreestream && std::getenv("BRAE_CONTROL_FREESTREAM_REEVALUATE") == nullptr;
    DeviceBuffer<scalar> fsUb[3];
    DeviceBuffer<scalar> fsUbGrad[3];
    const DeviceBuffer<scalar>* fsUbGradP[3] = {&fsUbGrad[0], &fsUbGrad[1], &fsUbGrad[2]};
    DeviceBuffer<scalar> fsPb;
    if (fsStored)
    {
        std::vector<scalar> ub[3], pb;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type)) continue;
            const std::vector<vector>& v = f.U.boundary[pi]->value();
            const std::vector<scalar>& w = f.p.boundary[pi]->value();
            for (label i = 0; i < fvp[pi].size; ++i)
            {
                // an `empty` patch holds no values; its faces are never in the freestream mask
                const std::size_t j = static_cast<std::size_t>(i);
                const vector u = j < v.size() ? v[j] : vector{0, 0, 0};
                ub[0].push_back(u.x);
                ub[1].push_back(u.y);
                ub[2].push_back(u.z);
                pb.push_back(j < w.size() ? w[j] : scalar(0));
            }
        }
        if (static_cast<int>(ub[0].size()) != dbU.comp[0].n || static_cast<int>(pb.size()) != dbP.n)
            throw std::runtime_error("brae simpleFoam v2: U's and p's stored patch values do not span the device boundary");
        for (int k = 0; k < 3; ++k) fsUb[k].copyFrom(ub[k]);
        fsPb.copyFrom(pb);
        in.fsUbGrad = fsUbGradP;
        in.fsPbStored = &fsPb;
        in.fsAfterMomentum = [&]()
        {
            deviceBCValue(dbU.comp[0], gf.Ux, fsUb[0]);
            deviceBCValue(dbU.comp[1], gf.Uy, fsUb[1]);
            deviceBCValue(dbU.comp[2], gf.Uz, fsUb[2]);
        };
        in.fsBeforePressureLoop = [&]()
        {
            deviceUpdateMixedFreestream(dbU, dbP, gf.phiBnd, gf.Ux, gf.Uy, gf.Uz, nullptr, /*which=*/2,
                                        &fsUb[0], &fsUb[1], &fsUb[2]);
        };
        in.fsAfterCorrection = [&]()
        {
            deviceUpdateMixedFreestream(dbU, dbP, gf.phiBnd, gf.Ux, gf.Uy, gf.Uz, nullptr, /*which=*/1,
                                        &fsUb[0], &fsUb[1], &fsUb[2]);
            deviceBCValue(dbU.comp[0], gf.Ux, fsUb[0]);
            deviceBCValue(dbU.comp[1], gf.Uy, fsUb[1]);
            deviceBCValue(dbU.comp[2], gf.Uz, fsUb[2]);
        };
    }

    // after every refusal above, so a case they name keeps their message
    {
        std::vector<std::string> unvalidated;
        refuseV2Unvalidated(caseDir, m, fvp, turbProps, fvSolution, f.U, unvalidated);
        if (!unvalidated.empty())
        {
            std::string msg = "brae: simpleFoamV2 (BRAE_SIMPLEFOAM_V2=1) refuses this case:\n";
            for (const std::string& b : unvalidated) msg += "  - " + b + "\n";
            msg += "Unset BRAE_SIMPLEFOAM_V2 to run the default simpleFoam path.";
            throw std::runtime_error(msg);
        }
    }
    piovInflowStop(0);

    // ---- the SIMPLE loop ---------------------------------------------------------------------
    SolverWorkspace ws;
    std::map<std::string, scalar> residuals;
    label iter = 0;
    scalar timeValue = startTimeVal;
    // BRAE_MEMORY_PROBE: the memory the run holds at fixed iterations (solvers/common/memory_probe.cuh)
    MemoryProbe memProbe;
    memProbe.startUp();
    while (ctl.loop(iter + 1, nSteps, residuals))
    {
        ++iter;
        timeValue += deltaT;   // Time::operator++ ACCUMULATES the value, it does not multiply (Time.C:1067)
        // inletOutlet: resolve each face to fixedValue|zeroGradient from the PREVIOUS iteration's
        // boundary flux, as OF's updateCoeffs does. The rebuilt driver did NONE of this -- the mask was
        // built once and never consulted -- so an inletOutlet outlet stayed pinned at its inletValue with
        // full convection and laplacian coupling where OF switches to zeroGradient on outflow. On
        // airFoil2D that is nuTilda's whole far field (`freestream` derives from inletOutlet), and the
        // run diverged to nuTilda ~1e+36 while residualControl still reported convergence.
        deviceUpdateInletOutlet(dbU, gf.phiBnd);
        deviceUpdateInletOutlet(dbP, gf.phiBnd);
        // flowRateInletVelocity's updateCoeffs, at OpenFOAM's point for it -- see the set-up above.
        for (std::size_t k = 0; k < frMask.size(); ++k)
            deviceUpdateFlowRateInlet(dbU, frMask[k], frAvgU[k], frNx, frNy, frNz);
        if (ras)
        {
            deviceUpdateInletOutlet(dbK, gf.phiBnd);
            if (!saModel) deviceUpdateInletOutlet(dbEps, gf.phiBnd);
        }

        // OF freestreamVelocity/freestreamPressure updateCoeffs: valueFraction = 0.5 -/+ 0.5*(U.n)/|U|,
        // rebuilt from the (lagged) flow angle every iteration. Leaving it at the 0.5 seed makes every
        // far-field face a half-and-half blend whether it is inflow or outflow; on airFoil2D, whose whole
        // far field is freestream, that and the mixed evaluate() blend were worth 372x -> 47x on the
        // momentum residual and 3551x -> 136x on pressure.
        // With the stored values: U's valueFraction only, from the stored Up (freestreamPressure's moves at the
        // pressure assembly, fsBeforePressureLoop), and the momentum assembly's gradients read the stored value
        // on the freestream faces (fsUbGrad).
        if (fsStored)
        {
            deviceUpdateMixedFreestream(dbU, dbP, gf.phiBnd, gf.Ux, gf.Uy, gf.Uz, nullptr, /*which=*/1,
                                        &fsUb[0], &fsUb[1], &fsUb[2]);
            deviceBCValue(dbU.comp[0], gf.Ux, fsUbGrad[0]);
            deviceBCValue(dbU.comp[1], gf.Uy, fsUbGrad[1]);
            deviceBCValue(dbU.comp[2], gf.Uz, fsUbGrad[2]);
            const DeviceBuffer<scalar>* stored[3] = {&fsUb[0], &fsUb[1], &fsUb[2]};
            deviceStoredFreestreamValues(dbU, stored, fsUbGrad);
        }
        else if (hasMixedBC)
            deviceUpdateMixedFreestream(dbU, dbP, gf.phiBnd, gf.Ux, gf.Uy, gf.Uz, nullptr);

        residuals = simpleStep(gf, ws, dm, dbU, dbP, in);
        piovInflowStop(iter);
        // OF prints the TIME NAME (simpleFoam.C:100, runTime.timeName()), not the iteration index. The
        // two coincide only at startTime 0 with deltaT 1 -- which every fixture in validation/ happens
        // to be, so no gate could see this.
        std::printf("Time = %s   U initial residual = %.6e   p initial residual = %.6e\n",
                    WriteControl::timeName(timeValue).c_str(),
                    residuals.count("U") ? residuals.at("U") : 0.0,
                    residuals.count("p") ? residuals.at("p") : 0.0);
        // ...and then OpenFOAM's own line per solve (SolverPerformance.C:99-117): `<solver>:  Solving
        // for <field>, Initial residual = a, Final residual = b, No Iterations n`, at its default six
        // significant figures, so a brae log diffs against an OpenFOAM one. The final residual is the
        // number the compact line above cannot give: where the solve STOPPED, which item 32 showed is
        // what decides whether this case converges. The solver name is brae's own, as on the legacy
        // driver -- a log that said `smoothSolver:` or `GAMG:` would be asserting a capability.
        {
            // The name says what RAN. With the case's `preconditioner DILU` honoured (item 74) the
            // momentum solve IS OpenFOAM's PBiCGStab, and OpenFOAM spells that line `DILUPBiCGStab:`
            // (lduMatrix::solver::New composes preconditioner + solver), so brae spells it the same and
            // the two logs diff line for line. Without DILU it is a diagonal-preconditioned BiCGStab and
            // says so -- still brae's own name for brae's own solver, never a capability it lacks.
            const char* uSolv = in.uSymGaussSeidel
                              ? (in.uGaussSeidelSymmetric ? "smoothSolver[symGaussSeidel]"
                                                          : "smoothSolver[GaussSeidel]")
                              : (in.preconU ? "DILUPBiCGStab" : "diagonalPBiCGStab");
            for (const auto& r : ws.report)
                std::printf("%s:  Solving for %s, Initial residual = %g, Final residual = %g, "
                            "No Iterations %d\n",
                            r.field == "p" ? "AMG-PCG" : uSolv, r.field.c_str(),
                            r.initial, r.final, r.nIterations);
        }
        // runTime.write() (simpleFoam.C:106): a time directory whenever Time::operator++ set writeTime.
        if (wc.isWriteTime(static_cast<int>(iter), timeValue))
        {
            const std::string tname = WriteControl::timeName(timeValue);
            writeTimeDir(tname);
            wc.recordWritten(caseDir, tname);
            lastWritten = tname;
        }
        memProbe.iteration(iter);
    }
    memProbe.loopEnd(iter);
    if (ctl.converged())
    {
        std::printf("SIMPLE solution converged in %d iterations\n", static_cast<int>(iter));
        // runTime.writeAndEnd() -- the converged state is written whether or not it is a write time.
        const std::string tname = WriteControl::timeName(timeValue);
        if (tname != lastWritten)
        {
            writeTimeDir(tname);
            wc.recordWritten(caseDir, tname);
            lastWritten = tname;
        }
    }
    else if (lastWritten != WriteControl::timeName(timeValue))
    {
        // OpenFOAM writes nothing here -- Time::run() has no end-of-run write, so an endTime that is not
        // a multiple of the write interval leaves no directory. brae used to write it anyway. Said
        // plainly so a missing directory reads as the case's own setting and not as a crash.
        std::printf("endTime %s is not a write time under the case's writeControl/writeInterval: no "
                    "time directory written, as OpenFOAM writes none\n",
                    WriteControl::timeName(timeValue).c_str());
    }
    if (std::getenv("BRAE_PHASE_TIME"))
        std::printf("  [phase] turbulence hook %.3f s (%.1f ms/iter), of which the nuEff host "
                    "round-trip %.3f s (%.1f ms/iter), over %d iterations\n",
                    g_hookSeconds,    iter ? 1e3 * g_hookSeconds    / (double)iter : 0.0,
                    g_refreshSeconds, iter ? 1e3 * g_refreshSeconds / (double)iter : 0.0,
                    static_cast<int>(iter));
    memProbe.end(iter);

    // ---- write -------------------------------------------------------------------------------
    return static_cast<int>(iter);
}

} // namespace gpu
} // namespace brae
