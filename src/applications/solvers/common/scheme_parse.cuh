#pragma once
// Shared fvSchemes div/laplacian/grad scheme parse -> DeviceSimpleControls flags. Used by BOTH the steady
// (gpuSimpleFoam) and transient (gpuPimpleFoam) drivers so the scheme detection lives in ONE place. Reads
// system/fvSchemes ($-expanded): div(phi,U) bounded/linearUpwind[V]/LUST + div(phi,{k,epsilon,omega,nuTilda})
// limitedLinear/linearUpwind, laplacian/snGrad corrected/limited (non-orth), grad(U) cellLimited. Extracted
// verbatim from gpuSimpleFoam; throws (OF-style) on a missing/unsupported div(phi,U) scheme.
#include "solver_controls.cuh"
#include "foam_dict.cuh"    // readFileExpanded
#include "brae_notice.cuh"
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <map>
#include <regex>
#include <sstream>
#include <utility>
#include <vector>
#include <stdexcept>
#include <set>
#include <string>

namespace brae {

// system/fvSchemes, $-expanded, with OpenFOAM's `fusedGauss` family rewritten to `Gauss`.
//
// fusedGauss is NOT a different discretisation. src/fused/finiteVolume/ holds fusedGaussConvectionScheme,
// fusedGaussDivScheme, fusedGaussGrad and fusedGaussLaplacianScheme, and each is the plain Gauss scheme
// with the field-expression temporaries replaced by fused loops -- OpenFOAM even leaves the original
// lines in as comments right above the fused calls:
//     //fvm.lower() = -weights.primitiveField()*faceFlux.primitiveField();
//     multiplySubtract(fvm.lower(), weights.primitiveField(), faceFlux.primitiveField());
// fvmDiv, fvcDiv, calcGrad and fvmLaplacian all compute the same numbers as their Gauss counterparts;
// fusedGaussLaplacianScheme::fvmLaplacian is line-for-line identical to gaussLaplacianScheme's.
// pitzDaily_fused is stock pitzDaily with `libs (fusedFiniteVolume)` and the schemes renamed.
//
// So this is a rename, not an approximation -- but it is ANNOUNCED rather than silently aliased, because
// "brae ran a scheme the case did not name" is exactly the class of substitution this codebase refuses.
// Only the leading scheme word is rewritten; whatever interpolation follows is parsed as it always was,
// so `fusedGauss <something brae cannot do>` is still refused by name.
inline std::string readFvSchemesText(const std::string& caseDir)
{
    std::string text = readFvSchemesMerged(caseDir + "/system/fvSchemes");
    if (text.find("fusedGauss") == std::string::npos) return text;

    static bool announced = false;
    if (!announced)
    {
        announced = true;
        noticeEquivalent("system/fvSchemes",
                   "the case names OpenFOAM's `fusedGauss` schemes; brae runs `Gauss`. fusedGauss is the "
                   "same discretisation written without field temporaries (src/fused/finiteVolume), so "
                   "the matrices are identical -- it is a performance variant, not a numerical one.");
    }
    std::string out;
    out.reserve(text.size());
    for (std::size_t i = 0; i < text.size(); )
    {
        // Only a WHOLE token: a key like `div(fusedGaussThing)` must not be rewritten underneath us.
        const bool boundaryBefore = (i == 0) || !(std::isalnum(static_cast<unsigned char>(text[i-1]))
                                                 || text[i-1] == '_');
        if (boundaryBefore && text.compare(i, 10, "fusedGauss") == 0)
        {
            const std::size_t j = i + 10;
            const bool boundaryAfter = (j >= text.size())
                                    || !(std::isalnum(static_cast<unsigned char>(text[j])) || text[j] == '_');
            if (boundaryAfter)
            {
                out += "Gauss";
                i = j;
                continue;
            }
        }
        out += text[i++];
    }
    return out;
}

// Fill ctl's convection/laplacian/grad scheme flags from caseDir/system/fvSchemes.
// Every div(...) statement brae actually CONSUMED, recorded at the point of consumption rather than
// from a hand-written list. That distinction is the whole point: a maintained list drifts, and a stale
// entry marks an ignored input as read -- a false NEGATIVE in the audit, which is worse than no audit.
// checkDiv is a one-to-one choke point (six div branches, six calls), so this cannot miss one.
inline std::set<std::string>& divSchemesConsumed()
{
    static std::set<std::string> s;
    return s;
}

// The `div(...)` token of a statement, paren-balanced so div((nuEff*dev2(T(grad(U))))) survives intact.
inline std::string divKeyOf(const std::string& ln)
{
    const std::size_t b = ln.find("div(");
    if (b == std::string::npos) return std::string();
    int depth = 0;
    for (std::size_t i = b + 3; i < ln.size(); ++i)
    {
        if (ln[i] == '(') ++depth;
        else if (ln[i] == ')') { if (--depth == 0) return ln.substr(b, i - b + 1); }
    }
    return std::string();
}

// The div scheme for ONE arbitrary field, resolved the way OF's scalarTransport does:
//
//     word divScheme("div(phi," + schemesField_ + ")");        scalarTransport.C:249
//
// so a tracer is discretised by the case's OWN entry, not by whatever the solver happens to use for U.
// Hardcoding it instead produced a measured 5.59 on a passive tracer bounded by 1.0 in pitzDaily's shear
// layer -- an unbounded central scheme where the case never asked for one.
//
// ABSENCE IS AN ERROR when divSchemes `default` is `none`, which is what OF does: a case with
// `default none` and no div(phi,tracer0) entry does not run at all. brae ran it and produced a
// plausible wrong answer, which is worse than refusing.
struct FieldDivScheme
{
    bool   bounded        = false;
    bool   limited        = false;   // limitedLinear
    bool   linearUpwind   = false;
    // The three schemes this parser used to fold into the flags above by SUBSTRING match, so that
    // `linearUpwindV` and `limitedLinearV` ran as their unlimited-direction cousins and `LUST` ran as
    // UPWIND, all in silence (queue item 16i). Each is its own flag now, matched on the exact token.
    bool   limitedLinearV = false;
    bool   linearUpwindV  = false;
    bool   lust           = false;
    // TWO currencies for the same `limitedLinear <k>` coefficient, because the two consumers transform
    // it in different places: the device kernels take twoByk pre-computed (solvePassiveScalar,
    // deviceSolveScalarTransport), while the host weights functions take the RAW k and compute
    // 2/max(k,SMALL) themselves (limitedSchemes_cpp.cu:53). Handing twoByk where raw is expected runs
    // limitedLinear 2 under the case's limitedLinear 1 -- the limiter becomes clamp01(1*r) instead of
    // clamp01(2*r) -- which three rho harnesses did until the turbulence-scheme port made it visible.
    scalar coeff        = 1.0;     // the raw k of `limitedLinear k` -- host weights functions
    scalar twoByk       = 0;       // 2/max(k,SMALL)                 -- device kernels
    // `linearUpwind <name>`: the gradient scheme NAME the scheme reads (linearUpwind.H's constructor,
    // gradSchemeName_(schemeData)) -- `limited`, `grad(k)`, whatever the entry says. OpenFOAM builds the
    // correction's gradient from mesh.gradScheme(<name>) (linearUpwind.C:61-68), i.e. the gradSchemes
    // entry of THAT name, else `default`. It is not grad(<field>), and it is not the gradient the
    // corrected laplacian's non-orthogonal part takes (correctedSnGrad.C:52-55 asks for grad(<field>)).
    // squareBendLiq writes `linearUpwind limited` with `limited cellLimited Gauss linear 1` beside a
    // plain `default Gauss linear`, so the two resolve to different gradients on the same field.
    std::string luGradName;
    // laplacian(D<field>,<field>) -- OF scalarTransport.C:250, where Dname = "D" + field name.
    // `corrected`/`limited` -> non-orthogonal correction on; `orthogonal`/`uncorrected` -> off.
    // Unlike divSchemes, laplacianSchemes almost always carries a usable `default`, which OF resolves
    // normally, so absence falls back to it rather than refusing.
    bool   nonOrth      = true;
    // ...and that entry's `limited <psi>` (limitedSnGrad.C:48-58), 1 for `corrected`. No consumer of this struct carries
    // the cap: requireUncappedLaplacian refuses it where a tracer is set up.
    scalar nonOrthLimit = 1.0;
};

// Extract the brace-delimited body of a top-level fvSchemes block ("divSchemes", "laplacianSchemes").
// Needed because searching the whole file for `default` finds ddtSchemes' entry first -- every
// fvSchemes has several -- and that misreports why a lookup failed. The block's keyword at the file's top level
// (topLevelBlocks): a sub-dictionary named like it, or a longer keyword holding its name, is another entry.
inline std::string fvSchemesBlock(const std::string& all, const std::string& name)
{
    const std::vector<std::string> b = topLevelBlocks(all, name);
    return b.empty() ? std::string() : b.front();
}

// `vectorField`: the V forms exist only for vectors in OpenFOAM (limitedLinearV/linearUpwindV are
// instantiated for vector fields alone), and brae's scalar transports have not ported LUST -- so on a
// scalar equation those three names are refused, by name, rather than run as something else.
// Whole-word match, so "uncorrected" does not match "corrected" and "linearUpwind" does not match
// "linear". Hoisted out of parseFvSchemesControls, where it was a local lambda, so the limiter-gradient
// resolver below uses the SAME predicate rather than a second copy that could drift from it.
inline std::set<std::string> schemeCaseFields(const std::string& caseDir);
inline std::string schemeTermDictionary(const std::vector<std::pair<std::string, std::string>>& stmts,
                                        const std::set<std::string>& fields, std::string& on);
inline std::runtime_error schemeTermDictionaryRefusal(const std::string& block, const std::string& key,
                                                      const std::string& on);

// The ddtSchemes entries a ddt term could take that are not the default's, as `keyword scheme` pairs. OpenFOAM resolves a
// term's scheme by the term's own name before `default` (schemesLookupDetail.C:76-89): fvm::ddt(U) and fvc::ddtCorr(U, phi)
// ask for `ddt(U)`, a closure's fvm::ddt(k) for `ddt(k)` (fvmDdt.C:83, fvcDdt.C:180), and a quoted keyword is a regex any of
// them may match. A keyword of neither kind names no ddt term: `U` is what an advective patch looks up
// (advectiveFvPatchField.C:180-183), read where it is used. Whitespace is normalised, so two spellings of one scheme agree.
inline std::vector<std::string> namedDdtEntriesOffDefault(const std::string& caseDir)
{
    std::vector<std::pair<std::string, std::string>> st;
    std::string def;
    for (const auto& e : topLevelStatements(fvSchemesBlock(readFvSchemesText(caseDir), "ddtSchemes")))
    {
        if (e.first == "default")
        {
            def = e.second;
        }
        else
        {
            st.push_back(e);
        }
    }
    std::vector<std::string> off;
    if (statementIsDictionary(def))
    {
        throw schemeDictionaryRefusal("ddtSchemes", "default");
    }
    for (const auto& e : st)
    {
        const bool quoted = e.first.size() > 1 && e.first.front() == '"' && e.first.back() == '"';
        const bool term = e.first.rfind("ddt(", 0) == 0;
        if ((quoted || term) && statementIsDictionary(e.second))
        {
            // a sub-dictionary no ddt term of the case names is never looked up
            std::string on;
            if (!schemeTermDictionary({e}, schemeCaseFields(caseDir), on).empty())
            {
                throw schemeTermDictionaryRefusal("ddtSchemes", e.first, on);
            }
            continue;
        }
        if ((quoted || term) && e.second != def)
        {
            off.push_back(e.first + " " + e.second);
        }
    }
    return off;
}

// A block body's statements as (keyword, value) pairs, the value's tokens joined by single spaces, in the order written,
// a sub-dictionary's value opening with `{` (topLevelStatements). A quoted keyword keeps its quotes (fvSchemeEntryNamed
// reads them).
inline std::vector<std::pair<std::string, std::string>> fvSchemesStatementsOf(
    const std::string& body)
{
    return topLevelStatements(body);
}

// The statements of one fvSchemes block (the first of that name)
inline std::vector<std::pair<std::string, std::string>> fvSchemesStatements(
    const std::string& caseDir,
    const char* block)
{
    return fvSchemesStatementsOf(fvSchemesBlock(readFvSchemesText(caseDir), block));
}

// One fvSchemes entry as OpenFOAM finds it for a name: the keyword as written (quotes kept) and its value.
struct FvSchemeEntry
{
    bool found = false;
    bool viaDefault = false;
    std::string keyword;
    std::string value;
};

inline bool fvSchemeKeyQuoted(
    const std::string& kw)
{
    return kw.size() > 1 && kw.front() == '"' && kw.back() == '"';
}

// CONTROL BRAE_CONTROL_SCHEME_KEYS_AS_WRITTEN=1: a keyword matches a name only as written, quotes included, and no
// keyword is a pattern
inline bool schemeKeysAsWritten()
{
    static const bool on = [] {
        const bool c = std::getenv("BRAE_CONTROL_SCHEME_KEYS_AS_WRITTEN") != nullptr;
        if (c)
        {
            std::printf("CONTROL BRAE_CONTROL_SCHEME_KEYS_AS_WRITTEN INJECTED: fvSchemes keywords match as written, "
                        "quotes included, and none is a pattern\n");
            std::fflush(stdout);
        }
        return c;
    }();
    return on;
}

// CONTROL BRAE_CONTROL_SCHEME_DIV_DEFAULT_UNTAKEN=1: a convection term with no entry of its own does not take the
// divSchemes `default`
inline bool schemeDivDefaultUntaken()
{
    static const bool on = [] {
        const bool c = std::getenv("BRAE_CONTROL_SCHEME_DIV_DEFAULT_UNTAKEN") != nullptr;
        if (c)
        {
            std::printf("CONTROL BRAE_CONTROL_SCHEME_DIV_DEFAULT_UNTAKEN INJECTED: a convection term without its own "
                        "entry does not take the divSchemes default\n");
            std::fflush(stdout);
        }
        return c;
    }();
    return on;
}

// dictionary::csearch for `name`, no default: the keyword's text, quoted or not, the first, readFileExpanded having
// resolved repeats (dictionarySearch.C:272-278); then, unless `patterns` is false, the last matching pattern (:280-300)
inline FvSchemeEntry fvSchemeEntryNamed(
    const std::vector<std::pair<std::string, std::string>>& stmts,
    const std::string& name,
    bool patterns = true,
    const std::string& block = std::string())
{
    FvSchemeEntry e;
    const bool asWritten = schemeKeysAsWritten();
    for (const auto& s : stmts)
    {
        const bool quoted = fvSchemeKeyQuoted(s.first) && !asWritten;
        if ((quoted ? s.first.substr(1, s.first.size() - 2) : s.first) == name)
        {
            e.found = true;
            e.keyword = s.first;
            e.value = s.second;
            break;
        }
    }
    if (e.found && statementIsDictionary(e.value))
    {
        throw schemeDictionaryRefusal(block, e.keyword);
    }
    if (e.found || asWritten || !patterns)
    {
        return e;
    }
    for (const auto& s : stmts)
    {
        if (!fvSchemeKeyQuoted(s.first))
        {
            continue;
        }
        bool matches = false;
        try
        {
            matches = compileFoamRegex(s.first.substr(1, s.first.size() - 2)).match(name);
        }
        catch (...)
        {
        }
        if (matches)
        {
            e.found = true;
            e.keyword = s.first;
            e.value = s.second;
        }
    }
    if (e.found && statementIsDictionary(e.value))
    {
        throw schemeDictionaryRefusal(block, e.keyword);
    }
    return e;
}

// schemesLookup::lookupDetail::lookup (schemesLookupDetail.C:76-89): the entry for `name`, else the block's `default`
// unless that is `none`. Not found: OpenFOAM's lookup is fatal.
inline FvSchemeEntry fvSchemeLookup(
    const std::vector<std::pair<std::string, std::string>>& stmts,
    const std::string& name)
{
    FvSchemeEntry e = fvSchemeEntryNamed(stmts, name);
    if (e.found)
    {
        return e;
    }
    FvSchemeEntry d = fvSchemeEntryNamed(stmts, "default");
    if (!d.found || d.value == "none" || d.value.rfind("none ", 0) == 0)
    {
        return FvSchemeEntry();
    }
    d.viaDefault = true;
    return d;
}

// mesh.gradScheme(name): the value of the gradSchemes entry schemesLookupDetail.C:76-89 resolves `name` to, through
// fvSchemeEntryNamed, else `default` (`none` included, which the callers refuse). Empty when neither is written.
inline std::string resolveGradSchemeEntry(
    const std::vector<std::pair<std::string, std::string>>& grads,
    const std::string& name)
{
    const FvSchemeEntry e = fvSchemeEntryNamed(grads, name);
    if (e.found)
    {
        return e.value;
    }
    return fvSchemeEntryNamed(grads, "default").value;
}

// A gradSchemes value whose base scheme is leastSquares: the token itself, bare or under a limiter (`cellLimited
// leastSquares 1`). EXACT token: pointCellsLeastSquares and LeastSquares are other schemes.
inline bool gradEntryIsLeastSquares(
    const std::string& v)
{
    std::istringstream in(v);
    for (std::string x; in >> x; )
    {
        if (x == "leastSquares")
        {
            return true;
        }
    }
    return false;
}

// Every block of that name, their bodies one after the other: the one block once readFileExpanded has merged repeated
// blocks (entryIO.C:345-372), more only where a control left the file as written. fvSchemesBlock returns the first alone.
inline std::string fvSchemesBlocksMerged(
    const std::string& all,
    const std::string& name)
{
    std::string merged;
    for (const std::string& b : topLevelBlocks(all, name))
    {
        merged += b.substr(1);
        merged += ";\n";
    }
    return merged;
}

// CONTROL BRAE_CONTROL_SCHEME_DEFAULT_DICT_SIMPLE_ONLY=1: a block's `default` sub-dictionary refused by the simpleFoam
// family's reader alone, fluxRequired's unchecked, as before
inline bool schemeDefaultDictSimpleOnly()
{
    return schemeControlOn("BRAE_CONTROL_SCHEME_DEFAULT_DICT_SIMPLE_ONLY",
                           "a block's default sub-dictionary is checked by the simpleFoam family alone, fluxRequired's not");
}

// a `default` sub-dictionary, which OpenFOAM looks up and stops on as it reads fvSchemes (schemesLookupDetail.C:100-122,
// schemesLookup.C:74-96); `simpleFamily`: parseFvSchemesControls' call, else another solver's reader
inline void refuseSchemeDefaultDictionaries(const std::string& all, bool simpleFamily = false)
{
    const bool before = schemeDefaultDictSimpleOnly();
    if (before && !simpleFamily)
    {
        return;
    }
    static const char* const populated[] = {"ddtSchemes", "d2dt2Schemes", "interpolationSchemes", "divSchemes",
                                            "gradSchemes", "lnGradSchemes", "snGradSchemes", "laplacianSchemes",
                                            "fluxRequired"};
    for (const char* b : populated)
    {
        if (before && std::string(b) == "fluxRequired")
        {
            continue;
        }
        fvSchemeEntryNamed(fvSchemesStatementsOf(fvSchemesBlocksMerged(all, b)), "default", true, b);
    }
}

// the simpleFoam family's check of the blocks' `default` entries, as fvSchemes is read
inline void refuseSchemeSubDictionaries(const std::string& all)
{
    refuseSchemeDefaultDictionaries(all, true);
}

// the names a scheme keyword applies its operator to, its words no `(` follows: `laplacian(DT,T)` gives DT and T
inline std::vector<std::string> schemeKeyOperands(const std::string& key)
{
    std::vector<std::string> out;
    for (std::size_t i = 0; i < key.size(); )
    {
        if (!std::isalpha(static_cast<unsigned char>(key[i])) && key[i] != '_')
        {
            ++i;
            continue;
        }
        std::size_t j = i + 1;
        while (j < key.size() && (std::isalnum(static_cast<unsigned char>(key[j])) || key[j] == '_' || key[j] == '.'
                                  || key[j] == ':'))
        {
            ++j;
        }
        if (j >= key.size() || key[j] != '(')
        {
            out.push_back(key.substr(i, j - i));
        }
        i = j;
    }
    return out;
}

// the fields a term of the case may operate on: the field files of 0/ and the drivers' own fields and intermediates
inline std::set<std::string> schemeCaseFields(const std::string& caseDir)
{
    std::set<std::string> f = {"U", "p", "p_rgh", "k", "omega", "epsilon", "nuTilda", "nut", "nuEff", "mut", "muEff",
                               "alphat", "alphaEff", "rho", "psi", "he", "h", "e", "K", "Ekp", "HbyA", "sigma", "DkEff",
                               "DomegaEff", "DepsilonEff", "DnuTildaEff"};
    // CONTROL BRAE_CONTROL_SCHEME_FIELDS_INTERPOLATED_UNNAMED=1: these interpolated names left out: U's old times
    // (ddtScheme.C:322-332, backwardDdtScheme.C:767), thermo:psi (rhoThermo.C:65), DEShybrid's factor (DEShybrid.H:297)
    if (!schemeControlOn("BRAE_CONTROL_SCHEME_FIELDS_INTERPOLATED_UNNAMED",
                         "U_0, U_0_0, thermo:psi and DEShybrid:Factor are no field of the case"))
    {
        f.insert({"U_0", "U_0_0", "thermo:psi", "DEShybrid:Factor"});
    }
    for (const char* d : {"/0", "/0.orig"})
    {
        std::error_code ec;
        for (std::filesystem::directory_iterator it(caseDir + d, ec), end; !ec && it != end; it.increment(ec))
        {
            std::string n = it->path().filename().string();
            for (const char* ext : {".gz", ".orig"})
            {
                const std::size_t l = std::strlen(ext);
                if (n.size() > l && n.compare(n.size() - l, l, ext) == 0)
                {
                    n.resize(n.size() - l);
                }
            }
            f.insert(n);
        }
    }
    return f;
}

// CONTROL BRAE_CONTROL_SCHEME_SUBDICT_ALL_REFUSED=1: every sub-dictionary in divSchemes, gradSchemes, laplacianSchemes,
// snGradSchemes and interpolationSchemes refused, as before
inline bool schemeSubDictAllRefused()
{
    return schemeControlOn("BRAE_CONTROL_SCHEME_SUBDICT_ALL_REFUSED",
                           "every sub-dictionary in the blocks parseFvSchemesControls reads is refused");
}

// a sub-dictionary in `block` that a term of this case may look up: a pattern, or a keyword naming one of `fields`;
// empty when none. OpenFOAM looks each term's name up (schemesLookupDetail.C:76-89) and ignores an entry none names
inline std::string schemeTermDictionary(const std::vector<std::pair<std::string, std::string>>& stmts,
                                        const std::set<std::string>& fields, std::string& on)
{
    for (const auto& e : stmts)
    {
        if (!statementIsDictionary(e.second))
        {
            continue;
        }
        on.clear();
        if (fvSchemeKeyQuoted(e.first) || schemeSubDictAllRefused())
        {
            return e.first;
        }
        for (const std::string& o : schemeKeyOperands(e.first))
        {
            if (fields.count(o))
            {
                on = o;
                return e.first;
            }
        }
    }
    return std::string();
}

inline std::runtime_error schemeTermDictionaryRefusal(const std::string& block, const std::string& key,
                                                      const std::string& on)
{
    const std::string what = !on.empty() ? " named for a term on " + on + ", a field of this case"
                           : fvSchemeKeyQuoted(key) ? std::string(" under a pattern, which a term of this case may match")
                                                    : std::string();
    return std::runtime_error("brae: fvSchemes " + block + " `" + key + " { ... }` is a sub-dictionary" + what
                              + ". Where a term looks its scheme up by that name, OpenFOAM stops: Attempt to return "
                                "stream of primitives from a dictionary entry: " + key + " (dictionaryEntry.C:70-79); "
                                "brae does not hold every name this case's terms look up. A sub-dictionary no term "
                                "names is ignored, as OpenFOAM ignores it (schemesLookupDetail.C:76-89). Refused.");
}

// the sub-dictionaries of the blocks parseFvSchemesControls reads that a term of the case may look up, refused
inline void refuseSchemeTermDictionaries(const std::string& caseDir, const std::string& all)
{
    const std::set<std::string> fields = schemeCaseFields(caseDir);
    for (const char* b : {"divSchemes", "gradSchemes", "laplacianSchemes", "snGradSchemes", "interpolationSchemes"})
    {
        std::string on;
        const std::string key = schemeTermDictionary(fvSchemesStatementsOf(fvSchemesBlocksMerged(all, b)), fields, on);
        if (!key.empty())
        {
            throw schemeTermDictionaryRefusal(b, key, on);
        }
    }
}

// One fvSchemes entry by its STATEMENT: `<keyword> <tokens>;` inside the named block (every block of that name, merged),
// as fvSchemeEntryNamed finds it for `key` (literal, then patterns), else `default`, whitespace normalised. Empty: neither.
inline std::string fvSchemesStatement(const std::string& caseDir, const char* block, const std::string& key)
{
    const auto stmts = fvSchemesStatementsOf(fvSchemesBlocksMerged(readFvSchemesText(caseDir), block));
    // CONTROL BRAE_CONTROL_SCHEME_STATEMENT_LITERAL=1: no keyword taken as a pattern here
    const bool literal = schemeControlOn("BRAE_CONTROL_SCHEME_STATEMENT_LITERAL",
                                         "fvSchemesStatement matches keywords as written, none as a pattern");
    const FvSchemeEntry e = fvSchemeEntryNamed(stmts, key, !literal);
    return e.found ? e.value : fvSchemeEntryNamed(stmts, "default", false).value;
}

// The statements of every block of that name, as OpenFOAM merges repeated blocks (fvSchemesBlocksMerged)
inline std::vector<std::pair<std::string, std::string>> fvSchemesStatementsMerged(
    const std::string& caseDir,
    const char* block)
{
    // CONTROL BRAE_CONTROL_SCHEME_FIRST_BLOCK_ONLY=1: the first block of that name alone
    if (schemeControlOn("BRAE_CONTROL_SCHEME_FIRST_BLOCK_ONLY",
                        "repeated fvSchemes blocks are not merged; a reader takes the first block of a name alone"))
        return fvSchemesStatements(caseDir, block);
    return fvSchemesStatementsOf(fvSchemesBlocksMerged(readFvSchemesText(caseDir), block));
}

// What every match of a quoted keyword's pattern starts with: its text to the first operator, an escape read as the
// character it escapes, a quantified last character dropped. Empty under a flag or an alternation outside a group.
inline std::string foamRegexLiteralStart(const std::string& re)
{
    if (re.rfind("(?", 0) == 0) return {};
    int depth = 0;
    bool inClass = false;
    for (std::size_t i = 0; i < re.size(); ++i)
    {
        const char c = re[i];
        if (c == '\\') { ++i; continue; }
        if (inClass) { inClass = c != ']'; continue; }
        if (c == '[') inClass = true;
        else if (c == '(') ++depth;
        else if (c == ')') --depth;
        else if (c == '|' && depth <= 0) return {};
    }
    std::string lit;
    for (std::size_t i = 0; i < re.size(); ++i)
    {
        const char c = re[i];
        if (c == '\\')
        {
            if (i + 1 >= re.size() || std::isalnum(static_cast<unsigned char>(re[i + 1]))) break;
            lit += re[++i];
            continue;
        }
        if (std::strchr("()[]{}.*+?|^$", c))
        {
            if (std::strchr("*+?{", c) && !lit.empty()) lit.pop_back();
            break;
        }
        lit += c;
    }
    return lit;
}

// Whether a pattern may match a name that starts with `prefix`: no, when its literal start departs from it
inline bool foamRegexMayStartWith(const std::string& re, const std::string& prefix)
{
    const std::string lit = foamRegexLiteralStart(re);
    const std::size_t n = std::min(lit.size(), prefix.size());
    return lit.compare(0, n, prefix, 0, n) == 0;
}

// Foam::name(scalar), the stream's six significant digits (Scalar.C:58-64): how a coefficient reads in a field's name
inline std::string foamScalarName(double v)
{
    std::ostringstream o;
    o << v;
    return o.str();
}

inline bool schemeHasWord(const std::string& s, const std::string& w)
{
    for (std::size_t p = s.find(w); p != std::string::npos; p = s.find(w, p + 1))
    {
        const bool lb = (p == 0 || !std::isalpha((unsigned char)s[p - 1]));
        const bool rb = (p + w.size() >= s.size() || !std::isalpha((unsigned char)s[p + w.size()]));
        if (lb && rb) return true;
    }
    return false;
}


// THE LIMITER'S OWN GRADIENT, which is a different lookup from linearUpwind's named gradient.
//
// OpenFOAM's LimitedScheme::calcLimiter builds the limiter from `fvc::grad(lPhi)` (LimitedScheme.C:
// 56-59), and fvc::grad resolves `mesh.gradScheme("grad(" + vf.name() + ')')` (fvcGrad.C:143-149),
// falling back to the gradSchemes `default`. For a SCALAR limitedLinear, LimitFunc is the identity
// (LimitFuncs.C:32-50) so lPhi IS the field and the key is `grad(e)` / `grad(Ekp)`.
//
// That is NOT ctl.gradHeLimitK, which holds the gradient linearUpwind NAMES in its own div entry. The
// two coincide only because no fixture in the tree names both, and reusing one for the other would be
// a silent substitution the moment one does.
struct FieldGradScheme
{
    bool        gaussLinear  = false;  // `Gauss linear`
    bool        leastSquares = false;  // `leastSquares` -- fvc::leastSquaresGrad / deviceLeastSquaresGrad
    scalar      cellLimitK   = 0.0;    // `cellLimited <scheme> k`; 0 => unlimited
    // A limiter OTHER than cellLimited -- cellMDLimited, faceLimited, faceMDLimited -- which brae does
    // not apply. Recorded rather than folded into cellLimitK = 0 (unlimited), which is what the
    // classification below would otherwise silently make of it: none of them is the word `cellLimited`.
    // Consumers that can refuse on it do; see parseNamedGradScheme.
    std::string unsupportedLimiter;
    std::string raw;                   // the statement as written, for the refusal message
};

// The half of a gradSchemes lookup that reads the SCHEME once its statement is in fg.raw: which base
// gradient, which limiter and its coefficient. Shared by the two lookups below so they cannot classify
// the same text two ways.
inline void classifyGradScheme(FieldGradScheme& fg)
{
    // EXACT TOKEN after `Gauss`, not a substring search: `pointCellsLeastSquares` contains neither, but
    // a substring test for "linear" would also accept `linearUpwind`, and one for "Gauss" would accept
    // a `Gauss <something else>` brae does not compute.
    const std::size_t gp = fg.raw.find("Gauss");
    if (gp != std::string::npos && schemeHasWord(fg.raw, "Gauss"))
    {
        const char* c = fg.raw.c_str() + gp + 5;
        while (*c == ' ' || *c == '\t') ++c;
        const char* b = c;
        while (*c && *c != ' ' && *c != '\t' && *c != ';') ++c;
        fg.gaussLinear = (std::string(b, c) == "linear");
    }
    // EXACT token again: `pointCellsLeastSquares` is a DIFFERENT scheme and must not match here.
    if (schemeHasWord(fg.raw, "leastSquares")) fg.leastSquares = true;
    if (schemeHasWord(fg.raw, "cellLimited"))
    {
        scalar kc = 1.0;
        const char* c = fg.raw.c_str() + fg.raw.find("cellLimited") + 11;
        while (*c && !(std::isdigit((unsigned char)*c) || *c == '.')) ++c;
        if (std::sscanf(c, "%lf", &kc) != 1) kc = 1.0;
        fg.cellLimitK = kc;
    }
    for (const char* lw : {"cellMDLimited", "faceLimited", "faceMDLimited"})
        if (schemeHasWord(fg.raw, lw)) fg.unsupportedLimiter = lw;
}

inline FieldGradScheme parseFieldGradScheme(const std::string& caseDir, const std::string& field)
{
    const auto stmts = fvSchemesStatements(caseDir, "gradSchemes");
    const std::string key = "grad(" + field + ")";
    FieldGradScheme fg;
    FvSchemeEntry e = fvSchemeEntryNamed(stmts, key);
    if (!e.found)
    {
        e = fvSchemeEntryNamed(stmts, "default");
        e.value = "default " + e.value;
    }
    if (!e.found)
        throw std::runtime_error(
            "brae: fvSchemes gradSchemes has neither `" + key + "` nor a `default`, so the limiter "
            "gradient for " + field + " has no scheme. OpenFOAM's lookup is named-then-default and the "
            "absent case is an error there too; inventing one would be a substituted discretisation.");
    // the value alone, prefixed `default ` when it came from there
    fg.raw = e.value;
    classifyGradScheme(fg);
    return fg;
}

// ddtSchemes `default`. rhoSimpleFoam's own equations carry no fvm::ddt, but the turbulence closures
// do -- kEpsilon.C:254/275 and kOmegaSSTBase.C:572/602 write `fvm::ddt(alpha, rho, k_)` because the model
// is shared with the transient solvers -- and the scheme decides whether that term is zero
// (steadyStateDdtScheme::fvmDdt returns an empty matrix) or rho*V/deltaT on the diagonal with
// rho.oldTime()*psi.oldTime()*V/deltaT in the source (EulerDdtScheme::fvmDdt). Five of the six
// rhoSimpleFoam tutorials ship steadyState; gasMixing/injectorPipe ships Euler with deltaT 1, and the
// closure ran without the term: measured on it restarted from OpenFOAM's iteration 5, the epsilon
// diagonal 5.66e-04 and the k source 6.14e-03 off OpenFOAM's own assembly with every input exact --
// and OpenFOAM minus brae equal to rho*V/deltaT to 4.8e-09. Any other scheme is refused by name.
struct DdtSchemeEntry   // the fvSchemes entry; the shared enum DdtScheme (device_ddt.cuh) is the transient solvers'
{
    std::string raw;
    bool steadyState = false;
    bool euler       = false;
};

inline DdtSchemeEntry parseDdtScheme(const std::string& caseDir)
{
    const std::string all = readFvSchemesText(caseDir);
    const std::string blk = fvSchemesBlock(all, "ddtSchemes");
    DdtSchemeEntry d;
    if (blk.empty())
        throw std::runtime_error(
            "brae: fvSchemes has no ddtSchemes block. OpenFOAM's turbulence closures take fvm::ddt "
            "through it (kEpsilon.C:254, kOmegaSSTBase.C:572) and fatal without one; brae will not "
            "assume steadyState.");
    // A NAMED ddt entry (ddt(rho,k) ...) is looked up before `default` (schemesLookup); none is ported.
    if (blk.find("ddt(") != std::string::npos)
        throw std::runtime_error(
            "brae: fvSchemes ddtSchemes carries a named `ddt(...)` entry, which OpenFOAM resolves ahead "
            "of `default` and brae does not read. Refusing rather than running the closure on `default`.");
    const std::size_t q = blk.find("default");
    if (q == std::string::npos)
        throw std::runtime_error("brae: fvSchemes ddtSchemes has no `default` entry.");
    const std::size_t e = blk.find(';', q);
    d.raw = blk.substr(q + 7, e == std::string::npos ? std::string::npos : e - q - 7);
    while (!d.raw.empty() && (d.raw.front() == ' ' || d.raw.front() == '\t')) d.raw.erase(d.raw.begin());
    d.steadyState = d.raw.find("steadyState") != std::string::npos;
    d.euler       = !d.steadyState && d.raw.find("Euler") != std::string::npos
                 && d.raw.find("localEuler") == std::string::npos
                 && d.raw.find("bounded") == std::string::npos;
    if (!d.steadyState && !d.euler)
        throw std::runtime_error(
            "brae: fvSchemes ddtSchemes default is `" + d.raw + "`. The turbulence closures take "
            "fvm::ddt through it (kEpsilon.C:254, kOmegaSSTBase.C:572); brae carries steadyState (no "
            "term) and Euler (rho*V/deltaT, EulerDdtScheme.C) and nothing else -- backward and "
            "CrankNicolson have coefficients (device_ddt.cuh DdtCoeffs) that this closure port does not "
            "yet take. Refusing rather than "
            "running the closure under another scheme's name.");
    return d;
}

// fvSchemes::ddtScheme(name) -- the entry a call site's ddt NAME resolves to, as schemesLookupDetail.C
// resolves it: the entry named for that call site when the dictionary has one (a literal key, else the last
// regex key that matches -- FoamDict::find is dictionary::found's REGEX search), else `default` -- unless
// there is no `default` or it is `default none`, and then the lookup of the name itself is fatal
// (:79-89, :110-122). The names are the CALL SITE's, built from its operands: fvm::ddt(rho, U) asks for
// `ddt(rho,U)` and fvc::ddtCorr(U, phi, Uf) for `ddt(U)` (fvmDdt.C:83, fvcDdt.C:180). Returns the entry's
// tokens joined by single spaces, so two spellings of one scheme compare equal.
inline std::string ddtSchemeFor(const std::string& caseDir, const std::string& name)
{
    const FoamDict fvs = readDict(caseDir + "/system/fvSchemes");
    const FoamDict* d = fvs.subDict("ddtSchemes");
    if (!d)
        throw std::runtime_error("brae: system/fvSchemes has no ddtSchemes dictionary, and the case asks for `"
                                 + name + "`.");
    auto join = [](const std::vector<std::string>& v)
    {
        std::string out;
        for (const std::string& t : v) out += (out.empty() ? "" : " ") + t;
        return out;
    };
    // The LITERAL key is found in the text, not through FoamDict: FoamDict's tokenizer splits an unquoted
    // `ddt(rho,U)` into a key `ddt` and value tokens `( rho,U )`, so find() never sees it (measured: a case
    // with `default Euler; ddt(rho,U) CrankNicolson 0.5;` resolved to Euler). OpenFOAM reads the key as one
    // word. A quoted key is a regex in OpenFOAM and parses whole in FoamDict, so find() still owns those.
    const std::string blk = fvSchemesBlock(readFvSchemesText(caseDir), "ddtSchemes");
    for (std::size_t q = blk.find(name); q != std::string::npos; q = blk.find(name, q + 1))
    {
        const bool startOk = (q == 0) || std::isspace((unsigned char)blk[q - 1]) || blk[q - 1] == '{'
                          || blk[q - 1] == ';';
        const std::size_t e = q + name.size();
        const bool endOk = (e < blk.size()) && std::isspace((unsigned char)blk[e]);
        if (!startOk || !endOk)
        {
            continue;
        }
        const std::size_t semi = blk.find(';', e);
        std::istringstream in(blk.substr(e, semi == std::string::npos ? std::string::npos : semi - e));
        std::vector<std::string> v;
        for (std::string t; in >> t; )
        {
            v.push_back(t);
        }
        if (!v.empty())
        {
            return join(v);
        }
    }
    if (const std::vector<std::string>* v = d->find(name))
    {
        if (!v->empty()) return join(*v);
    }
    const std::vector<std::string>* dv = d->find("default");
    if (!dv || dv->empty() || dv->front() == "none")
        throw std::runtime_error(
            "brae: fvSchemes ddtSchemes has no `" + name + "` and no default to fall back to (it is absent or "
            "`none`). OpenFOAM's lookup of that name then fails (schemesLookupDetail.C:79-89).");
    return join(*dv);
}

// mesh.gradScheme(<name>) for an ARBITRARY name -- the one a scheme READS rather than grad(<field>):
// linearUpwind's `limited`, say. schemesLookup::lookupDetail::lookup is named-then-default
// (schemesLookupDetail.C:76-89): the entry of that name if the gradSchemes dictionary has one, else
// `default`, else a FatalIOError when there is no default either. The name is found as fvSchemeEntryNamed finds it.
inline FieldGradScheme parseNamedGradScheme(const std::string& caseDir, const std::string& name)
{
    const auto stmts = fvSchemesStatements(caseDir, "gradSchemes");
    FvSchemeEntry e = fvSchemeEntryNamed(stmts, name);
    if (!e.found)
    {
        e = fvSchemeEntryNamed(stmts, "default");
    }
    if (!e.found)
        throw std::runtime_error(
            "brae: fvSchemes gradSchemes has neither `" + name + "` nor a `default`, and a scheme names "
            "that gradient. OpenFOAM's lookup is named-then-default and fatals when both are absent "
            "(schemesLookupDetail.C:76-89); inventing one would be a substituted discretisation.");
    FieldGradScheme fg;
    fg.raw = e.value;
    classifyGradScheme(fg);
    return fg;
}


// WHAT DeviceSimpleSolver FITS BY LEAST SQUARES. The device driver (gpuSimpleFoam, gpuPimpleFoam, rhoSimpleFoam's
// default path) computes a gradient of its step as leastSquares (leastSquaresGrad.C) where the case's entry resolves to
// it: grad(p), grad(U), the gradient div(phi,U)'s linearUpwind/LUST/DEShybrid names, and for the transported turbulence
// fields its closures carry, grad(<f>) and the gradient div(phi,<f>)'s linearUpwind names. Each is then limited where
// and as its Gauss gradient is, `cellLimited <k>` (cellLimitedGrad.C:86 computes the base scheme first). Everything
// else it takes is a Gauss gradient. parseFvSchemesControls sets the driver's flags through resolveGradSchemeEntry,
// the lookup refuseDeviceDriverLeastSquares makes, so what is refused here and what is computed cannot disagree.
struct DeviceDriverLeastSquares
{
    std::vector<std::string> fields;      // the transported turbulence fields whose closure fits them
    std::vector<std::string> computed;    // further gradient NAMES fitted (pimpleFoam's grad(pcorr))
    std::vector<std::string> gaussOnly;   // gradient names taken as Gauss only: refused even where fitted elsewhere
    std::vector<std::string> unlimited;   // fitted names taken where no limiter follows: a limited entry is refused
    bool coupled = false;                 // a cyclic, cyclicAMI or cyclicACMI interface: no fit here carries one
    // every gradient refused, for a path whose fit no gate holds: rhoSimpleFoam's default path, where the OF-mirror arms
    // (BRAE_RHOSIMPLEFOAM_MIRROR=1 or cuda) are the gated ones
    bool fitNone = false;
    // a model whose sites take the fit but which no least-squares gate runs: every gradient refused, named for it
    std::string ungatedModel;
    // the mesh moves: the fit's inverse dd tensor is built once per mesh (lsqInvDdFor), where OpenFOAM's
    // leastSquaresVectors::movePoints rebuilds it after every move -- every gradient refused
    bool movingMesh = false;
};

// A coupled interface's patch type: cyclic, cyclicAMI, cyclicACMI, cyclicPeriodicAMI, and every other cyclic kind.
inline bool coupledPatchType(
    const std::string& type)
{
    return type.rfind("cyclic", 0) == 0;
}

// The scope of DeviceSimpleSolver's step under `ctl`, its parsed schemes and turbulence model. `correctPhi`: the run solves
// pcorr, whose laplacian's non-orthogonal correction takes grad(pcorr) (CorrectPhi.C) -- pimpleFoam on a moving mesh.
inline DeviceDriverLeastSquares deviceDriverLeastSquares(
    const DeviceSimpleControls& ctl,
    bool correctPhi,
    bool coupled)
{
    DeviceDriverLeastSquares d;
    d.coupled = coupled;
    // grad(p) at every site (the momentum source, the SIMPLEC terms, the non-orthogonal passes, U's correction) and
    // grad(pcorr) take no limiter here
    d.unlimited.push_back("grad(p)");
    // grad(pcorr) only where the run solves pcorr: pimpleFoam's correctPhi after a mesh move. On a static mesh OpenFOAM's
    // pimpleFoam reads correctPhi and never calls it (pimpleFoam.C, `if (mesh.changing())`), and neither does this driver
    if (correctPhi)
    {
        d.computed.push_back("grad(pcorr)");
        d.unlimited.push_back("grad(pcorr)");
    }
    if (ctl.turbulent && !ctl.les)
    {
        if (ctl.sa)
        {
            d.fields = {"nuTilda"};
            // the Cb2 term's grad(nuTilda) and ZDES2020's take no limiter here (device_spalart.cu)
            d.unlimited.push_back("grad(nuTilda)");
        }
        else
        {
            d.fields = {"k", ctl.sst ? "omega" : "epsilon"};
        }
    }
    // grad(U) where no limiter follows it (the LES models' nut, the generalized-Newtonian strain rate), and kOmegaSSTLM's
    // transition terms, whose cellLimited least-squares grad(U) no gate has run
    if (ctl.les || ctl.lm || ctl.gnPowerLaw)
    {
        d.unlimited.push_back("grad(U)");
    }
    // kOmegaSSTLM's two transported fields: Gauss in their equations
    if (ctl.lm)
    {
        d.gaussOnly.push_back("grad(ReThetat)");
        d.gaussOnly.push_back("grad(gammaInt)");
    }
    // ZDES2020 shielding takes fvc::grad(mag(fvc::curl(U))) (SpalartAllmarasDDES.C:89), and curl(U) is a gradient of its
    // own name (fvcCurl.C:51-59). brae forms that curl from the grad(U) tensor and takes the outer gradient as Gauss, so a
    // fitted grad(U) would reach curl(U) whatever curl(U)'s entry says: all three are Gauss here
    if (ctl.sa && ctl.des && !ctl.iddes && ctl.saCoeffs.zdes)
    {
        d.gaussOnly.push_back("grad(U)");
        d.gaussOnly.push_back("curl(U)");
        d.gaussOnly.push_back("grad(mag(curl(U)))");
    }
    // The fit is gated with kEpsilon, kOmegaSST, SpalartAllmaras and SpalartAllmarasIDDES (tests/pimple_leastsquares_vs_
    // openfoam.sh, tests/pimple_surfacemountedcube_vs_openfoam.sh, tests/simple_turb_gradlimit_vs_openfoam.sh). These models
    // reach sites of their own that no gate has run under leastSquares: refused until one does
    if (ctl.les)
    {
        d.ungatedModel = "pure LES (Smagorinsky, WALE)";
    }
    else if (ctl.lm)
    {
        d.ungatedModel = "kOmegaSSTLM";
    }
    else if (ctl.maxwell)
    {
        d.ungatedModel = "the Maxwell laminar model";
    }
    else if (ctl.gnPowerLaw)
    {
        d.ungatedModel = "a generalized-Newtonian viscosity";
    }
    // vanAlbada on Maxwell's sigma builds its limiter from fvc::grad of limitFuncs::magSqr<symmTensor>, tr(sigma)
    // (LimitedScheme.C:54-57, LimitFuncs.C:55-62)
    if (ctl.maxwell && ctl.divSigmaVanAlbada)
    {
        d.gaussOnly.push_back("grad(tr(sigma))");
    }
    return d;
}

// Why the driver does not compute a NON-least-squares gradSchemes entry as written, or "" when it does: its Gauss gradient
// is `Gauss linear` (gaussGrad with linear interpolation), limited only by `cellLimited <k>` (minmod), 0 <= k <= 1, and at
// grad(p) and grad(pcorr) not limited at all (DeviceSimpleControls has no limiter slot for either). Anything else --
// another interpolation (`Gauss pointLinear`), another base (`fourth`, `iterativeGauss`, `pointCellsLeastSquares`),
// cellMDLimited, faceLimited, faceMDLimited, cellLimited<cubic|Venkatakrishnan> -- ran as the plain or minmod-limited
// Gauss linear gradient, cellMDLimited under a warning and the rest silently. MEASURED on simpleFoam pitzDaily, 50
// iterations: grad(U) faceLimited, cellMDLimited and Gauss pointLinear, and grad(p) cellLimited, each gave fields
// byte-identical to the run without the entry, where OpenFOAM's moved U by 2.4e-02, 2.1e-02, 1.0e-02 and 5.7e-03.
inline std::string deviceDriverGaussUncomputed(
    const std::string& val,
    bool unlimitedSite)
{
    FieldGradScheme fg;
    fg.raw = val;
    classifyGradScheme(fg);
    if (!fg.gaussLinear)
    {
        return "this driver takes that gradient as Gauss linear";
    }
    if (!fg.unsupportedLimiter.empty() || val.find("cellLimited<") != std::string::npos
        || fg.cellLimitK < 0.0 || fg.cellLimitK > 1.0)
    {
        return "this driver limits a Gauss linear gradient with `cellLimited <k>`, 0 <= k <= 1, alone";
    }
    if (unlimitedSite && fg.cellLimitK > 0.0)
    {
        return "this driver applies no limiter to that gradient";
    }
    return "";
}

// CONTROL BRAE_CONTROL_LM_SCALAR_GRAD_UNLIMITED=1: kOmegaSSTLM's ReThetat and gammaInt take every gradient as Gauss linear,
// unlimited and unrefused, whatever grad(ReThetat), grad(gammaInt) and their linearUpwind's named entries say
inline bool transitionGradUnlimited()
{
    static const bool on = std::getenv("BRAE_CONTROL_LM_SCALAR_GRAD_UNLIMITED") != nullptr;
    static bool said = false;
    if (on && !said)
    {
        said = true;
        std::printf("CONTROL BRAE_CONTROL_LM_SCALAR_GRAD_UNLIMITED INJECTED: kOmegaSSTLM's ReThetat and gammaInt take their "
                    "gradients unlimited; this run's numbers are deliberately wrong\n");
        std::fflush(stdout);
    }
    return on;
}

// grad(ReThetat) and grad(gammaInt) where the equations take them (LimitedScheme.C:54, correctedSnGrad.C:52-56): sets
// their cellLimited coefficients in ctl, returns "" or why one cannot be computed. `limited`: they run limitedLinear.
inline std::string transitionFieldGradRefused(
    const std::string& caseDir,
    bool limited,
    DeviceSimpleControls& ctl)
{
    ctl.gradReThetatLimitK = 0.0;
    ctl.gradGammaIntLimitK = 0.0;
    if (transitionGradUnlimited() || !(limited || ctl.nonOrth))
    {
        return "";
    }
    const auto grads = fvSchemesStatements(caseDir, "gradSchemes");
    std::string why;
    for (const std::string f : {"ReThetat", "gammaInt"})
    {
        const std::string name = "grad(" + f + ")";
        const std::string val = resolveGradSchemeEntry(grads, name);
        const std::string bad = val.empty() ? "no entry and no `default`, where OpenFOAM's lookup stops"
                                            : deviceDriverGaussUncomputed(val, false);
        if (!bad.empty())
        {
            why += (why.empty() ? "" : "; ") + name + " resolves to `" + val + "` (" + bad + ")";
            continue;
        }
        FieldGradScheme fg;
        fg.raw = val;
        classifyGradScheme(fg);
        (f == "ReThetat" ? ctl.gradReThetatLimitK : ctl.gradGammaIntLimitK) = fg.cellLimitK;
    }
    return why;
}

// Why DeviceSimpleSolver's momentum convection is not the scheme div(phi,U) resolves to, or "" when it is. OpenFOAM's
// scalar `limitedLinear` on a vector is the NVDTVD limiter of magSqr(U) (limitedLinear.C:36, LimitedScheme.H:186-189);
// no flag of parseFvSchemesControls selects it for this driver, so it ran as plain upwind under a warning that called it
// a near-equivalent. MEASURED on simpleFoam pitzDaily, 50 iterations: `bounded Gauss limitedLinear 1` and `bounded Gauss
// upwind` gave byte-identical fields in brae, where OpenFOAM's two differ by U 2.4e-01. The user's decision of
// 2026-12-18: refuse what is not implemented.
inline std::string deviceDriverDivURefused(
    const std::string& caseDir)
{
    const std::string val = resolveGradSchemeEntry(fvSchemesStatements(caseDir, "divSchemes"), "div(phi,U)");
    std::istringstream in(val);
    std::vector<std::string> t;
    for (std::string w; in >> w; )
    {
        t.push_back(w);
    }
    for (std::size_t k = 0; k + 1 < t.size(); ++k)
    {
        if (t[k] == "Gauss" && t[k + 1] == "limitedLinear")
        {
            return "fvSchemes divSchemes: div(phi,U) resolves to `" + val + "`. OpenFOAM limits limitedLinear on a vector "
                   "by magSqr(U) (limitedLinear.C:36, LimitedScheme.H:186-189); this driver has no such limiter and "
                   "ran plain upwind in its place. Refused rather than run another scheme: limitedLinearV, upwind, "
                   "linearUpwind, linearUpwindV, LUST and linear are carried.";
        }
    }
    return "";
}

// Every gradient the driver takes that the case resolves to leastSquares and the driver does not fit as the entry asks,
// each `<name> resolves to `<entry>` (<why>)`; and every gradient whose Gauss entry the driver does not compute as written
// (deviceDriverGaussUncomputed): the momentum's -- grad(p), grad(U), grad(pcorr) where pcorr is solved, the gradient
// div(phi,U)'s linearUpwind, linearUpwindV, LUST or DEShybrid names -- and the gradient each transported turbulence
// field's linearUpwind names.
inline std::vector<std::string> deviceDriverLeastSquaresRefused(
    const std::string& caseDir,
    const DeviceDriverLeastSquares& d)
{
    const auto grads = fvSchemesStatements(caseDir, "gradSchemes");
    std::vector<std::string> computed = {"grad(p)", "grad(U)"};
    computed.insert(computed.end(), d.computed.begin(), d.computed.end());
    std::vector<std::string> momentum = computed;
    const std::vector<std::string> gaussUnlimited = {"grad(p)", "grad(pcorr)"};
    std::vector<std::string> portedDiv = {"div(phi,U)"};
    for (const std::string& f : d.fields)
    {
        computed.push_back("grad(" + f + ")");
        portedDiv.push_back("div(phi," + f + ")");
    }
    std::vector<std::string> gauss = d.gaussOnly;
    // The gradient div(phi,k|epsilon|omega|nuTilda)'s linearUpwind names: linearUpwind.C:76-84 takes
    // gradScheme::New(mesh.gradScheme(name)) whatever that entry is, and the closures compute Gauss linear, limited by
    // `cellLimited <k>` alone (deviceSolveScalarTransport). grad(<field>) itself is refused where it is taken
    // (gradTurbUncomputed), but a linearUpwind naming another entry -- rotorDisk's `linearUpwind limited` -- was not:
    // `limited cellMDLimited Gauss linear 1` ran the unlimited gradient under a warning, `faceLimited` and `Gauss
    // pointLinear` the plain one with nothing said. CONTROL BRAE_CONTROL_TURB_LU_GRAD_UNREFUSED=1 (below).
    std::vector<std::string> turbulenceLU;
    // the gradient a linearUpwind, linearUpwindV, LUST or DEShybrid scheme names, the word after it (linearUpwind.H:
    // `linearUpwind grad(U)`): fitted for the entries the ported terms resolve to, Gauss for every other statement (a
    // `default`, a quoted entry, the energy's, a tracer's)
    const auto divStmts = fvSchemesStatements(caseDir, "divSchemes");
    auto luGradients = [](const std::string& value)
    {
        std::istringstream in(value);
        std::vector<std::string> t;
        for (std::string w; in >> w; )
        {
            t.push_back(w);
        }
        std::vector<std::string> out;
        for (std::size_t k = 0; k + 1 < t.size(); ++k)
        {
            if (t[k] == "linearUpwind" || t[k] == "linearUpwindV" || t[k] == "LUST")
            {
                out.push_back(t[k + 1]);
            }
        }
        return out;
    };
    // CONTROL BRAE_CONTROL_SCHEME_LU_GRAD_BY_KEYWORD=1: a ported term's linearUpwind gradient classified by the statement
    // that names it, so one the divSchemes `default` gives is taken as Gauss and left unchecked
    const bool byKeyword = schemeControlOn("BRAE_CONTROL_SCHEME_LU_GRAD_BY_KEYWORD",
                                           "a ported convection term's linearUpwind gradient is classified by the "
                                           "statement naming the term; one given by the divSchemes default is not");
    // each ported term's entry as the parse resolves it, `default` included (fvSchemeLookup), and the keywords naming one
    std::vector<std::string> portedKeys;
    for (std::size_t i = 0; i < portedDiv.size(); ++i)
    {
        const bool named = byKeyword || (i > 0 && schemeDivDefaultUntaken());
        const FvSchemeEntry e = named ? fvSchemeEntryNamed(divStmts, portedDiv[i]) : fvSchemeLookup(divStmts, portedDiv[i]);
        portedKeys.push_back(e.viaDefault ? std::string() : e.keyword);
        if (byKeyword)
        {
            continue;
        }
        for (const std::string& g : luGradients(e.value))
        {
            computed.push_back(g);
            (i == 0 ? momentum : turbulenceLU).push_back(g);
        }
    }
    for (const auto& st : divStmts)
    {
        bool ported = false;
        for (const std::string& k : portedKeys)
        {
            ported = ported || (!k.empty() && st.first == k);
        }
        for (const std::string& g : luGradients(st.second))
        {
            if (!ported)
            {
                gauss.push_back(g);
            }
            else if (byKeyword)
            {
                computed.push_back(g);
                (st.first == portedKeys.front() ? momentum : turbulenceLU).push_back(g);
            }
        }
    }
    auto has = [](const std::vector<std::string>& v, const std::string& n)
    {
        for (const std::string& x : v)
        {
            if (x == n)
            {
                return true;
            }
        }
        return false;
    };
    std::vector<std::string> names = computed;
    names.insert(names.end(), gauss.begin(), gauss.end());
    std::vector<std::string> seen;
    std::vector<std::string> hit;
    for (const std::string& n : names)
    {
        if (has(seen, n))
        {
            continue;
        }
        seen.push_back(n);
        const std::string val = resolveGradSchemeEntry(grads, n);
        if (!gradEntryIsLeastSquares(val))
        {
            // CONTROL BRAE_CONTROL_GAUSS_GRAD_UNREFUSED=1: a momentum gradient's Gauss entry taken as Gauss linear, as before
            static const bool gaussUnrefused = std::getenv("BRAE_CONTROL_GAUSS_GRAD_UNREFUSED") != nullptr;
            // CONTROL BRAE_CONTROL_TURB_LU_GRAD_UNREFUSED=1: the turbulence fields' linearUpwind gradients unchecked, as before
            static const bool turbLUUnrefused = std::getenv("BRAE_CONTROL_TURB_LU_GRAD_UNREFUSED") != nullptr;
            const bool checked = (has(momentum, n) && !gaussUnrefused) || (has(turbulenceLU, n) && !turbLUUnrefused);
            if (!val.empty() && checked)
            {
                const std::string gaussWhy = deviceDriverGaussUncomputed(val, has(gaussUnlimited, n));
                if (!gaussWhy.empty())
                {
                    hit.push_back(n + " resolves to `" + val + "` (" + gaussWhy + ")");
                }
            }
            continue;
        }
        std::string why;
        if (d.fitNone)
        {
            why = "this path takes every gradient as Gauss; the OF-mirror arms, BRAE_RHOSIMPLEFOAM_MIRROR=1 or cuda, fit it";
        }
        // the mesh's own reasons first, which hold whatever the model
        else if (d.coupled)
        {
            why = "the mesh has a cyclic, cyclicAMI or cyclicACMI interface, which no least-squares fit here carries";
        }
        else if (d.movingMesh)
        {
            why = "the mesh moves, and this driver builds the fit's vectors once per mesh where OpenFOAM rebuilds them after "
                  "every move";
        }
        else if (!d.ungatedModel.empty())
        {
            why = "no gate holds this driver's least-squares fit with " + d.ungatedModel + " yet";
        }
        else if (has(gauss, n) || !has(computed, n))
        {
            why = "this driver takes that gradient as Gauss";
        }
        else
        {
            // its limiter: none, or the minmod cellLimited the Gauss gradient takes at the same sites
            std::istringstream in(val);
            int nLimiter = 0;
            bool plainCellLimited = false;
            for (std::string x; in >> x; )
            {
                for (const char* l : {"cellLimited", "cellMDLimited", "faceLimited", "faceMDLimited"})
                {
                    if (x.rfind(l, 0) == 0)
                    {
                        ++nLimiter;
                        plainCellLimited = (x == "cellLimited");
                        break;
                    }
                }
            }
            FieldGradScheme fg;
            fg.raw = val;
            classifyGradScheme(fg);
            if (nLimiter > 0 && has(d.unlimited, n))
            {
                why = "this driver applies no limiter to that gradient";
            }
            else if (nLimiter > 1 || (nLimiter == 1 && (!plainCellLimited || fg.cellLimitK < 0.0 || fg.cellLimitK > 1.0)))
            {
                why = "this driver limits a least-squares gradient with `cellLimited <k>`, 0 <= k <= 1, alone";
            }
        }
        if (!why.empty())
        {
            hit.push_back(n + " resolves to `" + val + "` (" + why + ")");
        }
    }
    return hit;
}

// The refusal, one message for the three drivers and `brae check`
inline void refuseDeviceDriverLeastSquares(
    const std::string& caseDir,
    const DeviceDriverLeastSquares& d,
    const char* driver)
{
    // the momentum convection first: the one call every DeviceSimpleSolver driver makes at start-up, and none of the
    // rhoSimpleFoam OF-mirror arms, which compute limitedLinear on U
    const std::string divU = deviceDriverDivURefused(caseDir);
    if (!divU.empty())
    {
        throw std::runtime_error(std::string("brae: ") + driver + ": " + divU);
    }
    const std::vector<std::string> hit = deviceDriverLeastSquaresRefused(caseDir, d);
    if (hit.empty())
    {
        return;
    }
    std::string names;
    for (const std::string& h : hit)
    {
        names += (names.empty() ? "" : "; ") + h;
    }
    throw std::runtime_error(std::string("brae: ") + driver + ": fvSchemes gradSchemes: " + names + ". This driver fits "
                             "grad(p), grad(U), its turbulence fields' gradients and the gradients their linearUpwind "
                             "entries name by least squares, each limited only where its Gauss gradient is, on a mesh with "
                             "no coupled interface, and takes every other gradient as Gauss linear, limited by `cellLimited "
                             "<k>` alone and grad(p) not at all; it refuses the rest rather than run another gradient in "
                             "its place.");
}


// `fluxName` is the flux the equation is WRITTEN with, which is part of the dictionary key: interFoam's
// `density variable` turbulence convects k with rhoPhi and looks up `div(rhoPhi,k)`, where every other
// caller's key is `div(phi,<field>)`. The two are different entries and a case names the one its
// lineage reads -- RAS/damBreak ships div(rhoPhi,k) and no div(phi,k) at all.
inline FieldDivScheme parseFieldDivScheme(
    const std::string& caseDir,
    const std::string& field,
    bool vectorField = false,
    const std::string& fluxName = "phi")
{
    // Same source as parseFvSchemesControls: $-expanded, so `div(phi,tracer0) $turbulence;` resolves.
    const std::string all = readFvSchemesText(caseDir);

    // Scope to the divSchemes BLOCK. Searching the whole file for `default` finds ddtSchemes' entry
    // first and misreports why a lookup failed -- every fvSchemes has several `default` lines.
    std::string raw = fvSchemesBlock(all, "divSchemes");
    if (raw.empty()) raw = all;
    const std::string key = "div(" + fluxName + "," + field + ")";

    // The entry OpenFOAM resolves for the key (fvSchemeLookup), RAS/waterChannel's `"div\(phi,(k|omega)\)"` included,
    // else the block's `default` unless it is `none`.
    const auto stmts = fvSchemesStatementsOf(raw);
    FvSchemeEntry found = fvSchemeEntryNamed(stmts, key);
    const FvSchemeEntry dflt = fvSchemeEntryNamed(stmts, "default");
    const bool defaultNone = dflt.found && (dflt.value == "none" || dflt.value.rfind("none ", 0) == 0);
    if (!found.found && dflt.found && !defaultNone && !schemeDivDefaultUntaken())
    {
        found = dflt;
    }
    if (!found.found)
    {
        // OF: `default none` means an unlisted scheme is a fatal error, not a silent fallback.
        if (defaultNone)
            throw std::runtime_error(
                "brae: fvSchemes divSchemes has `default none` and no `" + key + "` entry, so " +
                field + " has no convection scheme. OpenFOAM refuses this case; brae will not run it "
                "with a substituted scheme.");
        throw std::runtime_error(
            "brae: fvSchemes divSchemes has no `" + key + "` entry and no `default`, so " + field + " has no "
            "convection scheme (schemesLookupDetail.C:76-89); OpenFOAM stops there too.");
    }
    const std::string st = key + " " + found.value;

    FieldDivScheme fs;
    divSchemesConsumed().insert(key);   // recorded here too: the tracer's own div(phi,<field>)
    fs.bounded = st.find("bounded") != std::string::npos;
    // The scheme word is the token after `Gauss`, matched EXACTLY. A substring match let
    // `linearUpwindV` pass as linearUpwind, `limitedLinearV` as limitedLinear and `LUST` as nothing at
    // all -- i.e. upwind -- and every one of those ran without a word. Anything outside the ported set
    // is refused by name (OpenFOAM's own reaction to an unknown scheme is a FatalIOError).
    std::string tok;
    {
        const std::size_t gpos = st.find("Gauss");
        if (gpos == std::string::npos)
            throw std::runtime_error("brae: fvSchemes `" + key + "` is `" + st +
                                     "`, which names no Gauss scheme; brae has ported Gauss schemes only.");
        std::size_t i = gpos + 5;
        while (i < st.size() && std::isspace(static_cast<unsigned char>(st[i]))) ++i;
        while (i < st.size() && !std::isspace(static_cast<unsigned char>(st[i])) && st[i] != ';') tok += st[i++];
    }
    if      (tok == "upwind")         {}
    else if (tok == "linearUpwind")   fs.linearUpwind = true;
    else if (tok == "linearUpwindV")  fs.linearUpwindV = true;
    else if (tok == "limitedLinear")  fs.limited = true;
    else if (tok == "limitedLinearV") fs.limitedLinearV = true;
    else if (tok == "LUST")           fs.lust = true;
    else
        throw std::runtime_error("brae: fvSchemes `" + key + "` names `" + tok + "`, which brae has not ported "
                                 "for this equation (upwind, linearUpwind, linearUpwindV, limitedLinear, "
                                 "limitedLinearV, LUST). Refusing rather than running a substituted scheme.");
    if (fs.linearUpwind || fs.linearUpwindV)
    {
        // The gradient scheme NAME is the next token, and it is MANDATORY: linearUpwind's and
        // linearUpwindV's Istream constructors read it as a word (linearUpwind.H, linearUpwindV.H), so
        // an entry without one is an IO error in OpenFOAM rather than a default.
        std::size_t i = st.find(tok) + tok.size();
        while (i < st.size() && std::isspace(static_cast<unsigned char>(st[i]))) ++i;
        std::string name;
        while (i < st.size() && !std::isspace(static_cast<unsigned char>(st[i])) && st[i] != ';') name += st[i++];
        if (name.empty())
            throw std::runtime_error(
                "brae: fvSchemes `" + key + "` names `" + tok + "` with no gradient scheme. OpenFOAM "
                "reads the name as a word (linearUpwind.H) and fatals when it is absent; refusing "
                "rather than choosing one.");
        fs.luGradName = name;
    }
    if (!vectorField && (fs.linearUpwindV || fs.limitedLinearV || fs.lust))
        throw std::runtime_error("brae: fvSchemes `" + key + "` names `" + tok + "` on a SCALAR equation. "
                                 "OpenFOAM instantiates the V forms for vector fields only, and brae's scalar "
                                 "transports have not ported LUST; refusing rather than running another scheme.");
    if (fs.limited || fs.limitedLinearV)
    {
        double kc = 1.0;
        const std::size_t q = st.find(tok);
        // OpenFOAM READS the coefficient (limitedLinear.H:67 `k_(readScalar(is))`) -- it is not
        // optional, and a missing one is an IO error there, not a default of 1.
        if (std::sscanf(st.c_str() + q + tok.size(), "%lf", &kc) != 1)
            throw std::runtime_error(
                "brae: fvSchemes `" + key + "` names `" + tok + "` with no coefficient. OpenFOAM reads "
                "it with readScalar and fatals when it is absent (limitedLinear.H:67); refusing rather "
                "than running the k = 1 this used to assume.");
        // ...and refuses it outside [0,1] (limitedLinear.H:69-76). This check ran only on the V path,
        // so a SCALAR `limitedLinear 3` was accepted here and ran with twoByk = 2/3 -- a scheme
        // OpenFOAM will not construct at all.
        if (kc < 0.0 || kc > 1.0)
            throw std::runtime_error(
                "brae: fvSchemes `" + key + "` names `" + tok + " " + std::to_string(kc) +
                "`, and OpenFOAM requires 0 <= k <= 1 (limitedLinear.H:69-76, a FatalIOError). "
                "Refusing rather than running a coefficient OpenFOAM would not accept.");
        fs.coeff  = static_cast<scalar>(kc);
        fs.twoByk = static_cast<scalar>(2.0 / std::max(kc, 1e-30));
    }

    // laplacian(D<field>,<field>), else the laplacianSchemes `default`.
    //
    // Named-then-default is OF's own direction -- schemesLookup.H:112 documents lookup() as "Lookup
    // named scheme from dictionary, or return default". What OF does when NEITHER exists is not
    // readable here (only lnInclude headers ship, no schemesLookup.C), but populate() takes a
    // `mandatory` flag and fallback() returns the default "(if any)", so the absent case is plainly an
    // error there and not a silent value. So it is an error here too: inventing a default would be
    // exactly the substitution this whole path exists to avoid.
    {
        const auto lap = fvSchemesStatementsOf(fvSchemesBlock(all, "laplacianSchemes"));
        const std::string lkey = "laplacian(D" + field + "," + field + ")";
        FvSchemeEntry le = fvSchemeEntryNamed(lap, lkey);
        const bool viaDefault = !le.found;
        if (viaDefault) le = fvSchemeEntryNamed(lap, "default");
        if (!le.found)
            throw std::runtime_error(
                "brae: fvSchemes laplacianSchemes has neither `" + lkey + "` nor a `default`, so " +
                field + " has no laplacian scheme.");
        const std::string ls = le.value;
        // `none` is a real token OF would try to construct a scheme from, and fail. Treating it as
        // "found" and quietly running `corrected` would be a substituted discretisation.
        if (ls.find("none") != std::string::npos)
            throw std::runtime_error(
                "brae: fvSchemes laplacianSchemes " + std::string(viaDefault ? "`default`" : lkey) +
                " is `none`, so " + field + " has no laplacian scheme. OpenFOAM refuses this; brae "
                "will not substitute one.");
        if (ls.find("uncorrected") != std::string::npos
         || ls.find("orthogonal")  != std::string::npos) fs.nonOrth = false;
        const std::size_t lim = ls.find("limited");
        if (lim != std::string::npos)
        {
            const char* c = ls.c_str() + lim + 7;
            while (*c && !(std::isdigit((unsigned char)*c) || *c == '.' || *c == '-')) ++c;
            double psi = 1.0;
            if (std::sscanf(c, "%lf", &psi) == 1) fs.nonOrthLimit = static_cast<scalar>(psi);
        }
    }
    return fs;
}

// A scalarTransport function object's tracer under `limited corrected <psi>`, psi < 1: the tracers' equation
// (deviceSolveScalarTransport through the legacy driver's solvePassiveScalar, rhoSimpleFoam's scalarTransport
// function object) takes the whole correction, so the cap is refused where the tracer is set up.
inline void requireUncappedLaplacian(
    const FieldDivScheme& fs,
    const std::string& field)
{
    if (fs.nonOrth && fs.nonOrthLimit < 1.0)
        throw std::runtime_error("brae: fvSchemes laplacian(D" + field + "," + field + ") is `limited " + std::to_string(fs.nonOrthLimit)
                                 + "`, and the tracer's equation carries no cap on its non-orthogonal correction; refused rather "
                                   "than run the whole correction under that name");
}

// fvSchemes `wallDist { method <m>; }`. brae's cellWallDist is a byte-for-byte port of OF's DEFAULT
// method, meshWave (patchDistMethods::meshWave -> patchWave -> FaceCellWave<wallPoint>), and every
// rhoSimpleFoam tutorial asks for exactly that. OF offers five others (Poisson, advectionDiffusion,
// directionalMeshWave, meshWaveAddressing, patchDistMethod), and until now a case naming one of those
// silently got meshWave: the dict was read by nothing at all.
//
// y feeds kOmegaSST's F1/F2/F3 blending and Spalart-Allmaras' dTilda destruction term (~1/y^2), so a
// different wall distance is a different turbulence model, not a detail. Absent means meshWave, which
// is OF's own default.
inline void checkWallDistMethod(const std::string& caseDir, DeviceSimpleControls& ctl)
{
    const std::string all = readFvSchemesText(caseDir);
    const std::string blk = fvSchemesBlock(all, "wallDist");
    if (blk.empty()) return;                       // no entry -> OF's default, which is what brae runs
    // CONTROL BRAE_CONTROL_SCHEME_WALLDIST_TEXT=1: the block's two keys found by a text search, so a quoted `"method"`
    // keeps its closing quote in the value and is refused
    const bool textSearch = schemeControlOn("BRAE_CONTROL_SCHEME_WALLDIST_TEXT",
                                            "fvSchemes wallDist's keys are found by a text search of the block");
    bool hasInterval = false;
    std::string v;
    std::string w;
    if (textSearch)
    {
        const std::size_t ui = blk.find("updateInterval");
        if (ui != std::string::npos)
        {
            const std::size_t ue = blk.find(';', ui);
            v = blk.substr(ui + 14, ue == std::string::npos ? std::string::npos : ue - ui - 14);
            hasInterval = true;
        }
        const std::size_t m = blk.find("method");
        if (m != std::string::npos)
        {
            const std::size_t e = blk.find(';', m);
            w = blk.substr(m + 6, (e == std::string::npos ? std::string::npos : e - m - 6));
        }
    }
    else
    {
        // the block's own statements, its sub-dictionaries (meshWaveCoeffs) left out
        std::string top;
        std::size_t stmtStart = 0;
        int depth = 0;
        for (const char c : blk)
        {
            if (c == '{')
            {
                if (depth == 1)
                {
                    top.erase(stmtStart);
                }
                ++depth;
            }
            else if (c == '}')
            {
                --depth;
                if (depth == 1)
                {
                    top += ';';
                    stmtStart = top.size();
                }
            }
            else if (depth == 1)
            {
                top += c;
                if (c == ';')
                {
                    stmtStart = top.size();
                }
            }
        }
        const auto st = fvSchemesStatementsOf(top);
        // wallDist.C:127 reads updateInterval with getOrDefault, a pattern included; patchDistMethod.C:67-76 reads
        // `method` as a LITERAL keyword, so a pattern does not answer it
        const FvSchemeEntry u = fvSchemeEntryNamed(st, "updateInterval");
        hasInterval = u.found;
        v = u.value;
        w = fvSchemeEntryNamed(st, "method", false).value;
    }
    // updateInterval (wallDist.C:127, default 1): how often a moving mesh recomputes the distance
    // (DeviceSimpleSolver::refreshWallDistance)
    if (hasInterval)
    {
        try
        {
            std::size_t used = 0;
            const long n = std::stol(v, &used);
            if (v.find_first_not_of(" \t\n\r", used) != std::string::npos)
            {
                throw std::invalid_argument(v);
            }
            ctl.wallDistUpdateInterval = static_cast<int>(n);
        }
        catch (const std::exception&)
        {
            throw std::runtime_error("brae: fvSchemes wallDist updateInterval '" + v + "' is not a label.");
        }
    }
    // trim
    const std::size_t a = w.find_first_not_of(" \t\n\r");
    const std::size_t b = w.find_last_not_of(" \t\n\r");
    if (a == std::string::npos) return;
    w = w.substr(a, b - a + 1);
    if (w == "meshWave") return;
    if (w == "exactDistance") { ctl.exactWallDist = true; return; }
    throw std::runtime_error(
        "brae: fvSchemes wallDist method '" + w + "' is not implemented; brae computes OF's default "
        "meshWave (and `exactDistance`). The wall distance feeds kOmegaSST F1/F2/F3 and "
        "Spalart-Allmaras dTilda (~1/y^2), so running a different method would be a different turbulence "
        "model, not an approximation.");
}

// The second transported field of the case's RAS model: "omega", "epsilon", or "" where this cannot tell (no RAS model, or a
// model without either). ctl's eps flags hold ONE field's scheme and both entries set them, so a case naming the two
// differently ran the field on the other's entry: pitzDailySST with a spare `div(phi,epsilon) $turbulence` ran omega on
// limitedLinear under `div(phi,omega) upwind` (fields about 1 % from OpenFOAM's fixed point, 2e-5 once it took its own entry).
// BRAE_CONTROL_SCHEME_SECOND_BOTH=1: a gate's CONTROL, deliberately wrong -- both entries set the flags, as before.
inline std::string rasSecondField(const std::string& caseDir)
{
    if (std::getenv("BRAE_CONTROL_SCHEME_SECOND_BOTH")) return "";
    std::ifstream exists(caseDir + "/constant/turbulenceProperties");
    if (!exists) return "";
    const FoamDict turb = readDict(caseDir + "/constant/turbulenceProperties");
    if (turb.wordOr("simulationType", "") != "RAS") return "";
    const FoamDict* ras = turb.subDict("RAS");
    if (!ras) return "";
    const std::string model = ras->wordOr("model", ras->wordOr("RASModel", ""));
    if (model.find("kOmega") != std::string::npos) return "omega";
    if (model.find("Epsilon") != std::string::npos || model.find("KE") != std::string::npos) return "epsilon";
    return "";
}

// The transported turbulence scalars whose gradients the legacy closures take, as {first, second}: {"k", "omega"},
// {"k", "epsilon"}, {"nuTilda", ""} for the SpalartAllmaras family (RAS or LES), {"", ""} for anything else. Not
// rasSecondField: that one answers a div-entry question and a gate's control blanks it on purpose.
inline std::pair<std::string, std::string> turbulenceGradFields(const std::string& caseDir)
{
    std::ifstream exists(caseDir + "/constant/turbulenceProperties");
    if (!exists) return {};
    const FoamDict turb = readDict(caseDir + "/constant/turbulenceProperties");
    const std::string sim = turb.wordOr("simulationType", "");
    if (sim != "RAS" && sim != "LES") return {};
    const FoamDict* sub = turb.subDict(sim);
    if (!sub) return {};
    const std::string model = sub->wordOr("model", sub->wordOr(sim + "Model", ""));
    if (model.find("SpalartAllmaras") != std::string::npos) return {"nuTilda", ""};
    if (sim != "RAS") return {};
    if (model.find("kOmega") != std::string::npos) return {"k", "omega"};
    if (model.find("Epsilon") != std::string::npos || model.find("KE") != std::string::npos) return {"k", "epsilon"};
    return {};
}

// The closure fields whose convection terms the div rules read: turbulenceGradFields', and k and omega under the
// kOmegaSST DES models, which solve both through their base (kOmegaSSTDES.H:74, kOmegaSSTBase.C:573, :603)
inline std::pair<std::string, std::string> turbulenceDivFields(const std::string& caseDir)
{
    const auto tf = turbulenceGradFields(caseDir);
    if (!tf.first.empty())
    {
        return tf;
    }
    std::ifstream exists(caseDir + "/constant/turbulenceProperties");
    if (!exists) return {};
    const FoamDict turb = readDict(caseDir + "/constant/turbulenceProperties");
    if (turb.wordOr("simulationType", "") != "LES") return {};
    const FoamDict* les = turb.subDict("LES");
    if (!les) return {};
    const std::string model = les->wordOr("model", les->wordOr("LESModel", ""));
    if (model.rfind("kOmegaSST", 0) != 0) return {};
    // CONTROL BRAE_CONTROL_SCHEME_DIV_RAS_ONLY=1: the DES models' fields left out
    if (schemeControlOn("BRAE_CONTROL_SCHEME_DIV_RAS_ONLY",
                        "the convection terms of a kOmegaSST DES model's k and omega are not resolved"))
    {
        return {};
    }
    return {"k", "omega"};
}

// The laminar model a laminar turbulenceProperties names, else empty
inline std::string laminarModelOf(const std::string& caseDir)
{
    if (!std::ifstream(caseDir + "/constant/turbulenceProperties")) return {};
    const FoamDict tp = readDict(caseDir + "/constant/turbulenceProperties");
    const FoamDict* lam = tp.subDict("laminar");
    if (tp.wordOr("simulationType", "") != "laminar" || !lam) return {};
    return lam->wordOr("model", lam->wordOr("laminarModel", ""));
}

// The interpolationSchemes names a solver looks up, as OpenFOAM's schemesLookup debug output prints them, and the starts
// of ddtCorr names whose coefficients follow an adjusted step or an unfixed psi (a key that may take one is refused)
struct InterpolatedNames
{
    std::vector<std::string> names;
    std::vector<std::string> ddtCorrPrefixes;
    bool ddtCorrPatterns = true;   // a pattern that may match a name of such a start refused too
};

// Each name where the case reaches it: createUfIfPresent.H:38 (Uf on a moving mesh), pimpleFoam pEqn.H:5-26 (ddtCorr,
// consistent), simpleFoam pEqn.H, rhoSimpleFoam.C:78-84 (pEqn.H or pcEqn.H), pEqn.H:14-22 (transonic), DEShybrid.H:334
inline InterpolatedNames interpolatedSchemeNames(const std::string& caseDir)
{
    std::string app;
    FoamDict control;
    if (std::ifstream(caseDir + "/system/controlDict"))
    {
        control = readDict(caseDir + "/system/controlDict");
        app = control.wordHeadOr("application", "");
    }
    // CONTROL BRAE_CONTROL_SCHEME_INTERP_NAMES_UNGATED=1: every name the solver can look up, whatever the case sets
    const bool ungated = schemeControlOn("BRAE_CONTROL_SCHEME_INTERP_NAMES_UNGATED",
                                         "every interpolationSchemes name the solver can look up is refused")
                         || (app != "simpleFoam" && app != "pimpleFoam" && app != "rhoSimpleFoam");
    // CONTROL BRAE_CONTROL_SCHEME_SWITCH_ANY_OFF=1: a setting read true only as yes, on, true, y, t or 1
    const bool anyOff = schemeControlOn("BRAE_CONTROL_SCHEME_SWITCH_ANY_OFF",
                                        "the settings that gate interpolation names read `any` as off");
    FoamDict sol;
    if (std::ifstream(caseDir + "/system/fvSolution")) sol = readDict(caseDir + "/system/fvSolution");
    // Foam::Switch, Switch.C:46-51 and :92-137
    auto on = [&](const char* algo, const char* key, bool dflt)
    {
        if (ungated) return true;
        const FoamDict* a = sol.subDict(algo);
        if (anyOff)
        {
            const std::string v = a ? a->wordOr(key, dflt ? "yes" : "no") : (dflt ? "yes" : "no");
            return v == "yes" || v == "on" || v == "true" || v == "y" || v == "t" || v == "1";
        }
        return a ? a->switchOr(key, dflt) : dflt;
    };
    const std::string consistentSimplec = "interpolate(((1|((1|(1|A(U)))-H(1)))-(1|A(U))))";
    InterpolatedNames out;
    std::vector<std::string>& n = out.names;
    if (app == "simpleFoam")
    {
        n = {"flux(U)", "flux(HbyA)"};
        if (on("SIMPLE", "consistent", false)) n.push_back(consistentSimplec);
        return out;
    }
    if (app == "rhoSimpleFoam")
    {
        n = {"flux(HbyA)", "interpolate(rho)"};
        // CONTROL BRAE_CONTROL_SCHEME_RHO_RAU_CONSISTENT=1: pEqn.H's interpolate(rho*rAU) kept under consistent
        const bool consistent = on("SIMPLE", "consistent", false);
        if (!consistent || ungated
            || schemeControlOn("BRAE_CONTROL_SCHEME_RHO_RAU_CONSISTENT",
                               "rhoSimpleFoam's interpolate((rho*(1|A(U)))) is refused under consistent"))
            n.push_back("interpolate((rho*(1|A(U))))");
        if (consistent) n.push_back("interpolate((rho*((1|((1|(1|A(U)))-H(1)))-(1|A(U)))))");
        if (on("SIMPLE", "transonic", false)) n.insert(n.end(), {"interpolate(thermo:psi)", "interpolate((thermo:psi*p))"});
        return out;
    }
    n = {"flux(U)", "flux(HbyA)"};
    if (on("PIMPLE", "consistent", false))
        n.push_back("interpolate(((1|max(((1|(1|A(U)))-H(1)),(0.1|(1|A(U)))))-(1|A(U))))");
    bool dynamic = ungated;
    if (std::ifstream(caseDir + "/constant/dynamicMeshDict"))
    {
        dynamic = dynamic || readDict(caseDir + "/constant/dynamicMeshDict").wordOr("dynamicFvMesh", "staticFvMesh")
                                 != "staticFvMesh";
    }
    if (dynamic) n.push_back("interpolate(U)");
    if (on("PIMPLE", "ddtCorr", true))
    {
        n.push_back("interpolate((1|A(U)))");
        std::vector<std::string> ddt;
        {
            std::istringstream in(fvSchemeLookup(fvSchemesStatementsMerged(caseDir, "ddtSchemes"), "ddt(U)").value);
            for (std::string w; in >> w; ) ddt.push_back(w);
            if (!ddt.empty() && ddt.front() == "bounded") ddt.erase(ddt.begin());
            ddt.resize(std::max<std::size_t>(ddt.size(), 2));
        }
        // CONTROL BRAE_CONTROL_SCHEME_DDTCORR_NAMES_FIXED=1: a 0.004 s step's backward names and psi 0.9's, static mesh
        const bool fixedNames = schemeControlOn("BRAE_CONTROL_SCHEME_DDTCORR_NAMES_FIXED",
                                                "backward's and CrankNicolson's ddtCorr names are a 0.004 s step's and "
                                                "psi 0.9's static-mesh forms");
        // the coupling coefficient's phi - dotInterpolate(Sf, U_0) under every scheme (ddtScheme.C:322)
        // CONTROL BRAE_CONTROL_SCHEME_DDTCORR_COEFF_EULER_ONLY=1: dotInterpolate(S,U_0) left to Euler's names
        if (ddt[0] == "Euler" || !schemeControlOn("BRAE_CONTROL_SCHEME_DDTCORR_COEFF_EULER_ONLY",
                                                  "dotInterpolate(S,U_0) is named under Euler alone"))
            n.push_back("dotInterpolate(S,U_0)");
        // fvcDdtPhiCorr's dotInterpolate(S, <old U>) on a static mesh, fvcDdtUfCorr's interpolate(<old U>) on a moving
        // one (fvcDdt.C:220-227, backwardDdtScheme.C:719-767, CrankNicolsonDdtScheme.C:1247-1312)
        const bool moving = dynamic && !fixedNames;
        auto term = [&](const std::string& old) { return (moving ? "interpolate(" : "dotInterpolate(S,") + old + ")"; };
        const std::string prefix = moving ? "interpolate(((" : "dotInterpolate(S,((";
        const std::string known[] = {"Euler", "backward", "CrankNicolson", "steadyState"};
        const bool unknown = ungated || std::find(std::begin(known), std::end(known), ddt[0]) == std::end(known);
        if (fixedNames && (unknown || ddt[0] == "backward" || ddt[0] == "CrankNicolson"))
        {
            if (unknown || ddt[0] == "backward")
                n.insert(n.end(), {"dotInterpolate(S,((2*U_0)-(0.5*U_0_0)))",
                                   "dotInterpolate(S,((1*U_0)-(1.6e-35*U_0_0)))"});
            if (unknown || ddt[0] == "CrankNicolson")
                n.insert(n.end(), {"dotInterpolate(S,(((1|deltaT)*U_0)+(0.9*ddtCorrDdt0(U))))",
                                   "dotInterpolate(S,(((1.9|deltaT)*U_0)+(0.9*ddtCorrDdt0(U))))"});
            out.ddtCorrPrefixes = {"dotInterpolate(S,"};
            out.ddtCorrPatterns = false;
        }
        else if (unknown)
        {
            out.ddtCorrPrefixes = {"dotInterpolate(S,(("};
            if (dynamic) out.ddtCorrPrefixes.push_back("interpolate(((");
        }
        else if (ddt[0] == "backward")
        {
            // coefft0 and coefft00 at a fixed step, deltaT0 GREAT on a start's first step (backwardDdtScheme.C:62-71,
            // :749-751); under adjustTimeStep they follow the step
            const double dt = control.scalarOr("deltaT", -1);
            if (control.switchOr("adjustTimeStep", false) || !(dt > 0))
            {
                out.ddtCorrPrefixes = {prefix};
            }
            else
            {
                for (const double dt0 : {1.0e+15, dt})
                {
                    const double ct = 1 + dt/(dt + dt0);
                    const double ct00 = dt*dt/(dt0*(dt + dt0));
                    n.push_back(term("((" + foamScalarName(ct + ct00) + "*U_0)-(" + foamScalarName(ct00) + "*U_0_0))"));
                }
            }
        }
        else if (ddt[0] == "CrankNicolson")
        {
            // rDtCoef_ is 1/deltaT on the field's first step and (1 + psi)/deltaT after it, offCentre_ psi*ddt0 below 1
            // (CrankNicolsonDdtScheme.C:188-254); a psi of no fixed value (a Function1, :319-322) leaves them open
            char* end = nullptr;
            const double psi = ddt[1].empty() ? -1 : std::strtod(ddt[1].c_str(), &end);
            if (ddt[1].empty() || *end != '\0' || psi < 0 || psi > 1)
            {
                out.ddtCorrPrefixes = {prefix};
            }
            else
            {
                const std::string oc = psi < 1 ? "(" + foamScalarName(psi) + "*ddtCorrDdt0(U))" : "ddtCorrDdt0(U)";
                for (const double c : {1.0, 1 + psi})
                    n.push_back(term("(((" + foamScalarName(c) + "|deltaT)*U_0)+" + oc + ")"));
            }
        }
    }
    bool des = ungated;
    for (const auto& st : fvSchemesStatementsMerged(caseDir, "divSchemes"))
    {
        std::istringstream in(st.second);
        for (std::string w; in >> w; ) des = des || w == "DEShybrid";
    }
    if (des) n.push_back("interpolate(DEShybrid:Factor)");
    if (app == "pimpleFoam") return out;
    // another solver: every name of the three
    n.insert(n.end(), {consistentSimplec, "interpolate(rho)", "interpolate((rho*(1|A(U))))",
                       "interpolate((rho*((1|((1|(1|A(U)))-H(1)))-(1|A(U)))))", "interpolate(thermo:psi)",
                       "interpolate((thermo:psi*p))"});
    return out;
}

// The div(phi,X) schemes parseFvSchemesControls takes, field by field: `exact` runs OpenFOAM's scheme, `approximated` runs a
// near-equivalent and says so (brae WARNING), anything else is refused by name. The parser checks against these rules and
// `brae capabilities` prints them, so the two cannot disagree. The interFoam reader (inter_case_cpp.cu), simpleFoamV2's and
// parseFieldDivScheme (scalarTransport) keep lists of their own.
struct DivSchemeRule
{
    const char* label;                       // the field(s), as the refusal names them
    std::vector<std::string> exact;
    std::vector<std::string> approximated;
};

inline const std::vector<DivSchemeRule>& divSchemeRules()
{
    // U's scalar `limitedLinear` stays accepted here for the rhoSimpleFoam OF-mirror arms, which share this parse and
    // compute it (rhoUEqn_cpp.cu); DeviceSimpleSolver's drivers have no such limiter and refuse it by name
    // (deviceDriverDivURefused, from refuseDeviceDriverLeastSquares).
    static const std::vector<DivSchemeRule> rules = {
        {"U", {"upwind", "linearUpwind", "linearUpwindV", "LUST", "linear", "limitedLinearV"}, {"limitedLinear"}},
        {"k", {"upwind", "linearUpwind", "limitedLinear"}, {}},
        {"epsilon|omega", {"upwind", "linearUpwind", "limitedLinear"}, {}},
        {"h|e", {"upwind", "linearUpwind", "limitedLinear"}, {}},
        {"K|Ekp", {"upwind", "linearUpwind", "limitedLinear"}, {}},
        {"nuTilda", {"upwind", "linearUpwind", "limitedLinear"}, {}},
    };
    return rules;
}

inline const DivSchemeRule& divSchemeRule(const std::string& label)
{
    for (const DivSchemeRule& r : divSchemeRules())
        if (label == r.label) return r;
    throw std::logic_error("brae: no div scheme rule for " + label);
}

inline void parseFvSchemesControls(const std::string& caseDir, DeviceSimpleControls& ctl)
{
    // Refuse an unimplemented wall-distance method here, where every solver already passes.
    checkWallDistMethod(caseDir, ctl);
    const std::string merged = readFvSchemesMerged(caseDir + "/system/fvSchemes");
    refuseSchemeSubDictionaries(merged);
    // a term's name looked up where its entry is a sub-dictionary stops OpenFOAM (dictionaryEntry.C:70-79)
    auto lookedUp = [&](const char* block, const std::string& name)
    {
        fvSchemeEntryNamed(fvSchemesStatementsOf(fvSchemesBlocksMerged(merged, block)), name, true, block);
    };
    const std::string secondField = rasSecondField(caseDir);
    // The closure's own convection term sets the k slots: Spalart-Allmaras looks up div(phi,nuTilda)
    // (SpalartAllmarasBase.C:469), the k models div(phi,k) (kEpsilon.C:276, kOmegaSSTBase.C:603); the other's entry is
    // never read. CONTROL BRAE_CONTROL_SCHEME_OTHER_CLOSURE_TERMS=1: either entry sets them, as before
    const bool otherClosureTerms = schemeControlOn("BRAE_CONTROL_SCHEME_OTHER_CLOSURE_TERMS",
                                                   "div(phi,k) and div(phi,nuTilda) both set the k slots, whatever the model");
    const bool saClosure = turbulenceDivFields(caseDir).first == "nuTilda";
    const bool readsK = !saClosure || otherClosureTerms;
    const bool readsNuTilda = saClosure || otherClosureTerms;

            std::string schemesText = readFileExpanded(caseDir + "/system/fvSchemes");   // $var expanded ($turbulence)
            // Statements are ';'-terminated and each one belongs to a SUB-DICTIONARY. Both halves matter.
            //
            // Splitting on ';' (not newlines) is what stops one entry's flags leaking into the next: OF does
            // not care about layout, so "div(phi,U) upwind; div(phi,e) linearUpwind;" on one line is two
            // different schemes, and matching per LINE once gave div(phi,U) the energy equation's scheme.
            //
            // Tracking the enclosing sub-dictionary is what stops a rule firing on a statement from a
            // DIFFERENT group. The rules used to sniff keywords across a flat token stream, so any statement
            // containing "Gauss" was treated as a candidate laplacian/snGrad entry. aerofoilNACA0012 uses OF's
            // standard macro idiom:
            //     gradSchemes { limited  cellLimited Gauss linear 1;  grad(U) $limited; ... }
            //     divSchemes  { div(phi,U)  bounded Gauss linearUpwind limited; ... }
            // where "limited" is the NAME of a gradient scheme and has nothing to do with the laplacian. Both
            // statements matched `hasWord(ln, "limited")` and set ctl.nonOrth, so a case whose laplacianSchemes
            // and snGradSchemes both say `orthogonal` ran WITH non-orthogonal correction. Measured on a
            // laplacian-orthogonal case: nonOrth 0 -> 1 purely from the divSchemes line.
            struct Stmt { std::string block, text; };
            std::vector<Stmt> stmts;
            {
                std::string buf, cur;
                std::vector<std::string> stack;
                auto lastWord = [](const std::string& b)
                {
                    std::size_t e = b.size();
                    while (e > 0 && std::isspace((unsigned char)b[e-1])) --e;
                    std::size_t st = e;
                    while (st > 0 && !std::isspace((unsigned char)b[st-1]) && b[st-1] != '{' && b[st-1] != '}') --st;
                    return b.substr(st, e - st);
                };
                // a list's `{`, `}` and `;` are its tokens (dictEntries::insideList); a string's parentheses none
                const bool lists = !dictEntries::dictParensUntracked();
                // CONTROL BRAE_CONTROL_SCHEME_INNER_STATEMENTS_FILED=1: a sub-dictionary's statements filed under its block
                const bool innerFiled = schemeControlOn("BRAE_CONTROL_SCHEME_INNER_STATEMENTS_FILED",
                                                        "a sub-dictionary's statements are read as its block's");
                int paren = 0;
                bool quoted = false;
                bool closedSub = false;
                for (std::size_t q = 0; q < schemesText.size(); ++q)
                {
                    const char c = schemesText[q];
                    // a verbatim `#{ ... #}` is one token (ISstream.C:181-215): its quotes, braces and `;` are text
                    if (lists && !quoted && c == '#' && q + 1 < schemesText.size() && schemesText[q + 1] == '{')
                    {
                        const std::size_t e = schemesText.find("#}", q + 2);
                        const std::size_t end = e == std::string::npos ? schemesText.size() : e + 2;
                        buf.append(schemesText, q, end - q);
                        q = end - 1;
                        closedSub = false;
                        continue;
                    }
                    if (lists && c == '"') quoted = !quoted;
                    if (lists && !quoted && (c == '(' || (c == ')' && paren > 0))) paren += c == '(' ? 1 : -1;
                    if (paren > 0 && (c == '{' || c == '}' || c == ';')) { buf += c; continue; }
                    if (c == '{')      { stack.push_back(lastWord(buf)); buf.clear(); }
                    else if (c == '}')
                    {
                        if (!stack.empty()) stack.pop_back();
                        buf.clear();
                        closedSub = !stack.empty();
                    }
                    else if (c == ';')
                    {
                        // a block's own statements: a sub-dictionary's, and the `;` after one, are none of them
                        // (schemesLookupDetail.C:76-89 looks a scheme up by its name in the block)
                        const bool blank = buf.find_first_not_of(" \t\r\n") == std::string::npos;
                        if (innerFiled || (stack.size() <= 1 && !(closedSub && blank)))
                            stmts.push_back({stack.empty() ? std::string() : stack.front(), buf});
                        buf.clear();
                        closedSub = false;
                    }
                    else
                    {
                        buf += c;
                        closedSub = closedSub && std::isspace(static_cast<unsigned char>(c));
                    }
                }
            }
            // Each convection term and gradient the rules below read, resolved as OpenFOAM does and written back as one
            // literal statement in place of the keywords that answer it (quoted, pattern or `default`)
            std::string energy;
            {
                std::ifstream thermo(caseDir + "/constant/thermophysicalProperties");
                if (thermo)
                {
                    const FoamDict tp = readDict(caseDir + "/constant/thermophysicalProperties");
                    const FoamDict* tt = tp.subDict("thermoType");
                    energy = tt ? tt->wordOr("energy", "") : std::string();
                }
            }
            // EEqn.H:6-12 reads h's terms or e's, never both: the other form's statements set none of the energy's flags
            // CONTROL BRAE_CONTROL_SCHEME_OTHER_ENERGY_TERMS=1: either form's statements set them, the last one read winning
            const bool otherEnergyTerms = schemeControlOn("BRAE_CONTROL_SCHEME_OTHER_ENERGY_TERMS",
                                                          "the other energy form's convection terms and gradient set the energy's schemes");
            const bool readsH = energy != "sensibleInternalEnergy" || otherEnergyTerms;
            const bool readsE = energy != "sensibleEnthalpy" || otherEnergyTerms;
            if (!schemeKeysAsWritten())
            {
                std::vector<std::string> divTerms = {"div(phi,U)"};
                const auto tf = turbulenceDivFields(caseDir);
                for (const std::string& f : {tf.first, tf.second})
                    if (!f.empty()) divTerms.push_back("div(phi," + f + ")");
                // EEqn.H:6-12: div(phi,he) and the kinetic term, K beside h and Ekp beside e
                if (energy == "sensibleEnthalpy") divTerms.insert(divTerms.end(), {"div(phi,h)", "div(phi,K)"});
                if (energy == "sensibleInternalEnergy") divTerms.insert(divTerms.end(), {"div(phi,e)", "div(phi,Ekp)"});
                // Maxwell's stress transport fvm::div(alphaRhoPhi, sigma) (Maxwell.C:227)
                // CONTROL BRAE_CONTROL_SCHEME_SIGMA_UNRESOLVED=1: div(phi,sigma) left to the as-written text search
                if (laminarModelOf(caseDir) == "Maxwell"
                    && !schemeControlOn("BRAE_CONTROL_SCHEME_SIGMA_UNRESOLVED",
                                        "div(phi,sigma) is not resolved through patterns and the divSchemes default"))
                    divTerms.push_back("div(phi,sigma)");
                auto blockStatements = [&](const std::string& block)
                {
                    std::vector<std::pair<std::string, std::string>> kv;
                    for (const Stmt& st : stmts)
                    {
                        if (st.block != block) continue;
                        const auto p = fvSchemesStatementsOf(st.text);
                        if (!p.empty()) kv.push_back(p.front());
                    }
                    return kv;
                };
                // the block's statements with those that answer one of `names` (or `default`) replaced by the entries
                // resolved for them, placed where the block's first statement was
                auto rewrite = [&](const std::string& block, const std::vector<std::string>& names,
                                   const std::vector<std::pair<std::string, std::string>>& resolved)
                {
                    auto answers = [&](const std::string& kw)
                    {
                        const bool quoted = fvSchemeKeyQuoted(kw);
                        const std::string text = quoted ? kw.substr(1, kw.size() - 2) : kw;
                        for (const std::string& n : names)
                        {
                            if (text == n) return true;
                            if (!quoted) continue;
                            try
                            {
                                if (compileFoamRegex(text).match(n)) return true;
                            }
                            catch (...)
                            {
                            }
                        }
                        return false;
                    };
                    std::vector<Stmt> out;
                    bool placed = false;
                    for (const Stmt& st : stmts)
                    {
                        if (st.block != block)
                        {
                            out.push_back(st);
                            continue;
                        }
                        if (!placed)
                        {
                            for (const auto& r : resolved) out.push_back({block, r.first + " " + r.second});
                            placed = true;
                        }
                        const auto p = fvSchemesStatementsOf(st.text);
                        if (!p.empty() && answers(p.front().first)) continue;
                        out.push_back(st);
                    }
                    stmts.swap(out);
                };
                std::vector<std::string> gradNames = {"grad(U)"};
                if (energy == "sensibleEnthalpy") gradNames.push_back("grad(h)");
                if (energy == "sensibleInternalEnergy") gradNames.push_back("grad(e)");
                {
                    const auto kv = blockStatements("divSchemes");
                    std::vector<std::pair<std::string, std::string>> resolved;
                    for (const std::string& t : divTerms)
                    {
                        lookedUp("divSchemes", t);
                        // div(phi,U) takes its default below
                        const bool viaDefault = t != "div(phi,U)" && !schemeDivDefaultUntaken();
                        const FvSchemeEntry e = viaDefault ? fvSchemeLookup(kv, t) : fvSchemeEntryNamed(kv, t);
                        if (!e.found) continue;
                        resolved.emplace_back(t, e.value);
                        // the gradient a linearUpwind or LUST names (linearUpwind.H:105), resolved in gradSchemes too
                        std::istringstream in(e.value);
                        for (std::string w, prev; in >> w; prev = w)
                            if (prev.rfind("linearUpwind", 0) == 0 || prev == "LUST") gradNames.push_back(w);
                    }
                    const FvSchemeEntry d = fvSchemeEntryNamed(kv, "default");
                    if (d.found) resolved.emplace_back("default", d.value);
                    divTerms.push_back("default");
                    rewrite("divSchemes", divTerms, resolved);
                }
                {
                    const auto kv = blockStatements("gradSchemes");
                    std::vector<std::pair<std::string, std::string>> resolved;
                    std::set<std::string> seen;
                    for (const std::string& g : gradNames)
                    {
                        if (!seen.insert(g).second) continue;
                        lookedUp("gradSchemes", g);
                        const FvSchemeEntry e = fvSchemeEntryNamed(kv, g);
                        if (e.found) resolved.emplace_back(g, e.value);
                    }
                    const FvSchemeEntry d = fvSchemeEntryNamed(kv, "default");
                    if (d.found) resolved.emplace_back("default", d.value);
                    gradNames.push_back("default");
                    rewrite("gradSchemes", gradNames, resolved);
                }
            }
            refuseSchemeTermDictionaries(caseDir, merged);
            // OF looks div(phi,U) up in divSchemes and falls back to the `default` entry when it is not
            // listed (dictionary lookup with a default); `default none` is the idiom that says "there is
            // no fallback, name every scheme", and there OF itself throws. brae refused BOTH alike, which
            // turned an ordinary `default Gauss linear` case (laminar/cylinder2D) into a hard stop over a
            // scheme it implements. Resolve the default the way OF does by synthesising the statement the
            // file would have contained, so every branch below sees it as if it had been written out; the
            // refusal survives for `none` and for no default at all.
            {
                bool explicitDivU = false;
                std::string defaultDiv;
                for (const Stmt& st : stmts)
                {
                    if (st.block != "divSchemes") continue;
                    if (st.text.find("div(phi,U)") != std::string::npos) explicitDivU = true;
                    std::size_t b = st.text.find_first_not_of(" \t\n\r");
                    if (b == std::string::npos) continue;
                    if (st.text.compare(b, 7, "default") == 0
                        && (b + 7 >= st.text.size() || std::isspace((unsigned char)st.text[b + 7])))
                        defaultDiv = st.text.substr(b + 7);
                }
                const std::size_t v = defaultDiv.find_first_not_of(" \t\n\r");
                if (v != std::string::npos) defaultDiv = defaultDiv.substr(v);
                if (!explicitDivU && !defaultDiv.empty() && defaultDiv.compare(0, 4, "none") != 0)
                    stmts.push_back({"divSchemes", "div(phi,U) " + defaultDiv});
            }
            bool foundDivU = false;   // set by the div(phi,U) branch below (explicit, or resolved from `default`)
            bool warnedLeastSq = false, warnedCellMD = false;   // #14: warn-once on grad schemes brae approximates
            // The file-scope schemeHasWord above -- kept as a local name so the many call sites below
            // read unchanged, but one implementation.
            auto hasWord = [](const std::string& a, const std::string& b) { return schemeHasWord(a, b); };
            // "limitedLinear <k_>" on a div line -> twoByk = 2/max(k_,SMALL); returns 0 if the scheme is absent.
            auto limitedTwoByk = [](const std::string& s) -> scalar
            {
                const std::size_t p = s.find("limitedLinear");
                if (p == std::string::npos) return 0.0;
                scalar kc = 1.0;
                std::sscanf(s.c_str() + p + 13, "%lf", &kc);   // coefficient after "limitedLinear"
                return 2.0 / std::max(kc, (scalar)1e-30);
            };
            // the interpolation-scheme word after "Gauss" on a div(phi,*) line (OF: "[bounded] Gauss <scheme> [args]").
            auto divSchemeWord = [](const std::string& s) -> std::string
            {
                const std::size_t g = s.find("Gauss");
                if (g == std::string::npos) return std::string();
                const char* p = s.c_str() + g + 5;
                while (*p && std::isspace((unsigned char)*p)) ++p;
                std::string w;
                while (*p && !std::isspace((unsigned char)*p) && *p != ';') { w += *p; ++p; }
                return w;
            };
            // OF-faithful fail-fast (mirrors surfaceInterpolationScheme::New "Unknown discretisation scheme ... Valid
            // schemes are : (...)" + exit(FatalIOError)): throw on a scheme cf models nothing close to; warn loudly on
            // one cf only APPROXIMATES (so the route is detected, never silently covered). `ok` = exact; `approx` = warned.
            auto checkDiv = [&](
                const std::string& s,
                const DivSchemeRule& rule)
            {
                const char* field = rule.label;
                { const std::string dk = divKeyOf(s); if (!dk.empty()) divSchemesConsumed().insert(dk); }
                const std::string w = divSchemeWord(s);
                for (const std::string& o : rule.exact)
                    if (w == o) return;
                for (const std::string& o : rule.approximated)
                    if (w == o)
                    {
                        std::fprintf(stderr, "brae WARNING: div(phi,%s) 'Gauss %s' has no exact cf kernel -- run as a near-equivalent "
                                     "(NOT OF-bit-identical). Set the scheme to an exact one to avoid this.\n", field, w.c_str());
                        return;
                    }
                std::string valid;
                for (const std::string& o : rule.exact)        (valid += " ") += o;
                for (const std::string& o : rule.approximated) (valid += " ") += o;
                throw std::runtime_error(std::string("brae: unknown/unsupported div(phi,") + field +
                    ") scheme 'Gauss " + w + "'; cf supports : (" + valid + " )");
            };
            // The cellLimited coefficient of every NAMED gradSchemes entry, keyed by its name.
            //
            // OF's linearUpwind takes the gradient scheme as an ARGUMENT and looks that name up in
            // gradSchemes (linearUpwind.H: gradSchemeName_(schemeData) -> mesh.gradScheme(name)), so
            //     gradSchemes { limited cellLimited Gauss linear 1; }
            //     divSchemes  { div(phi,e) bounded Gauss linearUpwind limited; }
            // gives the energy's deferred correction a CELL-LIMITED gradient even though the case has no
            // `grad(e)` entry at all. brae keyed the limiter off `grad(e)`/`grad(h)` alone, found nothing,
            // and ran unlimited. Measured on aerofoilNACA0012: forcing OF to use an unlimited gradient
            // reproduces brae's first-iteration T[233.71, 301.64] against OF's own T[297.95, 298.01].
            std::map<std::string, scalar> gradLimitByName;
            for (const Stmt& gs : stmts)
            {
                if (gs.block != "gradSchemes") continue;
                const char* p = gs.text.c_str();
                while (*p && std::isspace((unsigned char)*p)) ++p;
                std::string key;
                while (*p && !std::isspace((unsigned char)*p)) key += *p++;
                if (key.empty()) continue;
                scalar kc = 0.0;                                     // not cellLimited -> unlimited
                if (hasWord(gs.text, "cellLimited"))
                {
                    kc = 1.0;
                    const char* c = gs.text.c_str() + gs.text.find("cellLimited") + 11;
                    while (*c && !(std::isdigit((unsigned char)*c) || *c == '.')) ++c;
                    if (std::sscanf(c, "%lf", &kc) != 1) kc = 1.0;
                }
                gradLimitByName[key] = kc;
            }
            // The cellLimited coefficient linearUpwind on THIS div statement will use: the word after
            // "linearUpwind" resolved through the table above, else the gradSchemes `default`. Returns
            // -1 when the statement is neither linearUpwind nor LUST, so a caller can keep its own fallback.
            //
            // LUST IS A linearUpwind (LUST.H: class LUST : public linearUpwind<Type>, built from the same
            // scheme data), so `Gauss LUST grad(U)` names its gradient the same way and its quarter of
            // linearUpwind's correction takes that gradSchemes entry, cellLimited included. This looked for
            // the word `linearUpwind` alone, so a LUST statement kept gradULULimitK at 0 and its correction
            // ran on the UNLIMITED gradient with nothing said. Measured by a DDES comparison on a 3-D
            // step with `grad(U) cellLimited Gauss linear 1`: brae against OpenFOAM serial U 3.7e-03 after
            // four steps, 4.1e-02 after forty; 9.4e-14 with the named gradient taken.
            // ...the NAME it reads, empty when the statement is neither linearUpwind nor LUST
            auto luGradName = [](const std::string& s) -> std::string
            {
                std::size_t p = s.find("linearUpwind");
                std::size_t len = 12;
                if (p == std::string::npos)
                {
                    p = s.find("LUST");
                    len = 4;
                }
                if (p == std::string::npos) return std::string();
                const char* c = s.c_str() + p + len;
                while (*c && (std::isalpha((unsigned char)*c)))  ++c;   // skip the V of linearUpwindV
                while (*c && std::isspace((unsigned char)*c))    ++c;
                std::string name;
                while (*c && !std::isspace((unsigned char)*c) && *c != ';') name += *c++;
                if (name.empty()) name = "default";
                return name;
            };
            auto luGradLimit = [&](const std::string& s) -> scalar
            {
                const std::string name = luGradName(s);
                if (name.empty()) return -1.0;
                const auto it = gradLimitByName.find(name);
                if (it != gradLimitByName.end()) return it->second;
                const auto d = gradLimitByName.find("default");
                return d != gradLimitByName.end() ? d->second : 0.0;
            };
            // the gradient each convection entry's linearUpwind names, for its base scheme below, set where the entry's
            // cellLimited coefficient is (luGradLimit); empty where none names one
            std::string uLUName;
            std::string kLUName;
            std::string epsLUName;
            bool sawSnGradBlock = false;
            // fvc::snGrad(p) in the SIMPLEC flux (simpleFoam pEqn.H:14, pimpleFoam pEqn.H:26, rhoSimpleFoam pcEqn.H:64) is the
            // one name these drivers take from snGradSchemes: the entry OpenFOAM resolves for it, not every statement
            std::vector<std::pair<std::string, std::string>> snGradKv;
            for (const Stmt& st : stmts)
            {
                if (st.block != "snGradSchemes") continue;
                const auto p = fvSchemesStatementsOf(st.text);
                if (!p.empty()) snGradKv.push_back(p.front());
            }
            lookedUp("snGradSchemes", "snGrad(p)");
            const FvSchemeEntry snGradP = fvSchemeLookup(snGradKv, "snGrad(p)");
            // CONTROL BRAE_CONTROL_SCHEME_SNGRAD_EVERY_STATEMENT=1: every statement sets the flags, whatever its key
            const bool snGradEvery = schemeControlOn("BRAE_CONTROL_SCHEME_SNGRAD_EVERY_STATEMENT",
                                                     "every snGradSchemes statement sets fvc::snGrad(p)'s scheme");
            std::set<std::string> lapSnGrads;
            for (const Stmt& st : stmts)
            {
                const std::string& ln = st.text;
                const bool inDiv    = (st.block == "divSchemes");
                const bool inGrad   = (st.block == "gradSchemes");
                // SEPARATE OPERATORS, SEPARATE BLOCKS. These were one `inLap` until 2026-09-15, so a
                // `corrected` in EITHER wrote ctl.nonOrth and nothing could write it back: a case with
                // `laplacianSchemes { default Gauss linear orthogonal; }` and `snGradSchemes { default
                // corrected; }` ran EVERY fvm::laplacian corrected, under the orthogonal name the file
                // asked for. See the two flag pairs in solver_controls.cuh for what each governs.
                const bool inLap    = (st.block == "laplacianSchemes");
                const bool inSnGrad = (st.block == "snGradSchemes");
                const bool inInterp = (st.block == "interpolationSchemes");
                (void)inInterp;
                if (inDiv && ln.find("div(phi,U)") != std::string::npos)
                {
                    foundDivU = true;
                    // DEShybrid takes POSITIONAL arguments -- two sub-schemes, the delta field name, then
                    // six or seven numbers (DEShybrid.H's Istream constructor). Parsed here rather than
                    // through checkDiv, whose vocabulary is single-word schemes.
                    if (hasWord(ln, "DEShybrid"))
                    {
                        ctl.desHybrid = true;
                        const std::size_t p0 = ln.find("DEShybrid") + 9;
                        // OF blends scheme1 (low dissipation) with scheme2 (upwind-biased). brae implements
                        // the pair every DES tutorial uses; anything else would silently run a different
                        // discretisation, so it is named.
                        const std::string rest = ln.substr(p0);
                        if (!hasWord(rest, "linear") || !hasWord(rest, "linearUpwind"))
                            throw std::runtime_error(
                                "brae: div(phi,U) Gauss DEShybrid blends two named schemes; brae implements "
                                "`linear` (scheme 1) with `linearUpwind` (scheme 2), which is what the "
                                "OpenFOAM DES tutorials use. This case asks for something else:\n  " + ln);
                        ctl.linearUpwind = true;   // scheme 2 supplies the gradient reconstruction
                        { const scalar g = luGradLimit(rest); if (g >= 0.0) ctl.gradULULimitK = g; }
                        { const std::string n = luGradName(rest); if (!n.empty()) uLUName = n; }
                        // the delta field's name, positionally after scheme 2 and its gradient (DEShybrid.H's Istream
                        // constructor: tScheme1_, tScheme2_, deltaName_, then the numbers). It was not read: sigma took the
                        // LES delta whatever the entry named (on surfaceMountedCube, under IDDES, a delta the driver never
                        // built where the entry says hmax; Arrhenius 6028280 localises it to this scheme)
                        {
                            std::istringstream in(rest);
                            std::vector<std::string> t;
                            for (std::string w; in >> w; )
                            {
                                t.push_back(w);
                            }
                            std::string deltaName;
                            for (std::size_t k = 0; k + 2 < t.size(); ++k)
                            {
                                if (t[k] == "linearUpwind")
                                {
                                    deltaName = t[k + 2];
                                    break;
                                }
                            }
                            if (deltaName == "delta")
                            {
                                ctl.desCoeffs.deltaField = 0;
                            }
                            else if (deltaName == "hmax")
                            {
                                ctl.desCoeffs.deltaField = 1;
                            }
                            else
                            {
                                throw std::runtime_error("brae: div(phi,U) Gauss DEShybrid names the delta field '" + deltaName
                                                         + "'; brae carries `delta` (the LES model's) and `hmax` "
                                                         "(IDDESDelta's), and refuses another rather than blend with a "
                                                         "different length scale:\n  " + ln);
                            }
                        }
                        // the numbers, in OF's read order: CDES U0 L0 sigmaMin sigmaMax OmegaLim [nutLim], and whether each
                        // is written as an integer (no '.', no exponent: OpenFOAM's tokenizer makes it a label token)
                        std::vector<scalar> num;
                        std::vector<bool> integer;
                        for (const char* c = rest.c_str(); *c; )
                        {
                            if (std::isdigit((unsigned char)*c)
                                || ((*c == '-' || *c == '.') && std::isdigit((unsigned char)c[1])))
                            {
                                char* e = nullptr;
                                num.push_back(std::strtod(c, &e));
                                const char* end = e ? e : c + 1;
                                integer.push_back(std::string(c, end).find_first_of(".eE") == std::string::npos);
                                c = end;
                            }
                            else ++c;
                        }
                        if (num.size() < 6)
                            throw std::runtime_error(
                                "brae: div(phi,U) Gauss DEShybrid needs at least six coefficients (CDES U0 L0 "
                                "sigmaMin sigmaMax OmegaLim [nutLim]); found " + std::to_string(num.size())
                                + " in:\n  " + ln);
                        DesHybridCoeffs& d = ctl.desCoeffs;
                        d.CDES = num[0]; d.U0 = num[1]; d.L0 = num[2];
                        d.sigmaMin = num[3]; d.sigmaMax = num[4]; d.OmegaLim = num[5];
                        d.nutLim = (num.size() > 6) ? num[6] : scalar(1);
                        // OpenFOAM reads the six with readScalar, which takes an integer (Scalar.C operator>>, token::number),
                        // and nutLim with readScalarOrDefault, which returns token::scalarToken(): on an integer token that is a
                        // parse error that does not stop the run, and 0 (scalar.C:43-58, tokenI.H:698-711, token.C:48-53). An
                        // integer nutLim is therefore 0 in OpenFOAM v2412, which leaves nut as it is (as 1 does): the GAM
                        // extension off. brae read 10 as 10: U 1.3e-02 off OpenFOAM on the private steps gate's DEShybrid arm
                        // (`... 1 1 10`), 6.6e-16 with `10.0` (Arrhenius 6434529, 6435823). TEST CONTROL
                        // BRAE_CONTROL_DESHYBRID_NUTLIM_AS_WRITTEN=1: an integer nutLim taken as written, as before
                        if (num.size() > 6 && integer[6] && !std::getenv("BRAE_CONTROL_DESHYBRID_NUTLIM_AS_WRITTEN"))
                        {
                            noticeDefaulted("divSchemes/div(phi,U)",
                                            "DEShybrid's nutLim is written as an integer (" + std::to_string(static_cast<long long>(num[6]))
                                            + "); OpenFOAM v2412 cannot read an integer there (readScalarOrDefault) and takes 0, "
                                            "which leaves the GAM extension off. brae takes 0 too. Write it with a decimal point "
                                            "(e.g. 10.0) for the extension.");
                            d.nutLim = scalar(0);
                        }
                        if (d.U0 <= 0 || d.L0 <= 0)
                            throw std::runtime_error("brae: DEShybrid U0 and L0 must be > 0 (OF checkValues).");
                        if (d.sigmaMin < 0 || d.sigmaMin > 1 || d.sigmaMax < 0 || d.sigmaMax > 1)
                            throw std::runtime_error("brae: DEShybrid sigmaMin/sigmaMax must lie in [0,1] (OF checkValues).");
                        continue;   // the generic single-word checks below do not apply
                    }
                    checkDiv(ln, divSchemeRule("U"));
                    if (ln.find("bounded") != std::string::npos)      ctl.bounded = true;
                    // Gauss LINEAR = central differencing: OF's `linear` scheme returns the plain
                    // geometric weights (linear.H:106), so fvmDiv builds lower=-w*phi, upper=lower+phi
                    // with w from the mesh instead of pos0(phi). divSchemeWord() returns the token right
                    // after "Gauss", so this is only true for a BARE `linear` -- "linearUpwind" and
                    // "limitedLinear" are different words and are matched by their own branches above.
                    if (divSchemeWord(ln) == "linear")               ctl.divULinear = true;
                    if (ln.find("linearUpwind") != std::string::npos) ctl.linearUpwind = true;   // linearUpwindV contains this -> upwind matrix + gradients
                    if (ln.find("linearUpwindV") != std::string::npos) ctl.linearUpwindV = true; // + OF vector direction limiter
                    if (ln.find("LUST") != std::string::npos)         ctl.lust = true;   // 0.75 linear + 0.25 linearUpwind
                    // `Gauss limitedLinearV k`: the vector (NVDVTVDV) limiter. k is the number right after
                    // the scheme word, and OF REFUSES k outside [0,1] (limitedLinearLimiter's ctor), so do
                    // the same rather than clamp -- a k of 2 is a typo, not a request.
                    if (divSchemeWord(ln) == "limitedLinearV")
                    {
                        ctl.divULimitedV = true;
                        const std::size_t w = ln.find("limitedLinearV") + 14;
                        const scalar k = std::strtod(ln.c_str() + w, nullptr);
                        if (k < 0.0 || k > 1.0)
                            throw std::runtime_error("brae: div(phi,U) limitedLinearV coefficient must lie in "
                                                     "[0,1] (OF limitedLinearLimiter):\n  " + ln);
                        ctl.divUTwoBykV = 2.0/std::max(k, scalar(1e-15));   // OF twoByk_ = 2/max(k_, SMALL)
                    }
                    { const scalar g = luGradLimit(ln); if (g >= 0.0) ctl.gradULULimitK = g; }   // linearUpwind's named grad(U)
                    { const std::string n = luGradName(ln); if (!n.empty()) uLUName = n; }
                }
                // div(phi,sigma) -- the Maxwell viscoelastic stress transport. Both Maxwell tutorials
                // write `Gauss vanAlbada`, and brae HAS that limiter, but nothing ever SET the flag that
                // switches it on: divSigmaVanAlbada was declared, defaulted false, read once in
                // correctMaxwell, and assigned nowhere. The stress equation therefore ran UNLIMITED
                // while the case asked for a TVD limiter, and neither tutorial caught it because both
                // flows are smooth enough that the limiter barely engages -- the same false comfort a
                // degenerate Bird-Carreau parameterisation gave on TJunctionArrhenius.
                //
                // Found by the coverage manifest, not by a case: `vanAlbada` appeared as a type the
                // tutorials DEMAND and brae never names in a quoted comparison, which is exactly the
                // signature of a control that is plumbed but never selected.
                // interFoam's alpha transport. Two entries, two different jobs: div(phi,alpha) carries
                // the VoF field and every tutorial limits it with vanLeer, while div(phirb,alpha) is the
                // INTERFACE COMPRESSION flux and every tutorial leaves it linear. Getting either wrong
                // changes where the interface sits, so neither is substituted silently.
                if (inDiv && ln.find("div(phi,alpha)") != std::string::npos)
                {
                    const std::string sw = divSchemeWord(ln);
                    ctl.foundDivAlpha = true;
                    if      (sw == "vanLeer")   ctl.divAlphaTwoByk = scalar(-1.0);          // kVanLeerTwoByk
                    else if (sw == "vanAlbada") ctl.divAlphaTwoByk = scalar(0.0);
                    else if (sw == "limitedLinear")
                    {
                        const scalar t = limitedTwoByk(ln);
                        ctl.divAlphaTwoByk = (t > 0.0) ? t : scalar(2.0);
                    }
                    else if (!sw.empty())
                        throw std::runtime_error(
                            "brae: div(phi,alpha) scheme 'Gauss " + sw + "' is not implemented (brae has "
                            "`vanLeer`, `vanAlbada` and `limitedLinear <k>`). This entry limits the VoF "
                            "transport itself, so running another limiter moves the interface:\n  " + ln);
                }
                if (inDiv && ln.find("div(phirb,alpha)") != std::string::npos)
                {
                    const std::string sw = divSchemeWord(ln);
                    ctl.foundDivAlphaRb = true;
                    if (sw == "linear") ctl.divAlphaRbLinear = true;
                    else if (!sw.empty())
                        throw std::runtime_error(
                            "brae: div(phirb,alpha) scheme 'Gauss " + sw + "' is not implemented (brae has "
                            "`linear`, which is what every interFoam tutorial names). This entry is the "
                            "INTERFACE COMPRESSION flux, not the transport:\n  " + ln);
                }
                if (inDiv && ln.find("div(phi,sigma)") != std::string::npos)
                {
                    const std::string sw = divSchemeWord(ln);
                    if (sw == "vanAlbada") ctl.divSigmaVanAlbada = true;
                    // the driver has upwind and vanAlbada only (device_simple_foam.cu correctMaxwell)
                    // CONTROL BRAE_CONTROL_SCHEME_SIGMA_LINEAR_RUN=1: Gauss linear accepted, and run upwind
                    else if (sw == "linear" && !schemeControlOn("BRAE_CONTROL_SCHEME_SIGMA_LINEAR_RUN",
                                                                "div(phi,sigma) Gauss linear is accepted and run upwind"))
                        throw std::runtime_error(
                            "brae: div(phi,sigma) scheme 'linear' is not implemented: the stress transport runs "
                            "`upwind` or `vanAlbada` only, and would run upwind in its place:\n  " + ln);
                    else if (!sw.empty() && sw != "linear" && sw != "upwind")
                        throw std::runtime_error(
                            "brae: div(phi,sigma) scheme '" + sw + "' is not implemented (brae has "
                            "`vanAlbada`, `linear` and `upwind`). The limiter bounds the viscoelastic "
                            "stress transport, so substituting another one solves a different "
                            "equation:\n  " + ln);
                }
                // grad(U) cellLimited Gauss linear <k> (OF cellLimitedGrad<minmod>): k is the first number after
                // "cellLimited" (the basicScheme between has no digits). 0 = unlimited. cellMDLimited not yet handled.
                if (inGrad && ln.find("grad(U)") != std::string::npos && hasWord(ln, "cellLimited"))
                {
                    ctl.gradULimitK = 1.0;
                    const char* s = ln.c_str() + ln.find("cellLimited") + 11;
                    while (*s && !(std::isdigit((unsigned char)*s) || *s == '.')) ++s;
                    scalar kc;
                    if (std::sscanf(s, "%lf", &kc) == 1) ctl.gradULimitK = kc;
                }
                // C2: the same cellLimited rule for the ENERGY gradients. Previously only grad(U) was
                // scanned. The turbulence scalars are resolved after this loop, each by its own name.
                if (inGrad && hasWord(ln, "cellLimited"))
                {
                    scalar kc = 1.0;
                    const char* c = ln.c_str() + ln.find("cellLimited") + 11;
                    while (*c && !(std::isdigit((unsigned char)*c) || *c == '.')) ++c;
                    if (std::sscanf(c, "%lf", &kc) != 1) kc = 1.0;
                    if ((readsH && ln.find("grad(h)") != std::string::npos) || (readsE && ln.find("grad(e)") != std::string::npos))
                        ctl.gradHeLimitK = kc;
                }
                // #14: brae computes gradients via Gauss linear only. These are valid ALTERNATIVE discretisations
                // (not wrong answers), so warn-once rather than fail -- the user should know brae is approximating.
                // leastSquares: every driver built on DeviceSimpleSolver -- simpleFoam, pimpleFoam and rhoSimpleFoam's
                // default path -- refuses it where its own gradients would take it (refuseDeviceDriverLeastSquares). The
                // rhoSimpleFoam OF-mirror arms, which share this parse, compute it (parseFieldGradScheme there).
                (void)warnedLeastSq;
                if (inGrad && !warnedCellMD && ln.find("cellMDLimited") != std::string::npos)
                { warnedCellMD = true; std::fprintf(stderr, "brae WARNING: grad limiter 'cellMDLimited' is not applied (runs unlimited)\n"); }
                if (std::getenv("BRAE_SCHEME_DEBUG") && ln.find("div(phi,") != std::string::npos) std::fprintf(stderr, "[scheme] %s\n", ln.c_str());
                if (inDiv && readsK && ln.find("div(phi,k)") != std::string::npos)
                {
                    checkDiv(ln, divSchemeRule("k"));
                    const scalar t = limitedTwoByk(ln);
                    if (t > 0.0) { ctl.limitedK = true; ctl.twoBykK = t; }
                    if (ln.find("linearUpwind") != std::string::npos) ctl.luK = true;
                    if (hasWord(ln, "bounded")) ctl.boundedK = true;
                    { const scalar g = luGradLimit(ln); if (g >= 0.0) ctl.gradKLULimitK = g; }   // linearUpwind's named grad(k|eps)
                    { const std::string n = luGradName(ln); if (!n.empty()) kLUName = n; }
                }
                if (inDiv && ((ln.find("div(phi,epsilon)") != std::string::npos && secondField != "omega")
                              || (ln.find("div(phi,omega)") != std::string::npos && secondField != "epsilon")))
                {
                    checkDiv(ln, divSchemeRule("epsilon|omega"));
                    const scalar t = limitedTwoByk(ln);
                    if (t > 0.0) { ctl.limitedEps = true; ctl.twoBykEps = t; }   // 2nd turb scalar (eps|omega)
                    if (ln.find("linearUpwind") != std::string::npos) ctl.luEps = true;
                    if (hasWord(ln, "bounded")) ctl.boundedEps = true;
                    // the gradient THIS entry's linearUpwind names. It went into gradKLimitK, the gradSchemes
                    // slot, under a comment that said EXPERIMENT, and omega's linearUpwind took k's.
                    { const scalar g = luGradLimit(ln); if (g >= 0.0) ctl.gradEpsLULimitK = g; }
                    { const std::string n = luGradName(ln); if (!n.empty()) epsLUName = n; }
                }
                // Energy: OF names the field "h" for sensibleEnthalpy and "e" for sensibleInternalEnergy, and the kinetic
                // term "K" or "Ekp" to match. Both forms are checked; only the case's own form sets the flags.
                if (inDiv && (ln.find("div(phi,h)") != std::string::npos || ln.find("div(phi,e)") != std::string::npos))
                    checkDiv(ln, divSchemeRule("h|e"));
                if (inDiv && ((readsH && ln.find("div(phi,h)") != std::string::npos) || (readsE && ln.find("div(phi,e)") != std::string::npos)))
                {
                    const scalar t = limitedTwoByk(ln);
                    if (t > 0.0) { ctl.limitedHe = true; ctl.twoBykHe = t; }
                    if (ln.find("linearUpwind") != std::string::npos) ctl.luHe = true;
                    if (hasWord(ln, "bounded")) ctl.boundedHe = true;
                    const scalar g = luGradLimit(ln);   // the gradient linearUpwind NAMES, not grad(e)
                    if (g >= 0.0) ctl.gradHeLimitK = g;
                }
                // The KINETIC term, named "K" alongside h and "Ekp" alongside e. Its own fvSchemes entry and
                // its own slots -- see DeviceSimpleControls::luKin for why sharing the He slots was wrong.
                if (inDiv && (ln.find("div(phi,K)") != std::string::npos || ln.find("div(phi,Ekp)") != std::string::npos))
                    checkDiv(ln, divSchemeRule("K|Ekp"));
                if (inDiv && ((readsH && ln.find("div(phi,K)") != std::string::npos) || (readsE && ln.find("div(phi,Ekp)") != std::string::npos)))
                {
                    ctl.foundKinScheme = true;
                    const scalar t = limitedTwoByk(ln);
                    if (t > 0.0) { ctl.limitedKin = true; ctl.twoBykKin = t; }
                    if (ln.find("linearUpwind") != std::string::npos) ctl.luKin = true;
                    if (hasWord(ln, "bounded")) ctl.boundedKin = true;
                    const scalar g = luGradLimit(ln);
                    if (g >= 0.0) ctl.gradKinLimitK = g;
                }
                if (inDiv && readsNuTilda && ln.find("div(phi,nuTilda)") != std::string::npos)   // SA: nuTilda uses the k-slot scheme flags
                {
                    checkDiv(ln, divSchemeRule("nuTilda"));
                    const scalar t = limitedTwoByk(ln);
                    if (t > 0.0) { ctl.limitedK = true; ctl.twoBykK = t; }
                    if (ln.find("linearUpwind") != std::string::npos) ctl.luK = true;
                    if (hasWord(ln, "bounded")) ctl.boundedK = true;   // SA: nuTilda uses the k slot
                    // ...and linearUpwind's NAMED gradient, as div(phi,k) reads it: the SA path ran it unlimited
                    { const scalar g = luGradLimit(ln); if (g >= 0.0) ctl.gradKLULimitK = g; }
                    { const std::string n = luGradName(ln); if (!n.empty()) kLUName = n; }
                }
                // One reader for both blocks, because the scheme VOCABULARY is shared -- a laplacian
                // entry builds its snGrad through the same snGradScheme<Type>::New the snGradSchemes
                // block uses (laplacianScheme.H:134-138). What differs is only which pair of flags the
                // answer lands in, which is exactly what was collapsed.
                // THREE SCHEMES, TWO FACTS: whether the correction flux is added (`corrected`) and which
                // delta coefficients the implicit half takes (`nonOrthCoeffs`). `uncorrected` shares the
                // SECOND with `corrected` -- uncorrectedSnGrad.H:113-119 and correctedSnGrad.H:108-114
                // both return mesh().nonOrthDeltaCoeffs() and differ only in corrected(); only
                // orthogonalSnGrad.H:113-119 returns deltaCoeffs(). `hasWord` is word-boundaried, so the
                // word `uncorrected` matched NEITHER test below and the flag kept its default: brae ran
                // ORTHOGONAL under the case's own name `uncorrected`, with nothing to say so.
                auto readSnGrad = [&](const std::string& ln, bool& corrected, scalar& limit,
                                      bool& nonOrthCoeffs)
                {
                    // A statement naming none of the four schemes below left both flags at their defaults and ran under the
                    // file's name: OpenFOAM's snGradScheme::New would select faceCorrected, linearFit, quadraticFit, ... and
                    // brae implements none of them. Refused by name instead (`default none` names no scheme). Scanned
                    // 2026-11-09: of 821 fvSchemes files (brae's validation and tests, every OpenFOAM v2412 tutorial) one
                    // statement names none of the four, `default no` in rhoPimpleFoam/laminar/sineWaveDamping.
                    if (!hasWord(ln, "corrected") && !hasWord(ln, "uncorrected") && !hasWord(ln, "orthogonal")
                        && !hasWord(ln, "limited") && !(hasWord(ln, "none") && ln.find("Gauss") == std::string::npos))
                        throw std::runtime_error("brae: fvSchemes `" + ln + "`: its snGrad scheme is none of corrected, uncorrected, "
                                                 "orthogonal and limited [corrected] <psi>, the ones brae implements; refused rather "
                                                 "than run under its name with the default");
                    if (hasWord(ln, "corrected")) { corrected = true; nonOrthCoeffs = true; }   // unlimited non-orth correction (psi = 1)
                    // ...and the one that takes those coefficients with NO correction flux
                    if (hasWord(ln, "uncorrected")) nonOrthCoeffs = true;
                    // `orthogonal` leaves both clear, which is the only scheme that takes deltaCoeffs()
                    // OF fv::limitedSnGrad "limited [<correctedScheme>] <psi>" (psi in [0,1]): non-orth correction
                    // capped per-face. hasWord avoids matching "unlimited" and "limitedLinear" (a div scheme); the coeff
                    // is the next numeric token after "limited" (skip an optional scheme word like "corrected").
                    if (hasWord(ln, "limited"))
                    {
                        // limitedSnGrad DERIVES from correctedSnGrad, so its coefficients are
                        // nonOrthDeltaCoeffs whatever the limiter (limitedSnGrad.H:165-172) -- including
                        // at psi = 0, where limitedSnGrad.C:48-58 makes the limiter identically zero.
                        corrected = true;
                        nonOrthCoeffs = true;
                        scalar psi = 1.0;
                        const char* c = ln.c_str() + ln.find("limited") + 7;
                        while (*c && !(std::isdigit((unsigned char)*c) || *c == '.' || *c == '-')) ++c;   // skip to the coefficient
                        if (std::sscanf(c, "%lf", &psi) == 1) limit = psi;
                        // ...which OpenFOAM refuses outside [0, 1] (limitedSnGrad.H:149-155, a FatalIOError). Read here
                        // as given, a negative one turned the pressure's correction round
                        if (psi < 0.0 || psi > 1.0)
                            throw std::runtime_error("brae: fvSchemes `" + ln + "`: limitCoeff is " + std::to_string(psi)
                                                     + " and OpenFOAM requires 0 <= limitCoeff <= 1 (limitedSnGrad.H:149-155)");
                    }
                };
                // ONE SCHEME FOR EVERY LAPLACIAN. Every laplacianSchemes statement writes the same two flags and
                // coefficient, so a named entry that differs from `default` (validation/saf_of_ortho's orthogonal
                // laplacian(DnuTildaEff,nuTilda) beside a corrected default) ran every laplacian under whichever
                // statement set the flag last, with nothing to say so. Each statement's snGrad scheme is collected and
                // more than one is refused below; `default none` names none.
                auto lapSnGradOf = [&](const std::string& ln) -> std::string
                {
                    if (hasWord(ln, "none") && ln.find("Gauss") == std::string::npos) return std::string();
                    if (hasWord(ln, "limited"))
                    {
                        bool cc = false;
                        bool nc = false;
                        scalar lim = 1.0;
                        readSnGrad(ln, cc, lim, nc);
                        return "limited " + std::to_string(lim);
                    }
                    if (hasWord(ln, "uncorrected")) return "uncorrected";
                    if (hasWord(ln, "corrected")) return "corrected";
                    if (hasWord(ln, "orthogonal")) return "orthogonal";
                    return ln.substr(ln.find_first_of(" \t") == std::string::npos ? 0 : ln.find_first_of(" \t") + 1);
                };
                // THE MOTION SOLVER'S OWN LAPLACIAN. velocityComponentLaplacian and velocityLaplacian solve
                // fvm::laplacian(..., "laplacian(diffusivity,cellMotionU)"), the displacement solvers
                // "laplacian(diffusivity,cellDisplacement)" (velocityLaplacianFvMotionSolver.C:142,
                // velocityComponentLaplacianFvMotionSolver.C:142, displacementLaplacianFvMotionSolver.C:362). No
                // equation of this driver takes that entry; the shared motion port reads it and refuses what it has
                // not ported (fvSchemesStatement). Counted here, a moving wall's `uncorrected` motion entry beside a
                // `corrected` default was refused as two schemes for the flow (job 6749113), and readSnGrad would
                // have let it set the flow's flags.
                bool ownEntryLap = false;
                if (inLap)
                {
                    std::istringstream words(ln);
                    std::string kw;
                    words >> kw;
                    std::string start;   // what every name a quoted pattern matches starts with
                    const bool quotedKw = fvSchemeKeyQuoted(kw);
                    if (quotedKw)
                    {
                        kw = kw.substr(1, kw.size() - 2);
                        // CONTROL BRAE_CONTROL_SCHEME_LAP_PATTERN_COUNTED=1: every pattern counted as the flow's
                        if (!schemeControlOn("BRAE_CONTROL_SCHEME_LAP_PATTERN_COUNTED",
                                             "every laplacianSchemes pattern is counted as the flow's"))
                            start = foamRegexLiteralStart(kw);
                    }
                    // ...and the P1 radiation model's G equation, fvm::laplacian(gammaRad, G_) (P1.C:224-231): the model
                    // looks its own entry up named-then-default (radiationP1_cpp.cu, readLaplacianScheme) and refuses what
                    // it has not ported. Counted here, a case naming `uncorrected` for G beside a `corrected` default was
                    // refused as two schemes for the flow.
                    // a pattern whose every match names the motion's or P1's diffusivity, which no flow laplacian does
                    ownEntryLap = kw == "laplacian(diffusivity,cellMotionU)"
                                  || kw == "laplacian(diffusivity,cellDisplacement)" || kw == "laplacian(gammaRad,G)"
                                  || start.rfind("laplacian(diffusivity,", 0) == 0
                                  || start.rfind("laplacian(gammaRad,", 0) == 0;
                    // ...and a literal entry naming no field of the case (`laplacian(DT,T)` with no T): no term looks
                    // it up, and OpenFOAM ignores it (schemesLookupDetail.C:76-89)
                    // CONTROL BRAE_CONTROL_SCHEME_LAP_UNUSED_COUNTED=1: such an entry counted as the flow's, as before
                    if (!ownEntryLap && kw != "default" && !quotedKw
                        && !schemeControlOn("BRAE_CONTROL_SCHEME_LAP_UNUSED_COUNTED",
                                            "a laplacianSchemes entry naming no field of the case is counted"))
                    {
                        static thread_local std::string fieldsCase;
                        static thread_local std::set<std::string> fields;
                        if (fieldsCase != caseDir)
                        {
                            fields = schemeCaseFields(caseDir);
                            fieldsCase = caseDir;
                        }
                        bool names = false;
                        const std::vector<std::string> ops = schemeKeyOperands(kw);
                        for (const std::string& o : ops)
                        {
                            names = names || fields.count(o) > 0;
                        }
                        // ...or one whose field no laplacian of these drivers solves (`laplacian(DT,T)` beside
                        // rhoSimpleFoam's T): every term's name ends in the field it solves (fvmLaplacian.C:252, :285)
                        // CONTROL BRAE_CONTROL_SCHEME_LAP_OTHER_FIELD_COUNTED=1: such an entry counted, as before
                        static const std::set<std::string> solved = {
                            "U", "p", "p_rgh", "pcorr", "Phi", "k", "omega", "epsilon", "nuTilda", "ReThetat",
                            "gammaInt", "h", "e", "he", "v2", "f", "R", "kl", "kt"};
                        if (names && !ops.empty() && !solved.count(ops.back())
                            && !schemeControlOn("BRAE_CONTROL_SCHEME_LAP_OTHER_FIELD_COUNTED",
                                                "a laplacianSchemes entry for a field no flow laplacian solves is "
                                                "counted"))
                        {
                            names = false;
                        }
                        ownEntryLap = !names;
                    }
                }
                if (inLap && !ownEntryLap)
                {
                    const std::string sg = lapSnGradOf(ln);
                    if (!sg.empty())
                        lapSnGrads.insert(sg);
                }
                if (inLap && !ownEntryLap)    readSnGrad(ln, ctl.nonOrth, ctl.nonOrthLimit, ctl.nonOrthCoeffs);
                if (inSnGrad)
                {
                    // The block IS present, so its default is the file's, not OpenFOAM's `corrected`
                    // fallback. Cleared first because the fallback is the initial value of the flag --
                    // BOTH flags, since the fallback `corrected` sets the coefficient choice too.
                    if (!sawSnGradBlock)
                    {
                        sawSnGradBlock = true;
                        ctl.snGradCorrected = false;
                        ctl.snGradNonOrthCoeffs = false;
                        ctl.snGradLimit = 1.0;
                        if (!snGradEvery && snGradP.found)
                        {
                            readSnGrad(snGradP.keyword + " " + snGradP.value, ctl.snGradCorrected, ctl.snGradLimit,
                                       ctl.snGradNonOrthCoeffs);
                        }
                    }
                    if (snGradEvery)
                    {
                        readSnGrad(ln, ctl.snGradCorrected, ctl.snGradLimit, ctl.snGradNonOrthCoeffs);
                    }
                    else
                    {
                        // every statement still names a scheme brae implements, as it is refused otherwise
                        bool corrected = false;
                        bool nonOrthCoeffs = false;
                        scalar limit = 1.0;
                        readSnGrad(ln, corrected, limit, nonOrthCoeffs);
                    }
                }
            }
            if (lapSnGrads.size() > 1)
            {
                std::string names;
                for (const std::string& n : lapSnGrads)
                    names += (names.empty() ? "`" : ", `") + n + "`";
                throw std::runtime_error("brae: fvSchemes laplacianSchemes names " + names + ": this driver takes one snGrad "
                                         "scheme for every laplacian; refused rather than run one of them under the others' names");
            }
            // grad(k) and grad(epsilon|omega), grad(nuTilda) under SpalartAllmaras: EACH FIELD'S OWN gradSchemes
            // entry, named-then-default (fvcGrad.C:143-149, schemesLookupDetail.C:76-88). OpenFOAM takes them in
            // three places: kOmegaSST's CDkOmega (kOmegaSSTBase.C:557, fvc::grad), the corrected laplacian's
            // non-orthogonal correction (correctedSnGrad.C:52-55) and limitedLinear's limiter (LimitedScheme.C:56,
            // fvc::grad of the field itself for a scalar). Looked up only where one of them is taken, as OpenFOAM
            // does. A cellLimited `default` with no named entry used to reach no closure at all.
            {
                const auto tf = turbulenceGradFields(caseDir);
                const bool sstFamily = (tf.second == "omega");
                const bool saFamily  = (tf.first == "nuTilda");
                // SpalartAllmaras's Cb2 term takes fvc::grad(nuTilda) every iteration.
                const bool usedFirst  = !tf.first.empty() && (sstFamily || saFamily || ctl.nonOrth || ctl.limitedK);
                const bool usedSecond = !tf.second.empty() && (sstFamily || ctl.nonOrth || ctl.limitedEps);
                std::string uncomputed;
                const auto gradStmts = fvSchemesStatements(caseDir, "gradSchemes");
                auto resolve = [&](const std::string& field, scalar& limitK, bool& leastSq)
                {
                    const FieldGradScheme g = parseFieldGradScheme(caseDir, field);
                    limitK = g.cellLimitK;
                    // ...and its BASE scheme through the start-up refusal's lookup (refuseDeviceDriverLeastSquares),
                    // which a quoted (regex) entry reaches too: a leastSquares entry is fitted, and limited by that
                    // same entry's coefficient (cellLimitedGrad.C:86). A Gauss one keeps the lookup above, unchanged.
                    FieldGradScheme r;
                    r.raw = resolveGradSchemeEntry(gradStmts, "grad(" + field + ")");
                    classifyGradScheme(r);
                    leastSq = gradEntryIsLeastSquares(r.raw);
                    const FieldGradScheme& c = leastSq ? r : g;
                    if (leastSq)
                    {
                        limitK = r.cellLimitK;
                    }
                    // cellLimited<cubic> and cellLimited<Venkatakrishnan> carry their own parameter first, which
                    // the coefficient scan above would read as minmod's k; and OpenFOAM refuses k outside [0, 1].
                    // A leastSquares entry the first lookup sees and the second does not is refused, not guessed at.
                    const bool otherLimiter = c.raw.find("cellLimited<") != std::string::npos;
                    if ((!c.gaussLinear && !leastSq) || (g.leastSquares && !leastSq) || !c.unsupportedLimiter.empty()
                        || otherLimiter || c.cellLimitK < 0.0 || c.cellLimitK > 1.0)
                    {
                        uncomputed += uncomputed.empty() ? "" : "; ";
                        uncomputed += "grad(" + field + ") resolves to `" + c.raw + "`";
                    }
                };
                if (usedFirst)  resolve(tf.first, ctl.gradKLimitK, ctl.gradKLeastSq);
                if (usedSecond) resolve(tf.second, ctl.gradEpsLimitK, ctl.gradEpsLeastSq);
                // A gate's CONTROL, deliberately wrong: the second scalar takes the first's entry, one slot for both.
                if (usedSecond && std::getenv("BRAE_CONTROL_TURB_GRAD_ONE_SLOT"))
                {
                    std::fprintf(stderr, "brae CONTROL: BRAE_CONTROL_TURB_GRAD_ONE_SLOT -- grad(%s) takes grad(%s)'s "
                                 "cellLimited coefficient %g in place of its own %g\n", tf.second.c_str(),
                                 tf.first.c_str(), (double)ctl.gradKLimitK, (double)ctl.gradEpsLimitK);
                    ctl.gradEpsLimitK = ctl.gradKLimitK;
                }
                // SpalartAllmaras keeps the warning it had: its closure is outside this unit, and a refusal there
                // would stop LES cases that run today on a `default leastSquares`.
                if (!uncomputed.empty() && !saFamily)
                    ctl.gradTurbUncomputed =
                        uncomputed + ". The legacy " + std::string(sstFamily ? "kOmegaSST" : "kEpsilon")
                        + " closure takes these gradients as Gauss linear or leastSquares, optionally cellLimited (minmod), for "
                        + std::string(sstFamily ? "CDkOmega, " : "") + "the corrected laplacian and limitedLinear's "
                        "limiter, and computes nothing else; running would substitute another gradient under the "
                        "case's name.";
            }
            // grad(p), grad(pcorr), grad(U) and the gradients the convection entries' linearUpwind names: the base scheme
            // each resolves to through the start-up refusal's lookup (resolveGradSchemeEntry: named, a quoted entry, else
            // `default`, schemesLookupDetail.C:76-89). Where it is leastSquares the device driver fits it (leastSquaresGrad.C)
            // and takes the cellLimited coefficient from that same entry, which also covers a grad(U) given by `default`
            // alone; a Gauss entry keeps the coefficient the statements above set.
            {
                const auto gradStmts = fvSchemesStatements(caseDir, "gradSchemes");
                auto leastSquaresEntry = [&gradStmts](const std::string& name,
                                                      bool& leastSq,
                                                      scalar& limitK)
                {
                    FieldGradScheme g;
                    g.raw = resolveGradSchemeEntry(gradStmts, name);
                    classifyGradScheme(g);
                    leastSq = gradEntryIsLeastSquares(g.raw);
                    if (leastSq)
                    {
                        limitK = g.cellLimitK;
                    }
                };
                // no coefficient slot: no site limits grad(p) or grad(pcorr), and the refusal stops a limited entry there
                ctl.gradPLeastSq = gradEntryIsLeastSquares(resolveGradSchemeEntry(gradStmts, "grad(p)"));
                ctl.gradPcorrLeastSq = gradEntryIsLeastSquares(resolveGradSchemeEntry(gradStmts, "grad(pcorr)"));
                leastSquaresEntry("grad(U)", ctl.gradULeastSq, ctl.gradULimitK);
                // A Gauss grad(U) takes its cellLimited coefficient from the entry OpenFOAM resolves too, not only from a
                // statement that spells `grad(U)`: fvc::grad(U) looks up gradSchemes `grad(U)`, then a quoted pattern,
                // then `default` (schemesLookupDetail.C:76-89). The statement scan above missed the last two, so
                // `default cellLimited Gauss linear 1` with no grad(U) entry ran the unlimited gradient. MEASURED on
                // simpleFoam pitzDaily, 20 and 50 iterations: OpenFOAM's run with the limiter given by `default` alone is
                // byte-identical to its run with `grad(U) cellLimited Gauss linear 1` named; the release build's two runs
                // differed (tests/simple_coeff_lookup_vs_openfoam.sh). CONTROL BRAE_CONTROL_GRADU_LIMIT_NAMED_ONLY=1: as
                // before.
                static const bool gradULimitNamedOnly = std::getenv("BRAE_CONTROL_GRADU_LIMIT_NAMED_ONLY") != nullptr;
                if (!ctl.gradULeastSq && !gradULimitNamedOnly)
                {
                    FieldGradScheme gu;
                    gu.raw = resolveGradSchemeEntry(gradStmts, "grad(U)");
                    classifyGradScheme(gu);
                    if (gu.gaussLinear)
                    {
                        ctl.gradULimitK = gu.cellLimitK;
                    }
                }
                if (!uLUName.empty())
                {
                    leastSquaresEntry(uLUName, ctl.gradULULeastSq, ctl.gradULULimitK);
                }
                if (!kLUName.empty())
                {
                    leastSquaresEntry(kLUName, ctl.gradKLULeastSq, ctl.gradKLULimitK);
                }
                if (!epsLUName.empty())
                {
                    leastSquaresEntry(epsLUName, ctl.gradEpsLULeastSq, ctl.gradEpsLULimitK);
                }
            }
            // The control of the least-squares gates: every gradient the case resolves to leastSquares taken as Gauss, its
            // limiter kept -- what this driver ran before the fit (tests/pimple_leastsquares_vs_openfoam.sh)
            if (std::getenv("BRAE_CONTROL_LSQ_AS_GAUSS"))
            {
                ctl.gradPLeastSq = false;
                ctl.gradPcorrLeastSq = false;
                ctl.gradULeastSq = false;
                ctl.gradULULeastSq = false;
                ctl.gradKLeastSq = false;
                ctl.gradEpsLeastSq = false;
                ctl.gradKLULeastSq = false;
                ctl.gradEpsLULeastSq = false;
            }
            // No div(phi,K|Ekp) resolved here: only under the as-written controls, which leave `default` unresolved.
            // rhoSimpleFoam refuses a case with no entry and no default by name, where OpenFOAM stops (gpuRhoSimpleFoam.cu).
            if (!ctl.foundKinScheme)
            {
                ctl.boundedKin = ctl.boundedHe;
                ctl.limitedKin = ctl.limitedHe;
                ctl.luKin      = ctl.luHe;
                ctl.twoBykKin  = ctl.twoBykHe;
                ctl.gradKinLimitK = ctl.gradHeLimitK;
            }
            // C1: interpolationSchemes was never parsed at all -- zero hits in src/. brae interpolates
            // linearly everywhere, which IS OF's default, so a `default linear` case was right by accident.
            // Anything else silently ran linear instead, which is a different discretisation, so it is
            // refused rather than noticed (the project rule: notice when brae does LESS than asked,
            // throw when the answer would be WRONG).
            // CONTROL BRAE_CONTROL_SCHEME_INTERP_NAMED_NOTICED=1: an unquoted `default` alone refused, the rest noticed
            const bool interpNamedNoticed = schemeControlOn("BRAE_CONTROL_SCHEME_INTERP_NAMED_NOTICED",
                                                            "only an unquoted interpolationSchemes default is refused");
            // CONTROL BRAE_CONTROL_SCHEME_INTERP_EVERY_ENTRY=1: every entry that is not linear refused, whatever it answers
            const bool interpEvery = schemeControlOn("BRAE_CONTROL_SCHEME_INTERP_EVERY_ENTRY",
                                                     "every interpolationSchemes entry that is not linear is refused");
            std::vector<std::pair<std::string, std::string>> interpKv;
            for (const Stmt& st : stmts)
            {
                if (st.block != "interpolationSchemes") continue;
                const auto kv = fvSchemesStatementsOf(st.text);
                if (kv.empty()) continue;
                interpKv.push_back(kv.front());
                const std::string& key = kv.front().first;
                if (interpNamedNoticed)
                {
                    const std::string scheme = kv.front().second.substr(0, kv.front().second.find(' '));
                    if (scheme == "linear") continue;
                    if (key == "default")
                        throw std::runtime_error(
                            "brae: interpolationSchemes default is '" + scheme + "'; brae interpolates linearly "
                            "and would silently run 'linear' instead. Set it to linear, or use a case that does.");
                    noticeIgnored("interpolationSchemes",
                                  key + " " + scheme + " -- brae interpolates linearly; only the `default` entry is enforced");
                }
            }
            const auto interpRefusal = [](const std::string& keyword, const std::string& value, const std::string& why)
            {
                return std::runtime_error("brae: interpolationSchemes `" + keyword + " " + value + "` " + why
                                          + "; brae interpolates every face value linearly. Refused rather than run "
                                            "linear in its place.");
            };
            if (!interpNamedNoticed)
            {
                // fvc::flux(HbyA) and fvc::interpolate take their own name's entry before the default (fvcFlux.C:41,
                // surfaceInterpolate.C:256): OpenFOAM's simpleFoam under `flux(HbyA) cubic` is 1.5e-03 from its linear run
                const FvSchemeEntry d = fvSchemeEntryNamed(interpKv, "default");
                if (d.found && d.value != "linear" && d.value.rfind("none", 0) != 0)
                    throw interpRefusal(d.keyword, d.value, "is the default, which every name without an entry takes "
                                                            "(schemesLookupDetail.C:76-89)");
                const InterpolatedNames reached = interpolatedSchemeNames(caseDir);
                for (const std::string& n : reached.names)
                {
                    const FvSchemeEntry e = fvSchemeLookup(interpKv, n);
                    if (e.found && e.value != "linear")
                        throw interpRefusal(e.keyword, e.value, "answers `" + n + "`, which this solver interpolates");
                }
                for (const auto& s : interpKv)
                {
                    if (s.second == "linear" || s.first == "default") continue;
                    const bool quoted = fvSchemeKeyQuoted(s.first);
                    const std::string text = quoted ? s.first.substr(1, s.first.size() - 2) : s.first;
                    bool ddtCorr = false;
                    for (const std::string& p : reached.ddtCorrPrefixes)
                        ddtCorr = ddtCorr || text.rfind(p, 0) == 0
                               || (quoted && reached.ddtCorrPatterns && foamRegexMayStartWith(text, p));
                    if (interpEvery || ddtCorr)
                        throw interpRefusal(s.first, s.second,
                                            interpEvery ? "is not linear"
                                                        : "may answer one of ddtCorr's interpolations, whose names "
                                                          "follow the time step or psi");
                    noticeIgnored("interpolationSchemes", s.first + " " + s.second + " -- no name this solver interpolates "
                                                          "takes it, as in OpenFOAM's run");
                }
            }
            // The explicit stress (nu under Maxwell, rho in front when compressible) and Maxwell's div((nuM*grad(U))) and
            // div(sigma) (linearViscousStress.C:114, Maxwell.C:157-162): every driver here forms them Gauss linear
            {
                const bool maxwell = laminarModelOf(caseDir) == "Maxwell";
                const std::string nu = maxwell ? "nu" : "nuEff";
                const bool compressible = static_cast<bool>(std::ifstream(caseDir + "/constant/thermophysicalProperties"));
                std::vector<std::pair<std::string, bool>> keys = {
                    {compressible ? "div(((rho*" + nu + ")*dev2(T(grad(U)))))" : "div((" + nu + "*dev2(T(grad(U)))))", false}};
                if (maxwell)
                {
                    keys.emplace_back(compressible ? "div(((rho*nuM)*grad(U)))" : "div((nuM*grad(U)))", true);
                    keys.emplace_back(compressible ? "div((rho*sigma))" : "div(sigma)", true);
                }
                const auto divs = fvSchemesStatementsMerged(caseDir, "divSchemes");
                for (const auto& k : keys)
                {
                    const FvSchemeEntry e = fvSchemeLookup(divs, k.first);
                    // CONTROL BRAE_CONTROL_SCHEME_STRESS_UNREAD=1: the entry not read, the stress run Gauss linear whatever it says
                    // CONTROL BRAE_CONTROL_SCHEME_MAXWELL_DIVS_UNREAD=1: the same for Maxwell's nuM and sigma divergences
                    const bool unread = k.second ? schemeControlOn("BRAE_CONTROL_SCHEME_MAXWELL_DIVS_UNREAD",
                                                                   "Maxwell's div((nuM*grad(U))) and div(sigma) entries are "
                                                                   "not read")
                                                 : schemeControlOn("BRAE_CONTROL_SCHEME_STRESS_UNREAD",
                                                                   "the explicit stress's divSchemes entry is not read");
                    if (e.found && e.value != "Gauss linear" && !unread)
                        throw std::runtime_error(
                            "brae: fvSchemes divSchemes resolves `" + k.first + "` to `" + e.value + "` (" + e.keyword
                            + "). This driver forms the explicit viscous stress `Gauss linear` and has no other scheme for "
                              "it; refused rather than run linear under that entry.");
                }
            }
            if (!schemesText.empty() && !foundDivU)
                throw std::runtime_error("fvSchemes: no div(phi,U) scheme, and the divSchemes `default` is"
                    " `none` or absent -- so there is nothing to resolve it to, exactly as OpenFOAM would"
                    " report. Add e.g. 'div(phi,U)  bounded Gauss linearUpwind grad(U);'.");

            // What brae CONCLUDED, not what the file said. BRAE_SCHEME_DEBUG used to echo the raw input
            // line -- which is exactly the thing that was ambiguous: a one-line divSchemes looked correct
            // in that echo while the flags leaked between entries, and div(phi,U) silently picked up the
            // energy scheme. A measurement that never states which group its input landed in cannot tell
            // "hypothesis wrong" from "input misread", and I read one as the other.
            if (std::getenv("BRAE_SCHEME_DEBUG"))
            {
                auto sname = [](bool lu, bool lim) { return lu ? "linearUpwind" : (lim ? "limitedLinear" : "upwind"); };
                std::fprintf(stderr,
                    "[scheme] RESOLVED  div(phi,U)=%s%s  div(phi,k|omega)=%s  div(phi,h|e)=%s  "
                    "div(phi,K|Ekp)=%s%s  nonOrth=%d gradLimit(U=%g,k=%g,epsilon|omega=%g,h|e=%g) "
                    "linearUpwindGradLimit(k=%g,epsilon|omega=%g)\n",
                    ctl.linearUpwind ? "linearUpwind" : "upwind", ctl.linearUpwindV ? "V" : "",
                    sname(ctl.luK, ctl.limitedK), sname(ctl.luHe, ctl.limitedHe),
                    sname(ctl.luKin, ctl.limitedKin), ctl.foundKinScheme ? "" : "(inherited)",
                    (int)ctl.nonOrth, ctl.gradULimitK, ctl.gradKLimitK, ctl.gradEpsLimitK, ctl.gradHeLimitK,
                    ctl.gradKLULimitK, ctl.gradEpsLULimitK);
            }
}

}  // namespace brae
