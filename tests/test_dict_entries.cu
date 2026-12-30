// Repeated keywords and the inputMode directives in system/fvSchemes and system/fvSolution, as OpenFOAM v2412 reads them,
// through the resolver (resolveDictEntries) and every reader that takes the two files: the text readers (readFileExpanded,
// readFvSchemesText and the scheme parsers over it, the pimpleFoam ddt reader) and the dictionary reader (readDict).
// No GPU, no OpenFOAM.
//
// The reference is OpenFOAM's own `foamDictionary -expand` of each probe below (and `-entry` for the pattern lookups):
// a repeated block merged into the first, recursively, a repeated keyword replaced where the first stood (entryIO.C:345-
// 372, dictionary.C:632-708, :806-848); #inputMode overwrite, protect, warn and error and the one-entry #default, #merge,
// #overwrite, #warn and #error (inputMode.C); #remove (removeEntry.C); an #include read where it stands, its #inputMode
// kept after it. Under warn the read stops at the repeat, the rest of the file dropped (dictionary.C:700-707); a repeat
// inside a sub-dictionary stops OpenFOAM at that sub-dictionary's `}` (entryIO.C:152-158). A dimension set's `0]` is a
// number and a bracket (ISstream.C:711-790). Refused by name: a `$` reference OpenFOAM resolves otherwise (to an entry
// written twice, written after it, in another instance of a repeated block, in no open dictionary, dropped by an
// earlier #remove), a block substituted with a directive or under #inputMode overwrite, a warn stop in a file that
// #includes another, and a form the resolver does not follow in a file that repeats a keyword. A substituted block's
// entries are the ones OpenFOAM read where it is written, and a one-entry mode is spent on a `$name;` adding nothing.
// `${_${FOAM_EXECUTABLE}}` is read with the solver's name (entryIO.C:222-236), `${/name}` and `$:name` name the top
// level's entry (dictionarySearch.C:185-193, 335-347).
//
// CONTROL: the binary re-runs itself with BRAE_CONTROL_DICT_ENTRIES_AS_WRITTEN=1 (the files as before: repeats left in
// place, the text readers' #include unexpanded) and requires every check marked `resolves` red there; a check tagged with
// a control of its own (checkTagged) re-runs under that control and must be red there too.
#include "foam_dict.cuh"
#include "scheme_parse.cuh"
#include "pimple_controls.cuh"
#include "solver_dispatch.cuh"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <tuple>
#include <functional>
#include <map>
#include <string>
#include <vector>

using namespace brae;

namespace {

int checks = 0;
int failures = 0;
int resolving = 0;
int resolvingRed = 0;
std::string dir;

void check(
    bool ok,
    bool resolves,
    const std::string& what)
{
    ++checks;
    resolving += resolves ? 1 : 0;
    if (!ok)
    {
        ++failures;
        resolvingRed += resolves ? 1 : 0;
    }
    std::printf("%s %s%s\n", ok ? "ok  " : "FAIL", what.c_str(), resolves ? "" : " (guard)");
}

// checks a control of their own turns red: counted per control, all required red when the binary re-runs under it
std::map<std::string, std::pair<int, int>> tagged;

void checkTagged(
    bool ok,
    const std::string& control,
    const std::string& what)
{
    check(ok, false, what + " [" + control + "]");
    auto& t = tagged[control];
    ++t.first;
    t.second += ok ? 0 : 1;
}

void guardedTagged(
    const std::string& what,
    const std::string& control,
    const std::function<bool()>& body)
{
    bool ok = false;
    try
    {
        ok = body();
    }
    catch (const std::exception& e)
    {
        std::printf("     (%s threw: %s)\n", what.c_str(), e.what());
    }
    checkTagged(ok, control, what);
}

void guarded(
    const std::string& what,
    bool resolves,
    const std::function<bool()>& body)
{
    bool ok = false;
    try
    {
        ok = body();
    }
    catch (const std::exception& e)
    {
        std::printf("     (%s threw: %s)\n", what.c_str(), e.what());
    }
    check(ok, resolves, what);
}

const std::string HEAD = "FoamFile { version 2.0; format ascii; class dictionary; object fvSchemes; }\n";

// every entry as `scope/key value`, a sub-dictionary as `scope/key/`, in the text's order; FoamFile's left out
std::vector<std::string> listing(
    const std::string& text,
    bool header = false)
{
    const std::vector<dictEntries::Token> t = dictEntries::tokens(text);
    std::vector<std::string> out;
    std::vector<std::string> scope;
    auto path = [&](const std::string& k)
    {
        std::string p;
        for (const std::string& s : scope)
        {
            p += s + "/";
        }
        return p + k;
    };
    for (std::size_t i = 0; i < t.size(); )
    {
        const std::string& w = t[i].text;
        if (w == "}")
        {
            if (!scope.empty())
            {
                scope.pop_back();
            }
            ++i;
            continue;
        }
        if (w == ";")
        {
            ++i;
            continue;
        }
        if (i + 1 < t.size() && t[i + 1].text == "{")
        {
            out.push_back(path(w) + "/");
            scope.push_back(w);
            i += 2;
            continue;
        }
        std::string v;
        for (++i; i < t.size() && t[i].text != ";" && t[i].text != "}"; ++i)
        {
            v += (v.empty() ? "" : " ") + t[i].text;
        }
        out.push_back(path(w) + (v.empty() ? "" : " " + v));
    }
    if (!header)
    {
        std::vector<std::string> kept;
        for (const std::string& l : out)
        {
            if (l.rfind("FoamFile", 0) != 0)
            {
                kept.push_back(l);
            }
        }
        return kept;
    }
    return out;
}

bool same(
    const std::vector<std::string>& got,
    const std::vector<std::string>& want)
{
    if (got == want)
    {
        return true;
    }
    std::printf("     got:");
    for (const std::string& l : got)
    {
        std::printf(" [%s]", l.c_str());
    }
    std::printf("\n     want:");
    for (const std::string& l : want)
    {
        std::printf(" [%s]", l.c_str());
    }
    std::printf("\n");
    return false;
}

void probe(
    const std::string& name,
    const std::string& body,
    const std::vector<std::string>& want,
    bool header = false)
{
    guarded(name + ": entries as foamDictionary -expand gives them", true, [&]()
    {
        return same(listing(resolveDictEntries(HEAD + body, name), header), want);
    });
}

// whether `run` throws a message holding `message`
bool throwsWith(
    const std::string& name,
    const std::function<void()>& run,
    const std::string& message)
{
    try
    {
        run();
    }
    catch (const std::exception& e)
    {
        std::printf("     (%s: %s)\n", name.c_str(), e.what());
        return std::string(e.what()).find(message) != std::string::npos;
    }
    return false;
}

void stops(
    const std::string& name,
    const std::string& body,
    const std::string& message)
{
    const bool said = throwsWith(name, [&]() { resolveDictEntries(HEAD + body, name); }, message);
    check(said, true, name + ": stops with OpenFOAM's `" + message + "`");
}

void refused(
    const std::string& name,
    const std::function<void()>& run,
    const std::string& message)
{
    check(throwsWith(name, run, message), true, name + ": refused, naming `" + message + "`");
}

void write(
    const std::string& path,
    const std::string& text)
{
    std::system(("mkdir -p '" + path.substr(0, path.find_last_of('/')) + "'").c_str());
    std::ofstream(path) << text;
}

// a case directory holding system/<file> (and any further system files)
std::string caseWith(
    const std::string& name,
    const std::vector<std::pair<std::string, std::string>>& files)
{
    const std::string c = dir + "/" + name;
    for (const auto& f : files)
    {
        write(c + "/system/" + f.first, f.second);
    }
    return c;
}

// the bc_rows fixture's steady fvSchemes (tests/bc_rows/fixtures.py)
const std::string SCHEMES =
    HEAD
    + "ddtSchemes { default steadyState; }\n"
      "gradSchemes { default Gauss linear; }\n"
      "divSchemes\n{\n    default none;\n    div(phi,U) bounded Gauss linearUpwind grad(U);\n"
      "    div(phi,k) bounded Gauss upwind;\n    div(phi,omega) bounded Gauss upwind;\n"
      "    div((nuEff*dev2(T(grad(U))))) Gauss linear;\n}\n"
      "laplacianSchemes { default Gauss linear corrected; }\n"
      "interpolationSchemes\n{\n    default linear;\n}\n"
      "snGradSchemes { default corrected; }\n"
      "wallDist { method meshWave; }\n";

const std::string SOLUTION =
    "FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }\n"
    "solvers\n{\n"
    "    \"(p|pFinal)\" { solver GAMG; smoother GaussSeidel; tolerance 1e-12; relTol 0; maxIter 5000; }\n"
    "    \"(U|k|omega|epsilon)(|Final)\" { solver smoothSolver; smoother symGaussSeidel; nSweeps 1; tolerance 1e-13; "
    "relTol 0; maxIter 5000; }\n}\n"
    "SIMPLE { nNonOrthogonalCorrectors 0; consistent yes; pRefCell 0; pRefValue 0; }\n"
    "relaxationFactors { equations { U 0.9; \".*\" 0.9; } }\n";

void dictionaryLegs()
{
    probe("p01 repeated block",
          "divSchemes { default none; div(phi,U) A; div(phi,k) B; }\ngradSchemes { default Gauss linear; }\n"
          "divSchemes { div(phi,U) C; div(phi,e) D; }\n",
          {"divSchemes/", "divSchemes/default none", "divSchemes/div(phi,U) C", "divSchemes/div(phi,k) B",
           "divSchemes/div(phi,e) D", "gradSchemes/", "gradSchemes/default Gauss linear"});
    probe("p02 repeated keyword", "divSchemes { div(phi,U) A; div(phi,k) B; div(phi,U) C; }\n",
          {"divSchemes/", "divSchemes/div(phi,U) C", "divSchemes/div(phi,k) B"});
    probe("p03 #inputMode overwrite",
          "divSchemes { div(phi,U) A; div(phi,k) B; }\n#inputMode overwrite\ndivSchemes { div(phi,U) C; }\n"
          "gradSchemes { default X; default Y; }\n",
          {"divSchemes/", "divSchemes/div(phi,U) C", "gradSchemes/", "gradSchemes/default Y"});
    probe("p04 #inputMode protect",
          "divSchemes { div(phi,U) A; div(phi,k) B; }\n#inputMode protect\ndivSchemes { div(phi,U) C; div(phi,e) D; }\n"
          "gradSchemes { default X; default Y; }\n",
          {"divSchemes/", "divSchemes/div(phi,U) A", "divSchemes/div(phi,k) B", "gradSchemes/", "gradSchemes/default X"});
    probe("p05 #inputMode warn", "divSchemes { div(phi,U) A; }\n#inputMode warn\ndivSchemes { div(phi,U) C; }\n",
          {"divSchemes/", "divSchemes/div(phi,U) A"});
    stops("p06 #inputMode error", "divSchemes { div(phi,U) A; }\n#inputMode error\ndivSchemes { div(phi,U) C; }\n",
          "duplicate entry: divSchemes");
    stops("p06b #inputMode error, a keyword",
          "divSchemes { div(phi,U) A; }\n#inputMode error\ngradSchemes { default X; default Y; }\n",
          "duplicate entry: default");
    probe("p07 #inputMode merge",
          "divSchemes { div(phi,U) A; div(phi,k) B; }\n#inputMode overwrite\n#inputMode merge\ndivSchemes { div(phi,U) C; }\n",
          {"divSchemes/", "divSchemes/div(phi,U) C", "divSchemes/div(phi,k) B"});
    probe("p07b #inputMode default",
          "divSchemes { div(phi,U) A; div(phi,k) B; }\n#inputMode protect\n#inputMode default\ndivSchemes { div(phi,U) C; }\n",
          {"divSchemes/", "divSchemes/div(phi,U) C", "divSchemes/div(phi,k) B"});
    // #warn's repeat stops the read: interpolationSchemes, after it, is not in OpenFOAM's dictionary
    probe("p08 #overwrite #default #merge #warn",
          "divSchemes { div(phi,U) A; div(phi,k) B; }\n#overwrite divSchemes { div(phi,U) C; }\n"
          "gradSchemes { default X; }\n#default gradSchemes { default Y; grad(U) Z; }\n"
          "laplacianSchemes { default L1; }\n#merge laplacianSchemes { laplacian(nu,U) L2; }\n"
          "snGradSchemes { default S1; }\n#warn snGradSchemes { default S2; }\ninterpolationSchemes { default I1; }\n",
          {"divSchemes/", "divSchemes/div(phi,U) C", "gradSchemes/", "gradSchemes/default X", "laplacianSchemes/",
           "laplacianSchemes/default L1", "laplacianSchemes/laplacian(nu,U) L2", "snGradSchemes/",
           "snGradSchemes/default S1"});
    stops("p08b #error", "divSchemes { div(phi,U) A; }\n#error divSchemes { div(phi,U) C; }\n",
          "duplicate entry: divSchemes");
    probe("p10 nested merge",
          "relaxationFactors { equations { U 0.9; \".*\" 0.9; } fields { p 0.3; } }\n"
          "relaxationFactors { equations { U 0.7; } }\n",
          {"relaxationFactors/", "relaxationFactors/equations/", "relaxationFactors/equations/U 0.7",
           "relaxationFactors/equations/\".*\" 0.9", "relaxationFactors/fields/", "relaxationFactors/fields/p 0.3"});
    probe("p11 solvers merged",
          "solvers { p { solver GAMG; smoother GaussSeidel; tolerance 1e-6; relTol 0.01; } \"(U|k)\" { solver "
          "smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0; } }\nsolvers { p { tolerance 1e-8; } }\n",
          {"solvers/", "solvers/p/", "solvers/p/solver GAMG", "solvers/p/smoother GaussSeidel", "solvers/p/tolerance 1e-8",
           "solvers/p/relTol 0.01", "solvers/\"(U|k)\"/", "solvers/\"(U|k)\"/solver smoothSolver",
           "solvers/\"(U|k)\"/smoother symGaussSeidel", "solvers/\"(U|k)\"/tolerance 1e-8", "solvers/\"(U|k)\"/relTol 0"});
    probe("p11b overwrite nested",
          "solvers { p { solver GAMG; tolerance 1e-6; relTol 0.01; } U { solver PBiCGStab; } }\n#inputMode overwrite\n"
          "solvers { p { tolerance 1e-8; } }\n",
          {"solvers/", "solvers/p/", "solvers/p/tolerance 1e-8"});
    probe("p12 a dictionary replaced by a value and back",
          "wallDist { method meshWave; }\nwallDist none;\nfluxRequired p;\nfluxRequired { p; }\n",
          {"wallDist none", "fluxRequired/", "fluxRequired/p"});
    probe("p14 #inputMode inside a block, kept after it",
          "divSchemes { div(phi,U) A; }\ngradSchemes { #inputMode protect\ndefault G1; default G2; }\n"
          "divSchemes { div(phi,U) C; }\n",
          {"divSchemes/", "divSchemes/div(phi,U) A", "gradSchemes/", "gradSchemes/default G1"});
    probe("p15 FoamFile protected",
          "FoamFile { version 2.0; format ascii; class dictionary; object other; }\ndivSchemes { div(phi,U) A; }\n",
          {"FoamFile/", "FoamFile/version 2.0", "FoamFile/format ascii", "FoamFile/class dictionary",
           "FoamFile/object fvSchemes", "divSchemes/", "divSchemes/div(phi,U) A"}, true);
    probe("p16 #remove",
          "divSchemes { div(phi,U) A; div(phi,k) B; }\ngradSchemes { default G; }\n#remove divSchemes\n"
          "divSchemes { div(phi,U) C; }\n",
          {"gradSchemes/", "gradSchemes/default G", "divSchemes/", "divSchemes/div(phi,U) C"});
    probe("p19 a discarded block's directive not run",
          "divSchemes { div(phi,U) A; }\n#inputMode protect\ndivSchemes { #inputMode overwrite\ndiv(phi,U) C; }\n"
          "gradSchemes { default G1; }\ngradSchemes { default G2; }\n",
          {"divSchemes/", "divSchemes/div(phi,U) A", "gradSchemes/", "gradSchemes/default G1"});
    probe("p20 an unknown #inputMode is merge",
          "divSchemes { div(phi,U) A; }\n#inputMode protect\n#inputMode bogus\ndivSchemes { div(phi,U) C; }\n",
          {"divSchemes/", "divSchemes/div(phi,U) C"});
    probe("p21 dimension sets before a repeated block",
          "SIMPLE { nNonOrthogonalCorrectors 0; rhoMin rhoMin [1 -3 0 0 0 0 0] 0.5; nuMax nuMax [m^2 s^-1] 1; }\n"
          "relaxationFactors { equations { U 0.9; \".*\" 0.9; } }\nrelaxationFactors { equations { U 0.5; } }\n",
          {"SIMPLE/", "SIMPLE/nNonOrthogonalCorrectors 0", "SIMPLE/rhoMin rhoMin [ 1 -3 0 0 0 0 0 ] 0.5",
           "SIMPLE/nuMax nuMax [ m^2 s^-1 ] 1", "relaxationFactors/", "relaxationFactors/equations/",
           "relaxationFactors/equations/U 0.5", "relaxationFactors/equations/\".*\" 0.9"});
    // the rest of gradSchemes goes to the top level under warn, and its `}` stops OpenFOAM there
    stops("p22 #inputMode warn on a repeat inside a block",
          "divSchemes { div(phi,U) A; }\n#inputMode warn\ngradSchemes { default X; default Y; grad(U) Z; }\n"
          "laplacianSchemes { default L; }\n",
          "Unexpected '}' while reading dictionary entry");
    // OpenFOAM's #remove word ends at the `/`: it removes relaxationFactors, then stops at the `/`
    refused("p25 `#remove a/b`, unquoted",
            [&]()
            {
                resolveDictEntries(HEAD + "relaxationFactors { equations { U 0.9; } fields { p 0.3; } }\n"
                                          "relaxationFactors { equations { U 0.5; } }\n#remove relaxationFactors/fields\n",
                                   "p25");
            },
            "`#remove relaxationFactors/fields`: OpenFOAM reads the word before the `/`");
    // quoted, it is a pattern on this level's keywords (wordRe.C:73-78), here matching none
    probe("p25b `#remove \"a/b\"`, quoted",
          "relaxationFactors { equations { U 0.9; } fields { p 0.3; } }\nrelaxationFactors { equations { U 0.5; } }\n"
          "#remove \"relaxationFactors/fields\"\n",
          {"relaxationFactors/", "relaxationFactors/equations/", "relaxationFactors/equations/U 0.5",
           "relaxationFactors/fields/", "relaxationFactors/fields/p 0.3"});
    guarded("a file with no repeat or directive is left byte for byte", false, [&]()
    {
        return resolveDictEntries(SCHEMES, "fvSchemes") == SCHEMES && resolveDictEntries(SOLUTION, "fvSolution") == SOLUTION;
    });
}

// the pattern lookups through readDict, against foamDictionary -entry; a replaced pattern as the solver's copy holds it
// (solution.C:71-78, dictionary.C:875-892), its place kept and the last listed tried first
void lookupLegs()
{
    const std::string f13 = caseWith("p13", {{"fvSolution", HEAD
        + "relaxationFactors { equations { \".*\" 0.5; \"U.*\" 0.6; \".*\" 0.7; } }\n"
          "solvers { \".*\" { solver A; } \"U.*\" { solver B; } \".*\" { solver C; tolerance 1; } }\n"
          "other { \"U\" 0.5; U 0.6; k 0.1; \"k\" 0.2; }\n"}});
    guarded("p13 a pattern replaced keeps its place (equations/U 0.6, equations/k 0.7)", false, [&]()
    {
        const FoamDict d = readDict(f13 + "/system/fvSolution");
        const FoamDict* eq = d.subDict("relaxationFactors")->subDict("equations");
        return eq->scalarOr("U", -1) == 0.6 && eq->scalarOr("k", -1) == 0.7;
    });
    guarded("p13b a pattern dictionary merged keeps its place (solvers/U: B, solvers/p: C)", false, [&]()
    {
        const FoamDict d = readDict(f13 + "/system/fvSolution");
        const FoamDict* s = d.subDict("solvers");
        return s->subDict("U")->wordOr("solver", "") == "B" && s->subDict("p")->wordOr("solver", "") == "C";
    });
    guarded("p17 a quoted and a bare keyword are one entry (U 0.6, k 0.2)", false, [&]()
    {
        const FoamDict d = readDict(f13 + "/system/fvSolution");
        const FoamDict* o = d.subDict("other");
        return o->scalarOr("U", -1) == 0.6 && o->scalarOr("k", -1) == 0.2;
    });
}

// the readers a run takes the two files through
void readerLegs()
{
    const std::string inc = caseWith("p09", {
        {"fvSchemes", HEAD + "divSchemes { default none; div(phi,U) A; div(phi,k) B; }\n#include \"p09_extra\"\n"
                             "gradSchemes { default G; }\n"},
        {"p09_extra", "divSchemes { div(phi,U) C; div(phi,e) D; }\n"}});
    guarded("p09 an #include repeating a block, for the text readers", true, [&]()
    {
        return same(listing(readFileExpanded(inc + "/system/fvSchemes")),
                    {"divSchemes/", "divSchemes/default none", "divSchemes/div(phi,U) C", "divSchemes/div(phi,k) B",
                     "divSchemes/div(phi,e) D", "gradSchemes/", "gradSchemes/default G"})
            && fvSchemesStatement(inc, "divSchemes", "div(phi,U)") == "C";
    });
    const std::string incMode = caseWith("p09b", {
        {"fvSchemes", HEAD + "divSchemes { div(phi,U) A; }\n#include \"p09b_extra\"\ngradSchemes { default G1; }\n"
                             "gradSchemes { default G2; }\n"},
        {"p09b_extra", "#inputMode protect\ndivSchemes { div(phi,U) C; }\n"}});
    guarded("p09b an #inputMode set in an #include holds after it", true, [&]()
    {
        return same(listing(readFileExpanded(incMode + "/system/fvSchemes")),
                    {"divSchemes/", "divSchemes/div(phi,U) A", "gradSchemes/", "gradSchemes/default G1"});
    });
    const std::string blockU = caseWith("divBlock", {{"fvSchemes", SCHEMES
        + "divSchemes { div(phi,U) bounded Gauss upwind; }\n"}});
    guarded("parseFvSchemesControls: a repeated divSchemes' div(phi,U) upwind", true, [&]()
    {
        DeviceSimpleControls ctl;
        parseFvSchemesControls(blockU, ctl);
        return !ctl.linearUpwind && ctl.bounded;
    });
    const std::string blockK = caseWith("divBlockK", {{"fvSchemes", SCHEMES
        + "divSchemes { div(phi,k) bounded Gauss limitedLinear 1; }\n"}});
    guarded("parseFieldDivScheme: a repeated divSchemes' div(phi,k) limitedLinear 1", true, [&]()
    {
        const FieldDivScheme k = parseFieldDivScheme(blockK, "k");
        return k.limited && k.bounded && k.coeff == 1.0;
    });
    const std::string blockGrad = caseWith("gradBlock", {{"fvSchemes", SCHEMES
        + "gradSchemes { grad(U) cellLimited Gauss linear 1; }\n"}});
    guarded("fvSchemesStatements: a repeated gradSchemes' grad(U)", true, [&]()
    {
        return resolveGradSchemeEntry(fvSchemesStatements(blockGrad, "gradSchemes"), "grad(U)") == "cellLimited Gauss linear 1";
    });
    const std::string blockDdt = caseWith("ddtBlock", {{"fvSchemes", SCHEMES + "ddtSchemes { default backward; }\n"}});
    guarded("parsePimpleDdtScheme: a repeated ddtSchemes' backward", true, [&]()
    {
        scalar oc = 0;
        return parsePimpleDdtScheme(blockDdt + "/system/fvSchemes", oc) == DdtScheme::backward;
    });
    const std::string key = caseWith("divKey", {{"fvSchemes", HEAD
        + "divSchemes\n{\n    default none;\n    div(phi,U) bounded Gauss linearUpwind grad(U);\n"
          "    div(phi,k) bounded Gauss upwind;\n    div(phi,U) bounded Gauss upwind;\n}\n"}});
    guarded("parseFvSchemesControls: a repeated div(phi,U) keyword, the later upwind", true, [&]()
    {
        DeviceSimpleControls ctl;
        parseFvSchemesControls(key, ctl);
        return !ctl.linearUpwind;
    });
    const std::string incDiv = caseWith("divInclude", {{"fvSchemes", SCHEMES + "#include \"fvSchemesExtra\"\n"},
                                                        {"fvSchemesExtra", "divSchemes { div(phi,U) bounded Gauss upwind; }\n"}});
    guarded("parseFvSchemesControls: an #include's divSchemes", true, [&]()
    {
        DeviceSimpleControls ctl;
        parseFvSchemesControls(incDiv, ctl);
        return !ctl.linearUpwind;
    });
    const std::string nested = caseWith("relax", {{"fvSolution", SOLUTION
        + "relaxationFactors { equations { U 0.5; } }\n"}});
    guarded("readDict: a repeated relaxationFactors merged recursively (k 0.9, U 0.5)", true, [&]()
    {
        const FoamDict d = readDict(nested + "/system/fvSolution");
        const FoamDict* eq = d.subDict("relaxationFactors")->subDict("equations");
        return eq->scalarOr("k", -1) == 0.9 && eq->scalarOr("U", -1) == 0.5;
    });
    const std::string over = caseWith("relaxOver", {{"fvSolution", SOLUTION
        + "#inputMode overwrite\nrelaxationFactors { fields { p 0.3; } }\n"}});
    guarded("readDict: #inputMode overwrite on relaxationFactors (no equations, fields p 0.3)", true, [&]()
    {
        const FoamDict d = readDict(over + "/system/fvSolution");
        const FoamDict* r = d.subDict("relaxationFactors");
        return r && !r->subDict("equations") && r->subDict("fields") && r->subDict("fields")->scalarOr("p", -1) == 0.3
            && d.subDict("SIMPLE") != nullptr;
    });
    const std::string warnInc = caseWith("p23", {
        {"fvSchemes", HEAD + "divSchemes { div(phi,U) A; }\n#include \"p23_extra\"\ngradSchemes { default G; }\n"},
        {"p23_extra", "#inputMode warn\ndivSchemes { div(phi,U) C; }\nsnGradSchemes { default S; }\n"}});
    refused("p23 #inputMode warn stopping in a file with an #include",
            [&]() { readFileExpanded(warnInc + "/system/fvSchemes"); }, "in a file that #includes another");
    const std::string ref = caseWith("p24", {{"fvSolution", HEAD
        + "solvers { p { solver GAMG; tolerance 1e-6; } }\nsolvers { p { tolerance 1e-8; } }\n"
          "solvers { pFinal { $p; relTol 0; } }\n"}});
    refused("p24 `$p` naming a block the file writes twice (text reader)",
            [&]() { readFileExpanded(ref + "/system/fvSolution"); }, "names solvers/p, which the file defines more than once");
    refused("p24 `$p` naming a block the file writes twice (readDict)",
            [&]() { readDict(ref + "/system/fvSolution"); }, "names solvers/p, which the file defines more than once");
    // a repeated block is a new dictionary while it is read: `$p` there does not see the first block's p
    const std::string other = caseWith("p24c", {{"fvSolution", HEAD
        + "solvers { p { solver GAMG; tolerance 1e-6; } }\nsolvers { pFinal { $p; relTol 0; } }\n"}});
    refused("p24c `$p` in a repeated block, naming the first block's p",
            [&]() { readDict(other + "/system/fvSolution"); }, "names solvers/p, which another instance of a block");
    const std::string later = caseWith("p24d", {{"fvSolution", HEAD
        + "solvers { pFinal { $p; relTol 0; } p { solver GAMG; tolerance 1e-6; } }\n"
          "relaxationFactors { equations { U 0.5; } }\nrelaxationFactors { equations { k 0.5; } }\n"}});
    refused("p24d `$p` before p is written",
            [&]() { readDict(later + "/system/fvSolution"); }, "names solvers/p, which the file defines only after");
    const std::string unscoped = caseWith("p24e", {{"fvSolution", HEAD
        + "SIMPLE { uRelax 0.5; }\nrelaxationFactors { equations { U $uRelax; } }\n"}});
    refused("p24e `$uRelax` naming an entry of a block that is not open",
            [&]() { readDict(unscoped + "/system/fvSolution"); }, "`$uRelax` names no entry of the dictionaries open");
    const std::string top = caseWith("p24f", {{"fvSolution", HEAD
        + "tol 1e-06;\nsolvers { p { solver GAMG; tolerance $tol; } }\n"}});
    guarded("p24f `$tol` naming a top-level entry", false, [&]()
    {
        return readDict(top + "/system/fvSolution").subDict("solvers")->subDict("p")->scalarOr("tolerance", -1) == 1e-6;
    });
    const std::string once = caseWith("p24b", {{"fvSolution", HEAD
        + "solvers { p { solver GAMG; tolerance 1e-6; } pFinal { $p; relTol 0; } }\n"
          "relaxationFactors { equations { U 0.9; \".*\" 0.9; } }\nrelaxationFactors { equations { U 0.5; } }\n"}});
    guarded("p24b `$p` naming a block written once, in a file with a repeated block", true, [&]()
    {
        const FoamDict d = readDict(once + "/system/fvSolution");
        return d.subDict("solvers")->subDict("pFinal")->wordOr("solver", "") == "GAMG"
            && d.subDict("relaxationFactors")->subDict("equations")->scalarOr("k", -1) == 0.9;
    });
    const std::string lumped = caseWith("p26", {{"fvSolution", SOLUTION
        + "_simpleFoam { equations { \"(U|k|epsilon)\" 0.7; } }\nrelaxationFactors { ${_${FOAM_EXECUTABLE}}; }\n"
          "#remove _simpleFoam\n"}});
    refused("p26 an unexpanded `${_${FOAM_EXECUTABLE}}` in a repeated block",
            [&]() { readDict(lumped + "/system/fvSolution"); }, "`${_${FOAM_EXECUTABLE}}`, a `$` reference brae could not");
    // the solver's name in FOAM_EXECUTABLE, as the run sets it: simpleFoam merges `_simpleFoam`, pimpleFoam drops it
    for (const char* app : {"simpleFoam", "pimpleFoam"})
    {
        setenv("FOAM_EXECUTABLE", app, 1);
        guarded(std::string("p26b `${_${FOAM_EXECUTABLE}}` read as ") + app, false, [&]()
        {
            const FoamDict d = readDict(lumped + "/system/fvSolution");
            const FoamDict* eq = d.subDict("relaxationFactors")->subDict("equations");
            return eq && eq->scalarOr("k", -1) == (std::string(app) == "simpleFoam" ? 0.7 : 0.9)
                && !d.subDict("_simpleFoam");
        });
        unsetenv("FOAM_EXECUTABLE");
    }
    const std::string rooted = caseWith("p29", {{"fvSolution", SOLUTION
        + "relaxU 0.5;\nrelaxationFactors { relaxU 0.7; equations { U ${/relaxU}; k $:relaxU; } }\n"}});
    guarded("p29 `${/relaxU}` and `$:relaxU` take the top level's relaxU", false, [&]()
    {
        const FoamDict d = readDict(rooted + "/system/fvSolution");
        const FoamDict* eq = d.subDict("relaxationFactors")->subDict("equations");
        return eq && eq->scalarOr("U", -1) == 0.5 && eq->scalarOr("k", -1) == 0.5;
    });
    const std::string removed = caseWith("p30", {{"fvSolution", SOLUTION
        + "_defaults { equations { U 0.5; } }\n#remove _defaults\nrelaxationFactors { $_defaults; }\n"}});
    refused("p30 `$_defaults` after `#remove _defaults`",
            [&]() { readDict(removed + "/system/fvSolution"); }, "which `#remove _defaults` drops before the reference");
    const std::string carried = caseWith("p32", {{"fvSolution", SOLUTION
        + "_defaults { equations { k 0.5; } #remove equations }\n"
          "relaxationFactors { equations { U 0.5; } $_defaults; }\n"}});
    // the block's `#remove` ran where it was read, so it adds nothing here (removeEntry.C:53-90, dictionary.C:415-444);
    // foamDictionary: equations U 0.5, ".*" 0.9
    guardedTagged("p32 `$_defaults` holding `#remove`, after the dictionary's own entries",
                  "BRAE_CONTROL_DICT_SPLICE_REMOVE_RERUN", [&]()
    {
        const FoamDict d = readDict(carried + "/system/fvSolution");
        const FoamDict* eq = d.subDict("relaxationFactors")->subDict("equations");
        return eq && eq->scalarOr("U", -1) == 0.5 && eq->scalarOr("k", -1) == 0.9;
    });
    const std::string first = caseWith("p32b", {{"fvSolution", SOLUTION
        + "_defaults { equations { k 0.5; } #remove equations }\nrelaxationFactors { $_defaults; }\n"}});
    guarded("p32b `$_defaults` holding `#remove`, first in a repeated block", false, [&]()
    {
        const FoamDict d = readDict(first + "/system/fvSolution");
        const FoamDict* eq = d.subDict("relaxationFactors")->subDict("equations");
        return eq && eq->scalarOr("k", -1) == 0.9 && eq->scalarOr("U", -1) == 0.9;
    });
    const std::string merged = caseWith("p33", {{"fvSolution", SOLUTION
        + "#inputMode overwrite\n_defaults { equations { k 0.5; } }\n"
          "relaxationFactors { equations { U 0.5; } $_defaults; }\n"}});
    refused("p33 `$_defaults` merging a dictionary the target writes, under #inputMode overwrite",
            [&]() { readDict(merged + "/system/fvSolution"); }, "whose dictionary equations the dictionary it is copied");
    const std::string after = caseWith("p31", {{"fvSolution", "#inputMode merge\n_defaults { equations { k 0.5; } }\n"
        + SOLUTION + "relaxationFactors { $_defaults; }\n"}});
    guarded("p31 `$_defaults` naming the entry after an #inputMode line", false, [&]()
    {
        const FoamDict d = readDict(after + "/system/fvSolution");
        const FoamDict* eq = d.subDict("relaxationFactors")->subDict("equations");
        return eq && eq->scalarOr("k", -1) == 0.5;
    });
    // a one-entry mode is spent on a `$name;` that adds nothing (inputMode.C:139-187): the next block merges in
    const std::string spent = caseWith("p34", {{"fvSolution", SOLUTION
        + "#default $_missing;\nrelaxationFactors { equations { U 0.5; } }\n"}});
    guarded("p34 `#default $_missing;` before a repeated relaxationFactors", false, [&]()
    {
        const FoamDict d = readDict(spent + "/system/fvSolution");
        return d.subDict("relaxationFactors")->subDict("equations")->scalarOr("U", -1) == 0.5;
    });
    // a substituted block's entries as OpenFOAM read them where it is written (primitiveEntry.C:127-139)
    const std::string leaf = caseWith("p35", {{"fvSolution", SOLUTION
        + "pRelTol 0;\n_s { \"(T|e)\" { pRelTol 0.5; } }\nsolvers { $_s; p { solver GAMG; relTol $pRelTol; } }\n"}});
    guarded("p35 a substituted pattern's leaf is no entry of the dictionary around it", false, [&]()
    {
        return readDict(leaf + "/system/fvSolution").subDict("solvers")->subDict("p")->scalarOr("relTol", -1) == 0;
    });
    const std::string value = caseWith("p36", {{"fvSolution", SOLUTION
        + "rt 0;\n_base { solver GAMG; relTol $rt; }\nsolvers { p { rt 0.5; $_base; } }\n"}});
    guarded("p36 `$rt` in a block resolved where the block is written", false, [&]()
    {
        return readDict(value + "/system/fvSolution").subDict("solvers")->subDict("p")->scalarOr("relTol", -1) == 0;
    });
    const std::string twice = caseWith("p37", {{"fvSolution", SOLUTION
        + "_a { uR 0.6; }\n_b { uR 0.4; }\nrelaxationFactors { $_a; $_b; equations { U $uR; } }\n"}});
    guarded("p37 two substitutions writing uR: the second", false, [&]()
    {
        return readDict(twice + "/system/fvSolution").subDict("relaxationFactors")->subDict("equations")
            ->scalarOr("U", -1) == 0.4;
    });
    const std::string pattern = caseWith("p38", {{"fvSolution", SOLUTION
        + "_s { \"(k|yy)\" { solver PBiCGStab; } }\nsolvers { $_s; U { $yy; } }\n"}});
    guarded("p38 `$yy` finds the pattern a substitution added", false, [&]()
    {
        return readDict(pattern + "/system/fvSolution").subDict("solvers")->subDict("U")->wordOr("solver", "")
            == "PBiCGStab";
    });
    const std::string dropped = caseWith("p39", {{"fvSolution", SOLUTION
        + "_d { kRelax 0.5; #remove kRelax }\nrelaxationFactors { $_d; equations { \".*\" $kRelax; } }\n"}});
    refused("p39 `$kRelax` that a substituted block's #remove drops",
            [&]() { readDict(dropped + "/system/fvSolution"); }, "`$kRelax` names no entry of the dictionaries open");
    // LES/planeChannel's controlDict: a `#{ ... #}` is one verbatim token (ISstream.C:181-215), foamDictionary -expand 60
    const std::string channel = caseWith("p40", {{"controlDict",
        "FoamFile { version 2.0; format ascii; class dictionary; object controlDict; }\n"
        "endTime 180;\ntimeStart #eval #{ 1.0/3.0 * ${/endTime} #};\n"
        "functions { f1 { type fieldAverage; timeStart $/timeStart; } }\n"}});
    guarded("p40 `$/timeStart` of an `#eval #{ ... #}` in a function object", false, [&]()
    {
        const FoamDict d = readDict(channel + "/system/controlDict");
        return d.scalarOr("timeStart", -1) == 60 && d.subDict("functions")->subDict("f1")->scalarOr("timeStart", -1) == 60;
    });
    const std::string verbatim = caseWith("p41", {{"fvSolution", SOLUTION
        + "_r #eval #{ 0.25*2 #};\nrelaxationFactors { equations { \".*\" $_r; } }\n"}});
    guarded("p41 `$_r` of an `#eval #{ ... #}` in fvSolution", false, [&]()
    {
        return readDict(verbatim + "/system/fvSolution").subDict("relaxationFactors")->subDict("equations")
            ->scalarOr("k", -1) == 0.5;
    });
    // a directive after a one-entry mode runs under the mode in force (entryIO.C:193-212)
    const std::string spentNot = caseWith("p42", {{"fvSolution", SOLUTION + "#default #include \"p42_extra\"\n"},
                                                  {"p42_extra", "relaxationFactors { equations { U 0.5; } }\n"}});
    guarded("p42 `#default #include` merges the included block", false, [&]()
    {
        return readDict(spentNot + "/system/fvSolution").subDict("relaxationFactors")->subDict("equations")
            ->scalarOr("U", -1) == 0.5;
    });
    // an #eval's `$_a` expanded where `_r` is read (evalEntry.C:105): 0.5, where the use site's `_a` gives 0.7
    for (const std::string ev : {"#eval #{ $_a*2 #}", "#eval{ $_a*2 }"})
    {
        const std::string shadow = caseWith("p43", {{"fvSolution", SOLUTION + "_a 0.25;\n_r " + ev + ";\n"
            "relaxationFactors { _a 0.35; equations { \".*\" $_r; } }\n"}});
        guarded("p43 `$_r` of `_r " + ev + "` beside a nearer `_a`", false, [&]()
        {
            return readDict(shadow + "/system/fvSolution").subDict("relaxationFactors")->subDict("equations")
                ->scalarOr("k", -1) == 0.5;
        });
    }
    // each one-entry mode spent on the next word, and one ending an included file reads nothing (entryIO.C:162-170)
    const std::string chain = caseWith("p44", {{"fvSolution", SOLUTION + "#default #merge #include \"p44_extra\"\n"},
                                               {"p44_extra", "relaxationFactors { equations { U 0.5; } }\n"}});
    guarded("p44 `#default #merge #include` merges the included block", false, [&]()
    {
        return readDict(chain + "/system/fvSolution").subDict("relaxationFactors")->subDict("equations")
            ->scalarOr("U", -1) == 0.5;
    });
    const std::string ends = caseWith("p45", {{"fvSolution", SOLUTION + "#include \"p45_extra\"\n"
                                               "relaxationFactors { equations { U 0.5; } }\n"}, {"p45_extra", "#default\n"}});
    guarded("p45 an included file ending in `#default` leaves the next block merged", false, [&]()
    {
        return readDict(ends + "/system/fvSolution").subDict("relaxationFactors")->subDict("equations")
            ->scalarOr("U", -1) == 0.5;
    });
    // `$_n {` writes the block `_base`, which `$_base;` merges in (entryIO.C:239-256)
    const std::string named = caseWith("p46", {{"fvSolution", SOLUTION + "_n _base;\n"
        "relaxationFactors { $_n { equations { k 0.5; } } $_base; }\n"}});
    guarded("p46 `$_base;` of a block `$_n {` wrote", false, [&]()
    {
        return readDict(named + "/system/fvSolution").subDict("relaxationFactors")->subDict("equations")
            ->scalarOr("k", -1) == 0.5;
    });
    const std::string inlineExpr = caseWith("p47", {{"fvSolution", SOLUTION + "_r 1.4;\n"
        "relaxationFactors { equations { \".*\" ${{ $_r*0.5 }}; } }\n"}});
    refused("p47 an inline `${{ ... }}`", [&]() { readDict(inlineExpr + "/system/fvSolution"); },
            "`${{ $_r*0.5 }}` is an inline expression");
    const std::string braced = caseWith("p48", {{"fvSolution", SOLUTION + "_v 0.5;\n#inputMode protect\n"
        "relaxationFactors\n{\n    ${_v};\n}\n#inputMode merge\n"}});
    refused("p48 a `${...}` keyword in a discarded block", [&]() { readDict(braced + "/system/fvSolution"); },
            "`${_v}` as a keyword in a block #inputMode protect or #default discards");
    // a `${a/b}` keyword in controlDict adds the dictionary's entries (dictionary.C:415-444), foamDictionary -expand:
    // colours y 2 x 1, got q 5, top z (v 6 w 4) x 3 y 2
    const std::string ctl = "FoamFile { version 2.0; format ascii; class dictionary; object controlDict; }\n"
                            "application simpleFoam;\n_v { writeControl writeTime; }\n_s { a { x 1; y 2; } }\n";
    const std::string scoped = caseWith("p49", {{"controlDict", ctl + "functions\n{\n    post\n    {\n"
        "        scheme { a { x 1; y 2; } b { x 3; z { w 4; } } }\n        colours { y 7; ${../scheme/a}; }\n"
        "        here { scheme { a { q 5; } } got { ${../scheme/a}; } }\n"
        "        top { z { v 6; } ${/_s/a}; ${../scheme/b}; }\n        $_v;\n    }\n}\n#remove _v\n#remove _s\n"}});
    guarded("p49 `${../scheme/a}` and `${/_s/a}` in controlDict add the dictionaries they name", false, [&]()
    {
        const FoamDict d = readDict(scoped + "/system/controlDict");
        const FoamDict* post = d.subDict("functions")->subDict("post");
        const FoamDict* colours = post->subDict("colours");
        const FoamDict* got = post->subDict("here")->subDict("got");
        const FoamDict* top = post->subDict("top");
        const FoamDict* z = top->subDict("z");
        return colours->scalarOr("y", -1) == 2 && colours->scalarOr("x", -1) == 1 && got->scalarOr("q", -1) == 5
            && got->scalarOr("x", -1) == -1 && z->scalarOr("v", -1) == 6 && z->scalarOr("w", -1) == 4
            && top->scalarOr("x", -1) == 3 && top->scalarOr("y", -1) == 2;
    });
    const std::string kept = caseWith("p50", {{"controlDict", ctl + "functions { post {\n"
        "scheme { a { x 1; y 2; } }\n#inputMode protect\ncolours { y 7; ${../scheme/a}; }\n#inputMode merge\n} }\n"
        "#remove _v\n"}});
    // OpenFOAM keeps colours' y 7 and adds x 1 there; brae refuses a `$` keyword under another mode than merge
    const std::string protect = "p50 `${../scheme/a}` under #inputMode protect";
    check(throwsWith(protect, [&]() { readDict(kept + "/system/controlDict"); },
                     "a `$` substitution and an input mode other than merge"), false, protect + ": refused");
    // OpenFOAM's search of a dictionary still being read fails and adds nothing; brae refuses it
    const std::string reading = caseWith("p51", {{"controlDict", ctl + "functions { post {\n"
        "scheme { b { x 3; } }\ntop { ${/functions/post/scheme/b}; }\n} }\n#remove _v\n"}});
    const std::string unread = "p51 `${/functions/post/scheme/b}` inside functions";
    check(throwsWith(unread, [&]() { readDict(reading + "/system/controlDict"); },
                     "`${/functions/post/scheme/b}`, a `$` reference"), false, unread + ": refused");
    const std::string bare = caseWith("p27", {{"fvSchemes", SCHEMES + "#include p27_extra\n"},
                                              {"p27_extra", "divSchemes { div(phi,U) bounded Gauss upwind; }\n"}});
    refused("p27 an #include whose name is not quoted",
            [&]() { readFileExpanded(bare + "/system/fvSchemes"); }, "`#include p27_extra`: brae expands an #include");
    const std::string etc = caseWith("p28", {{"fvSchemes", HEAD + "#sincludeEtc \"caseDicts/none\"\n"
                                                                   "divSchemes { div(phi,U) A; }\n"}});
    guarded("p28 #sincludeEtc of a file not there is skipped", true, [&]()
    {
        return same(listing(readFileExpanded(etc + "/system/fvSchemes")), {"divSchemes/", "divSchemes/div(phi,U) A"});
    });
    const std::string ifeq = caseWith("ifeq", {{"fvSolution", SOLUTION
        + "#ifeq 1 1\nrelaxationFactors { equations { U 0.5; } }\n#endif\n"}});
    guarded("readDict: #ifeq is refused by name", true, [&]()
    {
        try
        {
            readDict(ifeq + "/system/fvSolution");
        }
        catch (const std::exception& e)
        {
            return std::string(e.what()).find("`#ifeq`") != std::string::npos;
        }
        return false;
    });
}

// path and nesting texts; each check's comment gives foamDictionary -entry on the same text
const char* const T_nestPlain = R"P(FoamFile
{
    version 2.0;
    format ascii;
    class dictionary;
    object fvSchemes;
}
_alt { divSchemes { div(phi,U) Gauss linear; } ddtSchemes { default Euler; } }
ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; }
divSchemes
{
    default none;
    div(phi,U) bounded Gauss linearUpwind grad(U);
    div(phi,k) bounded Gauss upwind;
    div(phi,epsilon) bounded Gauss upwind;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
)P";
const char* const T_schSubstring = R"P(FoamFile
{
    version 2.0;
    format ascii;
    class dictionary;
    object fvSchemes;
}
_ddtSchemes { default Euler; }
_divSchemes { div(phi,U) Gauss linear; }
ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; }
divSchemes
{
    default none;
    div(phi,U) bounded Gauss linearUpwind grad(U);
    div(phi,k) bounded Gauss upwind;
    div(phi,epsilon) bounded Gauss upwind;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
)P";
const char* const T_nestExec2 = R"P(FoamFile
{
    version 2.0;
    format ascii;
    class dictionary;
    object fvSchemes;
}
_pimpleFoam { ddtSchemes { default Euler; } }
_simpleFoam { ddtSchemes { default steadyState; } }
ddtSchemes { default Euler; }
gradSchemes { default Gauss linear; }
divSchemes { default none; div(phi,U) bounded Gauss linearUpwind grad(U); div(phi,k) bounded Gauss upwind; div(phi,epsilon) bounded Gauss upwind; div((nuEff*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
${_${FOAM_EXECUTABLE}};
#remove _simpleFoam
)P";
const char* const T_cdNested = R"P(FoamFile
{
    version 2.0;
    format ascii;
    class dictionary;
    object controlDict;
}
application simpleFoam;
startFrom startTime;
startTime 0;
stopAt endTime;
endTime 10;
deltaT 1;
writeControl timeStep;
writeInterval 5;
functions
{
    f1 { type forces; libs (forces); patches (wall); rho rhoInf; rhoInf 1; CofR (0 0 0); log true; writeControl timeStep; writeInterval 1; }
}
functions
{
    f1 { log false; }
}
)P";
const char* const T_cdFoTyped = R"P(FoamFile
{
    version 2.0;
    format ascii;
    class dictionary;
    object controlDict;
}
application simpleFoam;
startFrom startTime;
startTime 0;
stopAt endTime;
endTime 10;
deltaT 1;
writeControl timeStep;
writeInterval 5;
functions
{
    forces1 { type forces; libs (forces); patches (wall); rho rhoInf; rhoInf 1.2; CofR (1 2 3); writeControl timeStep; writeInterval 1; }
}
functions
{
    forces1 { type forces; patches (wall lid); }
}
)P";
const char* const T_cdkUpup = R"P(FoamFile
{
    version 2.0;
    format ascii;
    class dictionary;
    object controlDict;
}
application simpleFoam;
startFrom startTime;
startTime 0;
stopAt endTime;
endTime 10;
deltaT 1;
writeControl timeStep;
writeInterval 5;
fo { type forces; libs (forces); patches (wall); rho rhoInf; rhoInf 1.2; CofR (1 2 3); }
functions { f1 { ${../../fo}; log true; } }
)P";
const char* const T_cdvUnbraced = R"P(FoamFile
{
    version 2.0;
    format ascii;
    class dictionary;
    object controlDict;
}
application simpleFoam;
startFrom startTime;
startTime 0;
stopAt endTime;
writeControl timeStep;
times { end 7; dt 0.5; w 3; }
endTime 10;
deltaT $times/dt;
writeInterval 5;
)P";
const char* const T_cdvBraced = R"P(FoamFile
{
    version 2.0;
    format ascii;
    class dictionary;
    object controlDict;
}
application simpleFoam;
startFrom startTime;
startTime 0;
stopAt endTime;
writeControl timeStep;
times { end 7; dt 0.5; w 3; }
endTime ${times/end};
deltaT 1;
writeInterval 5;
)P";
const char* const T_cdvRoot = R"P(FoamFile
{
    version 2.0;
    format ascii;
    class dictionary;
    object controlDict;
}
application simpleFoam;
startFrom startTime;
startTime 0;
stopAt endTime;
writeControl timeStep;
times { end 7; dt 0.5; w 3; }
endTime 10;
deltaT 1;
writeInterval ${/times/w};
)P";
const char* const T_cdvColon = R"P(FoamFile
{
    version 2.0;
    format ascii;
    class dictionary;
    object controlDict;
}
application simpleFoam;
startFrom startTime;
startTime 0;
stopAt endTime;
writeControl timeStep;
times { end 7; dt 0.5; w 3; }
endTime 10;
deltaT 1;
writeInterval $:times.w;
)P";
const char* const T_cdvPrimSlash = R"P(FoamFile
{
    version 2.0;
    format ascii;
    class dictionary;
    object controlDict;
}
application simpleFoam;
startFrom startTime;
startTime 0;
stopAt endTime;
writeControl timeStep;
a 5;
endTime $a/2;
deltaT 1;
writeInterval 5;
)P";
const char* const T_fsPatternScoped = R"P(FoamFile
{
    version 2.0;
    format ascii;
    class dictionary;
    object fvSolution;
}
solvers
{
    p { solver GAMG; smoother GaussSeidel; tolerance 1e-6; relTol 0.1; }
    "(U|k|epsilon)" { solver smoothSolver; smoother GaussSeidel; tolerance 1e-5; relTol 0.1; }
}
relaxationFactors { equations { "(U|k)" 0.7; "(k|epsilon)" 0.5; } }
"relaxationFactors/equations/\"(U|k)\"" 0.3;
SIMPLE { nNonOrthogonalCorrectors 0; }
)P";

const char* const T_cdvDotted = R"P(FoamFile
{
    version 2.0;
    format ascii;
    class dictionary;
    object controlDict;
}
application simpleFoam;
startFrom startTime;
startTime 0;
stopAt endTime;
writeControl timeStep;
times { end 7; dt 0.5; w 3; }
endTime 10;
deltaT $times.dt;
writeInterval 5;
)P";
const char* const T_cdvDottedLit = R"P(FoamFile
{
    version 2.0;
    format ascii;
    class dictionary;
    object controlDict;
}
application simpleFoam;
startFrom startTime;
startTime 0;
stopAt endTime;
writeControl timeStep;
times { end 7; dt 0.5; w 3; }
endTime 10;
times.dt 0.25;
deltaT $times.dt;
writeInterval 5;
)P";
const char* const T_fsvRoot = R"P(FoamFile
{
    version 2.0;
    format ascii;
    class dictionary;
    object fvSolution;
}
_tol { p 1e-7; }
solvers
{
    p { solver GAMG; smoother GaussSeidel; tolerance ${/_tol/p}; relTol 0.1; }
    "(U|k|epsilon)" { solver smoothSolver; smoother GaussSeidel; tolerance 1e-5; relTol 0.1; }
}
SIMPLE { nNonOrthogonalCorrectors 0; consistent yes; }
relaxationFactors { equations { U 0.9; ".*" 0.9; } }
)P";

const char* const T_cdkDot = R"P(FoamFile
{
    version 2.0;
    format ascii;
    class dictionary;
    object controlDict;
}
application simpleFoam;
startFrom startTime;
startTime 0;
stopAt endTime;
writeControl timeStep;
times { end 7; dt 0.5; w 3; }
endTime 10;
deltaT 2;
_t { deltaT 1; }
$./_t;
writeInterval 5;
)P";
const char* const T_cdkDotBraced = R"P(FoamFile
{
    version 2.0;
    format ascii;
    class dictionary;
    object controlDict;
}
application simpleFoam;
startFrom startTime;
startTime 0;
stopAt endTime;
writeControl timeStep;
times { end 7; dt 0.5; w 3; }
endTime 10;
deltaT 2;
_t { deltaT 1; }
${./_t};
writeInterval 5;
)P";

std::string fileCase(
    const std::string& name,
    const std::string& file,
    const std::string& text)
{
    return caseWith(name, {{file, text}});
}

void pathLegs()
{
    const std::string blocks = "BRAE_CONTROL_DICT_BLOCK_TEXT_FIND";
    // the top-level block, not a sub-dictionary's or `_divSchemes`: foamDictionary -entry div(phi,U) bounded Gauss
    // linearUpwind grad(U), ddtSchemes/default steadyState
    for (const auto& c : {std::make_pair("p52 a sub-dictionary named like a block", T_nestPlain),
                          std::make_pair("p53 a keyword holding a block's name", T_schSubstring)})
    {
        const std::string dirOf = fileCase(std::string(c.first).substr(0, 3), "fvSchemes", c.second);
        guardedTagged(std::string(c.first) + ": the top-level blocks read", blocks, [&]()
        {
            return fvSchemesStatement(dirOf, "divSchemes", "div(phi,U)") == "bounded Gauss linearUpwind grad(U)"
                && fvSchemesStatement(dirOf, "ddtSchemes", "default") == "steadyState"
                && readDdtSchemeWord(dirOf + "/system/fvSchemes") == "steadyState";
        });
    }
    // braces after a value's words are the primitive entry's tokens, no sub-dictionary (-entry ddtSchemes/default
    // CrankNicolson ocCoeff { type scale; scale linearRamp; duration 0.04; value 0.9; })
    const std::string ramp = fileCase("p69", "fvSchemes", std::string(T_nestPlain).substr(0, std::string(T_nestPlain).find("_alt"))
        + "ddtSchemes\n{\n    default CrankNicolson\n    ocCoeff\n    {\n        type scale;\n        scale linearRamp;\n"
          "        duration 0.04;\n        value 0.9;\n    };\n}\n");
    guarded("p69 `default CrankNicolson ocCoeff { ... };` one statement", false, [&]()
    {
        const auto st = fvSchemesStatementsOf(fvSchemesBlock(readFvSchemesText(ramp), "ddtSchemes"));
        return st.size() == 1 && st[0].first == "default"
            && st[0].second == "CrankNicolson ocCoeff { type scale; scale linearRamp; duration 0.04; value 0.9; }";
    });
    // `${_${FOAM_EXECUTABLE}}` of simpleFoam after `_pimpleFoam { ddtSchemes { ... } }`: steadyState
    const std::string exec = fileCase("p54", "fvSchemes", T_nestExec2);
    const char* was = std::getenv("FOAM_EXECUTABLE");
    const std::string before = was ? was : "";
    setenv("FOAM_EXECUTABLE", "simpleFoam", 1);
    guardedTagged("p54 the solver's block merged, not the other's sub-dictionary", blocks, [&]()
    {
        return readDdtSchemeWord(exec + "/system/fvSchemes") == "steadyState"
            && fvSchemesStatement(exec, "ddtSchemes", "default") == "steadyState";
    });
    if (was)
    {
        setenv("FOAM_EXECUTABLE", before.c_str(), 1);
    }
    else
    {
        unsetenv("FOAM_EXECUTABLE");
    }
    // controlDict's repeated block merged recursively, a `${../../fo}` keyword substituted: -entry functions/f1/type
    // forces and log false; forces1/CofR (1 2 3) and rhoInf 1.2; f1/type forces and CofR (1 2 3)
    const std::string repeats = "BRAE_CONTROL_DICT_CONTROL_REPEATS_UNREAD";
    const auto words = [](const std::vector<std::string>* v)
    {
        std::string w;
        for (std::size_t k = 0; v && k < v->size(); ++k)
        {
            w += (k ? " " : "") + (*v)[k];
        }
        return w;
    };
    const auto fo = [](const FoamDict& d, const char* name)
    {
        const FoamDict* f = d.subDict("functions");
        return f ? f->subDict(name) : nullptr;
    };
    const std::string nested = fileCase("p55", "controlDict", T_cdNested);
    guardedTagged("p55 a repeated functions block merged into the first", repeats, [&]()
    {
        const FoamDict d = readDict(nested + "/system/controlDict");
        const FoamDict* f1 = fo(d, "f1");
        return f1 && f1->wordOr("type", "") == "forces" && f1->wordOr("log", "") == "false";
    });
    const std::string typed = fileCase("p56", "controlDict", T_cdFoTyped);
    guardedTagged("p56 a repeated function object merged into the first", repeats, [&]()
    {
        const FoamDict d = readDict(typed + "/system/controlDict");
        const FoamDict* f = fo(d, "forces1");
        return f && words(f->find("CofR")) == "( 1 2 3 )" && f->scalarOr("rhoInf", -1) == 1.2;
    });
    const std::string upup = fileCase("p57", "controlDict", T_cdkUpup);
    guardedTagged("p57 `${../../fo}` in a function object adds fo's entries", repeats, [&]()
    {
        const FoamDict d = readDict(upup + "/system/controlDict");
        const FoamDict* f1 = fo(d, "f1");
        return f1 && f1->wordOr("type", "") == "forces" && words(f1->find("CofR")) == "( 1 2 3 )";
    });
    // `$./_t;` adds _t's deltaT over the 2 before it (-entry deltaT 1); `${./_t};` names a path from the working directory
    // to OpenFOAM, which adds nothing (-entry deltaT 2): refused
    const std::string dotKey = fileCase("p67", "controlDict", T_cdkDot);
    guardedTagged("p67 `$./_t;` adds _t's entries", "BRAE_CONTROL_DICT_CONTROL_SCOPED_VALUE_UNREAD", [&]()
    {
        return readDict(dotKey + "/system/controlDict").scalarOr("deltaT", -1) == 1;
    });
    const std::string dotBraced = fileCase("p68", "controlDict", T_cdkDotBraced);
    checkTagged(throwsWith("p68", [&]() { readDict(dotBraced + "/system/controlDict"); },
                           "`${./_t}`, a `$` reference brae could not expand"),
                "BRAE_CONTROL_DICT_CONTROL_SCOPED_VALUE_UNREAD", "p68 `${./_t};`: refused");
    // controlDict values naming an entry by its path: -entry deltaT 0.5, endTime 7, writeInterval 3 and 3; `$a/2` stops
    // OpenFOAM ("Illegal dictionary entry or environment variable name a/2")
    const std::string values = "BRAE_CONTROL_DICT_CONTROL_SCOPED_VALUE_UNREAD";
    for (const auto& c : {std::make_tuple("p58 `$times/dt`", T_cdvUnbraced, "deltaT", 0.5),
                          std::make_tuple("p59 `${times/end}`", T_cdvBraced, "endTime", 7.0),
                          std::make_tuple("p60 `${/times/w}`", T_cdvRoot, "writeInterval", 3.0),
                          std::make_tuple("p61 `$:times.w`", T_cdvColon, "writeInterval", 3.0)})
    {
        const std::string at = fileCase(std::string(std::get<0>(c)).substr(0, 3), "controlDict", std::get<1>(c));
        guardedTagged(std::string(std::get<0>(c)) + " reads the entry at the path", values, [&]()
        {
            return readDict(at + "/system/controlDict").scalarOr(std::get<2>(c), -1) == std::get<3>(c);
        });
    }
    // `$times.dt` dot-scoped, the dictionary times taken before a literal `times.dt`: -entry deltaT 0.5 and 0.5
    for (const auto& c : {std::make_pair("p64 `$times.dt`", T_cdvDotted),
                          std::make_pair("p65 `$times.dt` beside a literal `times.dt`", T_cdvDottedLit)})
    {
        const std::string at = fileCase(std::string(c.first).substr(0, 3), "controlDict", c.second);
        guardedTagged(std::string(c.first) + " reads times' dt", values, [&]()
        {
            return readDict(at + "/system/controlDict").scalarOr("deltaT", -1) == 0.5;
        });
    }
    // fvSolution's `${/_tol/p}` (-entry solvers/p/tolerance 1e-7): refused, not read as `$`
    const std::string fvRoot = fileCase("p66", "fvSolution", T_fsvRoot);
    checkTagged(throwsWith("p66", [&]() { readDict(fvRoot + "/system/fvSolution"); },
                           "`${/_tol/p}` names an entry by its path"),
                values, "p66 fvSolution's `${/_tol/p}`: refused");
    const std::string prim = fileCase("p62", "controlDict", T_cdvPrimSlash);
    checkTagged(throwsWith("p62", [&]() { readDict(prim + "/system/controlDict"); },
                           "`$a/2` names an entry by its path, whose part a is no dictionary"),
                values, "p62 `$a/2` with a a value: refused");
    // a scoped keyword ending in a pattern replaces that pattern in its place; the solver's copy tries "(k|epsilon)"
    // first (solution.C:71-78): k 0.5
    const std::string pattern = fileCase("p63", "fvSolution", T_fsPatternScoped);
    guardedTagged("p63 `\"relaxationFactors/equations/\\\"(U|k)\\\"\"` replaces the pattern in its place", "BRAE_CONTROL_DICT_SCOPED_PATTERN_REFUSED",
                  [&]()
    {
        const FoamDict d = readDict(pattern + "/system/fvSolution");
        const FoamDict* r = d.subDict("relaxationFactors");
        const FoamDict* eq = r ? r->subDict("equations") : nullptr;
        return eq && eq->scalarOr("k", -1) == 0.5;
    });
    // a scheme entry written as a sub-dictionary: OpenFOAM's lookup stops, "Attempt to return stream of primitives from a
    // dictionary entry: <keyword>" (dictionaryEntry.C:70-79)
    const std::string dropped = "BRAE_CONTROL_SCHEME_DICT_ENTRY_DROPPED";
    const std::string stopsOn = "Attempt to return stream of primitives from a dictionary entry: ";
    const auto edited = [](const std::string& from, const std::string& to)
    {
        std::string s = SCHEMES;
        s.replace(s.find(from), from.size(), to);
        return s;
    };
    const std::string divDict = fileCase("p70", "fvSchemes", edited("div(phi,U) bounded Gauss linearUpwind grad(U);",
                                                                    "div(phi,U) { type linearUpwind; }"));
    checkTagged(throwsWith("p70", [&]() { fvSchemesStatement(divDict, "divSchemes", "div(phi,U)"); },
                           stopsOn + "div(phi,U)"),
                dropped, "p70 `div(phi,U) { ... }`: refused where it is looked up");
    const std::string ddtDefault = fileCase("p71", "fvSchemes", edited("ddtSchemes { default steadyState; }",
                                                                       "ddtSchemes { default { type steadyState; } }"));
    checkTagged(throwsWith("p71", [&]() { readDdtSchemeWord(ddtDefault + "/system/fvSchemes"); }, stopsOn + "default"),
                dropped, "p71 ddtSchemes' `default { ... }`: refused by the dispatch's read");
    const std::string ddtU = fileCase("p72", "fvSchemes", edited("ddtSchemes { default steadyState; }",
                                                                 "ddtSchemes { default Euler; ddt(U) { a 1; } }"));
    checkTagged(throwsWith("p72", [&]() { namedDdtEntriesOffDefault(ddtU); }, stopsOn + "ddt(U)"),
                dropped, "p72 `ddt(U) { a 1; }` beside `default Euler`: refused");
    const std::string interp = fileCase("p73", "fvSchemes", edited("interpolationSchemes\n{\n    default linear;\n}",
                                                                   "interpolationSchemes\n{\n    default { a 1; }\n}"));
    checkTagged(throwsWith("p73", [&]() { refuseSchemeSubDictionaries(readFvSchemesText(interp)); }, stopsOn + "default"),
                dropped, "p73 interpolationSchemes' `default { ... }`: refused as fvSchemes is read");
    // a list's tokens hold no entry (primitiveEntryIO.C:110-145): -entry ddtSchemes/default steadyState,
    // divSchemes/div(phi,U) bounded Gauss linearUpwind grad(U)
    const std::string parens = "BRAE_CONTROL_DICT_PARENS_UNTRACKED";
    const std::string listed = fileCase("p74", "fvSchemes", edited("ddtSchemes {",
        "_x ( a { b 1; } ddtSchemes { default Euler; } divSchemes { div(phi,U) Gauss upwind; } );\nddtSchemes {"));
    guardedTagged("p74 blocks inside a list: the file's own read", parens, [&]()
    {
        return readDdtSchemeWord(listed + "/system/fvSchemes") == "steadyState"
            && fvSchemesStatement(listed, "ddtSchemes", "default") == "steadyState"
            && fvSchemesStatement(listed, "divSchemes", "div(phi,U)") == "bounded Gauss linearUpwind grad(U)";
    });
    // controlDict's conditionals, which OpenFOAM runs as it reads (ifeqEntry.C:280-420, ifEntry.C:75-127; -entry
    // writeInterval 4): refused by name
    const std::string ctlHead = "FoamFile { version 2.0; format ascii; class dictionary; object controlDict; }\n"
                                "application simpleFoam;\nstartFrom startTime;\nstartTime 0;\nstopAt endTime;\n"
                                "endTime 10;\nwriteControl timeStep;\n";
    const std::string conditional = "BRAE_CONTROL_DICT_CONTROL_CONDITIONAL_UNREFUSED";
    for (const auto& c : {std::make_pair("p75", "#ifeq ${FOAM_APPLICATION} simpleFoam\nwriteInterval 3;\n#else\n"
                                                "writeInterval 4;\n#endif\ndeltaT 1;\n"),
                          std::make_pair("p76", "#if 1\nwriteInterval 4;\n#endif\ndeltaT 1;\n")})
    {
        const std::string at = fileCase(c.first, "controlDict", ctlHead + c.second);
        const std::string word = std::string(c.second).substr(0, std::string(c.second).find(' '));
        checkTagged(throwsWith(c.first, [&]() { readDict(at + "/system/controlDict"); },
                               "`" + word + "` is a conditional OpenFOAM runs"),
                    conditional, std::string(c.first) + " controlDict's `" + word + "`: refused");
    }
    // a controlDict value OpenFOAM takes from the entries read where it stands, else stops ("Illegal dictionary entry
    // or environment variable name base", primitiveEntry.C:127-167): refused where brae would take a later entry
    const std::string forward = "BRAE_CONTROL_DICT_CONTROL_FORWARD_READ";
    for (const auto& c : {std::make_tuple("p77", "times { dt $base; }\nbase 3;\ndeltaT $times/dt;\nwriteInterval 5;\n",
                                          "`$base` names base, which no dictionary open there holds before it"),
                          std::make_tuple("p78", "deltaT $base;\nbase 1;\nwriteInterval 5;\n",
                                          "`$base` names base, which no dictionary open there holds before it"),
                          std::make_tuple("p79", "base 2;\ntimes { dt $base; base 1; }\ndeltaT $times/dt;\nwriteInterval 5;\n",
                                          "OpenFOAM finds as base where brae takes times/base")})
    {
        const std::string at = fileCase(std::get<0>(c), "controlDict", ctlHead + std::get<1>(c));
        checkTagged(throwsWith(std::get<0>(c), [&]() { readDict(at + "/system/controlDict"); }, std::get<2>(c)),
                    forward, std::string(std::get<0>(c)) + " a value naming an entry not read where it stands: refused");
    }
    // read alike: -entry deltaT 2 and 2, the entry in the value's own dictionary or one above it
    for (const auto& c : {std::make_pair("p80", "base 1;\ntimes { base 2; dt $base; }\ndeltaT $times/dt;\nwriteInterval 5;\n"),
                          std::make_pair("p81", "base 1;\ntimes { base 2; sub { dt $base; } }\ndeltaT $times/sub/dt;\n"
                                                "writeInterval 5;\n")})
    {
        const std::string at = fileCase(c.first, "controlDict", ctlHead + c.second);
        guarded(std::string(c.first) + " a value naming its own dictionary's entry, read", false, [&]()
        {
            return readDict(at + "/system/controlDict").scalarOr("deltaT", -1) == 2;
        });
    }
    // written twice before the value, a directive between: the last write, -entry deltaT 1
    const std::string again = fileCase("p83", "controlDict", ctlHead + "_d 2;\n_x 1;\n#remove _x\n_d 1;\ndeltaT $_d;\n"
                                                              "writeInterval 5;\n");
    guarded("p83 a value naming an entry written twice before it, beside #remove, read", false, [&]()
    {
        return readDict(again + "/system/controlDict").scalarOr("deltaT", -1) == 1;
    });
    // a path written twice, the second block merged into the first (entryIO.C:345-372): -entry deltaT 0.25
    const std::string twice = fileCase("p82", "controlDict", ctlHead + "times { dt 0.5; }\ntimes { dt 0.25; }\n"
                                                             "deltaT $times/dt;\nwriteInterval 5;\n");
    guardedTagged("p82 `$times/dt` after two `times` blocks reads the second's dt", values, [&]()
    {
        return readDict(twice + "/system/controlDict").scalarOr("deltaT", -1) == 0.25;
    });
    // a value naming an entry the file writes again elsewhere takes the one read where it stands (primitiveEntry.C:127-167):
    // -entry deltaT 1 each
    const std::string inForce = "BRAE_CONTROL_DICT_CONTROL_IN_FORCE_REFUSED";
    for (const auto& c : {std::make_pair("p84", "_d 1;\ndeltaT $_d;\n_d 2;\nwriteInterval 5;\n"),
                          std::make_pair("p85", "_d 1;\ndeltaT $_d;\nfunctions { fo { type none; enabled false; _d 2; } }\n"
                                                "writeInterval 5;\n"),
                          std::make_pair("p86", "_t { dt 1; }\ndeltaT $_t;\n_t 2;\nwriteInterval 5;\n")})
    {
        const std::string at = fileCase(c.first, "controlDict", ctlHead + c.second);
        if (std::string(c.first) == "p86")
        {
            // a block where the value stands is no value: refused as before
            checkTagged(throwsWith(c.first, [&]() { readDict(at + "/system/controlDict"); }, "names _t"), forward,
                        "p86 a value naming a block rewritten as a value: refused");
            continue;
        }
        guardedTagged(std::string(c.first) + " a value naming an entry written again after it reads the one before it",
                      inForce, [&]() { return readDict(at + "/system/controlDict").scalarOr("deltaT", -1) == 1; });
    }
    const std::string included = caseWith("p87", {{"controlDict", ctlHead + "#include \"extra\"\ndeltaT $_d;\n_d 2;\n"
                                                                             "writeInterval 5;\n"},
                                                  {"extra", "_d 1;\n"}});
    guardedTagged("p87 a value naming an #included entry written again after it reads the included one", inForce, [&]()
    {
        return readDict(included + "/system/controlDict").scalarOr("deltaT", -1) == 1;
    });
    // fvSchemes sub-dictionaries: one no term of the case names is ignored (schemesLookupDetail.C:76-89), its statements
    // none of the block's; one a term may look up is refused with OpenFOAM's stop (dictionaryEntry.C:70-79)
    const std::string unused = fileCase("p88", "fvSchemes", edited("    div(phi,U) bounded Gauss linearUpwind grad(U);",
        "    div(phi,T) { type upwind; div(phi,U) bounded Gauss upwind; }\n"
        "    div(phi,U) bounded Gauss linearUpwind grad(U);"));
    guardedTagged("p88 `div(phi,T) { ... }`, named for no field of the case: not refused",
                  "BRAE_CONTROL_SCHEME_SUBDICT_ALL_REFUSED", [&]()
    {
        refuseSchemeTermDictionaries(unused, readFvSchemesText(unused));
        return true;
    });
    for (const auto& c : {std::make_pair("p89", "laplacian(nuEff,U)"), std::make_pair("p90", "\"div\\(phi,.*\\)\"")})
    {
        const std::string at = fileCase(c.first, "fvSchemes", edited("    div(phi,U) bounded Gauss linearUpwind grad(U);",
            std::string("    ") + c.second + " { a 1; }\n    div(phi,U) bounded Gauss linearUpwind grad(U);"));
        checkTagged(throwsWith(c.first, [&]() { refuseSchemeTermDictionaries(at, readFvSchemesText(at)); },
                               stopsOn + c.second),
                    dropped, std::string(c.first) + " `" + c.second + " { ... }`, which a term may look up: refused");
    }
    // ddtCorr's dotInterpolate(S,U_0) (ddtScheme.C:322-332), the transonic interpolate(thermo:psi) and DEShybrid's
    // interpolate(DEShybrid:Factor) (DEShybrid.H:334), looked up: refused
    for (const auto& c : {std::make_pair("p93", "dotInterpolate(S,U_0)"), std::make_pair("p94", "interpolate(thermo:psi)"),
                          std::make_pair("p95", "interpolate(DEShybrid:Factor)")})
    {
        const std::string at = fileCase(c.first, "fvSchemes", edited("    default linear;\n",
            std::string("    ") + c.second + " { a 1; }\n    default linear;\n"));
        checkTagged(throwsWith(c.first, [&]() { refuseSchemeTermDictionaries(at, readFvSchemesText(at)); },
                               stopsOn + c.second),
                    "BRAE_CONTROL_SCHEME_FIELDS_INTERPOLATED_UNNAMED",
                    std::string(c.first) + " `" + c.second + " { ... }`, an interpolation OpenFOAM looks up: refused");
    }
    // a block's `default` sub-dictionary, which OpenFOAM looks up as it reads fvSchemes (schemesLookup.C:74-96): refused
    // by every solver's reader
    const std::string simpleOnly = "BRAE_CONTROL_SCHEME_DEFAULT_DICT_SIMPLE_ONLY";
    for (const auto& c : {std::make_pair("p91", "fluxRequired { default { a 1; } }\n"),
                          std::make_pair("p92", "d2dt2Schemes { default { a 1; } }\n")})
    {
        const std::string at = fileCase(c.first, "fvSchemes", SCHEMES + c.second);
        checkTagged(throwsWith(c.first, [&]() { refuseSchemeDefaultDictionaries(readFvSchemesText(at)); }, stopsOn + "default"),
                    simpleOnly, std::string(c.first) + " `" + std::string(c.second).substr(0, 12) + "` default dictionary: "
                    "refused by another solver's reader");
    }
}

int runChecks()
{
    dictionaryLegs();
    lookupLegs();
    readerLegs();
    pathLegs();
    for (const auto& t : tagged)
    {
        std::printf("TAGGED %s %d of %d red\n", t.first.c_str(), t.second.second, t.second.first);
    }
    std::printf("FAILURES %d of %d, %d of %d resolving checks\n", failures, checks, resolvingRed, resolving);
    return failures == 0 ? 0 : 1;
}

}   // namespace

int main(
    int argc,
    char** argv)
{
    const char* tmp = std::getenv("TMPDIR");
    const bool control = argc > 1 && std::string(argv[1]) == "--control";
    dir = std::string(tmp ? tmp : "/tmp") + (control ? "/brae_dict_entries_ctl" : "/brae_dict_entries");
    std::system(("rm -rf " + dir + " && mkdir -p " + dir).c_str());
    if (control)
    {
        return runChecks();
    }
    const int rc = runChecks();
    const std::string self = argv[0];
    const std::string out = dir + "/control.log";
    const int crc = std::system(("BRAE_CONTROL_DICT_ENTRIES_AS_WRITTEN=1 '" + self + "' --control > '" + out + "' 2>&1").c_str());
    std::ifstream in(out);
    std::string line;
    int red = -1;
    int total = -1;
    while (std::getline(in, line))
    {
        if (line.rfind("FAILURES ", 0) == 0)
        {
            std::sscanf(line.c_str(), "FAILURES %*d of %*d, %d of %d", &red, &total);
        }
    }
    std::printf("control: %d of %d resolving checks red (exit %d)\n", red, total, crc);
    const bool controlRed = crc != 0 && total == resolving && red == resolving;
    if (!controlRed)
    {
        std::printf("FAIL control: expected all %d resolving checks red under BRAE_CONTROL_DICT_ENTRIES_AS_WRITTEN=1\n",
                    resolving);
        std::ifstream again(out);
        while (std::getline(again, line))
        {
            std::printf("  | %s\n", line.c_str());
        }
    }
    // each tagged control: every check it tags red, and its INJECTED line said
    bool taggedRed = true;
    for (const auto& t : tagged)
    {
        const std::string log = dir + "/control-" + t.first + ".log";
        std::system((t.first + "=1 '" + self + "' --control > '" + log + "' 2>&1").c_str());
        std::ifstream in2(log);
        int r = -1;
        int n = -1;
        bool said = false;
        while (std::getline(in2, line))
        {
            said = said || line.rfind("CONTROL " + t.first + " INJECTED", 0) == 0;
            if (line.rfind("TAGGED " + t.first + " ", 0) == 0)
            {
                std::sscanf(line.c_str() + 8 + t.first.size(), "%d of %d", &r, &n);
            }
        }
        const bool ok = said && n == t.second.first && r == n;
        std::printf("%s control %s: %d of %d tagged checks red%s\n", ok ? "ok  " : "FAIL", t.first.c_str(), r, n,
                    said ? "" : ", no INJECTED line");
        taggedRed = taggedRed && ok;
    }
    return (rc == 0 && controlRed && taggedRed) ? 0 : 1;
}
