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
// place, the text readers' #include unexpanded) and requires every check marked `resolves` red there.
#include "foam_dict.cuh"
#include "scheme_parse.cuh"
#include "pimple_controls.cuh"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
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

// the pattern lookups through readDict, against foamDictionary -entry
void lookupLegs()
{
    const std::string f13 = caseWith("p13", {{"fvSolution", HEAD
        + "relaxationFactors { equations { \".*\" 0.5; \"U.*\" 0.6; \".*\" 0.7; } }\n"
          "solvers { \".*\" { solver A; } \"U.*\" { solver B; } \".*\" { solver C; tolerance 1; } }\n"
          "other { \"U\" 0.5; U 0.6; k 0.1; \"k\" 0.2; }\n"}});
    guarded("p13 a pattern replaced is searched first (equations/U, equations/k: 0.7)", false, [&]()
    {
        const FoamDict d = readDict(f13 + "/system/fvSolution");
        const FoamDict* eq = d.subDict("relaxationFactors")->subDict("equations");
        return eq->scalarOr("U", -1) == 0.7 && eq->scalarOr("k", -1) == 0.7;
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
    refused("p32 `$_defaults` holding `#remove`, after the dictionary's own entries",
            [&]() { readDict(carried + "/system/fvSolution"); }, "substitutes a block whose body holds a directive, after");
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

int runChecks()
{
    dictionaryLegs();
    lookupLegs();
    readerLegs();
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
    return (rc == 0 && controlRed) ? 0 : 1;
}
