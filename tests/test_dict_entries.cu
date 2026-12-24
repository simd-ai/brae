// Repeated keywords and the inputMode directives in system/fvSchemes and system/fvSolution, as OpenFOAM v2412 reads them,
// through the resolver (resolveDictEntries) and every reader that takes the two files: the text readers (readFileExpanded,
// readFvSchemesText and the scheme parsers over it, the pimpleFoam ddt reader) and the dictionary reader (readDict).
// No GPU, no OpenFOAM.
//
// The reference is OpenFOAM's own `foamDictionary -expand` of each probe below (and `-entry` for the pattern lookups):
// a repeated block merged into the first, recursively, a repeated keyword replaced where the first stood (entryIO.C:345-
// 372, dictionary.C:632-708, :806-848); #inputMode overwrite, protect, warn and error and the one-entry #default, #merge,
// #overwrite, #warn and #error (inputMode.C); #remove (removeEntry.C); an #include read where it stands, its #inputMode
// kept after it. Under warn the read stops at the repeat, the rest of the file dropped (dictionary.C:700-707).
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

void stops(
    const std::string& name,
    const std::string& body,
    const std::string& message)
{
    bool said = false;
    try
    {
        resolveDictEntries(HEAD + body, name);
    }
    catch (const std::exception& e)
    {
        said = std::string(e.what()).find(message) != std::string::npos;
        std::printf("     (%s: %s)\n", name.c_str(), e.what());
    }
    check(said, true, name + ": stops with OpenFOAM's `" + message + "`");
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
