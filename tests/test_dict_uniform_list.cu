// OpenFOAM's uniform list `N{v}` through every reader a dictionary or a boundary-condition entry passes through:
// the tokenizer (TokenStream), the dictionary reader (readDict / parseDictBody, its list getters and its $variable
// expansion) and the field reader (readField). No GPU, no OpenFOAM.
//
// UList::writeList writes a list of a contiguous type with two or more entries, all equal, as `N{v}` (UListIO.C:119-123),
// and List::readList reads it as N copies of v (ListIO.C:196-289, Istream.C:178-218). Before this test's fix the
// dictionary reader ended the entry at the `{`: `a 3{1.5};` became `a 3`, an entry named `{` holding 1.5, and the `}`
// closed the enclosing dictionary, so the entries after it moved up a level and the enclosing dictionary's own `}`
// closed the one above it. Nothing was said. The field reader stopped on the `{` (expected '(').
//
// CONTROL: the binary re-runs itself with BRAE_CONTROL_UNIFORM_LIST_SPLIT=1 (the tokens as before, the leaf ended at
// the `{`, no refusal) and requires the child to report failures: every check below that reads `N{v}` must go red
// under the old behaviour. The figure is printed (`control: N of M checks red`).
#include "foam_dict.cuh"
#include "foam_field_reader.cuh"
#include <cmath>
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

void check(
    bool ok,
    const std::string& what)
{
    ++checks;
    if (!ok)
    {
        ++failures;
        std::printf("FAIL %s\n", what.c_str());
    }
    else
    {
        std::printf("ok   %s\n", what.c_str());
    }
}

// a check whose body may throw: a throw is a failure, with its message
void guarded(
    const std::string& what,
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
        ok = false;
    }
    check(ok, what);
}

// the reader must REFUSE, and name the entry
void refused(
    const std::string& what,
    const std::function<void()>& body,
    const std::string& name)
{
    bool ok = false;
    try
    {
        body();
    }
    catch (const std::exception& e)
    {
        ok = std::string(e.what()).find(name) != std::string::npos;
        std::printf("     (%s: %s)\n", what.c_str(), e.what());
    }
    check(ok, what);
}

std::string dir;

std::string writeFile(
    const std::string& name,
    const std::string& body)
{
    const std::string path = dir + "/" + name;
    std::ofstream o(path);
    o << "FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       dictionary;\n"
      << "    object      " << name << ";\n}\n" << body;
    return path;
}

std::vector<std::string> tokens(const std::string& path)
{
    TokenStream ts(path);
    std::vector<std::string> out;
    while (!ts.eof())
    {
        out.push_back(ts.next());
    }
    return out;
}

std::string joined(const std::vector<std::string>& t)
{
    std::string s;
    for (const std::string& x : t)
    {
        s += (s.empty() ? "" : " ") + x;
    }
    return s;
}

bool same(
    const std::vector<scalar>& a,
    const std::vector<scalar>& b)
{
    if (a.size() != b.size())
    {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        if (a[i] != b[i])
        {
            return false;
        }
    }
    return true;
}

bool hasKey(
    const FoamDict& d,
    const std::string& key)
{
    for (const auto& l : d.leaves)
    {
        if (l.first == key)
        {
            return true;
        }
    }
    return false;
}

void tokenizerLegs()
{
    // the form as OpenFOAM writes it (no spaces), spaced, and across lines: N copies, the next entry intact
    const std::string a = writeFile("tokA", "a 3{1.5};\nnext 7;\n");
    guarded("tokens: `a 3{1.5};` is 3 ( 1.5 1.5 1.5 )", [&]
    {
        return joined(tokens(a)) == "a 3 ( 1.5 1.5 1.5 ) ; next 7 ;";
    });
    const std::string b = writeFile("tokB", "a 3 { 1.5 } ;\nnext 7;\n");
    guarded("tokens: spaced `3 { 1.5 }`", [&]
    {
        return joined(tokens(b)) == "a 3 ( 1.5 1.5 1.5 ) ; next 7 ;";
    });
    const std::string c = writeFile("tokC", "a\n3\n{\n1.5\n}\n;\nnext 7;\n");
    guarded("tokens: one token a line", [&]
    {
        return joined(tokens(c)) == "a 3 ( 1.5 1.5 1.5 ) ; next 7 ;";
    });
    // vector, label with its compound tag, word, a (scalar vector) pair, the empty list, and lists inside a list
    const std::string d = writeFile("tokD",
                                    "v 2{(1 2 3)};\n"
                                    "l List<label> 4{7};\n"
                                    "w 2{wall};\n"
                                    "p 2{(0.5 (1 0 0))};\n"
                                    "z 0{};\n"
                                    "n (2{1} 3{2});\n"
                                    "nn 2{2{4}};\n"
                                    "next 7;\n");
    guarded("tokens: vector, label, word, pair, empty, nested", [&]
    {
        return joined(tokens(d)) ==
            "v 2 ( ( 1 2 3 ) ( 1 2 3 ) ) ; "
            "l List<label> 4 ( 7 7 7 7 ) ; "
            "w 2 ( wall wall ) ; "
            "p 2 ( ( 0.5 ( 1 0 0 ) ) ( 0.5 ( 1 0 0 ) ) ) ; "
            "z 0 ( ) ; "
            "n ( 2 ( 1 1 ) 3 ( 2 2 2 ) ) ; "
            "nn 2 ( 2 ( 4 4 ) 2 ( 4 4 ) ) ; "
            "next 7 ;";
    });
    // the mark sits on the `(` of each written-out list at the top
    guarded("tokens: uniformListAt marks the written-out list", [&]
    {
        TokenStream ts(a);
        bool before = ts.uniformListAt();
        ts.next();
        ts.next();
        const bool at = ts.uniformListAt();
        ts.next();
        const bool after = ts.uniformListAt();
        return !before && at && !after;
    });
}

void dictionaryLegs()
{
    // a sub-dictionary holding the form, a sub-sub-dictionary after it, entries after both, and one at the top
    const std::string f = writeFile("dictA",
                                    "outer\n{\n"
                                    "    a       3{1.5};\n"
                                    "    b       7;\n"
                                    "    inner\n    {\n"
                                    "        c       2{(1 2 3)};\n"
                                    "        d       4;\n"
                                    "    }\n"
                                    "    e       5;\n"
                                    "    w       2{wall};\n"
                                    "    lw      List<word> 2(lower upper);\n"
                                    "    s       3(1 2 3);\n"
                                    "}\n"
                                    "after 9;\n");
    guarded("dict: `a 3{1.5}` reads 1.5 1.5 1.5", [&]
    {
        const FoamDict top = readDict(f);
        const FoamDict* o = top.subDict("outer");
        return o && same(o->scalarListOr("a", {}), {1.5, 1.5, 1.5});
    });
    guarded("dict: the entries after it stay in their dictionary", [&]
    {
        const FoamDict top = readDict(f);
        const FoamDict* o = top.subDict("outer");
        return o && o->scalarOr("b", -1) == 7 && o->scalarOr("e", -1) == 5 && !hasKey(*o, "{")
            && o->subDict("inner") && top.leaves.size() == 1 && top.leaves[0].first == "after"
            && top.scalarOr("after", -1) == 9;
    });
    guarded("dict: a vector list in a sub-sub-dictionary, and the entry after it", [&]
    {
        const FoamDict top = readDict(f);
        const FoamDict* o = top.subDict("outer");
        const FoamDict* in = o ? o->subDict("inner") : nullptr;
        return in && same(in->scalarListOr("c", {}), {1, 2, 3, 1, 2, 3}) && in->scalarOr("d", -1) == 4;
    });
    guarded("dict: word list `2{wall}` is wall wall; the list head is not a value", [&]
    {
        const FoamDict top = readDict(f);
        const FoamDict* o = top.subDict("outer");
        return o && o->wordListOr("w", {}) == std::vector<std::string>{"wall", "wall"}
            && o->wordListOr("lw", {}) == std::vector<std::string>{"lower", "upper"}
            && same(o->scalarListOr("s", {}), {1, 2, 3});
    });
    guarded("dict: the leaf is marked as written `N{v}`", [&]
    {
        const FoamDict top = readDict(f);
        const FoamDict* o = top.subDict("outer");
        return o && o->uniformLists.count("a") == 1 && o->uniformLists.count("w") == 1
            && o->uniformLists.count("s") == 0 && o->uniformLists.count("b") == 0;
    });
    // a $variable that names a uniform list, and a definition after it in a block; `$x` at the top level then names an
    // entry only blk holds: OpenFOAM stops, "Illegal dictionary entry or environment variable name x"
    // (primitiveEntry.C:127-167)
    const std::string m = writeFile("dictM",
                                    "h       3{1.5};\n"
                                    "blk\n{\n    x       2;\n}\n"
                                    "use     $h;\n");
    const std::string mx = writeFile("dictMx",
                                     "h       3{1.5};\n"
                                     "blk\n{\n    x       2;\n}\n"
                                     "use     $h;\n"
                                     "y       $x;\n");
    guarded("dict: `$h` of a uniform list expands to the list; `$x` of an entry only a block holds stops", [&]
    {
        TokenStream ts(m, /*expandVars=*/true);
        const FoamDict top = parseDictBody(ts, true);
        bool stops = false;
        try
        {
            TokenStream tx(mx, /*expandVars=*/true);
            parseDictBody(tx, true);
        }
        catch (const std::exception& e)
        {
            stops = std::string(e.what()).find("Illegal dictionary entry or environment variable name x")
                    != std::string::npos;
        }
        return same(top.scalarListOr("use", {}), {1.5, 1.5, 1.5}) && top.subDict("blk")
            && top.subDict("blk")->scalarOr("x", -1) == 2 && stops;
    });
    // shapes List::readList stops on: refused by name, not split
    for (const char* bad : {"bad 3{};\nnext 7;\n", "bad 0{1};\nnext 7;\n", "bad 3{1 2};\nnext 7;\n"})
    {
        const std::string g = writeFile("dictBad", bad);
        refused(std::string("dict: refuses `") + std::string(bad).substr(0, std::string(bad).find(';')) + "` by name",
                [&]
                {
                    readDict(g);
                },
                "'bad'");
    }
}

void fieldLegs()
{
    // the field reader: an internalField and patch values in the form, a patch after them
    const std::string s = writeFile("fieldS",
                                    "dimensions      [0 2 -2 0 0 0 0];\n"
                                    "internalField   nonuniform List<scalar> 4{0.25};\n"
                                    "boundaryField\n{\n"
                                    "    inlet\n    {\n"
                                    "        type            fixedValue;\n"
                                    "        value           nonuniform List<scalar> 3{2.5};\n"
                                    "    }\n"
                                    "    outlet\n    {\n"
                                    "        type            zeroGradient;\n"
                                    "    }\n"
                                    "}\n");
    guarded("field: scalar internalField and patch value in the form, the next patch read", [&]
    {
        const FieldData<scalar> fd = readField<scalar>(s);
        if (fd.internalUniform || !same(fd.internalField, {0.25, 0.25, 0.25, 0.25}) || fd.boundary.size() != 2)
        {
            return false;
        }
        const PatchFieldData<scalar>& in = fd.boundary[0];
        return in.name == "inlet" && !in.valueUniform && same(in.values, {2.5, 2.5, 2.5})
            && fd.boundary[1].name == "outlet" && fd.boundary[1].type == "zeroGradient";
    });
    const std::string v = writeFile("fieldV",
                                    "dimensions      [0 1 -1 0 0 0 0];\n"
                                    "internalField   uniform (0 0 0);\n"
                                    "boundaryField\n{\n"
                                    "    inlet\n    {\n"
                                    "        type            fixedValue;\n"
                                    "        value           nonuniform List<vector> 2{(1 2 3)};\n"
                                    "    }\n"
                                    "    outlet\n    {\n"
                                    "        type            zeroGradient;\n"
                                    "    }\n"
                                    "}\n");
    guarded("field: vector patch value in the form, the next patch read", [&]
    {
        const FieldData<vector> fd = readField<vector>(v);
        if (fd.boundary.size() != 2)
        {
            return false;
        }
        const PatchFieldData<vector>& in = fd.boundary[0];
        bool ok = in.values.size() == 2;
        for (const vector& x : in.values)
        {
            ok = ok && x.x == 1 && x.y == 2 && x.z == 3;
        }
        return ok && fd.boundary[1].name == "outlet";
    });
    // the boundary condition's own entries re-read through the dictionary reader, as outletMappedUniformInlet and the
    // other factories do (readDict(d.sourcePath)): a stored history in the form, and the patch after it
    const std::string h = writeFile("fieldH",
                                    "dimensions      [0 1 -1 0 0 0 0];\n"
                                    "internalField   uniform (0 0 0);\n"
                                    "boundaryField\n{\n"
                                    "    inlet\n    {\n"
                                    "        type            outletMappedUniformInlet;\n"
                                    "        outlets\n        {\n"
                                    "            outlet\n            {\n"
                                    "                mapField        List<vector> 3{(1 0 0)};\n"
                                    "                mapTime         List<scalar> 3(0.1 0.2 0.3);\n"
                                    "            }\n"
                                    "        }\n"
                                    "        value           uniform (1 0 0);\n"
                                    "    }\n"
                                    "    outlet\n    {\n"
                                    "        type            zeroGradient;\n"
                                    "    }\n"
                                    "}\n");
    guarded("field dict: a history `List<vector> 3{(1 0 0)}`, the entries and patch after it", [&]
    {
        const FoamDict top = readDict(h);
        const FoamDict* bf = top.subDict("boundaryField");
        const FoamDict* in = bf ? bf->subDict("inlet") : nullptr;
        const FoamDict* os = in ? in->subDict("outlets") : nullptr;
        const FoamDict* o = os ? os->subDict("outlet") : nullptr;
        return o && same(o->scalarListOr("mapField", {}), {1, 0, 0, 1, 0, 0, 1, 0, 0})
            && same(o->scalarListOr("mapTime", {}), {0.1, 0.2, 0.3}) && in->found("value")
            && bf->subDict("outlet") && bf->leaves.empty();
    });
}

// OpenFOAM v2412's own write: tests/data/dict_uniform_list/U is the U pimpleFoam wrote at 0.04 s on the bc_rows fixture's
// arm pimpleFoam/outletMappedUniformInlet U_inlet_timeDelay_uniformList (local OpenFOAM, 2026-12-17), its history written
// `mapField List<vector> 2{(10 0 0)};` (UListIO.C:119-123), which OpenFOAM's List::readList reads as two (10 0 0)
void openfoamWriteLeg()
{
    const std::string path = std::string(DICT_UNIFORM_LIST_DATA) + "/U";
    guarded("OpenFOAM's write: history 2{(10 0 0)} as two copies, the entries and patches after it", [&]
    {
        const FoamDict top = readDict(path);
        const FoamDict* bf = top.subDict("boundaryField");
        const FoamDict* in = bf ? bf->subDict("inlet") : nullptr;
        const FoamDict* os = in ? in->subDict("outlets") : nullptr;
        const FoamDict* o = os ? os->subDict("outlet") : nullptr;
        if (!o || !same(o->scalarListOr("mapField", {}), {10, 0, 0, 10, 0, 0}))
        {
            return false;
        }
        if (!same(o->scalarListOr("mapTime", {}), {0.042000000000000003, 0.046000000000000006}))
        {
            return false;
        }
        bool patches = bf->leaves.empty() && os->leaves.empty() && os->subs.size() == 1;
        for (const char* name : {"inlet", "outlet", "top", "bottom", "frontAndBack"})
        {
            patches = patches && bf->subDict(name);
        }
        const FieldData<vector> fd = readField<vector>(path);
        return patches && same(in->scalarListOr("value", {}), {10, 0, 0}) && fd.internalField.size() == 640
            && fd.boundary.size() == 5 && fd.boundary[1].name == "outlet";
    });
}

int runChecks()
{
    tokenizerLegs();
    dictionaryLegs();
    fieldLegs();
    openfoamWriteLeg();
    std::printf("FAILURES %d of %d\n", failures, checks);
    return failures == 0 ? 0 : 1;
}

}   // namespace

int main(
    int argc,
    char** argv)
{
    const char* tmp = std::getenv("TMPDIR");
    const bool control = argc > 1 && std::string(argv[1]) == "--control";
    dir = std::string(tmp ? tmp : "/tmp") + (control ? "/brae_uniform_list_ctl" : "/brae_uniform_list");
    std::system(("rm -rf " + dir + " && mkdir -p " + dir).c_str());
    if (control)
    {
        return runChecks();
    }
    const int rc = runChecks();
    // the control: the same checks with the old behaviour must go red; every check reads the form, except the three
    // refusals' shapes, which the old reader split too, so all are expected red
    const std::string self = argv[0];
    const std::string out = dir + "/control.log";
    const int crc = std::system(("BRAE_CONTROL_UNIFORM_LIST_SPLIT=1 '" + self + "' --control > '" + out + "' 2>&1").c_str());
    std::ifstream in(out);
    std::string line;
    int red = -1;
    int total = -1;
    while (std::getline(in, line))
    {
        if (line.rfind("FAILURES ", 0) == 0)
        {
            std::sscanf(line.c_str(), "FAILURES %d of %d", &red, &total);
        }
    }
    std::printf("control: %d of %d checks red (exit %d)\n", red, total, crc);
    // every check reads the form, so every one must go red without the fix
    const bool controlRed = crc != 0 && total == checks && red == checks;
    if (!controlRed)
    {
        std::printf("FAIL control: expected all %d checks red under BRAE_CONTROL_UNIFORM_LIST_SPLIT=1\n", checks);
        std::ifstream again(out);
        while (std::getline(again, line))
        {
            std::printf("  | %s\n", line.c_str());
        }
    }
    return (rc == 0 && controlRed) ? 0 : 1;
}
