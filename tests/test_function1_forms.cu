// brae's Function1 evaluator (function1New + Function1Of, function1_new.cuh) on a dictionary of Function1 entries, printed
// in the form tools/evalFunction1/evalFunction1.H prints OpenFOAM's: `F1 <name> value <t> <v...>`,
// `F1 <name> integrate <a> <b> <v...>`, %.17g, and `error` where the entry, the value or the integral is refused (OpenFOAM
// stops on each of those). tests/function1_forms_vs_openfoam.sh compares the two.
// Every scalar table (inline, dictionary, tableFile, csvFile) is also built as the readers' own Function1::table with its
// keys, and its value() at every time must be the shared parser's to the bit, refusals alike: the boundary readers'
// inline tables run that path, which the comparison with OpenFOAM does not reach otherwise. A difference is named on
// stderr and the run exits 3.
// With a write file, each function the dictionary's `writes` names is written there as a restart writes it
// (Function1Of::write, key `f`, indent ""), between `F1W <name>` and `F1W end`, the form
// tools/evalFunction1/evalFunction1.H prints OpenFOAM's writeData in.
//   test_function1_forms <dictionary> <case directory> [<out file> [<write file>]]
#include "foam_dict.cuh"
#include "function1_new.cuh"
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace brae;

namespace {

std::string num(scalar s)
{
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", s);
    return std::string(buf);
}

std::string nums(scalar v)
{
    return num(v);
}

std::string nums(const vector& v)
{
    return num(v.x) + " " + num(v.y) + " " + num(v.z);
}

std::vector<scalar> scalarList(
    const FoamDict& d,
    const std::string& key)
{
    std::vector<scalar> out;
    const std::vector<std::string>* v = d.find(key);
    if (!v)
    {
        throw std::runtime_error("no `" + key + "` in the dictionary");
    }
    for (const std::string& t : *v)
    {
        if (t != "(" && t != ")")
        {
            out.push_back(static_cast<scalar>(foamReadScalar(t)));
        }
    }
    return out;
}

int fastPathDifferences = 0;

// the readers' Function1::table (function1.cuh) against the shared parser's table on the same points and keys
void fastPathIdentity(
    const std::string& name,
    const Function1Of<scalar>& f,
    const std::vector<scalar>& times)
{
    if (f.kind != Function1Kind::table)
    {
        return;
    }
    Function1 fast = Function1::table(f.table);
    fast.setTableKeys(f.keys);
    for (const scalar t : times)
    {
        bool generalRefused = false;
        bool fastRefused = false;
        scalar g = 0;
        scalar q = 0;
        try
        {
            g = f.value(t);
        }
        catch (const std::exception&)
        {
            generalRefused = true;
        }
        try
        {
            q = fast.value(t);
        }
        catch (const std::exception&)
        {
            fastRefused = true;
        }
        const bool same = generalRefused == fastRefused && (generalRefused || std::memcmp(&g, &q, sizeof(scalar)) == 0);
        if (!same)
        {
            ++fastPathDifferences;
            std::fprintf(stderr,
                         "fast path %s at %s: shared parser %s, Function1::table %s\n",
                         name.c_str(),
                         num(t).c_str(),
                         generalRefused ? "refuses" : num(g).c_str(),
                         fastRefused ? "refuses" : num(q).c_str());
        }
    }
}

void fastPathIdentity(
    const std::string&,
    const Function1Of<vector>&,
    const std::vector<scalar>&)
{
}

template<class Type>
void evalOne(
    std::FILE* os,
    const std::string& name,
    const FoamDict& d,
    const Function1Context& ctx,
    const std::vector<scalar>& times,
    const std::vector<scalar>& ab)
{
    std::shared_ptr<const Function1Of<Type>> f;
    try
    {
        f = function1New<Type>("f", d, ctx, true);
    }
    catch (const std::exception& e)
    {
        std::fprintf(os, "F1 %s construct error\n", name.c_str());
        std::fprintf(stderr, "%s: %s\n", name.c_str(), e.what());
        return;
    }
    fastPathIdentity(name, *f, times);
    for (const scalar t : times)
    {
        try
        {
            const Type v = f->value(t);
            std::fprintf(os, "F1 %s value %s %s\n", name.c_str(), num(t).c_str(), nums(v).c_str());
        }
        catch (const std::exception& e)
        {
            std::fprintf(os, "F1 %s value %s error\n", name.c_str(), num(t).c_str());
            std::fprintf(stderr, "%s value: %s\n", name.c_str(), e.what());
        }
    }
    for (std::size_t i = 0; i + 1 < ab.size(); i += 2)
    {
        try
        {
            const Type v = f->integrate(ab[i], ab[i + 1]);
            std::fprintf(os,
                         "F1 %s integrate %s %s %s\n",
                         name.c_str(),
                         num(ab[i]).c_str(),
                         num(ab[i + 1]).c_str(),
                         nums(v).c_str());
        }
        catch (const std::exception& e)
        {
            std::fprintf(os, "F1 %s integrate %s %s error\n", name.c_str(), num(ab[i]).c_str(), num(ab[i + 1]).c_str());
            std::fprintf(stderr, "%s integrate: %s\n", name.c_str(), e.what());
        }
    }
}

template<class Type>
void writeOne(
    std::ostream& os,
    const std::string& name,
    const FoamDict& d,
    const Function1Context& ctx)
{
    os << "F1W " << name << "\n";
    try
    {
        const std::shared_ptr<const Function1Of<Type>> f = function1New<Type>("f", d, ctx, true);
        f->write(os, "f", "", [](std::ostream& o, scalar v) { o << num(v); });
    }
    catch (const std::exception& e)
    {
        os << "construct error\n";
        std::fprintf(stderr, "%s write: %s\n", name.c_str(), e.what());
    }
    os << "F1W end\n";
}

}   // namespace

int main(
    int argc,
    char** argv)
{
    if (argc < 3)
    {
        std::fprintf(stderr, "usage: %s <dictionary> <case directory> [<out file>]\n", argv[0]);
        return 2;
    }
    const FoamDict top = readDict(argv[1]);
    const std::vector<scalar> times = scalarList(top, "times");
    const std::vector<scalar> ab = scalarList(top, "intervals");
    const FoamDict* fns = top.subDict("functions");
    if (!fns)
    {
        std::fprintf(stderr, "no `functions` in %s\n", argv[1]);
        return 2;
    }
    std::FILE* os = argc > 3 ? std::fopen(argv[3], "w") : stdout;
    if (!os)
    {
        std::fprintf(stderr, "cannot write %s\n", argv[3]);
        return 2;
    }
    for (const auto& s : fns->subs)
    {
        Function1Context ctx;
        ctx.who = "function " + s.first + ": ";
        ctx.caseDir = argv[2];
        const std::string vt = s.second.wordOr("valueType", "scalar");
        if (vt == "scalar")
        {
            evalOne<scalar>(os, s.first, s.second, ctx, times, ab);
        }
        else
        {
            evalOne<vector>(os, s.first, s.second, ctx, times, ab);
        }
    }
    if (os != stdout)
    {
        std::fclose(os);
    }
    if (argc > 4)
    {
        std::ofstream ws(argv[4]);
        const std::vector<std::string>* writes = top.find("writes");
        if (!ws.good() || !writes)
        {
            std::fprintf(stderr, "cannot write %s, or no `writes` in %s\n", argv[4], argv[1]);
            return 2;
        }
        for (const std::string& name : *writes)
        {
            if (name == "(" || name == ")")
            {
                continue;
            }
            const FoamDict* d = fns->subDict(name);
            if (!d)
            {
                std::fprintf(stderr, "`writes` names %s, which is not a function\n", name.c_str());
                return 2;
            }
            Function1Context ctx;
            ctx.who = "function " + name + ": ";
            ctx.caseDir = argv[2];
            if (d->wordOr("valueType", "scalar") == "scalar")
            {
                writeOne<scalar>(ws, name, *d, ctx);
            }
            else
            {
                writeOne<vector>(ws, name, *d, ctx);
            }
        }
    }
    // the readers' Function1::table on an out-of-order table: it must stop as TableBase::initialise does
    // (TableBase.C:110-137); the shared parser's tableOutOfOrder entry is held to OpenFOAM's refusal by the gate
    try
    {
        const Function1 unordered = Function1::table({{0, 1}, {1, 2}, {0.5, 3}});
        std::fprintf(stderr, "fast path: Function1::table ran an out-of-order table (%.17g at 0.75)\n",
                     unordered.value(0.75));
        return 4;
    }
    catch (const std::exception& e)
    {
        if (std::string(e.what()).find("out-of-order value: 0.5 at index 2") == std::string::npos)
        {
            std::fprintf(stderr, "fast path: Function1::table stopped on an out-of-order table but said: %s\n",
                         e.what());
            return 4;
        }
    }
    if (fastPathDifferences > 0)
    {
        std::fprintf(stderr, "fast path: %d values of Function1::table differ from the shared parser's\n",
                     fastPathDifferences);
        return 3;
    }
    return 0;
}
