/*---------------------------------------------------------------------------*\
    evalFunction1s: OpenFOAM's own Function1<Type>::New, value() and integrate() on every entry of a dictionary, the
    oracle of brae's evaluator (tests/function1_forms_vs_openfoam.sh). Included by the utility evalFunction1.C and by
    the gate's coded function object, so both print with this one routine.

    The dictionary:
        times     (t0 t1 ...);                    value(t) at each
        intervals ((a b) ...);                    integrate(a, b) at each
        functions
        {
            <name> { valueType scalar|vector; f <a Function1 entry>; [fCoeffs { ... }] }
        }
    One line a result, `F1 <name> value <t> <v...>`, `F1 <name> integrate <a> <b> <v...>`, every number %.17g; a
    construction that stops OpenFOAM is caught (FatalError.throwing) and printed `error`. Each value() and integrate()
    runs in a forked child: NotImplemented (Function1.C:77-91, the integrate() of the sine family, scale and the ramps)
    aborts the process whatever FatalError.throwing says (error::simpleExit), so the child aborting is the `error`.

    writeFunction1s: for each name in the dictionary's optional `writes (<name> ...);`, the entry as OpenFOAM writes it
    for a restart, Function1<Type>::writeData (a patch field's write calls it: uniformFixedValueFvPatchField.C:186-191),
    between a line `F1W <name>` and a line `F1W end`; the stream starts at indent 0, as brae's writer is called with
    indent "".
\*---------------------------------------------------------------------------*/

#include "Function1.H"
#include "OFstream.H"
#include <cstdio>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

namespace evalFunction1Detail
{

inline Foam::string num(const Foam::scalar s)
{
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", s);
    return Foam::string(buf);
}

template<class Type>
Foam::string nums(const Type& v)
{
    Foam::string out;
    for (Foam::direction c = 0; c < Foam::pTraits<Type>::nComponents; ++c)
    {
        out += (c ? " " : "") + num(Foam::component(v, c));
    }
    return out;
}

// call() in a child process; true and its result when the child returned one
template<class Type, class Call>
bool inChild(const Call& call, Type& out)
{
    int fds[2];
    if (::pipe(fds) != 0)
    {
        return false;
    }
    const pid_t pid = ::fork();
    if (pid == 0)
    {
        ::close(fds[0]);
        int rc = 1;
        try
        {
            const Type v = call();
            if (::write(fds[1], &v, sizeof(Type)) == ssize_t(sizeof(Type)))
            {
                rc = 0;
            }
        }
        catch (...)
        {
        }
        ::_exit(rc);
    }
    ::close(fds[1]);
    Type v;
    const ssize_t n = ::read(fds[0], &v, sizeof(Type));
    ::close(fds[0]);
    int st = 0;
    ::waitpid(pid, &st, 0);
    if (n == ssize_t(sizeof(Type)) && WIFEXITED(st) && WEXITSTATUS(st) == 0)
    {
        out = v;
        return true;
    }
    return false;
}

template<class Type>
void evalOne
(
    Foam::Ostream& os,
    const Foam::word& name,
    const Foam::dictionary& d,
    const Foam::scalarList& times,
    const Foam::List<Foam::Pair<Foam::scalar>>& intervals
)
{
    using namespace Foam;
    autoPtr<Function1<Type>> f;
    try
    {
        f = Function1<Type>::New("f", d);
    }
    catch (const Foam::error& err)
    {
        os << "F1 " << name << " construct error" << nl;
        return;
    }
    const Function1<Type>& fn = *f;
    for (const scalar t : times)
    {
        Type v;
        if (inChild<Type>([&]() { return fn.value(t); }, v))
        {
            os << "F1 " << name << " value " << num(t).c_str() << " " << nums(v).c_str() << nl;
        }
        else
        {
            os << "F1 " << name << " value " << num(t).c_str() << " error" << nl;
        }
    }
    for (const Pair<scalar>& ab : intervals)
    {
        Type v;
        const scalar a = ab.first();
        const scalar b = ab.second();
        if (inChild<Type>([&]() { return fn.integrate(a, b); }, v))
        {
            os  << "F1 " << name << " integrate " << num(a).c_str() << " " << num(b).c_str() << " "
                << nums(v).c_str() << nl;
        }
        else
        {
            os  << "F1 " << name << " integrate " << num(a).c_str() << " " << num(b).c_str() << " error" << nl;
        }
    }
}

template<class Type>
void writeOne
(
    Foam::Ostream& os,
    const Foam::word& name,
    const Foam::dictionary& d
)
{
    using namespace Foam;
    os << "F1W " << name.c_str() << nl;
    try
    {
        autoPtr<Function1<Type>> f(Function1<Type>::New("f", d));
        f->writeData(os);
    }
    catch (const Foam::error& err)
    {
        os << "construct error" << nl;
    }
    os << "F1W end" << nl;
}

} // End namespace evalFunction1Detail


inline void evalFunction1s(const Foam::dictionary& top, Foam::Ostream& os)
{
    using namespace Foam;
    const scalarList times(top.get<scalarList>("times"));
    const List<Pair<scalar>> intervals(top.get<List<Pair<scalar>>>("intervals"));
    const dictionary& fns = top.subDict("functions");
    const bool wasThrowing = FatalError.throwing(true);
    const bool wasIOThrowing = FatalIOError.throwing(true);
    for (const entry& e : fns)
    {
        if (!e.isDict())
        {
            continue;
        }
        const dictionary& d = e.dict();
        const word vt(d.get<word>("valueType"));
        if (vt == "scalar")
        {
            evalFunction1Detail::evalOne<scalar>(os, e.keyword(), d, times, intervals);
        }
        else
        {
            evalFunction1Detail::evalOne<vector>(os, e.keyword(), d, times, intervals);
        }
    }
    FatalError.throwing(wasThrowing);
    FatalIOError.throwing(wasIOThrowing);
}


inline void writeFunction1s(const Foam::dictionary& top, Foam::Ostream& os)
{
    using namespace Foam;
    if (!top.found("writes"))
    {
        return;
    }
    const wordList writes(top.get<wordList>("writes"));
    const dictionary& fns = top.subDict("functions");
    const bool wasThrowing = FatalError.throwing(true);
    const bool wasIOThrowing = FatalIOError.throwing(true);
    for (const word& name : writes)
    {
        const dictionary& d = fns.subDict(name);
        const word vt(d.get<word>("valueType"));
        if (vt == "scalar")
        {
            evalFunction1Detail::writeOne<scalar>(os, name, d);
        }
        else
        {
            evalFunction1Detail::writeOne<vector>(os, name, d);
        }
    }
    FatalError.throwing(wasThrowing);
    FatalIOError.throwing(wasIOThrowing);
}
