/*---------------------------------------------------------------------------*\
Application
    evalFunction1

Description
    Prints OpenFOAM's own Function1 value(t) and integrate(a, b) for every entry of a dictionary (evalFunction1.H), the
    oracle of brae's Function1 evaluator, and with -write the entries the dictionary's `writes` names as
    Function1<Type>::writeData writes them. Run in a case:  evalFunction1 -dict <file> [-out <file>] [-write <file>]
\*---------------------------------------------------------------------------*/

#include "argList.H"
#include "Time.H"
#include "IOdictionary.H"
#include "IFstream.H"
#include "evalFunction1.H"

using namespace Foam;

int main(int argc, char *argv[])
{
    argList::addOption("dict", "file", "the dictionary of Function1 entries");
    argList::addOption("out", "file", "where to write (default: stdout)");
    argList::addOption("write", "file", "where to write the `writes` entries' writeData");
    #include "setRootCase.H"
    #include "createTime.H"

    const fileName dictPath(args.get<fileName>("dict").expand());
    IFstream is(dictPath);
    const dictionary top(is);
    if (args.found("out"))
    {
        OFstream os(args.get<fileName>("out"));
        evalFunction1s(top, os);
    }
    else
    {
        evalFunction1s(top, Sout);
    }
    if (args.found("write"))
    {
        OFstream ws(args.get<fileName>("write"));
        writeFunction1s(top, ws);
    }
    return 0;
}
