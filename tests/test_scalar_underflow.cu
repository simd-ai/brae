// A scalar within 1e-300 of zero reads as 0 on every path that turns a case's text into a number, as OpenFOAM's tokenizer
// reads it (ISstream.C:782 readScalar -> Scalar.C:104-109, `parsed >= -ScalarVSMALL && parsed <= ScalarVSMALL ? 0`,
// doubleScalar.H:64 VSMALL 1e-300). TokenStream::nextScalar did; the dictionary's scalarOr and scalarListOr and the field
// reader's entries took std::stod, which kept 1e-300 and THREW on 1e-310 (glibc's strtod flags an underflow with ERANGE),
// where OpenFOAM reads both as 0.
//
// ORACLE: OpenFOAM v2412's foamDictionary on the dictionary this test writes prints `a` 0, `b` 0, `c` 0, `d` 2e-300 and the
// list (0 2 0) (checked by hand with `foamDictionary -entry <key> -value`; the rule is the one line above).
// FAIL-PROOF: BRAE_CONTROL_SCALAR_UNDERFLOW_KEPT=1 must turn the `a`, `b`, the list and the omega legs red.
#include "foam_dict.cuh"
#include "foam_field_reader.cuh"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

using namespace brae;

namespace
{
int failures = 0;

void check(const char* what, bool ok, double got)
{
    std::printf("  %-64s %s  (%.17g)\n", what, ok ? "ok" : "FAIL", got);
    if (!ok)
    {
        ++failures;
    }
}
} // namespace

int main()
{
    const std::string dir = std::string(std::getenv("TMPDIR") ? std::getenv("TMPDIR") : "/tmp")
                          + "/brae_scalar_underflow_" + std::to_string(static_cast<long>(std::rand()));
    std::system(("mkdir -p " + dir).c_str());

    const std::string dictPath = dir + "/underflowDict";
    {
        std::ofstream o(dictPath);
        o << "FoamFile { version 2.0; format ascii; class dictionary; object underflowDict; }\n"
          << "a 1e-300;\nb -1e-300;\nc 1e-310;\nd 2e-300;\ne 1.5;\nl (1e-300 2 -1e-310);\n";
    }
    const FoamDict d = readDict(dictPath);
    double v = -1;
    try
    {
        v = d.scalarOr("a", -1);
        check("scalarOr: 1e-300 reads as 0", v == 0.0, v);
        v = d.scalarOr("b", -1);
        check("scalarOr: -1e-300 reads as 0", v == 0.0, v);
        v = d.scalarOr("d", -1);
        check("scalarOr: 2e-300 is kept", v == 2e-300, v);
        v = d.scalarOr("e", -1);
        check("scalarOr: 1.5 is kept", v == 1.5, v);
    }
    catch (const std::exception& ex)
    {
        std::printf("  scalarOr threw: %s\n", ex.what());
        ++failures;
    }
    try
    {
        v = d.scalarOr("c", -1);
        check("scalarOr: 1e-310 reads as 0 (std::stod threw here)", v == 0.0, v);
    }
    catch (const std::exception& ex)
    {
        std::printf("  scalarOr: 1e-310 threw: %s  FAIL\n", ex.what());
        ++failures;
    }
    try
    {
        const std::vector<scalar> l = d.scalarListOr("l", {});
        const bool ok = l.size() == 3 && l[0] == 0.0 && l[1] == 2.0 && l[2] == 0.0;
        check("scalarListOr: (1e-300 2 -1e-310) reads as (0 2 0)", ok, l.empty() ? -1.0 : l[0]);
    }
    catch (const std::exception& ex)
    {
        std::printf("  scalarListOr threw: %s  FAIL\n", ex.what());
        ++failures;
    }

    // the field reader's own entries: rotatingWallVelocity's omega goes through the path that took std::stod
    const std::string fieldPath = dir + "/U";
    {
        std::ofstream o(fieldPath);
        o << "FoamFile { version 2.0; format ascii; class volVectorField; object U; }\n"
          << "dimensions [0 1 -1 0 0 0 0];\ninternalField uniform (0 0 0);\nboundaryField\n{\n"
          << "    wall { type rotatingWallVelocity; origin (0 0 0); axis (0 0 1); omega 1e-300; value uniform (0 0 0); }\n"
          << "    tiny { type rotatingWallVelocity; origin (0 0 0); axis (0 0 1); omega constant 1e-310; "
             "value uniform (0 0 0); }\n"
          << "}\n";
    }
    try
    {
        const FieldData<vector> f = readField<vector>(fieldPath);
        const bool two = f.boundary.size() == 2;
        check("field reader: rotatingWallVelocity omega 1e-300 reads as 0", two && f.boundary[0].rwOmega == 0.0,
              two ? f.boundary[0].rwOmega : -1.0);
        check("field reader: omega constant 1e-310 reads as 0 (std::stod threw here)", two && f.boundary[1].rwOmega == 0.0,
              two ? f.boundary[1].rwOmega : -1.0);
    }
    catch (const std::exception& ex)
    {
        std::printf("  readField threw: %s  FAIL\n", ex.what());
        ++failures;
    }

    // a word is still not a number, and an overflow still is an error, as std::stod had them
    bool threwWord = false;
    try
    {
        (void)foamReadScalar("uniform");
    }
    catch (const std::invalid_argument&)
    {
        threwWord = true;
    }
    check("foamReadScalar: a word throws std::invalid_argument", threwWord, 0.0);
    bool threwHuge = false;
    try
    {
        (void)foamReadScalar("1e400");
    }
    catch (const std::out_of_range&)
    {
        threwHuge = true;
    }
    check("foamReadScalar: 1e400 throws std::out_of_range", threwHuge, 0.0);

    std::system(("rm -rf " + dir).c_str());
    std::printf("scalar_underflow: %d failures\n", failures);
    return failures ? 1 : 0;
}
