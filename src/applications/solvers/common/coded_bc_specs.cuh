#pragma once
// The coded conditions (codedFixedValue, codedMixed) as a field file holds them, and the state a codedMixed (or
// exprMixed) patch writes, shared by every driver that runs them: DeviceSimpleSolver's (coded_bc_setup.cuh), interFoam's
// device loop (inter_coded_bc_cpp.cuh) and rhoCentralFoam's device arm (rhoCentralStep.cu). No solver header here, so a
// driver that does not build DeviceSimpleSolver can read and write the conditions too.

#include "coded_patch_entries.cuh"     // readPatchDicts: a coded patch's entries as text
#include "foam_field_writer.cuh"       // writeFieldValue, formatFoamValue: the mixed state entries

#include <cstddef>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace brae {

// A coded (codedFixedValue / codedMixed) patch parsed from a field file: the patch name, the `code #{ ... #}` body, the
// kernel `name`, and whether it is a mixed (Robin) BC (the snippet also sets valueFraction `vf`).
struct CodedBCSpec { std::string patch, code, name; bool mixed = false; };

// Scan a field file's boundaryField for codedFixedValue / codedMixed patches, extracting each patch's code snippet +
// name, from the patch's own top-level entries (coded_patch_entries.cuh). This took the FIRST `#{` in the patch for
// its code and the first "name" anywhere in it for its name: a `codeInclude #{ ... #}` written before `code` became
// the snippet, and a snippet mentioning a name gave the kernel a piece of it. Refused by name: a condition without an
// inline `code`, whose code OpenFOAM reads from system/codeDict (codedFixedValueFvPatchField.C:72-83,
// codedMixedFvPatchField.C:72-83), which brae does not read -- it compiled an empty body before; and `localCode`, which
// OpenFOAM compiles into the library beside the snippet (fixedValueFvPatchFieldTemplate.C and
// mixedFvPatchFieldTemplate.C, `${localCode}`) and NVRTC never sees. Empty if none.
inline std::vector<CodedBCSpec> parseCodedBCs(const std::string& fieldPath)
{
    std::vector<CodedBCSpec> out;
    for (const CodedPatchDict& d : readPatchDicts(fieldPath))
    {
        const std::string* type = d.find("type");
        if (!type || (*type != "codedFixedValue" && *type != "codedMixed"))
        {
            continue;
        }
        CodedBCSpec s;
        s.patch = d.key;
        s.mixed = (*type == "codedMixed");
        s.name = codedName(d);
        const std::string* code = d.find("code");
        if (!code || !verbatimBody(*code, s.code))
        {
            throw std::runtime_error("brae: " + *type + " patch '" + d.key + "' in " + fieldPath + " has no inline `code`; "
                                     "OpenFOAM then reads it from system/codeDict (" + *type + "FvPatchField.C:72-83, "
                                     "codeDict()), which brae does not read. Refusing rather than compiling an empty "
                                     "snippet.");
        }
        if (d.find("localCode"))
        {
            throw std::runtime_error("brae: " + *type + " patch '" + d.key + "' in " + fieldPath + " has `localCode`, which "
                                     "OpenFOAM compiles into the condition's library beside the snippet; brae compiles the "
                                     "snippet alone on the device (NVRTC). Refusing rather than dropping it.");
        }
        if (s.name.empty())
        {
            s.name = "coded_" + s.patch;
        }
        out.push_back(std::move(s));
    }
    return out;
}

// One mixed patch's state as mixedFvPatchField::write emits it before the value: refValue, refGradient, valueFraction
// and source (mixedFvPatchField.C:314-323), which codedMixed's and exprMixed's write() emit as the parent's entries
// (codedMixedFvPatchField.C:315-321, exprMixedFvPatchField.C:386-393). `refValue` and `refGrad` hold `comps` values a
// face (3 on a vector field), `valueFraction` one. A restart's mixed constructor builds the patch from the first three
// and evaluates (mixedFvPatchField.C:113-137), so they must be the solver's, not the file's. source is zero, as mixed's
// constructor sets it and nothing in v2412 changes it (mixedFvPatchField.C:93). Each entry `uniform` where every face is
// equal (Field::writeEntry).
template <typename T>
inline std::string mixedStateWriteEntry(
    const std::vector<scalar>& refValue,
    const std::vector<scalar>& refGrad,
    const std::vector<scalar>& valueFraction,
    int comps,
    int precision)
{
    auto field = [&](const std::vector<scalar>& flat)
    {
        std::vector<T> v(flat.size() / static_cast<std::size_t>(comps));
        for (std::size_t i = 0; i < v.size(); ++i)
        {
            if constexpr (std::is_same_v<T, vector>)
            {
                v[i] = vector{flat[3 * i], flat[3 * i + 1], flat[3 * i + 2]};
            }
            else
            {
                v[i] = flat[i];
            }
        }
        return v;
    };
    // Field::writeEntry's choice: `uniform` when every element is equal
    auto equal = [](const auto& a, const auto& b)
    {
        if constexpr (std::is_same_v<std::decay_t<decltype(a)>, vector>)
        {
            return a.x == b.x && a.y == b.y && a.z == b.z;
        }
        else
        {
            return a == b;
        }
    };
    std::ostringstream os;
    os << std::setprecision(precision);
    auto entry = [&](const char* key, const auto& v)
    {
        bool uniform = !v.empty();
        for (const auto& x : v)
        {
            uniform = uniform && equal(x, v.front());
        }
        os << "        " << key << std::string(16 - std::string(key).size(), ' ');
        using E = typename std::decay_t<decltype(v)>::value_type;
        writeFieldValue(os, uniform, uniform ? v.front() : E{}, v);
    };
    entry("refValue", field(refValue));
    entry("refGradient", field(refGrad));
    entry("valueFraction", valueFraction);
    os << "        source          uniform ";
    formatFoamValue(os, T{});
    os << ";\n";
    return os.str();
}

} // namespace brae
