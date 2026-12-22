#pragma once
// The coded conditions (codedFixedValue, codedMixed) as a field file holds them, and the state a codedMixed (or
// exprMixed) patch writes, shared by every driver that runs them: DeviceSimpleSolver's (coded_bc_setup.cuh), interFoam's
// device loop (inter_coded_bc_cpp.cuh) and rhoCentralFoam's device arm (rhoCentralStep.cu). No solver header here, so a
// driver that does not build DeviceSimpleSolver can read and write the conditions too.

#include "coded_patch_entries.cuh"     // readPatchDicts: a coded patch's entries as text
#include "device_coded_bc.cuh"         // CodedBcExtras: codeInclude, codeOptions' macros, codeContext
#include "foam_field_writer.cuh"       // writeFieldValue, formatFoamValue: the mixed state entries

#include <cstddef>
#include <cstdlib>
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
struct CodedBCSpec
{
    std::string patch;
    std::string code;
    std::string name;
    bool mixed = false;
    CodedBcExtras extras;
};

// codeContext's entries, key and value text with its whitespace collapsed, from the sub-dictionary's raw text; a
// sub-dictionary entry is left out (get<T> reads none of the types brae carries from one)
inline std::vector<std::pair<std::string, std::string>> codeContextEntries(const std::string& raw)
{
    std::vector<std::pair<std::string, std::string>> out;
    const std::size_t a = raw.find('{');
    const std::size_t b = raw.rfind('}');
    if (a == std::string::npos || b == std::string::npos || b <= a)
    {
        return out;
    }
    const std::string t = raw.substr(a + 1, b - a - 1);
    std::size_t p = 0;
    while (true)
    {
        p = codedEntries::skip(t, p);
        if (p >= t.size())
        {
            break;
        }
        const std::size_t k0 = p;
        while (p < t.size() && !codedEntries::space(t[p]) && t[p] != ';' && t[p] != '{' && t[p] != '(')
        {
            ++p;
        }
        const std::string key = t.substr(k0, p - k0);
        p = codedEntries::skip(t, p);
        const std::size_t v0 = p;
        const bool dict = p < t.size() && t[p] == '{';
        int depth = 0;
        while (p < t.size())
        {
            const char c = t[p];
            if (c == '(' || c == '{')
            {
                ++depth;
            }
            else if (c == ')' || c == '}')
            {
                --depth;
                if (dict && depth == 0)
                {
                    ++p;
                    break;
                }
            }
            else if (c == ';' && depth == 0)
            {
                break;
            }
            ++p;
        }
        std::string value;
        for (std::size_t i = v0; i < p && i < t.size(); ++i)
        {
            if (codedEntries::space(t[i]))
            {
                if (!value.empty() && value.back() != ' ')
                {
                    value += ' ';
                }
            }
            else
            {
                value += t[i];
            }
        }
        while (!value.empty() && value.back() == ' ')
        {
            value.pop_back();
        }
        if (p < t.size() && t[p] == ';')
        {
            ++p;
        }
        if (!dict && !key.empty())
        {
            out.emplace_back(key, value);
        }
    }
    return out;
}

// codeOptions as Make/options' EXE_INC takes it (codedFixedValueFvPatchField.C:111-123): -D and -U change the snippet's
// text and are handed to NVRTC; -I picks where codeInclude's headers are found, and brae's shim stands in for them
// either way; -g and -W only add debug information and warnings, and -O0..-O3, -Os, -Og choose no value-changing
// arithmetic (GCC turns that on with -Ofast or -ffast-math alone). Anything else is refused by name, as is a macro
// carrying a quote, a `$` or a backslash, which make and the shell would expand before the compiler saw it
inline std::vector<std::string> codeOptionDefines(
    const std::string& text,
    const std::string& who)
{
    std::vector<std::string> toks;
    {
        std::istringstream is(text);
        std::string tok;
        while (is >> tok)
        {
            if (tok != "\\")
            {
                toks.push_back(tok);
            }
        }
    }
    std::vector<std::string> defines;
    for (std::size_t i = 0; i < toks.size(); ++i)
    {
        std::string t = toks[i];
        if ((t == "-D" || t == "-U" || t == "-I") && i + 1 < toks.size())
        {
            t += toks[++i];
        }
        if (t.rfind("-D", 0) == 0 || t.rfind("-U", 0) == 0)
        {
            if (t.size() == 2 || t.find_first_of("\"'$\\`") != std::string::npos)
            {
                throw std::runtime_error("brae: " + who + " has codeOptions `" + t + "`, which make and the shell "
                                         "expand before OpenFOAM's compiler sees it; brae hands a macro to NVRTC as "
                                         "written and does not expand it.");
            }
            defines.push_back(t);
            continue;
        }
        const bool inert = t.rfind("-I", 0) == 0 || t == "-g" || t.rfind("-W", 0) == 0
                        || t == "-O" || t == "-O0" || t == "-O1" || t == "-O2" || t == "-O3" || t == "-Os" || t == "-Og";
        if (!inert)
        {
            throw std::runtime_error("brae: " + who + " has codeOptions `" + t + "`, a flag of OpenFOAM's compile of the "
                                     "snippet (Make/options EXE_INC) that brae's NVRTC compile does not take.");
        }
    }
    return defines;
}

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
        // codeInclude, codeOptions' macros and codeContext, compiled as OpenFOAM compiles them (CodedBcExtras).
        // codeLibs is Make/options' LIB_LIBS (codedFixedValueFvPatchField.C:118-123): libraries linked to the snippet's,
        // which adds no code to it; the snippet reaches one only through a declaration, which codeInclude's OpenFOAM
        // headers carry and brae's shim does not, so a call is a compile error naming it. Read and left alone.
        // CONTROL BRAE_CONTROL_CODE_KEYS_IGNORED=1: the snippet compiled alone, as before
        static const bool keysIgnored = std::getenv("BRAE_CONTROL_CODE_KEYS_IGNORED") != nullptr;
        const std::string who = *type + " patch '" + d.key + "' in " + fieldPath;
        if (const std::string* inc = keysIgnored ? nullptr : d.find("codeInclude"))
        {
            if (!verbatimBody(*inc, s.extras.include))
            {
                throw std::runtime_error("brae: " + who + " has a codeInclude brae cannot read as text.");
            }
        }
        if (const std::string* opt = keysIgnored ? nullptr : d.find("codeOptions"))
        {
            std::string text;
            if (!verbatimBody(*opt, text))
            {
                throw std::runtime_error("brae: " + who + " has codeOptions brae cannot read as text.");
            }
            s.extras.defines = codeOptionDefines(text, who);
        }
        if (const std::string* ctx = keysIgnored ? nullptr : d.find("codeContext"))
        {
            s.extras.context = codeContextEntries(*ctx);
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
