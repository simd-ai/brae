#pragma once
// The entries of a coded boundary condition's dictionary (codedFixedValue, codedMixed), read from its field file as
// text, for the two places that need them as OpenFOAM wrote them: the drivers' set-up (coded_bc_setup.cuh), which
// compiles `code`, and the field writer (foam_field_writer.cuh), which writes them back after the value, as
// codedBase::writeCodeDict does.
//
// provenance:
//   openfoam: src/finiteVolume/fields/fvPatchFields/derived/codedFixedValue/codedFixedValueFvPatchField.C
//               :72-83   codeDict(): the patch's own dictionary when it holds `code`, else system/codeDict's sub-dictionary
//                        named after the condition
//               :184     name_ = dict.getCompat<word>("name", {{"redirectType", 1706}})
//               :316-323 write(): the parent's entries, then `name`, then codedBase::writeCodeDict
//             src/finiteVolume/fields/fvPatchFields/derived/codedMixed/codedMixedFvPatchField.C: the same at :72-83, :183
//             and :314-321
//             src/OpenFOAM/db/dynamicLibrary/codedBase/codedBase.C:56-96: writeCodeDict writes codeContext, codeInclude,
//             localCode, code, codeOptions and codeLibs, in that order, each only when present
//
// WHY TEXT. A `#{ ... #}` entry is one verbatim token to OpenFOAM (ISstream::readVerbatim) and is written back as it was
// read, so the entry's raw text is what both consumers want; the braces inside it do not count toward the patch's.
#include <cctype>
#include <fstream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

namespace brae {

// One patch's dictionary, as text: its key in the boundaryField (quotes removed) and its top-level entries in file order,
// each the key and the raw text of its value (a `#{ ... #}` block or a `{ ... }` sub-dictionary whole; a plain value up
// to its `;`, trimmed)
struct CodedPatchDict
{
    std::string key;
    std::vector<std::pair<std::string, std::string>> entries;

    // the raw value of `k`, or nullptr
    const std::string* find(const std::string& k) const
    {
        for (const auto& e : entries)
        {
            if (e.first == k)
            {
                return &e.second;
            }
        }
        return nullptr;
    }
};

namespace codedEntries {

inline bool space(char c)
{
    return std::isspace(static_cast<unsigned char>(c)) != 0;
}

// past whitespace and C/C++ comments from p
inline std::size_t skip(const std::string& t, std::size_t p)
{
    while (p < t.size())
    {
        if (space(t[p]))
        {
            ++p;
        }
        else if (t.compare(p, 2, "//") == 0)
        {
            while (p < t.size() && t[p] != '\n')
            {
                ++p;
            }
        }
        else if (t.compare(p, 2, "/*") == 0)
        {
            const std::size_t e = t.find("*/", p + 2);
            p = (e == std::string::npos) ? t.size() : e + 2;
        }
        else
        {
            break;
        }
    }
    return p;
}

// the end (one past) of the balanced `{ ... }` opening at p, verbatim blocks and quoted strings opaque
inline std::size_t braceEnd(const std::string& t, std::size_t p)
{
    int depth = 0;
    while (p < t.size())
    {
        if (t.compare(p, 2, "#{") == 0)
        {
            const std::size_t e = t.find("#}", p + 2);
            p = (e == std::string::npos) ? t.size() : e + 2;
            continue;
        }
        if (t[p] == '"')
        {
            const std::size_t e = t.find('"', p + 1);
            p = (e == std::string::npos) ? t.size() : e + 1;
            continue;
        }
        if (t.compare(p, 2, "//") == 0 || t.compare(p, 2, "/*") == 0)
        {
            p = skip(t, p);
            continue;
        }
        if (t[p] == '{')
        {
            ++depth;
        }
        else if (t[p] == '}')
        {
            --depth;
            if (depth == 0)
            {
                return p + 1;
            }
        }
        ++p;
    }
    return t.size();
}

inline std::string trim(const std::string& s)
{
    std::size_t a = 0;
    std::size_t b = s.size();
    while (a < b && space(s[a]))
    {
        ++a;
    }
    while (b > a && space(s[b - 1]))
    {
        --b;
    }
    return s.substr(a, b - a);
}

// the top-level entries of the dictionary body t[a, b)
inline std::vector<std::pair<std::string, std::string>> entries(
    const std::string& t,
    std::size_t a,
    std::size_t b)
{
    std::vector<std::pair<std::string, std::string>> out;
    std::size_t p = a;
    while (true)
    {
        p = skip(t, p);
        if (p >= b)
        {
            break;
        }
        if (t[p] == ';')
        {
            ++p;
            continue;
        }
        const std::size_t ks = p;
        while (p < b && !space(t[p]) && t[p] != ';' && t[p] != '{' && t.compare(p, 2, "#{") != 0)
        {
            ++p;
        }
        const std::string key = t.substr(ks, p - ks);
        p = skip(t, p);
        if (p < b && t[p] == '{')
        {
            const std::size_t e = braceEnd(t, p);
            out.emplace_back(key, t.substr(p, e - p));
            p = e;
            continue;
        }
        // a value: up to the `;` at this level, verbatim blocks, quoted strings and sub-dictionaries opaque
        const std::size_t vs = p;
        while (p < b && t[p] != ';')
        {
            if (t.compare(p, 2, "#{") == 0)
            {
                const std::size_t e = t.find("#}", p + 2);
                p = (e == std::string::npos) ? b : e + 2;
            }
            else if (t[p] == '"')
            {
                const std::size_t e = t.find('"', p + 1);
                p = (e == std::string::npos) ? b : e + 1;
            }
            else if (t[p] == '{')
            {
                p = braceEnd(t, p);
            }
            else
            {
                ++p;
            }
        }
        out.emplace_back(key, trim(t.substr(vs, p - vs)));
        if (p < b)
        {
            ++p;
        }
    }
    return out;
}

} // namespace codedEntries

// Every patch dictionary of the field file's boundaryField, as text. Empty when the file cannot be read or has none.
// A preprocessor directive at the boundaryField level (`#includeEtc "caseDicts/setConstraintTypes"`, pipeCyclic) is not
// a patch and is skipped to its line's end.
inline std::vector<CodedPatchDict> readPatchDicts(const std::string& fieldPath)
{
    std::vector<CodedPatchDict> out;
    std::ifstream f(fieldPath);
    if (!f)
    {
        return out;
    }
    const std::string t((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const std::size_t bf = t.find("boundaryField");
    if (bf == std::string::npos)
    {
        return out;
    }
    std::size_t p = codedEntries::skip(t, bf + 13);
    if (p >= t.size() || t[p] != '{')
    {
        return out;
    }
    const std::size_t end = codedEntries::braceEnd(t, p) - 1;
    ++p;
    while (true)
    {
        p = codedEntries::skip(t, p);
        if (p >= end)
        {
            break;
        }
        if (t[p] == '#')
        {
            while (p < end && t[p] != '\n')
            {
                ++p;
            }
            continue;
        }
        const std::size_t ns = p;
        if (t[p] == '"')
        {
            const std::size_t e = t.find('"', p + 1);
            p = (e == std::string::npos) ? end : e + 1;
        }
        else
        {
            while (p < end && !codedEntries::space(t[p]) && t[p] != '{' && t[p] != ';')
            {
                ++p;
            }
        }
        std::string name = t.substr(ns, p - ns);
        if (name.size() >= 2 && name.front() == '"' && name.back() == '"')
        {
            name = name.substr(1, name.size() - 2);
        }
        p = codedEntries::skip(t, p);
        if (p >= end || t[p] != '{')
        {
            // a variable at the boundaryField level (`Uref 10;`): not a patch
            while (p < end && t[p] != ';')
            {
                ++p;
            }
            ++p;
            continue;
        }
        const std::size_t e = codedEntries::braceEnd(t, p);
        CodedPatchDict d;
        d.key = name;
        d.entries = codedEntries::entries(t, p + 1, e - 1);
        out.push_back(std::move(d));
        p = e;
    }
    return out;
}

// The body of a verbatim value `#{ ... #}` (delimiters excluded), or of a quoted string (quotes excluded); false for
// anything else
inline bool verbatimBody(
    const std::string& raw,
    std::string& body)
{
    if (raw.size() >= 4 && raw.compare(0, 2, "#{") == 0 && raw.compare(raw.size() - 2, 2, "#}") == 0)
    {
        body = raw.substr(2, raw.size() - 4);
        return true;
    }
    if (raw.size() >= 2 && raw.front() == '"' && raw.back() == '"')
    {
        body = raw.substr(1, raw.size() - 2);
        return true;
    }
    return false;
}

// The condition's `name`: `name`, or its pre-1706 spelling `redirectType` (codedFixedValueFvPatchField.C:184,
// codedMixedFvPatchField.C:183). Empty when neither is given, which OpenFOAM refuses (getCompat reads a required word).
inline std::string codedName(const CodedPatchDict& d)
{
    if (const std::string* n = d.find("name"))
    {
        return *n;
    }
    if (const std::string* n = d.find("redirectType"))
    {
        return *n;
    }
    return std::string();
}

// What codedBase::writeCodeDict writes after the parent's entries and the name (codedBase.C:88-96): each of the six keys
// present, in that order, as it was read; a quoted value stays quoted, a verbatim one verbatim
inline std::string codedWriteEntries(const CodedPatchDict& d)
{
    std::string s = "        name            " + codedName(d) + ";\n";
    for (const char* k : {"codeContext", "codeInclude", "localCode", "code", "codeOptions", "codeLibs"})
    {
        const std::string* v = d.find(k);
        if (!v)
        {
            continue;
        }
        const std::string key(k);
        if (!v->empty() && v->front() == '{')
        {
            s += "        " + key + "\n        " + *v + "\n";
        }
        else
        {
            s += "        " + key + std::string(key.size() < 16 ? 16 - key.size() : 1, ' ') + *v + ";\n";
        }
    }
    return s;
}

// What exprFixedValue and exprMixed write after the parent's entries (exprFixedValueFvPatchField.C:227-233,
// exprMixedFvPatchField.C:385-391): patchExprFieldBase::write -- evalOnConstruct when true, then valueExpr, gradientExpr
// and fractionExpr where not empty (patchExprFieldBase.C:144-154) -- and the driver's writeCommon, `variables` even when
// empty (fvExprDriverIO.C:223-224), then its Function1 tables. Each as it was read; an absent `variables` is written as
// the empty list OpenFOAM writes
inline std::string exprWriteEntries(const CodedPatchDict& d)
{
    std::string s;
    auto put = [&](const std::string& key, const std::string& v)
    {
        if (!v.empty() && v.front() == '{')
        {
            s += "        " + key + "\n        " + v + "\n";
        }
        else
        {
            s += "        " + key + std::string(key.size() < 16 ? 16 - key.size() : 1, ' ') + v + ";\n";
        }
    };
    if (const std::string* v = d.find("evalOnConstruct"))
    {
        if (*v == "true" || *v == "on" || *v == "yes")
        {
            put("evalOnConstruct", "true");
        }
    }
    for (const char* k : {"valueExpr", "gradientExpr", "fractionExpr"})
    {
        const std::string* v = d.find(k);
        std::string body;
        if (v && !(verbatimBody(*v, body) && codedEntries::trim(body).empty()))
        {
            put(k, *v);
        }
    }
    const std::string* vars = d.find("variables");
    put("variables", vars ? *vars : std::string("()"));
    for (const char* k : {"functions<scalar>", "functions<vector>"})
    {
        if (const std::string* v = d.find(k))
        {
            put(k, *v);
        }
    }
    return s;
}

} // namespace brae
