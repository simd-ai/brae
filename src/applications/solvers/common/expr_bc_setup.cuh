#pragma once
// exprFixedValue and exprMixed (OpenFOAM's patch-expression conditions, deprecated in 2212 for uniformFixedValue and
// uniformMixed with expression Function1s) on the scalar fields DeviceSimpleSolver carries: p, k|nuTilda and
// epsilon|omega. Each expression is evaluated by brae's patch-expression evaluator (patchExprFunction1.cuh, the same
// patchExpr grammar), on the host, at the update point of the coded conditions (DeviceSimpleSolver::evaluateExprBCs).
//
// provenance:
//   openfoam:
//     src/finiteVolume/expressions/fields/fvPatchFields/exprFixedValueFvPatchField.C
//       :80-149   dictionary constructor: valueExpr required (:118-123), `value` read, else the patch internal field
//                 (:130-139), evaluated at construction only under evalOnConstruct (:141-145)
//       :187-223  updateCoeffs: clearVariables, then (*this) == the valueExpr, or Zero when it is "0"
//       :227-233  write: fixedValue's, patchExprFieldBase's, the driver's writeCommon
//     src/finiteVolume/expressions/fields/fvPatchFields/exprMixedFvPatchField.C
//       :83-247   dictionary constructor: refValue, else `value`, else the patch internal field (:172-206); refGradient,
//                 else Zero (:209-219); valueFraction, else 1 (:221-228); then mixed's evaluate (:231-246)
//       :285-383  updateCoeffs: which of the three are evaluated (fractionExpr absent, "0" or "1" a constant), and
//                 a valueExpr or gradientExpr of "0" Zero
//     src/finiteVolume/expressions/fields/base/patchExprFieldBase.C
//       :38-110   readExpressions: exprFixedValue requires valueExpr; exprMixed requires BOTH valueExpr and
//                 gradientExpr (:92-98, FatalIOError), and reads fractionExpr only then
//       :124-141  evalOnConstruct, debug
//     src/OpenFOAM/expressions/exprString/exprString.C:73-90 readEntry expands `$` variables (inplaceExpand)
//     src/OpenFOAM/expressions/exprDriver/exprDriver.C:296-312 readDict: `variables`, functions<scalar|vector>
//     src/OpenFOAM/expressions/exprTools/exprTools.C:46-112, 121-196 getList: one string or a list, each split at `;`,
//       trimmed, empty ones dropped; `#name` expands another entry
//     src/finiteVolume/expressions/base/fvExprDriver.C:160-230 globalScopes, storedVariables, delayedVariables
//
// WHAT IS CARRIED: the expressions brae's evaluator carries (patchExprFunction1.cuh: numbers, + - * /, unary minus,
// parentheses, variables, mag, max, min, time(), deltaT(), pi()), on p, k|nuTilda and epsilon|omega, reading time and
// deltaT and nothing else. A field named in an expression is refused by name at the first evaluation: its value at
// brae's update point is not the one OpenFOAM's updateCoeffs reads at every assembly of the field. REFUSED BY NAME: a
// vector field (the evaluator returns scalars), nut, evalOnConstruct true, a `$` or `#` expansion, globalScopes,
// storedVariables, delayedVariables, any other key, no `value` (OpenFOAM's patch-internal-field fallback is not
// carried), and an exprMixed on p where p is relaxed (GeometricField::relax blends the patch VALUE the update moved,
// which brae's mixed p patch does not store).
#include "coded_patch_entries.cuh"
#include "device_simple_foam.cuh"
#include "fv_patch.cuh"
#include "patchExprFunction1.cuh"
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace brae {

struct ExprBCSpec
{
    std::string patch;
    bool mixed = false;
    bool hasValueExpr = false;
    bool hasGradientExpr = false;
    bool hasFractionExpr = false;
    std::string valueExpr;
    std::string gradientExpr;
    std::string fractionExpr;
    std::vector<std::string> variables;
    std::vector<PatchExprSpec::FunctionDict> functionDicts;
    std::string origin;
};

namespace exprBC {

// A string entry's text (exprString::readEntry), its quotes or #{ #} removed. `$` expansion is refused by name
inline std::string stringEntry(
    const std::string& raw,
    const std::string& where,
    const std::string& key)
{
    std::string body;
    if (!verbatimBody(raw, body))
    {
        throw std::runtime_error("brae: " + where + ": `" + key + "` is not a string (OpenFOAM reads it as one, "
                                 "exprString::readEntry)");
    }
    if (body.find('$') != std::string::npos)
    {
        throw std::runtime_error("brae: " + where + ": `" + key + "` holds a `$` expansion (exprString.C:73-90, "
                                 "inplaceExpand), which brae does not carry. Refusing rather than evaluate the text "
                                 "unexpanded.");
    }
    return body;
}

// The `variables` entry (exprTools::getList): one string or a list of them, each split at `;`, trimmed, the empty
// ones dropped
inline std::vector<std::string> variableList(
    const std::string& raw,
    const std::string& where)
{
    std::vector<std::string> strings;
    std::string body;
    if (verbatimBody(raw, body))
    {
        strings.push_back(body);
    }
    else
    {
        std::size_t a = raw.find('(');
        const std::size_t b = raw.rfind(')');
        if (a == std::string::npos || b == std::string::npos || b < a)
        {
            throw std::runtime_error("brae: " + where + ": `variables` is not a string or a list of strings "
                                     "(exprTools.C:160-185)");
        }
        std::size_t p = a + 1;
        while (p < b)
        {
            p = codedEntries::skip(raw, p);
            if (p >= b)
            {
                break;
            }
            std::size_t e = p;
            if (raw[p] == '"')
            {
                e = raw.find('"', p + 1);
                e = (e == std::string::npos) ? b : e + 1;
            }
            else if (raw.compare(p, 2, "#{") == 0)
            {
                e = raw.find("#}", p + 2);
                e = (e == std::string::npos) ? b : e + 2;
            }
            else
            {
                throw std::runtime_error("brae: " + where + ": `variables` holds a token that is not a string (" +
                                         raw.substr(p, 20) + "...) (exprTools.C:160-185)");
            }
            std::string s;
            verbatimBody(raw.substr(p, e - p), s);
            strings.push_back(s);
            p = e;
        }
    }
    std::vector<std::string> out;
    for (const std::string& s : strings)
    {
        std::size_t a = 0;
        while (a <= s.size())
        {
            std::size_t e = s.find(';', a);
            if (e == std::string::npos)
            {
                e = s.size();
            }
            const std::string v = codedEntries::trim(s.substr(a, e - a));
            a = e + 1;
            if (v.empty())
            {
                continue;
            }
            if (v[0] == '#' || v.find('$') != std::string::npos)
            {
                throw std::runtime_error("brae: " + where + ": the variable `" + v + "` expands another entry "
                                         "(exprTools.C:74-99), which brae does not carry. Refusing rather than evaluate "
                                         "it unexpanded.");
            }
            out.push_back(v);
        }
    }
    return out;
}

// A functions<scalar|vector> table's first-level names: brae builds none of them, and the evaluator refuses a reference
// to one by name
inline PatchExprSpec::FunctionDict functionNames(
    const std::string& key,
    const std::string& raw)
{
    PatchExprSpec::FunctionDict fd;
    fd.key = key;
    if (raw.size() >= 2 && raw.front() == '{')
    {
        for (const auto& e : codedEntries::entries(raw, 1, raw.size() - 1))
        {
            fd.names.push_back(e.first);
        }
    }
    return fd;
}

} // namespace exprBC

// Every exprFixedValue and exprMixed patch of the field file, read as OpenFOAM's constructors read them
inline std::vector<ExprBCSpec> parseExprBCs(const std::string& fieldPath)
{
    std::vector<ExprBCSpec> out;
    for (const CodedPatchDict& d : readPatchDicts(fieldPath))
    {
        const std::string* type = d.find("type");
        if (!type || (*type != "exprFixedValue" && *type != "exprMixed"))
        {
            continue;
        }
        ExprBCSpec s;
        s.patch = d.key;
        s.mixed = (*type == "exprMixed");
        s.origin = fieldPath + ": patch '" + d.key + "', " + *type;
        const std::string& where = s.origin;
        for (const auto& e : d.entries)
        {
            const std::string& k = e.first;
            if (k == "type" || k == "value" || k == "patchType" || k == "debug" || k == "debug.driver")
            {
                continue;
            }
            if (s.mixed && (k == "refValue" || k == "refGradient" || k == "valueFraction"))
            {
                continue;
            }
            if (s.mixed && k == "source")
            {
                // mixed's optional source term, which brae's mixed patch does not carry; OpenFOAM writes it zero
                if (e.second != "uniform 0" && e.second != "uniform (0 0 0)")
                {
                    throw std::runtime_error("brae: " + where + ": a nonzero `source` (mixedFvPatchField), which brae's "
                                             "mixed patch does not carry");
                }
                continue;
            }
            if (k == "valueExpr")
            {
                s.valueExpr = exprBC::stringEntry(e.second, where, k);
                s.hasValueExpr = true;
            }
            else if (k == "gradientExpr" && s.mixed)
            {
                s.gradientExpr = exprBC::stringEntry(e.second, where, k);
                s.hasGradientExpr = true;
            }
            else if (k == "fractionExpr" && s.mixed)
            {
                s.fractionExpr = exprBC::stringEntry(e.second, where, k);
                s.hasFractionExpr = true;
            }
            else if (k == "variables")
            {
                s.variables = exprBC::variableList(e.second, where);
            }
            else if (k == "evalOnConstruct")
            {
                if (e.second != "false" && e.second != "off" && e.second != "no")
                {
                    throw std::runtime_error("brae: " + where + ": evalOnConstruct " + e.second + " (patchExprFieldBase.C:"
                                             "128, exprFixedValueFvPatchField.C:141-145): brae does not evaluate the "
                                             "expressions at construction. Refusing rather than start from the file's "
                                             "value.");
                }
            }
            else if (k == "functions<scalar>" || k == "functions<vector>")
            {
                s.functionDicts.push_back(exprBC::functionNames(k, e.second));
            }
            else
            {
                throw std::runtime_error("brae: " + where + ": the entry `" + k + "`, which brae's expression conditions "
                                         "do not read (OpenFOAM's driver reads globalScopes, storedVariables and "
                                         "delayedVariables, fvExprDriver.C:160-230). Refusing rather than ignore it.");
            }
        }
        // exprFixedValue requires valueExpr (patchExprFieldBase.C:55-59, exprFixedValueFvPatchField.C:118-123); exprMixed
        // requires valueExpr and gradientExpr both (patchExprFieldBase.C:66-98)
        if (!s.mixed && (!s.hasValueExpr || s.valueExpr.empty()))
        {
            throw std::runtime_error("brae: " + where + ": the valueExpr was not defined (exprFixedValueFvPatchField.C:"
                                     "118-123)");
        }
        if (s.mixed && (!s.hasValueExpr || !s.hasGradientExpr))
        {
            throw std::runtime_error("brae: " + where + ": entries 'valueExpr' and 'gradientExpr' (mixed-condition) not "
                                     "found (patchExprFieldBase.C:92-98)");
        }
        if (!d.find("value") && !(s.mixed && d.find("refValue")))
        {
            throw std::runtime_error("brae: " + where + ": no `value`" + std::string(s.mixed ? " or `refValue`" : "") +
                                     ": OpenFOAM starts from the patch internal field (exprFixedValueFvPatchField.C:"
                                     "130-139, exprMixedFvPatchField.C:192-206), which brae does not carry. Refusing "
                                     "rather than start from another value.");
        }
        out.push_back(std::move(s));
    }
    return out;
}

// One evaluator per expression, sharing the patch's variables (each evaluation re-evaluates them, as clearVariables
// does before the three, exprMixedFvPatchField.C:349)
inline std::shared_ptr<const PatchExprFunction1> exprFunction(
    const ExprBCSpec& s,
    const std::string& expression,
    const char* key)
{
    PatchExprSpec spec;
    spec.expression = expression;
    spec.variables = s.variables;
    spec.functionDicts = s.functionDicts;
    spec.origin = s.origin + " " + key;
    return std::make_shared<const PatchExprFunction1>(std::move(spec));
}

// Register the expression conditions of the fields the solver carries, and refuse those on the fields it does not
inline void setupExprBCs(DeviceSimpleSolver& solver,
                         const std::string& fieldDir,
                         const std::vector<FvPatch>& fvp,
                         const DeviceSimpleControls& ctl,
                         const std::string& secondName,
                         const char* logPrefix)
{
    const scalar relaxP = std::min(ctl.relaxP, ctl.relaxPFinal);
    auto refuseField = [&](const std::string& field, const std::string& why)
    {
        for (const ExprBCSpec& s : parseExprBCs(fieldDir + "/" + field))
        {
            throw std::runtime_error("brae: " + s.origin + ": " + logPrefix + " does not evaluate it on " + field + ": "
                                     + why + ". Refusing rather than hold the patch at its file value.");
        }
    };
    refuseField("U", "brae's patch-expression evaluator returns scalars (patchExprFunction1.cuh), and a velocity "
                     "expression is a vector");
    refuseField("nut", "nut is not one of the fields whose expression conditions this solver evaluates (p, k|nuTilda, "
                       "epsilon|omega)");
    std::vector<std::pair<std::string, std::string>> registered;
    auto registerExpr = [&](const std::string& field, int target)
    {
        for (const ExprBCSpec& s : parseExprBCs(fieldDir + "/" + field))
        {
            registered.emplace_back(fieldDir + "/" + field, s.patch);
            int off = 0;
            int cnt = -1;
            for (const FvPatch& q : fvp)
            {
                if (isCoupledInterfaceType(q.type))
                {
                    continue;
                }
                if (q.name == s.patch)
                {
                    cnt = static_cast<int>(q.size);
                    break;
                }
                off += static_cast<int>(q.size);
            }
            if (cnt < 0)
            {
                throw std::runtime_error("brae: " + s.origin + ": the patch is not in the mesh boundary");
            }
            if (s.mixed && target == 1 && relaxP < 1)
            {
                throw std::runtime_error("brae: " + s.origin + " under a p relaxation factor of " + std::to_string(relaxP)
                                         + ": p.relax() blends the patch VALUE each update moved with its previous "
                                         "iteration's (GeometricField::relax, operator==), which brae's mixed p patch, "
                                         "rebuilt from refValue, refGrad and valueFraction, does not store. Refusing "
                                         "rather than run the unrelaxed blend.");
            }
            DeviceSimpleSolver::ExprPatchBC bc;
            bc.patch = s.patch;
            bc.offset = off;
            bc.count = cnt;
            bc.target = target;
            bc.mixed = s.mixed;
            // exprFixedValueFvPatchField.C:205-217 and exprMixedFvPatchField.C:305-379, the same chain: an expression that
            // is empty or "0" is not evaluated and its slot is Zero; the fraction is a constant unless fractionExpr is an
            // expression other than "0" or "1"
            bool evalValue = !s.valueExpr.empty() && s.valueExpr != "0";
            bool evalGrad = s.mixed && !s.gradientExpr.empty() && s.gradientExpr != "0";
            bool evalFrac = s.mixed && !s.fractionExpr.empty();
            scalar fraction = 1;
            if (s.mixed)
            {
                if (s.valueExpr.empty() && s.gradientExpr.empty())
                {
                    throw std::runtime_error("brae: " + s.origin + ": requires either or both: valueExpr and gradientExpr "
                                             "(exprMixedFvPatchField.C:121-129)");
                }
                if (s.valueExpr.empty())
                {
                    fraction = 0;
                    evalValue = false;
                    evalFrac = false;
                }
                else if (s.gradientExpr.empty())
                {
                    fraction = 1;
                    evalGrad = false;
                    evalFrac = false;
                }
                else if (s.fractionExpr.empty())
                {
                    std::printf("%s: warning: %s has valueExpr and gradientExpr and no fractionExpr: a value of 1, as "
                                "OpenFOAM assumes (exprMixedFvPatchField.C:131-142)\n", logPrefix, s.origin.c_str());
                    fraction = 1;
                    evalGrad = false;
                    evalFrac = false;
                }
                else if (s.fractionExpr == "0")
                {
                    fraction = 0;
                    evalValue = false;
                    evalFrac = false;
                }
                else if (s.fractionExpr == "1")
                {
                    fraction = 1;
                    evalGrad = false;
                    evalFrac = false;
                }
            }
            if (evalValue)
            {
                bc.value = exprFunction(s, s.valueExpr, "valueExpr");
            }
            if (evalGrad)
            {
                bc.gradient = exprFunction(s, s.gradientExpr, "gradientExpr");
            }
            if (evalFrac)
            {
                bc.fraction = exprFunction(s, s.fractionExpr, "fractionExpr");
            }
            bc.fractionConstant = fraction;
            solver.addExprBC(std::move(bc));
            std::printf("%s: %s on '%s' (field %s) -> brae's patch-expression evaluator at each update (%d faces)\n",
                        logPrefix, s.mixed ? "exprMixed" : "exprFixedValue", s.patch.c_str(), field.c_str(), cnt);
        }
    };
    registerExpr("p", 1);
    if (ctl.turbulent && !ctl.les)
    {
        registerExpr(ctl.sa ? "nuTilda" : "k", 2);
        if (!ctl.sa)
        {
            registerExpr(secondName, 3);
        }
    }
    else
    {
        refuseField("k", "this case solves no k equation here");
        refuseField("nuTilda", "this case solves no nuTilda equation here");
    }
    // every expression patch the factory built must be one registered above (an old-time level, k_0, beside its field):
    // one on another field, or in a file the expressions could not be read from, would hold its file value
    auto normal = [](const std::string& path)
    {
        std::string n = std::filesystem::path(path).lexically_normal().string();
        if (n.size() > 2 && n.compare(n.size() - 2, 2, "_0") == 0)
        {
            n.resize(n.size() - 2);
        }
        return n;
    };
    for (const auto& b : builtExprPatches())
    {
        bool carried = false;
        for (const auto& r : registered)
        {
            carried = carried || (r.second == b.second && normal(r.first) == normal(b.first));
        }
        if (!carried)
        {
            throw std::runtime_error("brae: " + b.first + ": patch '" + b.second + "' is an exprFixedValue or exprMixed "
                                     "that " + logPrefix + " does not evaluate: it evaluates them on p, k|nuTilda and "
                                     "epsilon|omega, read from the field file as text. Refusing rather than hold the patch "
                                     "at its file value.");
        }
    }
}

} // namespace brae
