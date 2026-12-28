#pragma once
// exprFixedValue and exprMixed as a field file holds them, and what each update evaluates, shared by every driver that
// runs them: DeviceSimpleSolver's (expr_bc_setup.cuh), interFoam's device loop (inter_coded_bc_cpp.cuh) and
// rhoCentralFoam's device arm (rhoCentralStep.cu). No solver header here. The provenance of the reading is
// expr_bc_setup.cuh's header.
#include "coded_patch_entries.cuh"
#include "patchExprFunction1.cuh"
#include <cstdio>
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
                // debug: getOrDefault (patchExprFieldBase.C:132), a bool read through Switch
                if (k == "debug" && !FoamDict::switchWordsByHand())
                {
                    (void)FoamDict::switchWord(e.second, k);
                }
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
                // getOrDefault<bool> (patchExprFieldBase.C:133), read through Switch (bool.C:53-57)
                if (FoamDict::switchWordsByHand() ? (e.second != "false" && e.second != "off" && e.second != "no")
                                                  : FoamDict::switchWord(e.second, k))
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

// What an update of one expression condition evaluates (exprFixedValueFvPatchField.C:205-217, exprMixedFvPatchField.C:
// 305-379): an evaluator per expression that is evaluated, null where its slot is Zero, and the fraction's constant
// where fractionExpr is absent, "0" or "1"
struct ExprPatchPlan
{
    std::shared_ptr<const PatchExprFunction1> value;      // null: Zero
    std::shared_ptr<const PatchExprFunction1> gradient;   // null: Zero
    std::shared_ptr<const PatchExprFunction1> fraction;   // null: fractionConstant
    scalar fractionConstant = 1;
};

inline ExprPatchPlan exprPatchPlan(
    const ExprBCSpec& s,
    const char* logPrefix)
{
    ExprPatchPlan bc;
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
    return bc;
}

// The registry an expression condition reads here: time() and deltaT(), no field. A field the expression names is
// refused by name at its first evaluation (PatchExprFunction1): at the update points these drivers carry its value is
// not the one OpenFOAM's updateCoeffs reads at each assembly of the condition's field.
class ExprPatchTimeContext : public PatchExprContext
{
public:
    ExprPatchTimeContext(
        scalar time,
        scalar deltaT)
        : time_(time),
          deltaT_(deltaT)
    {}
    scalar timeValue() const override { return time_; }
    scalar deltaT() const override { return deltaT_; }
    bool scalarPatchValue(
        const std::string&,
        std::vector<scalar>&) const override
    {
        return false;
    }
    bool scalarPatchInternal(
        const std::string&,
        std::vector<scalar>&) const override
    {
        return false;
    }
    bool scalarPatchSnGrad(
        const std::string&,
        std::vector<scalar>&) const override
    {
        return false;
    }
    bool vectorPatchValue(
        const std::string&,
        std::vector<vector>&) const override
    {
        return false;
    }
    bool vectorPatchInternal(
        const std::string&,
        std::vector<vector>&) const override
    {
        return false;
    }
    std::string registeredNames() const override
    {
        return "no field: brae's exprFixedValue and exprMixed read time(), deltaT(), constants and their variables";
    }
private:
    scalar time_;
    scalar deltaT_;
};

// One condition's three slots at `time` (deltaT the step's), one value a face: refValue, refGrad and valueFraction, as
// its updateCoeffs sets them (driver_.clearVariables, then each expression: exprFixedValueFvPatchField.C:210-219,
// exprMixedFvPatchField.C:352-379). An exprFixedValue's value is refValue.
struct ExprPatchState
{
    std::vector<scalar> refValue;
    std::vector<scalar> refGrad;
    std::vector<scalar> valueFraction;
};

inline ExprPatchState evaluateExprPatch(
    const ExprPatchPlan& plan,
    scalar time,
    scalar deltaT,
    label count)
{
    const ExprPatchTimeContext ctx(time, deltaT);
    const std::size_t n = static_cast<std::size_t>(count);
    auto put = [&](const std::shared_ptr<const PatchExprFunction1>& fn,
                   scalar otherwise)
    {
        std::vector<scalar> v(n, otherwise);
        if (fn)
        {
            v = fn->value(time, ctx, count);
        }
        if (v.size() != n)
        {
            throw std::runtime_error("brae: an expression condition's value does not have one entry a face of its patch");
        }
        return v;
    };
    ExprPatchState out;
    out.refValue = put(plan.value, scalar(0));
    out.refGrad = put(plan.gradient, scalar(0));
    out.valueFraction = put(plan.fraction, plan.fractionConstant);
    return out;
}

} // namespace brae
