#pragma once
// OpenFOAM's relaxation-factor lookup (solution.C), the one rule for every reader of fvSolution's relaxationFactors.
//
// WHICH DICTIONARY (solution::read, solution.C:62-136). The `fields` and `equations` sub-dictionaries. When NEITHER is
// there, the backward-compatible flat form: the whole block is the equations' dictionary, and its entries whose key
// starts with `p` or `rho` are the fields' too (:82-101). With either sub-dictionary present the flat entries are read by
// neither, and a kind without its sub-dictionary has no entries at all.
//
// WHICH ENTRY (relaxField, :337-376; relaxEquation, :379-418). The name, literally or by a pattern key (dictionary::found
// with keyType::REGEX: a literal first, else the last pattern that matches), else that dictionary's `default`. Neither
// means no relaxation: GeometricField::relax() (GeometricField.C:1099-1114) and fvMatrix::relax() (fvMatrix.C:1250-1263)
// call relax(alpha) only on a hit. In the flat form `default` is the equations' alone: its key starts with neither `p`
// nor `rho`, so fieldRelaxDict_ never receives it (:82-101, :103-115).
//
// The factor is a Function1 of time (:345-352, :389-396): a number or `constant <v>` is read, anything else refused by
// name.
//
// Before this, each reader took a subset: the shared simpleFoam/pimpleFoam/rhoSimpleFoam reader read `default` for the U
// and turbulence equations but not for the p field (p.relax(), pFinal) or the transonic p equation; rhoSimpleFoam's rho
// field read `rho` alone, so `fields { default 0.5; }` left rho unrelaxed; its energy equation read `h`, then `e`, then
// relaxed by 0.7 where the case named neither, OpenFOAM's default being no relaxation at all.
#include "cf_types.cuh"
#include "foam_dict.cuh"
#include <cstdlib>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>

namespace brae {

struct RelaxFactor
{
    bool   on = false;     // the case names a factor for the name (or a default answers): relax(alpha) is called
    scalar factor = 1;     // that factor; 1 where `on` is false
};

namespace relaxation {

// a key OpenFOAM's tokenizer would have taken as a pattern: one carrying a regular-expression character (FoamDict keeps no
// quote, so this is how the existing readers told `".*"` from `p`)
inline bool patternKey(const std::string& k)
{
    return k.find_first_of("()|*?[]^$+\\{}") != std::string::npos || k.find('.') != std::string::npos;
}

// the entry for `name` in d -- a literal key first (the last one, as FoamDict::find), else (with `patterns`) the last
// pattern key that matches -- among the keys `eligible` admits: its key, or "" when none answers
template <typename Eligible>
inline std::string entryKey(
    const FoamDict& d,
    const std::string& name,
    bool patterns,
    Eligible eligible)
{
    std::string literal;
    for (const auto& l : d.leaves)
    {
        if (l.first == name && eligible(l.first))
        {
            literal = l.first;
        }
    }
    if (!literal.empty() || !patterns)
    {
        return literal;
    }
    std::string hit;
    for (const auto& l : d.leaves)
    {
        if (!patternKey(l.first) || !eligible(l.first))
        {
            continue;
        }
        try
        {
            if (std::regex_match(name, compileFoamRegex(l.first)))
            {
                hit = l.first;
            }
        }
        catch (const std::regex_error&)
        {
        }
    }
    return hit;
}

// the factor of the entry `key` (found in d): a number, or a Function1 `constant <v>`; refused otherwise
inline scalar entryValue(
    const FoamDict& d,
    const std::string& key)
{
    const std::vector<std::string>* v = d.find(key);
    std::string num;
    if (v && v->size() == 1)
    {
        num = (*v)[0];
    }
    else if (v && v->size() == 2 && (*v)[0] == "constant")
    {
        num = (*v)[1];
    }
    char* end = nullptr;
    const double x = num.empty() ? 0.0 : std::strtod(num.c_str(), &end);
    if (num.empty() || !end || *end != '\0')
    {
        throw std::runtime_error("brae: fvSolution relaxationFactors `" + key + "` is not a constant factor; OpenFOAM "
                                 "evaluates it as a Function1 of time (solution.C:345-352), and only a constant is "
                                 "ported.");
    }
    return static_cast<scalar>(x);
}

// solution::relaxField / relaxEquation on the dictionary `kind` ("fields" or "equations") as solution::read builds it
inline RelaxFactor lookup(
    const FoamDict& fvSolution,
    const std::string& kind,
    const std::string& name)
{
    RelaxFactor r;
    const FoamDict* rf = fvSolution.subDict("relaxationFactors");
    if (!rf)
    {
        return r;
    }
    const FoamDict* fields = rf->subDict("fields");
    const FoamDict* equations = rf->subDict("equations");
    const bool flat = !fields && !equations;
    const FoamDict* d = flat ? rf : (kind == "fields" ? fields : equations);
    if (!d)
    {
        return r;
    }
    // the flat form's field dictionary: the keys starting with p or rho, re-added as words (solution.C:88-101), so a
    // pattern key there is matched literally
    const bool pOrRho = flat && kind == "fields";
    const auto eligible = [pOrRho](const std::string& k)
    {
        return !pOrRho || k.rfind("p", 0) == 0 || k.rfind("rho", 0) == 0;
    };
    std::string key = entryKey(*d, name, !pOrRho, eligible);
    if (key.empty())
    {
        key = entryKey(*d, "default", false, [&eligible](const std::string& k) { return k == "default" && eligible(k); });
    }
    if (key.empty())
    {
        return r;
    }
    r.on = true;
    r.factor = entryValue(*d, key);
    return r;
}

} // namespace relaxation

// solution::relaxField(name, factor) (solution.C:337-376): GeometricField::relax()'s factor for the field `name`
inline RelaxFactor fieldRelaxation(
    const FoamDict& fvSolution,
    const std::string& name)
{
    return relaxation::lookup(fvSolution, "fields", name);
}

// solution::relaxEquation(name, factor) (solution.C:379-418): fvMatrix::relax()'s factor for the equation of `name`
inline RelaxFactor equationRelaxation(
    const FoamDict& fvSolution,
    const std::string& name)
{
    return relaxation::lookup(fvSolution, "equations", name);
}

} // namespace brae
