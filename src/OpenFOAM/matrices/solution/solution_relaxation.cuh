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
// The factor is a Function1 of time (:345-352, :389-396), written as a value or as a block: a constant one is read, any
// other refused by name.
//
// Before this, each reader took a subset: the shared simpleFoam/pimpleFoam/rhoSimpleFoam reader read `default` for the U
// and turbulence equations but not for the p field (p.relax(), pFinal) or the transonic p equation; rhoSimpleFoam's rho
// field read `rho` alone, so `fields { default 0.5; }` left rho unrelaxed; its energy equation read `h`, then `e`, then
// relaxed by 0.7 where the case named neither, OpenFOAM's default being no relaxation at all.
#include "cf_types.cuh"
#include "foam_dict.cuh"
#include "function1_new.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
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

// CONTROL BRAE_CONTROL_RELAX_BLOCK_UNREAD=1: a factor written as a block is not found, as before
inline bool blockUnread()
{
    static const bool on = [] {
        const bool c = std::getenv("BRAE_CONTROL_RELAX_BLOCK_UNREAD") != nullptr;
        if (c)
        {
            std::printf("CONTROL BRAE_CONTROL_RELAX_BLOCK_UNREAD INJECTED: a relaxation factor written as a block is "
                        "not found; this run's numbers are deliberately wrong\n");
            std::fflush(stdout);
        }
        return c;
    }();
    return on;
}

// CONTROL BRAE_CONTROL_RELAX_FINAL_SIMPLE=1: a <field>Final factor is looked up under SIMPLE too, as before
inline bool finalUnderSimple()
{
    static const bool on = [] {
        const bool c = std::getenv("BRAE_CONTROL_RELAX_FINAL_SIMPLE") != nullptr;
        if (c)
        {
            std::printf("CONTROL BRAE_CONTROL_RELAX_FINAL_SIMPLE INJECTED: a <field>Final relaxation factor is looked up "
                        "under SIMPLE too; this run's numbers are deliberately wrong\n");
            std::fflush(stdout);
        }
        return c;
    }();
    return on;
}

// the keyword that answers for a name, and whether it is a block (a Function1's dictionary) or a leaf
struct Entry
{
    std::string key;
    bool block = false;
};

// the entry for `name` in d among leaves and blocks (dictionarySearch.C:264-299): a literal keyword first, else (with
// `patterns`) the newest pattern that matches, among the keys `eligible` admits; of a value and a block, the later one
template <typename Eligible>
inline Entry entryFor(
    const FoamDict& d,
    const std::string& name,
    bool patterns,
    Eligible eligible)
{
    const bool blocks = !blockUnread();
    const auto mark = [](const std::map<std::string, long>& m, const std::string& k)
    {
        const auto it = m.find(k);
        return it == m.end() ? 0L : it->second;
    };
    Entry leaf;
    Entry block;
    for (const auto& l : d.leaves)
    {
        if (l.first == name && eligible(l.first))
        {
            leaf.key = l.first;
        }
    }
    for (const auto& b : d.subs)
    {
        if (blocks && b.first == name && eligible(b.first))
        {
            block = Entry{b.first, true};
        }
    }
    const auto matches = [&](const std::string& k)
    {
        if (!patternKey(k) || !eligible(k))
        {
            return false;
        }
        try
        {
            return std::regex_match(name, compileFoamRegex(k));
        }
        catch (const std::regex_error&)
        {
            return false;
        }
    };
    // the last listed of each kind, as FoamDict::find and subDict take it, is the newest unless a merge moved one
    bool listedNewest = true;
    const char* how = "written both as a value and as a block";
    if (leaf.key.empty() && block.key.empty() && patterns)
    {
        long newestLeaf = 0;
        long newestBlock = 0;
        for (const auto& l : d.leaves)
        {
            if (matches(l.first))
            {
                leaf.key = l.first;
                newestLeaf = std::max(newestLeaf, mark(d.leafWritten, l.first));
            }
        }
        for (const auto& b : d.subs)
        {
            if (blocks && matches(b.first))
            {
                block = Entry{b.first, true};
                newestBlock = std::max(newestBlock, mark(d.subWritten, b.first));
            }
        }
        listedNewest = (leaf.key.empty() || mark(d.leafWritten, leaf.key) == newestLeaf)
                       && (block.key.empty() || mark(d.subWritten, block.key) == newestBlock);
        how = "matched both by a value's and by a block's pattern key";
    }
    if (!leaf.key.empty() && !block.key.empty())
    {
        const long l = mark(d.leafWritten, leaf.key);
        const long b = mark(d.subWritten, block.key);
        if (l == 0 || b == 0 || !listedNewest || FoamDict::orderUnread())
        {
            throw std::runtime_error("brae: fvSolution relaxationFactors: `" + name + "` is " + how + "; OpenFOAM "
                                     "takes the one written last (dictionarySearch.C:264-299, dictionary.C:641-670), "
                                     "and brae does not know which that is here. Refused.");
        }
        return b > l ? block : leaf;
    }
    return block.key.empty() ? leaf : block;
}

// the factor of the entry e of d: a Function1 of time (solution.C:343-352), read when it is constant in time
inline scalar entryValue(
    const FoamDict& d,
    const Entry& e)
{
    const std::string who = "fvSolution relaxationFactors: ";
    std::string type;
    if (e.block)
    {
        const FoamDict* b = d.subDict(e.key);
        const std::vector<std::string>* t = b ? b->find("type") : nullptr;
        type = t && !t->empty() ? t->front() : std::string();
    }
    else
    {
        const std::vector<std::string>* v = d.find(e.key);
        if (v && v->size() == 1 && function1Detail::isNumberToken((*v)[0]))
        {
            return static_cast<scalar>(foamReadScalar((*v)[0]));
        }
        if (!v || v->empty() || !function1Detail::isWordToken(v->front()))
        {
            throw std::runtime_error("brae: " + who + "`" + e.key + "` is not a constant factor; OpenFOAM evaluates it "
                                     "as a Function1 of time (solution.C:345-352), and brae refuses a value that is "
                                     "not a constant.");
        }
        type = v->front();
    }
    // a constant's value at any time; any other Function1 changes with the time of each relax(), which brae reads once
    if (e.block && type.empty())
    {
        throw std::runtime_error("brae: " + who + "Entry 'type' not found in dictionary " + e.key
                                 + " (Function1New.C:56-66, OpenFOAM stops)");
    }
    if (type != "constant" && type != "uniform" && type != "zero" && type != "one")
    {
        throw std::runtime_error("brae: " + who + "`" + e.key + "` is not a constant factor but the Function1 `" + type
                                 + "`, which OpenFOAM evaluates at the time of each relax() (solution.C:345-352, "
                                 ":389-396); brae reads a factor once, so it refuses a value that is not a constant.");
    }
    return function1New<scalar>(e.key, d, Function1Context{who, std::string()}, true)->value(0);
}

// the factor for `name` in d, as solution::relaxEquation finds it there (a literal key, else the last pattern), or
// false when none answers; d may be null
inline bool factorFor(
    const FoamDict* d,
    const std::string& name,
    scalar& out,
    bool patterns = true)
{
    if (!d)
    {
        return false;
    }
    const Entry e = entryFor(*d, name, patterns, [](const std::string&) { return true; });
    if (e.key.empty())
    {
        return false;
    }
    out = entryValue(*d, e);
    return true;
}

// the backward-compatible flat form reads every entry as a number (solution.C:88-90, dictionary::get<scalar>)
inline void refuseFlatNonNumber(const FoamDict& rf)
{
    if (blockUnread())
    {
        return;
    }
    for (const auto& b : rf.subs)
    {
        throw std::runtime_error("brae: fvSolution relaxationFactors holds the block `" + b.first + "` and neither "
                                 "`fields` nor `equations`; OpenFOAM's flat form reads each entry as a number "
                                 "(solution.C:88-90) and stops on a block (dictionaryEntry.C:70-79). Refused.");
    }
    for (const auto& l : rf.leaves)
    {
        if (l.second.size() != 1 || !function1Detail::isNumberToken(l.second[0]))
        {
            throw std::runtime_error("brae: fvSolution relaxationFactors' flat form holds `" + l.first + "`, which is "
                                     "not a number; OpenFOAM reads each entry there as one (solution.C:88-90) and "
                                     "stops. Refused.");
        }
    }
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
    if (flat)
    {
        refuseFlatNonNumber(*d);
    }
    Entry e = entryFor(*d, name, !pOrRho, eligible);
    if (e.key.empty())
    {
        e = entryFor(*d, "default", false, [&eligible](const std::string& k) { return k == "default" && eligible(k); });
    }
    if (e.key.empty())
    {
        return r;
    }
    r.on = true;
    r.factor = entryValue(*d, e);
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
