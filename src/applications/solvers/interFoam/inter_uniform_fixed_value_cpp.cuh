#pragma once

// uniformFixedValue on U whose uniformValue is a `table` of time (OpenFOAM
// src/finiteVolume/fields/fvPatchFields/derived/uniformFixedValue/uniformFixedValueFvPatchField.C, a PatchFunction1
// UniformValueField over Function1Types::Table). updateCoeffs sets the value to the table at the current time
// (.C:171-182), which the fvMatrix constructor runs at every momentum assembly (fvMatrix.C:396); the dictionary
// constructor reads `value` when the file carries one and otherwise evaluates at the start time (.C:68-80).
//
// interFoam claims it on U alone, where both of its loops update the velocity patches at the momentum assembly
// (as they do a flowRateInletVelocity). The shared factory still refuses a non-constant uniformValue for every other
// field and driver. Carried: the table inline (`table ((t v) ...)`, Table.C:44-56), as `table;` with
// `uniformValueCoeffs { values ...; }` (how OpenFOAM writes it, Table.C:103-124) or as a `{ type table; values ...; }`
// dictionary, with OpenFOAM's defaults outOfBounds clamp and interpolationScheme linear (TableBase.C:72-86).

#include "fv_patch_field.cuh"
#include "geometric_field.cuh"
#include "foam_dict.cuh"
#include "patch_entry_lookup.cuh"

#include <cstddef>
#include <cstdlib>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace brae {
namespace cpu {
namespace interFoam {

class UniformFixedValueTablePatchField : public FixedValuePatchField<vector>
{
public:
    UniformFixedValueTablePatchField(
        const FvPatch& p,
        std::vector<vector> value,
        std::vector<std::pair<scalar, vector>> table,
        TableKeys keys = TableKeys())
        : FixedValuePatchField<vector>(p, false, vector{0, 0, 0}, std::move(value)),
          table_(std::move(table)),
          keys_(keys)
    {
    }

    // uniformFixedValueFvPatchField::updateCoeffs (.C:171-182): operator==(uniformValue(t))
    void updateAtTime(scalar t)
    {
        const vector v = tableValue(t);
        this->setStoredValues(std::vector<vector>(static_cast<std::size_t>(this->patch_.size), v));
    }

    const std::vector<std::pair<scalar, vector>>& table() const { return table_; }
    const TableKeys& tableKeys() const { return keys_; }

    // the table is not mapped through a mesh change: refused by name there
    bool autoMapComplete() const override { return false; }

    // TableBase<vector>::value (TableBase.C:270-294) under clamp: the end values outside the table, else w0*y0 then
    // + w1*y1 with w0 = (x1 - x)/(x1 - x0), w1 = 1 - w0 (linearInterpolationWeights.C:136-148)
    static vector tableValue(
        const std::vector<std::pair<scalar, vector>>& table,
        scalar x,
        const TableKeys& keys = TableKeys())
    {
        if (!keys.defaults())
        {
            // another outOfBounds or the spline: the shared table rules (function1.cuh), TableBase.C:270-294
            const int side = tableBound(keys.bounding, table.front().first, table.back().first, x, "uniformValue");
            if (side != 0)
            {
                return side < 0 ? table.front().second : table.back().second;
            }
            std::vector<scalar> smp(table.size());
            for (std::size_t i = 0; i < smp.size(); ++i)
            {
                smp[i] = table[i].first;
            }
            int idx[4];
            scalar w[4];
            const int n = tableWeights(smp, x, keys.spline, idx, w);
            const vector& a = table[static_cast<std::size_t>(idx[0])].second;
            vector v{w[0]*a.x, w[0]*a.y, w[0]*a.z};
            for (int i = 1; i < n; ++i)
            {
                const vector& b = table[static_cast<std::size_t>(idx[i])].second;
                v.x += w[i]*b.x;
                v.y += w[i]*b.y;
                v.z += w[i]*b.z;
            }
            return v;
        }
        if (x <= table.front().first)
        {
            return table.front().second;
        }
        if (x >= table.back().first)
        {
            return table.back().second;
        }
        for (std::size_t i = 1; i < table.size(); ++i)
        {
            if (x <= table[i].first)
            {
                const scalar w0 = (table[i].first - x)/(table[i].first - table[i - 1].first);
                const scalar w1 = scalar(1) - w0;
                const vector& a = table[i - 1].second;
                const vector& b = table[i].second;
                vector t{w0*a.x, w0*a.y, w0*a.z};
                t.x += w1*b.x;
                t.y += w1*b.y;
                t.z += w1*b.z;
                return t;
            }
        }
        return table.back().second;
    }

private:
    vector tableValue(scalar x) const
    {
        return tableValue(table_, x, keys_);
    }

    std::vector<std::pair<scalar, vector>> table_;
    TableKeys keys_;
};

// `[N] ( (t (x y z)) ... )` from a token list (ListIO.C, Tuple2's `(first second)`), or empty when the tokens are
// not that
inline std::vector<std::pair<scalar, vector>> parseVectorTable(
    const std::vector<std::string>& toks,
    std::size_t k)
{
    std::vector<std::pair<scalar, vector>> out;
    const auto number = [&](std::size_t i, scalar& v)
    {
        if (i >= toks.size())
        {
            return false;
        }
        char* end = nullptr;
        v = static_cast<scalar>(std::strtod(toks[i].c_str(), &end));
        return end && end != toks[i].c_str() && *end == '\0';
    };
    scalar size = 0;
    if (k + 1 < toks.size() && toks[k] != "(" && number(k, size) && toks[k + 1] == "(")
    {
        ++k;
    }
    if (k >= toks.size() || toks[k] != "(")
    {
        return {};
    }
    ++k;
    while (k < toks.size() && toks[k] != ")")
    {
        scalar t = 0;
        vector v{0, 0, 0};
        if (toks[k] != "(" || !number(k + 1, t) || k + 2 >= toks.size() || toks[k + 2] != "("
            || !number(k + 3, v.x) || !number(k + 4, v.y) || !number(k + 5, v.z)
            || k + 7 >= toks.size() || toks[k + 6] != ")" || toks[k + 7] != ")")
        {
            return {};
        }
        out.emplace_back(t, v);
        k += 8;
    }
    if (k >= toks.size())
    {
        return {};
    }
    return out;
}

struct ClaimedUniformFixedValue
{
    std::size_t pi = 0;
    std::vector<std::pair<scalar, vector>> table;
    TableKeys keys;
};

// U's uniformFixedValue patches whose uniformValue is a table, read from the start file and handed to the factory as
// the fixedValue they are between updates: the file's `value`, or the table at the start time when it has none
// (.C:68-80). Any other non-constant uniformValue is left to the factory's refusal. The start time is asked for only
// when a table needs it: a caller may build the fields from a directory that a time does not name (the unit test's
// copy of the start directory, which checks that the time index is read from uniform/time).
inline std::vector<ClaimedUniformFixedValue> claimUniformFixedValueTable(
    FieldData<vector>& UData,
    const std::string& UPath,
    const std::vector<FvPatch>& patches,
    const std::function<scalar()>& startTimeOf)
{
    std::vector<ClaimedUniformFixedValue> claimed;
    bool any = false;
    for (const auto& b : UData.boundary)
    {
        any = any || (b.type == "uniformFixedValue" && b.unsupportedFunction1 == "table");
    }
    if (!any)
    {
        return claimed;
    }
    const scalar startTime = startTimeOf();
    const FoamDict file = readDict(UPath);
    const FoamDict* bf = file.subDict("boundaryField");
    std::vector<const PatchFieldData<vector>*> done;
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        const PatchFieldData<vector>* d = findPatchEntry(UData.boundary, patches[pi]);
        if (!d || d->type != "uniformFixedValue" || d->unsupportedFunction1 != "table")
        {
            continue;
        }
        const std::string who = "brae interFoam: U patch `" + patches[pi].name + "` is uniformFixedValue over a table";
        const FoamDict* pd = bf ? bf->subDict(patches[pi].name) : nullptr;
        if (!pd)
        {
            throw std::runtime_error(who + " under a key brae cannot look up by the patch's name.");
        }
        // the three spellings: inline, `table;` + uniformValueCoeffs, a dictionary
        const FoamDict* coeffs = pd->subDict("uniformValue");
        if (!coeffs)
        {
            coeffs = pd->subDict("uniformValueCoeffs");
        }
        std::vector<std::pair<scalar, vector>> table;
        // outOfBounds and interpolationScheme where TableBase reads them (TableBase.C:69-86): the dictionary the table is
        // built on, the `{ type table; ... }` entry or uniformValueCoeffs, else the patch dictionary itself
        // (Function1New.C:121-132). CONTROL BRAE_CONTROL_TABLE_KEYS_IGNORED=1: clamped and linear, as before
        static const bool keysIgnored = std::getenv("BRAE_CONTROL_TABLE_KEYS_IGNORED") != nullptr;
        const FoamDict* keysFrom = coeffs ? coeffs : pd;
        TableKeys keys;
        if (!keysIgnored)
        {
            keys = readTableKeys(keysFrom->wordOr("outOfBounds", ""), keysFrom->wordOr("interpolationScheme", ""), who);
        }
        if (coeffs)
        {
            if (coeffs->find("file"))
            {
                throw std::runtime_error(who + " read from a file; brae carries the table's own `values`.");
            }
            const std::vector<std::string>* v = coeffs->find("values");
            if (v)
            {
                table = parseVectorTable(*v, 0);
            }
        }
        else if (const std::vector<std::string>* u = pd->find("uniformValue"))
        {
            table = parseVectorTable(*u, (!u->empty() && u->front() == "table") ? 1 : 0);
        }
        if (table.size() < 2)
        {
            throw std::runtime_error(who + " that brae could not read as two or more `(t (x y z))` points.");
        }
        for (std::size_t k = 1; k < table.size(); ++k)
        {
            if (!(table[k].first > table[k - 1].first))
            {
                throw std::runtime_error(who + " whose times do not increase; OpenFOAM's table stops on that.");
            }
        }
        claimed.push_back(ClaimedUniformFixedValue{pi, table, keys});
    }
    for (auto& b : UData.boundary)
    {
        if (b.type != "uniformFixedValue" || b.unsupportedFunction1 != "table")
        {
            continue;
        }
        const std::string name = b.name;
        b.type = "fixedValue";
        b.unsupportedFunction1.clear();
        if (!b.hasValue)
        {
            // .C:73-79: extrapolateInternal, then evaluate() -> updateCoeffs at the start time
            for (const ClaimedUniformFixedValue& c : claimed)
            {
                if (patches[c.pi].name == name || findPatchEntry(UData.boundary, patches[c.pi]) == &b)
                {
                    b.valueUniform = true;
                    b.uniformValue = UniformFixedValueTablePatchField::tableValue(c.table, startTime, c.keys);
                    b.values.clear();
                    b.hasValue = true;
                    break;
                }
            }
        }
    }
    return claimed;
}

inline void installUniformFixedValueTable(
    GeometricField<vector>& U,
    const std::vector<ClaimedUniformFixedValue>& claimed,
    const std::vector<FvPatch>& patches)
{
    for (const ClaimedUniformFixedValue& c : claimed)
    {
        U.boundary[c.pi]->evaluate(U.internal);
        std::vector<vector> value = U.boundary[c.pi]->value();
        U.boundary[c.pi] = std::make_unique<UniformFixedValueTablePatchField>(patches[c.pi],
                                                                               std::move(value),
                                                                               c.table,
                                                                               c.keys);
    }
}

// U.boundaryFieldRef().updateCoeffs() at the momentum assembly, for the claimed patches
inline void updateUniformFixedValueTables(
    GeometricField<vector>& U,
    scalar t)
{
    for (auto& b : U.boundary)
    {
        auto* tbl = dynamic_cast<UniformFixedValueTablePatchField*>(b.get());
        if (tbl)
        {
            tbl->updateAtTime(t);
        }
    }
}

// timeVaryingMappedFixedValueFvPatchField::updateCoeffs (.C:171-190) on U, at the momentum assembly as the tables above:
// the condition still holding the file's `value` (buildInterFields' startFromValue, timeVaryingMappedFixedValue
// FvPatchField.C:69-76) takes its mapped values, and one carrying a boundaryData time table (reader's
// timeVaryingMappedTableFields, which buildInterFields names U in) takes MappedFile::value at the step's time
// (MappedFile.C:655-757). CONTROL BRAE_CONTROL_TVMAPPED_FROZEN=1: the table's value at the start held for the run
inline void updateTimeVaryingMappedU(
    GeometricField<vector>& U,
    scalar t)
{
    static const bool frozen = std::getenv("BRAE_CONTROL_TVMAPPED_FROZEN") != nullptr;
    for (auto& b : U.boundary)
    {
        auto* tv = dynamic_cast<TimeVaryingMappedPatchField<vector>*>(b.get());
        if (!tv)
        {
            continue;
        }
        tv->takeMapped();
        if (tv->hasTimeTable() && !frozen)
        {
            tv->setStoredValues(tv->valueAt(t));
        }
    }
}

} // namespace interFoam
} // namespace cpu
} // namespace brae
