#pragma once
// OpenFOAM's interpolationTable<Type> (src/OpenFOAM/interpolations/interpolationTable/interpolationTable.C), read the
// way timeVaryingUniformFixedValue reads one: the dictionary constructor (:97-115), `file` expanded and read with the
// openFoam table reader (a bare List<Tuple2<scalar, Type>>, no FoamFile header: openFoamTableReader.C:42-54), the
// table checked for strictly increasing x (:133-156), and interpolateValue (:310-459): linear between the two entries
// that bracket x, the bounds treated as `outOfBounds` says (error, warn, clamp, repeat; warn by default).
//
// Refused by name: a `readerType` other than openFoam (csv: tableReader.C:34-59 selects another reader), and a file
// name whose expansion needs more than $FOAM_CASE, <case>, <constant> or <system>.
#include "cf_types.cuh"
#include "foam_dict.cuh"
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace brae {

namespace interpolationTableDetail {

inline scalar component(
    const scalar& v,
    int)
{
    return v;
}

inline scalar component(
    const vector& v,
    int c)
{
    return c == 0 ? v.x : (c == 1 ? v.y : v.z);
}

template<class Type>
constexpr int nComponents()
{
    return 1;
}

template<>
constexpr int nComponents<vector>()
{
    return 3;
}

inline void setComponent(
    scalar& v,
    int,
    scalar s)
{
    v = s;
}

inline void setComponent(
    vector& v,
    int c,
    scalar s)
{
    if (c == 0)
    {
        v.x = s;
    }
    else if (c == 1)
    {
        v.y = s;
    }
    else
    {
        v.z = s;
    }
}

// the file's text without its comments, as ISstream skips them
inline std::string withoutComments(const std::string& s)
{
    std::string out;
    out.reserve(s.size());
    std::size_t i = 0;
    while (i < s.size())
    {
        if (s.compare(i, 2, "//") == 0)
        {
            while (i < s.size() && s[i] != '\n')
            {
                ++i;
            }
            continue;
        }
        if (s.compare(i, 2, "/*") == 0)
        {
            const std::size_t e = s.find("*/", i + 2);
            i = (e == std::string::npos) ? s.size() : e + 2;
            out += ' ';
            continue;
        }
        out += s[i];
        ++i;
    }
    return out;
}

// '(' and ')' as tokens, every other run of characters up to a space or a parenthesis as one
inline std::vector<std::string> tokens(const std::string& s)
{
    std::vector<std::string> out;
    std::string cur;
    for (const char ch : s)
    {
        if (ch == '(' || ch == ')' || std::isspace(static_cast<unsigned char>(ch)))
        {
            if (!cur.empty())
            {
                out.push_back(cur);
                cur.clear();
            }
            if (ch == '(' || ch == ')')
            {
                out.push_back(std::string(1, ch));
            }
            continue;
        }
        cur += ch;
    }
    if (!cur.empty())
    {
        out.push_back(cur);
    }
    return out;
}

} // namespace interpolationTableDetail

enum class RepeatableBounding
{
    error,
    warn,
    clamp,
    repeat
};

// bounds::repeatableBoundingNames (MinMax/bounds.C)
inline const char* repeatableBoundingName(RepeatableBounding b)
{
    switch (b)
    {
        case RepeatableBounding::error: return "error";
        case RepeatableBounding::warn: return "warn";
        case RepeatableBounding::clamp: return "clamp";
        case RepeatableBounding::repeat: return "repeat";
    }
    return "warn";
}

template<class Type>
class InterpolationTable
{
public:
    // interpolationTable(const dictionary&), interpolationTable.C:97-115
    InterpolationTable(
        const FoamDict& dict,
        const std::string& caseDir,
        const std::string& who)
    {
        // getOrDefault(..., failsafe = true): a name it does not know is warned about and the default taken
        bounding_ = RepeatableBounding::warn;
        if (dict.find("outOfBounds"))
        {
            const std::string b = dict.wordOr("outOfBounds", "warn");
            if (b == "error")
            {
                bounding_ = RepeatableBounding::error;
            }
            else if (b == "warn")
            {
                bounding_ = RepeatableBounding::warn;
            }
            else if (b == "clamp")
            {
                bounding_ = RepeatableBounding::clamp;
            }
            else if (b == "repeat")
            {
                bounding_ = RepeatableBounding::repeat;
            }
            else
            {
                std::printf("  --> warning: %s: outOfBounds `%s` is not one of error, warn, clamp, repeat; using warn "
                            "(the failsafe default of interpolationTable.C:101-110)\n",
                            who.c_str(),
                            b.c_str());
            }
        }
        const std::vector<std::string>* f = dict.find("file");
        if (!f || f->empty())
        {
            throw std::runtime_error(who + ": no `file` entry; interpolationTable reads it with a mandatory lookup "
                                     "(interpolationTable.C:111).");
        }
        fileName_ = f->front();
        if (fileName_.size() >= 2 && fileName_.front() == '"' && fileName_.back() == '"')
        {
            fileName_ = fileName_.substr(1, fileName_.size() - 2);
        }
        const std::string reader = dict.wordOr("readerType", "openFoam");
        if (reader != "openFoam")
        {
            throw std::runtime_error(who + ": readerType `" + reader + "` selects another table reader "
                                     "(tableReader.C:34-59); only the openFoam reader is ported.");
        }
        readTable(expand(fileName_, caseDir, who), who);
    }

    // interpolateValue(list, lookupValue, bounding), interpolationTable.C:310-459
    Type operator()(scalar lookupValue) const
    {
        const std::size_t n = list_.size();
        if (n <= 1)
        {
            return list_.front().second;
        }
        const scalar minLimit = list_.front().first;
        const scalar maxLimit = list_.back().first;
        if (lookupValue < minLimit)
        {
            switch (bounding_)
            {
                case RepeatableBounding::error:
                {
                    throw std::runtime_error("interpolationTable: value (" + std::to_string(lookupValue) +
                                             ") less than lower bound (" + std::to_string(minLimit) + ")");
                }
                case RepeatableBounding::warn:
                {
                    warn("less than lower", lookupValue, minLimit, "first");
                    return list_.front().second;
                }
                case RepeatableBounding::clamp:
                {
                    return list_.front().second;
                }
                case RepeatableBounding::repeat:
                {
                    const scalar span = maxLimit - minLimit;
                    lookupValue = std::fmod(lookupValue - minLimit, span) + minLimit;
                    break;
                }
            }
        }
        else if (lookupValue >= maxLimit)
        {
            switch (bounding_)
            {
                case RepeatableBounding::error:
                {
                    throw std::runtime_error("interpolationTable: value (" + std::to_string(lookupValue) +
                                             ") greater than upper bound (" + std::to_string(maxLimit) + ")");
                }
                case RepeatableBounding::warn:
                {
                    warn("greater than upper", lookupValue, maxLimit, "last");
                    return list_.back().second;
                }
                case RepeatableBounding::clamp:
                {
                    return list_.back().second;
                }
                case RepeatableBounding::repeat:
                {
                    const scalar span = maxLimit - minLimit;
                    lookupValue = std::fmod(lookupValue - minLimit, span) + minLimit;
                    break;
                }
            }
        }

        std::size_t lo = 0;
        std::size_t hi = 0;
        for (std::size_t i = 0; i < n; ++i)
        {
            if (lookupValue >= list_[i].first)
            {
                lo = i;
                hi = i;
            }
            else
            {
                hi = i;
                break;
            }
        }
        if (lo == hi)
        {
            return list_[hi].second;
        }
        Type out = list_[lo].second;
        if (hi == 0)
        {
            // REPEAT below the first entry: the last entry's value stands at 0 (interpolationTable.C:433-448)
            lo = n - 1;
            for (int c = 0; c < interpolationTableDetail::nComponents<Type>(); ++c)
            {
                const scalar y0 = interpolationTableDetail::component(list_[lo].second, c);
                const scalar y1 = interpolationTableDetail::component(list_[hi].second, c);
                interpolationTableDetail::setComponent(out, c, y0 + (y1 - y0)*(lookupValue/minLimit));
            }
            return out;
        }
        // list[lo] + (list[hi] - list[lo])*(x - x[lo])/(x[hi] - x[lo]): the difference times the offset, then the
        // quotient, per component
        const scalar dx = lookupValue - list_[lo].first;
        const scalar span = list_[hi].first - list_[lo].first;
        for (int c = 0; c < interpolationTableDetail::nComponents<Type>(); ++c)
        {
            const scalar y0 = interpolationTableDetail::component(list_[lo].second, c);
            const scalar y1 = interpolationTableDetail::component(list_[hi].second, c);
            interpolationTableDetail::setComponent(out, c, y0 + (y1 - y0)*dx/span);
        }
        return out;
    }

    // the name as the dictionary gave it, unexpanded: what write() writes (interpolationTable.C:37-39, 160-168)
    const std::string& fileName() const
    {
        return fileName_;
    }

    RepeatableBounding bounding() const
    {
        return bounding_;
    }

private:
    // fileName::expand, for the forms a case uses to point into itself
    static std::string expand(
        const std::string& name,
        const std::string& caseDir,
        const std::string& who)
    {
        std::string file = name;
        // FOAM_CASE is the case's cleaned absolute path (argList.C:870-893), and <case> is FOAM_CASE
        // (stringOps::expand): a relative `-case` must not be prefixed a second time below
        const std::string root = std::filesystem::absolute(caseDir).lexically_normal().string();
        // the `$` names first, then a <case>, <constant> or <system> tag at the start only, before a `/` or the name's
        // end (stringOps.C:75-126, :186-219, :685); a tag anywhere else stays as written
        // CONTROL BRAE_CONTROL_FILE_NAME_TAGS_ANYWHERE=1: a tag anywhere, as before
        const bool anywhere = dictControl("BRAE_CONTROL_FILE_NAME_TAGS_ANYWHERE", "a file name's <case>, <constant> and "
                                          "<system> are expanded wherever they stand, before its `$` names");
        const std::pair<std::string, std::string> tags[] = {
            {"${FOAM_CASE}", root},
            {"$FOAM_CASE", root},
            {"<case>", root},
            {"<constant>", root + "/constant"},
            {"<system>", root + "/system"}};
        for (const auto& tag : tags)
        {
            const std::size_t p = file.find(tag.first);
            if (p != std::string::npos && (anywhere || tag.first[0] == '$'))
            {
                file.replace(p, tag.first.size(), tag.second);
            }
        }
        for (std::size_t t = 2; t < 5 && !anywhere; ++t)
        {
            const std::string& tag = tags[t].first;
            if (file.compare(0, tag.size(), tag) == 0 && (file.size() == tag.size() || file[tag.size()] == '/'))
            {
                file.replace(0, tag.size(), tags[t].second);
                break;
            }
        }
        if (file.find('$') != std::string::npos || file.find('<') != std::string::npos
            || (!file.empty() && file.front() == '~'))
        {
            throw std::runtime_error(who + ": the table's file `" + name + "` needs an expansion other than "
                                     "$FOAM_CASE, <case>, <constant> or <system>, which is not ported.");
        }
        // a relative name opens from the working directory, as OpenFOAM's IFstream opens it (argList does not change
        // into the case), so it is left as it is
        return file;
    }

    // openFoamTableReader: `is >> List<Tuple2<scalar, Type>>`, a list `( (x y) ... )` or `N ( ... )`
    void readTable(
        const std::string& path,
        const std::string& who)
    {
        std::ifstream in(path);
        if (!in.good())
        {
            throw std::runtime_error(who + ": cannot open the table's file " + path + ".");
        }
        std::stringstream buffer;
        buffer << in.rdbuf();
        std::vector<std::string> t =
            interpolationTableDetail::tokens(interpolationTableDetail::withoutComments(buffer.str()));
        joinSignApart(t);
        std::size_t k = 0;
        auto fail = [&](const std::string& what)
        {
            throw std::runtime_error(who + ": " + path + " is not a list of (x value) entries: " + what + ".");
        };
        auto number = [&]() -> scalar
        {
            if (k >= t.size())
            {
                fail("it ends early");
            }
            char* end = nullptr;
            const scalar v = std::strtod(t[k].c_str(), &end);
            if (end == t[k].c_str() || *end != '\0')
            {
                fail("`" + t[k] + "` where a number belongs");
            }
            ++k;
            return v;
        };
        auto expect = [&](const char* tok)
        {
            if (k >= t.size() || t[k] != tok)
            {
                fail(std::string("no `") + tok + "` where one belongs");
            }
            ++k;
        };
        long count = -1;
        if (k < t.size() && t[k] != "(")
        {
            count = static_cast<long>(number());
        }
        expect("(");
        while (k < t.size() && t[k] != ")")
        {
            expect("(");
            const scalar x = number();
            Type v{};
            if (interpolationTableDetail::nComponents<Type>() == 1)
            {
                interpolationTableDetail::setComponent(v, 0, number());
            }
            else
            {
                expect("(");
                for (int c = 0; c < interpolationTableDetail::nComponents<Type>(); ++c)
                {
                    interpolationTableDetail::setComponent(v, c, number());
                }
                expect(")");
            }
            expect(")");
            list_.emplace_back(x, v);
        }
        expect(")");
        if (count >= 0 && static_cast<std::size_t>(count) != list_.size())
        {
            fail("its size says " + std::to_string(count) + " entries and it holds " + std::to_string(list_.size()));
        }
        // interpolationTable.C:46-51 and check(), :133-156
        if (list_.empty())
        {
            throw std::runtime_error(who + ": table read from " + path + " is empty.");
        }
        for (std::size_t i = 1; i < list_.size(); ++i)
        {
            if (list_[i].first <= list_[i - 1].first)
            {
                throw std::runtime_error(who + ": out-of-order value: " + std::to_string(list_[i].first) +
                                         " at index " + std::to_string(i) + " of " + path +
                                         " (interpolationTable.C:146-151).");
            }
        }
    }

    void warn(
        const char* side,
        scalar value,
        scalar limit,
        const char* entry) const
    {
        std::printf("  --> warning: interpolationTable: value (%g) %s bound (%g); continuing with the %s entry\n",
                    value,
                    side,
                    limit,
                    entry);
    }

    std::vector<std::pair<scalar, Type>> list_;
    RepeatableBounding bounding_ = RepeatableBounding::warn;
    std::string fileName_;
};

} // namespace brae
