#pragma once
// Minimal OpenFOAM dictionary reader. Parses a foam dict file (FoamFile header already stripped by
// TokenStream) into a nested key/value tree, with OpenFOAM's regex-keyword lookup semantics:
// a literal match wins; otherwise the LAST regex key that matches is used (mirrors
// Foam::dictionary::lookupEntry handling of wildcard keywords like "(k|epsilon)" and ".*").
// Sufficient for reading controlDict / fvSolution / transportProperties / turbulenceProperties.
#include "foam_token_reader.cuh"
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <stdexcept>
#include <utility>
#include <vector>

namespace brae {

// OpenFOAM's regExp (regExpCxx, regExpCxx.H): a pattern compiled to std::regex under the POSIX extended grammar
// (regExpCxxI.H:30-38, the regExpCxx switch 0), after its embedded prefix `(?` ... `)`, in which `i` ignores case and `!`
// negates the match, every other character skipped (regExpCxx.C:124-154). A pattern empty after it is no expression and
// matches nothing (regExpCxx.C:156, :180, regExpCxxI.H:289-300), as an empty text matches nothing (regExpCxxI.H:297).
// LITERAL is a wordRe that is no pattern (wordReI.H:118-155): its text compared whole.
struct FoamRegex
{
    enum Ctrl { NONE = 0, NORMAL = 1, NEGATED = 2, LITERAL = 3 };
    std::regex re;
    int ctrl = NONE;
    std::string literal;
    bool match(const std::string& text) const
    {
        if (ctrl == LITERAL)
        {
            return text == literal;
        }
        if (ctrl == NONE)
        {
            return false;
        }
        const bool ok = !text.empty() && std::regex_match(text, re);
        return ctrl == NEGATED ? !ok : ok;
    }
};

inline bool foamRegexMatch(const std::string& text, const FoamRegex& re)
{
    return re.match(text);
}

// CONTROL BRAE_CONTROL_DICT_REGEX_ECMASCRIPT=1: a pattern compiled as before, ECMAScript after a `(?i)` prefix only, and
// every quoted #remove name a pattern
inline bool dictRegexEcmascript()
{
    static const bool on = [] {
        const bool c = std::getenv("BRAE_CONTROL_DICT_REGEX_ECMASCRIPT") != nullptr;
        if (c)
        {
            std::printf("CONTROL BRAE_CONTROL_DICT_REGEX_ECMASCRIPT INJECTED: a pattern is compiled as ECMAScript, and a "
                        "quoted #remove name is always one; this run's numbers are deliberately wrong\n");
            std::fflush(stdout);
        }
        return c;
    }();
    return on;
}

// Whether the extended grammar's scanner, as OpenFOAM is built (-std=c++17, __STRICT_ANSI__), refuses an escape in
// `p`: outside a bracket a backslash before a character that is not one of the grammar's own, `.[\()*+?{|^$`, or at the
// end (libstdc++ regex_scanner.tcc _M_scan_normal, _M_eat_escape_posix: "POSIX says it is undefined to escape ordinary
// characters"); in a bracket a backslash is a character of the set (_M_scan_in_bracket). A build without __STRICT_ANSI__
// reads such an escape as the character, so brae checks it itself and reads alike either way
inline bool foamRegexEscapeRefused(const char* p, std::size_t n)
{
    static const char spec[] = ".[\\()*+?{|^$";
    for (std::size_t i = 0; i < n; )
    {
        const char c = p[i++];
        if (c == '\\')
        {
            if (i == n || std::strchr(spec, p[i]) == nullptr || p[i] == '\0')
            {
                return true;
            }
            ++i;
        }
        else if (c == '[')
        {
            std::size_t j = i;
            if (j < n && p[j] == '^') ++j;
            if (j < n && p[j] == ']') ++j;
            for (; j < n && p[j] != ']'; ++j)
            {
                if (p[j] == '[' && j + 1 < n && (p[j + 1] == ':' || p[j + 1] == '.' || p[j + 1] == '='))
                {
                    const char k = p[j + 1];
                    std::size_t e = j + 2;
                    while (e + 1 < n && !(p[e] == k && p[e + 1] == ']')) ++e;
                    j = e + 1;
                }
            }
            i = j < n ? j + 1 : n;
        }
    }
    return false;
}

// A keyType pattern, as OpenFOAM compiles a quoted keyword (keyType.C:73-90, dictionary.C:663-666) or a wordRe that is
// one: regExpCxx::set_pattern (regExpCxx.C:111-180). A pattern the grammar refuses stops OpenFOAM, "Failed to compile
// regular expression '<pattern>'" (regExpCxx.C:170-176), and brae throws that message.
inline FoamRegex compileFoamRegex(const std::string& pattern, bool ignoreCase = false)
{
    FoamRegex out;
    if (dictRegexEcmascript())
    {
        auto flags = std::regex::ECMAScript;
        std::string p = pattern;
        if (p.size() >= 4 && p.compare(0, 4, "(?i)") == 0)
        {
            flags |= std::regex::icase;
            p.erase(0, 4);
        }
        out.re = std::regex(p, flags);
        out.ctrl = FoamRegex::NORMAL;
        return out;
    }
    const char* pat = pattern.data();
    std::size_t len = pattern.size();
    bool negate = false;
    if (len > 2 && pat[0] == '(' && pat[1] == '?')
    {
        pat += 2;
        len -= 2;
        for (bool done = false; !done && len; ++pat, --len)
        {
            switch (*pat)
            {
            case '!': negate = true; break;
            case 'i': ignoreCase = true; break;
            case ')': done = true; break;
            }
        }
    }
    if (len)
    {
        auto flags = std::regex::extended;
        if (ignoreCase)
        {
            flags |= std::regex::icase;
        }
        try
        {
            if (foamRegexEscapeRefused(pat, len))
            {
                throw std::regex_error(std::regex_constants::error_escape);
            }
            out.re.assign(pat, len, flags);
        }
        catch (const std::regex_error& e)
        {
            throw std::runtime_error("brae: Failed to compile regular expression '" + pattern + "'\n" + e.what()
                                     + " (OpenFOAM stops, regExpCxx.C:170-176)");
        }
        out.ctrl = negate ? FoamRegex::NEGATED : FoamRegex::NORMAL;
    }
    return out;
}

// A quoted string read as a wordRe, as #remove reads its names (removeEntry.C:59, wordRe.C:64-81): a pattern when it holds
// a regex meta character not escaped by a backslash, or a character no word holds (wordReI.H:127-129, regExpCxxI.H:42-75,
// wordI.H:59-71), else a literal; and a literal when no expression is left after its prefix (wordReI.H:141-147)
inline FoamRegex compileFoamWordRe(const std::string& text)
{
    if (dictRegexEcmascript())
    {
        return compileFoamRegex(text);
    }
    bool meta = false;
    bool escaped = false;
    for (const char c : text)
    {
        if (c == '\\')
        {
            escaped = !escaped;
        }
        else if (escaped)
        {
            escaped = false;
        }
        else if (c == '.' || c == '*' || c == '+' || c == '?' || c == '(' || c == ')' || c == '|' || c == '[' || c == ']')
        {
            meta = true;
            break;
        }
    }
    bool word = true;
    for (const char c : text)
    {
        word = word && !std::isspace(static_cast<unsigned char>(c)) && c != '"' && c != '\'' && c != '/' && c != ';'
            && c != '{' && c != '}';
    }
    FoamRegex out;
    if (meta || !word)
    {
        out = compileFoamRegex(text);
    }
    if (out.ctrl == FoamRegex::NONE)
    {
        out.ctrl = FoamRegex::LITERAL;
        out.literal = text;
    }
    return out;
}

// Constraint patch types: their boundary field is determined by the mesh patch type itself (OF auto-selects the
// matching constraint fvPatchField), and #includeEtc setConstraintTypes gives each an entry by group. A patch no entry
// names stops buildField, as it stops OpenFOAM, except an empty one (GeometricBoundaryField.C:279-337).
inline bool isConstraintPatchType(const std::string& t)
{
    return t == "empty" || t == "symmetryPlane" || t == "symmetry" || t == "wedge" || t == "cyclic"
        || t == "cyclicAMI" || t == "cyclicACMI" || t == "cyclicPeriodicAMI" || t == "cyclicSlip" || t == "processor"
        || t == "processorCyclic" || t == "nonuniformTransformCyclic";
    // NOTE: "overset" is deliberately NOT here. It is a coupled patch whose fvPatchField cannot be
    // synthesised from the mesh type -- treating it as a constraint made an unsupported overset case run
    // silently. buildPatches refuses it outright (fv_patch.cu).
}

// Coupled INTERFACE patches: the pair whose face values come from the other side of the interface, not
// from a boundary condition. brae handles these on the device (device_cyclic / device_ami), so the
// ordinary boundary machinery -- DeviceBoundary entries, coded-BC scanning, surface-field reads, patch
// field construction -- must skip them.
//
// cyclicACMI belongs here for the same reason it belongs on the device AMI path: it IS a cyclicAMI, plus
// an area split with its coincident nonOverlapPatch wall. The wall half is an ordinary patch and is NOT
// skipped -- it carries the uncovered fraction and needs its real boundary condition.
//
// cyclicSlip and nonuniformTransformCyclic are cyclics under another name (isCyclicAliasType), so a field entry that
// names them is a coupled entry too.
inline bool isCyclicAliasType(const std::string& t);
inline bool isCoupledInterfaceType(const std::string& t)
{
    return t == "cyclic" || t == "cyclicAMI" || t == "cyclicACMI" || t == "cyclicPeriodicAMI" || isCyclicAliasType(t);
}

// A cyclic under another name. Each adds only its TypeName to the cyclic class at every finite-volume level:
// cyclicSlipPolyPatch.H and nonuniformTransformCyclicPolyPatch.H derive from cyclicPolyPatch (same transform, same
// matching), cyclicSlipFvPatch.H / nonuniformTransformCyclicFvPatch.H from cyclicFvPatch, and their fvPatchFields from
// cyclicFvPatchField with nothing overridden. They differ in the POINT patches only (cyclicSlipPointPatch.H applies a
// slip constraint), which brae does not port: vol_point_interpolation.cuh refuses them. A mesh patch of either type is
// read as a cyclic (primitive_mesh.cu) and remembers its own name in PatchInfo::meshType for what is written and said.
inline bool isCyclicAliasType(const std::string& t)
{
    return t == "cyclicSlip" || t == "nonuniformTransformCyclic";
}

struct FoamDict
{
    std::vector<std::pair<std::string, std::vector<std::string>>> leaves;   // key -> value tokens
    std::vector<std::pair<std::string, FoamDict>>                 subs;     // key -> subdict
    // The leaves whose value holds a list the file wrote in OpenFOAM's uniform form `N{v}`. Their tokens hold it
    // written out, `N ( v ... v )` (TokenStream::uniformListAt): the same list to every reader, but not the same
    // text, so a writer that echoes a leaf's text checks here first.
    std::set<std::string> uniformLists;
    // The leaves whose value's first token was a quoted string, its quotes stripped by the tokenizer: a string token,
    // which no Switch reads (Switch.C:227-246)
    std::set<std::string> quotedValues;
    // The leaves whose first token is a number written with its sign apart (`- 1`, `+1`), and that sign (Switch.C:74-77)
    std::map<std::string, char> signedValues;
    // The leaves whose last token, the one a number is read from, was a quoted string: a string token, which OpenFOAM's
    // scalar and label reads stop on (Scalar.C:158-172, int32IO.C:157-170)
    std::set<std::string> quotedLast;
    // The keywords written quoted: a string token, which OpenFOAM makes a pattern (keyTypeI.H:198-209, entryIO.C:57-68). A
    // keyword written as a word is a literal, whatever characters it holds
    std::set<std::string> patternKeys;

    // Every key this dict was ever ASKED for. The point is the complement: a key that is in the file but
    // never in here is an input brae read off disk and then ignored -- the single failure mode that has
    // produced almost every defect in this project (present, parsed, never applied). Recorded on the
    // lookup path itself so it cannot drift from what the code actually consumes; `mutable` because
    // asking a question about a dict is logically const.
    mutable std::set<std::string> queried;

    // Each keyword's place in the dictionary's list (0: not known). OpenFOAM keeps one entry per keyword, a repeat
    // replacing it in its place or merging into it (dictionary.C:641-670, :806-848); leaves and subs keep this order
    std::map<std::string, long> listed;
    // When each keyword's entry was last added or replaced (0: not known). A dictionary read in place tries its
    // patterns newest first, a replaced one again first (dictionary.C:641-697); a copy tries the one listed last first
    // (dictionary.C:111-125, :875-892). A block merged into keeps its mark (dictionary.C:641-650)
    std::map<std::string, long> pushed;
    // How OpenFOAM's reader holds this dictionary: 0 not known, 1 read in place, 2 copied (markHeld)
    int held = 0;

    // a mark later than every one before it
    static long nextWriteMark()
    {
        static std::atomic<long> n{0};
        return ++n;
    }

    // CONTROL BRAE_CONTROL_DICT_UNQUOTED_PATTERN=1: every keyword is tried as a pattern, quoted or not, as before
    static bool unquotedPatterns()
    {
        static const bool on = [] {
            const bool c = std::getenv("BRAE_CONTROL_DICT_UNQUOTED_PATTERN") != nullptr;
            if (c)
            {
                std::printf("CONTROL BRAE_CONTROL_DICT_UNQUOTED_PATTERN INJECTED: a keyword written as a word is tried as "
                            "a pattern; this run's numbers are deliberately wrong\n");
                std::fflush(stdout);
            }
            return c;
        }();
        return on;
    }
    // whether `key` is a pattern here: written quoted (keyType::isPattern, keyTypeI.H:104-107)
    bool isPatternKey(const std::string& key) const
    {
        return patternKeys.count(key) > 0 || unquotedPatterns();
    }
    // whether an entry, value or block, is written under `key` here
    bool writes(const std::string& key) const
    {
        return std::any_of(leaves.begin(), leaves.end(), [&](const auto& l) { return l.first == key; })
            || std::any_of(subs.begin(), subs.end(), [&](const auto& b) { return b.first == key; });
    }
    // whether the pattern keyword `key` matches `name`, as find() and subDict() try every other key
    bool patternMatches(
        const std::string& key,
        const std::string& name) const
    {
        if (key == name || !isPatternKey(key))
        {
            return false;
        }
        try
        {
            return foamRegexMatch(name, compileFoamRegex(key));
        }
        catch (...)
        {
            return false;
        }
    }

    // CONTROL BRAE_CONTROL_DICT_ORDER_UNREAD=1: the order of a value and a block is not read, as before
    static bool orderUnread()
    {
        static const bool on = [] {
            const bool c = std::getenv("BRAE_CONTROL_DICT_ORDER_UNREAD") != nullptr;
            if (c)
            {
                std::printf("CONTROL BRAE_CONTROL_DICT_ORDER_UNREAD INJECTED: a keyword written as a value and as a "
                            "block reads as before; this run's numbers are deliberately wrong\n");
                std::fflush(stdout);
            }
            return c;
        }();
        return on;
    }

    // CONTROL BRAE_CONTROL_DICT_MERGE_SHALLOW=1: a re-opened block merges as before, its blocks replacing earlier ones
    // wholesale and leaving an earlier value of their name in place
    static bool mergeShallow()
    {
        static const bool on = [] {
            const bool c = std::getenv("BRAE_CONTROL_DICT_MERGE_SHALLOW") != nullptr;
            if (c)
            {
                std::printf("CONTROL BRAE_CONTROL_DICT_MERGE_SHALLOW INJECTED: a re-opened block merges one level "
                            "deep, a value it meets kept; this run's numbers are deliberately wrong\n");
                std::fflush(stdout);
            }
            // the two controls that read repeats as before take the one-level merge with them
            return c || std::getenv("BRAE_CONTROL_DICT_ENTRIES_AS_WRITTEN") != nullptr
                   || std::getenv("BRAE_CONTROL_DICT_CONTROL_REPEATS_UNREAD") != nullptr;
        }();
        return on;
    }

    // CONTROL BRAE_CONTROL_DICT_REPEAT_APPENDED=1: a value written again in one block is added after the first, and
    // fvSchemes' and fvSolution's resolver moves a replaced pattern last, as before
    static bool repeatAppended()
    {
        static const bool on = [] {
            const bool c = std::getenv("BRAE_CONTROL_DICT_REPEAT_APPENDED") != nullptr;
            if (c)
            {
                std::printf("CONTROL BRAE_CONTROL_DICT_REPEAT_APPENDED INJECTED: a repeated value is appended and a "
                            "replaced pattern moved last; this run's numbers are deliberately wrong\n");
                std::fflush(stdout);
            }
            return c;
        }();
        return on;
    }

    long listedAt(const std::string& key) const
    {
        const auto it = listed.find(key);
        return it == listed.end() ? 0L : it->second;
    }

    long pushedAt(const std::string& key) const
    {
        const auto it = pushed.find(key);
        return it == pushed.end() ? 0L : it->second;
    }

    // CONTROL BRAE_CONTROL_DICT_PATTERN_ORDER_COPIED=1: every dictionary tries a replaced pattern as a copy does, at its
    // place, as before
    static bool patternOrderCopied()
    {
        static const bool on = [] {
            const bool c = std::getenv("BRAE_CONTROL_DICT_PATTERN_ORDER_COPIED") != nullptr;
            if (c)
            {
                std::printf("CONTROL BRAE_CONTROL_DICT_PATTERN_ORDER_COPIED INJECTED: a replaced pattern is tried at its "
                            "place in every dictionary; this run's numbers are deliberately wrong\n");
                std::fflush(stdout);
            }
            return c;
        }();
        return on;
    }

    // `name` matched by the pattern listed last, `last`, and by the one written last, `newest`: a dictionary OpenFOAM
    // reads in place takes `newest` (dictionary.C:641-697), a copy `last` (dictionary.C:111-125, :875-892). The files
    // parsed here are read by readers brae does not sort into either, so where the two differ it refuses
    std::string patternInForce(const std::string& name, const std::string& last, const std::string& newest) const
    {
        if (last.empty() || newest.empty() || last == newest || patternOrderCopied() || held == 2)
        {
            return last;
        }
        if (held == 1)
        {
            return newest;
        }
        throw std::runtime_error("brae: dictionary entry `" + name + "` is matched by the pattern \"" + newest
                                 + "\", written again after the pattern \"" + last + "\" listed after it, which also "
                                 "matches. OpenFOAM tries a pattern written again first in a dictionary it reads in "
                                 "place (dictionary.C:641-697), and the pattern listed last first in a copy of it "
                                 "(dictionary.C:111-125); brae does not know which this dictionary's reader holds. "
                                 "Refused.");
    }

    // an entry at its place in the list: before the first of its kind listed after it
    template <typename V>
    void insertListed(std::vector<std::pair<std::string, V>>& kind, const std::string& key, V value)
    {
        const long at = listedAt(key);
        auto it = kind.end();
        while (it != kind.begin() && at > 0 && listedAt((it - 1)->first) > at)
        {
            --it;
        }
        kind.insert(it, std::make_pair(key, std::move(value)));
    }

    // a value written for `key` (dictionary.C:641-670): it replaces the entry of that name in its place, else is added
    void putLeaf(
        const std::string& key,
        std::vector<std::string> vals,
        bool uniform,
        bool merging = false,
        bool quoted = false,
        char sign = 0,
        bool lastQuoted = false)
    {
        if (lastQuoted)
        {
            quotedLast.insert(key);
        }
        else
        {
            quotedLast.erase(key);
        }
        if (sign)
        {
            signedValues[key] = sign;
        }
        else
        {
            signedValues.erase(key);
        }
        if (uniform)
        {
            uniformLists.insert(key);
        }
        else
        {
            uniformLists.erase(key);
        }
        if (quoted)
        {
            quotedValues.insert(key);
        }
        else
        {
            quotedValues.erase(key);
        }
        pushed[key] = nextWriteMark();
        if (!merging && repeatAppended())
        {
            leaves.emplace_back(key, std::move(vals));
            listed[key] = nextWriteMark();
            return;
        }
        for (auto& l : leaves)
        {
            if (l.first == key)
            {
                l.second = std::move(vals);
                return;
            }
        }
        const auto s = std::find_if(subs.begin(), subs.end(), [&](const auto& b) { return b.first == key; });
        if (s != subs.end() && !orderUnread())
        {
            subs.erase(s);
        }
        else
        {
            listed[key] = nextWriteMark();
        }
        insertListed(leaves, key, std::move(vals));
    }

    // a block written for `key`: merged into the block of that name (dictionary.C:653-658, :806-848), else it replaces
    // the entry in its place, else it is added
    void putBlock(
        const std::string& key,
        FoamDict body,
        bool merging = false)
    {
        for (auto& b : subs)
        {
            if (b.first == key)
            {
                if (merging && mergeShallow())
                {
                    b.second = std::move(body);
                }
                else
                {
                    b.second.mergeIn(std::move(body));
                }
                return;
            }
        }
        const auto l = std::find_if(leaves.begin(), leaves.end(), [&](const auto& v) { return v.first == key; });
        if (l != leaves.end() && merging && mergeShallow())
        {
            return;
        }
        pushed[key] = nextWriteMark();
        if (l != leaves.end() && !orderUnread())
        {
            leaves.erase(l);
            uniformLists.erase(key);
        }
        else
        {
            listed[key] = nextWriteMark();
        }
        insertListed(subs, key, std::move(body));
    }

    // dictionary::merge (dictionary.C:806-848): `from`'s entries in its list order, a block into a block recursively,
    // any other entry replacing the one of its name in place, a new one added
    void mergeIn(FoamDict from)
    {
        std::vector<std::pair<long, long>> order;
        for (std::size_t i = 0; i < from.leaves.size(); ++i)
        {
            order.emplace_back(from.listedAt(from.leaves[i].first), static_cast<long>(i));
        }
        for (std::size_t i = 0; i < from.subs.size(); ++i)
        {
            order.emplace_back(from.listedAt(from.subs[i].first), -1 - static_cast<long>(i));
        }
        std::stable_sort(order.begin(), order.end(),
                         [](const std::pair<long, long>& x, const std::pair<long, long>& y) { return x.first < y.first; });
        for (const auto& o : order)
        {
            if (o.second >= 0)
            {
                auto& l = from.leaves[static_cast<std::size_t>(o.second)];
                const auto sign = from.signedValues.find(l.first);
                putLeaf(l.first, std::move(l.second), from.uniformLists.count(l.first) > 0, true,
                        from.quotedValues.count(l.first) > 0, sign == from.signedValues.end() ? 0 : sign->second,
                        from.quotedLast.count(l.first) > 0);
                if (from.patternKeys.count(l.first))
                {
                    patternKeys.insert(l.first);
                }
                else
                {
                    patternKeys.erase(l.first);
                }
            }
            else
            {
                // a block merged into a block keeps that one's keyword; one replacing a value brings its own
                // (dictionary.C:641-670, :826-836)
                auto& b = from.subs[static_cast<std::size_t>(-1 - o.second)];
                const bool intoBlock = std::any_of(subs.begin(), subs.end(), [&](const auto& x) { return x.first == b.first; });
                if (!intoBlock && from.patternKeys.count(b.first))
                {
                    patternKeys.insert(b.first);
                }
                else if (!intoBlock)
                {
                    patternKeys.erase(b.first);
                }
                putBlock(b.first, std::move(b.second), true);
            }
        }
    }

    // OpenFOAM's search for `name` (dictionarySearch.C:264-299): the literal keyword, else the pattern listed last,
    // which a copied dictionary tries first (dictionary.C:111-125); `ordered` false where brae cannot tell
    struct Answer
    {
        std::string key;
        bool found = false;
        bool block = false;
        bool ordered = true;
    };
    Answer answer(
        const std::string& name,
        bool patterns = true) const
    {
        Answer a;
        std::string leafKey;
        std::string subKey;
        for (const auto& l : leaves)
        {
            leafKey = l.first == name ? name : leafKey;
        }
        for (const auto& s : subs)
        {
            subKey = s.first == name ? name : subKey;
        }
        if (leafKey.empty() && subKey.empty())
        {
            if (!patterns)
            {
                return a;
            }
            std::string newest;
            for (const auto& l : leaves)
            {
                leafKey = patternMatches(l.first, name) ? l.first : leafKey;
                newest = patternMatches(l.first, name) && pushedAt(l.first) >= pushedAt(newest) ? l.first : newest;
            }
            for (const auto& s : subs)
            {
                subKey = patternMatches(s.first, name) ? s.first : subKey;
                newest = patternMatches(s.first, name) && pushedAt(s.first) >= pushedAt(newest) ? s.first : newest;
            }
            const std::string last = leafKey.empty() || (!subKey.empty() && listedAt(subKey) > listedAt(leafKey))
                                   ? subKey : leafKey;
            if (pushedAt(newest) > 0 && patternInForce(name, last, newest) != last)
            {
                const bool leaf = std::any_of(leaves.begin(), leaves.end(),
                                              [&](const auto& l) { return l.first == newest; });
                leafKey = leaf ? newest : std::string();
                subKey = leaf ? std::string() : newest;
            }
        }
        if (leafKey.empty() && subKey.empty())
        {
            return a;
        }
        a.found = true;
        if (leafKey.empty() || subKey.empty())
        {
            a.key = leafKey.empty() ? subKey : leafKey;
            a.block = leafKey.empty();
            return a;
        }
        const long l = listedAt(leafKey);
        const long b = listedAt(subKey);
        a.ordered = l > 0 && b > 0 && l != b && !orderUnread();
        a.block = b > l;
        a.key = a.block ? subKey : leafKey;
        return a;
    }

    const FoamDict* subDict(const std::string& key) const
    {
        queried.insert(key);
        for (const auto& s : subs)
            if (s.first == key) return &s.second;          // literal wins (duplicates were merged at parse)
        const FoamDict* hit = nullptr;
        std::string hitKey;
        std::string newest;
        for (const auto& s : subs)                                              // else last regex match
        {
            if (s.first == key || !isPatternKey(s.first)) continue;
            try
            {
                if (foamRegexMatch(key, compileFoamRegex(s.first)))
                {
                    hit = &s.second;
                    hitKey = s.first;
                    newest = pushedAt(s.first) >= pushedAt(newest) ? s.first : newest;
                    queried.insert(s.first);
                }
            }
            catch (...) {}
        }
        if (patternInForce(key, hitKey, newest) != hitKey)
        {
            for (const auto& s : subs)
                if (s.first == newest) return &s.second;
        }
        return hit;
    }
    // OpenFOAM's dictionary::optionalSubDict (dictionary.C:566-591): the sub-dictionary when there is one,
    // else THIS dictionary. RASModel.C:72 builds every model's coeffDict_ with it, so a coefficient
    // written flat inside `RAS { ... }` without a `<model>Coeffs` sub-dictionary reaches the model --
    // kEpsilon's Cmu, kOmegaSST's betaStar, EddyDiffusivity's Prt (EddyDiffusivity.C:37) alike. brae read
    // the sub-dictionary only, so such a case ran the defaults (queue item 21).
    const FoamDict* optionalSubDict(const std::string& key) const
    {
        const FoamDict* sd = subDict(key);
        return sd ? sd : this;
    }
    // Regex-aware leaf lookup: literal first, else last matching wildcard key (OF semantics).
    const std::vector<std::string>* find(const std::string& name) const
    {
        queried.insert(name);
        const std::vector<std::string>* lit = nullptr;      // LAST literal match wins, as in OpenFOAM
        for (const auto& l : leaves)
            if (l.first == name) lit = &l.second;
        if (lit) return lit;
        const std::vector<std::string>* hit = nullptr;
        std::string hitKey;
        std::string newest;
        for (const auto& l : leaves)                                                // else last regex match
        {
            if (l.first == name || !isPatternKey(l.first)) continue;
            try
            {
                // A regex key that MATCHED counts as consumed -- `"(k|omega|e)" 1e-4` is one entry
                // answering three questions, and reporting it unread would be noise, not a gap.
                if (foamRegexMatch(name, compileFoamRegex(l.first)))
                {
                    hit = &l.second;
                    hitKey = l.first;
                    newest = pushedAt(l.first) >= pushedAt(newest) ? l.first : newest;
                    queried.insert(l.first);
                }
            }
            catch (...) {}
        }
        if (patternInForce(name, hitKey, newest) != hitKey)
        {
            for (const auto& l : leaves)
                if (l.first == newest) return &l.second;
        }
        return hit;
    }
    bool found(const std::string& name) const { return find(name) != nullptr; }

    // OpenFOAM's search finds blocks as well as leaves (dictionarySearch.C:264-299) and stops on a block read as a
    // value (dictionaryEntry.C:70-79); find() sees leaves only, so the value getters refuse where a block answers
    void refuseBlockValue(const std::string& name) const
    {
        if (subs.empty() || blockValueAsAbsent())
        {
            return;
        }
        const Answer a = answer(name);
        if (!a.found || (!a.block && a.ordered))
        {
            return;
        }
        if (!a.ordered)
        {
            throw std::runtime_error("brae: dictionary entry `" + name + "` is answered both by a value and by a block, "
                                     "of which OpenFOAM keeps the one written last (dictionary.C:641-670), and brae "
                                     "does not know which that is here. Refused.");
        }
        const std::string how = a.key != name ? "answered by the block `" + a.key + "`, a pattern written after any "
                                                "value that matches"
                                              : std::string("written as a block, after any value of that name");
        throw std::runtime_error("brae: dictionary entry `" + name + "` is " + how + ", where a value is read: "
                                 "OpenFOAM stops on a block read as a value (dictionaryEntry.C:70-79, \"Attempt to "
                                 "return stream of primitives from a dictionary entry\"). Refused.");
    }
    // CONTROL BRAE_CONTROL_DICT_BLOCK_VALUE_ABSENT=1: a value written as a block reads as absent, as before
    static bool blockValueAsAbsent()
    {
        static const bool on = [] {
            const bool c = std::getenv("BRAE_CONTROL_DICT_BLOCK_VALUE_ABSENT") != nullptr;
            if (c)
            {
                std::printf("CONTROL BRAE_CONTROL_DICT_BLOCK_VALUE_ABSENT INJECTED: a value written as a block reads "
                            "as absent; this run's numbers are deliberately wrong\n");
                std::fflush(stdout);
            }
            return c;
        }();
        return on;
    }
    // CONTROL BRAE_CONTROL_SWITCH_WORDS_HAND=1: the switches once compared against a few words by hand are again
    static bool switchWordsByHand()
    {
        static const bool on = [] {
            const bool c = std::getenv("BRAE_CONTROL_SWITCH_WORDS_HAND") != nullptr;
            if (c)
            {
                std::printf("CONTROL BRAE_CONTROL_SWITCH_WORDS_HAND INJECTED: switches compared against a few words by "
                            "hand; this run's numbers are deliberately wrong\n");
                std::fflush(stdout);
            }
            return c;
        }();
        return on;
    }

    // CONTROL BRAE_CONTROL_DICT_QUOTED_NUMBER=1: a quoted number is read as the number, as before
    static bool quotedNumbersRead()
    {
        static const bool on = [] {
            const bool c = std::getenv("BRAE_CONTROL_DICT_QUOTED_NUMBER") != nullptr;
            if (c)
            {
                std::printf("CONTROL BRAE_CONTROL_DICT_QUOTED_NUMBER INJECTED: a quoted number is read as the number; "
                            "this run's numbers are deliberately wrong\n");
                std::fflush(stdout);
            }
            return c;
        }();
        return on;
    }
    // a number read from `v`'s last token, a quoted string: OpenFOAM's read stops on a string token (`what`, its message)
    void refuseQuotedNumber(const std::string& name, const std::vector<std::string>* v, const char* what) const
    {
        if (quotedNumbersRead())
        {
            return;
        }
        for (const auto& l : leaves)
        {
            if (&l.second == v && quotedLast.count(l.first))
            {
                throw std::runtime_error("brae: dictionary entry `" + name + "` gives the quoted string \"" + v->back()
                                         + "\" where a number is read: OpenFOAM stops, \"" + what + "string\". Refused.");
            }
        }
    }
    // CONTROL BRAE_CONTROL_DICT_EXCESS_TOKENS_READ=1: a number or a switch read from an entry with tokens after its value,
    // as before (a number from the last token, a switch from the first)
    static bool excessTokensRead()
    {
        static const bool on = [] {
            const bool c = std::getenv("BRAE_CONTROL_DICT_EXCESS_TOKENS_READ") != nullptr;
            if (c)
            {
                std::printf("CONTROL BRAE_CONTROL_DICT_EXCESS_TOKENS_READ INJECTED: a number or a switch is read from an "
                            "entry with tokens after its value; this run's numbers are deliberately wrong\n");
                std::fflush(stdout);
            }
            return c;
        }();
        return on;
    }
    // OpenFOAM's typed read takes the value and stops on any token left after it (dictionary::checkITstream,
    // dictionary.C:257-298, from get, getOrDefault and readEntry, dictionaryTemplates.C:106-476, and from a dimensioned
    // read, dimensionedType.C:73-111). A number stands after an optional word, a dimensioned name, and an optional
    // dimension set (dimensionedType.C:35-70); a switch is the first token. An entry whose value is no number is left
    // to the read as before
    void refuseExcessTokens(const std::string& name, const std::vector<std::string>& v, bool number) const
    {
        std::size_t i = 0;
        if (number)
        {
            if (i < v.size() && !v[i].empty() && !notWordToken(v[i]) && v[i][0] != '[' && v[i] != "(")
            {
                ++i;
            }
            if (i < v.size() && !v[i].empty() && v[i][0] == '[')
            {
                while (i < v.size() && (v[i].empty() || v[i].back() != ']'))
                {
                    ++i;
                }
                ++i;
            }
            if (i >= v.size() || !isFoamNumberToken(v[i]))
            {
                return;
            }
        }
        if (i + 1 >= v.size() || excessTokensRead())
        {
            return;
        }
        excessTokensStop(name, v, i);
    }
    // the stop for the tokens after v[i], the value's last: OpenFOAM's count, where a bracket the tokenizer here glues
    // to a number or word is a token of its own (ISstream.C:711-790)
    [[noreturn]] static void excessTokensStop(const std::string& name, const std::vector<std::string>& v, std::size_t i)
    {
        std::size_t n = 0;
        for (std::size_t k = i + 1; k < v.size(); ++k)
        {
            const std::string& t = v[k];
            n += 1 + (t.size() > 1 && t.front() == '[' ? 1 : 0) + (t.size() > 1 && t.back() == ']' ? 1 : 0);
        }
        throw std::runtime_error("brae: Entry '" + name + "' has " + std::to_string(n)
                                 + " excess tokens in stream: OpenFOAM's read of it takes its value, ending `" + v[i]
                                 + "`, and stops on what follows (dictionary.C:257-298), and brae stops with it.");
    }
    // CONTROL BRAE_CONTROL_DICT_WORD_EXCESS_TOKENS_READ=1: a word or a list read from an entry with tokens after its
    // value, as before (a word from the first token, a list from every token)
    static bool wordExcessTokensRead()
    {
        static const bool on = [] {
            const bool c = std::getenv("BRAE_CONTROL_DICT_WORD_EXCESS_TOKENS_READ") != nullptr;
            if (c)
            {
                std::printf("CONTROL BRAE_CONTROL_DICT_WORD_EXCESS_TOKENS_READ INJECTED: a word or a list is read "
                            "from an entry with tokens after its value; this run's numbers are deliberately wrong\n");
                std::fflush(stdout);
            }
            return c;
        }();
        return on;
    }
    // A list or vector read takes the value and stops on what follows, as the number read does (checkITstream from get,
    // readEntry and the dimensioned read): after an optional word (a dimensioned name, a Function1's or a field's
    // `uniform`) and dimension set, the value is a number or one list, its size before its `(` (ListIO.C:196-203). Any
    // other form is left to the read as before. `stream`: an entry OpenFOAM reads from its stream with no check
    void refuseListExcessTokens(const std::string& name, const std::vector<std::string>& v, bool stream) const
    {
        if (stream || wordExcessTokensRead())
        {
            return;
        }
        std::size_t i = 0;
        if (i < v.size() && !v[i].empty() && !notWordToken(v[i]) && v[i][0] != '[' && v[i] != "(")
        {
            ++i;
        }
        if (i < v.size() && !v[i].empty() && v[i][0] == '[')
        {
            while (i < v.size() && (v[i].empty() || v[i].back() != ']'))
            {
                ++i;
            }
            ++i;
        }
        if (i + 1 < v.size() && isFoamNumberToken(v[i]) && v[i + 1] == "(")
        {
            ++i;
        }
        if (i >= v.size())
        {
            return;
        }
        std::size_t end = i;
        if (v[i] == "(")
        {
            int depth = 0;
            for (end = i; end < v.size(); ++end)
            {
                if (v[end] == "(")
                {
                    ++depth;
                }
                else if (v[end] == ")" && --depth == 0)
                {
                    break;
                }
            }
            if (end >= v.size())
            {
                return;
            }
        }
        else if (!isFoamNumberToken(v[i]))
        {
            return;
        }
        if (end + 1 < v.size())
        {
            excessTokensStop(name, v, end);
        }
    }
    // Value extraction: scalar/int is the LAST value token (handles `key [dims] value`); word is first.
    scalar scalarOr(const std::string& name, scalar def) const
    {
        refuseBlockValue(name);
        const auto* v = find(name);
        if (v && !v->empty())
        {
            refuseExcessTokens(name, *v, true);
            refuseQuotedNumber(name, v, "Wrong token type - expected scalar value, found ... ");   // Scalar.C:158-172
        }
        return (v && !v->empty()) ? foamReadScalar(v->back()) : def;
    }
    int intOr(const std::string& name, int def) const
    {
        refuseBlockValue(name);
        const auto* v = find(name);
        if (v && !v->empty())
        {
            refuseExcessTokens(name, *v, true);
            refuseQuotedNumber(name, v, "Wrong token type - expected label (int32), found ... ");   // int32IO.C:157-170
        }
        return (v && !v->empty()) ? foamReadLabel(v->back()) : def;
    }
    // a word read, get<word> and its kin (an Enum's, a fileName's, a wordRe's), stops on any token after the word
    // (checkITstream, dictionary.C:257-298)
    std::string wordOr(const std::string& name, const std::string& def) const
    {
        const auto* v = find(name);
        if (v && v->size() > 1 && !wordExcessTokensRead())
        {
            excessTokensStop(name, *v, 0);
        }
        return (v && !v->empty()) ? v->front() : def;
    }
    // the first word of an entry OpenFOAM reads from its stream, with no check of what follows: a smoother or a
    // preconditioner written as a word (`e.stream() >> name`, lduMatrixSmoother.C:51-59, lduMatrixPreconditioner.C:
    // 77-86; written as a dictionary, its word is read with wordOr), a motion diffusivity's type (motionDiffusivity.C:
    // 51-57), and controlDict's application, which no solver reads
    std::string wordHeadOr(const std::string& name, const std::string& def) const
    {
        const auto* v = find(name);
        return (v && !v->empty()) ? v->front() : def;
    }
    // Foam::Switch, transcribed from Switch.C:92-137 -- ALL of it, because the three forms brae read by
    // hand each accepted a different subset. The single characters are real (Switch.C:94-104) and so are
    // `none`/`any`, and an UNKNOWN word is OpenFOAM's `Unknown switch <str>` FatalError (Switch.C:130-136),
    // NOT false and not true. brae's hand-rolled tests read every unknown word -- a typo `of`, a stray
    // `On;` with a capital -- as TRUE, which is a silent substitution in front of a case setting.
    bool switchOr(const std::string& name, bool def) const
    {
        refuseBlockValue(name);
        const auto* v = find(name);
        if (!v || v->empty()) return def;
        refuseExcessTokens(name, *v, false);
        return switchToken(v->front(), name, leafQuoted(v), leafSign(v));
    }
    // the sign `v`, a leaf of this dictionary, was written with apart from its first number, or 0
    char leafSign(const std::vector<std::string>* v) const
    {
        for (const auto& l : leaves)
        {
            if (&l.second == v)
            {
                const auto it = signedValues.find(l.first);
                return it == signedValues.end() ? 0 : it->second;
            }
        }
        return 0;
    }
    // whether `v`, a leaf of this dictionary, was a quoted string, its quotes stripped by the tokenizer
    bool leafQuoted(const std::vector<std::string>* v) const
    {
        for (const auto& l : leaves)
        {
            if (&l.second == v)
            {
                return quotedValues.count(l.first) > 0;
            }
        }
        return false;
    }
    // ...and the leaf written last under the literal key `key`
    bool keyQuoted(const std::string& key) const
    {
        return quotedValues.count(key) > 0;
    }
    // a switch's token as Switch reads it: a string token stops OpenFOAM (Switch.C:227-246)
    // ...and a sign written apart from its number is a punctuation token OpenFOAM's Switch stops on too
    // (ISstream.C:586-593, :769-772), where brae's tokenizer holds the number it signs (TokenStream::signAt)
    static bool switchToken(const std::string& w, const std::string& name, bool quoted, char sign = 0)
    {
        if (sign && !switchStringsRead())
        {
            // the input as written: the sign, then the number it signs, which the tokenizer holds signed (joinSigns): a `+`
            // holds it as written, a `-` negated (a zero's own sign is not kept)
            const std::string number = sign == '+' || std::strtod(w.c_str(), nullptr) == 0.0
                                     ? w : w[0] == '-' ? w.substr(1) : "-" + w;
            const std::string written = std::getenv("BRAE_CONTROL_DICT_SWITCH_SIGN_QUOTED") ? w : number;
            throw std::runtime_error("Unknown switch `" + std::string(1, sign) + " " + written + "` for entry `" + name + "`: "
                                     "OpenFOAM reads the `" + std::string(1, sign) + "` before the number as "
                                     "punctuation and stops, \"Wrong token - expected bool/switch, found ...: "
                                     "punctuation '" + std::string(1, sign) + "'\" (ISstream.C:586-593, :769-772, "
                                     "Switch.C:74-77)");
        }
        if (quoted && !switchStringsRead())
        {
            throw std::runtime_error("brae: dictionary entry `" + name + "` holds the string \"" + w + "\" where a "
                                     "switch is read: OpenFOAM stops, \"Wrong token - expected bool/switch, found ...: "
                                     "string \"" + w + "\"\" (Switch.C:74-77, :227-246)");
        }
        return switchWord(w, name);
    }
    // ...for a reader that takes the token off its stream or the file's text, its quotes kept (switchText)
    // CONTROL BRAE_CONTROL_SWITCH_SITES_QUOTED_READ=1: these readers take a quoted word as a switch, as before
    static bool switchAt(const std::string& w, const std::string& name, bool quoted, char sign = 0)
    {
        static const bool unread = [] {
            const bool c = std::getenv("BRAE_CONTROL_SWITCH_SITES_QUOTED_READ") != nullptr;
            if (c)
            {
                std::printf("CONTROL BRAE_CONTROL_SWITCH_SITES_QUOTED_READ INJECTED: the patch, mesh and motion readers "
                            "take a quoted word as a switch; this run's numbers are deliberately wrong\n");
                std::fflush(stdout);
            }
            return c;
        }();
        return switchToken(w, name, quoted && !unread, sign);
    }
    static bool switchText(const std::string& v, const std::string& name)
    {
        const bool quoted = v.size() >= 2 && v.front() == '"' && v.back() == '"';
        return switchAt(quoted ? v.substr(1, v.size() - 2) : v, name, quoted);
    }
    // CONTROL BRAE_CONTROL_SWITCH_STRINGS_READ=1: a quoted word, a `+` before a label and a label past 32 bits read as
    // a switch, as before
    static bool switchStringsRead()
    {
        static const bool on = [] {
            const bool c = std::getenv("BRAE_CONTROL_SWITCH_STRINGS_READ") != nullptr;
            if (c)
            {
                std::printf("CONTROL BRAE_CONTROL_SWITCH_STRINGS_READ INJECTED: a quoted word, `+1` and a label past 32 "
                            "bits read as a switch; this run's numbers are deliberately wrong\n");
                std::fflush(stdout);
            }
            return c;
        }();
        return on;
    }
    // one token as Switch reads it, for the readers that hold a word rather than a dictionary
    static bool switchWord(const std::string& w, const std::string& name)
    {
        if (w == "false" || w == "no" || w == "off" || w == "none" || w == "0" || w == "f" || w == "n")
        {
            return false;
        }
        if (w == "true" || w == "yes" || w == "on" || w == "any" || w == "1" || w == "t" || w == "y")
        {
            return true;
        }
        // a label token is bool(label) (Switch.C:233-236). OpenFOAM's tokenizer starts a number at a digit or `-` only,
        // a `+` being punctuation (ISstream.C:586-593, :712), and reads a label that fits one, else a scalar
        // (ISstream.C:765-780; 32 bits, OpenFOAM's default WM_LABEL_SIZE): Switch stops on punctuation and on a scalar
        // CONTROL BRAE_CONTROL_SWITCH_LABEL_UNKNOWN=1: a label other than 0 and 1 is an unknown switch
        if (!w.empty() && w[0] == '+' && !switchStringsRead())
        {
            throw std::runtime_error("Unknown switch " + w + " for entry `" + name + "`: OpenFOAM reads `+` as "
                                     "punctuation and stops, \"Wrong token - expected bool/switch, found ...: punctuation "
                                     "'+'\" (ISstream.C:586-593, Switch.C:74-77)");
        }
        const std::size_t s0 = (!w.empty() && (w[0] == '-' || (w[0] == '+' && switchStringsRead()))) ? 1 : 0;
        if (w.size() > s0 && w.find_first_not_of("0123456789", s0) == std::string::npos)
        {
            const std::size_t lead = w.find_first_not_of('0', s0);
            const std::string digits = lead == std::string::npos ? std::string("0") : w.substr(lead);
            const bool fits = digits.size() < 10
                           || (digits.size() == 10 && digits <= (s0 && w[0] == '-' ? "2147483648" : "2147483647"));
            if (!fits && !switchStringsRead())
            {
                throw std::runtime_error("Unknown switch " + w + " for entry `" + name + "`: a number past a 32-bit "
                                         "label, which OpenFOAM reads as a scalar and Switch stops on, \"Wrong token - "
                                         "expected bool/switch, found ...: double " + w + "\" (ISstream.C:765-780, "
                                         "Switch.C:74-77)");
            }
            static const bool unknown = [] {
                const bool c = std::getenv("BRAE_CONTROL_SWITCH_LABEL_UNKNOWN") != nullptr;
                if (c) std::printf("CONTROL BRAE_CONTROL_SWITCH_LABEL_UNKNOWN INJECTED: a label switch is unknown\n");
                return c;
            }();
            if (!unknown) return w.find_first_not_of("0", s0) != std::string::npos;
        }
        throw std::runtime_error(unknownSwitch(w, name));
    }
    // OpenFOAM's message for a word Switch cannot read (Switch.C:71, :357-370)
    static std::string unknownSwitch(const std::string& w, const std::string& name)
    {
        return "Unknown switch " + w + " for entry `" + name + "`: OpenFOAM stops on it, \"Expected true/false, "
               "on/off... found " + w + "\"";
    }
    // OpenFOAM's tokenizer reads a token that starts with a digit, `-` or `.` as a number or punctuation, never as a
    // word (ISstream.C:705-790)
    static bool notWordToken(const std::string& w)
    {
        return !w.empty() && ((w[0] >= '0' && w[0] <= '9') || w[0] == '-' || w[0] == '.');
    }
    // Switch::getOrAddToDict looks its key up literally (Switch.C:174-182): a pattern keyword does not answer
    bool literalSwitchOr(const std::string& name, bool def) const
    {
        bool written = false;
        for (const auto& l : leaves)
        {
            written = written || l.first == name;
        }
        for (const auto& b : subs)
        {
            written = written || b.first == name;
        }
        // CONTROL BRAE_CONTROL_SWITCH_PATTERN_KEYS=1: a pattern keyword answers too, as before
        static const bool patterns = [] {
            const bool c = std::getenv("BRAE_CONTROL_SWITCH_PATTERN_KEYS") != nullptr;
            if (c) std::printf("CONTROL BRAE_CONTROL_SWITCH_PATTERN_KEYS INJECTED: a pattern keyword answers a switch\n");
            return c;
        }();
        return written || patterns ? switchOr(name, def) : def;
    }
    // a bool entry as getOrDefault<bool> reads it, through Switch(token) (bool.C:53-57, Switch.C:223-242, :357-375): the
    // same reading as switchOr's, whose words, labels and stops it takes; `who` names the owner in OpenFOAM's stop
    bool boolOr(const std::string& name, bool def, const std::string& who) const
    {
        try
        {
            return switchOr(name, def);
        }
        catch (const std::runtime_error& e)
        {
            throw std::runtime_error(who + ": " + e.what());
        }
    }
    // An entry's tokens without the head OpenFOAM's List reader takes before the values: the compound tag
    // `List<T>` (ListIO.C:186-195) and the size label of `N ( ... )` (ListIO.C:196-203), which is a size and not a
    // value. A uniform list `N{v}` arrives as `N ( v ... v )` (TokenStream::uniformListAt), so without this the
    // getters below read its size as a first value: `3{1.5}` as 3 1.5 1.5 1.5. Only at the head: inside a list an
    // integer before a `(` can be a value (a table's `(0 (1 0 0))`).
    static std::vector<std::string> listBody(const std::vector<std::string>& t)
    {
        std::size_t i = 0;
        if (i < t.size() && t[i].rfind("List<", 0) == 0)
        {
            ++i;
        }
        if (i + 1 < t.size() && t[i + 1] == "(" && !t[i].empty()
            && t[i].find_first_not_of("0123456789") == std::string::npos)
        {
            ++i;
        }
        return std::vector<std::string>(t.begin() + static_cast<std::ptrdiff_t>(i), t.end());
    }
    // List entries (e.g. liftDir (0 1 0); patches (upperWall lowerWall);). Parens are stripped; scalars are the
    // numeric tokens, words are the non-empty bare tokens. Returns def when the key is absent/empty.
    std::vector<scalar> scalarListOr(const std::string& name, const std::vector<scalar>& def, bool stream = false) const
    {
        refuseBlockValue(name);
        const auto* t = find(name);
        if (!t) return def;
        refuseListExcessTokens(name, *t, stream);
        std::string joined;
        for (const auto& s : listBody(*t))
        {
            refuseNumberPrefix(s, "a list's scalar");   // `(1 2/3)`: 1, 2, `/`, 3 to OpenFOAM's tokenizer
            joined += " " + s;
        }
        static const std::regex re(R"([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)");
        std::vector<scalar> v;
        for (std::sregex_iterator it(joined.begin(), joined.end(), re), e; it != e; ++it) v.push_back(foamReadScalar(it->str()));
        return v.empty() ? def : v;
    }
    // A word keeps its parentheses: the tokenizer makes a bare one a token of its own, so only the list's are dropped, and
    // a quoted word holds them as OpenFOAM's word does (word::valid, wordI.H), `"(left|right)wall"` a pattern, `"(U)"`
    // no field U.
    // CONTROL BRAE_CONTROL_WORDLIST_PARENS_STRIPPED=1: every parenthesis stripped from each word, as before
    std::vector<std::string> wordListOr(const std::string& name, const std::vector<std::string>& def,
                                        bool stream = false) const
    {
        refuseBlockValue(name);
        const auto* t = find(name);
        if (!t) return def;
        refuseListExcessTokens(name, *t, stream);
        static const bool stripped = [] {
            const char* v = std::getenv("BRAE_CONTROL_WORDLIST_PARENS_STRIPPED");
            const bool c = v && *v && std::string(v) != "0";
            if (c)
            {
                std::printf("CONTROL BRAE_CONTROL_WORDLIST_PARENS_STRIPPED INJECTED: a list's words lose their "
                            "parentheses; this run's numbers are deliberately wrong\n");
                std::fflush(stdout);
            }
            return c;
        }();
        std::vector<std::string> out;
        for (const auto& s : listBody(*t))
        {
            if (!stripped)
            {
                if (s != "(" && s != ")" && !s.empty()) out.push_back(s);
                continue;
            }
            std::string w;
            for (char ch : s) if (ch != '(' && ch != ')') w += ch;
            if (!w.empty()) out.push_back(w);
        }
        return out.empty() ? def : out;
    }
};

// CONTROL BRAE_CONTROL_DICT_REMOVE_UNREAD=1: the plain reader's `#remove` read as an entry's keyword, its word and the
// entry after it that entry's value, as before
inline bool dictRemoveUnread()
{
    static const bool on = std::getenv("BRAE_CONTROL_DICT_REMOVE_UNREAD") != nullptr;
    static bool said = false;
    if (on && !said)
    {
        said = true;
        std::printf("CONTROL BRAE_CONTROL_DICT_REMOVE_UNREAD INJECTED: a `#remove` is read as an entry's keyword; this "
                    "run's numbers are deliberately wrong\n");
        std::fflush(stdout);
    }
    return on;
}

// `#remove` (removeEntry.C:53-90): the entries of `d`, the dictionary being read, that its word, quoted pattern or list
// of them names, read from `ts` after the directive's word
inline void removeEntries(FoamDict& d, TokenStream& ts)
{
    std::vector<std::pair<std::string, bool>> keys;   // each name, and whether it is a quoted pattern
    if (!ts.eof() && ts.peek() == "(" && !ts.quotedAt(ts.position()))
    {
        ts.next();
        while (!ts.eof() && !(ts.peek() == ")" && !ts.quotedAt(ts.position())))
        {
            const bool q = ts.quotedAt(ts.position());
            keys.emplace_back(ts.next(), q);
        }
        if (ts.eof())
        {
            throw std::runtime_error("brae: `#remove (` opens a list that is not closed");
        }
        ts.next();
    }
    else if (!ts.eof())
    {
        const bool q = ts.quotedAt(ts.position());
        keys.emplace_back(ts.next(), q);
    }
    for (const auto& [k, pattern] : keys)
    {
        // a word ends at a `/` (wordI.H:59-71): OpenFOAM removes the word before it and reads the rest as entries
        // (entryIO.C:174-186); a quoted `a/b` names a scoped entry (removeEntry.C:62-71), which brae does not follow
        if (k.find('/') != std::string::npos || (!pattern && (k == "{" || k == "}" || k == ";" || k[0] == '$')))
        {
            throw std::runtime_error("brae: `#remove " + std::string(pattern ? "\"" : "") + k + (pattern ? "\"" : "")
                                     + "`: brae removes the entries of its own dictionary a word, a quoted pattern or a "
                                     "list of them names (removeEntry.C:53-90), not this. Refused.");
        }
        // a pattern the grammar refuses stops OpenFOAM, and brae with its message (regExpCxx.C:170-176)
        const FoamRegex re = pattern ? compileFoamWordRe(k) : FoamRegex();
        const auto named = [&](const std::string& key) { return pattern ? foamRegexMatch(key, re) : key == k; };
        std::set<std::string> gone;
        for (const auto& l : d.leaves)
        {
            if (named(l.first))
            {
                gone.insert(l.first);
            }
        }
        for (const auto& b : d.subs)
        {
            if (named(b.first))
            {
                gone.insert(b.first);
            }
        }
        d.leaves.erase(std::remove_if(d.leaves.begin(), d.leaves.end(), [&](const auto& l) { return gone.count(l.first); }),
                       d.leaves.end());
        d.subs.erase(std::remove_if(d.subs.begin(), d.subs.end(), [&](const auto& b) { return gone.count(b.first); }),
                     d.subs.end());
        for (const std::string& g : gone)
        {
            d.uniformLists.erase(g);
            d.quotedValues.erase(g);
            d.quotedLast.erase(g);
            d.patternKeys.erase(g);
            d.signedValues.erase(g);
            d.listed.erase(g);
            d.pushed.erase(g);
        }
    }
}

// Parse a dict body from the token cursor. `top` = file top level (read to EOF); else read to '}'.
inline bool dictRepeatQuotingLast();
inline FoamDict parseDictBody(TokenStream& ts, bool top)
{
    FoamDict d;
    while (!ts.eof())
    {
        if (ts.peek() == "}")
        {
            if (!top) ts.next();
            break;
        }
        // AN EMPTY ENTRY IS NOT A KEY. A stray ';' at key position must be skipped, not read as the name
        // of the entry that follows -- otherwise that entry is consumed as this one's VALUE and disappears.
        //
        // It is brae's own $macro expansion that produces them. OF expands `$p;` as a dictionary MERGE:
        // the keyword is `$p` and p's entries are added, so no punctuation is ever duplicated. brae
        // expands it as TEXT, substituting p's captured body -- which ends in its own ';' -- for the `$p`,
        // leaving the file's ';' behind it. So the canonical OpenFOAM override idiom
        //
        //     p      { solver GAMG; tolerance 1e-5;  relTol 0.01; }
        //     pFinal { $p; tolerance 1e-10; relTol 0; }
        //
        // expanded to `... relTol 0.01 ; ; tolerance 1e-10 ; relTol 0 ;` and parsed the second ';' as a
        // key holding "tolerance 1e-10". The override was not merely lost: it was swallowed, so
        // find("tolerance") returned the 1e-5 the macro had pulled in and pFinal silently became p.
        //
        // Measured on pimpleFoam/RAS/oscillatingInletACMI2D, whose pFinal is exactly that idiom: the final
        // pressure corrector stopped at 9.7e-06 instead of 1e-10 and the step's continuity error came out
        // 2.2e-06 against OpenFOAM's 1.3e-14. Skipping the stray ';' here takes it to 2.2e-11.
        //
        // Fixed at the PARSER rather than in the expansion because this is the failure mode that matters:
        // an unparseable empty entry is harmless, an empty entry that eats the next one is a silently
        // ignored input. OF tolerates `;;` in hand-written dictionaries too.
        if (ts.peek() == ";") { ts.next(); continue; }
        // the directive and its word are no entry (removeEntry.C:53-90); the entry after them is
        if (ts.peek() == "#remove" && !ts.quotedAt(ts.position()) && !dictRemoveUnread())
        {
            ts.next();
            removeEntries(d, ts);
            continue;
        }
        // a quoted keyword is a pattern, compiled where the entry is added (keyType.C:73-90, dictionary.C:663-666, :691-694):
        // one the grammar refuses stops OpenFOAM, "Failed to compile regular expression" (regExpCxx.C:170-176). One holding
        // a `/` is a scoped name instead (entryIO.C:295-305)
        if (ts.quotedAt(ts.position()) && ts.peek().find('/') == std::string::npos && !dictRegexEcmascript())
        {
            compileFoamRegex(ts.peek());
        }
        const bool keyQuoted = ts.quotedAt(ts.position()) && ts.peek().find('/') == std::string::npos;
        const std::string key = ts.next();
        if (ts.eof()) break;
        if (ts.peek() == "{")
        {
            ts.next();
            {
                // A REPEATED sub-dictionary MERGES into the existing one, later keys winning -- OpenFOAM's
                // documented behaviour and not the same rule as for leaf entries (those simply override).
                // gasMixing's thermophysicalProperties relies on it: a full `thermoType { type hePsiThermo;
                // ... equationOfState perfectGas; ... }` followed by `thermoType { type heRhoThermo; }`,
                // which foamDictionary resolves to heRhoThermo + perfectGas. Replacing wholesale would have
                // left a thermoType with nothing but `type`, and brae would refuse a case OpenFOAM runs.
                FoamDict body = parseDictBody(ts, false);
                // merged into a block of that name, recursively, else replacing a value of that name in its place
                // (dictionary.C:641-670, :806-848); a block merged into keeps its keyword
                // a repeat keeps the keyword it was first written with, quoted or not (entryIO.C:314-315, :363-367)
                const bool merged = std::any_of(d.subs.begin(), d.subs.end(), [&](const auto& b) { return b.first == key; });
                const bool repeat = d.writes(key) && !dictRepeatQuotingLast();
                d.putBlock(key, std::move(body));
                if (keyQuoted && !repeat)
                {
                    d.patternKeys.insert(key);
                }
                else if (!repeat && !merged)
                {
                    d.patternKeys.erase(key);
                }
            }
        }
        else
        {
            // A leaf ends at `;`, `}` or `{` OUTSIDE parentheses only: inside a list those are the list's own tokens, as
            // OpenFOAM's primitiveEntry reads them (a list of dictionaries is one entry). fieldAverage's
            // `fields ( U { mean on; } p { mean on; } nut { mean on; } );` used to end at U's `{`; the rest was parsed as
            // entries of the function object, its `}` closed it, `p` and `nut` became function objects of their own
            // ("functions/p: type '' is not implemented", a 66 M-cell run, 2026-11-19) and the function object's closing
            // `}` closed `functions`, so every function object after it was dropped without a word
            std::vector<std::string> vals;
            int parens = 0;
            bool uniformList = false;
            const bool quotedValue = !ts.eof() && ts.quotedAt(ts.position());
            const char signValue = ts.eof() ? 0 : ts.signAt(ts.position());
            bool lastQuoted = false;
            while (!ts.eof())
            {
                const std::string& t = ts.peek();
                if (parens == 0 && (t == ";" || t == "}" || t == "{"))
                {
                    // A `{` after a size is OpenFOAM's uniform list `N{v}`, which reaches here written out as `N ( v ... v )`
                    // (TokenStream::uniformListAt) when it is one. Any other shape -- `3{}`, `0{1}`, two values -- is one
                    // List::readList stops on (ListIO.C:246-287); ended here, as a `{` ends every other leaf, its value
                    // became an entry named `{` and its `}` closed this dictionary, the entries after it read into the
                    // one above with nothing said. Refused by name. CONTROL BRAE_CONTROL_UNIFORM_LIST_SPLIT=1: ended
                    // here, as before
                    if (t == "{" && !vals.empty() && !vals.back().empty()
                        && vals.back().find_first_not_of("0123456789") == std::string::npos
                        && !std::getenv("BRAE_CONTROL_UNIFORM_LIST_SPLIT"))
                    {
                        throw std::runtime_error("brae: dictionary entry '" + key + "' holds `" + vals.back() + "{` that is "
                                                 "not OpenFOAM's uniform list `N{value}` (a size, `{`, one value, `}`; "
                                                 "`0{}` when empty)");
                    }
                    break;
                }
                if (t == "(")
                {
                    ++parens;
                    uniformList = uniformList || ts.uniformListAt();
                }
                else if (t == ")" && parens > 0)
                {
                    --parens;
                }
                lastQuoted = ts.quotedAt(ts.position());
                vals.push_back(ts.next());
            }
            // an unclosed `(` has taken the rest of the file: OpenFOAM refuses the entry, and so does brae, by name, rather
            // than read the entries after it as this one's value
            if (parens > 0)
            {
                throw std::runtime_error("brae: dictionary entry '" + key + "' opens a list `(` that is not closed");
            }
            if (!ts.eof() && ts.peek() == ";") ts.next();
            const bool repeat = d.writes(key) && !dictRepeatQuotingLast();
            d.putLeaf(key, std::move(vals), uniformList, false, quotedValue, signValue, lastQuoted);
            if (keyQuoted && !repeat)
            {
                d.patternKeys.insert(key);
            }
            else if (!repeat)
            {
                d.patternKeys.erase(key);
            }
        }
    }
    return d;
}

inline FoamDict readDict(const std::string& path)
{
    // expandVars=true: expand $macros in constant/system dicts too, e.g. $RASturbModel / $nu pulled in from an
    // #included system/include/caseDefinition. OF expands $variables in every dictionary (a field file is just a
    // dictionary), so match that here rather than only in the field reader and fvSchemes.
    TokenStream ts(path, /*expandVars=*/true);
    FoamDict d = parseDictBody(ts, true);
    // the copies OpenFOAM's readers make (FoamDict::held): a turbulence model's coefficients, its `<type>Coeffs`
    // dictionaries under RAS and LES (RASModel.C:69-72 and LESModel.C:69-72 copy RAS and LES and take the coefficients
    // from the copy; a LES delta reads its `<type>Coeffs` there too, LESdelta.C:71-110)
    const std::size_t s = path.find_last_of('/');
    if (path.substr(s == std::string::npos ? 0 : s + 1) == "turbulenceProperties")
    {
        const std::function<void(FoamDict&)> copied = [&](FoamDict& x)
        {
            x.held = 2;
            for (auto& b : x.subs)
            {
                copied(b.second);
            }
        };
        for (auto& m : d.subs)
        {
            for (auto& c : m.second.subs)
            {
                if ((m.first == "RAS" || m.first == "LES") && c.first.size() > 6
                    && c.first.compare(c.first.size() - 6, 6, "Coeffs") == 0)
                {
                    copied(c.second);
                }
            }
        }
    }
    return d;
}

// CONTROL BRAE_CONTROL_DICT_UNFOLLOWED_UNREFUSED=1: in fvSchemes and fvSolution, a form brae's reading of repeated
// entries does not follow is read as before, not refused
inline bool dictUnfollowedUnrefused()
{
    static const bool on = std::getenv("BRAE_CONTROL_DICT_UNFOLLOWED_UNREFUSED") != nullptr;
    static bool said = false;
    if (on && !said)
    {
        said = true;
        std::printf("CONTROL BRAE_CONTROL_DICT_UNFOLLOWED_UNREFUSED INJECTED: a dictionary form brae does not follow is "
                    "read as before; this run's numbers are deliberately wrong\n");
        std::fflush(stdout);
    }
    return on;
}

// a dictionary-reading control `name`, its INJECTED line printed once, saying `what` it restores
inline bool dictControl(const char* name, const char* what)
{
    static std::set<std::string> said;
    const bool on = std::getenv(name) != nullptr;
    if (on && said.insert(name).second)
    {
        std::printf("CONTROL %s INJECTED: %s; this run's numbers are deliberately wrong\n", name, what);
        std::fflush(stdout);
    }
    return on;
}

// a data file's `-` or `+` token before a number token, and a `+` glued to one, as its List read takes them: one
// number, 0 - value for `-` (ISstream.C:586-593, :769-772, Scalar.C:145-163). CONTROL BRAE_CONTROL_DICT_SIGN_APART=1
inline void joinSignApart(std::vector<std::string>& t)
{
    if (dictControl("BRAE_CONTROL_DICT_SIGN_APART", "a sign written apart from its number is read as a token of its own"))
    {
        return;
    }
    std::vector<std::string> out;
    out.reserve(t.size());
    for (std::size_t i = 0; i < t.size(); ++i)
    {
        const std::string& w = t[i];
        std::string num;
        if ((w == "-" || w == "+") && i + 1 < t.size() && isFoamNumberToken(t[i + 1]))
        {
            num = t[++i];
        }
        else if (w.size() > 1 && w[0] == '+' && isFoamNumberToken(w.substr(1)))
        {
            num = w.substr(1);
        }
        else
        {
            out.push_back(w);
            continue;
        }
        const bool negative = num[0] == '-';
        const std::string mag = negative ? num.substr(1) : num;
        const bool zero = std::strtod(mag.c_str(), nullptr) == 0.0;
        out.push_back(zero || negative == (w[0] == '-') ? mag : "-" + mag);
    }
    t.swap(out);
}

// CONTROL BRAE_CONTROL_DICT_COMMENT_IN_STRING=1: a `//` or `/*` inside a quoted string starts a comment, as before
inline bool dictCommentInString()
{
    return dictControl("BRAE_CONTROL_DICT_COMMENT_IN_STRING", "a `//` inside a quoted string starts a comment");
}

// past the quoted string starting at s[i]: its closing `"`, a `\` escaping the next character, or an unescaped newline,
// where OpenFOAM's string ends (ISstream.C:909-990)
inline std::size_t quotedStringEnd(const std::string& s, std::size_t i)
{
    for (std::size_t j = i + 1; j < s.size(); ++j)
    {
        if (s[j] == '\\')
        {
            ++j;
        }
        else if (s[j] == '"')
        {
            return j + 1;
        }
        else if (s[j] == '\n')
        {
            return j;
        }
    }
    return s.size();
}

// CONTROL BRAE_CONTROL_DICT_NESTED_UNEXPANDED=1: a keyword `${_${FOAM_EXECUTABLE}}` is left as written, as before
inline bool dictNestedUnexpanded()
{
    return dictControl("BRAE_CONTROL_DICT_NESTED_UNEXPANDED", "a keyword `${...${NAME}...}` is left unexpanded");
}

// CONTROL BRAE_CONTROL_DICT_ROOT_REF_NEAREST=1: `${/name}` and `$:name` take the nearest `name`, as before
inline bool dictRootRefNearest()
{
    return dictControl("BRAE_CONTROL_DICT_ROOT_REF_NEAREST", "`${/name}` and `$:name` take the nearest `name`");
}

// CONTROL BRAE_CONTROL_DICT_DIRECTIVE_SWALLOWS=1: in fvSchemes and fvSolution, a directive's argument and the entry
// after it are read as one entry when brae records the file's `$` targets and finds its keywords, as before
inline bool dictDirectiveSwallows()
{
    return dictControl("BRAE_CONTROL_DICT_DIRECTIVE_SWALLOWS", "a directive line swallows the entry after it");
}

// CONTROL BRAE_CONTROL_DICT_CONTROL_DIRECTIVE_SWALLOWS=1: in controlDict, a directive's argument and the entry after it
// are read as one entry when brae records the file's `$` targets, as before
inline bool dictClimbSpliceUnseen()
{
    return dictControl("BRAE_CONTROL_DICT_CLIMB_SPLICE_UNSEEN", "a climbed name's dictionary's `$name;` keywords are not "
                       "looked at");
}

inline bool dictControlDirectiveSwallows()
{
    return dictControl("BRAE_CONTROL_DICT_CONTROL_DIRECTIVE_SWALLOWS",
                       "a controlDict directive line swallows the entry after it");
}

// CONTROL BRAE_CONTROL_DICT_SUBSTITUTED_UNRECORDED=1: in fvSchemes and fvSolution, the entries a keyword substitution
// adds are not there for a later `$name`, as before
inline bool dictSubstitutedUnrecorded()
{
    return dictControl("BRAE_CONTROL_DICT_SUBSTITUTED_UNRECORDED",
                       "the entries a `$name;` substitution adds are not found by a later `$`");
}

// CONTROL BRAE_CONTROL_DICT_ONE_ENTRY_KEPT=1: a one-entry mode before a `$name;` that adds nothing is kept for
// the entry after it, as before
inline bool dictOneEntryKept()
{
    return dictControl("BRAE_CONTROL_DICT_ONE_ENTRY_KEPT",
                       "a one-entry mode before a `$name;` that adds nothing is read on the entry after it");
}

// CONTROL BRAE_CONTROL_DICT_SUBSTITUTED_AS_BEFORE=1: a substitution's entries recorded as before: a pattern block's
// under the dictionary around it, no pattern, the body's #remove not run, a value cut at its `{`
inline bool dictSubstitutedAsBefore()
{
    return dictControl("BRAE_CONTROL_DICT_SUBSTITUTED_AS_BEFORE", "a substitution's entries are recorded as before");
}

// CONTROL BRAE_CONTROL_DICT_BODY_RAW=1: a `$name` gets a block's text as written, its references resolved where it is
// copied, as before
inline bool dictBodyRaw()
{
    return dictControl("BRAE_CONTROL_DICT_BODY_RAW", "a block's references are resolved where it is copied");
}

// CONTROL BRAE_CONTROL_DICT_REPEAT_REFUSED=1: a `$name` naming a value written more than once is refused, as before
inline bool dictRepeatRefused()
{
    return dictControl("BRAE_CONTROL_DICT_REPEAT_REFUSED", "a value written more than once is refused for `$name`");
}

// CONTROL BRAE_CONTROL_DICT_VERBATIM_SPLIT=1: a `#{ ... #}` split at its braces where values are recorded, and an #eval
// value's `$` names resolved where it is used, as before
inline bool dictVerbatimSplit()
{
    return dictControl("BRAE_CONTROL_DICT_VERBATIM_SPLIT", "a `#{ ... #}` is recorded split at its braces");
}

// CONTROL BRAE_CONTROL_DICT_DISCARDED_MODE_READ=1: an #inputMode in a block protect discards read from the text, as before
inline bool dictDiscardedModeRead()
{
    return dictControl("BRAE_CONTROL_DICT_DISCARDED_MODE_READ", "an #inputMode in a block protect discards is read");
}

// CONTROL BRAE_CONTROL_DICT_ONE_ENTRY_DIRECTIVE=1: a directive after a one-entry mode read as an entry under it, and a
// one-entry word before an #include or ending an included file kept, as before
inline bool dictOneEntryDirective()
{
    return dictControl("BRAE_CONTROL_DICT_ONE_ENTRY_DIRECTIVE",
                       "a directive after #default, #merge, #overwrite, #warn or #error is read under that mode, and "
                       "a one-entry word before an #include or ending an included file is kept");
}

// CONTROL BRAE_CONTROL_DICT_EVAL_DEFERRED=1: the `$` names in an #eval value resolved where the value is used, as before
inline bool dictEvalDeferred()
{
    return dictControl("BRAE_CONTROL_DICT_EVAL_DEFERRED", "an #eval value's `$` names are resolved where it is used");
}

// CONTROL BRAE_CONTROL_DICT_NAMED_BLOCK_UNRECORDED=1: a block `$name {` names recorded as a value, as before
inline bool dictNamedBlockUnrecorded()
{
    return dictControl("BRAE_CONTROL_DICT_NAMED_BLOCK_UNRECORDED", "a block `$name {` names is recorded as a value");
}

// CONTROL BRAE_CONTROL_DICT_DISCARDED_SUBSTITUTED=1: a `$` in a block protect discards substituted and checked, as before
inline bool dictDiscardedSubstituted()
{
    return dictControl("BRAE_CONTROL_DICT_DISCARDED_SUBSTITUTED", "a `$` in a block protect discards is substituted");
}

// CONTROL BRAE_CONTROL_DICT_REPEAT_DOUBTFUL=1: any pattern #remove or `$` keyword before a repeat makes it doubtful, as before
inline bool dictRepeatDoubtful()
{
    return dictControl("BRAE_CONTROL_DICT_REPEAT_DOUBTFUL", "a pattern #remove or `$` keyword makes a later repeat doubtful");
}

// CONTROL BRAE_CONTROL_DICT_CARET_UNREAD=1: `$^name` left as written, as before
inline bool dictCaretUnread()
{
    return dictControl("BRAE_CONTROL_DICT_CARET_UNREAD", "`$^name` is left as written");
}

// CONTROL BRAE_CONTROL_DICT_BLOCK_TWICE_REFUSED=1: a `$name` keyword naming a block written more than once is refused, as
// before
inline bool dictBlockTwiceRefused()
{
    return dictControl("BRAE_CONTROL_DICT_BLOCK_TWICE_REFUSED", "a block written more than once is refused for `$name`");
}

namespace dictEntries
{
// `bodies` each read as a dictionary and merged into the ones before (dictionary.C:806-848), written out to `out`;
// false where one holds a directive, a `$`, a repeat or a form the reader does not follow
inline bool mergedBlocks(const std::vector<std::string>& bodies, std::string& out);
inline bool readOnce(const std::string& body, std::string& out);
// ...under the #inputMode named (merge, overwrite, protect, warn, error)
inline bool readOnce(const std::string& body, std::string& out, const std::string& mode);
}

// CONTROL BRAE_CONTROL_DICT_SPLICE_RAW=1: a `$name;` keyword splices the dictionary's text as written, as before
inline bool dictSpliceRaw()
{
    return dictControl("BRAE_CONTROL_DICT_SPLICE_RAW", "a `$name;` keyword splices the dictionary's text as written");
}

// CONTROL BRAE_CONTROL_DICT_SPLICE_REMOVE_RERUN=1: a substituted block's `#remove` runs again where the keyword stands
inline bool dictSpliceRemoveRerun()
{
    return dictControl("BRAE_CONTROL_DICT_SPLICE_REMOVE_RERUN", "a substituted block's `#remove` runs again where the "
                       "keyword stands");
}

// CONTROL BRAE_CONTROL_DICT_REPEAT_QUOTING_LAST=1: a keyword written twice takes the later write's quoting, as before
inline bool dictRepeatQuotingLast()
{
    return dictControl("BRAE_CONTROL_DICT_REPEAT_QUOTING_LAST", "a keyword written twice takes the later write's quoting");
}

// CONTROL BRAE_CONTROL_DICT_SPLICE_REMOVE_MERGED=1: a substituted block holding a `#remove` read under merge, whatever mode
// the file sets
inline bool dictSpliceRemoveMerged()
{
    return dictControl("BRAE_CONTROL_DICT_SPLICE_REMOVE_MERGED", "a substituted block holding a `#remove` is read under "
                       "merge whatever the mode");
}

// CONTROL BRAE_CONTROL_DICT_SPLICE_MODE_ANY=1: a substituted block that repeats a keyword refused wherever the file sets a
// mode, as before
inline bool dictSpliceModeAny()
{
    return dictControl("BRAE_CONTROL_DICT_SPLICE_MODE_ANY", "a substituted block that repeats a keyword is refused "
                       "wherever the file sets a mode");
}

// CONTROL BRAE_CONTROL_DICT_SPLICE_TWICE_MERGED=1: a substituted block that writes a keyword as a value and then as a
// block read under merge, whatever mode the file sets
inline bool dictSpliceTwiceMerged()
{
    return dictControl("BRAE_CONTROL_DICT_SPLICE_TWICE_MERGED", "a substituted block writing a keyword as a value and "
                       "then as a block is read under merge whatever the mode");
}

// CONTROL BRAE_CONTROL_DICT_EVAL_FIRST_KEYWORD=1: the first `$name` of an #eval body in a plain file read as a keyword
inline bool dictEvalFirstKeyword()
{
    return dictControl("BRAE_CONTROL_DICT_EVAL_FIRST_KEYWORD", "the first `$name` of an #eval body is read as a keyword");
}

// CONTROL BRAE_CONTROL_DICT_ONE_ENTRY_SEMICOLON=1: a `;` after #default, #merge, #overwrite, #warn or #error spends it,
// as before
inline bool dictOneEntrySemicolon()
{
    return dictControl("BRAE_CONTROL_DICT_ONE_ENTRY_SEMICOLON", "a `;` after a one-entry mode is the entry it reads");
}

// CONTROL BRAE_CONTROL_DICT_SCOPED_KEY_FLAT=1: a quoted keyword holding a `/` read as a pattern key where it stands, as
// before
inline bool dictScopedKeyFlat()
{
    return dictControl("BRAE_CONTROL_DICT_SCOPED_KEY_FLAT", "a quoted keyword holding a `/` is a pattern where it stands");
}

// CONTROL BRAE_CONTROL_DICT_SCOPED_PATTERN_REFUSED=1: a scoped keyword whose last word is quoted refused, as before
inline bool dictScopedPatternRefused()
{
    return dictControl("BRAE_CONTROL_DICT_SCOPED_PATTERN_REFUSED", "a scoped keyword ending in a quoted pattern is refused");
}

// CONTROL BRAE_CONTROL_DICT_SLASH_KEY_FLAT=1: an unquoted keyword holding a `/` read as one word, as before
inline bool dictSlashKeyFlat()
{
    return dictControl("BRAE_CONTROL_DICT_SLASH_KEY_FLAT", "an unquoted keyword holding a `/` is one word");
}

// the words a directive reads before the next entry: one for #inputMode, #remove (or a list) and the includes
// (inputMode.C:119, removeEntry.C:60, includeEntry.C:146), none for the one-entry modes; -1 for any other
inline int directiveArgCount(const std::string& w)
{
    static const std::set<std::string> one = {"#inputMode", "#remove", "#include", "#sinclude", "#includeIfPresent",
                                              "#includeEtc", "#sincludeEtc", "#includeFunc"};
    static const std::set<std::string> none = {"#default", "#merge", "#overwrite", "#warn", "#error"};
    return one.count(w) ? 1 : none.count(w) ? 0 : -1;
}

// `${_${FOAM_EXECUTABLE}}` at a keyword: the braces expanded first from the environment (entryIO.C:222-236), an inner
// name the file writes left to the refusals; `directives`: a directive's word is no keyword (inputMode.C:119)
inline std::string expandNestedKeywords(const std::string& raw, bool directives)
{
    if (raw.find("${") == std::string::npos || dictNestedUnexpanded())
    {
        return raw;
    }
    const std::size_t n = raw.size();
    // the end of the `${...}` at i, its braces balanced
    const auto braced = [&](std::size_t i)
    {
        int depth = 0;
        for (std::size_t j = i + 1; j < n; ++j)
        {
            if (raw[j] == '{')
            {
                ++depth;
            }
            else if (raw[j] == '}' && --depth == 0)
            {
                return j;
            }
        }
        return std::string::npos;
    };
    // walk the text by entries: `apply` sees each keyword-position `${...}` and the keywords written
    std::set<std::string> keys;
    const auto walk = [&](const auto& apply)
    {
        bool atEntry = true;
        // the words a directive read at an entry still takes, and whether they are a list `( ... )`
        int args = 0;
        bool list = false;
        for (std::size_t i = 0; i < n; )
        {
            const char c = raw[i];
            if (c == '{' || c == '}' || c == ';')
            {
                atEntry = true;
                args = 0;
                list = false;
                ++i;
                continue;
            }
            if (std::isspace(static_cast<unsigned char>(c)))
            {
                ++i;
                continue;
            }
            if (c == '$' && i + 1 < n && raw[i + 1] == '{')
            {
                const std::size_t e = braced(i);
                if (e == std::string::npos)
                {
                    return;
                }
                if (atEntry)
                {
                    apply(i, e);
                }
                atEntry = false;
                args = 0;
                i = e + 1;
                continue;
            }
            const std::size_t w0 = i;
            while (i < n && !std::isspace(static_cast<unsigned char>(raw[i])) && raw[i] != '{' && raw[i] != '}'
                   && raw[i] != ';' && !(raw[i] == '$' && i + 1 < n && raw[i + 1] == '{'))
            {
                ++i;
            }
            const std::string word = raw.substr(w0, i - w0);
            if (args > 0)
            {
                list = list ? word.find(')') == std::string::npos : word[0] == '(' && word.find(')') == std::string::npos;
                args = list ? args : 0;
                atEntry = args == 0;
                continue;
            }
            if (directives && atEntry && directiveArgCount(word) >= 0)
            {
                args = directiveArgCount(word);
                continue;
            }
            if (atEntry)
            {
                keys.insert(word);
            }
            atEntry = false;
        }
    };
    walk([](std::size_t, std::size_t) {});
    std::string out;
    std::size_t from = 0;
    walk([&](std::size_t i, std::size_t e)
    {
        const std::string inner = raw.substr(i + 2, e - i - 2);
        if (inner.find('$') == std::string::npos)
        {
            return;
        }
        std::string name;
        for (std::size_t k = 0; k < inner.size(); )
        {
            if (inner[k] != '$')
            {
                name += inner[k++];
                continue;
            }
            const bool brace = k + 1 < inner.size() && inner[k + 1] == '{';
            const std::size_t a = k + (brace ? 2 : 1);
            std::size_t b = a;
            while (b < inner.size() && (std::isalnum(static_cast<unsigned char>(inner[b])) || inner[b] == '_'))
            {
                ++b;
            }
            const std::string var = inner.substr(a, b - a);
            const char* env = var.empty() ? nullptr : std::getenv(var.c_str());
            // an unbraced name runs on through `.` and `:` (stringOps.C:280-289); such a name is left as written
            const bool runsOn = !brace && b < inner.size() && (inner[b] == '.' || inner[b] == ':');
            if (!env || !*env || keys.count(var) || runsOn || (brace && (b >= inner.size() || inner[b] != '}')))
            {
                return;
            }
            name += env;
            k = b + (brace ? 1 : 0);
        }
        if (name.empty())
        {
            return;
        }
        for (const char ch : name)
        {
            if (!(std::isalnum(static_cast<unsigned char>(ch)) || ch == '_' || ch == '-' || ch == '.'))
            {
                return;
            }
        }
        out += raw.substr(from, i - from) + "${" + name + "}";
        from = e + 1;
    });
    return from == 0 ? raw : out + raw.substr(from);
}

// OpenFOAM dictionary $variable expansion (db/dictionary expandVariable): e.g. fvSchemes
//   turbulence       bounded Gauss limitedLinear 1;
//   div(phi,k)       $turbulence;
// Strips //... and /*...*/ comments, builds a map of simple "name value... ;" entries (name = plain identifier,
// value not a sub-dict), then substitutes $name / ${name} in the text with that value (a few passes for nesting).
// Faithful to expandVariable for the sibling/ancestor (non-scoped) case used in fvSchemes; preserves newlines so a
// downstream per-line scan is unaffected. `${/name}` and `$:name` take the top level's entry.
// `refuseRepeatsIn`, the file's name (fvSchemes, fvSolution), refuses a reference OpenFOAM resolves otherwise: to an
// entry written twice, written after it, in another instance of a repeated block, or in no dictionary open there, a
// path `$a/b`, a dotted or parent-relative name, a value where a keyword needs a dictionary.
// CONTROL BRAE_CONTROL_DICT_CONTROL_SCOPED_VALUE_UNREAD=1: `$a/b`, `${a/b}`, `$:a.b`, `$a.b` values and controlDict's
// `${./a}` keyword read as before
inline bool dictControlScopedValueUnread()
{
    return dictControl("BRAE_CONTROL_DICT_CONTROL_SCOPED_VALUE_UNREAD",
                       "values naming an entry by its path, and a `${./a}` keyword, are read as before");
}

// CONTROL BRAE_CONTROL_DICT_CONTROL_FORWARD_READ=1: controlDict's `$name` value takes the entry the file writes last,
// wherever it stands, as before
inline bool dictControlForwardRead()
{
    return dictControl("BRAE_CONTROL_DICT_CONTROL_FORWARD_READ", "controlDict's `$name` value takes the last entry written");
}

// CONTROL BRAE_CONTROL_DICT_CONTROL_IN_FORCE_REFUSED=1: a controlDict value whose entry brae's map holds from another
// write than the one in force is refused, as before
inline bool dictControlInForceRefused()
{
    return dictControl("BRAE_CONTROL_DICT_CONTROL_IN_FORCE_REFUSED",
                       "a controlDict `$name` value is refused where brae's map holds another write than the one in force");
}

// CONTROL BRAE_CONTROL_DICT_PLAIN_FLAT=1: a `$name` value in a dictionary other than fvSchemes, fvSolution and controlDict
// takes the last entry of that name the file writes, wherever it stands, as before
inline bool dictPlainFlat()
{
    return dictControl("BRAE_CONTROL_DICT_PLAIN_FLAT", "a `$name` value outside fvSchemes, fvSolution and controlDict takes "
                       "the last entry of that name the file writes, wherever it stands");
}

// a scope the scan opened at a directive's brace (`#eval{`, `#{`), a list's `(` or a sign glued before it too
// (`(#eval{ $U } 0 0)`, as NACA4412's and filmPanel0's blockMeshDicts write it)
// CONTROL BRAE_CONTROL_DICT_GLUED_EVAL_SCOPE=1: a `(#eval{` or `-#eval{` word opens a scope, as before
inline bool dictGluedEvalScope()
{
    return dictControl("BRAE_CONTROL_DICT_GLUED_EVAL_SCOPE", "an #eval glued to a `(` or a sign opens a dictionary");
}

// CONTROL BRAE_CONTROL_DICT_EVAL_BODY_COUNTED=1: an #eval body's parentheses counted in its entry's brackets, as before
inline bool dictEvalBodyCounted()
{
    return dictControl("BRAE_CONTROL_DICT_EVAL_BODY_COUNTED", "an #eval body's parentheses count in its entry's brackets");
}

// CONTROL BRAE_CONTROL_DICT_SPLICED_NAME_REFUSED=1: a `$name` a `$block;` keyword added refused, as before
inline bool dictSplicedNameRefused()
{
    return dictControl("BRAE_CONTROL_DICT_SPLICED_NAME_REFUSED", "a `$name` a `$block;` keyword added is refused");
}

// CONTROL BRAE_CONTROL_DICT_CLIMB_UNREAD=1: a `$..name` keyword or value read as before
inline bool dictClimbUnread()
{
    return dictControl("BRAE_CONTROL_DICT_CLIMB_UNREAD", "a `$..name` is not looked up in the parent dictionary");
}

inline bool dictDirectiveScope(const std::string& w)
{
    const std::size_t a = dictGluedEvalScope() ? 0 : w.find_first_not_of("(+-");
    return a != std::string::npos && a < w.size() && w[a] == '#';
}

namespace dictEntries
{
// a text's tokens, read once for every lookup of a pass, and the value ends found in them
struct TextScan;
inline std::shared_ptr<TextScan> scanText(const std::string& s);
inline std::map<std::string, std::pair<std::size_t, std::size_t>> firstWrites(const TextScan& s, bool last = false);
// the entry `name` a value at `at` of `s` takes (primitiveEntry.C:127-167): the dictionaries open there, innermost
// first, each as read so far, a block written again a new one until it closes (entryIO.C:360-372)
struct InForce
{
    bool found = false;
    bool block = false;
    std::string path;
    std::string value;                // its words, single-spaced
    std::vector<std::string> chain;   // the blocks open at `at` and the key of the entry holding it
    bool splices = false;             // a dictionary searched holds a `$name;` keyword read before `at`
    // each dictionary searched, innermost first: whether it writes `name` itself, where its last such write starts, and
    // where each of its `$name;` keywords stands
    struct Level
    {
        bool held = false;
        std::size_t at = 0;
        std::vector<std::size_t> keywords;
    };
    std::vector<Level> levels;
};

// `patterns`: a keyword's search, each dictionary's literal key and then its patterns, the latest first (dictionary.C:
// 415-444, dictionarySearch.C:262-298)
// `removes`: each #remove read before `at` drops the entries it names from its dictionary (removeEntry.C:53-90)
inline InForce inForce(const TextScan& s, std::size_t at, const std::string& name, bool rooted, bool patterns = false,
                       bool removes = false);
inline bool referenceNames(const std::string& s, std::size_t at, const std::vector<std::string>& names);
inline std::vector<std::pair<std::size_t, std::string>> removedNames(const std::string& t);
}

// `-$x`: the sign stays a token of its own before the entry's tokens (ISstream.C:712-775, primitiveEntry.C:127-210)
// CONTROL BRAE_CONTROL_DICT_SIGN_APART=1: glued, as before
inline void signApart(std::string& out)
{
    const std::size_t n = out.size();
    if (n > 0 && (out[n - 1] == '-' || out[n - 1] == '+')
        && (n == 1 || std::isspace(static_cast<unsigned char>(out[n - 2]))
            || (out[n - 2] != '\0' && std::strchr("(){}[];", out[n - 2]) != nullptr))
        && !dictControl("BRAE_CONTROL_DICT_SIGN_APART", "a sign written apart from its number is read as a token of its "
                        "own"))
    {
        out += ' ';
    }
}

// The environment's string as OpenFOAM's tokens (primitiveEntry.C:171-175, ISstream.C:580-820), single-spaced; false,
// with `why`, where brae's tokenizer would read it otherwise (quotes, `$`, `#`, `;`, braces, a word with parentheses)
inline bool foamEnvTokens(const std::string& v, std::string& out, std::string& why)
{
    std::vector<std::string> t;
    for (std::size_t i = 0; i < v.size(); )
    {
        const char c = v[i];
        if (std::isspace(static_cast<unsigned char>(c)))
        {
            ++i;
            continue;
        }
        if (c == '\0' || std::strchr("\"'$#\\;{}", c) != nullptr)
        {
            why = std::string("holds `") + c + "`";
            return false;
        }
        if (std::strchr("()[]:,=+*/", c) != nullptr)
        {
            t.emplace_back(1, c);
            ++i;
            continue;
        }
        std::size_t e = i + 1;
        if (std::isdigit(static_cast<unsigned char>(c)) || c == '.' || c == '-')
        {
            while (e < v.size() && v[e] != '\0' && (std::isdigit(static_cast<unsigned char>(v[e]))
                                                    || std::strchr("+-.eE", v[e]) != nullptr))
            {
                ++e;
            }
            const std::string n = v.substr(i, e - i);
            if (n != "-" && !isFoamNumberToken(n))
            {
                why = "holds `" + n + "`, which OpenFOAM's tokenizer cannot read as a number";
                return false;
            }
            t.push_back(n);
            i = e;
            continue;
        }
        while (e < v.size() && !std::isspace(static_cast<unsigned char>(v[e])) && v[e] != '\0'
               && std::strchr("\"'/;{}", v[e]) == nullptr)
        {
            ++e;
        }
        const std::string w = v.substr(i, e - i);
        if (w.find_first_of("()$#\\") != std::string::npos)
        {
            why = "holds the word `" + w + "`, which brae's tokenizer does not read as one";
            return false;
        }
        t.push_back(w);
        i = e;
    }
    out.clear();
    for (const std::string& w : t)
    {
        out += (out.empty() ? "" : " ") + w;
    }
    return true;
}

inline std::string expandDictVariables(const std::string& rawIn, const std::string& refuseRepeatsIn = std::string(),
                                       bool controlDict = false, const std::string& plainName = std::string())
{
    // 1. strip comments; a `//` in a string is no comment (ISstream.C:909-990)
    std::string raw;
    raw.reserve(rawIn.size());
    const bool stringsStripped = dictCommentInString();
    for (std::size_t i = 0; i < rawIn.size(); )
    {
        if (rawIn[i] == '"' && !stringsStripped)
        {
            const std::size_t e = quotedStringEnd(rawIn, i);
            raw.append(rawIn, i, e - i);
            i = e;
        }
        else if (rawIn[i] == '/' && i + 1 < rawIn.size() && rawIn[i + 1] == '/')
        {
            while (i < rawIn.size() && rawIn[i] != '\n') ++i;
        }
        else if (rawIn[i] == '/' && i + 1 < rawIn.size() && rawIn[i + 1] == '*')
        {
            i += 2;
            while (i + 1 < rawIn.size() && !(rawIn[i] == '*' && rawIn[i + 1] == '/')) ++i;
            i += 2;
        }
        else raw += rawIn[i++];
    }
    // fvSchemes, fvSolution and controlDict: a directive and its word are no entry, the entry after them is
    const bool directives = refuseRepeatsIn.empty() ? controlDict && !dictControlDirectiveSwallows()
                                                    : !dictDirectiveSwallows();
    raw = expandNestedKeywords(raw, directives);
    // 2. tokenize with { } ; as separate tokens (parens stay inside their token, e.g. div(phi,U)); `#{ ... #}` is one, a
    // verbatim string to its first `#}` (ISstream.C:181-215)
    const bool verbatimSplit = dictVerbatimSplit();
    const auto tokenize = [verbatimSplit](const std::string& t)
    {
        std::vector<std::string> out;
        std::string padded;
        padded.reserve(t.size() * 2);
        const auto flush = [&]()
        {
            std::istringstream is(padded);
            for (std::string w; is >> w; )
            {
                out.push_back(w);
            }
            padded.clear();
        };
        for (std::size_t i = 0; i < t.size(); ++i)
        {
            const char c = t[i];
            if (!verbatimSplit && c == '#' && i + 1 < t.size() && t[i + 1] == '{')
            {
                const std::size_t e = t.find("#}", i + 2);
                const std::size_t end = e == std::string::npos ? t.size() : e + 2;
                flush();
                out.push_back(t.substr(i, end - i));
                i = end - 1;
                continue;
            }
            // `${name}` is ONE token, a reference, and not a block named `$` holding an empty `name`. Read
            // that way it defined `name` as nothing, and the flat map then expanded every later `$name` to
            // nothing: blockMesh/pipe's four `${__edgeSlipDisplacement};` patch entries expanded empty.
            // `${{ expr }}` is an inline #eval and keeps the padding.
            if (c == '$' && i + 1 < t.size() && t[i + 1] == '{')
            {
                const std::size_t close = t.find_first_of("{}; \t\n", i + 2);
                if (close != std::string::npos && close > i + 2 && t[close] == '}')
                {
                    padded += t.substr(i, close + 1 - i);
                    i = close;
                    continue;
                }
            }
            if (c == '{' || c == '}' || c == ';') { padded += ' '; padded += c; padded += ' '; }
            else padded += c;
        }
        flush();
        return out;
    };
    const std::vector<std::string> toks = tokenize(raw);
    // 3. build the variable map: a "name value... ;" entry whose key is a plain identifier and value isn't a subdict
    auto isIdent = [](const std::string& s)
    {
        // Same character set the $name scanner below accepts, and for the same reason: OF's word::valid
        // (wordI.H:59) permits '-' and '.', and cases use them as dictionary keys --
        // `relaxationFactors-SIMPLE`, `sampled.plane-0.25`. Rejecting them here meant such a block was
        // never registered as a variable, so `$relaxationFactors-SIMPLE` had nothing to expand to and
        // resolved to nothing at all. The two rules MUST agree: a name accepted at the use site but
        // refused at the definition site is silently unresolvable.
        if (s.empty() || !(std::isalpha((unsigned char)s[0]) || s[0] == '_')) return false;
        for (char c : s)
            if (!(std::isalnum((unsigned char)c) || c == '_' || c == '-' || c == '.')) return false;
        return true;
    };
    // TWO maps, and the second is what makes `$name` mean what OpenFOAM means by it. `vars` is the flat
    // one this has always built -- every entry under its own bare name, last definition winning -- and
    // `scoped` holds the same values under their FULL PATH ("solvers/U", "relaxationFactors/equations/U").
    // A flat map alone resolves by position in the file rather than by scope, and OpenFOAM's tutorials
    // rely on the difference: angledDuctExplicitFixedCoeff writes
    //     solvers { U { solver smoothSolver; smoother GaussSeidel; nSweeps 2; ... }
    //               "(k|epsilon)" { $U; tolerance 1e-07; relTol 0.1; } }
    //     relaxationFactors { equations { U 0.7; ... } }
    // and the later leaf clobbered the sub-dictionary, so `$U` expanded to `0.7`. k and epsilon then
    // named no solver at all, fell back to BiCGStab, and no notice fired -- the notice keys on `solver`
    // being present and different. Measured, with the block spelled out instead, k lands at 1.00x of
    // OpenFOAM's residual and epsilon at 0.90x; with the shipped `$U;` they sat at 2.56x and 3.16x.
    std::map<std::string, std::string> vars;
    std::map<std::string, std::string> varsAt;   // the full path of the definition `vars` holds
    std::map<std::string, std::string> scoped;
    std::map<std::string, int> definitions;   // how many times the text defines each full path
    std::vector<std::string> path;          // the enclosing block names, innermost last
    auto record = [&](const std::string& name, const std::string& val)
    {
        vars[name] = val;
        std::string full;
        for (const std::string& p : path) { full += p; full += '/'; }
        full += name;
        varsAt[name] = full;
        scoped[full] = val;
        ++definitions[full];
    };
    // ...AND THE PATTERN KEYS -- `"(pcorr|pcorrFinal)" { ... }` -- under the scope they are defined in,
    // in the order they appear. A `$name;` ENTRY may resolve to one: dictionary::substituteScopedKeyword
    // searches REGEX_RECURSIVE (dictionary.C:415-443), and the two multi-paddle waveMakers write
    // `p_rgh { $pcorr; ... }` against exactly that key. A `$name` VALUE may not (below).
    struct PatternDef
    {
        std::string scope;
        std::string pattern;
        std::string value;
        std::string path;   // scope/"pattern", as `written` and `definitions` hold it
        bool block = false;
    };
    std::vector<PatternDef> patternDefs;
    // the full paths written as blocks, by the file or a substitution
    std::set<std::string> blockPaths;
    // controlDict: where each path is first written, and where that entry ends (dictEntries::firstWrites); its last write
    std::map<std::string, std::pair<std::size_t, std::size_t>> writesAt;
    std::map<std::string, std::pair<std::size_t, std::size_t>> lastWritesAt;
    // an entry directive changes how a repeat is read (entryIO.C:193-212)
    static const std::regex directiveRe("(^|[\\s{};])#(remove|inputMode|default|merge|overwrite|warn|error)\\b");
    // every other dictionary (transportProperties, thermophysicalProperties, dynamicMeshDict, the fields, ...): a `$name`
    // value is the entry OpenFOAM has read where the value stands, in that dictionary or one above (primitiveEntry.C:
    // 127-167, dictionarySearch.C:89-350), and a `$name;` keyword the dictionary found there (dictionary.C:415-444), as
    // controlDict's
    const bool plain = refuseRepeatsIn.empty() && !controlDict && !plainName.empty() && !dictPlainFlat();
    const bool scopedValues = controlDict || plain;
    const bool entryDirectives = scopedValues && std::regex_search(raw, directiveRe);
    // the plain reader's #remove: its word, quoted pattern or list is no entry, and the entries it names are gone from its
    // dictionary for the `$` names read after it (removeEntry.C:53-90, primitiveEntry.C:127-167)
    static const std::regex removeRe("(^|[\\s{};])#remove\\b");
    const bool plainRemoves = plain && std::regex_search(raw, removeRe) && !dictRemoveUnread();
    // the words a directive reads at an entry: controlDict's, fvSchemes' and fvSolution's, and the plain reader's #remove
    const auto argCount = [&](const std::string& w)
    {
        return directives ? directiveArgCount(w) : plainRemoves && w == "#remove" ? 1 : -1;
    };
    // CONTROL BRAE_CONTROL_DICT_KEYWORD_UNPLACED=1: a controlDict `$name;` keyword takes the block brae's map holds, and
    // the values after it are not checked, as before
    const bool keywordUnplaced = controlDict && dictControl("BRAE_CONTROL_DICT_KEYWORD_UNPLACED", "a controlDict `$name;` "
                                                            "keyword takes the block brae's map holds, the values after it "
                                                            "unchecked");
    // a `$name;` keyword read before: the entries it adds are none of firstWrites'
    bool keywordAdds = false;
    auto scopeOf = [](const std::vector<std::string>& p, std::size_t depth)
    {
        std::string sc;
        for (std::size_t k = 0; k < depth; ++k) { if (k) sc += '/'; sc += p[k]; }
        return sc;
    };
    auto isQuoted = [](const std::string& s)
    {
        return s.size() >= 2 && s.front() == '"' && s.back() == '"';
    };
    auto recordPattern = [&](const std::string& key, const std::string& val, bool block)
    {
        const std::string sc = scopeOf(path, path.size());
        patternDefs.push_back(PatternDef{sc, key.substr(1, key.size() - 2), val, sc.empty() ? key : sc + '/' + key, block});
        ++definitions[patternDefs.back().path];
    };
    bool atKey = true;
    for (std::size_t i = 0; i < toks.size(); )
    {
        const std::string& tk = toks[i];
        if (tk == "{" || tk == "}" || tk == ";")
        {
            if (tk == "}" && !path.empty()) path.pop_back();
            atKey = true;
            ++i;
            continue;
        }
        if (!atKey)
        {
            ++i;
            continue;
        }
        // a directive and its word, or its list `( ... )`, are no entry; the entry after them is
        const int nargs = argCount(tk);
        if (nargs >= 0)
        {
            ++i;
            if (nargs > 0 && i < toks.size() && !toks[i].empty() && toks[i][0] == '(')
            {
                while (i < toks.size() && toks[i].find(')') == std::string::npos) ++i;
            }
            if (nargs > 0 && i < toks.size() && toks[i] != "{" && toks[i] != "}" && toks[i] != ";") ++i;
            continue;
        }
        if (i + 1 < toks.size() && toks[i + 1] == "{")   // SUBDICT (e.g. intakeType1 { ... } or divSchemes { ... }):
        {
            std::size_t j = i + 2;
            int depth = 1;
            std::string val;   // capture its CONTENT so $intakeType1 -> entries (OF dict-merge)
            while (j < toks.size() && depth > 0)
            {
                if (toks[j] == "{") ++depth;
                else if (toks[j] == "}") { --depth; if (depth == 0) { ++j; break; } }
                if (depth > 0) { if (!val.empty()) val += ' '; val += toks[j]; }
                ++j;
            }
            if (isIdent(tk))
            {
                record(tk, val);
                blockPaths.insert(path.empty() ? tk : scopeOf(path, path.size()) + '/' + tk);
            }
            else if (isQuoted(tk)) recordPattern(tk, val, true);
            // DESCEND into the block (step past name + "{") rather than skip it, so sibling entries DEFINED inside
            // (e.g. `turbulence ...;` inside divSchemes, referenced as $turbulence by div(phi,k)) also register as vars.
            path.push_back(tk);
            i += 2;
            atKey = true;
            continue;
        }
        std::string val;
        std::size_t j = i + 1;
        std::string prev;
        // a list is one value to its `)`, its `{`, `}` and `;` the list's own (primitiveEntryIO.C:198-256): read as blocks,
        // a list of dictionaries -- fieldAverage's `fields ( U { mean on; } p { mean on; } );` -- closed the dictionary
        // holding it at its first `}`, and every entry after it was recorded under the wrong scope
        // CONTROL BRAE_CONTROL_DICT_LIST_BLOCKS_READ=1: a list's `{`, `}` and `;` read as the dictionary's, as before
        static const bool listBlocks = std::getenv("BRAE_CONTROL_DICT_LIST_BLOCKS_READ") != nullptr
                                    && dictControl("BRAE_CONTROL_DICT_LIST_BLOCKS_READ", "a list's `{`, `}` and `;` are "
                                                   "read as the dictionary's when the `$` names are recorded");
        int parens = 0;
        for (; j < toks.size() && ((toks[j] != ";" && toks[j] != "}") || parens > 0); ++j)
        {
            if (!listBlocks && toks[j].compare(0, 2, "#{") != 0)
            {
                bool quoted = false;
                bool closes = false;
                for (const char c : toks[j])
                {
                    quoted = c == '"' ? !quoted : quoted;
                    closes = closes || (!quoted && c == ')');
                    parens += quoted ? 0 : c == '(' ? 1 : c == ')' && parens > 0 ? -1 : 0;
                }
                if (parens > 0 || closes)
                {
                    if (!val.empty()) val += ' ';
                    val += toks[j];
                    prev = toks[j];
                    continue;
                }
            }
            if (toks[j] == "{")
            {
                // A '{' straight after a #directive is that directive's BODY, not a sub-dictionary:
                //     internalField   uniform #eval{ 3.0/1520000.0 };
                // Stopping here recorded the value as "uniform #eval", so every `$internalField` expanded
                // to a #eval with no expression -- and the directive expander (which runs AFTER macros,
                // because #eval bodies may themselves reference macros) then rejected it with a message
                // pointing at the USE site, several patches away from the definition. That is how
                // pimpleFoam/LES/NACA4412's 0/nut failed while its 0/k, written the same way, did not.
                // ...and so is a '{' straight after a size: OpenFOAM's uniform list `N{v}` (UListIO.C:119-123) is one
                // value. Stopping here recorded `h 3{1.5};` as `h 3`, and its `}` then closed the block the definition
                // was in, so every later definition in the file was recorded under the wrong scope. CONTROL
                // BRAE_CONTROL_UNIFORM_LIST_SPLIT=1: stopped here, as before
                const bool afterSize = !prev.empty() && prev.find_first_not_of("0123456789") == std::string::npos
                                    && !std::getenv("BRAE_CONTROL_UNIFORM_LIST_SPLIT");
                if ((!prev.empty() && prev[0] == '#') || afterSize)
                {
                    int d = 1;
                    if (!val.empty()) val += ' ';
                    val += '{';
                    for (++j; j < toks.size() && d > 0; ++j)
                    {
                        if      (toks[j] == "{") ++d;
                        else if (toks[j] == "}") --d;
                        val += ' ';
                        val += toks[j];
                    }
                    --j;                 // the loop's own ++j steps past the closing '}'
                    prev = "}";
                    continue;
                }
                break;                   // a genuine sub-dictionary ends the value
            }
            if (!val.empty()) val += ' ';
            val += toks[j];
            prev = toks[j];
        }
        // Skip a self-reference like `z0 $z0;` (an inner-scope entry that pulls from an outer variable of the SAME
        // name -- OF scoping). In brae's flat var map this would overwrite the real outer value with an unresolvable
        // self-ref, so keep the outer definition (e.g. `z0 uniform 0.1;` from an #include'd ABLConditions).
        if (isIdent(tk) && val != "$" + tk && val != "${" + tk + "}") record(tk, val);
        else if (isQuoted(tk)) recordPattern(tk, val, false);
        i = j;
        atKey = true;
    }
    // where each entry is first written, and in which instances of its enclosing blocks: OpenFOAM substitutes only
    // what is already read, and reads a repeated block as a new dictionary (entryIO.C:274, 364-370)
    using Instances = std::vector<std::pair<std::string, int>>;
    std::map<std::string, std::pair<std::size_t, Instances>> written;
    // every write of each entry: where, in which instances, whether a value (not a block), and whether it replaces one
    // written before it there (merge and overwrite, dictionary.C:632-708)
    struct Write
    {
        std::size_t at;
        Instances open;
        bool leaf;
        bool merging;
        bool clears = false;   // overwrite: a block written over one is cleared first (entryIO.C:352-359)
    };
    std::map<std::string, std::vector<Write>> writes;
    // what each write of an entry holds once read, by its path and where it is written (fvSchemes, fvSolution)
    std::map<std::pair<std::string, std::size_t>, std::string> writeContent;
    // the other files: each value as read where it is written, its references expanded in its own dictionary
    // (primitiveEntry.C:127-167), the last write read so far
    std::map<std::string, std::string> readAs;
    // ...each block too, as read where it is written (the plain reader), and the keys a `$name;` keyword has added
    std::map<std::string, std::string> blockAs;
    std::set<std::string> splicedNames;
    // ...and each such keyword: where it is read, the entries it adds (a value's words, a block's `{`), and whether it
    // adds one brae cannot name (a `$` keyword or a directive in its body)
    struct Splice
    {
        std::size_t at;
        std::map<std::string, std::string> adds;
        bool opaque;
    };
    std::vector<Splice> spliceReads;
    const auto noteSplice = [&](std::size_t at, const std::vector<std::string>& w)
    {
        Splice sp{at, {}, false};
        for (std::size_t k = 0; k < w.size(); ++k)
        {
            const std::string& t = w[k];
            if (t == ";" || t == "}" || t == "{")
            {
                sp.opaque = sp.opaque || t != ";";
                continue;
            }
            const std::string key = isQuoted(t) ? t.substr(1, t.size() - 2) : t;
            splicedNames.insert(key);
            sp.opaque = sp.opaque || t[0] == '$' || t[0] == '#';
            std::string val = k + 1 < w.size() && w[k + 1] == "{" ? "{" : "";
            int depth = 0;
            for (++k; k < w.size() && (depth > 0 || (w[k] != ";" && w[k] != "}")); ++k)
            {
                depth += w[k] == "{" ? 1 : w[k] == "}" ? -1 : 0;
                if (val != "{")
                {
                    val += (val.empty() ? "" : " ") + w[k];
                }
                if (val == "{" && depth == 0)
                {
                    break;
                }
            }
            if (!isQuoted(t))
            {
                sp.adds[key] = val;
            }
        }
        spliceReads.push_back(sp);
    };
    // whether the file writes a block more than once: a block written again is read as a new dictionary until it closes
    // (entryIO.C:364-370)
    int reopenedAt = -1;
    const auto reopened = [&]()
    {
        if (reopenedAt < 0)
        {
            reopenedAt = 0;
            for (const std::string& b : blockPaths)
            {
                const auto d = definitions.find(b);
                reopenedAt = reopenedAt || (d != definitions.end() && d->second > 1);
            }
        }
        return reopenedAt > 0;
    };
    // whether each `$` name of `v` finds the same entry wherever `v` is read: a path from the top level, or a name the file
    // writes once and only at its top level
    const auto refsSame = [&](const std::string& v)
    {
        for (std::size_t d = v.find('$'); d != std::string::npos; d = v.find('$', d + 1))
        {
            std::size_t a = d + 1;
            a += a < v.size() && v[a] == '{' ? 1 : 0;
            if (a < v.size() && (v[a] == '/' || v[a] == ':' || v[a] == '^'))
            {
                continue;
            }
            std::size_t b = a;
            while (b < v.size() && (std::isalnum(static_cast<unsigned char>(v[b])) || v[b] == '_' || v[b] == '-'))
            {
                ++b;
            }
            const std::string n = v.substr(a, b - a);
            const auto once = definitions.find(n);
            // in an #eval or #calc string a name ends at `/`, a division (stringOps.C:280-288, evalEntry.C:105)
            const bool expr = v.rfind("#eval", d) != std::string::npos || v.rfind("#calc", d) != std::string::npos;
            if (n.empty() || (b < v.size() && (v[b] == '.' || (v[b] == '/' && !expr) || v[b] == '$' || v[b] == '{'))
                || once == definitions.end() || once->second != 1)
            {
                return false;
            }
            for (const auto& def : definitions)
            {
                const std::string& f = def.first;
                if (f.size() > n.size() && f.compare(f.size() - n.size() - 1, n.size() + 1, "/" + n) == 0)
                {
                    return false;
                }
            }
        }
        return true;
    };
    // the mode the last #inputMode before `at` set: merge if none, or for a name it does not know (inputMode.C:113-135)
    const auto modeAt = [](const std::string& t, std::size_t at)
    {
        const std::size_t m = at == 0 ? std::string::npos : t.rfind("#inputMode", at - 1);
        if (m == std::string::npos)
        {
            return std::string("merge");
        }
        std::size_t a = m + 10;
        while (a < t.size() && std::isspace(static_cast<unsigned char>(t[a])))
        {
            ++a;
        }
        std::size_t b = a;
        while (b < t.size() && !std::isspace(static_cast<unsigned char>(t[b])) && t[b] != ';' && t[b] != '{'
               && t[b] != '}')
        {
            ++b;
        }
        const std::string w = t.substr(a, b - a);
        return w == "overwrite" || w == "protect" || w == "warn" || w == "error" ? w : std::string("merge");
    };
    // A substituted block that repeats a keyword, as OpenFOAM held it once read: its entries were read under the
    // #inputMode in force where the block is written (entryIO.C:317-360, inputMode.C:101-107; a one-entry mode is spent
    // on the block's own keyword, its entries reading under the global mode, entry.H:160-166). `once` is the block read
    // under merge, and becomes the block read under that mode. True where brae does not follow it: protect where it
    // keeps another entry, warn and error, which stop on the repeat, or modes that read it differently where brae
    // cannot tell which was in force
    // `why` the mode that stops brae, and what OpenFOAM does under it
    const auto spliceModeChanges = [&](const std::string* path, int pass, const std::string& body, std::string& once,
                                       std::string& why)
    {
        std::set<std::string> modes;
        const auto w = path && pass == 0 ? written.find(*path) : written.end();
        if (w != written.end())
        {
            modes.insert(modeAt(raw, w->second.first));
        }
        else
        {
            // where it is written is not known: merge, or any mode the file sets
            modes.insert("merge");
            for (std::size_t m = raw.find("#inputMode"); m != std::string::npos; m = raw.find("#inputMode", m + 1))
            {
                modes.insert(modeAt(raw, m + 1));
            }
        }
        if (dictSpliceModeAny())
        {
            static const std::regex modeRe("(^|[\\s{};])#(inputMode|default|merge|overwrite|warn|error)\\b");
            std::string kept, replaced;
            why = "a file that sets a mode";
            return std::regex_search(raw, modeRe)
                   && (!dictEntries::readOnce(body, kept, "protect") || !dictEntries::readOnce(body, replaced, "overwrite")
                       || kept != once || replaced != once);
        }
        std::string read;
        std::string before;
        bool first = true;
        for (const std::string& m : modes)
        {
            // warn and error stop where a keyword repeats (entryIO.C:339-344, dictionary.C:700-707), and read as merge
            // where none does
            std::string r;
            const bool read1 = dictEntries::readOnce(body, r, m == "warn" ? "error" : m);
            if (!read1 || (m == "protect" && r != once))
            {
                why = m == "protect" ? std::string("#inputMode protect, which keeps the entry written first "
                                                   "(entryIO.C:317-335)")
                    : m == "warn"    ? std::string("#inputMode warn, whose failed add of the repeat ends the block's "
                                                   "read and stops OpenFOAM at its `}` (dictionary.C:700-707, "
                                                   "entryIO.C:152-158)")
                                     : "#inputMode " + m + ", which stops on it, \"duplicate entry\" (entryIO.C:339-344)";
                return true;
            }
            if (!first && r != read)
            {
                why = "#inputMode " + before + " or " + m + ", which read it differently, where brae cannot tell which "
                      "is in force";
                return true;
            }
            read = r;
            before = m;
            first = false;
        }
        once = read;
        return false;
    };
    // each `#remove`: the dictionary it stands in, a name it drops, where, and in which block instances
    struct Removal
    {
        std::string scope;
        std::string key;
        std::size_t at;
        Instances open;
    };
    std::vector<Removal> removals;
    // each quoted keyword holding a `/`: the path it writes, from its dictionary or the top, and where (entryIO.C:286-430)
    std::vector<std::pair<std::string, std::size_t>> scopedWrites;
    const auto isScopedKey = [&](const std::string& w)
    {
        return isQuoted(w) && w.find('/') != std::string::npos && !dictScopedKeyFlat();
    };
    // where each block protect or #default discards opens and closes in `raw`: OpenFOAM reads it with no `$` substitution
    // (entryIO.C:317-335)
    std::vector<std::pair<std::size_t, std::size_t>> discardedSpans;
    if (!refuseRepeatsIn.empty())
    {
        std::vector<std::string> sc;
        Instances open;
        std::map<std::string, int> opened;
        std::string last;
        bool atEntry = true;
        // the one-entry mode the next entry is read under, if one stands before it (inputMode.C:139-187)
        std::string oneEntry;
        // depth inside a block protect or #default discards as a repeat (entryIO.C:317-336), or may (`doubtful`: after a
        // `$` substitution or a pattern #remove there), 0 outside; and whether the entry just read opens one
        std::size_t discarded = 0;
        std::size_t doubtful = 0;
        bool discards = false;
        bool doubts = false;
        // the `$` keywords read at each open level, a form not followed here empty
        std::vector<std::vector<std::string>> substituted(1);
        std::size_t discardedFrom = 0;
        // whether the keyword substitution `$name` read in `at` may write `key` there: the block it finds, written once,
        // holds `key` at its own level or a `$` or directive; or it finds a value, a pattern or nothing the text writes
        const auto mayWrite = [&](const std::string& name, const std::string& key, const std::vector<std::string>& at)
        {
            for (std::size_t depth = at.size() + 1; !name.empty() && depth-- > 0; )
            {
                const std::string scope = scopeOf(at, depth);
                const std::string full = scope.empty() ? name : scope + '/' + name;
                const auto it = scoped.find(full);
                const auto times = definitions.find(full);
                if (it != scoped.end())
                {
                    if (!blockPaths.count(full) || times == definitions.end() || times->second != 1)
                    {
                        return true;
                    }
                    int d = 0;
                    bool atKey = true;
                    for (const std::string& w : tokenize(it->second))
                    {
                        if (w[0] == '$' || w[0] == '#')
                        {
                            return true;
                        }
                        d += w == "{" ? 1 : w == "}" ? -1 : 0;
                        if (atKey && d == 0 && w != "}" && w != ";" && (isQuoted(w) ? w.substr(1, w.size() - 2) : w) == key)
                        {
                            return true;
                        }
                        atKey = w == "{" || w == "}" || w == ";";
                    }
                    return false;
                }
                for (const PatternDef& pd : patternDefs)
                {
                    try
                    {
                        if (pd.scope == scope && foamRegexMatch(name, compileFoamRegex(pd.pattern)))
                        {
                            return true;
                        }
                    }
                    catch (...)
                    {
                        return true;
                    }
                }
            }
            return true;
        };
        for (std::size_t i = 0; i < raw.size(); )
        {
            const char c = raw[i];
            if (c == '{' || c == '}' || c == ';')
            {
                if (c == '{')
                {
                    const std::string at = sc.empty() ? last : scopeOf(sc, sc.size()) + '/' + last;
                    open.emplace_back(at, ++opened[at]);
                    sc.push_back(last);
                    substituted.emplace_back();
                    if (discarded == 0 && doubtful == 0)
                    {
                        discarded = discards ? sc.size() : 0;
                        doubtful = doubts && !discards ? sc.size() : 0;
                        discardedFrom = i;
                    }
                }
                else if (c == '}' && !sc.empty())
                {
                    sc.pop_back();
                    open.pop_back();
                    substituted.pop_back();
                    if (discarded > 0 && sc.size() < discarded)
                    {
                        discardedSpans.emplace_back(discardedFrom, i);
                    }
                    discarded = sc.size() < discarded ? 0 : discarded;
                    doubtful = sc.size() < doubtful ? 0 : doubtful;
                }
                discards = false;
                doubts = false;
                last.clear();
                // a one-entry mode reads its keyword past any `;` (entryIO.C:40-54)
                if (c != ';' || dictOneEntrySemicolon())
                {
                    oneEntry.clear();
                }
                atEntry = true;
                ++i;
                continue;
            }
            if (std::isspace((unsigned char)c))
            {
                ++i;
                continue;
            }
            const std::size_t w0 = i;
            if (c == '$' && atEntry)
            {
                // its name, `${name}` or `$name` ending at a space, `;` or brace
                const bool braced = i + 1 < raw.size() && raw[i + 1] == '{';
                std::size_t e = i + (braced ? 2 : 1);
                while (e < raw.size() && (std::isalnum(static_cast<unsigned char>(raw[e])) || raw[e] == '_' || raw[e] == '-'))
                {
                    ++e;
                }
                const bool ends = e >= raw.size() || (braced ? raw[e] == '}'
                                                             : std::isspace(static_cast<unsigned char>(raw[e]))
                                                               || raw[e] == ';' || raw[e] == '{' || raw[e] == '}');
                substituted.back().push_back(ends ? raw.substr(i + (braced ? 2 : 1), e - i - (braced ? 2 : 1))
                                                  : std::string());
            }
            if (c == '$' && i + 1 < raw.size() && raw[i + 1] == '{')
            {
                // to the brace that closes it: `${_${NAME}}` holds one (ISstream.C:265-300)
                int depth = 0;
                for (++i; i < raw.size(); ++i)
                {
                    if (raw[i] == '{')
                    {
                        ++depth;
                    }
                    else if (raw[i] == '}' && --depth == 0)
                    {
                        break;
                    }
                }
                i = std::min(i + 1, raw.size());
                last.clear();
                oneEntry.clear();
                atEntry = false;
                continue;
            }
            do ++i;
            while (i < raw.size() && !std::isspace((unsigned char)raw[i]) && raw[i] != '{' && raw[i] != '}'
                   && raw[i] != ';' && raw[i] != '$');
            last = raw.substr(w0, i - w0);
            // a directive in a discarded block is read with the rest of its line and not run (functionEntry.C:56-62): an
            // #inputMode blanked for the mode read from the text, one with a brace on its line refused
            if (atEntry && last.size() > 1 && last[0] == '#' && discarded > 0 && doubtful == 0 && !dictDiscardedModeRead())
            {
                const std::size_t eol = std::min(raw.find('\n', i), raw.size());
                const bool brace = raw.find_first_of("{}", i) < eol;
                if (brace && !dictUnfollowedUnrefused())
                {
                    std::size_t e = eol;
                    while (e > w0 && std::isspace(static_cast<unsigned char>(raw[e - 1])))
                    {
                        --e;
                    }
                    throw std::runtime_error("brae: " + refuseRepeatsIn + ": `" + raw.substr(w0, e - w0) + "` stands in "
                                             "a block that #inputMode protect or #default discards as a repeat, where "
                                             "OpenFOAM reads a directive and the rest of its line as one entry, the "
                                             "brace with it (functionEntry.C:56-62, entryIO.C:317-336); brae would "
                                             "read the brace. Refused.");
                }
                if (!brace && last == "#inputMode")
                {
                    for (std::size_t k = w0; k < eol; ++k)
                    {
                        raw[k] = ' ';
                    }
                    i = eol;
                    last.clear();
                    continue;
                }
            }
            if (atEntry && last == "#inputMode" && doubtful > 0 && !dictUnfollowedUnrefused())
            {
                std::size_t e = i;
                while (e < raw.size() && raw[e] != ';' && raw[e] != '\n' && raw[e] != '{' && raw[e] != '}')
                {
                    ++e;
                }
                while (e > w0 && std::isspace(static_cast<unsigned char>(raw[e - 1])))
                {
                    --e;
                }
                throw std::runtime_error("brae: " + refuseRepeatsIn + ": `" + raw.substr(w0, e - w0) + "` stands in a "
                                         "block that #inputMode protect or #default may discard as a repeat of an entry "
                                         "a substitution or a pattern #remove decides, where OpenFOAM runs none of its "
                                         "directives (entryIO.C:317-336); brae takes the mode from the text. Refused.");
            }
            if (atEntry && directiveArgCount(last) > 0)
            {
                // the directive's word, or its list `( ... )`: no entry, and the entry after them is one
                while (i < raw.size() && std::isspace((unsigned char)raw[i])) ++i;
                const bool list = i < raw.size() && raw[i] == '(';
                std::size_t end = list ? raw.find(')', i) : i;
                while (!list && end < raw.size() && !std::isspace((unsigned char)raw[end]) && raw[end] != '{'
                       && raw[end] != '}' && raw[end] != ';')
                {
                    ++end;
                }
                end = std::min(end, raw.size());
                std::istringstream words(raw.substr(list ? i + 1 : i, end - (list ? i + 1 : i)));
                for (std::string k; last == "#remove" && words >> k; )
                {
                    removals.push_back(Removal{scopeOf(sc, sc.size()), k, w0, open});
                }
                i = list ? std::min(end + 1, raw.size()) : end;
            }
            if (atEntry && directiveArgCount(last) >= 0 && !dictDirectiveSwallows())
            {
                oneEntry = directiveArgCount(last) == 0 ? last : std::string();
                continue;
            }
            if (atEntry)
            {
                const std::string full = sc.empty() ? last : scopeOf(sc, sc.size()) + '/' + last;
                if (isScopedKey(last))
                {
                    std::vector<std::string> to = last[1] == '/' ? std::vector<std::string>() : sc;
                    std::istringstream parts(last.substr(1, last.size() - 2));
                    for (std::string c; std::getline(parts, c, '/'); )
                    {
                        if (c == ".." && !to.empty())
                        {
                            to.pop_back();
                        }
                        else if (!c.empty() && c != ".")
                        {
                            to.push_back(c);
                        }
                    }
                    scopedWrites.emplace_back(scopeOf(to, to.size()), w0);
                }
                written.emplace(full, std::make_pair(w0, open));
                std::size_t e = i;
                while (e < raw.size() && std::isspace(static_cast<unsigned char>(raw[e])))
                {
                    ++e;
                }
                const std::string mode = oneEntry.empty() ? modeAt(raw, w0) : oneEntry.substr(1);
                // a block under protect that repeats an entry of this dictionary instance, not removed since; doubtful
                // where a substitution or a pattern #remove in it could add or drop one
                bool repeat = false;
                bool doubt = false;
                for (const std::string& name : substituted.back())
                {
                    doubt = doubt || dictRepeatDoubtful() || mayWrite(name, isQuoted(last) ? last.substr(1, last.size() - 2)
                                                                                           : last, sc);
                }
                for (const Write& wr : writes[full])
                {
                    bool removed = false;
                    for (const Removal& r : removals)
                    {
                        const bool here = r.scope == scopeOf(sc, sc.size()) && r.at > wr.at && r.open == open;
                        removed = removed || (here && r.key == last);
                        // a pattern drops the entry where it matches its name (removeEntry.C:74-82)
                        bool matched = false;
                        bool compiled = !dictRepeatDoubtful();
                        try
                        {
                            const std::string key = isQuoted(last) ? last.substr(1, last.size() - 2) : last;
                            matched = compiled && here && isQuoted(r.key)
                                   && foamRegexMatch(key, compileFoamWordRe(r.key.substr(1, r.key.size() - 2)));
                        }
                        catch (...)
                        {
                            compiled = false;
                        }
                        removed = removed || matched;
                        doubt = doubt || (here && isQuoted(r.key) && !compiled);
                    }
                    repeat = repeat || (wr.open == open && !removed);
                }
                writes[full].push_back(Write{w0, open, e >= raw.size() || raw[e] != '{',
                                             mode == "merge" || mode == "overwrite", mode == "overwrite"});
                const bool block = e < raw.size() && raw[e] == '{' && (mode == "protect" || mode == "default");
                discards = block && repeat && !doubt;
                doubts = block && doubt;
                oneEntry.clear();
            }
            atEntry = false;
        }
    }
    // the `#remove` that drops `path`, or a block holding it, after it is written and before `at`: OpenFOAM then has no
    // such entry to substitute (removeEntry.C:54-87)
    static const std::regex carriedMode("(^|[\\s{};])#inputMode\\b");
    static const std::regex carriedDirective("(^|[\\s{};])#(remove|default|merge|overwrite|warn|error)\\b");
    // where the dictionary instance holding `at` starts: after its `{`, or the file's start
    const auto instanceStart = [](const std::string& t, std::size_t at)
    {
        int depth = 0;
        for (std::size_t k = at; k-- > 0; )
        {
            if (t[k] == '}')
            {
                ++depth;
            }
            else if (t[k] == '{' && depth-- == 0)
            {
                return k + 1;
            }
        }
        return std::size_t(0);
    };
    // a text's entries at its own level, in order, each with whether it is a dictionary, less those a #remove there
    // drops; and the first keyword it writes twice in one block, at any depth
    struct Level
    {
        std::vector<std::pair<std::string, bool>> keys;
        std::string repeat;
    };
    const auto level = [&](const std::string& t)
    {
        Level out;
        const std::vector<std::string> tk = tokenize(t);
        std::vector<std::set<std::string>> seen(1);
        bool atKey = true;
        for (std::size_t k = 0; k < tk.size(); ++k)
        {
            const std::string& w = tk[k];
            if (w == "{" || w == "}" || w == ";")
            {
                if (w == "{")
                {
                    seen.emplace_back();
                }
                else if (w == "}" && seen.size() > 1)
                {
                    seen.pop_back();
                }
                atKey = true;
                continue;
            }
            if (!atKey)
            {
                continue;
            }
            const int nargs = directiveArgCount(w);
            if (nargs > 0 && k + 1 < tk.size())
            {
                // its word, or its list `( ... )`, whose last word ends in the `)`
                std::vector<std::string> names;
                const bool list = tk[k + 1][0] == '(';
                for (bool end = false; !end && k + 1 < tk.size(); )
                {
                    std::string n = tk[++k];
                    end = !list || n.back() == ')';
                    if (list && n.front() == '(' && names.empty())
                    {
                        n.erase(0, 1);
                    }
                    if (list && end)
                    {
                        n.pop_back();
                    }
                    if (!n.empty())
                    {
                        names.push_back(n);
                    }
                }
                for (const std::string& n : names)
                {
                    if (w != "#remove" || seen.size() > 1)
                    {
                        continue;
                    }
                    const bool quoted = isQuoted(n);
                    FoamRegex re;
                    try
                    {
                        re = quoted ? compileFoamWordRe(n.substr(1, n.size() - 2)) : FoamRegex();
                    }
                    catch (...)
                    {
                    }
                    auto& ks = out.keys;
                    ks.erase(std::remove_if(ks.begin(), ks.end(), [&](const std::pair<std::string, bool>& e)
                                            {
                                                return quoted ? foamRegexMatch(e.first, re) : e.first == n;
                                            }),
                             ks.end());
                    seen[0].clear();
                    for (const auto& e : ks)
                    {
                        seen[0].insert(e.first);
                    }
                }
                continue;
            }
            if (nargs == 0 || w[0] == '$' || w[0] == '#')
            {
                // a one-entry mode reads the entry after it; a reference left for a later pass names no key here
                atKey = nargs == 0;
                continue;
            }
            atKey = false;
            const std::string key = isQuoted(w) ? w.substr(1, w.size() - 2) : w;
            if (!seen.back().insert(key).second && out.repeat.empty())
            {
                out.repeat = key;
            }
            if (seen.size() == 1)
            {
                out.keys.emplace_back(key, k + 1 < tk.size() && tk[k + 1] == "{");
            }
        }
        return out;
    };
    const auto removedBefore = [&](const std::string& path, std::size_t at)
    {
        for (std::size_t cut = path.find('/'); ; cut = path.find('/', cut + 1))
        {
            const std::string head = path.substr(0, cut);
            const std::size_t slash = head.rfind('/');
            const std::string scope = slash == std::string::npos ? std::string() : head.substr(0, slash);
            const std::string key = slash == std::string::npos ? head : head.substr(slash + 1);
            const auto w = written.find(head);
            for (const Removal& r : removals)
            {
                if (r.scope != scope || r.at >= at
                    || (w != written.end() && (r.at < w->second.first || r.open != w->second.second)))
                {
                    continue;
                }
                bool drops = r.key == key;
                if (!drops && r.key.size() >= 2 && r.key.front() == '"' && r.key.back() == '"')
                {
                    try
                    {
                        drops = foamRegexMatch(key, compileFoamWordRe(r.key.substr(1, r.key.size() - 2)));
                    }
                    catch (...)
                    {
                    }
                }
                if (drops)
                {
                    return r.key;
                }
            }
            if (cut == std::string::npos)
            {
                return std::string();
            }
        }
    };
    // a substituted body's entries at one level, as OpenFOAM read them: its own #remove run (removeEntry.C:54-87), a
    // directive's words and a `$` reference left for a later pass no entry
    struct Added
    {
        std::string key;   // a pattern's quotes kept
        std::string val;   // a value, or a block's content
        bool block;
        std::vector<Added> sub;
    };
    std::function<std::vector<Added>(const std::vector<std::string>&, std::size_t&)> entriesOf;
    entriesOf = [&](const std::vector<std::string>& tk, std::size_t& k)
    {
        std::vector<Added> out;
        while (k < tk.size())
        {
            const std::string w = tk[k];
            if (w == "}")
            {
                ++k;
                break;
            }
            if (w == ";")
            {
                ++k;
                continue;
            }
            if (w == "{")
            {
                ++k;
                entriesOf(tk, k);
                continue;
            }
            const int nargs = directiveArgCount(w);
            if (nargs > 0)
            {
                std::vector<std::string> names;
                const bool list = k + 1 < tk.size() && tk[k + 1][0] == '(';
                for (bool end = false; !end && k + 1 < tk.size(); )
                {
                    std::string n = tk[++k];
                    end = !list || n.back() == ')';
                    if (list && n.front() == '(' && names.empty())
                    {
                        n.erase(0, 1);
                    }
                    if (list && end && !n.empty())
                    {
                        n.pop_back();
                    }
                    if (!n.empty())
                    {
                        names.push_back(n);
                    }
                }
                ++k;
                for (const std::string& n : names)
                {
                    if (w != "#remove")
                    {
                        continue;
                    }
                    const bool quoted = isQuoted(n);
                    FoamRegex re;
                    try
                    {
                        re = quoted ? compileFoamWordRe(n.substr(1, n.size() - 2)) : FoamRegex();
                    }
                    catch (...)
                    {
                    }
                    out.erase(std::remove_if(out.begin(), out.end(), [&](const Added& a)
                                             {
                                                 const std::string key = isQuoted(a.key)
                                                                       ? a.key.substr(1, a.key.size() - 2) : a.key;
                                                 return quoted ? foamRegexMatch(key, re) : key == n;
                                             }),
                              out.end());
                }
                continue;
            }
            if (nargs == 0)
            {
                ++k;
                continue;
            }
            const bool keyed = isIdent(w) || isQuoted(w);
            if (k + 1 < tk.size() && tk[k + 1] == "{")
            {
                std::string val;
                int depth = 0;
                for (std::size_t j = k + 1; j < tk.size(); ++j)
                {
                    depth += tk[j] == "{" ? 1 : tk[j] == "}" ? -1 : 0;
                    if (depth == 0)
                    {
                        break;
                    }
                    if (j > k + 1)
                    {
                        val += (val.empty() ? "" : " ") + tk[j];
                    }
                }
                k += 2;
                std::vector<Added> sub = entriesOf(tk, k);
                if (keyed)
                {
                    out.push_back(Added{w, val, true, std::move(sub)});
                }
                continue;
            }
            // a value to its `;`, braces after a directive word or a size taken whole as the reader above takes them
            std::string val;
            std::string prev;
            for (++k; k < tk.size() && tk[k] != ";" && tk[k] != "}"; ++k)
            {
                if (tk[k] == "{")
                {
                    if (prev.empty() || (prev[0] != '#' && prev.find_first_not_of("0123456789") != std::string::npos))
                    {
                        break;
                    }
                    int d = 1;
                    val += " {";
                    for (++k; k < tk.size() && d > 0; ++k)
                    {
                        d += tk[k] == "{" ? 1 : tk[k] == "}" ? -1 : 0;
                        val += ' ' + tk[k];
                    }
                    --k;
                    prev = "}";
                    continue;
                }
                val += (val.empty() ? "" : " ") + tk[k];
                prev = tk[k];
            }
            if (keyed && val != "$" + w && val != "${" + w + "}")
            {
                out.push_back(Added{w, val, false, {}});
            }
        }
        return out;
    };
    // a keyword substitution's entries are in `scope` from there on (dictionary.C:428-436, 690-697), written at `at` in
    // the instances `open`; a block one opens is an instance the text does not write, a pattern's found from inside only
    const auto recordSubstituted = [&](const std::string& body, std::vector<std::string> scope, Instances open,
                                       std::size_t at, bool merging, std::deque<PatternDef>& added)
    {
        if (!dictSubstitutedAsBefore())
        {
            const std::vector<std::string> tk = tokenize(body);
            std::size_t k = 0;
            std::function<void(const std::vector<Added>&)> put = [&](const std::vector<Added>& es)
            {
                for (const Added& a : es)
                {
                    const std::string sc = scopeOf(scope, scope.size());
                    const std::string full = sc.empty() ? a.key : sc + '/' + a.key;
                    if (isQuoted(a.key))
                    {
                        added.push_back(PatternDef{sc, a.key.substr(1, a.key.size() - 2), a.val, full, a.block});
                    }
                    else
                    {
                        scoped[full] = a.val;
                    }
                    ++definitions[full];
                    if (at != std::string::npos)
                    {
                        written.emplace(full, std::make_pair(at, open));
                        writes[full].push_back(Write{at, open, !a.block, merging});
                        writeContent[{full, at}] = a.val;
                    }
                    if (a.block && !isQuoted(a.key))
                    {
                        blockPaths.insert(full);
                        scope.push_back(a.key);
                        open.emplace_back(full, 0);
                        put(a.sub);
                        scope.pop_back();
                        open.pop_back();
                    }
                }
            };
            put(entriesOf(tk, k));
            return;
        }
        const std::vector<std::string> tk = tokenize(body);
        std::vector<bool> named;   // whether each open `{` opened a block recorded here
        const auto put = [&](const std::string& key, const std::string& val)
        {
            const std::string full = scope.empty() ? key : scopeOf(scope, scope.size()) + '/' + key;
            scoped[full] = val;
            ++definitions[full];
            if (at != std::string::npos)
            {
                written.emplace(full, std::make_pair(at, open));
            }
            return full;
        };
        bool atKey = true;
        for (std::size_t k = 0; k < tk.size(); ++k)
        {
            const std::string& w = tk[k];
            if (w == "{" || w == "}" || w == ";")
            {
                if (w == "{")
                {
                    named.push_back(false);
                }
                else if (w == "}" && !named.empty())
                {
                    if (named.back())
                    {
                        scope.pop_back();
                        open.pop_back();
                    }
                    named.pop_back();
                }
                atKey = true;
                continue;
            }
            if (!atKey)
            {
                continue;
            }
            atKey = false;
            const int nargs = directiveArgCount(w);
            if (nargs >= 0)
            {
                // its word or list is no entry (the carried-directive refusal stands for the rest)
                for (bool list = nargs > 0 && k + 1 < tk.size() && tk[k + 1][0] == '(', end = nargs == 0; !end; )
                {
                    end = ++k + 1 >= tk.size() || !list || tk[k].back() == ')';
                }
                atKey = true;
                continue;
            }
            if (!isIdent(w))
            {
                // a pattern key, a reference left for a later pass: not recorded, its block still tracked
                if (k + 1 < tk.size() && tk[k + 1] == "{")
                {
                    named.push_back(false);
                    ++k;
                    atKey = true;
                }
                continue;
            }
            std::string val;
            if (k + 1 < tk.size() && tk[k + 1] == "{")
            {
                int depth = 0;
                for (std::size_t j = k + 1; j < tk.size(); ++j)
                {
                    depth += tk[j] == "{" ? 1 : tk[j] == "}" ? -1 : 0;
                    if (depth == 0)
                    {
                        break;
                    }
                    if (j > k + 1)
                    {
                        val += (val.empty() ? "" : " ") + tk[j];
                    }
                }
                const std::string full = put(w, val);
                blockPaths.insert(full);
                scope.push_back(w);
                open.emplace_back(full, 0);
                named.push_back(true);
                ++k;
                atKey = true;
                continue;
            }
            for (std::size_t j = k + 1; j < tk.size() && tk[j] != ";" && tk[j] != "}" && tk[j] != "{"; ++j)
            {
                val += (val.empty() ? "" : " ") + tk[j];
            }
            if (val != "$" + w && val != "${" + w + "}")
            {
                put(w, val);
            }
        }
    };
    // 4. substitute $name / ${name} in the (comment-stripped) text, preserving newlines; a few passes for nesting
    std::string text = raw;
    // its tokens, scanned once a pass and shared by every lookup
    std::shared_ptr<dictEntries::TextScan> textScan;
    const auto scanned = [&]() -> const dictEntries::TextScan&
    {
        textScan = textScan ? textScan : dictEntries::scanText(text);
        return *textScan;
    };
    // fvSchemes and fvSolution: an entry's value is recorded as read, its references resolved where it is written
    // (primitiveEntry.C:127-139, entryIO.C:265-274), patterns in the order OpenFOAM adds them (dictionary.C:690-697)
    const bool fv = !refuseRepeatsIn.empty();
    // `plainAt` names a dictionary of the plain reader in a refusal
    const std::string plainAt = [&]()
    {
        const std::size_t e = plainName.find_last_of('/');
        const std::size_t b = e == std::string::npos || e == 0 ? std::string::npos : plainName.find_last_of('/', e - 1);
        return b == std::string::npos ? plainName : plainName.substr(b + 1);
    }();
    const std::string scopedFile = controlDict ? std::string("controlDict") : plainAt;
    // a conditional OpenFOAM runs as it reads the file, keeping one branch's entries (ifEntry.C:75-127, ifeqEntry.C:
    // 280-420)
    for (std::size_t h = plain ? raw.find('#') : std::string::npos; h != std::string::npos; h = raw.find('#', h + 1))
    {
        std::size_t e = h + 1;
        while (e < raw.size() && std::isalpha(static_cast<unsigned char>(raw[e])))
        {
            ++e;
        }
        const std::string w = raw.substr(h, e - h);
        if ((w == "#if" || w == "#ifeq" || w == "#else" || w == "#elif" || w == "#endif")
            && (h == 0 || std::isspace(static_cast<unsigned char>(raw[h - 1])) || raw[h - 1] == ';' || raw[h - 1] == '{'
                || raw[h - 1] == '}')
            && (e >= raw.size() || !std::isalnum(static_cast<unsigned char>(raw[e]))))
        {
            throw std::runtime_error("brae: " + scopedFile + ": `" + w + "` is a conditional OpenFOAM runs while it "
                                     "reads the file, keeping one branch's entries (ifeqEntry.C:280-420, ifEntry.C:75-"
                                     "127); brae's reading of this dictionary keeps neither. Refused.");
        }
    }
    // an #eval's `$` names expanded in the dictionary it is read in, as it is read (evalEntry.C:105, primitiveEntryIO.C:
    // 44-56); a block `$name {` names recorded where it is written (entryIO.C:239-254)
    const bool evalHere = fv && !dictEvalDeferred() && !dictVerbatimSplit();
    const bool namedBlocks = fv && !dictNamedBlockUnrecorded();
    // the blocks protect or #default discards, where they are in `text`: copied with their `$` as written
    std::vector<std::pair<std::size_t, std::size_t>> spans = fv && !dictDiscardedSubstituted()
                                                            ? discardedSpans
                                                            : std::vector<std::pair<std::size_t, std::size_t>>();
    // whether `at` stands inside a quoted string on its line (an `#eval "..."` expression)
    const auto insideQuote = [](const std::string& t, std::size_t at)
    {
        const std::size_t nl = at == 0 ? std::string::npos : t.rfind('\n', at - 1);
        bool in = false;
        for (std::size_t k = nl == std::string::npos ? 0 : nl + 1; k < at; ++k)
        {
            if (t[k] == '"' && (k == 0 || t[k - 1] != '\\'))
            {
                in = !in;
            }
        }
        return in;
    };
    // whether the quoted string `at` stands in is an #eval's or a #calc's: its opening quote after the directive's word
    const auto directiveString = [](const std::string& t, std::size_t at)
    {
        const std::size_t nl = at == 0 ? std::string::npos : t.rfind('\n', at - 1);
        std::size_t open = std::string::npos;
        for (std::size_t k = nl == std::string::npos ? 0 : nl + 1; k < at; ++k)
        {
            if (t[k] == '"' && (k == 0 || t[k - 1] != '\\'))
            {
                open = open == std::string::npos ? k : std::string::npos;
            }
        }
        std::size_t w = open;
        while (w != std::string::npos && w > 0 && (t[w - 1] == ' ' || t[w - 1] == '\t'))
        {
            --w;
        }
        return w != std::string::npos && w >= 5
               && (t.compare(w - 5, 5, "#eval") == 0 || t.compare(w - 5, 5, "#calc") == 0);
    };
    const auto oneLine = [](const std::string& t)
    {
        std::string o;
        for (const char c : t)
        {
            if (!std::isspace(static_cast<unsigned char>(c)))
            {
                o += c;
            }
            else if (!o.empty() && o.back() != ' ')
            {
                o += ' ';
            }
        }
        while (!o.empty() && o.back() == ' ')
        {
            o.pop_back();
        }
        return o;
    };
    // The last pass is the one that finds nothing left to expand, and only that pass may DROP: a
    // reference unresolved on an earlier pass can still be produced by a later one.
    bool dropUnresolved = false;
    for (int pass = 0; pass < 6; ++pass)
    {
        // five expanding passes, as before; the sixth exists only to drop
        if (pass == 5 && !dropUnresolved) break;
        std::string out;
        out.reserve(text.size());
        bool changed = false;
        // The USE site's scope, tracked the same way the definitions were: the identifier before each
        // '{' names the block it opens. `$name` then resolves in the current dictionary first and walks
        // up its ancestors, which is dictionary::lookupScopedEntryPtr's order, before falling back to
        // the flat map (a name defined somewhere else entirely -- an #include'd fragment, say).
        std::vector<std::string> useScope;
        std::string lastWord;
        // whether the next token opens an ENTRY -- a `$name` there is a keyword substitution, which
        // OpenFOAM resolves through pattern keys too; anywhere else it is a value, which it does not
        bool atEntry = true;
        // The pattern keys whose entries are COMPLETE at this point of the scan, as (scope, pattern).
        // OpenFOAM substitutes a keyword while it reads (entryIO.C:274), so the search sees only the
        // entries already added -- a block is added when its closing brace is read, never from inside
        // itself. Without this rule a trailing catch-all captured every reference above it:
        // blockMesh/pipe's `boundaryField { ... ".*" { ${__surfaceSlipDisplacement}; } }` turned the
        // three edge patches' `${__edgeSlipDisplacement};` into the surface condition.
        std::set<std::pair<std::string, std::string>> seenPatterns;
        // ...and what a pattern block HOLDS once it is complete is its EXPANDED content: OpenFOAM
        // resolved the references inside it as it read them, where the pattern could not yet see
        // itself. Substituting the raw text re-searched them at the USE site, below the pattern:
        //     boundaryField { ".*" { ${__surf}; }  late { ${__edge}; } }
        // gave `late` the text `${__surf};`, which the ".*" captured again, and again -- five passes on,
        // `late { ${__surf} ; ; ; ; ;; }` against foamDictionary -expand's `type surfaceSlip;`.
        // blockOpen holds where in `out` each open block's content starts.
        std::vector<std::size_t> blockOpen;
        // where in `text` the keyword of each open block, of the word last read and of the entry being read is
        std::vector<std::size_t> blockKeyAt;
        std::size_t lastWordAt = 0;
        std::size_t entryKeyAt = 0;
        // the open blocks, as `written` counts them
        Instances openBlocks;
        std::map<std::string, int> opened;
        std::map<std::pair<std::string, std::string>, std::size_t> patternSeenCount;
        // a quoted key that opened a leaf entry, until that entry's ';'
        std::string pendingPattern;
        // the words a directive read at an entry still takes (in a list `( ... )` until its `)`), and the one-entry
        // mode (#default, #merge, #overwrite, #warn, #error) the entry after it is read under (inputMode.C:139-187)
        int directiveWords = 0;
        bool directiveList = false;
        std::string oneEntry;
        // where in `out` that one-entry mode's word stands, and its length
        std::size_t oneEntryAt = 0;
        std::size_t oneEntryLen = 0;
        // fvSchemes and fvSolution: the patterns as they are added; the entry being read, its value from entryAt
        std::deque<PatternDef> added;
        std::string entryKey;
        std::size_t entryAt = 0;
        // the discarded block being copied, the next one, and where in `out` it starts
        bool inSpan = false;
        std::size_t si = 0;
        std::size_t spanOut = 0;
        std::vector<std::pair<std::size_t, std::size_t>> nextSpans;
        // inside an `#eval{ }` or `#{ #}` of a value
        const auto inEval = [&]()
        {
            return evalHere && std::any_of(useScope.begin(), useScope.end(),
                                           [](const std::string& w) { return w == "#eval" || w == "#"; });
        };
        const auto completeEntry = [&]()
        {
            if (fv && !entryKey.empty() && !inSpan)
            {
                const std::string sc = scopeOf(useScope, useScope.size());
                const std::string full = sc.empty() ? entryKey : sc + '/' + entryKey;
                const std::string value = oneLine(out.substr(entryAt));
                if (isQuoted(entryKey))
                {
                    added.push_back(PatternDef{sc, entryKey.substr(1, entryKey.size() - 2), value, full, false});
                }
                else if (pass == 0 && !dictBodyRaw() && scoped.count(full))
                {
                    scoped[full] = value;
                    writeContent[{full, entryKeyAt}] = value;
                }
            }
            if (!fv && pass == 0 && !entryKey.empty() && !inSpan)
            {
                const std::string sc = scopeOf(useScope, useScope.size());
                readAs[sc.empty() ? entryKey : sc + '/' + entryKey] = oneLine(out.substr(entryAt));
            }
            entryKey.clear();
        };
        for (std::size_t i = 0; i < text.size(); )
        {
            if (text[i] == '{' || text[i] == '}' || text[i] == ';')
            {
                directiveWords = 0;
                directiveList = false;
                if (text[i] != ';' || dictOneEntrySemicolon())
                {
                    oneEntry.clear();
                }
            }
            if (text[i] == '{')
            {
                while (!inSpan && si < spans.size() && spans[si].first < i)
                {
                    ++si;
                }
                if (!inSpan && si < spans.size() && spans[si].first == i)
                {
                    inSpan = true;
                    spanOut = out.size();
                }
                // an #eval's braces are its value's, the entry read on to its `;`
                const bool evalBody = evalHere && (lastWord == "#eval" || lastWord == "#");
                // ...and in the other files its body holds no entry either: its first `$name` is a value, expanded in
                // the dictionary as read so far (evalEntry.C:105, primitiveEntry.C:127-167)
                const bool directiveBody = evalBody || (scopedValues && (lastWord == "#eval" || lastWord == "#")
                                                        && !dictEvalFirstKeyword());
                const std::string opening = useScope.empty() ? lastWord : scopeOf(useScope, useScope.size()) + '/' + lastWord;
                openBlocks.emplace_back(opening, ++opened[opening]);
                useScope.push_back(lastWord);
                lastWord.clear();
                if (!evalBody)
                {
                    pendingPattern.clear();
                    entryKey.clear();
                }
                atEntry = !directiveBody;
                out += text[i++];
                blockOpen.push_back(out.size());
                blockKeyAt.push_back(lastWordAt);
                continue;
            }
            if (text[i] == '}')
            {
                const bool spanEnd = inSpan && i >= spans[si].second;
                const bool evalClose = evalHere && !useScope.empty() && (useScope.back() == "#eval" || useScope.back() == "#");
                // ...and in the other files a directive's `}` ends no entry: the value it stands in reads on
                // (primitiveEntryIO.C:128-196)
                const bool directiveClose = scopedValues && !useScope.empty() && dictDirectiveScope(useScope.back());
                if (!evalClose)
                {
                    completeEntry();
                }
                if (!useScope.empty())
                {
                    const std::string closed = useScope.back();
                    useScope.pop_back();
                    if (!openBlocks.empty())
                    {
                        openBlocks.pop_back();
                    }
                    const std::size_t open = blockOpen.empty() ? out.size() : blockOpen.back();
                    const std::size_t keyAt = blockKeyAt.empty() ? std::string::npos : blockKeyAt.back();
                    if (!blockOpen.empty())
                    {
                        blockOpen.pop_back();
                        blockKeyAt.pop_back();
                    }
                    // a block is added when its `}` is read, holding what was read in it
                    const std::string sc = scopeOf(useScope, useScope.size());
                    const std::string full = sc.empty() ? closed : sc + '/' + closed;
                    if (inSpan)
                    {
                        // a discarded block, and what is in it, OpenFOAM does not add
                    }
                    else if (fv && isQuoted(closed))
                    {
                        added.push_back(PatternDef{sc, closed.substr(1, closed.size() - 2), oneLine(out.substr(open)),
                                                   full, true});
                    }
                    else if (fv && pass == 0 && !dictBodyRaw() && isIdent(closed) && scoped.count(full))
                    {
                        scoped[full] = oneLine(out.substr(open));
                        writeContent[{full, keyAt}] = scoped[full];
                    }
                    else if (plain && pass == 0 && isIdent(closed))
                    {
                        blockAs[full] = oneLine(out.substr(open));
                    }
                    if (isQuoted(closed))
                    {
                        const std::pair<std::string, std::string> key
                        {
                            scopeOf(useScope, useScope.size()),
                            closed.substr(1, closed.size() - 2)
                        };
                        seenPatterns.insert(key);
                        // the n-th block under this key in the text is the n-th definition recorded
                        // under it; a block a substitution brought in has none and is left alone
                        const std::size_t nth = patternSeenCount[key]++;
                        std::size_t k = 0;
                        for (PatternDef& def : patternDefs)
                        {
                            if (def.scope != key.first || def.pattern != key.second)
                            {
                                continue;
                            }
                            if (k++ == nth)
                            {
                                std::string body = out.substr(open);
                                for (char& c : body)
                                {
                                    if (c == '\n')
                                    {
                                        c = ' ';
                                    }
                                }
                                def.value = body;
                                break;
                            }
                        }
                    }
                }
                lastWord.clear();
                if (!evalClose)
                {
                    pendingPattern.clear();
                }
                atEntry = !evalClose && !directiveClose;
                out += text[i++];
                if (spanEnd)
                {
                    nextSpans.emplace_back(spanOut, out.size() - 1);
                    inSpan = false;
                    ++si;
                }
                continue;
            }
            if (text[i] == ';' && inEval())
            {
                out += text[i++];
                continue;
            }
            if (text[i] == ';')
            {
                completeEntry();
                if (!pendingPattern.empty())
                {
                    seenPatterns.emplace
                    (
                        scopeOf(useScope, useScope.size()),
                        pendingPattern.substr(1, pendingPattern.size() - 2)
                    );
                }
                lastWord.clear();
                pendingPattern.clear();
                atEntry = true;
                out += text[i++];
                continue;
            }
            if (std::isspace((unsigned char)text[i]))
            {
                // a run of whitespace ends the current word only if something follows on this line;
                // `lastWord` is simply the most recent word token, which is what precedes a '{'
                out += text[i++];
                continue;
            }
            if (text[i] != '$')
            {
                const std::size_t w0 = i;
                // '$' TERMINATES A WORD. Without it a reference glued to preceding text is swallowed
                // whole and never reaches the expansion branch below: `#eval{ 2*$R }` scanned `2*$R` as
                // one word, so `$R` was never substituted and the evaluator died on the literal '$'.
                // A reference with a space in front (`* ${/endTime}`) expanded fine, which is why only
                // the glued spelling failed. OF's lexer ends the token at '$' because it starts one.
                while (i < text.size() && !std::isspace((unsigned char)text[i])
                       && text[i] != '{' && text[i] != '}' && text[i] != ';'
                       && text[i] != '$') { out += text[i]; ++i; }
                lastWord = text.substr(w0, i - w0);
                lastWordAt = w0;
                if (directiveWords > 0)
                {
                    // the directive's word, or a word of its list
                    directiveList = directiveList ? lastWord.find(')') == std::string::npos
                                                  : lastWord[0] == '(' && lastWord.find(')') == std::string::npos;
                    directiveWords = directiveList ? directiveWords : 0;
                    atEntry = directiveWords == 0;
                    continue;
                }
                const int nargs = atEntry ? argCount(lastWord) : -1;
                oneEntry = nargs == 0 ? (lastWord == "#default" ? std::string("protect") : lastWord.substr(1)) : "";
                oneEntryAt = out.size() - lastWord.size();
                oneEntryLen = lastWord.size();
                if (nargs >= 0)
                {
                    directiveWords = nargs;
                    atEntry = nargs == 0;
                    continue;
                }
                if (atEntry && isQuoted(lastWord))
                {
                    pendingPattern = lastWord;
                }
                if (atEntry)
                {
                    entryKey = lastWord;
                    entryAt = out.size();
                    entryKeyAt = w0;
                }
                atEntry = false;
                continue;
            }
            // A `$` INSIDE A QUOTED STRING is the string's own text: OpenFOAM's tokenizer reads the string whole, a string
            // token (ISstream.C:597-613, :909-990), and a primitive entry expands its variable tokens only, never a string
            // (primitiveEntryIO.C:79-93): `x 1; y "$x";` holds y "$x". Only a directive's string is expanded, by the
            // directive: an #eval's (evalEntry.C:105) and a #calc's (calcEntry.C:83-90, dynamicCodeContext.C:34-41).
            // CONTROL BRAE_CONTROL_DICT_QUOTED_EXPANDED=1: expanded, as before
            if (insideQuote(text, i) && !directiveString(text, i)
                && !dictControl("BRAE_CONTROL_DICT_QUOTED_EXPANDED", "a `$` inside a quoted string is expanded"))
            {
                out += text[i++];
                continue;
            }
            if (inSpan)
            {
                // the reference as written, `${...}` to the brace that closes it (ISstream.C:265-300)
                std::size_t e = i + 1;
                if (e < text.size() && text[e] == '{')
                {
                    for (int depth = 0; e < text.size(); ++e)
                    {
                        depth += text[e] == '{' ? 1 : text[e] == '}' ? -1 : 0;
                        if (depth == 0)
                        {
                            ++e;
                            break;
                        }
                    }
                }
                else
                {
                    while (e < text.size() && (std::isalnum(static_cast<unsigned char>(text[e])) || text[e] == '_'
                                               || text[e] == '-' || text[e] == '.' || text[e] == '/' || text[e] == ':'))
                    {
                        ++e;
                    }
                }
                e = std::min(e, text.size());
                // a discarded keyword is a string key, a regex there, and `${` does not compile (entryIO.C:63-67)
                if (atEntry && i + 1 < text.size() && text[i + 1] == '{' && !dictUnfollowedUnrefused())
                {
                    throw std::runtime_error("brae: " + refuseRepeatsIn + ": `" + oneLine(text.substr(i, e - i))
                                             + "` as a keyword in a block #inputMode protect or #default discards is a "
                                             "regular expression to OpenFOAM, which fails to compile it (entryIO.C:63-67, "
                                             "regExpCxx.C:166-172). Refused.");
                }
                out += text.substr(i, e - i);
                i = e;
                lastWord.clear();
                atEntry = false;
                continue;
            }
            // `${{ expr }}` an expression OpenFOAM evaluates where it reads the entry (primitiveEntryIO.C:58-76, evalEntry.C:
            // 88-105)
            if (fv && i + 2 < text.size() && text[i + 1] == '{' && text[i + 2] == '{' && !insideQuote(text, i)
                && !dictUnfollowedUnrefused())
            {
                const std::size_t e = text.find("}}", i + 3);
                throw std::runtime_error("brae: " + refuseRepeatsIn + ": `" + oneLine(text.substr(i, e == std::string::npos
                                                                                         ? std::string::npos : e + 2 - i))
                                         + "` is an inline expression, which OpenFOAM evaluates where it reads the "
                                         "entry (primitiveEntryIO.C:58-76, evalEntry.C:88-105); brae does not evaluate "
                                         "it here. Refused.");
            }
            // ...and in the other files but controlDict, which reads it as the #eval it is (controlInlineExpressions)
            if (plain && i + 2 < text.size() && text[i + 1] == '{' && text[i + 2] == '{' && !insideQuote(text, i))
            {
                const std::size_t e = text.find("}}", i + 3);
                throw std::runtime_error("brae: " + scopedFile + ": `" + oneLine(text.substr(i, e == std::string::npos
                                                                                     ? std::string::npos : e + 2 - i))
                                         + "` is an inline expression, which OpenFOAM evaluates where it reads the "
                                         "entry (primitiveEntryIO.C:58-76, evalEntry.C:88-105), a form brae has not "
                                         "ported for this dictionary. Refused.");
            }
            // the one-entry mode this reference is read under, if one stands before it, and where its word is
            const std::string siteMode = oneEntry;
            const std::size_t siteAt = oneEntryAt;
            const std::size_t siteLen = oneEntryLen;
            oneEntry.clear();
            directiveWords = 0;
            directiveList = false;
            {
                std::size_t j = i + 1;
                bool brace = false;
                if (j < text.size() && text[j] == '{') { brace = true; ++j; }
                // OF's SCOPED reference: `${/name}` is "name at the FILE's root scope", and a case does
                // reach for it -- LES/planeChannel writes
                //     timeStart  #eval #{ 1.0/3.0 * ${/endTime} #};
                // in a functionObject, referring up to controlDict's own endTime. brae's variable map is
                // flat (every entry, whatever its depth, under its own name), so a root-scoped lookup is
                // the top level's entry (`rooted` below). Leading `:` is OF's older spelling of the same thing.
                // In fvSchemes and fvSolution a path `a/b` and a dotted or `..` name are refused by name below.
                // a leading `^` names the top level as `:` does (dictionarySearch.C:315-350)
                if (j < text.size() && text[j] == '^' && !dictCaretUnread()) ++j;
                while (j < text.size() && (text[j] == '/' || text[j] == ':')) ++j;
                const std::size_t s = j;
                const std::string prefix = text.substr(i + (brace ? 2 : 1), s - i - (brace ? 2 : 1));
                // WHICH CHARACTERS BELONG TO THE NAME. OF's word::valid (wordI.H:59) rejects only
                // whitespace and " ' / ; { }, so a macro name may contain '-' and '.' -- and real cases
                // use both: gasMixing/injectorPipe selects its relaxation with
                //     relaxationFactors-SIMPLE { fields { p 0.3; rho 0.05; } equations { U 0.7; ... } }
                //     relaxationFactors { $relaxationFactors-SIMPLE }
                // Stopping the name at '-' read that as $relaxationFactors (the dictionary being defined)
                // followed by the literal text "-SIMPLE", so the expansion silently produced nothing and
                // every factor fell back to 1.0 -- an UNRELAXED SIMPLE against OF's p 0.3 / rho 0.05 /
                // U 0.7 / e 0.5. The banner printed the fallbacks, so the case looked configured.
                //
                // DELIBERATELY NARROWER THAN word::valid. OF reads a token with a real lexer, where '('
                // and ')' terminate a word before word::valid is ever consulted; this is a text
                // substitution with no such lexer, so accepting every word::valid character would let a
                // name swallow trailing punctuation. alnum/_/-/. covers the names OF cases actually use
                // and cannot run past a delimiter.
                while (j < text.size()
                       && (std::isalnum((unsigned char)text[j]) || text[j] == '_'
                           || text[j] == '-' || text[j] == '.')) ++j;
                const std::string name = text.substr(s, j - s);
                // the levels of the entry's own dictionaries: an `#eval{ }` or `#{ #}` the scan opened holds no entry
                std::size_t own = 0;
                while (own < useScope.size() && !dictDirectiveScope(useScope[own]))
                {
                    ++own;
                }
                const bool inBody = own < useScope.size() || insideQuote(text, i);
                // `$..name` in an #eval's expression: OpenFOAM expands the body as a string in the #eval's dictionary, a
                // name over alphanumerics . : _ looked up as primitiveEntry looks one up, a dictionary up for each `.`
                // after the first and its own entry there only (evalEntry.C:105, stringOps.C:280-288, :377-420,
                // dictionarySearch.C:84-122). CONTROL BRAE_CONTROL_DICT_EVAL_CLIMB_UNREAD=1: left as written, as before
                if (inBody && !fv && scopedValues && pass == 0 && prefix.empty() && s < text.size()
                    && text[s] == '.' && !dictClimbUnread()
                    && !dictControl("BRAE_CONTROL_DICT_EVAL_CLIMB_UNREAD", "an #eval body's `$..name` is left as written"))
                {
                    std::size_t e = s;
                    while (e < text.size() && (std::isalnum((unsigned char)text[e]) || text[e] == '.' || text[e] == ':'
                                               || text[e] == '_'))
                    {
                        ++e;
                    }
                    const std::string nm = text.substr(s, e - s);
                    const std::size_t dots = nm.find_first_not_of('.');
                    // `${..name}` braced the same, to its `}` (stringOps.C:458-605)
                    const bool closed = !brace || (e < text.size() && text[e] == '}');
                    if (dots != std::string::npos && nm.find_first_of(".:", dots) == std::string::npos && closed)
                    {
                        e += brace ? 1 : 0;
                        const std::string form = text.substr(i, e - i);
                        const auto refuse = [&](const std::string& why)
                        {
                            return std::runtime_error("brae: " + scopedFile + ": `" + form + "` in an #eval's expression "
                                                      + why + ". OpenFOAM expands it to that entry's words, as read "
                                                      "there (evalEntry.C:105, stringOps.C:377-420). Refused.");
                        };
                        std::vector<std::string> at(useScope.begin(), useScope.begin() + own);
                        for (std::size_t k = 1; k < dots; ++k)
                        {
                            if (at.empty())
                            {
                                throw refuse("climbs above the top level, where OpenFOAM stops, \"No parent of current "
                                             "dictionary\" (dictionarySearch.C:97-110)");
                            }
                            at.pop_back();
                        }
                        // a `$name;` keyword in that dictionary before it may add or replace the entry
                        // (entryIO.C:215-274), which brae's record of writes does not see
                        // CONTROL BRAE_CONTROL_DICT_CLIMB_SPLICE_UNSEEN=1: the keyword not looked at, as before
                        const auto lv = dictEntries::inForce(scanned(), i, nm.substr(dots), false);
                        if (!dictClimbSpliceUnseen()
                            && (dots - 1 >= lv.levels.size() || !lv.levels[dots - 1].keywords.empty()))
                        {
                            throw refuse("names an entry of a dictionary holding a `$name;` keyword before it, which "
                                         "may add or replace the entry (entryIO.C:215-274)");
                        }
                        at.push_back(nm.substr(dots));
                        const std::string full = scopeOf(at, at.size());
                        if (writesAt.empty())
                        {
                            writesAt = dictEntries::firstWrites(scanned());
                        }
                        const auto w = writesAt.find(full);
                        const auto as = readAs.find(full);
                        if (w == writesAt.end() || w->second.second >= i)
                        {
                            throw refuse("names " + full + ", which the file has not written before it");
                        }
                        if (blockPaths.count(full) || definitions[full] != 1 || as == readAs.end()
                            || as->second.find_first_of("$#{}") != std::string::npos)
                        {
                            throw refuse("names " + full + ", which brae does not hold as one value written once "
                                         "before it");
                        }
                        out += oneLine(as->second);
                        i = e;
                        lastWord.clear();
                        atEntry = false;
                        changed = true;
                        continue;
                    }
                }
                // `${name:-word}` and `${name:+word}`: the entry OpenFOAM finds for name where the value stands, in that
                // dictionary or one above as read so far, else the environment's (primitiveEntry.C:36-70, :87-123,
                // :136-210). `:-` takes the word where neither holds it or what holds it is empty, `:+` takes it where
                // it is held and not empty, and stops where neither holds it (:152-169). CONTROL
                // BRAE_CONTROL_DICT_ALTERNATIVE_UNREAD=1: left as written, as before
                if (brace && j + 1 < text.size() && text[j] == ':' && (text[j + 1] == '-' || text[j + 1] == '+')
                    && !dictControl("BRAE_CONTROL_DICT_ALTERNATIVE_UNREAD", "`${name:-word}` and `${name:+word}` are "
                                    "left as written"))
                {
                    const char alt = text[j + 1];
                    const std::size_t close = text.find('}', j + 2);
                    const std::string form = text.substr(i, close == std::string::npos ? std::string::npos : close + 1 - i);
                    const std::string altWord = close == std::string::npos ? std::string()
                                                                           : text.substr(j + 2, close - j - 2);
                    const std::string where = fv ? refuseRepeatsIn : scopedFile;
                    std::string why;
                    // the word read as tokens (ITstream::parse, primitiveEntry.C:171-175, :190-206): words apart, `1 2`
                    // its two numbers, as brae's tokenizer reads them where the word is written
                    // CONTROL BRAE_CONTROL_DICT_ALTERNATIVE_WORDS_REFUSED=1: a word holding white space refused, as before
                    const char* unread = dictControl("BRAE_CONTROL_DICT_ALTERNATIVE_WORDS_REFUSED", "`${name:-word}` and "
                                                     "`${name:+word}` holding words apart are refused")
                                         ? "${\"'#;\\ \t\r\n" : "${\"'#;\\";
                    // `${..name:-word}`: a dictionary up for each `.` after the first, its own entry there only, as
                    // `$..name` reads it (primitiveEntry.C:127-139, dictionarySearch.C:84-122)
                    // CONTROL BRAE_CONTROL_DICT_ALTERNATIVE_CLIMB_REFUSED=1: refused as a path, as before
                    const std::size_t dots = name.find_first_not_of('.');
                    const bool climb = !fv && prefix.empty() && dots != std::string::npos && dots > 0
                                       && name.find('.', dots) == std::string::npos && !dictClimbUnread()
                                       && !dictControl("BRAE_CONTROL_DICT_ALTERNATIVE_CLIMB_REFUSED", "`${..name:-word}` "
                                                       "is refused as a path");
                    if (close == std::string::npos || altWord.find_first_of(unread) != std::string::npos)
                    {
                        why = "holds a word brae does not read as written: OpenFOAM expands it first and reads it as "
                              "tokens (primitiveEntry.C:93-100, :171-175)";
                    }
                    else if (!climb && (!prefix.empty() || name.empty() || name.find('.') != std::string::npos))
                    {
                        why = "names an entry by its path";
                    }
                    else if (atEntry)
                    {
                        why = "is a keyword, which OpenFOAM expands as one (entryIO.C:215-274)";
                    }
                    else if (inBody)
                    {
                        why = "stands in an expression, which OpenFOAM expands as a string (evalEntry.C:105)";
                    }
                    else if (pass > 0)
                    {
                        why = "is another entry's text copied here, where OpenFOAM expanded it as that entry was read";
                    }
                    else if (std::regex_search(raw, directiveRe))
                    {
                        why = "stands in a file holding a directive that changes which entries it holds (an #inputMode, "
                              "#default, #merge, #overwrite, #warn, #error or #remove)";
                    }
                    dictEntries::InForce f;
                    if (why.empty() && climb)
                    {
                        // the entry's dictionary, then up one for each further `.`: above the top level OpenFOAM stops,
                        // "No parent of current dictionary" (dictionarySearch.C:97-110)
                        std::vector<std::string> at(useScope.begin(), useScope.begin() + own);
                        for (std::size_t k = 1; k < dots && why.empty(); ++k)
                        {
                            if (at.empty())
                            {
                                why = "climbs above the top level, where OpenFOAM stops, \"No parent of current "
                                      "dictionary\" (dictionarySearch.C:97-110)";
                            }
                            else
                            {
                                at.pop_back();
                            }
                        }
                        // a `$name;` keyword in that dictionary before it may add or replace the entry
                        // (entryIO.C:215-274), which brae's record of writes does not see
                        // CONTROL BRAE_CONTROL_DICT_CLIMB_SPLICE_UNSEEN=1: the keyword not looked at, as before
                        if (why.empty() && !dictClimbSpliceUnseen())
                        {
                            const auto lv = dictEntries::inForce(scanned(), i, name.substr(dots), false);
                            if (dots - 1 >= lv.levels.size() || !lv.levels[dots - 1].keywords.empty())
                            {
                                why = "climbs to a dictionary holding a `$name;` keyword before it, which may add or "
                                      "replace the entry (entryIO.C:215-274)";
                            }
                        }
                        if (why.empty())
                        {
                            at.push_back(name.substr(dots));
                            const std::string full = scopeOf(at, at.size());
                            if (writesAt.empty())
                            {
                                writesAt = dictEntries::firstWrites(scanned());
                            }
                            const auto w = writesAt.find(full);
                            f.path = full;
                            f.found = w != writesAt.end() && w->second.second < i;
                            f.block = f.found && blockPaths.count(full) > 0;
                            const auto as = readAs.find(full);
                            if (f.block)
                            {
                                why = "names the dictionary " + full;
                            }
                            else if (f.found && (definitions[full] != 1 || as == readAs.end()))
                            {
                                why = "names " + full + ", which brae does not hold as one value written once before it";
                            }
                            else if (f.found)
                            {
                                f.value = oneLine(as->second);
                            }
                        }
                    }
                    else if (why.empty())
                    {
                        f = dictEntries::inForce(scanned(), i, name, false);
                        if (f.splices)
                        {
                            why = "names " + name + ", which a `$name;` keyword before it may add (dictionary.C:415-444)";
                        }
                        else if (f.found && f.block)
                        {
                            why = "names the dictionary " + f.path;
                        }
                    }
                    const char* env = f.found || !why.empty() ? nullptr : std::getenv(name.c_str());
                    const std::string envValue = env ? env : "";
                    const bool held = f.found ? !f.value.empty() : !envValue.empty();
                    const bool takesWord = held ? alt == '+' : alt == '-';
                    if (why.empty() && !takesWord && f.found && f.value.find_first_of("$#{}") != std::string::npos)
                    {
                        why = "names " + f.path + ", whose entry holds a `$` name or a directive brae did not read there";
                    }
                    // the environment's string OpenFOAM reads as tokens (ITstream::parse, primitiveEntry.C:171-175): a
                    // `/` or a quote splits it where brae's text reads one word
                    if (why.empty() && !takesWord && !f.found
                        && envValue.find_first_of("/\"';{}$#\\ \t\r\n") != std::string::npos)
                    {
                        why = "takes the environment's " + name + ", whose value OpenFOAM reads as tokens brae does not "
                              "split alike";
                    }
                    if (!why.empty())
                    {
                        throw std::runtime_error("brae: " + where + ": `" + form + "` " + why + ". OpenFOAM takes the entry "
                                                 "it has read there, else the environment's, or the word after `:"
                                                 + std::string(1, alt) + "` (primitiveEntry.C:87-210). Refused.");
                    }
                    if (!takesWord && !f.found && envValue.empty())
                    {
                        throw std::runtime_error("brae: " + where + ": `" + form + "` names " + name + ", which no "
                                                 "dictionary open there holds, nor the environment: OpenFOAM stops, "
                                                 "\"Illegal dictionary entry or environment variable name " + name
                                                 + "\" (primitiveEntry.C:152-169). Refused.");
                    }
                    signApart(out);
                    out += takesWord ? altWord : f.found ? f.value : envValue;
                    i = close + 1;
                    lastWord.clear();
                    atEntry = false;
                    changed = true;
                    continue;
                }
                // CONTROL BRAE_CONTROL_DICT_KEYWORD_UNPLACED=1 (controlDict): a `$` keyword read stops the checks of every
                // value after it, as before
                keywordAdds = keywordAdds || (pass == 0 && atEntry && controlDict && keywordUnplaced);
                // a value naming an entry by its path (`$a/b`, `${a/b}`, `${/a/b}`, `${../a}`, `$:a.b`, `$a.b`): controlDict's
                // looked up as OpenFOAM does (primitiveEntry.C:127-139, dictionarySearch.C:89-350), fvSchemes' and fvSolution's refused
                // ...and in the plain reader a `$a/b;` keyword too, the block it names added (dictionary.C:415-444)
                if ((scopedValues || (fv && !dictUnfollowedUnrefused())) && (!atEntry || plain) && !inBody
                    && !(!plain && dictControlScopedValueUnread()))
                {
                    std::size_t end = i + (brace ? 2 : 1);
                    if (brace)
                    {
                        int depth = 0;
                        for (std::size_t k = i + 1; k < text.size(); ++k)
                        {
                            if (text[k] == '{')
                            {
                                ++depth;
                            }
                            else if (text[k] == '}' && --depth == 0)
                            {
                                end = k + 1;
                                break;
                            }
                        }
                    }
                    else
                    {
                        while (end < text.size() && (std::isalnum((unsigned char)text[end]) || text[end] == '_'
                                                     || text[end] == '-' || text[end] == '.' || text[end] == '/'
                                                     || text[end] == ':' || text[end] == '^'))
                        {
                            ++end;
                        }
                    }
                    const std::string ref = text.substr(i, end - i);
                    const std::string spec = brace ? ref.substr(2, ref.size() > 3 ? ref.size() - 3 : 0) : ref.substr(1);
                    std::vector<std::string> comps;
                    bool root = false;
                    bool form = false;
                    bool climbs = false;
                    if (spec.find_first_of("${}#\"' ") == std::string::npos && !spec.empty())
                    {
                        const auto split = [&](const std::string& p, char by)
                        {
                            for (std::size_t a = 0; a <= p.size(); )
                            {
                                const std::size_t b = std::min(p.find(by, a), p.size());
                                if (b > a)
                                {
                                    comps.push_back(p.substr(a, b - a));
                                }
                                a = b + 1;
                            }
                        };
                        const std::size_t dot = spec.find('.');
                        const auto blockAt = [&](const std::string& under, const std::string& key)
                        {
                            return blockPaths.count(under.empty() ? key : under + '/' + key) > 0;
                        };
                        // dot-scoped: the first word a dictionary there, else the whole name a literal key
                        // (dictionarySearch.C:89-150)
                        if ((spec[0] == ':' || spec[0] == '^') && spec.find('/') == std::string::npos
                            && dot != std::string::npos && dot > 1 && !dictCaretUnread()
                            && (blockAt("", spec.substr(1, dot - 1)) || !scoped.count(spec.substr(1))))
                        {
                            root = form = true;
                            split(spec.substr(1), '.');
                        }
                        else if (!fv && spec[0] != ':' && spec[0] != '^' && spec[0] != '.' && spec.find('/') == std::string::npos
                                 && dot != std::string::npos && blockAt(scopeOf(useScope, useScope.size()), spec.substr(0, dot)))
                        {
                            form = true;
                            split(spec, '.');
                        }
                        else if (!fv && spec[0] == '.' && spec.find('/') == std::string::npos
                                 && spec.find_first_not_of('.') != std::string::npos
                                 && spec.find('.', spec.find_first_not_of('.')) == std::string::npos
                                 && !dictClimbUnread())
                        {
                            // a leading `.`: a dictionary up for each further `.`, then its own entry, there only
                            // (dictionarySearch.C:84-122)
                            const std::size_t n = spec.find_first_not_of('.');
                            form = climbs = true;
                            comps.assign(n - 1, "..");
                            comps.push_back(spec.substr(n));
                        }
                        else if (spec.find('/') != std::string::npos && spec[0] != ':' && spec[0] != '^')
                        {
                            root = spec[0] == '/';
                            const std::size_t from = spec.find_first_not_of('/');
                            const std::string rest = from == std::string::npos ? std::string() : spec.substr(from);
                            form = !root || rest.find('/') != std::string::npos || rest[0] == '.';
                            split(rest, '/');
                        }
                    }
                    if (form)
                    {
                        const auto refuse = [&](const std::string& why)
                        {
                            // a keyword it finds nothing for OpenFOAM drops (dictionary.C:415-444)
                            return std::runtime_error("brae: " + (fv ? refuseRepeatsIn : scopedFile) + ": `" + ref
                                                      + "` names an entry by its path, " + why
                                                      + ". OpenFOAM looks the path up from the entry's dictionary or the "
                                                      "top level, each part an entry already read, and "
                                                      + (atEntry && plain ? std::string("drops the keyword where it finds "
                                                                                        "none (dictionary.C:415-444, "
                                                                                        "dictionarySearch.C:165-350); "
                                                                                        "brae does not drop it")
                                                                          : std::string("stops where it finds none "
                                                                                        "(dictionarySearch.C:165-350, "
                                                                                        "primitiveEntry.C:127-167)"))
                                                      + ". Refused.");
                        };
                        if (!climbs && spec.find("..") != std::string::npos && spec.find('/') == std::string::npos)
                        {
                            throw refuse("with `..` in a dotted name");
                        }
                        // in braces the name is expanded first, a leading `./` to the working directory
                        // (primitiveEntry.C:86-100, stringOps.C:185-205)
                        if (brace && spec.rfind("./", 0) == 0)
                        {
                            throw refuse("whose leading `./` OpenFOAM expands to the working directory first");
                        }
                        if (fv)
                        {
                            throw refuse("which brae does not follow in this file");
                        }
                        // ...and a part a #remove before it names, which drops that entry (removeEntry.C:53-90)
                        for (const auto& [at, n] : plainRemoves && pass == 0 ? dictEntries::removedNames(text)
                                                                             : std::vector<std::pair<std::size_t, std::string>>())
                        {
                            const bool pattern = n.size() >= 2 && n.front() == '"' && n.back() == '"';
                            for (const std::string& c : at < i ? comps : std::vector<std::string>())
                            {
                                bool named = c == n;
                                try
                                {
                                    named = named || (pattern && foamRegexMatch(c, compileFoamWordRe(n.substr(1, n.size() - 2))));
                                }
                                catch (...)
                                {
                                    named = true;
                                }
                                if (named)
                                {
                                    throw refuse("one of whose parts `#remove " + n + "` before it names, which drops "
                                                 "that entry where it stands (removeEntry.C:53-90); brae holds the file "
                                                 "as written");
                                }
                            }
                        }
                        if (pass == 0 && writesAt.empty())
                        {
                            writesAt = dictEntries::firstWrites(scanned());
                        }
                        std::vector<std::string> at = root ? std::vector<std::string>()
                                                           : std::vector<std::string>(useScope.begin(), useScope.end());
                        std::string full;
                        for (std::size_t k = 0; k < comps.size(); ++k)
                        {
                            const std::string& c = comps[k];
                            if (c == ".")
                            {
                                continue;
                            }
                            if (c == "..")
                            {
                                if (at.empty())
                                {
                                    throw refuse("which climbs above the top level");
                                }
                                at.pop_back();
                                continue;
                            }
                            at.push_back(c);
                            full = scopeOf(at, at.size());
                            const auto w = writesAt.find(full);
                            if (pass == 0 && (w == writesAt.end() || w->second.second > i))
                            {
                                throw refuse("whose part " + full + " the file has not written before it");
                            }
                            if (k + 1 < comps.size() && !blockPaths.count(full))
                            {
                                throw refuse("whose part " + full + " is no dictionary");
                            }
                        }
                        const auto v = scoped.find(full);
                        // written more than once: the value its last write leaves, that write before the reference and no
                        // directive changing how a repeat is read (entryIO.C:345-372, dictionary.C:632-708)
                        bool once = definitions[full] == 1;
                        if (!once && pass == 0 && !entryDirectives)
                        {
                            if (lastWritesAt.empty())
                            {
                                lastWritesAt = dictEntries::firstWrites(scanned(), true);
                            }
                            const auto l = lastWritesAt.find(full);
                            once = l != lastWritesAt.end() && l->second.second <= i;
                        }
                        if (atEntry)
                        {
                            // a keyword: the block's entries as read where it is written
                            if (full.empty() || v == scoped.end() || !blockPaths.count(full) || !once)
                            {
                                throw refuse(full.empty() ? std::string("which names no entry")
                                             : "whose entry " + full + " brae does not hold as one block written once");
                            }
                            const auto as = blockAs.find(full);
                            const bool asRead = as != blockAs.end() && as->second.find('$') == std::string::npos;
                            if (!asRead && v->second.find('$') != std::string::npos && !refsSame(v->second))
                            {
                                throw refuse("whose block " + full + " holds a `$` name brae did not read where that "
                                             "block is written");
                            }
                            const std::string body = asRead ? as->second : v->second;
                            if (pass == 0)
                            {
                                noteSplice(i, tokenize(body));
                            }
                            out += body;
                            i = end;
                            changed = true;
                            lastWord.clear();
                            continue;
                        }
                        if (full.empty() || v == scoped.end() || blockPaths.count(full) || !once)
                        {
                            throw refuse(full.empty() ? std::string("which names no entry")
                                         : "whose entry " + full + " brae does not hold as one value written once");
                        }
                        // the entry's value as OpenFOAM holds it: its own `$` names expanded where it is written, in its
                        // dictionary (primitiveEntry.C:127-167), not where this reference stands
                        // CONTROL BRAE_CONTROL_DICT_PATH_VALUE_RAW=1: the value substituted as written, as before
                        const auto as = readAs.find(full);
                        const bool raw = dictControl("BRAE_CONTROL_DICT_PATH_VALUE_RAW", "a value named by its path is "
                                                     "substituted as written, its `$` names read where it is used");
                        if (v->second.find('$') != std::string::npos && !raw
                            && (as == readAs.end() || as->second.find('$') != std::string::npos))
                        {
                            throw refuse("whose entry " + full + " holds a `$` name brae did not read where that entry is "
                                         "written");
                        }
                        signApart(out);
                        out += v->second.find('$') != std::string::npos && !raw ? as->second : v->second;
                        i = end;
                        changed = true;
                        continue;
                    }
                }
                // `$a/b` unbraced: OpenFOAM's name runs on through `/` and it follows the path (ISstream.C:54-57,
                // dictionarySearch.C:165-260); this takes `a` whole and leaves `/b`
                if (fv && !brace && !name.empty() && j < text.size() && text[j] == '/' && !inBody
                    && !dictUnfollowedUnrefused())
                {
                    std::size_t e = j;
                    while (e < text.size() && (std::isalnum((unsigned char)text[e]) || text[e] == '_' || text[e] == '-'
                                               || text[e] == '.' || text[e] == '/' || text[e] == ':'))
                    {
                        ++e;
                    }
                    throw std::runtime_error("brae: " + refuseRepeatsIn + ": `" + text.substr(i, e - i) + "` names an "
                                             "entry by its path. OpenFOAM reads the `/` as part of the name and follows "
                                             "the path (ISstream.C:54-57, dictionarySearch.C:165-260); brae would take `"
                                             + name + "` whole and leave the rest. Refused.");
                }
                // `${a/b}` and every other braced form this does not resolve stays as it is. Looking up
                // `a` alone left `/b}` behind: sphereDrop's `${/__blockMeshDict/sphereCentreHeight}`
                // expanded to `#include "<system>/blockMeshDict"/sphereCentreHeight}`.
                if (brace && !name.empty() && (j >= text.size() || text[j] != '}'))
                {
                    // to the brace that closes it, as OpenFOAM's lexer reads `${_${NAME}}` (ISstream.C:265-300)
                    std::size_t close = std::string::npos;
                    int depth = 0;
                    for (std::size_t k = i + 1; k < text.size() && close == std::string::npos; ++k)
                    {
                        if (text[k] == '{')
                        {
                            ++depth;
                        }
                        else if (text[k] == '}' && --depth == 0)
                        {
                            close = k;
                        }
                    }
                    const std::size_t end = (close == std::string::npos) ? text.size() : close + 1;
                    out += text.substr(i, end - i);
                    i = end;
                    lastWord.clear();
                    atEntry = false;
                    continue;
                }
                if (brace) ++j;
                // `${/name}` and `$:name` name the top level's entry, never a nearer one (dictionarySearch.C:185-193,
                // 335-347)
                const bool rooted = s > i + (brace ? 2 : 1) && !dictRootRefNearest();
                const std::string* hit = nullptr;
                const std::string* hitPath = nullptr;
                // the dictionary the hit is in, and whether it is a block
                std::string hitScope;
                bool hitBlock = false;
                const bool keyword = atEntry;
                atEntry = false;
                if (keyword)
                {
                    entryKey.clear();
                }
                if (!name.empty() && keyword)
                {
                    // A KEYWORD: dictionary::csearch, level by level from the current dictionary out --
                    // the literal key there, then that level's patterns, the latest first (patterns_ is
                    // pushed to the front), and only then the parent. The root is a level too.
                    for (std::size_t depth = rooted ? 1 : useScope.size() + 1; depth > 0 && !hit; --depth)
                    {
                        const std::string sc = scopeOf(useScope, depth - 1);
                        const auto sit = scoped.find(sc.empty() ? name : sc + '/' + name);
                        if (sit != scoped.end())
                        {
                            hit = &sit->second;
                            hitPath = &sit->first;
                            hitScope = sc;
                            hitBlock = blockPaths.count(sit->first) > 0;
                            break;
                        }
                        for (auto pit = added.rbegin(); fv && pit != added.rend() && !hit; ++pit)
                        {
                            try
                            {
                                if (pit->scope == sc && foamRegexMatch(name, compileFoamRegex(pit->pattern)))
                                {
                                    hit = &pit->value;
                                    hitPath = &pit->path;
                                    hitScope = sc;
                                    hitBlock = pit->block;
                                }
                            }
                            catch (...)
                            {
                            }
                        }
                        for (auto pit = patternDefs.rbegin(); !fv && pit != patternDefs.rend() && !hit; ++pit)
                        {
                            if (pit->scope != sc) continue;
                            if (!seenPatterns.count({sc, pit->pattern})) continue;
                            try
                            {
                                // its path too, so the checks below hold for a pattern as for a literal key
                                if (foamRegexMatch(name, compileFoamRegex(pit->pattern)))
                                {
                                    hit = &pit->value;
                                    hitPath = &pit->path;
                                    hitScope = sc;
                                    hitBlock = pit->block;
                                }
                            }
                            catch (...)
                            {
                            }
                        }
                    }
                }
                if (!name.empty() && !keyword)
                {
                    // A VALUE: primitiveEntry::expandVariable searches LITERAL_RECURSIVE
                    // (primitiveEntry.C:127-139) -- the current dictionary, then each ancestor, never a
                    // pattern, so `".*" { ... }` cannot capture `value $internalField;`
                    for (std::size_t depth = rooted ? 0 : useScope.size(); depth > 0 && !hit; --depth)
                    {
                        std::string full;
                        for (std::size_t k = 0; k < depth; ++k) { full += useScope[k]; full += '/'; }
                        full += name;
                        const auto sit = scoped.find(full);
                        if (sit != scoped.end())
                        {
                            hit = &sit->second;
                            hitPath = &sit->first;
                            hitScope = scopeOf(useScope, depth);
                            hitBlock = blockPaths.count(sit->first) > 0;
                        }
                    }
                    // the top level is searched too (LITERAL_RECURSIVE, primitiveEntry.C:139)
                    const auto top = (refuseRepeatsIn.empty() && !rooted) || hit ? scoped.end() : scoped.find(name);
                    if (top != scoped.end())
                    {
                        hit = &top->second;
                        hitPath = &top->first;
                        hitScope.clear();
                        hitBlock = blockPaths.count(top->first) > 0;
                    }
                }
                bool unscoped = false;
                std::string inForceValue;
                if (!name.empty())
                {
                    if (!hit && !rooted)
                    {
                        const auto it = vars.find(name);
                        if (it != vars.end()) hit = &it->second;
                        unscoped = hit != nullptr;
                    }
                }
                // ...a value no entry of the file is named for: a pattern key or a dotted name's first part outside its
                // own dictionary never matches (primitiveEntry.C:127-139, dictionarySearch.C:71-163), and OpenFOAM takes
                // the environment's or stops
                // CONTROL BRAE_CONTROL_DICT_UNFOUND_KEPT=1: such a value left as written, as before
                if (plain && pass == 0 && !hit && !keyword && !inBody && !name.empty() && s == i + (brace ? 2 : 1)
                    && (!brace || (j > 0 && text[j - 1] == '}')) && (brace || j >= text.size() || text[j] != '/')
                    && !std::getenv(name.c_str())
                    && !dictControl("BRAE_CONTROL_DICT_UNFOUND_KEPT", "a `$name` value no entry is named for is left "
                                    "as written"))
                {
                    throw std::runtime_error("brae: " + scopedFile + ": `" + text.substr(i, j - i) + "` names " + name
                                             + ", which no dictionary open there holds: unless the environment holds "
                                             "it, OpenFOAM stops, \"Illegal dictionary entry or environment variable "
                                             "name " + name + "\" (primitiveEntry.C:127-167). Refused.");
                }
                // the plain reader's file holding a #remove: the entry in force where the value stands, in that dictionary
                // or one above, each as read so far with the entries a #remove names gone (removeEntry.C:53-90,
                // primitiveEntry.C:127-167), its words where it holds no `$` name; brae's own reading where it takes
                // that entry
                bool removalRead = false;
                if (plainRemoves && pass == 0 && !keyword && !inBody && !name.empty() && s == i + (brace ? 2 : 1)
                    && (!brace || (j > 0 && text[j - 1] == '}')) && (brace || j >= text.size() || text[j] != '/'))
                {
                    const dictEntries::InForce f = dictEntries::inForce(scanned(), i, name, rooted, false, true);
                    const std::string taken = !hit ? std::string() : hitPath ? *hitPath : varsAt[name];
                    if (!f.found && !f.splices && !std::getenv(name.c_str()))
                    {
                        throw std::runtime_error("brae: " + scopedFile + ": `" + text.substr(i, j - i) + "` names " + name
                                                 + ", which no dictionary open there holds as read so far, the entries "
                                                 "each #remove before it names gone: unless the environment holds it, "
                                                 "OpenFOAM stops, \"Illegal dictionary entry or environment variable "
                                                 "name " + name + "\" (removeEntry.C:53-90, primitiveEntry.C:127-167). "
                                                 "Refused.");
                    }
                    if (f.found && f.path != taken && !f.block && !f.splices && !f.value.empty()
                        && f.value.find_first_of("$#{}") == std::string::npos)
                    {
                        inForceValue = f.value;
                        hit = &inForceValue;
                        removalRead = true;
                    }
                    else if (!f.found || f.path != taken)
                    {
                        throw std::runtime_error("brae: " + scopedFile + ": `" + text.substr(i, j - i) + "` names " + name
                                                 + " in a file holding a #remove, which OpenFOAM looks up in the "
                                                 "dictionaries open there as read so far, the removed entries gone "
                                                 "(removeEntry.C:53-90, primitiveEntry.C:127-167)"
                                                 + (f.found ? ", and finds as " + f.path : std::string())
                                                 + (taken.empty() ? std::string() : " where brae takes " + taken)
                                                 + (f.splices ? ", a `$name;` keyword before it able to add it" : "")
                                                 + ". Refused.");
                    }
                }
                // controlDict and the other dictionaries but fvSchemes and fvSolution: OpenFOAM substitutes the entry it has
                // read where the value stands, in that dictionary or one above, else the environment, else stops
                // (primitiveEntry.C:127-167); this map holds the last one written
                if (scopedValues && hit && !keyword && !inBody && pass == 0 && !keywordAdds && !removalRead
                    && !(controlDict && dictControlForwardRead()))
                {
                    if (writesAt.empty())
                    {
                        writesAt = dictEntries::firstWrites(scanned());
                    }
                    if (lastWritesAt.empty())
                    {
                        lastWritesAt = dictEntries::firstWrites(scanned(), true);
                    }
                    // a dotted name is looked up in the value's own dictionary only, its first part first
                    // (dictionarySearch.C:71-163)
                    const bool dotted = plain && name.find('.') != std::string::npos;
                    const auto writtenBefore = [&](const std::string& p)
                    {
                        const auto w = writesAt.find(p);
                        return w != writesAt.end() && w->second.second <= i;
                    };
                    std::string read;
                    for (std::size_t k = rooted ? 1 : useScope.size() + 1; k > (dotted && !rooted ? useScope.size() : 0)
                         && read.empty(); --k)
                    {
                        const std::string sc = scopeOf(useScope, k - 1);
                        const std::string p = sc.empty() ? name : sc + '/' + name;
                        if (writtenBefore(p))
                        {
                            read = p;
                        }
                    }
                    const std::string taken = hitPath ? *hitPath : varsAt[name];
                    const auto l = lastWritesAt.find(taken);
                    std::string why;
                    // the plain reader's own: an entry it cannot place as OpenFOAM reads it, which no in-force value settles
                    bool settled = false;
                    if (dotted)
                    {
                        const std::string sc = rooted ? std::string() : scopeOf(useScope, useScope.size());
                        for (std::size_t dot = name.find('.'); why.empty() && dot != std::string::npos;
                             dot = name.find('.', dot + 1))
                        {
                            const std::string part = name.substr(0, dot);
                            if (dot > 0 && writtenBefore(sc.empty() ? part : sc + '/' + part))
                            {
                                why = "whose first part " + part + " is an entry there, which OpenFOAM takes first "
                                      "(dictionarySearch.C:71-163)";
                                settled = true;
                            }
                        }
                    }
                    // a name a `$name;` keyword may have added: the innermost dictionary open here that holds it, by its own
                    // write or a keyword's, the later one read there (dictionary.C:415-444, 641-697)
                    bool fromSplice = false;
                    if (why.empty() && splicedNames.count(name))
                    {
                        const Splice* by = nullptr;
                        bool wrote = false;
                        for (const dictEntries::InForce::Level& at : dictEntries::inForce(scanned(), i, name, rooted).levels)
                        {
                            for (const Splice& sp : spliceReads)
                            {
                                const bool here = std::find(at.keywords.begin(), at.keywords.end(), sp.at) != at.keywords.end();
                                by = here && (sp.opaque || sp.adds.count(name)) && (!at.held || sp.at > at.at) ? &sp : by;
                            }
                            wrote = at.held;
                            if (by || wrote)
                            {
                                break;
                            }
                        }
                        const auto added = by && !by->opaque && !entryDirectives ? by->adds.find(name)
                                                                                 : std::map<std::string, std::string>::const_iterator();
                        if (by && !by->opaque && !entryDirectives && added != by->adds.end() && !added->second.empty()
                            && added->second.find_first_of("$#{}") == std::string::npos && !dictSplicedNameRefused())
                        {
                            inForceValue = added->second;
                            fromSplice = settled = true;
                        }
                        else if (by || !wrote)
                        {
                            why = "which a `$name;` keyword before it may add to a dictionary open there (dictionary.C:415-"
                                  "444), brae holding the file as written";
                            settled = true;
                        }
                    }
                    if (!why.empty() || fromSplice)
                    {
                    }
                    else if (read.empty())
                    {
                        why = "which no dictionary open there holds before it: unless the environment holds it, OpenFOAM "
                              "stops, \"Illegal dictionary entry or environment variable name " + name + "\"";
                    }
                    else if (taken != read)
                    {
                        why = "which OpenFOAM finds as " + read + " where brae takes " + taken;
                    }
                    else if (definitions[taken] > 1 && (l == lastWritesAt.end() || l->second.second > i))
                    {
                        why = "which the file writes again after it";
                    }
                    // ...and in the dictionaries open there as read so far: a block written again is read as a new
                    // dictionary until it closes (entryIO.C:364-370), and holds none of the earlier one's entries
                    // CONTROL BRAE_CONTROL_DICT_CONTROL_REOPENED_UNREAD=1: a block written again holds the earlier one's
                    // entries for a `$name` value, as before
                    if (why.empty() && !fromSplice && !entryDirectives && !(controlDict && dictControlInForceRefused())
                        && (controlDict || reopened())
                        && !(controlDict && dictControl("BRAE_CONTROL_DICT_CONTROL_REOPENED_UNREAD", "a controlDict block "
                                                        "written again holds the earlier one's entries for a `$name` value")))
                    {
                        const dictEntries::InForce open = dictEntries::inForce(scanned(), i, name, rooted);
                        if (!open.found)
                        {
                            why = "which no dictionary open there holds, a block written again being read as a new "
                                  "dictionary (entryIO.C:364-370): unless the environment holds it, OpenFOAM stops, "
                                  "\"Illegal dictionary entry or environment variable name " + name + "\"";
                        }
                        else if (open.path != read)
                        {
                            why = "which OpenFOAM finds as " + open.path + " where brae takes " + read;
                        }
                    }
                    // ...where that entry holds words and no other reference copies the entry this one stands in, its
                    // words substituted
                    const dictEntries::InForce f = why.empty() || read.empty() || entryDirectives || settled
                                                   || (controlDict && dictControlInForceRefused())
                                                 ? dictEntries::InForce()
                                                 : dictEntries::inForce(scanned(), i, name, rooted);
                    hit = fromSplice ? &inForceValue : hit;
                    // the plain reader's: the value as read where it is written, its own `$` names expanded there
                    // (primitiveEntry.C:127-167), the last write read before this reference
                    const auto readAsHeld = [&](const std::string& p)
                    {
                        const auto as = blockPaths.count(p) ? blockAs.find(p) : readAs.find(p);
                        return as != (blockPaths.count(p) ? blockAs.end() : readAs.end())
                                   && !as->second.empty() && as->second.find('$') == std::string::npos
                               ? &as->second : nullptr;
                    };
                    // another reference copying the entry this one stands in: the plain reader copies it as read
                    const bool copied = f.found && !plain && dictEntries::referenceNames(text, i, f.chain);
                    if (f.found && !f.block && f.path == read && f.value.find_first_of("$#{}") == std::string::npos
                        && !f.value.empty() && !copied)
                    {
                        inForceValue = f.value;
                        hit = &inForceValue;
                    }
                    else if (plain && f.found && !f.block && f.path == read && !copied && readAsHeld(read))
                    {
                        inForceValue = *readAsHeld(read);
                        hit = &inForceValue;
                    }
                    else if (!why.empty())
                    {
                        throw std::runtime_error("brae: " + scopedFile + ": `" + text.substr(i, j - i) + "` names " + name
                                                 + ", " + why + ". OpenFOAM substitutes the entry it has read where the "
                                                 "value stands, in that dictionary or one above, else the environment, and "
                                                 "stops where neither holds it (primitiveEntry.C:127-167). Refused.");
                    }
                    else if (plain && hit->find('$') != std::string::npos && (readAsHeld(read) || !refsSame(*hit)))
                    {
                        // the entry holds a `$` name: OpenFOAM's is what it read where the entry is written
                        if (!readAsHeld(read))
                        {
                            throw std::runtime_error("brae: " + scopedFile + ": `" + text.substr(i, j - i) + "` names "
                                                     + read + ", whose entry holds a `$` name brae did not read where "
                                                     "that entry is written. OpenFOAM substitutes the entry as it read it "
                                                     "(primitiveEntry.C:127-167). Refused.");
                        }
                        inForceValue = *readAsHeld(read);
                        hit = &inForceValue;
                    }
                }
                // a `$name;` keyword: the dictionary OpenFOAM finds where the keyword is read, in the dictionaries then open as
                // read so far, the literal key first and then the patterns at each level, a block written again a new
                // dictionary until it closes (entryIO.C:265-274, 364-370, dictionary.C:415-444); nothing found, OpenFOAM
                // drops the keyword and reads on
                bool ofDrops = false;
                if (scopedValues && keyword && pass == 0 && !inBody && !name.empty() && s == i + (brace ? 2 : 1)
                    && name.find('.') == std::string::npos && (!brace || (j > 0 && text[j - 1] == '}'))
                    && (brace || j >= text.size() || (text[j] != '/' && text[j] != ':'))
                    && !(controlDict && keywordUnplaced))
                {
                    std::size_t after = j;
                    while (after < text.size() && std::isspace(static_cast<unsigned char>(text[after])))
                    {
                        ++after;
                    }
                    const bool namesBlock = after < text.size() && text[after] == '{';
                    const dictEntries::InForce k = namesBlock ? dictEntries::InForce()
                                                              : dictEntries::inForce(scanned(), i, name, false, true,
                                                                                     plainRemoves);
                    const std::string taken = !hit ? std::string() : hitPath ? *hitPath : varsAt[name];
                    std::string why;
                    if (namesBlock)
                    {
                    }
                    else if (k.splices && (!k.found || k.path != taken))
                    {
                        why = "which a `$name;` keyword before it may add to a dictionary open there (dictionary.C:415-444), "
                              "brae holding the file as written";
                    }
                    else if (!k.found && hit && entryDirectives)
                    {
                        why = "which no dictionary open there holds before it, where a directive changes what the file "
                              "holds";
                    }
                    else if (!k.found && hit)
                    {
                        ofDrops = true;
                        hit = nullptr;
                    }
                    else if (k.found && k.path != taken)
                    {
                        // the block OpenFOAM finds, where brae holds it as one block written once, its `$` names read
                        // where it is written
                        const auto sv = scoped.find(k.path);
                        const auto as = blockAs.find(k.path);
                        const bool held = k.block && definitions[k.path] == 1 && blockPaths.count(k.path)
                                          && sv != scoped.end();
                        if (held && sv->second.find('$') == std::string::npos)
                        {
                            inForceValue = sv->second;
                            hit = &inForceValue;
                        }
                        else if (held && plain && as != blockAs.end() && as->second.find('$') == std::string::npos)
                        {
                            inForceValue = as->second;
                            hit = &inForceValue;
                        }
                        else
                        {
                            why = "which OpenFOAM finds as " + k.path
                                  + (taken.empty() ? std::string(" where brae finds none") : " where brae takes " + taken);
                        }
                    }
                    else if (k.found && !k.block)
                    {
                        why = "a value: a keyword substitution merges a dictionary in, and on a value OpenFOAM stops with "
                              "`Attempt to return primitive entry ... as a sub-dictionary` (dictionary.C:428-436, "
                              "primitiveEntry.C:292-298)";
                    }
                    else if (k.found && definitions[k.path] > 1)
                    {
                        why = "which the file writes more than once: OpenFOAM merges the blocks it has read before the "
                              "keyword (dictionary.C:641-670), brae holds the last block written";
                    }
                    else if (k.found && plain && hit && hit->find('$') != std::string::npos)
                    {
                        // the block as read where it is written, its own `$` names expanded there (primitiveEntry.C:127-167)
                        const auto as = blockAs.find(k.path);
                        if (as != blockAs.end() && as->second.find('$') == std::string::npos)
                        {
                            inForceValue = as->second;
                            hit = &inForceValue;
                        }
                        else if (!refsSame(*hit))
                        {
                            why = "whose block holds a `$` name brae did not read where that block is written";
                        }
                    }
                    if (!why.empty())
                    {
                        throw std::runtime_error("brae: " + scopedFile + ": `" + text.substr(i, j - i)
                                                 + "` as a keyword names " + name + ", " + why + ". OpenFOAM adds the "
                                                 "entries of the dictionary it has read there, in that dictionary or one "
                                                 "above, and drops the keyword where none holds it (entryIO.C:265-274, "
                                                 "dictionary.C:415-444). Refused.");
                    }
                }
                // a dotted name: OpenFOAM looks its first part up in that dictionary only and descends, a leading `.` climbs
                // (dictionarySearch.C:71-163, 324-350); read alike only where the dictionary holds the name and no part
                if (fv && name.find('.') != std::string::npos && prefix.find('/') == std::string::npos
                    && !dictUnfollowedUnrefused())
                {
                    const std::string at = prefix.empty() ? scopeOf(useScope, own) : std::string();
                    std::string why = name[0] == '.' ? "climbs to a parent dictionary" : "";
                    for (std::size_t dot = name.find('.'); why.empty() && dot != std::string::npos;
                         dot = name.find('.', dot + 1))
                    {
                        const std::string part = name.substr(0, dot);
                        bool there = scoped.count(at.empty() ? part : at + '/' + part) > 0;
                        for (auto pit = added.begin(); keyword && !there && pit != added.end(); ++pit)
                        {
                            try
                            {
                                there = pit->scope == at && foamRegexMatch(part, compileFoamRegex(pit->pattern));
                            }
                            catch (...)
                            {
                            }
                        }
                        if (there)
                        {
                            why = "whose first part " + part + " is an entry there, which OpenFOAM descends into";
                        }
                    }
                    if (why.empty() && hit && (unscoped || hitScope != at))
                    {
                        why = "found outside the dictionary OpenFOAM looks in";
                    }
                    if (!why.empty())
                    {
                        throw std::runtime_error("brae: " + refuseRepeatsIn + ": `" + text.substr(i, j - i) + "`, a "
                                                 "dotted name " + why + ". OpenFOAM looks a dotted name's first part up "
                                                 "in the entry's dictionary only and descends (dictionarySearch.C:71-163); "
                                                 "brae looks the whole name up, nearest first. Refused.");
                    }
                }
                // a scoped keyword's entry is read in the dictionary its path names (entryIO.C:381-430), and brae writes it
                // there after substituting (dictEntries::Reader)
                if (fv && pass == 0 && !dictUnfollowedUnrefused())
                {
                    const bool inScoped = (!keyword && isScopedKey(entryKey))
                                       || std::any_of(useScope.begin(), useScope.end(), isScopedKey);
                    std::string by;
                    for (std::size_t k = 0; hitPath && by.empty() && k < scopedWrites.size(); ++k)
                    {
                        const std::string& to = scopedWrites[k].first;
                        const std::string& at = *hitPath;
                        if (scopedWrites[k].second < i
                            && (to == at || at.compare(0, to.size() + 1, to + '/') == 0
                                || to.compare(0, at.size() + 1, at + '/') == 0))
                        {
                            by = to;
                        }
                    }
                    if (inScoped || !by.empty())
                    {
                        throw std::runtime_error("brae: " + refuseRepeatsIn + ": `" + text.substr(i, j - i) + "` "
                                                 + (inScoped ? std::string("stands in an entry a scoped keyword writes, "
                                                                           "which OpenFOAM reads in the dictionary its "
                                                                           "path names")
                                                             : "names " + *hitPath + ", which a scoped keyword writing "
                                                               + by + " changes before the reference")
                                                 + " (entryIO.C:286-430); brae substitutes before it places the scoped "
                                                   "entry. Refused.");
                    }
                }
                if (unscoped && pass == 0 && !refuseRepeatsIn.empty() && !dictUnfollowedUnrefused())
                {
                    throw std::runtime_error("brae: " + refuseRepeatsIn + ": `" + text.substr(i, j - i) + "` names no "
                                             "entry of the dictionaries open where it is read. OpenFOAM drops a keyword "
                                             "it cannot find (entryIO.C:274) and takes a value from the environment or "
                                             "stops (primitiveEntry.C:139-167); brae would substitute a `" + name
                                             + "` from elsewhere. Refused.");
                }
                // a keyword naming a block written more than once: the blocks after its last value, merged as read
                std::string mergedBody;
                bool useMerged = false;
                // OpenFOAM substitutes the entry as it stands where the reference is read (entryIO.C:274,
                // primitiveEntry.C:127-139); this map holds the last definition written, whole
                if (hitPath && !refuseRepeatsIn.empty() && !dictUnfollowedUnrefused())
                {
                    std::string why;
                    const auto w = pass == 0 ? written.find(*hitPath) : written.end();
                    // a value written again where it is read, under merge or overwrite, replaced the one before
                    // (dictionary.C:632-708): every write before the reference, in its dictionaries, the last held here
                    const auto ws = writes.find(*hitPath);
                    bool last = pass == 0 && !dictRepeatRefused() && ws != writes.end()
                             && ws->second.size() == static_cast<std::size_t>(definitions[*hitPath]);
                    std::vector<Write> order = last ? ws->second : std::vector<Write>();
                    std::stable_sort(order.begin(), order.end(),
                                     [](const Write& a, const Write& b) { return a.at < b.at; });
                    // ...and a block written again under merge merged into it, recursively (entryIO.C:364-370, dictionary.C:
                    // 806-848), under overwrite cleared first (entryIO.C:352-359), a value replaced by it
                    const std::size_t slash = hitPath->rfind('/');
                    const bool blocks = keyword && fv && !dictBlockTwiceRefused()
                                     && !isQuoted(hitPath->substr(slash == std::string::npos ? 0 : slash + 1));
                    std::vector<std::string> run;
                    bool block = false;
                    for (std::size_t k = 0; last && k < order.size(); ++k)
                    {
                        const Write& d = order[k];
                        const auto held = writeContent.find({*hitPath, d.at});
                        last = (d.leaf || (blocks && held != writeContent.end())) && d.at < i && (k == 0 || d.merging)
                            && d.open.size() <= openBlocks.size()
                            && std::equal(d.open.begin(), d.open.end(), openBlocks.begin());
                        if (last && !d.leaf)
                        {
                            if (!block || d.clears)
                            {
                                run.clear();
                            }
                            run.push_back(held->second);
                        }
                        block = !d.leaf;
                    }
                    if (last && definitions[*hitPath] > 1 && blocks)
                    {
                        hitBlock = block;
                        if (run.size() > 1)
                        {
                            last = dictEntries::mergedBlocks(run, mergedBody);
                            useMerged = last;
                        }
                    }
                    if (definitions[*hitPath] > 1 && !last)
                    {
                        why = "which the file defines more than once";
                    }
                    else if (w != written.end() && w->second.first > i)
                    {
                        why = "which the file defines only after the reference";
                    }
                    else if (w != written.end()
                             && (w->second.second.size() > openBlocks.size()
                                 || !std::equal(w->second.second.begin(), w->second.second.end(), openBlocks.begin())))
                    {
                        why = "which another instance of a block written more than once defines";
                    }
                    else if (pass == 0 && !removedBefore(*hitPath, i).empty())
                    {
                        why = "which `#remove " + removedBefore(*hitPath, i) + "` drops before the reference";
                    }

                    if (!why.empty())
                    {
                        throw std::runtime_error("brae: " + refuseRepeatsIn + ": `" + text.substr(i, j - i) + "` names "
                                                 + *hitPath + ", " + why + ". OpenFOAM substitutes the entry as it "
                                                 "stands where the reference is read, in the dictionaries then open "
                                                 "(entryIO.C:274, primitiveEntry.C:127-139), a repeated block read as a "
                                                 "new one (entryIO.C:364-370); brae substitutes the last definition "
                                                 "written. Refused.");
                    }
                }
                // a keyword names a dictionary to merge in, and `$n {` a value to name a block by; anything else stops
                // OpenFOAM (dictionary.C:428-436, entryIO.C:239-262, primitiveEntry.C:292-298, dictionaryEntry.C:70-75)
                std::size_t after = j;
                while (after < text.size() && std::isspace(static_cast<unsigned char>(text[after])))
                {
                    ++after;
                }
                const bool namesBlock = after < text.size() && text[after] == '{';
                if (fv && keyword && hit && !unscoped && !inBody && !dictUnfollowedUnrefused())
                {
                    const std::string what = hitPath ? *hitPath : name;
                    const std::string word = oneLine(*hit);
                    std::string why;
                    if (!namesBlock && !hitBlock)
                    {
                        why = "as a keyword names " + what + ", a value: a keyword substitution merges a dictionary in, "
                              "and on a value OpenFOAM stops with `Attempt to return primitive entry ... as a "
                              "sub-dictionary` (dictionary.C:428-436, primitiveEntry.C:292-298)";
                    }
                    else if (namesBlock && hitBlock)
                    {
                        why = "before a block names " + what + ", a dictionary: `$name {` takes the block's name from a "
                              "value, and on a dictionary OpenFOAM stops with `Attempt to return stream of primitives "
                              "from a dictionary entry` (entryIO.C:239-262, dictionaryEntry.C:70-75)";
                    }
                    else if (namesBlock && (word.empty() || word.find(' ') != std::string::npos))
                    {
                        why = "before a block names " + what + ", which is not one word: `$name {` takes the block's "
                              "name from its first token (entryIO.C:239-262)";
                    }
                    else if (namesBlock && pass == 0)
                    {
                        // the block it names already in this dictionary: OpenFOAM does not add it, says `Attempt to add
                        // entry`, and its read of the dictionary ends there (dictionary.C:700-707, dictionaryIO.C:113-118)
                        const std::string sc = scopeOf(useScope, useScope.size());
                        const std::string full = sc.empty() ? word : sc + '/' + word;
                        const auto ws = writes.find(full);
                        for (std::size_t k = 0; ws != writes.end() && k < ws->second.size() && why.empty(); ++k)
                        {
                            const Write& d = ws->second[k];
                            if (d.at < i && d.open == openBlocks && removedBefore(full, i).empty())
                            {
                                why = "before a block names " + word + ", which the dictionary holds already: OpenFOAM "
                                      "does not add the block, says `Attempt to add entry " + word + " which already "
                                      "exists` and ends the dictionary's read there (entryIO.C:239-262, dictionary.C:700-"
                                      "707); brae would merge it";
                            }
                        }
                    }
                    if (!why.empty())
                    {
                        throw std::runtime_error("brae: " + refuseRepeatsIn + ": `" + text.substr(i, j - i) + "` " + why
                                                 + ". Refused.");
                    }
                }
                std::string body = useMerged ? mergedBody : hit ? *hit : std::string();
                // `$name;` adds the dictionary's entries as it holds them once read (dictionary.C:415-444): a keyword its
                // text writes as a value and then as a block is that block, merged into a block already there (:641-648)
                if (hit && keyword && !namesBlock && !dictSpliceRaw())
                {
                    std::string twice;
                    int depth = 0;
                    bool atKey = true;
                    bool opaque = false;
                    std::set<std::string> values;
                    const std::vector<std::string> w = tokenize(body);
                    for (std::size_t k = 0; k < w.size() && twice.empty(); ++k)
                    {
                        const std::string& t = w[k];
                        if (t == "{" || t == "}" || t == ";")
                        {
                            depth += t == "{" ? 1 : t == "}" ? -1 : 0;
                            atKey = depth == 0;
                            continue;
                        }
                        if (!atKey || depth != 0)
                        {
                            continue;
                        }
                        atKey = false;
                        opaque = opaque || t[0] == '$' || t[0] == '#';
                        const std::string key = isQuoted(t) ? t.substr(1, t.size() - 2) : t;
                        if (k + 1 < w.size() && w[k + 1] == "{")
                        {
                            twice = values.count(key) ? key : twice;
                        }
                        else
                        {
                            values.insert(key);
                        }
                    }
                    std::string once;
                    if (!twice.empty() && (opaque || body.find_first_of("$#") != std::string::npos
                                           || !dictEntries::readOnce(body, once)))
                    {
                        throw std::runtime_error("brae: " + (refuseRepeatsIn.empty() ? std::string("a dictionary")
                                                                                     : refuseRepeatsIn)
                                                 + ": `" + text.substr(i, j - i) + "` substitutes a dictionary that "
                                                 "writes `" + twice + "` as a value and then as a block. OpenFOAM "
                                                 "reads that dictionary first and merges the block into one already "
                                                 "there (dictionary.C:415-444, :641-648); brae could not read it "
                                                 "first here. Refused.");
                    }
                    if (!twice.empty())
                    {
                        // the repeat resolved under the #inputMode in force where the dictionary is written (entryIO.C:
                        // 317-360, inputMode.C:101-107), which brae reads as merge: refused where that mode reads it
                        // otherwise (protect keeps the value; warn and error stop on the repeat)
                        std::string why;
                        if (!dictSpliceTwiceMerged() && spliceModeChanges(hitPath, pass, body, once, why))
                        {
                            throw std::runtime_error("brae: " + (refuseRepeatsIn.empty() ? std::string("a dictionary")
                                                                                         : refuseRepeatsIn)
                                                     + ": `" + text.substr(i, j - i) + "` substitutes a dictionary that "
                                                     "writes `" + twice + "` as a value and then as a block, written "
                                                     "under " + why + ". OpenFOAM resolves the repeat under the mode in "
                                                     "force where the dictionary is written (entryIO.C:317-360, "
                                                     "inputMode.C:101-107); brae does not follow it. Refused.");
                        }
                        body = once;
                    }
                }
                // a block's `#remove` ran where the block was read: the keyword adds the entries left, and runs no
                // `#remove` where it stands (removeEntry.C:53-90, dictionary.C:415-444)
                if (hit && keyword && !namesBlock && !dictSpliceRaw() && !dictSpliceRemoveRerun())
                {
                    const std::vector<std::string> w = tokenize(body);
                    if (std::find(w.begin(), w.end(), "#remove") != w.end())
                    {
                        std::string once;
                        if (body.find('$') != std::string::npos || !dictEntries::readOnce(body, once))
                        {
                            throw std::runtime_error("brae: " + (refuseRepeatsIn.empty() ? scopedFile : refuseRepeatsIn)
                                                     + ": `" + text.substr(i, j - i) + "` substitutes a dictionary "
                                                     "holding a `#remove`. OpenFOAM runs it where that dictionary is "
                                                     "read and adds the entries left (removeEntry.C:53-90, dictionary.C:"
                                                     "415-444); brae could not read the dictionary first here. Refused.");
                        }
                        // its repeats resolved under the #inputMode in force where it is written (entryIO.C:317-360,
                        // inputMode.C:101-107), which brae reads as merge: refused where that mode reads them otherwise
                        std::string why;
                        if (!dictSpliceRemoveMerged() && spliceModeChanges(hitPath, pass, body, once, why))
                        {
                            throw std::runtime_error("brae: " + (refuseRepeatsIn.empty() ? scopedFile : refuseRepeatsIn)
                                                     + ": `" + text.substr(i, j - i) + "` substitutes a dictionary "
                                                     "holding a `#remove` and a keyword written twice, under " + why
                                                     + ". OpenFOAM resolves the repeat under the mode in force where the "
                                                     "dictionary is written (entryIO.C:317-360, inputMode.C:101-107); "
                                                     "brae does not follow it. Refused.");
                        }
                        body = once;
                    }
                }
                // the keys a keyword adds where it is read, which later values may name
                if (scopedValues && hit && keyword && !namesBlock && pass == 0)
                {
                    noteSplice(i, tokenize(body));
                }
                // a one-entry mode is spent on this substitution and all it adds (inputMode.C:139-187,
                // entryIO.C:265-274): empty statements are no entry, and with nothing added it reads no later entry
                bool firstKey = true;
                if (hit && keyword && fv && !siteMode.empty() && !dictOneEntryKept())
                {
                    const std::size_t b = body.find_first_not_of(" \t\r\n;");
                    body = b == std::string::npos ? std::string() : body.substr(b);
                    if (body.empty())
                    {
                        out.replace(siteAt, siteLen, siteLen, ' ');
                    }
                    firstKey = body.empty() || (body[0] != '$' && body[0] != '#');
                }
                if (hit && keyword && !refuseRepeatsIn.empty() && !dictUnfollowedUnrefused())
                {
                    // OpenFOAM adds the block's entries as read, merging only under merge and overwrite, else keeping
                    // the entry there (entryIO.C:265-274, dictionary.C:632-708); brae copies the text in
                    const std::string before = out.substr(instanceStart(out, out.size()));
                    const std::string global = modeAt(text, i);
                    const std::string mode = siteMode.empty() ? global : siteMode;
                    const bool merging = mode == "merge" || mode == "overwrite";
                    std::string why;
                    // a scoped keyword is placed from the dictionary it is read in (entryIO.C:381-430)
                    bool atKey = true;
                    for (const std::string& w : tokenize(body))
                    {
                        if (atKey && why.empty() && isScopedKey(w))
                        {
                            why = "whose body holds the scoped keyword " + w + ", which OpenFOAM placed where the block "
                                  "is written";
                        }
                        atKey = w == "{" || w == "}" || w == ";";
                    }
                    if (!why.empty())
                    {
                    }
                    else if (std::regex_search(body, carriedMode))
                    {
                        why = "whose body holds an #inputMode";
                    }
                    else if (std::regex_search(body, carriedDirective)
                             && before.find_first_not_of(" \t\r\n") != std::string::npos)
                    {
                        why = "whose body holds a directive, after entries of the dictionary it is copied into";
                    }
                    else
                    {
                        const Level mine = level(before);
                        const Level adds = level(body);
                        for (std::size_t k = 0; k < adds.keys.size() && why.empty(); ++k)
                        {
                            const std::string& key = adds.keys[k].first;
                            const auto there = std::find_if(mine.keys.begin(), mine.keys.end(),
                                                            [&](const std::pair<std::string, bool>& e)
                                                            {
                                                                return e.first == key;
                                                            });
                            if (there == mine.keys.end())
                            {
                                continue;
                            }
                            // the copy reads its first entry under the one-entry mode, if one is not spent before it
                            const std::string read = !siteMode.empty() && k == 0 && firstKey ? siteMode : global;
                            const bool dicts = there->second && adds.keys[k].second;
                            if (merging ? read == "merge" || (read == "overwrite" && !dicts) : read == "protect")
                            {
                                continue;
                            }
                            const std::string under = siteMode.empty() ? "#inputMode " + mode
                                                    : "#" + std::string(siteMode == "protect" ? "default" : siteMode);
                            why = read == "overwrite" && dicts
                                ? "whose dictionary " + key + " the dictionary it is copied into also writes, under "
                                  + under
                                : "whose " + key + " the dictionary it is copied into holds already, under " + under;
                        }
                        // the block's own repeat, resolved where it was written, under the mode there
                        const auto w = hitPath && pass == 0 ? written.find(*hitPath) : written.end();
                        const std::string defined = w != written.end() ? modeAt(raw, w->second.first) : global;
                        if (why.empty() && !adds.repeat.empty() && (defined != global || global == "warn"))
                        {
                            why = "that writes " + adds.repeat + " twice, resolved under #inputMode " + defined
                                + " where the block is written and under " + global + " in the copy";
                        }
                    }
                    if (!why.empty())
                    {
                        throw std::runtime_error("brae: " + refuseRepeatsIn + ": `" + text.substr(i, j - i) + "` "
                                                 "substitutes a block " + why + ". OpenFOAM adds the block's entries as "
                                                 "it read them, merging them in under merge and overwrite and else "
                                                 "keeping the entry there, and reads on (entryIO.C:265-274, "
                                                 "dictionary.C:632-708); brae copies its text. Refused.");
                    }
                }
                if (hit)
                {
                    const std::string mode = keyword && fv ? (siteMode.empty() ? modeAt(text, i) : siteMode) : "";
                    // `$name {`: the block is written under the name, and is no substitution of entries
                    const bool named = namedBlocks && keyword && namesBlock && !hitBlock;
                    if (keyword && !refuseRepeatsIn.empty() && !dictSubstitutedUnrecorded() && !named)
                    {
                        recordSubstituted(body, useScope, openBlocks, pass == 0 ? i : std::string::npos,
                                          mode == "merge" || mode == "overwrite", added);
                    }
                    if (named && pass == 0)
                    {
                        const std::string word = oneLine(body);
                        const std::string sc = scopeOf(useScope, useScope.size());
                        const std::string full = sc.empty() ? word : sc + '/' + word;
                        if (isIdent(word))
                        {
                            scoped.emplace(full, std::string());
                            blockPaths.insert(full);
                        }
                        ++definitions[full];
                        written.emplace(full, std::make_pair(i, openBlocks));
                        writes[full].push_back(Write{i, openBlocks, false, mode == "merge" || mode == "overwrite",
                                                     mode == "overwrite"});
                    }
                    if (!keyword && !inBody)
                    {
                        signApart(out);
                    }
                    out += body;
                    if (named)
                    {
                        lastWord = oneLine(body);
                        lastWordAt = i;
                    }
                    i = j;
                    changed = true;
                    continue;
                }
                // a value no entry is named for: the environment's string as tokens, an empty one a stop
                // (primitiveEntry.C:136-175). CONTROL BRAE_CONTROL_DICT_ENVIRONMENT_UNREAD=1: left as written
                if (!keyword && !inBody && !name.empty() && s == i + (brace ? 2 : 1)
                    && (!brace || (j > 0 && text[j - 1] == '}')) && (brace || j >= text.size() || text[j] != '/')
                    && name.find_first_of("-.") == std::string::npos
                    && !std::isdigit(static_cast<unsigned char>(name[0])) && std::getenv(name.c_str()) != nullptr
                    && !dictControl("BRAE_CONTROL_DICT_ENVIRONMENT_UNREAD", "a `$name` value the environment holds is "
                                    "left as written"))
                {
                    const std::string where = fv ? refuseRepeatsIn : scopedFile;
                    const std::string envValue = std::getenv(name.c_str());
                    if (envValue.empty())
                    {
                        throw std::runtime_error("brae: " + where + ": `" + text.substr(i, j - i) + "` names " + name
                                                 + ", which no dictionary open there holds, and the environment holds it "
                                                 "empty: OpenFOAM stops, \"Illegal dictionary entry or environment "
                                                 "variable name " + name + "\" (primitiveEntry.C:152-167). Refused.");
                    }
                    std::string toks;
                    std::string why;
                    if (!foamEnvTokens(envValue, toks, why))
                    {
                        throw std::runtime_error("brae: " + where + ": `" + text.substr(i, j - i) + "` takes the "
                                                 "environment's " + name + ", which " + why + ". OpenFOAM reads the "
                                                 "environment's string as tokens (primitiveEntry.C:171-175, "
                                                 "ITstream::parse); brae does not read this one alike. Refused.");
                    }
                    signApart(out);
                    out += toks;
                    if (j < text.size() && !std::isspace(static_cast<unsigned char>(text[j])))
                    {
                        out += ' ';
                    }
                    i = j;
                    lastWord.clear();
                    changed = true;
                    continue;
                }
                // AN UNDEFINED KEYWORD REFERENCE IS DROPPED. entry::New ignores what
                // substituteScopedKeyword returns (entryIO.C:274), and that returns false without a
                // word when the search finds nothing (dictionary.C:415-443). Left in the text,
                // `${name};` reached the tokenizer as a block called `$` holding an empty `name`:
                // read alone, gasMixing's avg-tracer0 grew a `$ { __settings_avg; }` in each of its
                // six function objects. ONLY a plain name: a path this does not resolve
                // (`${a/b}`, `${../a}`) is one OpenFOAM may well resolve, and stays to be refused.
                // A VALUE reference stays too -- OpenFOAM makes that one fatal
                // (primitiveEntry.C:156-162), it does not drop it.
                // fvSchemes and fvSolution drop it where it is read, as OpenFOAM, not where a block holding it is
                // copied
                if ((dropUnresolved || ofDrops || (fv && pass == 0 && !dictBodyRaw())) && keyword && !name.empty()
                    && s == i + (brace ? 2 : 1))
                {
                    // `$name` and then a '{' is a different construct -- the variable NAMES a block --
                    // and OpenFOAM makes an undefined one fatal (entryIO.C:239-262), so it stays
                    std::size_t e = j;
                    while (e < text.size() && std::isspace((unsigned char)text[e])) ++e;
                    const bool namesBlock = e < text.size() && text[e] == '{';
                    e = j;
                    while (e < text.size() && (text[e] == ' ' || text[e] == '\t')) ++e;
                    const bool endsEntry = e >= text.size()
                                        || text[e] == ';'
                                        || text[e] == '}'
                                        || text[e] == '\n';
                    if (endsEntry && !namesBlock)
                    {
                        // the one-entry mode before it is spent on it (inputMode.C:139-187)
                        if (!siteMode.empty() && !dictOneEntryKept())
                        {
                            out.replace(siteAt, siteLen, siteLen, ' ');
                        }
                        if (e < text.size() && text[e] == ';') ++e;
                        i = e;
                        atEntry = true;
                        lastWord.clear();
                        continue;
                    }
                }
            }
            out += text[i++];
            lastWord.clear();
        }
        text = std::move(out);
        textScan.reset();
        spans = std::move(nextSpans);
        if (dropUnresolved) break;
        if (!changed) dropUnresolved = true;
    }
    return text;
}

// CONTROL BRAE_CONTROL_DICT_ENTRIES_AS_WRITTEN=1: fvSchemes and fvSolution read as written, repeats and #inputMode
// unresolved and fvSchemes' #include unexpanded for the text readers, as before
inline bool dictEntriesAsWritten()
{
    static const bool on = std::getenv("BRAE_CONTROL_DICT_ENTRIES_AS_WRITTEN") != nullptr;
    static bool said = false;
    if (on && !said)
    {
        said = true;
        std::printf("CONTROL BRAE_CONTROL_DICT_ENTRIES_AS_WRITTEN INJECTED: fvSchemes and fvSolution are read as written; "
                    "this run's numbers are deliberately wrong\n");
        std::fflush(stdout);
    }
    return on;
}

// CONTROL BRAE_CONTROL_DICT_DIRECTIVE_UNREFUSED=1: a directive the resolver does not evaluate leaves the text as written
inline bool dictDirectiveUnrefused()
{
    static const bool on = std::getenv("BRAE_CONTROL_DICT_DIRECTIVE_UNREFUSED") != nullptr;
    static bool said = false;
    if (on && !said)
    {
        said = true;
        std::printf("CONTROL BRAE_CONTROL_DICT_DIRECTIVE_UNREFUSED INJECTED: a dictionary directive brae does not evaluate "
                    "is read as written; this run's numbers are deliberately wrong\n");
        std::fflush(stdout);
    }
    return on;
}

// A dictionary's entries as OpenFOAM v2412 holds them once read: a repeated keyword resolved under the input mode
// (merge by default, entry.C:42), so that every reader of the text finds one entry per keyword.
namespace dictEntries
{

enum class Mode
{
    merge,
    overwrite,
    protect,
    warn,
    error
};

struct Token
{
    std::string text;
    std::size_t begin;
    std::size_t end;
};

struct Node;

struct Entry
{
    std::string keyText;   // as written, quotes kept
    std::string key;       // the keyword OpenFOAM hashes the entry under: the quotes removed
    bool pattern = false;  // a quoted keyword is a regex (keyType)
    bool isDict = false;
    bool opaque = false;   // a `$` substitution the expansion left: written back as it stands
    std::string value;     // the value's text as written
    std::shared_ptr<Node> dict;
    std::string slashKey;  // an unquoted keyword holding a `/`, as written: this entry is the word before it
    long pushed = 0;       // when it was added or last replaced (a block merged into keeps it): dictionary.C:641-697
};

// a mark later than every one before it
inline long pushMark()
{
    static long n = 0;
    return ++n;
}

struct Node
{
    std::vector<Entry> entries;
};

// a form this reader does not follow, `what` naming it: refused where the file repeats a keyword or holds a directive,
// else the text left as written
struct ParseError
{
    std::string what;
    bool opaque = false;   // a `$` keyword left unexpanded
};

// the text left as written (BRAE_CONTROL_DICT_DIRECTIVE_UNREFUSED)
struct AsWritten
{
};

// CONTROL BRAE_CONTROL_DICT_NUMBER_GLUED=1: a number and a bracket after it read as one word, as before
inline bool numberGlued()
{
    static const bool on = std::getenv("BRAE_CONTROL_DICT_NUMBER_GLUED") != nullptr;
    static bool said = false;
    if (on && !said)
    {
        said = true;
        std::printf("CONTROL BRAE_CONTROL_DICT_NUMBER_GLUED INJECTED: a number glued to the bracket after it is one word "
                    "in fvSchemes and fvSolution; this run's numbers are deliberately wrong\n");
        std::fflush(stdout);
    }
    return on;
}

// OpenFOAM's tokens as entries need them (ISstream.C:686-860): strings, `${...}`, numbers of digits and +-.eE (`0]` is
// 0 and `]`), punctuation, and words whose parentheses balance, ended at a bracket too (a dimension set's `s^-1]`)
inline std::vector<Token> tokens(const std::string& s)
{
    const bool glued = numberGlued();
    auto numeric = [](char d)
    {
        return std::isdigit(static_cast<unsigned char>(d)) || d == '+' || d == '-' || d == '.' || d == 'e' || d == 'E';
    };
    std::vector<Token> out;
    const std::size_t n = s.size();
    std::size_t i = 0;
    while (i < n)
    {
        const char c = s[i];
        if (std::isspace(static_cast<unsigned char>(c)))
        {
            ++i;
            continue;
        }
        if (c == '/' && i + 1 < n && s[i + 1] == '/')
        {
            while (i < n && s[i] != '\n')
            {
                ++i;
            }
            continue;
        }
        if (c == '/' && i + 1 < n && s[i + 1] == '*')
        {
            const std::size_t e = s.find("*/", i + 2);
            i = (e == std::string::npos) ? n : e + 2;
            continue;
        }
        std::size_t j = i + 1;
        if (c == '"')
        {
            while (j < n && s[j] != '"')
            {
                j += (s[j] == '\\' && j + 1 < n) ? 2 : 1;
            }
            j = std::min(j + 1, n);
        }
        else if (c == '#' && i + 1 < n && s[i + 1] == '{')
        {
            const std::size_t e = s.find("#}", i + 2);
            j = (e == std::string::npos) ? n : e + 2;
        }
        else if (c == '$' && i + 1 < n && s[i + 1] == '{')
        {
            int depth = 0;
            for (j = i + 1; j < n; ++j)
            {
                if (s[j] == '{')
                {
                    ++depth;
                }
                else if (s[j] == '}' && --depth == 0)
                {
                    ++j;
                    break;
                }
            }
        }
        else if (!glued && (std::isdigit(static_cast<unsigned char>(c))
                            || ((c == '-' || c == '.') && i + 1 < n
                                && (std::isdigit(static_cast<unsigned char>(s[i + 1])) || s[i + 1] == '.'))))
        {
            while (j < n && numeric(s[j]))
            {
                ++j;
            }
        }
        else if (c != '{' && c != '}' && c != ';' && c != '(' && c != ')' && c != '[' && c != ']')
        {
            int depth = 0;
            for (j = i; j < n; ++j)
            {
                const char d = s[j];
                if (std::isspace(static_cast<unsigned char>(d)) || d == '"' || d == ';' || d == '{' || d == '}'
                    || (!glued && (d == '[' || d == ']')))
                {
                    break;
                }
                if (d == '(')
                {
                    ++depth;
                }
                else if (d == ')')
                {
                    if (depth == 0)
                    {
                        break;
                    }
                    --depth;
                }
            }
        }
        out.push_back({s.substr(i, j - i), i, j});
        i = j;
    }
    return out;
}

struct TextScan
{
    std::vector<Token> t;
    std::size_t size = 0;
    mutable std::map<std::size_t, std::size_t> ends;   // valueEnd's, by the token a value starts at
};

inline std::shared_ptr<TextScan> scanText(const std::string& s)
{
    auto r = std::make_shared<TextScan>();
    r->t = tokens(s);
    r->size = s.size();
    return r;
}

// an #eval word, a sign or a list's `(` glued before it (`(#eval{ $U } 0 0)`, `-#eval{ $U }`)
inline bool evalWord(const std::string& w)
{
    const std::size_t a = w.find_first_not_of("(+-");
    return a != std::string::npos && w.compare(a, std::string::npos, "#eval") == 0;
}

// the token past the value starting at token `k`: its `;`, or the `}` closing its dictionary, outside brackets
// (primitiveEntryIO.C:128-196); an #eval's `{ }`, `#eval INT { }` too, is read whole to its balancing `}`, whatever its
// words' parentheses (evalEntry.C:194-225, ISstream.C:434-541)
inline std::size_t valueEnd(const TextScan& s, std::size_t k)
{
    const auto memo = s.ends.find(k);
    if (memo != s.ends.end())
    {
        return memo->second;
    }
    const std::vector<Token>& t = s.t;
    const std::size_t from = k;
    int depth = 0;
    for (; k < t.size(); ++k)
    {
        const std::string& x = t[k].text;
        if (depth == 0 && (x == ";" || x == "}"))
        {
            break;
        }
        const bool sized = k >= 2 && t[k - 1].text.find_first_not_of("0123456789") == std::string::npos;
        if (x == "{" && k > 0 && (evalWord(t[k - 1].text) || (sized && evalWord(t[k - 2].text)))
            && !dictEvalBodyCounted())
        {
            for (int d = 0; k < t.size(); ++k)
            {
                d += t[k].text == "{" ? 1 : t[k].text == "}" ? -1 : 0;
                if (d == 0)
                {
                    break;
                }
            }
            continue;
        }
        depth += (x == "(" || x == "[" || x == "{") ? 1 : (x == ")" || x == "]" || x == "}") ? -1 : 0;
    }
    s.ends[from] = k;
    return k;
}

// where each path of `s` is first written (`last`: last written), its keyword's start and its entry's end (past its `;`
// or its block's `}`): OpenFOAM's search finds an entry only once it is read (entryIO.C:440-457, primitiveEntry.C:127-139)
inline std::map<std::string, std::pair<std::size_t, std::size_t>> firstWrites(const TextScan& s, bool last)
{
    std::map<std::string, std::pair<std::size_t, std::size_t>> out;
    const std::vector<Token>& t = s.t;
    std::vector<std::string> scope;
    const auto pathOf = [&](const std::string& k)
    {
        std::string p;
        for (const std::string& x : scope)
        {
            p += x + "/";
        }
        return p + k;
    };
    for (std::size_t i = 0; i < t.size(); ++i)
    {
        const std::string& w = t[i].text;
        if (w == "}")
        {
            if (!scope.empty())
            {
                const std::string closed = pathOf("");
                auto it = out.find(closed.substr(0, closed.size() - 1));
                if (it != out.end() && it->second.second == std::string::npos)
                {
                    it->second.second = t[i].end;
                }
                scope.pop_back();
            }
            continue;
        }
        if (w == ";")
        {
            continue;
        }
        if (w.size() > 1 && w[0] == '#' && w[1] != '{')
        {
            const int n = directiveArgCount(w);
            if (n == 1 && i + 1 < t.size())
            {
                ++i;
                if (t[i].text == "(")
                {
                    while (i + 1 < t.size() && t[i].text != ")")
                    {
                        ++i;
                    }
                }
            }
            if (n >= 0)
            {
                continue;
            }
        }
        if (i + 1 < t.size() && t[i + 1].text == "{")
        {
            if (last)
            {
                out[pathOf(w)] = std::make_pair(t[i].begin, std::string::npos);
            }
            out.emplace(pathOf(w), std::make_pair(t[i].begin, std::string::npos));
            scope.push_back(w);
            ++i;
            continue;
        }
        const std::size_t k = valueEnd(s, i + 1);
        const auto at = std::make_pair(t[i].begin, k < t.size() ? t[k].end : s.size);
        if (last)
        {
            out[pathOf(w)] = at;
        }
        out.emplace(pathOf(w), at);
        i = (k < t.size() && t[k].text == ";") ? k : k - 1;
    }
    return out;
}

inline InForce inForce(const TextScan& s, std::size_t at, const std::string& name, bool rooted, bool patterns,
                       bool removes)
{
    InForce r;
    const std::vector<Token>& t = s.t;
    struct Frame
    {
        std::string key;
        std::map<std::string, std::pair<bool, std::pair<std::size_t, std::size_t>>> held;   // a block, or its value's tokens
        std::vector<std::string> quoted;   // its pattern keys, in the order read
        std::size_t at = 0;                // where its keyword stands
        std::map<std::string, std::size_t> keyAt;
        std::vector<std::size_t> keywords;
    };
    const auto note = [](Frame& f, const std::string& k)
    {
        if (k.size() >= 2 && k.front() == '"' && k.back() == '"')
        {
            f.quoted.erase(std::remove(f.quoted.begin(), f.quoted.end(), k), f.quoted.end());
            f.quoted.push_back(k);
        }
    };
    std::vector<Frame> open(1);
    for (std::size_t i = 0; i < t.size() && t[i].begin < at; ++i)
    {
        const std::string& w = t[i].text;
        if (w == "}")
        {
            if (open.size() > 1)
            {
                const std::string k = open.back().key;
                const std::size_t kAt = open.back().at;
                open.pop_back();
                open.back().held[k] = std::make_pair(true, std::make_pair(std::size_t(0), std::size_t(0)));
                open.back().keyAt[k] = kAt;
                note(open.back(), k);
            }
            continue;
        }
        if (w == ";")
        {
            continue;
        }
        if (w.size() > 1 && w[0] == '#' && w[1] != '{')
        {
            const int n = directiveArgCount(w);
            std::vector<std::string> named;
            if (n == 1 && i + 1 < t.size())
            {
                ++i;
                if (t[i].text == "(")
                {
                    while (i + 1 < t.size() && t[i].text != ")")
                    {
                        ++i;
                        if (t[i].text != ")")
                        {
                            named.push_back(t[i].text);
                        }
                    }
                }
                else
                {
                    named.push_back(t[i].text);
                }
            }
            // a word drops the entry of that name, a quoted pattern every entry it matches (removeEntry.C:60-87); a
            // pattern brae cannot compile drops nothing here, and the reader refuses it (parseDictBody)
            for (const std::string& rm : removes && w == "#remove" ? named : std::vector<std::string>())
            {
                const bool pattern = rm.size() >= 2 && rm.front() == '"' && rm.back() == '"';
                FoamRegex re;
                bool compiled = !pattern;
                try
                {
                    re = pattern ? compileFoamWordRe(rm.substr(1, rm.size() - 2)) : FoamRegex();
                    compiled = true;
                }
                catch (...)
                {
                }
                Frame& f = open.back();
                for (auto h = f.held.begin(); compiled && h != f.held.end(); )
                {
                    const std::string& k = h->first;
                    const std::string key = k.size() >= 2 && k.front() == '"' && k.back() == '"' ? k.substr(1, k.size() - 2)
                                                                                               : k;
                    if (pattern ? foamRegexMatch(key, re) : key == rm)
                    {
                        f.keyAt.erase(k);
                        f.quoted.erase(std::remove(f.quoted.begin(), f.quoted.end(), k), f.quoted.end());
                        h = f.held.erase(h);
                    }
                    else
                    {
                        ++h;
                    }
                }
            }
            if (n >= 0)
            {
                continue;
            }
        }
        if (i + 1 < t.size() && t[i + 1].text == "{")
        {
            open.push_back(Frame{w, {}});
            open.back().at = t[i].begin;
            ++i;
            continue;
        }
        const std::size_t k = valueEnd(s, i + 1);
        if (k >= t.size() || t[k].begin >= at)
        {
            r.chain.push_back(w);
            break;
        }
        open.back().held[w] = std::make_pair(false, std::make_pair(i + 1, k));
        open.back().keyAt[w] = t[i].begin;
        if (w[0] == '$')
        {
            open.back().keywords.push_back(t[i].begin);
        }
        note(open.back(), w);
        i = t[k].text == ";" ? k : k - 1;
    }
    std::vector<std::string> keys;
    for (std::size_t d = 1; d < open.size(); ++d)
    {
        keys.push_back(open[d].key);
    }
    r.chain.insert(r.chain.begin(), keys.begin(), keys.end());
    for (std::size_t d = rooted ? 1 : open.size(); d > 0; --d)
    {
        const Frame& f = open[d - 1];
        const auto own = f.keyAt.find(name);
        r.levels.push_back(InForce::Level{own != f.keyAt.end(), own != f.keyAt.end() ? own->second : 0, f.keywords});
        if (r.found)
        {
            continue;
        }
        for (const auto& h : f.held)
        {
            r.splices = r.splices || (!h.first.empty() && h.first[0] == '$');
        }
        auto h = f.held.find(name);
        for (auto q = f.quoted.rbegin(); patterns && h == f.held.end() && q != f.quoted.rend(); ++q)
        {
            try
            {
                if (foamRegexMatch(name, compileFoamRegex(q->substr(1, q->size() - 2))))
                {
                    h = f.held.find(*q);
                }
            }
            catch (...)
            {
                r.splices = true;
            }
        }
        if (h != f.held.end())
        {
            r.found = true;
            r.block = h->second.first;
            for (std::size_t w = h->second.second.first; !r.block && w < h->second.second.second; ++w)
            {
                r.value += (r.value.empty() ? "" : " ") + t[w].text;
            }
            for (std::size_t k = 1; k < d; ++k)
            {
                r.path += open[k].key + "/";
            }
            r.path += h->first;
        }
    }
    return r;
}

// whether a `$` reference of `s` other than the one at `at` names one of `names` in its path: one that may copy the
// entry a substitution at `at` writes
inline bool referenceNames(const std::string& s, std::size_t at, const std::vector<std::string>& names)
{
    for (std::size_t i = s.find('$'); i != std::string::npos; i = s.find('$', i + 1))
    {
        if (i == at)
        {
            continue;
        }
        std::size_t j = i + 1;
        std::string part;
        for (; j <= s.size(); ++j)
        {
            const char c = j < s.size() ? s[j] : ' ';
            if (std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-')
            {
                part += c;
                continue;
            }
            if (!part.empty() && std::find(names.begin(), names.end(), part) != names.end())
            {
                return true;
            }
            part.clear();
            if (!(c == '/' || c == '.' || c == ':' || c == '{' || c == '$'))
            {
                break;
            }
        }
    }
    return false;
}

inline void sayOnce(const std::string& what)
{
    static std::set<std::string> said;
    if (said.insert(what).second)
    {
        std::fprintf(stderr, "%s\n", what.c_str());
    }
}

class Reader
{
public:
    // `included`: the text holds an #include brae read in place, its bounds not kept; `paths`: a `${a/b}` keyword
    // substituted where it names a dictionary read before it
    Reader(const std::string& text, const std::string& name, bool included, bool paths = false)
        : s_(text), name_(name), included_(included), paths_(paths), t_(tokens(text))
    {
    }

    // the mode the read starts in, as entry::globalInputMode stands where the text is (inputMode.C:113-135)
    void startMode(Mode m)
    {
        mode_ = m;
    }

    // the text itself when nothing in it repeats or directs, else the entries written out once each
    std::string resolve()
    {
        Node root;
        body(root, true);
        if (!opaque_.empty())
        {
            throw ParseError{"`" + opaque_ + "`, a `$` reference brae could not expand,", true};
        }
        refuseSlashKeys(root);
        if (!needed_)
        {
            return s_;
        }
        std::vector<std::string> at;
        searchOrder(root, at, heldAs(at));
        std::string out;
        write(root, out, 0);
        return out;
    }

    // whether the text read repeats a keyword or holds a directive
    bool repeats() const
    {
        return needed_;
    }

    // the entries read, for a text holding no `$` brae left unexpanded
    Node read()
    {
        Node root;
        body(root, true);
        if (!opaque_.empty())
        {
            throw ParseError{"`" + opaque_ + "`, a `$` reference brae could not expand,", true};
        }
        refuseSlashKeys(root);
        return root;
    }

    // dictionary::merge (dictionary.C:806-848): sub-dictionaries merged recursively, any other entry replaced
    static void merge(Node& dst, const Node& src)
    {
        for (const Entry& e : src.entries)
        {
            const long i = e.opaque ? -1 : find(dst, e.key);
            if (i < 0)
            {
                dst.entries.push_back(e);
                dst.entries.back().pushed = pushMark();
            }
            else if (dst.entries[static_cast<std::size_t>(i)].isDict && e.isDict)
            {
                merge(*dst.entries[static_cast<std::size_t>(i)].dict, *e.dict);
            }
            else
            {
                replace(dst, static_cast<std::size_t>(i), e);
            }
        }
    }

    static void write(const Node& node, std::string& out, int depth)
    {
        const std::string pad(static_cast<std::size_t>(4 * depth), ' ');
        for (const Entry& e : node.entries)
        {
            if (e.opaque)
            {
                out += pad + e.value + ";\n";
            }
            else if (e.isDict)
            {
                out += pad + e.keyText + "\n" + pad + "{\n";
                write(*e.dict, out, depth + 1);
                out += pad + "}\n";
            }
            else
            {
                out += pad + e.keyText + (e.value.empty() ? "" : " " + e.value) + ";\n";
            }
        }
    }

private:
    const std::string& s_;
    const std::string& name_;
    const bool included_;
    const bool paths_;
    std::vector<Token> t_;
    std::size_t p_ = 0;
    // entry::globalInputMode: set by #inputMode, kept across sub-dictionaries and #include (dictionaryIO.C:77-119)
    Mode mode_ = Mode::merge;
    bool needed_ = false;
    // a sub-dictionary's read ended at a repeat (#inputMode warn), its remaining entries read by the parent
    bool stopped_ = false;
    std::string opaque_;
    // the dictionaries being read, the file's top level first: a scoped keyword's `..` and `/` (dictionarySearch.C:
    // 179-260); a block is added to its parent once read (entryIO.C:440-457), so none of these is reachable from the top
    std::vector<Node*> open_;

    // How OpenFOAM's reader holds the dictionary at `at` of this file. Read in place, it tries its patterns newest first,
    // one replaced again first (dictionary.C:641-697); copied, the one listed last first (dictionary.C:111-125, :875-892).
    enum class Held
    {
        inPlace,
        copied,
        unknown
    };
    Held heldAs(const std::vector<std::string>& at) const
    {
        if (FoamDict::patternOrderCopied())
        {
            return Held::copied;
        }
        const std::size_t s = name_.find_last_of('/');
        const std::string file = name_.substr(s == std::string::npos ? 0 : s + 1);
        if (at.empty())
        {
            // Time reads controlDict in place (TimeIO.C:90-470); schemesLookup and solution their file's top level
            // (schemesLookup.C:80, solution.C:208)
            return file == "controlDict" || file == "fvSchemes" || file == "fvSolution" ? Held::inPlace : Held::unknown;
        }
        // the blocks schemesLookup copies (schemesLookupDetail.C:103) or merges into an empty one (schemesLookup.C:84-87)
        static const std::set<std::string> schemes{"ddtSchemes", "d2dt2Schemes", "interpolationSchemes", "divSchemes",
                                                   "gradSchemes", "lnGradSchemes", "snGradSchemes", "laplacianSchemes",
                                                   "fluxRequired"};
        if (file == "fvSchemes" && at.size() == 1 && schemes.count(at[0]))
        {
            return Held::copied;
        }
        // the blocks solution copies (solution.C:58, :68, :75, :136), and the algorithm's, which solutionControl reads
        // from a copy (solutionControl.C:43, :300)
        if (file == "fvSolution" && ((at.size() == 1 && (at[0] == "solvers" || at[0] == "cache" || at[0] == "SIMPLE"
                                                         || at[0] == "PIMPLE" || at[0] == "PISO"
                                                         || at[0] == "potentialFlow"))
                                     || (at.size() == 2 && at[0] == "relaxationFactors"
                                         && (at[1] == "fields" || at[1] == "equations"))))
        {
            return Held::copied;
        }
        return Held::unknown;
    }

    // the patterns of `node` written in the order the search OpenFOAM's reader holds tries them, the one tried first
    // last (FoamDict::find); where brae does not know how that reader holds it and the orders differ, refused
    void searchOrder(Node& node, std::vector<std::string>& at, Held held) const
    {
        std::vector<std::size_t> slots;
        for (std::size_t i = 0; i < node.entries.size(); ++i)
        {
            if (node.entries[i].pattern && !node.entries[i].opaque)
            {
                slots.push_back(i);
            }
        }
        std::vector<std::size_t> byPush = slots;
        std::stable_sort(byPush.begin(), byPush.end(), [&](std::size_t a, std::size_t b)
                         { return node.entries[a].pushed < node.entries[b].pushed; });
        if (byPush != slots && held == Held::unknown)
        {
            // a pattern written again (pushed later) before one listed after it
            std::size_t again = slots.front();
            std::size_t after = slots.back();
            for (std::size_t a = 0; a < slots.size(); ++a)
            {
                for (std::size_t b = a + 1; b < slots.size(); ++b)
                {
                    if (node.entries[slots[a]].pushed > node.entries[slots[b]].pushed)
                    {
                        again = slots[a];
                        after = slots[b];
                        a = b = slots.size();
                    }
                }
            }
            std::string where;
            for (const std::string& k : at)
            {
                where += (where.empty() ? "" : "/") + k;
            }
            throw std::runtime_error("brae: " + name_ + ": the pattern " + node.entries[again].keyText + " in "
                                     + (where.empty() ? std::string("the top level") : where) + " is written again "
                                     "before the pattern " + node.entries[after].keyText + " listed after it. OpenFOAM "
                                     "tries a pattern written again first in a dictionary it reads in place "
                                     "(dictionary.C:641-697), and the pattern listed last first in a copy of it "
                                     "(dictionary.C:111-125); brae does not know which of the two OpenFOAM's reader "
                                     "of " + (where.empty() ? std::string("the top level") : where) + " holds. "
                                     "Refused.");
        }
        if (byPush != slots && held == Held::inPlace)
        {
            std::vector<Entry> sorted;
            for (const std::size_t i : byPush)
            {
                sorted.push_back(node.entries[i]);
            }
            for (std::size_t k = 0; k < slots.size(); ++k)
            {
                node.entries[slots[k]] = std::move(sorted[k]);
            }
        }
        for (Entry& e : node.entries)
        {
            if (e.isDict && e.dict && !e.opaque)
            {
                at.push_back(e.pattern ? e.keyText : e.key);
                searchOrder(*e.dict, at, held == Held::copied ? Held::copied : heldAs(at));
                at.pop_back();
            }
        }
    }

    // an entry an unquoted `a/b` keyword left in the dictionary read: a primitive `a` holding `/ b ...`, where brae's
    // readers would take a block or a number from it otherwise than OpenFOAM's (one a later entry replaced is gone)
    void refuseSlashKeys(const Node& node) const
    {
        for (const Entry& e : node.entries)
        {
            if (!e.slashKey.empty())
            {
                throw std::runtime_error("brae: " + name_ + ": the keyword `" + e.slashKey + "`: OpenFOAM's word ends "
                                         "at the `/` (wordI.H:59-71), so it reads an entry `" + e.key + "` holding `"
                                         + e.value + "` (ISstream.C:590), which replaces an entry of that name "
                                         "(dictionary.C:640-660) and which brae's readers do not read as OpenFOAM's "
                                         "do. Refused.");
            }
            if (e.isDict && e.dict)
            {
                refuseSlashKeys(*e.dict);
            }
        }
    }

    const std::string& at(std::size_t i) const
    {
        if (i >= t_.size())
        {
            throw ParseError{"the end of the file inside an entry"};
        }
        return t_[i].text;
    }

    void body(Node& node, bool top)
    {
        struct Open
        {
            std::vector<Node*>& v;
            ~Open() { v.pop_back(); }
        } opened{open_};
        open_.push_back(&node);
        while (p_ < t_.size())
        {
            const std::string& w = t_[p_].text;
            if (w == "}")
            {
                if (top && stopped_)
                {
                    throw std::runtime_error("brae: " + name_ + ": Unexpected '}' while reading dictionary entry. "
                                             "A failed add of a repeat (#inputMode warn, or a scoped keyword's path "
                                             "made where its search failed) ended a sub-dictionary's read, its other "
                                             "entries went to the dictionary around it, and its `}` reached the top "
                                             "level, where OpenFOAM stops (entryIO.C:152-158)");
                }
                if (top)
                {
                    throw ParseError{"a `}` with no block open"};
                }
                ++p_;
                return;
            }
            if (w == ";")
            {
                ++p_;
                continue;
            }
            // false: OpenFOAM's read loop ends here (dictionaryIO.C:113-118), the rest left to the enclosing dictionary
            const bool more = (w.size() > 1 && w[0] == '#' && w[1] != '{') ? directive(node) : entry(node, mode_);
            if (!more)
            {
                stopped_ = stopped_ || !top;
                return;
            }
        }
        if (!top)
        {
            throw ParseError{"the end of the file inside a block"};
        }
    }

    // a primitive entry's value: to its `;` outside brackets, or to the `}` that closes the dictionary
    std::string value()
    {
        const std::size_t first = p_;
        std::size_t last = std::string::npos;
        int depth = 0;
        while (p_ < t_.size())
        {
            const std::string& w = t_[p_].text;
            if (depth == 0 && (w == ";" || w == "}"))
            {
                break;
            }
            if (w == "{" && p_ > first && evalWord(t_[p_ - 1].text) && !dictEvalBodyCounted())
            {
                // an #eval's body, whatever its words' parentheses (evalEntry.C:194-225)
                for (int d = 0; p_ < t_.size(); ++p_)
                {
                    d += t_[p_].text == "{" ? 1 : t_[p_].text == "}" ? -1 : 0;
                    if (d == 0)
                    {
                        break;
                    }
                }
                if (p_ >= t_.size())
                {
                    throw ParseError{"a value whose brackets do not balance"};
                }
                last = p_++;
                continue;
            }
            if (w == "(" || w == "[" || w == "{")
            {
                ++depth;
            }
            else if (w == ")" || w == "]" || w == "}")
            {
                if (--depth < 0)
                {
                    throw ParseError{"a value whose brackets do not balance"};
                }
            }
            last = p_;
            ++p_;
        }
        if (depth != 0)
        {
            throw ParseError{"a value whose brackets do not balance"};
        }
        if (p_ < t_.size() && t_[p_].text == ";")
        {
            ++p_;
        }
        return last == std::string::npos ? std::string()
                                         : s_.substr(t_[first].begin, t_[last].end - t_[first].begin);
    }

    // past a discarded sub-dictionary's closing `}`, its directives not run (entryIO.C:317-333)
    void skipDict()
    {
        int depth = 1;
        while (depth > 0)
        {
            const std::string& w = at(p_++);
            if (w == "{")
            {
                ++depth;
            }
            else if (w == "}")
            {
                --depth;
            }
        }
    }

    // the dictionary a `${a/b}`, `${../a}` or `$a/b` keyword names among those read so far, found as dictionarySearch.C:
    // 170-260 finds it with a word at each level; null where that search fails, a pattern could match, or it holds a `$`
    const Node* pathDict(const std::string& w) const
    {
        const bool braced = w.size() >= 4 && w[1] == '{' && w.back() == '}';
        if (!braced && (w.size() < 3 || dictControlScopedValueUnread()))
        {
            return nullptr;
        }
        const std::string path = braced ? w.substr(2, w.size() - 3) : w.substr(1);
        // braced, a leading `./` is the working directory to OpenFOAM, which then finds nothing (stringOps.C:185-205)
        if (path.find('/') == std::string::npos || path.find_first_of("$\"'{}#") != std::string::npos
            || (braced && path.rfind("./", 0) == 0 && !dictControlScopedValueUnread()))
        {
            return nullptr;
        }
        std::vector<const Node*> chain(open_.begin(), path[0] == '/' ? open_.begin() + 1 : open_.end());
        std::vector<std::string> parts;
        for (std::size_t a = 0; a <= path.size(); )
        {
            const std::size_t b = std::min(path.find('/', a), path.size());
            if (b > a)
            {
                parts.push_back(path.substr(a, b - a));
            }
            a = b + 1;
        }
        if (parts.empty() || parts.back() == "." || parts.back() == "..")
        {
            return nullptr;
        }
        for (const std::string& c : parts)
        {
            if (c == "..")
            {
                if (chain.size() < 2)
                {
                    return nullptr;
                }
                chain.pop_back();
            }
            else if (c != ".")
            {
                const Node& at = *chain.back();
                const long i = find(at, c);
                if (i < 0 || !at.entries[static_cast<std::size_t>(i)].isDict)
                {
                    return nullptr;
                }
                chain.push_back(at.entries[static_cast<std::size_t>(i)].dict.get());
            }
        }
        return settled(*chain.back()) ? chain.back() : nullptr;
    }

    // no `$` left in the dictionary or below
    static bool settled(const Node& node)
    {
        for (const Entry& e : node.entries)
        {
            if (e.opaque || (e.isDict && !settled(*e.dict)))
            {
                return false;
            }
        }
        return true;
    }

    // a copy that shares no sub-dictionary with the original
    static Node cloned(const Node& node)
    {
        Node out;
        for (Entry e : node.entries)
        {
            if (e.dict)
            {
                e.dict = std::make_shared<Node>(cloned(*e.dict));
            }
            out.entries.push_back(std::move(e));
        }
        return out;
    }

    static long find(const Node& node, const std::string& key)
    {
        for (std::size_t i = 0; i < node.entries.size(); ++i)
        {
            if (!node.entries[i].opaque && node.entries[i].key == key)
            {
                return static_cast<long>(i);
            }
        }
        return -1;
    }

    // an entry replaced keeps its place (dictionary.C:653-654) and is tried first among the patterns of a dictionary read
    // in place (dictionary.C:659-663); a copy tries them last listed first (searchOrder)
    static void replace(Node& node, std::size_t i, Entry e)
    {
        node.entries[i] = std::move(e);
        node.entries[i].pushed = pushMark();
        if (node.entries[i].pattern && FoamDict::repeatAppended())
        {
            std::rotate(node.entries.begin() + static_cast<std::ptrdiff_t>(i),
                        node.entries.begin() + static_cast<std::ptrdiff_t>(i) + 1, node.entries.end());
        }
    }

    bool entry(Node& node, Mode mode)
    {
        const Token k = t_[p_++];
        const std::string& w = k.text;
        const bool number = std::isdigit(static_cast<unsigned char>(w[0]))
                         || ((w[0] == '-' || w[0] == '.') && w.size() > 1
                             && (std::isdigit(static_cast<unsigned char>(w[1])) || w[1] == '.'));
        // a list where a keyword belongs (dictionaryListEntry), or punctuation: not followed here
        if (number || w == "{" || w == "(" || w == ")" || w == "[" || w == "]")
        {
            throw ParseError{"`" + w + "` where a keyword belongs"};
        }
        if (w[0] == '$')
        {
            if (at(p_) == "{")
            {
                throw ParseError{"`" + w + " {`, a block named by a `$` reference brae could not expand,"};
            }
            Entry e;
            e.opaque = true;
            const std::string v = value();
            // dictionary::substituteScopedKeyword (dictionary.C:415-444): the named dictionary's entries added here
            const Node* from = (paths_ && v.empty()) ? pathDict(w) : nullptr;
            if (from != nullptr)
            {
                const Node copy = cloned(*from);
                const bool merging = mode == Mode::merge || mode == Mode::overwrite;
                for (const Entry& x : copy.entries)
                {
                    const long i = find(node, x.key);
                    if (i < 0)
                    {
                        node.entries.push_back(x);
                        node.entries.back().pushed = pushMark();
                    }
                    else if (merging && node.entries[static_cast<std::size_t>(i)].isDict && x.isDict)
                    {
                        merge(*node.entries[static_cast<std::size_t>(i)].dict, *x.dict);
                    }
                    else if (merging)
                    {
                        replace(node, static_cast<std::size_t>(i), x);
                    }
                }
                needed_ = true;
                return true;
            }
            e.value = v.empty() ? w : w + " " + v;
            e.pushed = pushMark();
            node.entries.push_back(std::move(e));
            if (opaque_.empty())
            {
                opaque_ = w;
            }
            return true;
        }
        Entry e;
        e.keyText = w;
        e.pattern = w.size() >= 2 && w.front() == '"' && w.back() == '"';
        e.key = e.pattern ? w.substr(1, w.size() - 2) : w;
        e.isDict = at(p_) == "{";
        // an unquoted word ends at a `/` (wordI.H:59-71, ISstream.C:829-846): the keyword is the word before it, and
        // a primitive entry holds the `/` and all after it (ISstream.C:590, entryIO.C:265-379)
        const std::size_t slash = e.pattern ? std::string::npos : w.find('/');
        if (slash != std::string::npos && !dictSlashKeyFlat())
        {
            const std::string word = w.substr(0, slash);
            if (word.empty() || std::count(word.begin(), word.end(), '(') != std::count(word.begin(), word.end(), ')')
                || e.isDict)
            {
                const std::string left = word.empty() ? std::string("no keyword")
                                       : e.isDict ? "a primitive entry `" + word + "` reading the block after it"
                                                  : "the keyword `" + word + "` with an unclosed `(`";
                throw std::runtime_error("brae: " + name_ + ": the keyword `" + w + "`: OpenFOAM's word ends at the "
                                         "`/` (wordI.H:59-71), which leaves " + left
                                         + " (ISstream.C:590, entryIO.C:265-379). Refused.");
            }
            needed_ = true;
            e.slashKey = w;
            e.keyText = word;
            e.key = word;
        }
        // a quoted keyword holding a `/` names an entry by its path (entryIO.C:286-300)
        const bool path = e.pattern && e.key.find('/') != std::string::npos && !dictScopedKeyFlat();
        bool made = false;
        Node& in = path ? scoped(e, made) : node;
        long i = find(in, e.key);
        if (i >= 0)
        {
            needed_ = true;
            // entryIO.C:317-343: the first one kept (protect, and always FoamFile), or a stop (error)
            if (!made && ((!path && e.key == "FoamFile") || mode == Mode::protect))
            {
                if (e.isDict)
                {
                    ++p_;
                    skipDict();
                }
                else
                {
                    value();
                }
                return true;
            }
            // warn, or a scoped path made where its search failed (entryIO.C:381-430): the repeat is read, not added,
            // and the failed add ends this dictionary's read (dictionary.C:700-707)
            if (made || mode == Mode::warn)
            {
                if (e.isDict)
                {
                    ++p_;
                    Node discarded;
                    body(discarded, false);
                }
                else
                {
                    value();
                }
                if (included_ && !dictUnfollowedUnrefused())
                {
                    throw std::runtime_error("brae: " + name_ + ": " + (made ? "a scoped keyword's failed add" :
                                             "#inputMode warn") + " stops the read at the repeated `"
                                             + e.key + "` in a file that #includes another. OpenFOAM's stop ends the "
                                             "read of the file the repeat is in, the including file read on "
                                             "(includeEntry.C:166); brae reads the included text in place, without "
                                             "its bounds. Refused.");
                }
                sayOnce("brae: " + name_ + ": attempt to add entry " + e.key + " which already exists; the first is "
                        "kept and the dictionary read no further, as OpenFOAM does (" + (made ? "a scoped keyword's "
                        "path made where its search failed" : "#inputMode warn") + ")");
                return false;
            }
            if (mode == Mode::error)
            {
                throw std::runtime_error("brae: " + name_ + ": duplicate entry: " + e.key + " (#inputMode error; "
                                         "OpenFOAM stops here, entryIO.C:339-344)");
            }
        }
        if (e.isDict)
        {
            ++p_;
            e.dict = std::make_shared<Node>();
            body(*e.dict, false);
        }
        else
        {
            e.value = value();
            if (!e.slashKey.empty())
            {
                if (e.value.find('{') != std::string::npos)
                {
                    throw std::runtime_error("brae: " + name_ + ": the keyword `" + e.slashKey + "`: OpenFOAM's word "
                                             "ends at the `/` (wordI.H:59-71), and the primitive entry `" + e.key
                                             + "` it leaves reads a block as its value (primitiveEntryIO.C:120-190). "
                                             "Refused.");
                }
                e.value = e.slashKey.substr(e.slashKey.find('/')) + (e.value.empty() ? "" : " " + e.value);
            }
        }
        // a scoped keyword read in the block may have written this entry meanwhile, where OpenFOAM's add then fails
        // (dictionary.C:700-707)
        const long now = find(in, e.key);
        if (i < 0 && now >= 0)
        {
            throw std::runtime_error("brae: " + name_ + ": `" + e.key + "` is written by a scoped keyword inside its own "
                                     "first block, where OpenFOAM's add of the block fails (dictionary.C:700-707). "
                                     "Refused.");
        }
        i = now;
        if (i < 0)
        {
            e.pushed = pushMark();
            in.entries.push_back(std::move(e));
            return true;
        }
        Entry& x = in.entries[static_cast<std::size_t>(i)];
        // the repeat takes the first one's keyword (entryIO.C:313); overwrite clears a sub-dictionary first (:352-359)
        e.keyText = x.keyText;
        e.pattern = x.pattern;
        if (mode == Mode::overwrite && x.isDict)
        {
            x.dict->entries.clear();
        }
        if (x.isDict && e.isDict)
        {
            merge(*x.dict, *e.dict);
        }
        else
        {
            replace(in, static_cast<std::size_t>(i), std::move(e));
        }
        return true;
    }

    // fileName::clean (fileName.C:67-192): repeated and trailing `/` and `/./` dropped, `x/..` dropped where a `/`
    // at or after the first one stands before x, so a leading `x/..` of a relative path is kept
    static std::string cleanPath(std::string str)
    {
        const std::size_t maxLen = str.size();
        std::size_t nChar = 0;
        char prev = 0;
        std::size_t top = std::string::npos;
        for (std::size_t src = 0; src < maxLen; )
        {
            const char c = str[src++];
            if (c == '/' && top == std::string::npos)
            {
                top = src - 1;
            }
            if (prev == '/')
            {
                if (c == '/')
                {
                    continue;
                }
                if (c == '.')
                {
                    if (src >= maxLen)
                    {
                        break;
                    }
                    const char c1 = str[src];
                    if (c1 == '/')
                    {
                        ++src;
                        continue;
                    }
                    if (c1 == '.' && (src + 1 >= maxLen || str[src + 1] == '/'))
                    {
                        std::size_t parent = std::string::npos;
                        if (nChar > 2 && top != std::string::npos
                            && (parent = str.rfind('/', nChar - 2)) != std::string::npos && parent >= top)
                        {
                            nChar = parent + 1;
                            src += 2;
                            continue;
                        }
                        top = nChar + 2;
                    }
                }
            }
            str[nChar++] = prev = c;
        }
        if (nChar > 1 && str[nChar - 1] == '/')
        {
            --nChar;
        }
        str.erase(nChar);
        return str;
    }

    // a scoped keyword's dictionary, `e` given its last word: the path searched literally (dictionarySearch.C:179-260),
    // else cleaned and made, `made` then set (entryIO.C:381-430, dictionarySearch.C:478-560)
    Node& scoped(Entry& e, bool& made)
    {
        needed_ = true;
        const std::string path = e.key;
        const std::string written = e.keyText;
        const auto refuse = [&](const std::string& why) -> std::runtime_error
        {
            return std::runtime_error("brae: " + name_ + ": the scoped keyword `" + written + "` " + why + ". Refused.");
        };
        std::vector<std::string> parts;
        for (std::size_t a = 0; a <= path.size(); )
        {
            const std::size_t b = std::min(path.find('/', a), path.size());
            if (b > a)
            {
                parts.push_back(path.substr(a, b - a));
            }
            a = b + 1;
        }
        // the last word may be quoted, a pattern (entryIO.C:404-416): its escapes read, its quotes dropped (keyType's
        // validate)
        bool quotedLast = false;
        if (!parts.empty() && !dictScopedPatternRefused())
        {
            std::string un;
            for (std::size_t k = 0; k < parts.back().size(); ++k)
            {
                const char ch = parts.back()[k];
                if (ch == '\\' && k + 1 < parts.back().size() && (parts.back()[k + 1] == '"' || parts.back()[k + 1] == '\''))
                {
                    continue;
                }
                un += ch;
            }
            if (!un.empty() && (un[0] == '"' || un[0] == '\''))
            {
                quotedLast = true;
                un.erase(std::remove_if(un.begin(), un.end(), [](char ch) { return ch == '"' || ch == '\''; }), un.end());
                parts.back() = un;
            }
        }
        for (const std::string& c : parts)
        {
            if (c.find_first_of(quotedLast && &c == &parts.back() ? "$#{};" : "\"'\\$#{};") != std::string::npos
                || std::any_of(c.begin(), c.end(), [](char ch) { return std::isspace(static_cast<unsigned char>(ch)); }))
            {
                throw refuse("holds `" + c + "`, a word brae does not follow there");
            }
        }
        if (parts.empty() || parts.back().empty() || (!quotedLast && (parts.back() == "." || parts.back() == "..")))
        {
            throw refuse("names no entry: OpenFOAM's search there fails and the path it then makes has no keyword "
                         "(entryIO.C:381-430)");
        }
        std::vector<Node*> chain(open_.begin(), path[0] == '/' ? open_.begin() + 1 : open_.end());
        const std::string name = parts.back();
        e.keyText = quotedLast ? "\"" + name + "\"" : name;
        e.key = name;
        e.pattern = quotedLast;
        // the search: literal at each level (keyType::LITERAL, entryIO.C:295-298)
        {
            std::vector<Node*> at = chain;
            bool found = true;
            for (std::size_t k = 0; found && k + 1 < parts.size(); ++k)
            {
                const std::string& c = parts[k];
                if (c == "..")
                {
                    if (at.size() < 2)
                    {
                        throw std::runtime_error("brae: " + name_ + ": No parent of current dictionary when searching "
                                                 "for " + path + " at .., where OpenFOAM stops (dictionarySearch.C:"
                                                 "214-228)");
                    }
                    at.pop_back();
                }
                else if (c != ".")
                {
                    const long i = find(*at.back(), c);
                    found = i >= 0 && at.back()->entries[static_cast<std::size_t>(i)].isDict;
                    if (found)
                    {
                        at.push_back(at.back()->entries[static_cast<std::size_t>(i)].dict.get());
                    }
                }
            }
            if (found && find(*at.back(), name) >= 0)
            {
                return *at.back();
            }
        }
        // the path made (dictionarySearch.C:484-560): fileName::path of the cleaned keyword, cleaned again, its words
        // walked with `.` skipped and `..` to the parent
        made = true;
        const std::string full = cleanPath(quotedLast ? path.substr(0, path.rfind('/') + 1) + "x" : path);
        const std::size_t slash = full.rfind('/');
        const std::string dir = cleanPath(slash == std::string::npos ? std::string(".")
                                          : slash == 0 ? std::string("/") : full.substr(0, slash));
        std::vector<std::string> clean;
        for (std::size_t a = 0; a <= dir.size(); )
        {
            const std::size_t b = std::min(dir.find('/', a), dir.size());
            if (b > a)
            {
                clean.push_back(dir.substr(a, b - a));
            }
            a = b + 1;
        }
        for (const std::string& c : clean)
        {
            if (c == ".")
            {
                continue;
            }
            if (c == "..")
            {
                if (chain.size() < 2)
                {
                    throw std::runtime_error("brae: " + name_ + ": No parent for dictionary while searching " + path
                                             + ", where OpenFOAM stops (dictionarySearch.C:515-525)");
                }
                chain.pop_back();
                continue;
            }
            Node& at = *chain.back();
            long i = find(at, c);
            if (i >= 0 && !at.entries[static_cast<std::size_t>(i)].isDict)
            {
                throw std::runtime_error("brae: " + name_ + ": Cannot create sub-dictionary entry '" + c + "' - a "
                                         "non-dictionary entry is in the way, while reading the scoped keyword "
                                         + written + ", where OpenFOAM stops (dictionarySearch.C:540-552)");
            }
            if (i < 0)
            {
                Entry d;
                d.keyText = c;
                d.key = c;
                d.isDict = true;
                d.dict = std::make_shared<Node>();
                d.pushed = pushMark();
                at.entries.push_back(std::move(d));
                i = static_cast<long>(at.entries.size()) - 1;
            }
            chain.push_back(at.entries[static_cast<std::size_t>(i)].dict.get());
        }
        return *chain.back();
    }

    // CONTROL BRAE_CONTROL_DICT_MODES_AS_MERGE=1: every #inputMode and one-entry mode read as merge
    static bool modesAsMerge()
    {
        return dictControl("BRAE_CONTROL_DICT_MODES_AS_MERGE", "every #inputMode and one-entry mode is read as merge");
    }

    bool directive(Node& node)
    {
        const std::string name = t_[p_++].text.substr(1);
        needed_ = true;
        if (name == "inputMode")
        {
            const std::string m = at(p_++);
            if (m == "merge" || m == "default" || modesAsMerge())
            {
                mode_ = Mode::merge;
            }
            else if (m == "overwrite")
            {
                mode_ = Mode::overwrite;
            }
            else if (m == "protect")
            {
                mode_ = Mode::protect;
            }
            else if (m == "warn")
            {
                mode_ = Mode::warn;
            }
            else if (m == "error")
            {
                mode_ = Mode::error;
            }
            else
            {
                sayOnce("brae: " + name_ + ": unsupported inputMode '" + m + "' ... defaulting to 'merge', as OpenFOAM "
                        "does (inputMode.C:126-133)");
                mode_ = Mode::merge;
            }
            return true;
        }
        // the next entry alone under that mode (inputMode.C:148-200); a directive there runs as it would without it,
        // entry::New sending a `#` keyword to its function whatever the mode (entryIO.C:193-212)
        if (name == "default" || name == "merge" || name == "overwrite" || name == "warn" || name == "error")
        {
            // its keyword read past any `;` (entryIO.C:40-54); at the file's end it reads nothing (entryIO.C:162-170)
            const bool semicolon = dictOneEntrySemicolon();
            while (!semicolon && p_ < t_.size() && t_[p_].text == ";")
            {
                ++p_;
            }
            if (p_ >= t_.size())
            {
                return true;
            }
            if (!semicolon && t_[p_].text == "}")
            {
                throw std::runtime_error("brae: " + name_ + ": Unexpected '}' while reading dictionary entry: `#" + name
                                         + "` reads the entry after it, and finds the `}` of its dictionary, where "
                                         "OpenFOAM stops (inputMode.C:139-145, entryIO.C:152-158)");
            }
            if (t_[p_].text.size() > 1 && t_[p_].text[0] == '#' && t_[p_].text[1] != '{'
                && !dictOneEntryDirective())
            {
                return directive(node);
            }
            const Mode m = modesAsMerge() ? Mode::merge
                         : name == "default" ? Mode::protect
                         : name == "merge" ? Mode::merge
                         : name == "overwrite" ? Mode::overwrite
                         : name == "warn" ? Mode::warn
                                          : Mode::error;
            return entry(node, m);
        }
        if (name == "remove")
        {
            remove(node);
            return true;
        }
        if (name == "message")
        {
            // messageDirective.C:62-110: a string, a word or a { block } printed, no entry made
            std::string m;
            if (at(p_) == "{")
            {
                const std::size_t from = t_[p_].end;
                ++p_;
                skipDict();
                m = s_.substr(from, t_[p_ - 1].begin - from);
            }
            else
            {
                m = t_[p_++].text;
                if (m.size() >= 2 && m.front() == '"' && m.back() == '"')
                {
                    m = m.substr(1, m.size() - 2);
                }
            }
            sayOnce(m + " (file: \"" + name_ + "\")");
            return true;
        }
        if (dictDirectiveUnrefused())
        {
            throw AsWritten();
        }
        if (name == "include" || name == "sinclude" || name == "includeIfPresent" || name == "includeEtc"
            || name == "sincludeEtc")
        {
            throw std::runtime_error("brae: " + name_ + ": `#" + name + " " + at(p_) + "`: brae expands an #include "
                                     "whose file name is quoted only, where OpenFOAM reads either (a word or a "
                                     "string, includeEntry.C:146). Refused.");
        }
        throw std::runtime_error("brae: " + name_ + ": `#" + name + "` is a directive OpenFOAM runs while it reads the "
                                 "dictionary (functionEntry.C:105-131); brae does not run it here, so the entries it "
                                 "selects or makes would be read otherwise. Refused.");
    }

    // removeEntry.C:53-90: every entry of this dictionary the word or the quoted pattern (or a list of them) names
    void remove(Node& node)
    {
        std::vector<std::string> keys;
        if (at(p_) == "(")
        {
            ++p_;
            while (at(p_) != ")")
            {
                keys.push_back(t_[p_++].text);
            }
            ++p_;
        }
        else
        {
            keys.push_back(t_[p_++].text);
        }
        for (const std::string& k : keys)
        {
            const bool quoted = k.size() >= 2 && k.front() == '"' && k.back() == '"';
            // OpenFOAM's word ends at the `/` (wordI.H:66): it removes `a` and stops at the `/` (entryIO.C:174-186)
            if (!quoted && k.find('/') != std::string::npos)
            {
                if (dictUnfollowedUnrefused())
                {
                    throw ParseError{"`#remove " + k + "`"};
                }
                throw std::runtime_error("brae: " + name_ + ": `#remove " + k + "`: OpenFOAM reads the word before the "
                                         "`/` (wordI.H:66), removes that entry and stops at the `/` (entryIO.C:174-186). "
                                         "Refused.");
            }
            // a pattern the grammar refuses stops OpenFOAM, and brae with its message (regExpCxx.C:170-176)
            const FoamRegex re = quoted ? compileFoamWordRe(k.substr(1, k.size() - 2)) : FoamRegex();
            auto& es = node.entries;
            es.erase(std::remove_if(es.begin(), es.end(), [&](const Entry& e)
                                    {
                                        return !e.opaque && (quoted ? foamRegexMatch(e.key, re) : e.key == k);
                                    }),
                     es.end());
        }
    }

};

inline bool mergedBlocks(const std::vector<std::string>& bodies, std::string& out)
{
    static const std::string name = "a block written more than once";
    Node all;
    for (const std::string& b : bodies)
    {
        if (b.find_first_of("$#") != std::string::npos)
        {
            return false;
        }
        try
        {
            Reader r(b, name, false);
            const Node n = r.read();
            if (r.repeats())
            {
                return false;
            }
            Reader::merge(all, n);
        }
        catch (...)
        {
            return false;
        }
    }
    out.clear();
    Reader::write(all, out, 0);
    return true;
}

// a dictionary's text as OpenFOAM holds it once read, one entry per keyword, written out (dictionary.C:641-670)
inline bool readOnce(const std::string& body, std::string& out)
{
    return readOnce(body, out, "merge");
}

inline bool readOnce(const std::string& body, std::string& out, const std::string& mode)
{
    static const std::string name = "a substituted dictionary";
    try
    {
        Reader r(body, name, false);
        r.startMode(mode == "protect" ? Mode::protect : mode == "overwrite" ? Mode::overwrite
                    : mode == "warn" ? Mode::warn : mode == "error" ? Mode::error : Mode::merge);
        const Node n = r.read();
        out.clear();
        Reader::write(n, out, 0);
        return true;
    }
    catch (...)
    {
        return false;
    }
}

// the first keyword written twice in one block, or the first directive, found by the braces alone: what a form the
// reader does not follow would leave unresolved
inline std::string repeatOrDirective(const std::vector<Token>& t)
{
    std::vector<std::set<std::string>> seen(1);
    bool atKey = true;
    for (const Token& k : t)
    {
        const std::string& w = k.text;
        if (w == "{" || w == "}" || w == ";")
        {
            if (w == "{")
            {
                seen.emplace_back();
            }
            else if (w == "}" && seen.size() > 1)
            {
                seen.pop_back();
            }
            atKey = true;
            continue;
        }
        if (!atKey)
        {
            continue;
        }
        atKey = false;
        if (w.size() > 1 && w[0] == '#' && w[1] != '{')
        {
            return "holds `" + w + "`";
        }
        const bool quoted = w.size() >= 2 && w.front() == '"' && w.back() == '"';
        const std::string key = quoted ? w.substr(1, w.size() - 2) : w;
        if (w[0] != '$' && !seen.back().insert(key).second)
        {
            return "repeats `" + key + "`";
        }
    }
    return std::string();
}

// CONTROL BRAE_CONTROL_DICT_PARENS_UNTRACKED=1: a `{`, `}` or `;` inside a list `( ... )` read as the dictionary's own,
// as before
inline bool dictParensUntracked()
{
    static const bool on = dictControl("BRAE_CONTROL_DICT_PARENS_UNTRACKED",
                                       "a brace or `;` inside a list is read as the dictionary's");
    return on;
}

// whether the token at `w` is inside a list `( ... )` once read, `depth` its lists open: a list's tokens hold no entry
// (primitiveEntryIO.C:110-145 reads them to the `;` after its `)`)
inline bool insideList(const std::string& w, int& depth)
{
    if (dictParensUntracked())
    {
        return false;
    }
    if (w == "(")
    {
        ++depth;
        return true;
    }
    if (w == ")" && depth > 0)
    {
        --depth;
        return true;
    }
    return depth > 0;
}

// whether `t` repeats a keyword in one block at any depth, or holds a `$` keyword naming a path: what controlDict's
// one-level read (parseDictBody) does not resolve as OpenFOAM does (entryIO.C:220-274, 345-372, dictionary.C:806-848)
inline bool repeatsOrScopedSubstitution(const std::vector<Token>& t)
{
    std::vector<std::set<std::string>> seen(1);
    bool atKey = true;
    int lists = 0;
    for (std::size_t i = 0; i < t.size(); ++i)
    {
        const std::string& w = t[i].text;
        if (insideList(w, lists))
        {
            atKey = false;
            continue;
        }
        if (w == "{" || w == "}" || w == ";")
        {
            if (w == "{")
            {
                seen.emplace_back();
            }
            else if (w == "}" && seen.size() > 1)
            {
                seen.pop_back();
            }
            atKey = true;
            continue;
        }
        if (!atKey)
        {
            continue;
        }
        atKey = false;
        if (w.size() > 1 && w[0] == '#' && w[1] != '{')
        {
            const int n = directiveArgCount(w);
            if (n == 1 && i + 1 < t.size())
            {
                ++i;
                if (t[i].text == "(")
                {
                    while (i + 1 < t.size() && t[i].text != ")")
                    {
                        ++i;
                    }
                }
            }
            atKey = n >= 0;
            continue;
        }
        if (w[0] == '$')
        {
            if (w.find('/') != std::string::npos)
            {
                return true;
            }
            continue;
        }
        const bool quoted = w.size() >= 2 && w.front() == '"' && w.back() == '"';
        if (!seen.back().insert(quoted ? w.substr(1, w.size() - 2) : w).second)
        {
            return true;
        }
    }
    return false;
}

} // namespace dictEntries

// CONTROL BRAE_CONTROL_DICT_BLOCK_TEXT_FIND=1: a block found as the first text holding its name, a sub-dictionary's or
// a longer keyword's alike, and a block's statements split at every `;`, as before
inline bool dictBlockTextFind()
{
    return dictControl("BRAE_CONTROL_DICT_BLOCK_TEXT_FIND", "a dictionary block is the first text holding its name");
}

// The bodies (from `{`, before `}`) of the text's depth-0 blocks keyed `name` as a whole word, as dictionary::csearch
// finds them (dictionarySearch.C:270-300); a quoted `"name"` only where none is bare.
inline std::vector<std::string> topLevelBlocks(const std::string& text, const std::string& name)
{
    std::vector<std::string> out;
    if (dictBlockTextFind())
    {
        for (std::size_t from = 0; from < text.size(); )
        {
            const std::size_t b = text.find(name, from);
            const std::size_t o = b == std::string::npos ? b : text.find('{', b);
            if (o == std::string::npos)
            {
                break;
            }
            int depth = 0;
            std::size_t i = o;
            for (; i < text.size(); ++i)
            {
                if (text[i] == '{')
                {
                    ++depth;
                }
                else if (text[i] == '}' && --depth == 0)
                {
                    break;
                }
            }
            out.push_back(text.substr(o, i - o));
            from = i < text.size() ? i + 1 : text.size();
        }
        return out;
    }
    const std::vector<dictEntries::Token> t = dictEntries::tokens(text);
    std::vector<std::string> quotedOut;
    const std::string quotedName = "\"" + name + "\"";
    std::size_t key = std::string::npos;
    bool atKey = true;
    int depth = 0;
    int lists = 0;
    for (std::size_t i = 0; i < t.size(); ++i)
    {
        const std::string& w = t[i].text;
        if (dictEntries::insideList(w, lists))
        {
            atKey = false;
            continue;
        }
        if (w == "{")
        {
            if (depth == 0 && key != std::string::npos && key + 1 == i
                && (t[key].text == name || t[key].text == quotedName))
            {
                int d = 0;
                std::size_t k = i;
                for (; k < t.size(); ++k)
                {
                    if (t[k].text == "{")
                    {
                        ++d;
                    }
                    else if (t[k].text == "}" && --d == 0)
                    {
                        break;
                    }
                }
                const std::size_t end = k < t.size() ? t[k].begin : text.size();
                (t[key].text == name ? out : quotedOut).push_back(text.substr(t[i].begin, end - t[i].begin));
                i = k;
                key = std::string::npos;
                atKey = true;
                continue;
            }
            ++depth;
            atKey = true;
            continue;
        }
        if (w == "}" || w == ";")
        {
            depth -= (w == "}" && depth > 0) ? 1 : 0;
            atKey = true;
            continue;
        }
        if (!atKey || depth != 0)
        {
            atKey = false;
            continue;
        }
        atKey = false;
        key = i;
        // a directive reads its word or list, then the next entry (inputMode.C:119, removeEntry.C:60)
        if (w.size() > 1 && w[0] == '#' && w[1] != '{')
        {
            const int n = directiveArgCount(w);
            if (n == 1 && i + 1 < t.size())
            {
                ++i;
                if (t[i].text == "(")
                {
                    while (i + 1 < t.size() && t[i].text != ")")
                    {
                        ++i;
                    }
                }
            }
            key = std::string::npos;
            atKey = n >= 0;
        }
    }
    return out.empty() ? quotedOut : out;
}

// CONTROL BRAE_CONTROL_SCHEME_DICT_ENTRY_DROPPED=1: a sub-dictionary in a block left out of its statements, as before
inline bool schemeDictEntryDropped()
{
    return dictControl("BRAE_CONTROL_SCHEME_DICT_ENTRY_DROPPED", "a sub-dictionary in a block is no statement of it");
}

// A block body's statements at its own level, `keyword value` with the value's words joined by single spaces, in the
// order written; a sub-dictionary's value opens with `{` (statementIsDictionary), a statement of one word is none
inline std::vector<std::pair<std::string, std::string>> topLevelStatements(std::string body)
{
    if (!body.empty() && body[0] == '{')
    {
        body.erase(0, 1);
    }
    std::vector<std::string> raws;
    if (dictBlockTextFind())
    {
        for (std::size_t a = 0; a < body.size(); )
        {
            const std::size_t e = body.find(';', a);
            raws.push_back(body.substr(a, e == std::string::npos ? std::string::npos : e - a));
            a = (e == std::string::npos) ? body.size() : e + 1;
        }
    }
    else
    {
        std::string cur;
        int depth = 0;
        bool block = false;
        // a sub-dictionary's text not kept: one with no keyword, or every one under the control
        bool skip = false;
        const bool dropped = schemeDictEntryDropped();
        const bool lists = !dictEntries::dictParensUntracked();
        int paren = 0;
        for (std::size_t i = 0; i < body.size(); ++i)
        {
            const char c = body[i];
            if (c == '"')
            {
                const std::size_t e = quotedStringEnd(body, i);
                if (depth == 0 || !skip)
                {
                    cur.append(body, i, e - i);
                }
                i = e - 1;
                continue;
            }
            // a list's braces and `;` are its tokens (dictEntries::insideList)
            paren += lists && c == '(' ? 1 : lists && c == ')' && paren > 0 ? -1 : 0;
            if (paren > 0 && (c == '{' || c == '}' || c == ';'))
            {
                if (depth == 0 || !skip)
                {
                    cur += c;
                }
                continue;
            }
            if (c == '{')
            {
                // a sub-dictionary where the keyword alone stands before it; after a value's words, braces the
                // primitive entry reads as tokens (`default CrankNicolson ocCoeff { ... };`)
                if (depth == 0)
                {
                    std::istringstream words(cur);
                    int n = 0;
                    for (std::string x; n < 2 && words >> x; ) ++n;
                    block = n < 2;
                    skip = block && (n == 0 || dropped);
                }
                ++depth;
                if (!skip)
                {
                    cur += " { ";
                }
                continue;
            }
            if (c == '}')
            {
                if (depth > 0 && --depth == 0 && block)
                {
                    if (!skip)
                    {
                        raws.push_back(cur + " }");
                    }
                    cur.clear();
                    block = false;
                    skip = false;
                }
                else if (!skip)
                {
                    cur += " } ";
                }
                continue;
            }
            if (depth > 0)
            {
                if (!skip)
                {
                    cur += c;
                }
                continue;
            }
            if (c == ';')
            {
                if (!block)
                {
                    raws.push_back(cur);
                }
                cur.clear();
                block = false;
                continue;
            }
            cur += c;
        }
        if (!block)
        {
            raws.push_back(cur);
        }
    }
    std::vector<std::pair<std::string, std::string>> out;
    for (const std::string& raw : raws)
    {
        std::istringstream in(raw);
        std::vector<std::string> w;
        for (std::string x; in >> x; )
        {
            w.push_back(x);
        }
        if (w.size() < 2)
        {
            continue;
        }
        std::string val;
        for (std::size_t k = 1; k < w.size(); ++k)
        {
            val += (k > 1 ? " " : "") + w[k];
        }
        out.emplace_back(w[0], val);
    }
    return out;
}

// whether a topLevelStatements value is a sub-dictionary's
inline bool statementIsDictionary(const std::string& value)
{
    return value.size() >= 2 && value[0] == '{' && value[1] == ' ';
}

// a scheme OpenFOAM looks up whose entry is a sub-dictionary: it asks the entry for its tokens and a dictionary entry
// stops it (dictionaryEntry.C:70-79)
inline std::runtime_error schemeDictionaryRefusal(const std::string& block, const std::string& keyword)
{
    return std::runtime_error("brae: fvSchemes " + (block.empty() ? std::string() : block + " ") + "`" + keyword
                              + " { ... }` is a sub-dictionary that OpenFOAM looks up for a scheme, and the lookup "
                              "stops: Attempt to return stream of primitives from a dictionary entry: "
                              + keyword + " (dictionaryEntry.C:70-79). Refused.");
}

// whether a dictionary's text #includes another file; a commented one is no directive (expandIncludes reads past it).
// CONTROL BRAE_CONTROL_DICT_COMMENTED_INCLUDE=1: the comments searched too, as before
inline bool hasIncludeDirective(const std::string& raw)
{
    const std::string t = dictControl("BRAE_CONTROL_DICT_COMMENTED_INCLUDE", "a commented `#include` counts as one")
                        ? raw : stripFoamComments(raw);
    return t.find("#include") != std::string::npos || t.find("#sinclude") != std::string::npos;
}

// fvSchemes' and fvSolution's top-level `select`: OpenFOAM looks it up literally and then reads the dictionary it names
// in place of the top level (schemesLookup.C:105-112, read at :174 and :198; solution.C:149-158, read at :208), a block
// there stopping it. brae's readers take the top level: refused by name. CONTROL BRAE_CONTROL_SELECT_UNREAD=1: the
// top level read, as before
inline void refuseSelectedDictionary(const std::string& text, const std::string& name)
{
    if (text.find("select") == std::string::npos
        || dictControl("BRAE_CONTROL_SELECT_UNREAD", "fvSchemes' and fvSolution's `select` is not read"))
    {
        return;
    }
    const std::vector<dictEntries::Token> t = dictEntries::tokens(stripFoamComments(text));
    int depth = 0;
    bool atKey = true;
    for (std::size_t i = 0; i < t.size(); ++i)
    {
        const std::string& w = t[i].text;
        if (w == "{" || w == "}" || w == ";")
        {
            depth += w == "{" ? 1 : w == "}" ? -1 : 0;
            atKey = true;
            continue;
        }
        if (w == "(" || w == ")" || w == "[" || w == "]")
        {
            atKey = false;
            continue;
        }
        if (!atKey)
        {
            continue;
        }
        atKey = false;
        if (depth == 0 && (w == "select" || w == "\"select\""))
        {
            const std::string what = i + 1 < t.size() && t[i + 1].text == "{" ? std::string("a block")
                                   : i + 1 < t.size() ? "`" + t[i + 1].text + "`" : std::string("nothing");
            // the file's own name, as the solvers' start-up check names it (refuseSelectedDictionaries)
            const std::string file = name.substr(name.find_last_of('/') == std::string::npos ? 0
                                                                                              : name.find_last_of('/') + 1);
            const std::string named = i + 1 < t.size() && t[i + 1].text != "{" ? t[i + 1].text : std::string();
            throw std::runtime_error("brae: " + name + ": the top level's `select` names " + what + ". OpenFOAM "
                                     "looks `select` up and reads the dictionary it names in place of the top level "
                                     "(schemesLookup.C:105-112, solution.C:149-158), and stops on anything else; brae "
                                     "reads the top level. Refused: system/" + file + " has `select " + named + "`: "
                                     "OpenFOAM then reads " + file + " from its `" + named + "` sub-dictionary.");
        }
    }
}

// The text of a dictionary file with its repeated keywords and its #inputMode, #default, #merge, #overwrite, #warn,
// #error and #remove directives resolved as OpenFOAM reads them; `included`: it holds an #include read in place
inline std::string resolveDictEntriesRead(const std::string& text, const std::string& name, bool included);
inline std::string resolveDictEntries(const std::string& text, const std::string& name, bool included = false)
{
    const std::string out = resolveDictEntriesRead(text, name, included);
    refuseSelectedDictionary(out, name);
    return out;
}
inline std::string resolveDictEntriesRead(const std::string& text, const std::string& name, bool included)
{
    if (dictEntriesAsWritten())
    {
        return text;
    }
    try
    {
        return dictEntries::Reader(text, name, included).resolve();
    }
    catch (const dictEntries::AsWritten&)
    {
        return text;
    }
    catch (const dictEntries::ParseError& e)
    {
        const std::string why = dictEntries::repeatOrDirective(dictEntries::tokens(text));
        if (dictUnfollowedUnrefused())
        {
            return text;
        }
        // read as written, `${../a}` became a block `$` (entryIO.C:220-262 expands it where it is read)
        if (why.empty() && e.opaque)
        {
            throw std::runtime_error("brae: " + name + ": " + e.what + " would be read as written; OpenFOAM expands "
                                     "it where it reads it (entryIO.C:220-262). Refused.");
        }
        if (why.empty())
        {
            return text;
        }
        throw std::runtime_error("brae: " + name + ": " + e.what + " is a form brae's reading of the file's entries does "
                                 "not follow, and the file " + why + ", which OpenFOAM resolves as it reads "
                                 "(entryIO.C:301-380); read as written, its entries would not be OpenFOAM's. Refused.");
    }
}

// the dictionaries whose repeats are resolved before any reader sees them: fvSchemes and fvSolution
inline bool isFvDictionaryFile(const std::string& path)
{
    const std::size_t s = path.find_last_of('/');
    const std::string base = (s == std::string::npos) ? path : path.substr(s + 1);
    return base == "fvSchemes" || base == "fvSolution";
}

// system/controlDict, whose #inputMode, #remove and one-entry modes are run as OpenFOAM reads them (entryIO.C:193-212)
inline bool isControlDictFile(const std::string& path)
{
    const std::size_t s = path.find_last_of('/');
    return path.substr(s == std::string::npos ? 0 : s + 1) == "controlDict";
}

// CONTROL BRAE_CONTROL_DICT_CONTROL_DIRECTIVES_READ=1: controlDict's #inputMode, #remove and one-entry modes read as
// entries, as before
inline bool dictControlDirectivesRead()
{
    return dictControl("BRAE_CONTROL_DICT_CONTROL_DIRECTIVES_READ",
                       "controlDict's #inputMode, #remove and one-entry modes are read as entries");
}

inline const std::regex& entryDirective()
{
    static const std::regex re("(^|[\\s{};])#(remove|inputMode|default|merge|overwrite|warn|error)\\b");
    return re;
}

// CONTROL BRAE_CONTROL_DICT_INLINE_REFUSED=1: controlDict's `${{ expr }}` refused, as before
inline bool dictInlineRefused()
{
    return dictControl("BRAE_CONTROL_DICT_INLINE_REFUSED", "controlDict's `${{ expr }}` is refused");
}

// controlDict's `${{ expr }}` outside strings and comments, as the `#eval` it is to OpenFOAM (ISstream.C:246-320,
// primitiveEntryIO.C:58-76, evalEntry.C:88-105)
inline std::string controlInlineExpressions(const std::string& text)
{
    if (text.find("${{") == std::string::npos || dictInlineRefused())
    {
        return text;
    }
    std::string out;
    out.reserve(text.size());
    for (std::size_t i = 0; i < text.size(); )
    {
        const char c = text[i];
        const char d = i + 1 < text.size() ? text[i + 1] : '\0';
        std::size_t e = i;
        if (c == '"')
        {
            e = quotedStringEnd(text, i);
        }
        else if (c == '/' && d == '/')
        {
            e = text.find('\n', i);
        }
        else if (c == '/' && d == '*')
        {
            e = text.find("*/", i + 2);
            e = e == std::string::npos ? e : e + 2;
        }
        else if (c == '#' && d == '{')
        {
            e = text.find("#}", i + 2);
            e = e == std::string::npos ? e : e + 2;
        }
        else if (c == '$' && d == '{' && i + 2 < text.size() && text[i + 2] == '{')
        {
            int depth = 0;
            std::size_t j = i + 1;
            for (; j < text.size(); ++j)
            {
                if (text[j] == '{')
                {
                    ++depth;
                }
                else if (text[j] == '}' && --depth == 0)
                {
                    break;
                }
            }
            if (j < text.size() && text[j - 1] == '}')
            {
                out += "#eval #{" + text.substr(i + 3, j - 1 - (i + 3)) + "#}";
                i = j + 1;
                continue;
            }
        }
        if (e == i)
        {
            out += c;
            ++i;
            continue;
        }
        e = std::min(e, text.size());
        out.append(text, i, e - i);
        i = e;
    }
    return out;
}

// CONTROL BRAE_CONTROL_DICT_REMOVE_REF_BROAD=1: any `$` after a #remove in controlDict refused, as before
inline bool dictRemoveRefBroad()
{
    return dictControl("BRAE_CONTROL_DICT_REMOVE_REF_BROAD", "any `$` after a #remove in controlDict is refused");
}

// CONTROL BRAE_CONTROL_DICT_CONTROL_SCOPED_UNREAD=1: controlDict's `a/b` keywords left where they stand, its entries
// read as written, as before
inline bool dictControlScopedUnread()
{
    return dictControl("BRAE_CONTROL_DICT_CONTROL_SCOPED_UNREAD",
                       "controlDict's keywords holding a `/` are left as written");
}

namespace dictEntries
{
// the keywords of `t` holding a `/`, quoted or not, a directive's and a `$` reference's aside
inline std::vector<std::string> slashKeywords(const std::vector<Token>& t)
{
    std::vector<std::string> out;
    bool atKey = true;
    for (std::size_t i = 0; i < t.size(); ++i)
    {
        const std::string& w = t[i].text;
        if (w == "{" || w == "}" || w == ";")
        {
            atKey = true;
            continue;
        }
        if (!atKey)
        {
            continue;
        }
        atKey = false;
        if (w[0] == '#' && w.size() > 1 && w[1] != '{')
        {
            // a directive reads its word or list, then the next entry (inputMode.C:119, removeEntry.C:60)
            const int n = directiveArgCount(w);
            if (n == 1 && i + 1 < t.size())
            {
                ++i;
                if (t[i].text == "(")
                {
                    while (i + 1 < t.size() && t[i].text != ")")
                    {
                        ++i;
                    }
                }
            }
            atKey = n >= 0;
            continue;
        }
        if (w[0] != '$' && w.find('/') != std::string::npos)
        {
            out.push_back(w);
        }
    }
    return out;
}

// the `$` references after `from` in `t` (comments stripped), strings and verbatim blocks aside: each one's words, its
// `${ }`, `/`, `.`, `:` and `^` taken off
struct Reference
{
    std::size_t at;
    std::string text;                  // as written
    std::vector<std::string> words;
};

inline std::vector<Reference> referencesAfter(const std::string& t, std::size_t from)
{
    std::vector<Reference> out;
    for (std::size_t i = from; i < t.size(); )
    {
        if (t[i] == '"')
        {
            i = quotedStringEnd(t, i);
            continue;
        }
        if (t[i] != '$')
        {
            ++i;
            continue;
        }
        std::size_t j = i + 1;
        if (j < t.size() && t[j] == '{')
        {
            int depth = 0;
            for (; j < t.size(); ++j)
            {
                if (t[j] == '{')
                {
                    ++depth;
                }
                else if (t[j] == '}' && --depth == 0)
                {
                    ++j;
                    break;
                }
            }
        }
        else
        {
            // validVariableChar: a word's characters and `/` (ISstream.C:54-57)
            while (j < t.size() && !std::isspace(static_cast<unsigned char>(t[j])) && t[j] != '"' && t[j] != '\''
                   && t[j] != ';' && t[j] != '{' && t[j] != '}')
            {
                ++j;
            }
        }
        const std::string ref = t.substr(i, j - i);
        std::vector<std::string> words;
        std::string w;
        for (const char c : ref)
        {
            if (c == '$' || c == '{' || c == '}' || c == '/' || c == '.' || c == ':' || c == '^')
            {
                if (!w.empty())
                {
                    words.push_back(w);
                }
                w.clear();
            }
            else
            {
                w += c;
            }
        }
        if (!w.empty())
        {
            words.push_back(w);
        }
        out.push_back({i, ref, words});
        i = std::max(j, i + 1);
    }
    return out;
}

// the names and quoted patterns each #remove in `t` reads (removeEntry.C:60), each with where its #remove stands
inline std::vector<std::pair<std::size_t, std::string>> removedNames(const std::string& t)
{
    std::vector<std::pair<std::size_t, std::string>> names;
    const std::vector<Token> k = tokens(t);
    for (std::size_t i = 0; i + 1 < k.size(); ++i)
    {
        if (k[i].text != "#remove")
        {
            continue;
        }
        std::size_t j = i + 1;
        if (k[j].text == "(")
        {
            for (++j; j < k.size() && k[j].text != ")"; ++j)
            {
                names.emplace_back(k[i].begin, k[j].text);
            }
        }
        else
        {
            names.emplace_back(k[i].begin, k[j].text);
        }
    }
    return names;
}
} // namespace dictEntries

// controlDict's `$` where OpenFOAM reads it otherwise than brae's substitution first: under a mode other than merge,
// naming an entry a #remove took away, or one a `a/b` keyword writes. Refused by name
inline void refuseControlDictForms(const std::string& text, const std::string& path)
{
    const std::string t = stripFoamComments(text);
    // OpenFOAM keeps one branch of a conditional (ifeqEntry.C:280-420, ifEntry.C:75-127), brae neither.
    // CONTROL BRAE_CONTROL_DICT_CONTROL_CONDITIONAL_UNREFUSED=1: read past, as before
    if (t.find('#') != std::string::npos
        && !dictControl("BRAE_CONTROL_DICT_CONTROL_CONDITIONAL_UNREFUSED", "controlDict's #if and #ifeq are read past"))
    {
        static const std::set<std::string> conditional = {"#if", "#ifeq", "#else", "#elif", "#endif"};
        for (const dictEntries::Token& k : dictEntries::tokens(t))
        {
            if (conditional.count(k.text))
            {
                throw std::runtime_error("brae: " + path + ": `" + k.text + "` is a conditional OpenFOAM runs while "
                                         "it reads the file, keeping one branch's entries (ifeqEntry.C:280-420, "
                                         "ifEntry.C:75-127); brae's reading of controlDict keeps neither. Refused.");
            }
        }
    }
    std::size_t inl = t.find("${{");
    // one inside a string is text (ISstream.C:909-990)
    for (std::size_t i = 0; inl != std::string::npos && i < inl; )
    {
        i = t[i] == '"' ? quotedStringEnd(t, i) : i + 1;
        if (i > inl)
        {
            inl = t.find("${{", i);
        }
    }
    if (inl != std::string::npos && !dictUnfollowedUnrefused())
    {
        const std::size_t e = t.find("}}", inl);
        throw std::runtime_error("brae: " + path + ": `" + t.substr(inl, e == std::string::npos ? 3 : e + 2 - inl)
                                 + "` is an inline expression, which OpenFOAM evaluates where it reads the entry "
                                 "(primitiveEntryIO.C:58-76, evalEntry.C:88-105); brae does not evaluate it here. "
                                 "Refused.");
    }
    if (dictControlDirectivesRead() || dictUnfollowedUnrefused())
    {
        return;
    }
    const auto refuse = [&](const std::string& what)
    {
        throw std::runtime_error("brae: " + path + ": the file holds " + what + ", which OpenFOAM reads as it reads "
                                 "the file (dictionary.C:428-436, entryIO.C:265-379, removeEntry.C:54-87); brae "
                                 "substitutes first. Refused.");
    };
    if (t.find('/') != std::string::npos && t.find('$') != std::string::npos && !dictControlScopedUnread())
    {
        for (const std::string& scoped : dictEntries::slashKeywords(dictEntries::tokens(t)))
        {
            std::set<std::string> written;
            std::string w;
            for (const char c : scoped + "/")
            {
                if (c == '/' || c == '"' || c == '.')
                {
                    if (!w.empty())
                    {
                        written.insert(w);
                    }
                    w.clear();
                }
                else
                {
                    w += c;
                }
            }
            const std::size_t at = t.find(scoped);
            for (const auto& r : dictEntries::referencesAfter(t, at == std::string::npos ? 0 : at))
            {
                for (const std::string& x : r.words)
                {
                    if (written.count(x))
                    {
                        refuse("a `$` reference `" + r.text + "` to what the keyword `" + scoped + "` writes");
                    }
                }
            }
        }
    }
    if (!std::regex_search(t, entryDirective()))
    {
        return;
    }
    static const std::regex other("#inputMode\\s+(overwrite|protect|warn|error)\\b"
                                  "|(^|[\\s{};])#(default|merge|overwrite|warn|error)\\b");
    static const std::regex keyword("(^|[{};\\n])[ \\t]*\\$");
    if (std::regex_search(t, other) && std::regex_search(t, keyword))
    {
        refuse("a `$` substitution and an input mode other than merge");
    }
    const auto names = dictEntries::removedNames(t);
    if (names.empty())
    {
        return;
    }
    if (dictRemoveRefBroad())
    {
        if (t.find('$', names.front().first) != std::string::npos)
        {
            refuse("a `$` substitution after a #remove");
        }
        return;
    }
    for (const auto& r : dictEntries::referencesAfter(t, names.front().first))
    {
        for (const auto& [at, n] : names)
        {
            if (at > r.at)
            {
                continue;
            }
            const bool quoted = n.size() >= 2 && n.front() == '"' && n.back() == '"';
            FoamRegex re;
            if (quoted)
            {
                try
                {
                    re = compileFoamWordRe(n.substr(1, n.size() - 2));
                }
                catch (...)
                {
                    refuse("a `$` reference `" + r.text + "` after `#remove " + n + "`, a pattern brae cannot compile");
                }
            }
            for (const std::string& x : r.words)
            {
                if (quoted ? foamRegexMatch(x, re) : x == n)
                {
                    refuse("a `$` reference `" + r.text + "` after `#remove " + n + "`, which names it");
                }
            }
        }
    }
}

// CONTROL BRAE_CONTROL_DICT_CONTROL_REPEATS_UNREAD=1: controlDict's repeated keywords and `$` keywords naming a path read
// by the one-level merge, as before
inline bool dictControlRepeatsUnread()
{
    return dictControl("BRAE_CONTROL_DICT_CONTROL_REPEATS_UNREAD",
                       "controlDict's repeated keywords and `$` keywords naming a path are read by the one-level merge");
}

// controlDict's entries as OpenFOAM holds them once read, where it holds an entry directive, a keyword holding a `/`, a
// keyword written twice in one block at any depth, or a `$` keyword naming a path
inline std::string resolveControlDictEntries(const std::string& text, const std::string& name, bool included)
{
    if (dictControlDirectivesRead())
    {
        return text;
    }
    const std::vector<dictEntries::Token> t = dictEntries::tokens(text);
    const bool slash = !dictControlScopedUnread() && text.find('/') != std::string::npos
                    && !dictEntries::slashKeywords(t).empty();
    if (!std::regex_search(text, entryDirective()) && !slash
        && (dictControlRepeatsUnread() || !dictEntries::repeatsOrScopedSubstitution(t)))
    {
        return text;
    }
    try
    {
        return dictEntries::Reader(text, name, included, true).resolve();
    }
    catch (const dictEntries::AsWritten&)
    {
        return text;
    }
    catch (const dictEntries::ParseError& e)
    {
        if (dictUnfollowedUnrefused())
        {
            return text;
        }
        throw std::runtime_error("brae: " + name + ": " + e.what + " is a form brae's reading of the file's entries does "
                                 "not follow, and the file holds an #inputMode, #remove, one-entry mode, a keyword "
                                 "holding a `/` or written twice, or a `$` keyword naming a path, which OpenFOAM resolves "
                                 "as it reads (entryIO.C:193-379); read as written, its entries would not be OpenFOAM's. "
                                 "Refused.");
    }
}

// `resolved` false: fvSchemes and fvSolution with their #include and `$` read, their entries left as written
inline std::string readFileExpanded(const std::string& path, bool resolved = true)
{
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    if (!isFvDictionaryFile(path) || dictEntriesAsWritten())
    {
        return expandDictVariables(ss.str());
    }
    // an #include is read where it stands (includeEntry.C:130-187), its entries then resolved with the file's own
    const std::string raw = ss.str();
    const std::string text = expandDictVariables(expandDictIncludes(raw, path), path);
    if (!resolved)
    {
        refuseSelectedDictionary(text, path);
    }
    return resolved ? resolveDictEntries(text, path, hasIncludeDirective(raw)) : text;
}

// A gate's control: whether the variable is set, said once on stdout when it is
inline bool schemeControlOn(
    const char* name,
    const char* what)
{
    if (std::getenv(name) == nullptr)
    {
        return false;
    }
    static std::set<std::string> said;
    if (said.insert(name).second)
    {
        std::printf("CONTROL %s INJECTED: %s\n", name, what);
        std::fflush(stdout);
    }
    return true;
}

// fvSchemes as OpenFOAM holds it once read: its repeated blocks merged with its other entries by readFileExpanded
// (dictEntries::Reader, entryIO.C:301-380, dictionary.C:806-848)
inline std::string readFvSchemesMerged(const std::string& path)
{
    // CONTROL BRAE_CONTROL_SCHEME_FIRST_BLOCK_ONLY=1: repeated blocks left apart, each reader taking the first
    const bool firstOnly = schemeControlOn("BRAE_CONTROL_SCHEME_FIRST_BLOCK_ONLY", "repeated fvSchemes blocks are not "
                                           "merged; a reader takes the first block of a name alone");
    return readFileExpanded(path, !firstOnly);
}

} // namespace brae
