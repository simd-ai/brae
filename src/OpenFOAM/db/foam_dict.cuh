#pragma once
// Minimal OpenFOAM dictionary reader. Parses a foam dict file (FoamFile header already stripped by
// TokenStream) into a nested key/value tree, with OpenFOAM's regex-keyword lookup semantics:
// a literal match wins; otherwise the LAST regex key that matches is used (mirrors
// Foam::dictionary::lookupEntry handling of wildcard keywords like "(k|epsilon)" and ".*").
// Sufficient for reading controlDict / fvSolution / transportProperties / turbulenceProperties.
#include "foam_token_reader.cuh"
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <stdexcept>
#include <utility>
#include <vector>

namespace brae {

// Compile an OpenFOAM keyType pattern to std::regex. OF patterns are POSIX-extended with an optional inline
// case-insensitive prefix "(?i)" (e.g. "(?i).*walls"); std::regex (ECMAScript) does not honour inline flags, so
// we strip the prefix and set std::regex::icase explicitly. Used everywhere a dict/boundary key may be a wildcard.
inline std::regex compileFoamRegex(const std::string& pat)
{
    auto flags = std::regex::ECMAScript;
    std::string p = pat;
    if (p.size() >= 4 && p.compare(0, 4, "(?i)") == 0)
    {
        flags |= std::regex::icase;
        p.erase(0, 4);
    }
    return std::regex(p, flags);
}

// Constraint patch types: their boundary field is determined by the mesh patch type itself (OF auto-selects the
// matching constraint fvPatchField), so a field file may omit them, exactly what #includeEtc setConstraintTypes
// provides as defaults. cf synthesises the entry from the patch type when no boundaryField entry is present.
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

    // Every key this dict was ever ASKED for. The point is the complement: a key that is in the file but
    // never in here is an input brae read off disk and then ignored -- the single failure mode that has
    // produced almost every defect in this project (present, parsed, never applied). Recorded on the
    // lookup path itself so it cannot drift from what the code actually consumes; `mutable` because
    // asking a question about a dict is logically const.
    mutable std::set<std::string> queried;

    const FoamDict* subDict(const std::string& key) const
    {
        queried.insert(key);
        for (const auto& s : subs)
            if (s.first == key) return &s.second;          // literal wins (duplicates were merged at parse)
        const FoamDict* hit = nullptr;
        for (const auto& s : subs)                                              // else last regex match
        {
            if (s.first == key) continue;
            try
            {
                if (std::regex_match(key, compileFoamRegex(s.first))) { hit = &s.second; queried.insert(s.first); }
            }
            catch (...) {}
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
        for (const auto& l : leaves)                                                // else last regex match
        {
            if (l.first == name) continue;
            try
            {
                // A regex key that MATCHED counts as consumed -- `"(k|omega|e)" 1e-4` is one entry
                // answering three questions, and reporting it unread would be noise, not a gap.
                if (std::regex_match(name, compileFoamRegex(l.first))) { hit = &l.second; queried.insert(l.first); }
            }
            catch (...) {}
        }
        return hit;
    }
    bool found(const std::string& name) const { return find(name) != nullptr; }

    // Value extraction: scalar/int is the LAST value token (handles `key [dims] value`); word is first.
    scalar scalarOr(const std::string& name, scalar def) const
    {
        const auto* v = find(name);
        return (v && !v->empty()) ? foamReadScalar(v->back()) : def;
    }
    int intOr(const std::string& name, int def) const
    {
        const auto* v = find(name);
        return (v && !v->empty()) ? std::stoi(v->back()) : def;
    }
    std::string wordOr(const std::string& name, const std::string& def) const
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
        const auto* v = find(name);
        if (!v || v->empty()) return def;
        const std::string& w = v->front();
        if (w == "false" || w == "no" || w == "off" || w == "none" || w == "0" || w == "f" || w == "n")
        {
            return false;
        }
        if (w == "true" || w == "yes" || w == "on" || w == "any" || w == "1" || w == "t" || w == "y")
        {
            return true;
        }
        // a label token is bool(label) (Switch.C:233-236)
        // CONTROL BRAE_CONTROL_SWITCH_LABEL_UNKNOWN=1: a label other than 0 and 1 is an unknown switch
        const std::size_t s0 = (w[0] == '-' || w[0] == '+') ? 1 : 0;
        if (w.size() > s0 && w.find_first_not_of("0123456789", s0) == std::string::npos)
        {
            static const bool unknown = [] {
                const bool c = std::getenv("BRAE_CONTROL_SWITCH_LABEL_UNKNOWN") != nullptr;
                if (c) std::printf("CONTROL BRAE_CONTROL_SWITCH_LABEL_UNKNOWN INJECTED: a label switch is unknown\n");
                return c;
            }();
            if (!unknown) return w.find_first_not_of("0", s0) != std::string::npos;
        }
        throw std::runtime_error("Unknown switch " + w + " for entry `" + name + "`");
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
    std::vector<scalar> scalarListOr(const std::string& name, const std::vector<scalar>& def) const
    {
        const auto* t = find(name);
        if (!t) return def;
        std::string joined;
        for (const auto& s : listBody(*t)) joined += " " + s;
        static const std::regex re(R"([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)");
        std::vector<scalar> v;
        for (std::sregex_iterator it(joined.begin(), joined.end(), re), e; it != e; ++it) v.push_back(foamReadScalar(it->str()));
        return v.empty() ? def : v;
    }
    std::vector<std::string> wordListOr(const std::string& name, const std::vector<std::string>& def) const
    {
        const auto* t = find(name);
        if (!t) return def;
        std::vector<std::string> out;
        for (const auto& s : listBody(*t))
        {
            std::string w;
            for (char ch : s) if (ch != '(' && ch != ')') w += ch;
            if (!w.empty()) out.push_back(w);
        }
        return out.empty() ? def : out;
    }
};

// Parse a dict body from the token cursor. `top` = file top level (read to EOF); else read to '}'.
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
                FoamDict* existing = nullptr;
                for (auto& sd : d.subs)
                    if (sd.first == key) existing = &sd.second;
                if (!existing)
                {
                    d.subs.emplace_back(key, std::move(body));
                }
                else
                {
                    for (auto& l : body.leaves)
                    {
                        bool replaced = false;
                        for (auto& e : existing->leaves)
                            if (e.first == l.first) { e.second = l.second; replaced = true; break; }
                        if (!replaced) existing->leaves.push_back(l);
                        // the mark follows the value that won
                        existing->uniformLists.erase(l.first);
                        if (body.uniformLists.count(l.first))
                        {
                            existing->uniformLists.insert(l.first);
                        }
                    }
                    for (auto& sb : body.subs)
                    {
                        bool replaced = false;
                        for (auto& e : existing->subs)
                            if (e.first == sb.first) { e.second = sb.second; replaced = true; break; }
                        if (!replaced) existing->subs.push_back(sb);
                    }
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
                vals.push_back(ts.next());
            }
            if (uniformList)
            {
                d.uniformLists.insert(key);
            }
            else
            {
                d.uniformLists.erase(key);
            }
            // an unclosed `(` has taken the rest of the file: OpenFOAM refuses the entry, and so does brae, by name, rather
            // than read the entries after it as this one's value
            if (parens > 0)
            {
                throw std::runtime_error("brae: dictionary entry '" + key + "' opens a list `(` that is not closed");
            }
            if (!ts.eof() && ts.peek() == ";") ts.next();
            d.leaves.emplace_back(key, std::move(vals));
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
    return parseDictBody(ts, true);
}

// OpenFOAM dictionary $variable expansion (db/dictionary expandVariable): e.g. fvSchemes
//   turbulence       bounded Gauss limitedLinear 1;
//   div(phi,k)       $turbulence;
// Strips //... and /*...*/ comments, builds a map of simple "name value... ;" entries (name = plain identifier,
// value not a sub-dict), then substitutes $name / ${name} in the text with that value (a few passes for nesting).
// Faithful to expandVariable for the sibling/ancestor (non-scoped) case used in fvSchemes; preserves newlines so a
// downstream per-line scan is unaffected. Scoped $:abs / $..parent forms are not handled (unused in fvSchemes).
inline std::string expandDictVariables(const std::string& rawIn)
{
    // 1. strip comments
    std::string raw;
    raw.reserve(rawIn.size());
    for (std::size_t i = 0; i < rawIn.size(); )
    {
        if (rawIn[i] == '/' && i + 1 < rawIn.size() && rawIn[i + 1] == '/')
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
    // 2. tokenize with { } ; as separate tokens (parens stay inside their token, e.g. div(phi,U))
    std::string padded;
    padded.reserve(raw.size() * 2);
    for (std::size_t i = 0; i < raw.size(); ++i)
    {
        const char c = raw[i];
        // `${name}` is ONE token, a reference, and not a block named `$` holding an empty `name`. Read
        // that way it defined `name` as nothing, and the flat map then expanded every later `$name` to
        // nothing: blockMesh/pipe's four `${__edgeSlipDisplacement};` patch entries expanded empty.
        // `${{ expr }}` is an inline #eval and keeps the padding.
        if (c == '$' && i + 1 < raw.size() && raw[i + 1] == '{')
        {
            const std::size_t close = raw.find_first_of("{}; \t\n", i + 2);
            if (close != std::string::npos && close > i + 2 && raw[close] == '}')
            {
                padded += raw.substr(i, close + 1 - i);
                i = close;
                continue;
            }
        }
        if (c == '{' || c == '}' || c == ';') { padded += ' '; padded += c; padded += ' '; }
        else padded += c;
    }
    std::vector<std::string> toks;
    {
        std::istringstream is(padded);
        std::string t;
        while (is >> t) toks.push_back(t);
    }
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
    std::map<std::string, std::string> scoped;
    std::vector<std::string> path;          // the enclosing block names, innermost last
    auto record = [&](const std::string& name, const std::string& val)
    {
        vars[name] = val;
        std::string full;
        for (const std::string& p : path) { full += p; full += '/'; }
        full += name;
        scoped[full] = val;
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
    };
    std::vector<PatternDef> patternDefs;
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
    auto recordPattern = [&](const std::string& key, const std::string& val)
    {
        patternDefs.push_back(PatternDef{scopeOf(path, path.size()), key.substr(1, key.size() - 2), val});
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
            if (isIdent(tk)) record(tk, val);
            else if (isQuoted(tk)) recordPattern(tk, val);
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
        for (; j < toks.size() && toks[j] != ";" && toks[j] != "}"; ++j)
        {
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
        else if (isQuoted(tk)) recordPattern(tk, val);
        i = j;
        atKey = true;
    }
    // 4. substitute $name / ${name} in the (comment-stripped) text, preserving newlines; a few passes for nesting
    std::string text = raw;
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
        std::map<std::pair<std::string, std::string>, std::size_t> patternSeenCount;
        // a quoted key that opened a leaf entry, until that entry's ';'
        std::string pendingPattern;
        for (std::size_t i = 0; i < text.size(); )
        {
            if (text[i] == '{')
            {
                useScope.push_back(lastWord);
                lastWord.clear();
                pendingPattern.clear();
                atEntry = true;
                out += text[i++];
                blockOpen.push_back(out.size());
                continue;
            }
            if (text[i] == '}')
            {
                if (!useScope.empty())
                {
                    const std::string closed = useScope.back();
                    useScope.pop_back();
                    const std::size_t open = blockOpen.empty() ? out.size() : blockOpen.back();
                    if (!blockOpen.empty())
                    {
                        blockOpen.pop_back();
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
                pendingPattern.clear();
                atEntry = true;
                out += text[i++];
                continue;
            }
            if (text[i] == ';')
            {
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
                if (atEntry && isQuoted(lastWord))
                {
                    pendingPattern = lastWord;
                }
                atEntry = false;
                continue;
            }
            {
                std::size_t j = i + 1;
                bool brace = false;
                if (j < text.size() && text[j] == '{') { brace = true; ++j; }
                // OF's SCOPED reference: `${/name}` is "name at the FILE's root scope", and a case does
                // reach for it -- LES/planeChannel writes
                //     timeStart  #eval #{ 1.0/3.0 * ${/endTime} #};
                // in a functionObject, referring up to controlDict's own endTime. brae's variable map is
                // flat (every entry, whatever its depth, under its own name), so a root-scoped lookup is
                // the same lookup with the leading '/' removed. Leading `:` is OF's older spelling of the
                // same thing. NOT handled: `..` parent-relative and multi-level `a/b/c` paths, which
                // would need a real scope tree -- they fall through unexpanded and are refused downstream
                // rather than resolved to the wrong entry.
                while (j < text.size() && (text[j] == '/' || text[j] == ':')) ++j;
                const std::size_t s = j;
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
                // `${a/b}` and every other braced form this does not resolve stays as it is. Looking up
                // `a` alone left `/b}` behind: sphereDrop's `${/__blockMeshDict/sphereCentreHeight}`
                // expanded to `#include "<system>/blockMeshDict"/sphereCentreHeight}`.
                if (brace && !name.empty() && (j >= text.size() || text[j] != '}'))
                {
                    const std::size_t close = text.find('}', j);
                    const std::size_t end = (close == std::string::npos) ? text.size() : close + 1;
                    out += text.substr(i, end - i);
                    i = end;
                    lastWord.clear();
                    atEntry = false;
                    continue;
                }
                if (brace) ++j;
                const std::string* hit = nullptr;
                const bool keyword = atEntry;
                atEntry = false;
                if (!name.empty() && keyword)
                {
                    // A KEYWORD: dictionary::csearch, level by level from the current dictionary out --
                    // the literal key there, then that level's patterns, the latest first (patterns_ is
                    // pushed to the front), and only then the parent. The root is a level too.
                    for (std::size_t depth = useScope.size() + 1; depth > 0 && !hit; --depth)
                    {
                        const std::string sc = scopeOf(useScope, depth - 1);
                        const auto sit = scoped.find(sc.empty() ? name : sc + '/' + name);
                        if (sit != scoped.end())
                        {
                            hit = &sit->second;
                            break;
                        }
                        for (auto pit = patternDefs.rbegin(); pit != patternDefs.rend() && !hit; ++pit)
                        {
                            if (pit->scope != sc) continue;
                            if (!seenPatterns.count({sc, pit->pattern})) continue;
                            try
                            {
                                if (std::regex_match(name, compileFoamRegex(pit->pattern))) hit = &pit->value;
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
                    for (std::size_t depth = useScope.size(); depth > 0 && !hit; --depth)
                    {
                        std::string full;
                        for (std::size_t k = 0; k < depth; ++k) { full += useScope[k]; full += '/'; }
                        full += name;
                        const auto sit = scoped.find(full);
                        if (sit != scoped.end()) hit = &sit->second;
                    }
                }
                if (!name.empty())
                {
                    if (!hit)
                    {
                        const auto it = vars.find(name);
                        if (it != vars.end()) hit = &it->second;
                    }
                }
                if (hit)
                {
                    out += *hit;
                    i = j;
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
                if (dropUnresolved && keyword && !name.empty() && s == i + (brace ? 2 : 1))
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
        if (dropUnresolved) break;
        if (!changed) dropUnresolved = true;
    }
    return text;
}
inline std::string readFileExpanded(const std::string& path)
{
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    return expandDictVariables(ss.str());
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

// One entry of a dictionary's text as entry::New reads it (entryIO.C): `keyword { ... }` a dictionary, else `keyword
// tokens ;`, the ';' outside brackets and braces. A `#` directive is kept as its line.
struct FoamTextEntry
{
    std::string key;
    bool dict = false;
    std::string text;
    std::vector<FoamTextEntry> sub;
    std::size_t from = 0;
    std::size_t to = 0;
};

inline bool foamTextEntries(
    const std::string& s,
    std::size_t i,
    std::size_t end,
    std::vector<FoamTextEntry>& out)
{
    auto ws = [](char c) { return std::isspace(static_cast<unsigned char>(c)) != 0; };
    auto skipString = [&](std::size_t j)
    {
        for (++j; j < end && s[j] != '"'; ++j)
        {
            if (s[j] == '\\') ++j;
        }
        return j;
    };
    while (true)
    {
        while (i < end && (ws(s[i]) || s[i] == ';')) ++i;
        if (i >= end) return true;
        if (s[i] == '{' || s[i] == '}') return false;
        FoamTextEntry e;
        e.from = i;
        if (s[i] == '#')
        {
            while (i < end && s[i] != '\n') ++i;
            e.key = s.substr(e.from, i - e.from);
            e.to = i;
            out.push_back(std::move(e));
            continue;
        }
        if (s[i] == '"')
        {
            i = skipString(i);
            if (i >= end) return false;
            ++i;
        }
        else
        {
            while (i < end && !ws(s[i]) && s[i] != '{' && s[i] != '}' && s[i] != ';' && s[i] != '"') ++i;
        }
        e.key = s.substr(e.from, i - e.from);
        while (i < end && ws(s[i])) ++i;
        int depth = 0;
        std::size_t j = i;
        if (i < end && s[i] == '{')
        {
            for (; j < end; ++j)
            {
                if (s[j] == '"') j = skipString(j);
                else if (s[j] == '{') ++depth;
                else if (s[j] == '}' && --depth == 0) break;
            }
            if (j >= end || !foamTextEntries(s, i + 1, j, e.sub)) return false;
            e.dict = true;
            e.text = s.substr(i + 1, j - i - 1);
        }
        else
        {
            for (; j < end; ++j)
            {
                const char c = s[j];
                if (c == '"') j = skipString(j);
                else if (c == '(' || c == '{' || c == '[') ++depth;
                else if ((c == ')' || c == '}' || c == ']') && --depth < 0) return false;
                else if (c == ';' && depth == 0) break;
            }
            if (j >= end) return false;
            e.text = s.substr(i, j - i);
        }
        i = j + 1;
        e.to = i;
        out.push_back(std::move(e));
    }
}

// dictionary::merge (dictionary.C:806-850) of `from` into `into`: a dictionary over a dictionary merged, any other entry
// replacing its namesake, a pattern then searched first (patterns_.push_front, dictionary.C:651-663)
inline void foamMergeEntries(
    std::vector<FoamTextEntry>& into,
    const std::vector<FoamTextEntry>& from)
{
    auto name = [](const std::string& k)
    {
        return (k.size() > 1 && k.front() == '"' && k.back() == '"') ? k.substr(1, k.size() - 2) : k;
    };
    for (const FoamTextEntry& e : from)
    {
        auto it = into.end();
        if (e.key[0] != '#')
        {
            it = std::find_if(into.begin(), into.end(), [&](const FoamTextEntry& x)
                              { return x.key[0] != '#' && name(x.key) == name(e.key); });
        }
        if (it == into.end())
        {
            into.push_back(e);
        }
        else if (it->dict && e.dict)
        {
            foamMergeEntries(it->sub, e.sub);
        }
        else if (e.key.front() == '"')
        {
            into.erase(it);
            into.push_back(e);
        }
        else
        {
            *it = e;
        }
    }
}

inline std::string foamEntriesText(
    const std::vector<FoamTextEntry>& v)
{
    std::string o;
    for (const FoamTextEntry& e : v)
    {
        if (e.key[0] == '#') o += e.key + "\n";
        else if (e.dict) o += e.key + "\n{\n" + foamEntriesText(e.sub) + "}\n";
        else o += e.key + " " + e.text + ";\n";
    }
    return o;
}

// The text with each top-level dictionary written more than once merged into its first place, as OpenFOAM reads a
// repeated keyword (entry::globalInputMode MERGE, entry.C:42, entryIO.C:348-351). Text it cannot split is left as it is.
inline std::string foamMergeRepeatedBlocks(
    const std::string& text)
{
    std::vector<FoamTextEntry> top;
    if (!foamTextEntries(text, 0, text.size(), top)) return text;
    std::map<std::string, int> count;
    for (const FoamTextEntry& e : top)
    {
        if (e.dict) ++count[e.key];
    }
    std::string out;
    std::size_t at = 0;
    std::set<std::string> done;
    for (const FoamTextEntry& e : top)
    {
        if (!e.dict || count[e.key] < 2) continue;
        out += text.substr(at, e.from - at);
        at = e.to;
        if (!done.insert(e.key).second) continue;
        std::vector<FoamTextEntry> merged;
        for (const FoamTextEntry& x : top)
        {
            if (x.dict && x.key == e.key) foamMergeEntries(merged, x.sub);
        }
        out += e.key + "\n{\n" + foamEntriesText(merged) + "}\n";
    }
    return done.empty() ? text : out + text.substr(at);
}

// fvSchemes as readFileExpanded reads it, its repeated blocks merged
inline std::string readFvSchemesMerged(const std::string& path)
{
    const std::string text = readFileExpanded(path);
    // CONTROL BRAE_CONTROL_SCHEME_FIRST_BLOCK_ONLY=1: repeated blocks left apart, each reader taking the first
    if (schemeControlOn("BRAE_CONTROL_SCHEME_FIRST_BLOCK_ONLY",
                        "repeated fvSchemes blocks are not merged; a reader takes the first block of a name alone"))
        return text;
    return foamMergeRepeatedBlocks(text);
}

} // namespace brae
