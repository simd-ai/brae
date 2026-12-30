#pragma once
// patch_entry_lookup.cuh -- find the boundaryField entry that applies to a mesh patch, OF's way.
//
// OpenFOAM resolves a boundaryField against its patches in three passes (GeometricBoundaryField::readField,
// GeometricBoundaryField.C:206-308): the LITERAL keyword that is the patch name; else a literal keyword naming one of
// the patch's groups, the last such entry in the file winning; else, for an EMPTY patch, nothing more -- it is given an
// empty patch field whatever pattern would match it -- and for any other patch dictionary::findDict on the patch's NAME:
// a keyword written as that name, then the PATTERNS, the last pattern winning (dictionarySearch.C:264-299). A keyword is
// a pattern when it is written quoted (entryIO.C:57-68, keyTypeI.H:198-209), whatever characters it holds. A pattern is
// never tried against a group name, and a literal group entry beats every pattern wherever it is written. Cases lean on
// this constantly -- `"(?i).*walls"`, `".*"`, `"(inlet|outlet)"`, and caseDicts/setConstraintTypes' literal group
// entries.
//
// buildField (geometric_field.cuh) has always done this correctly. Several other places did NOT: they
// compared `entry.name == patch.name` and silently fell back to a default when a case used a regex key.
// The result was a plausible run with the wrong coefficient:
//
//   - the per-face Prt for alphatWallFunction reverted to the model default 1.0 instead of the wall
//     function's 0.85, i.e. wall alphat and the wall heat flux ~15% low (squareBend* key their alphat
//     wall entry as "(?i).*walls" while the mesh patch is literally `walls`);
//   - turbulent inlet BCs kept their written `value` placeholder instead of the computed inlet value.
//
// Same rule, one implementation, so a regex-keyed case cannot resolve differently depending on which
// piece of code is asking.

#include "foam_dict.cuh"   // compileFoamRegex ((?i) flag support)
#include "fv_patch.cuh"
#include <cstdio>
#include <cstdlib>
#include <regex>
#include <string>
#include <vector>

namespace brae {

// The entry-direction companion of findPatchEntry below: every mesh patch whose OWN resolution lands
// on `e`. An entry's key may be a regex or a group name covering several patches, so "the patch this
// entry is about" is only answerable as a set -- and answerable only by running the patch-direction
// resolution, or exact-name entries would shadow differently than OF's pass order. The guards that
// used to compare `entry.name == patch.name` returned nothing for a regex key and silently skipped it
// (audit finding #16); this is what they resolve through instead.
template <typename Entry, typename Patch>
inline const Entry* findPatchEntry(const std::vector<Entry>& entries, const Patch& p);

template <typename Entry, typename Patch>
inline std::vector<const Patch*> patchesResolvingTo(
    const std::vector<Entry>& entries,
    const Entry&              e,
    const std::vector<Patch>& patches)
{
    std::vector<const Patch*> out;
    for (const Patch& p : patches)
        if (findPatchEntry(entries, p) == &e) out.push_back(&p);
    return out;
}

// a keyword with a regular-expression character: what CONTROL BRAE_CONTROL_PATCH_KEY_CHARS takes for a pattern
inline bool isPatternKeyword(const std::string& k)
{
    return k.find_first_of(".*+?()[]{}|^$\\") != std::string::npos;
}

// CONTROL BRAE_CONTROL_PATCH_KEY_CHARS=1: a boundaryField keyword is a pattern when it holds a regular-expression
// character, quoted or not, as before. Unset, empty or 0 leaves it off, as BRAE_CONTROL_PATCH_WRITER_OWN_MATCH
inline bool patchKeyChars()
{
    static const bool on = [] {
        const char* v = std::getenv("BRAE_CONTROL_PATCH_KEY_CHARS");
        const bool c = v && *v && std::string(v) != "0";
        if (c)
        {
            std::printf("CONTROL BRAE_CONTROL_PATCH_KEY_CHARS INJECTED: a boundaryField keyword with a regular-expression "
                        "character is a pattern, quoted or not; this run's numbers are deliberately wrong\n");
            std::fflush(stdout);
        }
        return c;
    }();
    return on;
}

// whether OpenFOAM reads the entry's keyword as a pattern: written quoted (keyType::REGEX from a string token,
// entryIO.C:57-68). Entries must expose `.pattern`
template <typename Entry>
inline bool isPatternEntry(const Entry& e)
{
    return patchKeyChars() ? isPatternKeyword(e.name) : e.pattern;
}

// The groups OpenFOAM gives a patch: those its boundary entry lists, and its own type when that is a constraint type
// (polyPatch.C:100-103 and :152-155, addGroup(patchType)), so a mesh whose boundary file leaves `inGroups` out still
// takes setConstraintTypes' `symmetryPlane { type symmetryPlane; }` by group.
template <typename Patch>
inline bool patchInGroup(const Patch& p, const std::string& g)
{
    for (const std::string& x : p.inGroups)
        if (x == g) return true;
    return g == p.type && isConstraintPatchType(p.type);
}

// OpenFOAM's first two passes (GeometricBoundaryField.C:206-268): the literal keyword that is the patch's name, else
// the last literal keyword in the file that names one of its groups. Null when neither.
template <typename Entry, typename Patch>
inline const Entry* literalPatchEntry(const std::vector<Entry>& entries, const Patch& p)
{
    for (const Entry& b : entries)
        if (!isPatternEntry(b) && b.name == p.name) return &b;
    const Entry* hit = nullptr;
    for (const Entry& b : entries)
        if (!isPatternEntry(b) && patchInGroup(p, b.name)) hit = &b;
    return hit;
}

// The empty patch field OpenFOAM gives an empty patch no entry names (GeometricBoundaryField.C:279-292,
// PatchField<Type>::New(emptyPolyPatch::typeName, ...)): one shared entry of type `empty`, so a caller that resolves
// through findPatchEntry sees the type OpenFOAM builds and never a pattern's.
template <typename Entry>
inline const Entry& emptyPatchEntry()
{
    static const Entry e = []
    {
        Entry x;
        x.type = "empty";
        return x;
    }();
    return e;
}

// The entry that applies to `p` (OpenFOAM's three passes, above), or nullptr where OpenFOAM stops with "Cannot find
// patchField entry for <patch>" (GeometricBoundaryField.C:313-337). Entries must expose `.name` and `.type`; patches
// `.name`, `.type` and `.inGroups`.
template <typename Entry, typename Patch>
inline const Entry* findPatchEntry(const std::vector<Entry>& entries, const Patch& p)
{
    if (const Entry* lit = literalPatchEntry(entries, p)) return lit;
    if (p.type == "empty") return &emptyPatchEntry<Entry>();

    for (const Entry& b : entries)                       // 3. findDict: a pattern keyword written as the name,
        if (isPatternEntry(b) && b.name == p.name) return &b;   // which the hashed lookup finds first,
    const Entry* hit = nullptr;                          // then patterns on the patch's NAME; the LAST match wins
    for (const Entry& b : entries)
    {
        if (!isPatternEntry(b)) continue;
        try
        {
            if (compileFoamRegex(b.name).match(p.name)) hit = &b;
        }
        catch (const std::exception&) {}
    }
    return hit;
}

// The patch's entry in a boundaryField dictionary by the same passes (findPatchEntry), for code that reads a patch's
// entry again from its file: its coefficients then come from the entry its type came from (GeometricBoundaryField.C:
// 206-308), never from a keyword written as the patch's name that a literal one or a group entry shadows. Null where
// none applies, and for an empty patch that no literal keyword names. CONTROL BRAE_CONTROL_PATCH_REREAD_BY_NAME=1: the
// entry found by the patch's name alone (FoamDict::subDict), as before
template <typename Patch>
inline const FoamDict* findPatchDict(const FoamDict& boundary, const Patch& p)
{
    static const bool byName = [] {
        const char* v = std::getenv("BRAE_CONTROL_PATCH_REREAD_BY_NAME");
        const bool c = v && *v && std::string(v) != "0";
        if (c)
        {
            std::printf("CONTROL BRAE_CONTROL_PATCH_REREAD_BY_NAME INJECTED: a patch's entry read again is found by its "
                        "name alone; this run's numbers are deliberately wrong\n");
            std::fflush(stdout);
        }
        return c;
    }();
    if (byName)
    {
        return boundary.subDict(p.name);
    }
    struct Key
    {
        std::string     name;
        std::string     type;
        bool            pattern = false;
        const FoamDict* dict = nullptr;
    };
    std::vector<Key> keys;
    keys.reserve(boundary.subs.size());
    for (const auto& s : boundary.subs)
    {
        keys.push_back({s.first, std::string(), boundary.isPatternKey(s.first), &s.second});
    }
    const Key* k = findPatchEntry(keys, p);
    return k ? k->dict : nullptr;
}

}   // namespace brae
