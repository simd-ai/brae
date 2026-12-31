#pragma once
// brae::GeometricField<T>, internal field + boundary patch fields. Mirrors OpenFOAM
// GeometricField (the volField pairing of an internal field with a boundaryField).
#include "cf_types.cuh"
#include "fv_patch.cuh"
#include "fv_patch_field.cuh"
#include "foam_field_reader.cuh"
#include "foam_dict.cuh"   // compileFoamRegex ((?i) flag) + isConstraintPatchType
#include "patch_entry_lookup.cuh"   // findPatchEntry: OpenFOAM's three passes
#include <memory>
#include <regex>
#include <stdexcept>
#include <vector>

namespace brae {

template <typename T>
class GeometricField
{
public:
    std::vector<T>                                  internal;
    std::vector<std::unique_ptr<fvPatchField<T>>>   boundary;   // one per mesh patch (in order)

    // OpenFOAM correctBoundaryConditions order: init all (processor patches post their
    // exchange) -> wait -> evaluate all. Safe in serial (no requests are posted).
    void evaluateBoundary()
    {
        for (auto& b : boundary)
            b->initEvaluate(internal);
        Pstream::waitAll();
        for (auto& b : boundary)
            b->evaluate(internal);
    }
    // ...and the same for the patches a caller picks (`keep(patchIndex)`): one that holds some patches' entries
    // elsewhere evaluates the others only. The device loop keeps an `empty` patch's on the GPU, mirrored from its
    // cells -- on a 2-D mesh they are two faces a cell, and evaluating them here is a pass over the mesh.
    template <typename Keep>
    void evaluateBoundaryWhere(Keep keep)
    {
        for (std::size_t pi = 0; pi < boundary.size(); ++pi)
        {
            if (keep(pi)) boundary[pi]->initEvaluate(internal);
        }
        Pstream::waitAll();
        for (std::size_t pi = 0; pi < boundary.size(); ++pi)
        {
            if (keep(pi)) boundary[pi]->evaluate(internal);
        }
    }
};

// THE boundaryField ENTRY FOR A PATCH, as GeometricBoundaryField resolves it (patch_entry_lookup.cuh): the patch's own
// name, else the last literal group keyword, else -- an empty patch -- the empty entry, else the last pattern matching
// the patch's name. Null when nothing applies. Public because a solver that needs to know a patch's TYPE -- not only
// the object the factory builds for it -- has to resolve the same way, or a `"(left|right)"` keyword names no patch it
// recognises.
//
// A keyword left written as a value names no patch field, but the third pass's findDict finds it all the same: the
// keyword written as the patch's name, quoted or not, before any pattern, and a pattern value where it stands among the
// patterns (dictionarySearch.C:264-299). findDict then returns null and the patch is left unset (GeometricBoundaryField.C:
// 270-308), which stops OpenFOAM. hiddenBy names that value. CONTROL BRAE_CONTROL_PATCH_VALUE_UNHIDDEN=1: the values
// passed over, the patterns tried as if they were not written, as before
template <typename T>
const typename FieldData<T>::Value* hiddenBy(const FieldData<T>& fd, const FvPatch& p)
{
    if (fd.boundaryValues.empty() || p.type == "empty" || literalPatchEntry(fd.boundary, p)
        || dictControl("BRAE_CONTROL_PATCH_VALUE_UNHIDDEN", "a boundaryField keyword written as a value is passed over "
                       "by the patch lookup"))
    {
        return nullptr;
    }
    for (const auto& v : fd.boundaryValues)
        if (v.name == p.name) return &v;
    std::size_t k = 0, last = 0;   // the patterns up to and including the last that matches the patch
    for (const PatchFieldData<T>& b : fd.boundary)
    {
        if (!b.pattern) continue;
        ++k;
        if (b.name == p.name) return nullptr;   // written as the name: the hashed lookup finds it first
        try
        {
            if (compileFoamRegex(b.name).match(p.name)) last = k;
        }
        catch (const std::exception&) {}
    }
    const typename FieldData<T>::Value* hit = nullptr;
    for (const auto& v : fd.boundaryValues)
    {
        if (!v.pattern || v.patternsBefore < last || (hit && hit->patternsBefore >= v.patternsBefore)) continue;
        try
        {
            if (compileFoamRegex(v.name).match(p.name)) hit = &v;
        }
        catch (const std::exception&) {}
    }
    return hit;
}

template <typename T>
const PatchFieldData<T>* findPatchEntry(
    const FieldData<T>& fd,
    const FvPatch& p)
{
    return hiddenBy(fd, p) ? nullptr : findPatchEntry(fd.boundary, p);
}

// The mesh patch types that have a patch field of their own name (OpenFOAM's finiteVolume constraint patch fields,
// makePatchFields, and overset's, oversetFvPatchFields.C:39): on such a patch fvPatchField::New accepts no other field
// type (fvPatchFieldNew.C:134-145).
inline bool isConstraintPatchFieldType(const std::string& t)
{
    static const char* const types[] = {
        "cyclic",
        "cyclicACMI",
        "cyclicAMI",
        "cyclicSlip",
        "empty",
        "nonuniformTransformCyclic",
        "overset",
        "processor",
        "processorCyclic",
        "symmetry",
        "symmetryPlane",
        "wedge",
    };
    for (const char* c : types)
    {
        if (t == c)
        {
            return true;
        }
    }
    return false;
}

// Build a GeometricField from parsed file data + the mesh patches.
template <typename T>
GeometricField<T> buildField(
    const FieldData<T>& fd,
    const std::vector<FvPatch>& patches,
    label nCells)
{
    GeometricField<T> gf;
    if (fd.internalUniform) gf.internal.assign(nCells, fd.internalUniformValue);
    else if (static_cast<label>(fd.internalField.size()) != nCells)   // wrong mesh / decomposed field / hand-edit
        throw std::runtime_error("field internalField has " + std::to_string(fd.internalField.size())
            + " values but the mesh has " + std::to_string(nCells) + " cells (size mismatch) -- refusing to read"
              " out of bounds. Check the field is for THIS mesh (not a decomposed/other-mesh field).");
    else                    gf.internal = fd.internalField;

    for (const FvPatch& p : patches)
    {
        const PatchFieldData<T>* d = findPatchEntry(fd, p);
        // An EMPTY patch no entry names is given an empty patch field (GeometricBoundaryField.C:279-292). No other patch
        // is: a symmetry, wedge or cyclic patch the file has no entry for -- by name, group (its own type is one,
        // polyPatch.C:100-103) or pattern -- stops OpenFOAM with "Cannot find patchField entry for <patch>"
        // (GeometricBoundaryField.C:313-337), and it stops brae. An entry of the patch's own constraint type used to be
        // made up here, so a field OpenFOAM refuses to read ran.
        PatchFieldData<T> synth;
        if (d == &emptyPatchEntry<PatchFieldData<T>>())
        {
            synth.name = p.name;
            synth.type = "empty";
            d = &synth;
        }
        if (const auto* v = hiddenBy(fd, p))
        {
            throw std::runtime_error("brae: boundaryField/" + v->name + (fd.boundary.empty() || fd.boundary.front()
                                     .sourcePath.empty() ? std::string() : " in " + fd.boundary.front().sourcePath)
                                     + " is a value, which names no patch field and hides the patterns from patch "
                                     + p.name + " (dictionarySearch.C:264-299): OpenFOAM stops, \"Cannot find "
                                     "patchField entry for " + p.name + "\" (GeometricBoundaryField.C:313-337), and brae "
                                     "stops with it.");
        }
        if (!d)
        {
            throw std::runtime_error("brae: no boundaryField entry for patch " + p.name + " (type " + p.type + ")"
                                     + (fd.boundary.empty() || fd.boundary.front().sourcePath.empty()
                                            ? std::string()
                                            : " in " + fd.boundary.front().sourcePath)
                                     + ": OpenFOAM stops on it too, \"Cannot find patchField entry for " + p.name
                                     + "\" (GeometricBoundaryField.C:313-337).");
        }
        // A constraint patch takes a patch field of its own type unless the entry's `patchType` names the patch's type:
        // fvPatchField::New stops on any other, "inconsistent patch and patchField types" (fvPatchFieldNew.C:134-145),
        // where brae ran the entry's own condition. The types are those with a patch field of their own name
        // (finiteVolume/fields/fvPatchFields/constraint, makePatchFields).
        // Only an entry a file wrote: a field brae makes up for itself is built the way OpenFOAM builds one from a type
        // name, the constraint's own patch field on a constraint patch, with no check.
        // The patch's type is the one its boundary file names (meshType): a cyclicSlip or a nonuniformTransformCyclic is
        // RUN as a cyclic (isCyclicAliasType) but OpenFOAM's p.type() is still its own name, so its `cyclicSlip` entry is
        // accepted and a `cyclic` one is not. Checked against `type`, the bc rows' cyclicSlip and
        // nonuniformTransformCyclic pairs, which OpenFOAM runs, were refused (Arrhenius job 6919287).
        const std::string& patchType = p.meshType.empty() ? p.type : p.meshType;
        if (!d->fileType.empty() && (d->patchType.empty() || d->patchType != patchType)
            && isConstraintPatchFieldType(patchType) && d->fileType != patchType)
        {
            throw std::runtime_error("brae: inconsistent patch and patchField types for\n    patch type " + patchType
                                     + " and patchField type " + d->fileType + " (patch " + p.name + "): OpenFOAM stops on "
                                     "it too (fvPatchFieldNew.C:134-145).");
        }
        gf.boundary.push_back(makePatchField<T>(p, *d));
    }
    return gf;
}

} // namespace brae
