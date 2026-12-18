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
template <typename T>
const PatchFieldData<T>* findPatchEntry(
    const FieldData<T>& fd,
    const FvPatch& p)
{
    return findPatchEntry(fd.boundary, p);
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
        if (!d)
        {
            throw std::runtime_error("brae: no boundaryField entry for patch " + p.name + " (type " + p.type + ")"
                                     + (fd.boundary.empty() || fd.boundary.front().sourcePath.empty()
                                            ? std::string()
                                            : " in " + fd.boundary.front().sourcePath)
                                     + ": OpenFOAM stops on it too, \"Cannot find patchField entry for " + p.name
                                     + "\" (GeometricBoundaryField.C:313-337).");
        }
        gf.boundary.push_back(makePatchField<T>(p, *d));
    }
    return gf;
}

} // namespace brae
