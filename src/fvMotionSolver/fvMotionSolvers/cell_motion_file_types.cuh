#pragma once
// The cell motion field's patch types when the case writes the field: 0/cellDisplacement (displacementLaplacian),
// 0/cellMotionU (velocityLaplacian), 0/cellMotionU<c> (velocityComponentLaplacian).
//
// provenance:
//   openfoam: src/fvMotionSolver/fvMotionSolvers/fvMotionSolver/fvMotionSolverTemplates.C:37-60
//               cellMotionBoundaryTypes: cellMotion on a fixedValue-derived point patch, the point patch's own type
//               name elsewhere -- the types the field takes when no file is read
//             src/fvMotionSolver/fvMotionSolvers/displacement/laplacian/displacementLaplacianFvMotionSolver.C:71-84
//               (and velocityLaplacianFvMotionSolver.C, velocityComponentLaplacianFvMotionSolver.C): the cell field is
//               READ_IF_PRESENT with those types as the default
//             src/OpenFOAM/fields/GeometricFields/GeometricField/GeometricField.C:245-258: a present file is read, and
//               every patch is built from the file's own entry (GeometricBoundaryField's dictionary constructor)
//
// brae runs the derived types. A file whose type on a patch is the derived one changes nothing; any other type is
// refused by name here, before the run, where brae ran the derived type in its place.
#include "foam_field_reader.cuh"
#include "geometric_field.cuh"

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace brae {

// CONTROL BRAE_CONTROL_CELL_MOTION_FILE_TYPES_IGNORED=1: the file's types are not looked at, as before
template <typename T>
inline void refuseCellMotionFileTypes(
    const FieldData<T>& file,
    const std::vector<FvPatch>& patches,
    const std::vector<std::string>& derived,
    const std::string& who,
    const std::string& path)
{
    static const bool ignored = std::getenv("BRAE_CONTROL_CELL_MOTION_FILE_TYPES_IGNORED") != nullptr;
    if (ignored)
    {
        return;
    }
    for (std::size_t pi = 0; pi < patches.size() && pi < derived.size(); ++pi)
    {
        const PatchFieldData<T>* e = findPatchEntry(file, patches[pi]);
        // an empty patch the file does not name is given an empty patch field (GeometricBoundaryField.C:276-289), the
        // type the point patch derives there too
        if (!e && patches[pi].type == "empty")
        {
            continue;
        }
        if (!e)
        {
            throw std::runtime_error(who + path + " has no entry for patch `" + patches[pi].name + "`, which OpenFOAM "
                                     "requires of a field it reads (GeometricBoundaryField.C:276-336).");
        }
        if (e->type != derived[pi])
        {
            throw std::runtime_error(who + path + " gives patch `" + patches[pi].name + "` the type `" + e->type
                                     + "`. OpenFOAM builds the cell motion field's patches from the file it reads "
                                     "(GeometricField.C:245-258); brae runs `" + derived[pi] + "`, the type the point "
                                     "patch gives it (fvMotionSolverTemplates.C:37-60), and does not run another.");
        }
    }
}

} // namespace brae
