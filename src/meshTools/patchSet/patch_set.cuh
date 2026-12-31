#pragma once
// polyBoundaryMesh::patchSet(patchNames): the patches a list of names selects, each entry a literal name, a
// group name or a regular expression over either (usePatchGroups = true, the default).
//
// provenance:
//   openfoam: src/OpenFOAM/meshes/polyMesh/polyBoundaryMesh/polyBoundaryMesh.C (patchSet)
//   used by:  the inverseDistance diffusivity (displacement_laplacian_fv_motion_solver_cpp.cu) and, through
//             the wallDist it registers, interFoam's kOmegaSST (inter_case_cpp.cu); the forces, forceCoeffs and
//             wallShearStress functionObjects (forces_fo.cuh) and the forces print (forces.cuh)
//   tests:    tests/displacement_laplacian_vs_openfoam.sh, tests/interfoam_moving_vs_openfoam.sh,
//             tests/functionobjects_forces_vs_openfoam.sh and tests/functionobjects_wall_shear_stress_vs_openfoam.sh
#include "cf_types.cuh"
#include "foam_dict.cuh"   // compileFoamWordRe
#include "fv_patch.cuh"
#include <cstdio>
#include <cstdlib>
#include <regex>
#include <string>
#include <vector>

namespace brae {

// CONTROL BRAE_CONTROL_PATCHSET_PER_PATCH=1: each patch tried on its own, by its name and then its groups, so an entry
// that names one patch still takes the patches of a group it matches, as before
inline bool patchSetPerPatchControl()
{
    static const bool on = [] {
        const char* v = std::getenv("BRAE_CONTROL_PATCHSET_PER_PATCH");
        const bool c = v && *v && std::string(v) != "0";
        if (c)
        {
            std::printf("CONTROL BRAE_CONTROL_PATCHSET_PER_PATCH INJECTED: a patch list matches each patch by its name "
                        "or its groups; this run's numbers are deliberately wrong\n");
            std::fflush(stdout);
        }
        return c;
    }();
    return on;
}

// Which patches the entries select, one flag per patch in the mesh's order (polyBoundaryMesh.C:1045-1110): an entry
// selects every patch whose NAME it matches, and only an entry that matches no name is tried against the groups, a
// pattern over the group names and a literal by its own (groupPatchIDs, which drops a group named as a patch,
// :93-103, and holds the type groups: FvPatch::inGroups). match(k, s): entry k matches the word s.
template <typename Match>
std::vector<char> patchSetFlags(
    const std::vector<FvPatch>& patches,
    std::size_t nKeys,
    const Match& match)
{
    std::vector<char> sel(patches.size(), 0);
    const bool perPatch = patchSetPerPatchControl();
    for (std::size_t k = 0; k < nKeys; ++k)
    {
        bool missed = true;
        for (std::size_t pi = 0; pi < patches.size(); ++pi)
        {
            if (match(k, patches[pi].name))
            {
                sel[pi] = 1;
                missed = false;
            }
        }
        if (!missed && !perPatch)
        {
            continue;
        }
        for (std::size_t pi = 0; pi < patches.size(); ++pi)
        {
            for (const std::string& grp : patches[pi].inGroups)
            {
                if (match(k, grp))
                {
                    sel[pi] = 1;
                    break;
                }
            }
        }
    }
    return sel;
}

// a list's entries as wordRes: a pattern when it holds a meta character (wordRe.C:64-81, wordReI.H:127-129), else a
// literal; one the grammar refuses stops OpenFOAM (regExpCxx.C:170-176), and brae with it
inline std::vector<FoamRegex> patchSetKeys(const std::vector<std::string>& keys)
{
    std::vector<FoamRegex> out;
    out.reserve(keys.size());
    for (const std::string& key : keys)
    {
        out.push_back(compileFoamWordRe(key));
    }
    return out;
}

// the selected patch indices, in the mesh's patch order
inline std::vector<label> patchSet(
    const std::vector<FvPatch>& patches,
    const std::vector<std::string>& keys)
{
    const std::vector<FoamRegex> res = patchSetKeys(keys);
    const std::vector<char> sel =
        patchSetFlags(patches, res.size(), [&](std::size_t k, const std::string& s) { return res[k].match(s); });
    std::vector<label> ids;
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        if (sel[pi])
        {
            ids.push_back(static_cast<label>(pi));
        }
    }
    return ids;
}

} // namespace brae
