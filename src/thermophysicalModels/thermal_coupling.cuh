#pragma once
// thermal_coupling.cuh -- the pair each coupled thermal condition of unit TBAF samples (thermal_patch_fields.cuh:
// thermalBaffle1D, turbulentTemperatureCoupledBaffleMixed, turbulentTemperatureRadCoupledMixed,
// humidityTemperatureCoupledMixed), resolved once on the mesh as read, through the mapped family's one sampler
// (mapped_patch_sampling.cuh, nearestPatchFaces). For rhoCentralFoam's CUDA arm (rhoCentralControls.cu). rhoSimpleFoam's
// driver carries the same resolution as its own coupleThermalPatches (gpuRhoSimpleFoam.cu), on DeviceSimpleSolver::
// nearestPatchFaces, which is this sampler; this is that function, moved where a second driver can reach it.
//
// provenance (OpenFOAM v2412):
//   src/meshTools/mappedPatches/mappedPolyPatch/mappedPatchBaseI.H:42-90 (sampleRegion, samplePatch through the
//   coupleGroup), mappedPatchBase.C:380-449 (NEARESTPATCHFACE), mappedPatchBase.C:1424-1494 (the dictionary constructor
//   thermalBaffle1D's takes)
//   src/OpenFOAM/meshes/Identifiers/patch/coupleGroupIdentifier.C (findOtherPatchID: the group's other patch)
//   src/thermoTools/derivedFvPatchFields/thermalBaffle1D/thermalBaffle1DFvPatchScalarField.C:98 (its own
//   mappedPatchBase, NEARESTPATCHFACE), :190-291 (owner, solid, thickness and qs from the owner)
//   src/thermoTools/derivedFvPatchFields/turbulentTemperatureCoupledBaffleMixed/
//   turbulentTemperatureCoupledBaffleMixedFvPatchScalarField.C:109-117 (and its two siblings: the mesh patch must be a
//   mappedPatchBase)
#include "thermal_patch_fields.cuh"
#include "mapped_patch_sampling.cuh"
#include "fv_patch.cuh"          // lookupGroups

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace brae {

// Resolves every coupled entry of `thermal` (patchIndex set by the driver): the sample patch as its mappedPatchBase
// resolves it -- the mesh patch's own (the three mixed conditions refCast it and stop when it is not one), or
// thermalBaffle1D's, built from its T entry with NEARESTPATCHFACE and no offset -- the entry's samplePatch, or the other
// patch of its coupleGroup (the group's two patches in this mesh); the face map by nearestPatchFace (a collocated face);
// the neighbour's entry in `thermal`, which must be the same condition (each refCasts it); its first face in the
// driver's flat boundary arrays (bndOffsetOfPatch, per mesh patch) and its face count. thermalBaffle1D's owner, the lower
// patch index, holds the solid, its thickness and qs; the other side takes them through its map.
inline void resolveThermalPairs(
    std::vector<ThermalPatch>& thermal,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& fvp,
    const std::vector<label>& bndOffsetOfPatch,
    const std::string& solver)
{
    const std::vector<PatchInfo>& infos = m.patches();
    for (ThermalPatch& tp : thermal)
    {
        if (!isCoupledThermalKind(tp.kind))
        {
            continue;
        }
        const std::size_t pi = static_cast<std::size_t>(tp.patchIndex);
        const std::string who = "brae " + solver + ": T patch '" + tp.name + "' (" + tp.type + "): ";
        const PatchInfo& own = infos[pi];
        // the patch itself, its sampling replaced below where the condition carries its own
        PatchInfo sample = own;
        std::string group;
        if (tp.kind == ThermalPatchKind::baffle1D)
        {
            // thermalBaffle1D's mappedPatchBase is its entry's, not the mesh patch's: no offset, whatever the mesh says
            sample.mappedOther.clear();
            sample.mappedOffsetMode.clear();
            sample.hasMappedOffset = false;
            sample.mappedOffsets.clear();
            sample.hasMappedOffsets = false;
            sample.hasMappedDistance = false;
            sample.mappedSampleMode = "nearestPatchFace";
            sample.mappedSampleRegion = tp.sampleRegion;
            sample.mappedSamplePatch = tp.samplePatch;
            group = tp.coupleGroup;
        }
        else
        {
            const std::string meshType = own.meshType.empty() ? own.type : own.meshType;
            if (meshType != "mappedWall" && meshType != "mappedPatch")
            {
                throw std::runtime_error(who + "patch type '" + meshType + "' not type 'mappedPatchBase' (the "
                                         "condition's constructor stops there, e.g. turbulentTemperatureCoupledBaffle"
                                         "MixedFvPatchScalarField.C:109-117).");
            }
            group = own.mappedCoupleGroup;
        }
        // sampleRegion() resolves through the coupleGroup when the region is not given, and sets the sample patch to the
        // group's other patch (mappedPatchBaseI.H:42-63); samplePatch() otherwise, falling back to the group (:68-90)
        std::string samplePatch = sample.mappedSamplePatch;
        if (!group.empty() && (sample.mappedSampleRegion.empty() || samplePatch.empty()))
        {
            std::vector<std::size_t> members;
            // the group's patches as groupPatchIDs holds them: a group that is also a patch's name dropped
            // (coupleGroupIdentifier.C:52-66, polyBoundaryMesh.C:93-103), so a patch then is in no such group
            for (std::size_t q = 0; q < infos.size(); ++q)
            {
                const std::vector<std::string> gs = lookupGroups(infos, infos[q]);
                if (std::find(gs.begin(), gs.end(), group) != gs.end())
                {
                    members.push_back(q);
                }
            }
            if (std::find(members.begin(), members.end(), pi) == members.end())
            {
                throw std::runtime_error(who + "Patch " + tp.name + " should be in patchGroup " + group
                                         + " (coupleGroupIdentifier::findOtherPatchID).");
            }
            if (members.size() != 2)
            {
                throw std::runtime_error(who + "couple patchGroup " + group + " has " + std::to_string(members.size())
                                         + " patches in this mesh; brae takes the pair in one mesh (a group of one "
                                         "patch samples another region, a multi-region solver's).");
            }
            samplePatch = infos[members[0] == pi ? members[1] : members[0]].name;
        }
        else if (samplePatch.empty())
        {
            throw std::runtime_error(who + "Supply either a patchName or a coupleGroup (mappedPatchBaseI.H:72-79).");
        }
        sample.type = "mappedPatch";
        sample.mappedSamplePatch = samplePatch;
        // nearestPatchFaces takes a region of this mesh only, which a coupleGroup resolved in it is
        if (!group.empty())
        {
            sample.mappedSampleRegion.clear();
        }
        tp.nbrMap = mapped::nearestPatchFaces(m, g, fvp[pi], sample, fvp);
        std::size_t nbrPi = fvp.size();
        for (std::size_t q = 0; q < fvp.size(); ++q)
        {
            if (fvp[q].name == samplePatch)
            {
                nbrPi = q;
            }
        }
        tp.nbrThermal = -1;
        for (std::size_t k = 0; k < thermal.size(); ++k)
        {
            if (static_cast<std::size_t>(thermal[k].patchIndex) == nbrPi)
            {
                tp.nbrThermal = static_cast<label>(k);
            }
        }
        if (tp.nbrThermal < 0 || thermal[static_cast<std::size_t>(tp.nbrThermal)].type != tp.type)
        {
            throw std::runtime_error(who + "its neighbour patch '" + samplePatch + "' carries "
                                     + (tp.nbrThermal < 0 ? std::string("another condition on T")
                                                          : "`" + thermal[static_cast<std::size_t>(tp.nbrThermal)].type
                                                            + "`")
                                     + "; OpenFOAM refCasts the neighbour's T to this condition and stops otherwise.");
        }
        tp.nbrPatchIndex = static_cast<label>(nbrPi);
        tp.nbrOffset = bndOffsetOfPatch[nbrPi];
        tp.nbrFaces = fvp[nbrPi].size;
    }
    // thermalBaffle1D: the owner's solid, thickness and qs on both sides
    for (ThermalPatch& tp : thermal)
    {
        if (tp.kind != ThermalPatchKind::baffle1D)
        {
            continue;
        }
        tp.owner = tp.patchIndex < tp.nbrPatchIndex;
        const ThermalPatch& o = tp.owner ? tp : thermal[static_cast<std::size_t>(tp.nbrThermal)];
        const std::string who = "brae " + solver + ": T patch '" + o.name + "' (" + o.type + "): ";
        if (o.thickness.size() != static_cast<std::size_t>(o.nFaces))
        {
            throw std::runtime_error(who + "Field thickness has not been specified for patch " + o.name
                                     + " (thermalBaffle1DFvPatchScalarField.C:233-240).");
        }
        if (!o.solidGiven)
        {
            throw std::runtime_error(who + "the owner of the pair carries no solid (transport, thermodynamics, "
                                     "equationOfState, specie), which OpenFOAM constructs from its entry (:205).");
        }
    }
    for (ThermalPatch& tp : thermal)
    {
        if (tp.kind != ThermalPatchKind::baffle1D || tp.owner)
        {
            continue;
        }
        const ThermalPatch& o = thermal[static_cast<std::size_t>(tp.nbrThermal)];
        const std::size_t n = static_cast<std::size_t>(tp.nFaces);
        tp.thickness.resize(n);
        tp.qs.resize(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            const std::size_t j = static_cast<std::size_t>(tp.nbrMap[i]);
            tp.thickness[i] = o.thickness[j];
            tp.qs[i] = o.qs[j];
        }
        tp.solidPower = o.solidPower;
        tp.solidKappa = o.solidKappa;
        tp.solidN0 = o.solidN0;
        tp.solidTref = o.solidTref;
    }
}

} // namespace brae
