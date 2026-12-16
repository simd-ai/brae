#pragma once
// The mapped family's sampling and laws, one copy for every solver that runs them (OpenFOAM v2412,
// src/meshTools/mappedPatches/mappedPolyPatch/mappedPatchBase.C and src/finiteVolume/fields/fvPatchFields/derived/
// mapped*): where each face of a patch samples (nearestCell, nearestPatchFace), and the host arithmetic each condition's
// updateCoeffs makes on the sampled values (setAverage, outletMappedUniformInlet's mean, the heat-addition inlet's T).
// The drivers decide WHEN each update runs (their solver's own updateCoeffs points) and where the result goes:
// DeviceSimpleSolver for simpleFoam, pimpleFoam and rhoSimpleFoam (device_simple_foam.cu), rhoCentralFoam's CUDA arm
// (rhoCentralMappedBCs.cu). Moved here from DeviceSimpleSolver::mappedInletOf, nearestPatchFaces, updateMappedInlets,
// updateMapped2U, updateOutletMappedU and updateTHeatAddition, arithmetic and refusals unchanged.

#include "cf_types.cuh"
#include "primitive_mesh.cuh"
#include "fv_geometry.cuh"
#include "fv_patch.cuh"
#include "fv_patch_field.cuh"   // MappedSampling

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace brae {
namespace mapped {

// the sampling a condition that carries its own mappedPatchBase reads from its dictionary (mappedFieldFvPatchField.C:
// 47-58, mappedMixedFieldFvPatchField.C:54-64), in place of the mesh patch's: the mesh patch's PatchInfo with the
// dictionary's keys, the type a mappedPatch's
inline PatchInfo ownSampling(
    PatchInfo info,
    const MappedSampling& s)
{
    info.type = "mappedPatch";
    info.mappedSampleMode = s.mode;
    info.mappedSampleRegion = s.region;
    info.mappedSamplePatch = s.patch;
    info.mappedOffsetMode = s.offsetMode;
    info.mappedOffset = s.offset;
    info.hasMappedOffset = s.hasOffset;
    info.mappedOther = s.other;
    return info;
}

// What a refusal says of a mesh patch that is not a mappedPatch, by the boundary file's type (meshType): a mappedWall runs as
// a wall (PrimitiveMesh::runMappedWallsAsWalls) and IS a mappedPatchBase in OpenFOAM (mappedWallPolyPatch.H:60-63), which
// brae samples through on a mappedPatch only
inline std::string notMappedPatch(const PatchInfo& info)
{
    const std::string named = info.meshType.empty() ? info.type : info.meshType;
    if (named == "mappedWall")
    {
        return "the mesh patch is a mappedWall, which samples as a mappedPatch does (mappedWallPolyPatch.H:60-63); this "
               "condition is ported on a mappedPatch only. ";
    }
    return "the mesh patch is `" + named + "`, not a mappedPatch; ";
}

// mappedPatchBase's NEARESTCELL (mappedPatchBase.C:309-349): the cell holding each face centre plus the uniform offset.
// Refused by name: another mode, region or offset form, a sample in no cell, on the boundary of two (where the cell
// tree's traversal order decides in OpenFOAM), or in a cell with a face off its plane (where the face-plane test ported
// here and OpenFOAM's tet test can disagree)
inline std::vector<label> nearestCells(
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const FvPatch& p,
    const PatchInfo& info)
{
    const std::string who = "brae: mapped patch '" + p.name + "': ";
    if (info.type != "mappedPatch")
    {
        throw std::runtime_error(who + notMappedPatch(info) + "OpenFOAM's mapped condition needs a mappedPatchBase "
                                 "(mappedPatchFieldBase's mapper).");
    }
    if (info.mappedSampleMode != "nearestCell")
    {
        throw std::runtime_error(who + "sampleMode `" + info.mappedSampleMode + "` is not ported: only nearestCell.");
    }
    if (!info.mappedSampleRegion.empty() && info.mappedSampleRegion != "region0")
    {
        throw std::runtime_error(who + "it samples region `" + info.mappedSampleRegion + "`; only the patch's own mesh is "
                                 "ported.");
    }
    if (!info.mappedSamplePatch.empty() && info.mappedSamplePatch != "none")
    {
        throw std::runtime_error(who + "samplePatch `" + info.mappedSamplePatch + "` under nearestCell (OpenFOAM stops "
                                 "on it too, mappedPatchBase.C:311-316).");
    }
    if (!info.mappedOther.empty() || (!info.mappedOffsetMode.empty() && info.mappedOffsetMode != "uniform"))
    {
        throw std::runtime_error(who + "`" + (info.mappedOther.empty() ? "offsetMode " + info.mappedOffsetMode
                                                                        : info.mappedOther)
                                 + "` is not ported: only a uniform `offset`.");
    }
    if (!info.hasMappedOffset)
    {
        throw std::runtime_error(who + "no `offset` (offsetMode uniform reads it, mappedPatchBase.C).");
    }
    // cell -> faces, for the face-plane test
    std::vector<std::vector<label>> cellFaces(static_cast<std::size_t>(m.nCells()));
    for (label f = 0; f < m.nFaces(); ++f)
    {
        cellFaces[static_cast<std::size_t>(m.owner()[f])].push_back(f);
        if (f < m.nInternalFaces())
        {
            cellFaces[static_cast<std::size_t>(m.neighbour()[f])].push_back(f);
        }
    }
    auto inside = [&](const vector& x, label c)
    {
        for (const label f : cellFaces[static_cast<std::size_t>(c)])
        {
            const vector proj = x - g.Cf()[f];
            vector normal = g.Sf()[f];
            if (m.owner()[f] != c)
            {
                normal = scalar(-1)*normal;
            }
            if (dot(normal, proj) > 0)
            {
                return false;
            }
        }
        return true;
    };
    auto planarCell = [&](label c)
    {
        for (const label f : cellFaces[static_cast<std::size_t>(c)])
        {
            const scalar magSf = std::sqrt(dot(g.Sf()[f], g.Sf()[f]));
            const vector n = scalar(1)/magSf*g.Sf()[f];
            const scalar size = std::sqrt(magSf);
            for (label k = 0; k < m.faceSize(f); ++k)
            {
                if (std::fabs(dot(n, m.points()[static_cast<std::size_t>(m.faceVert(f, k))] - g.Cf()[f])) > 1e-8*size)
                {
                    return false;
                }
            }
        }
        return true;
    };
    std::vector<label> cells(static_cast<std::size_t>(p.size), -1);
    for (label i = 0; i < p.size; ++i)
    {
        const label f = p.start + i;
        const vector x = g.Cf()[f] + info.mappedOffset;
        label found = -1;
        int hits = 0;
        for (label c = 0; c < m.nCells(); ++c)
        {
            if (inside(x, c))
            {
                found = found < 0 ? c : found;
                ++hits;
            }
        }
        if (hits == 0)
        {
            throw std::runtime_error(who + "face " + std::to_string(i) + "'s sample point lies in no cell; OpenFOAM "
                                     "would leave it unmapped (and warn); refused.");
        }
        if (hits > 1)
        {
            throw std::runtime_error(who + "face " + std::to_string(i) + "'s sample point lies on the boundary of "
                                     + std::to_string(hits) + " cells, where the cell tree's traversal order decides "
                                     "in OpenFOAM; refused rather than pick one.");
        }
        if (!planarCell(found))
        {
            throw std::runtime_error(who + "face " + std::to_string(i) + " samples cell " + std::to_string(found)
                                     + ", which has a face off its plane: there the face-plane test brae ports and "
                                     "OpenFOAM's tet test can disagree; refused.");
        }
        cells[static_cast<std::size_t>(i)] = found;
    }
    return cells;
}

// mappedPatchBase's NEARESTPATCHFACE (mappedPatchBase.C:380-449): each face centre plus the offset (samplePoints,
// :1763-1795), and the face of samplePatch the boundary tree finds nearest to it. Ported where the sample lands on a
// face centre of samplePatch, which is then the nearest face at distance zero whatever the tree's order (the recycled
// inlet a length of channel away); a sample anywhere else, another sampleMode, region or offset form is refused by name.
// Returns the index, within the sampled patch, of each face's sampled face
inline std::vector<label> nearestPatchFaces(
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const FvPatch& p,
    const PatchInfo& info,
    const std::vector<FvPatch>& patches)
{
    const std::string who = "brae: mapped patch '" + p.name + "': ";
    if (info.type != "mappedPatch")
    {
        throw std::runtime_error(who + notMappedPatch(info) + "its condition needs a mappedPatchBase (refCast<const "
                                 "mappedPatchBase>).");
    }
    if (info.mappedSampleMode != "nearestPatchFace")
    {
        throw std::runtime_error(who + "sampleMode `" + info.mappedSampleMode + "` is not ported for this condition: "
                                 "only nearestPatchFace.");
    }
    if (!info.mappedSampleRegion.empty() && info.mappedSampleRegion != "region0")
    {
        throw std::runtime_error(who + "it samples region `" + info.mappedSampleRegion + "`; only the patch's own mesh "
                                 "is ported.");
    }
    if (!info.mappedOther.empty() || (!info.mappedOffsetMode.empty() && info.mappedOffsetMode != "uniform"))
    {
        throw std::runtime_error(who + "`" + (info.mappedOther.empty() ? "offsetMode " + info.mappedOffsetMode
                                                                        : info.mappedOther)
                                 + "` is not ported: only a uniform `offset` (or none).");
    }
    const FvPatch* sp = nullptr;
    for (const FvPatch& q : patches)
    {
        if (q.name == info.mappedSamplePatch)
        {
            sp = &q;
        }
    }
    if (!sp)
    {
        throw std::runtime_error(who + "unable to find sample patch `" + info.mappedSamplePatch + "` (mappedPatchFieldBase"
                                 ".C:707-714 stops there).");
    }
    const vector off = info.hasMappedOffset ? info.mappedOffset : vector{0, 0, 0};
    std::vector<label> out(static_cast<std::size_t>(p.size), -1);
    for (label i = 0; i < p.size; ++i)
    {
        const vector x = g.Cf()[p.start + i] + off;
        for (label j = 0; j < sp->size; ++j)
        {
            const label f = sp->start + j;
            const vector d{x.x - g.Cf()[f].x, x.y - g.Cf()[f].y, x.z - g.Cf()[f].z};
            if (std::sqrt(dot(d, d)) <= 1e-9*std::sqrt(g.magSf()[f]))
            {
                out[static_cast<std::size_t>(i)] = j;
            }
        }
        if (out[static_cast<std::size_t>(i)] < 0)
        {
            throw std::runtime_error(who + "face " + std::to_string(i) + "'s sample point is not the centre of a face of `"
                                     + sp->name + "`; the boundary tree's nearest-face search (mappedPatchBase.C:419-446) "
                                     "is ported only there. Refused.");
        }
    }
    (void)m;
    return out;
}

// mappedPatchFieldBase::mappedField's setAverage (mappedPatchFieldBase.C:788-802): averagePsi = gSum(magSf*newValues)/
// gSum(magSf), in face order as gSum's; the values scaled to |average| when |averagePsi| is more than half of it, else
// shifted by the difference. shiftOnly: always the shift (a driver's control, BRAE_CONTROL_MAPPED_SHIFT_ONLY)
inline void setAverage(
    std::vector<vector>& v,
    const std::vector<scalar>& magSf,
    const vector& average,
    bool shiftOnly)
{
    vector num{0, 0, 0};
    scalar den = 0;
    for (std::size_t i = 0; i < v.size(); ++i)
    {
        num = vector{num.x + magSf[i]*v[i].x, num.y + magSf[i]*v[i].y, num.z + magSf[i]*v[i].z};
    }
    for (std::size_t i = 0; i < v.size(); ++i)
    {
        den += magSf[i];
    }
    const vector avg{num.x/den, num.y/den, num.z/den};
    const scalar magAvg = std::sqrt(avg.x*avg.x + avg.y*avg.y + avg.z*avg.z);
    const scalar magTarget = std::sqrt(average.x*average.x + average.y*average.y + average.z*average.z);
    if (magAvg > 0.5*magTarget && !shiftOnly)
    {
        const scalar f = magTarget/magAvg;
        for (vector& x : v)
        {
            x = vector{x.x*f, x.y*f, x.z*f};
        }
    }
    else
    {
        const vector d{average.x - avg.x, average.y - avg.y, average.z - avg.z};
        for (vector& x : v)
        {
            x = vector{x.x + d.x, x.y + d.y, x.z + d.z};
        }
    }
}

// OpenFOAM's SMALL for a double-precision scalar (doubleScalar.H)
constexpr scalar kSmall = 1.0e-15;

// outletMappedUniformInletFvPatchField::updateCoeffs (.C:340-374), one outlet: with its flux phi (the solver's own) and
// its patch values u on the faces [start, start + count) of a flat boundary layout, gSum(phi*U_b)/gSum(phi)*fraction +
// offset when gSum(phi) > SMALL, else gSum(magSf*U_b)/gSum(magSf), magSf the outlet's own; the sums in face order as
// gSum's. With no timeDelay the stored history is that one value at t, which interpolateXY returns as it is
// (interpolateXY.C:106-109)
inline vector outletMappedValue(
    const std::vector<scalar>& phi,
    const std::vector<scalar>* const u[3],
    label start,
    label count,
    const std::vector<scalar>& magSf,
    scalar fraction,
    const vector& offset)
{
    scalar sumPhi = 0;
    for (label i = 0; i < count; ++i)
    {
        sumPhi += phi[static_cast<std::size_t>(start + i)];
    }
    if (sumPhi > kSmall)
    {
        vector acc{0, 0, 0};
        for (label i = 0; i < count; ++i)
        {
            const std::size_t f = static_cast<std::size_t>(start + i);
            const vector pu{phi[f]*(*u[0])[f], phi[f]*(*u[1])[f], phi[f]*(*u[2])[f]};
            acc = acc + pu;
        }
        const vector mean{acc.x/sumPhi, acc.y/sumPhi, acc.z/sumPhi};
        return mean*fraction + offset;
    }
    scalar sumA = 0;
    vector acc{0, 0, 0};
    for (label i = 0; i < count; ++i)
    {
        const std::size_t f = static_cast<std::size_t>(start + i);
        const scalar a = magSf[static_cast<std::size_t>(i)];
        const vector au{a*(*u[0])[f], a*(*u[1])[f], a*(*u[2])[f]};
        acc = acc + au;
    }
    for (label i = 0; i < count; ++i)
    {
        sumA += magSf[static_cast<std::size_t>(i)];
    }
    return vector{acc.x/sumA, acc.y/sumA, acc.z/sumA};
}

// outletMappedUniformInletHeatAdditionFvPatchField::updateCoeffs (.C:123-188), with Q a constant (so Q(average) is Q):
// with the outlet's net flux above SMALL, the flux-weighted mean of the outlet's T values plus Q/(gSum(phi)*gAverage(Cp)),
// clamped to [TMin, TMax] (clamp is min(max(x, TMin), TMax)); otherwise the area-weighted mean. phi and Tb on the
// outlet's faces [start, start + count) of a flat boundary layout, Cp and magSf the outlet's own, per face; the sums in
// face order as gSum's
inline scalar heatAdditionT(
    const std::vector<scalar>& phi,
    const std::vector<scalar>& Tb,
    label start,
    label count,
    const std::vector<scalar>& magSf,
    const std::vector<scalar>& Cp,
    scalar Q,
    scalar TMin,
    scalar TMax)
{
    const std::size_t o = static_cast<std::size_t>(start);
    const std::size_t m = static_cast<std::size_t>(count);
    scalar sumPhi = 0;
    for (std::size_t i = 0; i < m; ++i)
    {
        sumPhi += phi[o + i];
    }
    if (sumPhi > kSmall)
    {
        scalar acc = 0;
        for (std::size_t i = 0; i < m; ++i)
        {
            acc += phi[o + i]*Tb[o + i];
        }
        const scalar average = acc/sumPhi;
        // gAverage(Cpf): the sum of the outlet's Cp over its faces, over their number
        scalar sumCp = 0;
        for (std::size_t i = 0; i < m; ++i)
        {
            sumCp += Cp[i];
        }
        const scalar totalPhiCp = sumPhi*(sumCp/static_cast<scalar>(m));
        return std::min(std::max(average + Q/totalPhiCp, TMin), TMax);
    }
    scalar acc = 0;
    scalar area = 0;
    for (std::size_t i = 0; i < m; ++i)
    {
        acc += magSf[i]*Tb[o + i];
    }
    for (std::size_t i = 0; i < m; ++i)
    {
        area += magSf[i];
    }
    return acc/area;
}

} // namespace mapped
} // namespace brae
