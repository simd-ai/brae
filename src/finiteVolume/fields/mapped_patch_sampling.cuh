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
#include "foam_dict.cuh"        // isCoupledInterfaceType
#include "face_area_weight_ami_cpp.cuh"   // nearestPatchFaceAMI

#include <algorithm>
#include <cmath>
#include <cstdlib>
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
    info.mappedOffsets = s.offsets;
    info.hasMappedOffsets = s.hasOffsets;
    info.mappedDistance = s.distance;
    info.hasMappedDistance = s.hasDistance;
    info.mappedOther = s.other;
    return info;
}

// A mappedWall IS a mappedPatchBase: mappedWallPolyPatch derives from wallPolyPatch and mappedPatchBase
// (mappedWallPolyPatch.H:60-63), reads the same sampling entries (mappedPatchBase.C:1322-1421) and every mapped condition
// samples through it as through a mappedPatch (refCast<const mappedPatchBase>, mappedPatchFieldBase.C). The solvers run it
// as a wall (PrimitiveMesh::runMappedWallsAsWalls: type `wall`, meshType `mappedWall`); the sampling reads it as the
// mappedPatch it samples like, the copy returned here, the mesh's own patch left the wall it is
inline PatchInfo samplingOf(PatchInfo info)
{
    const std::string named = info.meshType.empty() ? info.type : info.meshType;
    if (named == "mappedWall")
    {
        info.type = "mappedPatch";
    }
    return info;
}

// The AMI's keys a mesh patch's dictionary gives (PatchInfo::mappedRequireMatch, mappedAmiOther, read by
// PrimitiveMesh::readBoundary), as a condition's own dictionary gives them (MappedSampling): requireMatch, and the first
// tuning key not at its default, refused by name in amiStencil
inline MappedSampling meshAmiKeys(const PatchInfo& info)
{
    MappedSampling ms;
    ms.requireMatch = info.mappedRequireMatch;
    ms.amiOther = info.mappedAmiOther;
    return ms;
}

// mappedPatchBase's sample points: each face centre plus the offset its offsetMode reads (mappedPatchBase.C:1382-1420)
// and samplePoints applies (.C:1763-1795): uniform adds `offset`, nonuniform each face's entry of `offsets`, normal
// `distance` times the face's outward unit normal (faceAreas/mag). With no offsetMode the dictionary's `offset` makes it
// uniform, else its `offsets` nonuniform, else a nearestPatchFace sample is collocated (no offset) and every other mode
// stops (.C:1406-1420); `distance` alone is not read. CONTROL BRAE_CONTROL_MAPPED_OFFSET_UNIFORM=1: the two forms
// switched off, nonuniform adding the offsets' mean to every face and normal nothing (the fail-proof of their arms,
// tests/bc_rows/rows_map.py)
inline std::vector<vector> samplePoints(
    const FvGeometry& g,
    const FvPatch& p,
    const PatchInfo& info,
    bool collocatedAllowed,
    const std::string& who)
{
    std::string mode = info.mappedOffsetMode;
    if (mode.empty())
    {
        if (info.hasMappedOffset)
        {
            mode = "uniform";
        }
        else if (info.hasMappedOffsets)
        {
            mode = "nonuniform";
        }
        else if (!collocatedAllowed)
        {
            throw std::runtime_error(who + "Please supply the offsetMode as one of 3(uniform nonuniform normal) "
                                     "(mappedPatchBase.C:1414-1420).");
        }
    }
    if (!mode.empty() && mode != "uniform" && mode != "nonuniform" && mode != "normal")
    {
        throw std::runtime_error(who + "offsetMode `" + mode + "` is not one of 3(uniform nonuniform normal) "
                                 "(mappedPatchBase.C:79-84).");
    }
    if ((mode == "uniform" && !info.hasMappedOffset) || (mode == "nonuniform" && !info.hasMappedOffsets)
        || (mode == "normal" && !info.hasMappedDistance))
    {
        throw std::runtime_error(who + "Required entry '"
                                 + (mode == "uniform" ? "offset" : (mode == "nonuniform" ? "offsets" : "distance"))
                                 + "' missing (offsetMode " + mode + " reads it, mappedPatchBase.C:1384-1404).");
    }
    static const bool control = std::getenv("BRAE_CONTROL_MAPPED_OFFSET_UNIFORM") != nullptr;
    vector mean{0, 0, 0};
    if (mode == "nonuniform" && control)
    {
        for (const vector& o : info.mappedOffsets)
        {
            mean = mean + o;
        }
        const scalar w = scalar(1)/static_cast<scalar>(std::max<std::size_t>(info.mappedOffsets.size(), 1));
        mean = vector{w*mean.x, w*mean.y, w*mean.z};
    }
    std::vector<vector> x(static_cast<std::size_t>(p.size));
    for (label i = 0; i < p.size; ++i)
    {
        const label f = p.start + i;
        vector d{0, 0, 0};
        if (mode == "uniform")
        {
            d = info.mappedOffset;
        }
        else if (mode == "nonuniform")
        {
            if (info.mappedOffsets.size() != static_cast<std::size_t>(p.size))
            {
                throw std::runtime_error(who + "`offsets` holds " + std::to_string(info.mappedOffsets.size())
                                         + " values for " + std::to_string(p.size) + " faces (pointField(\"offsets\", "
                                         "dict, size), mappedPatchBase.C:1395).");
            }
            d = control ? mean : info.mappedOffsets[static_cast<std::size_t>(i)];
        }
        else if (mode == "normal" && !control)
        {
            const vector sf = g.Sf()[f];
            const scalar magSf = std::sqrt(dot(sf, sf));
            const vector n{sf.x/magSf, sf.y/magSf, sf.z/magSf};
            d = vector{info.mappedDistance*n.x, info.mappedDistance*n.y, info.mappedDistance*n.z};
        }
        x[static_cast<std::size_t>(i)] = g.Cf()[f] + d;
    }
    return x;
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

// mappedPatchBase's NEARESTCELL (mappedPatchBase.C:309-349): the cell holding each sample point (samplePoints).
// Refused by name: another mode or region, a sample in no cell, on the boundary of two (where the cell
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
    if (!info.mappedOther.empty())
    {
        throw std::runtime_error(who + "`" + info.mappedOther + "` is not ported: only the offset forms (offset, "
                                 "offsets, distance).");
    }
    const std::vector<vector> samples = samplePoints(g, p, info, false, who);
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
        const vector x = samples[static_cast<std::size_t>(i)];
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

// The squared distance from x to the triangle (a, b, c): the nearest point of the triangle, on its plane, an edge or a
// vertex (triangle::nearestPointClassify's result; only the distance is used here, to rank faces)
inline scalar pointTriangleDistSqr(
    const vector& x,
    const vector& a,
    const vector& b,
    const vector& c)
{
    const vector ab = b - a;
    const vector ac = c - a;
    const vector ap = x - a;
    const scalar d1 = dot(ab, ap);
    const scalar d2 = dot(ac, ap);
    vector q = a;
    if (d1 <= 0 && d2 <= 0)
    {
        q = a;
    }
    else
    {
        const vector bp = x - b;
        const scalar d3 = dot(ab, bp);
        const scalar d4 = dot(ac, bp);
        const vector cp = x - c;
        const scalar d5 = dot(ab, cp);
        const scalar d6 = dot(ac, cp);
        const scalar vc = d1*d4 - d3*d2;
        const scalar vb = d5*d2 - d1*d6;
        const scalar va = d3*d6 - d5*d4;
        if (d3 >= 0 && d4 <= d3)
        {
            q = b;
        }
        else if (vc <= 0 && d1 >= 0 && d3 <= 0)
        {
            q = a + (d1/(d1 - d3))*ab;
        }
        else if (d6 >= 0 && d5 <= d6)
        {
            q = c;
        }
        else if (vb <= 0 && d2 >= 0 && d6 <= 0)
        {
            q = a + (d2/(d2 - d6))*ac;
        }
        else if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0)
        {
            q = b + ((d4 - d3)/((d4 - d3) + (d5 - d6)))*(c - b);
        }
        else
        {
            const scalar den = scalar(1)/(va + vb + vc);
            q = a + (vb*den)*ab + (vc*den)*ac;
        }
    }
    const vector d = x - q;
    return dot(d, d);
}

// The squared distance from x to mesh face f: face::nearestPoint, a triangle directly, else the fan of triangles from
// each edge to the face centre (faceIntersection.C:207-260), the nearest of them
inline scalar pointFaceDistSqr(
    const PrimitiveMesh& m,
    const FvGeometry& g,
    label f,
    const vector& x)
{
    const label n = m.faceSize(f);
    const std::vector<vector>& pts = m.points();
    if (n == 3)
    {
        return pointTriangleDistSqr(
            x,
            pts[static_cast<std::size_t>(m.faceVert(f, 0))],
            pts[static_cast<std::size_t>(m.faceVert(f, 1))],
            pts[static_cast<std::size_t>(m.faceVert(f, 2))]);
    }
    scalar best = -1;
    for (label k = 0; k < n; ++k)
    {
        const vector& a = pts[static_cast<std::size_t>(m.faceVert(f, k))];
        const vector& b = pts[static_cast<std::size_t>(m.faceVert(f, (k + 1) % n))];
        const scalar d = pointTriangleDistSqr(x, a, b, g.Cf()[f]);
        if (best < 0 || d < best)
        {
            best = d;
        }
    }
    return best;
}

// The face of patch sp nearest to x, by pointFaceDistSqr, as the boundary tree's findNearest finds it
// (mappedPatchBase.C:400-446): refused where it is no hit (beyond the search span the tree starts from, patchBb.magSqr(),
// .C:421-431: OpenFOAM stops on the sample, .C:965-975) or where a second face is as near within a relative 1e-8 (the
// tree's order would choose). Returns the index within sp
inline label nearestFaceOfPatch(
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const FvPatch& sp,
    const vector& x,
    const std::string& who)
{
    if (sp.size == 0)
    {
        throw std::runtime_error(who + "the sample patch `" + sp.name + "` has no faces; OpenFOAM finds no sample "
                                 "(mappedPatchBase.C:387-396) and stops (.C:965-975).");
    }
    // the patch's bounding box over its points
    vector lo = m.points()[static_cast<std::size_t>(m.faceVert(sp.start, 0))];
    vector hi = lo;
    for (label j = 0; j < sp.size; ++j)
    {
        const label f = sp.start + j;
        for (label k = 0; k < m.faceSize(f); ++k)
        {
            const vector& q = m.points()[static_cast<std::size_t>(m.faceVert(f, k))];
            lo = vector{std::min(lo.x, q.x), std::min(lo.y, q.y), std::min(lo.z, q.z)};
            hi = vector{std::max(hi.x, q.x), std::max(hi.y, q.y), std::max(hi.z, q.z)};
        }
    }
    const vector span = hi - lo;
    const scalar spanSqr = dot(span, span);
    label best = -1;
    scalar bestD = 0;
    scalar secondD = -1;
    for (label j = 0; j < sp.size; ++j)
    {
        const scalar d = pointFaceDistSqr(m, g, sp.start + j, x);
        if (best < 0 || d < bestD)
        {
            if (best >= 0)
            {
                secondD = bestD;
            }
            best = j;
            bestD = d;
        }
        else if (secondD < 0 || d < secondD)
        {
            secondD = d;
        }
    }
    // the tree's span is the box extended by 1e-4 of itself at random (.C:400-408): refuse a sample near its edge too
    if (bestD > 0.99*spanSqr)
    {
        throw std::runtime_error(who + "its sample point lies " + std::to_string(std::sqrt(bestD)) + " from `" + sp.name
                                 + "`, at or beyond the boundary tree's search span (the patch's bounding-box diagonal, "
                                 "mappedPatchBase.C:421-431), where OpenFOAM finds no sample and stops (.C:965-975). "
                                 "Refused.");
    }
    if (secondD >= 0)
    {
        const scalar scale = std::max(bestD, g.magSf()[sp.start + best]);
        if (secondD - bestD <= 1e-8*scale)
        {
            throw std::runtime_error(who + "its sample point is as near to two faces of `" + sp.name + "` (squared "
                                     "distances " + std::to_string(bestD) + " and " + std::to_string(secondD) + "), where "
                                     "the boundary tree's traversal order decides in OpenFOAM (mappedPatchBase.C:419-446); "
                                     "refused rather than pick one.");
        }
    }
    return best;
}

// mappedPatchBase's NEARESTPATCHFACE (mappedPatchBase.C:380-449): each sample point (samplePoints, :1763-1795), and the
// face of samplePatch the boundary tree finds nearest to it, by the distance to the face itself (treeDataFace.C:651-670,
// face::nearestPoint), the first strictly nearer kept. A sample on a face centre of samplePatch is that face at distance
// zero whatever the tree's order (the recycled inlet a length of channel away). A sample anywhere else takes the face
// nearest to it where that face is nearer than every other by a margin; where two faces are as near (the sample over a
// shared edge) the tree's traversal order decides in OpenFOAM, and brae refuses rather than pick one. A sample beyond the
// tree's search span (the patch's bounding-box diagonal, .C:427-431), another sampleMode or region is refused by name.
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
    if (info.mappedSampleMode == "nearestPatchPoint")
    {
        // the map's sample indices are the nearest PATCH POINTS' local indices (.C:451-520 searches a treeDataPoint over
        // pp.meshPoints(); calcMapping's subMap takes them, .C:998), and the updates distribute FACE-sized lists
        // through it (mappedPatchFieldBase.C:829-845, :860-940): accessAndFlip reads values[map[i]]
        // (mapDistributeBaseTemplates.C:120-126) with no bounds check outside FULLDEBUG (UListI.H:371-386), so a point
        // index at or past the sampled patch's face count reads beyond the list
        throw std::runtime_error(who + "sampleMode `nearestPatchPoint` is not ported: OpenFOAM reads the sampled patch's "
                                 "face-sized values at the nearest points' indices (mappedPatchBase.C:451-520, "
                                 ":998; mapDistributeBaseTemplates.C:120-126), past the list where a point index "
                                 "reaches the face count. Refused.");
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
    if (!info.mappedOther.empty())
    {
        throw std::runtime_error(who + "`" + info.mappedOther + "` is not ported: only the offset forms (offset, "
                                 "offsets, distance) or none.");
    }
    const std::vector<vector> samples = samplePoints(g, p, info, true, who);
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
    std::vector<label> out(static_cast<std::size_t>(p.size), -1);
    for (label i = 0; i < p.size; ++i)
    {
        const vector x = samples[static_cast<std::size_t>(i)];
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
            out[static_cast<std::size_t>(i)] = nearestFaceOfPatch(m, g, *sp, x, who + "face " + std::to_string(i) + ": ");
        }
    }
    return out;
}

// What each face of a mapped patch reads, for the modes whose sample is not one face of samplePatch: a weighted sum over
// faces of ONE sampled patch, the entries of face i being [start[i], start[i + 1]). A face with no entries reads zero.
// `patch` is the sampled patch's index in the patch list, -1 when no face reads one
struct Stencil
{
    label patch = -1;
    std::vector<label> start;
    std::vector<label> face;
    std::vector<scalar> weight;
};

// The AMI keys of a mapped dictionary (AMIInterpolation.C:562-564, advancingFrontAMI.C:496-523, faceAreaWeightAMI.C:599)
// that the AMI's constructor reads in every sampleMode and its calculate uses under nearestPatchFaceAMI only:
// requireMatch is taken; the others change the AMI and are not ported
inline const char* const* amiUnportedKeys()
{
    static const char* const keys[] = {"lowWeightCorrection", "maxDistance2", "minCosAngle", "triMode",
                                       "areaNormalisationMode", "restartUncoveredSourceFace", nullptr};
    return keys;
}

// mappedPatchBase's NEARESTPATCHFACEAMI (calcAMI, mappedPatchBase.C:1094-1150): the AMI from this patch (source) to
// samplePatch with its points moved by samplePoints (.C:1118, a uniform offset added to each point, .C:1772-1775),
// faceAreaWeightAMI (the default AMIMethod, .C:1356-1363) with reverseTarget false; each face then reads the sampled
// patch's values through interpolateToSource (mappedPatchBaseTemplates.C:38-48): the sum of weight times value over
// srcAddress, from zero (AMIInterpolationTemplates.C:34-80, multiplyWeightedOp, lowWeightCorrection unset). Refused by
// name: another region, an offsetMode nonuniform or normal (samplePoints adds this patch's per-face offsets or normals to
// the sample patch's points, lists of different sizes, .C:1776-1791), another AMIMethod, reverseTarget/flipNormals,
// a projection surface (`other`), and the AMI keys not ported (amiOther).
// CONTROL BRAE_CONTROL_MAPPED_AMI_WHOLE=1: each face reads its largest-weight sampled face whole, as a nearest-face
// sampling would (the fail-proof of the AMI arms, tests/bc_rows/rows_map.py)
inline Stencil amiStencil(
    const PrimitiveMesh& m,
    const FvPatch& p,
    const PatchInfo& info,
    const std::vector<FvPatch>& patches,
    bool requireMatch,
    const std::string& amiOther)
{
    const std::string who = "brae: mapped patch '" + p.name + "' (sampleMode nearestPatchFaceAMI): ";
    if (!info.mappedSampleRegion.empty() && info.mappedSampleRegion != "region0")
    {
        throw std::runtime_error(who + "it samples region `" + info.mappedSampleRegion + "`; only the patch's own mesh "
                                 "is ported.");
    }
    if (!info.mappedOther.empty())
    {
        throw std::runtime_error(who + "`" + info.mappedOther + "` is not ported: the AMI is faceAreaWeightAMI with "
                                 "reverseTarget false and no projection surface.");
    }
    if (!amiOther.empty())
    {
        throw std::runtime_error(who + "the AMI key `" + amiOther + "` is not ported (AMIInterpolation.C:562-564, "
                                 "advancingFrontAMI.C:496-523, faceAreaWeightAMI.C:599): only requireMatch.");
    }
    std::string mode = info.mappedOffsetMode;
    if (mode.empty())
    {
        mode = info.hasMappedOffset ? "uniform" : (info.hasMappedOffsets ? "nonuniform" : "");
    }
    if (mode == "nonuniform" || mode == "normal")
    {
        throw std::runtime_error(who + "offsetMode " + mode + ": samplePoints adds this patch's per-face "
                                 + (mode == "normal" ? "normals" : "offsets") + " to the sample patch's points "
                                 "(mappedPatchBase.C:1118, :1776-1791), lists of different sizes; refused.");
    }
    if (mode == "uniform" && !info.hasMappedOffset)
    {
        throw std::runtime_error(who + "Required entry 'offset' missing (offsetMode uniform reads it, mappedPatchBase.C:"
                                 "1386-1389).");
    }
    if (!mode.empty() && mode != "uniform")
    {
        throw std::runtime_error(who + "offsetMode `" + mode + "` is not one of 3(uniform nonuniform normal) "
                                 "(mappedPatchBase.C:79-84).");
    }
    const vector offset = mode == "uniform" ? info.mappedOffset : vector{0, 0, 0};
    label si = -1;
    for (std::size_t q = 0; q < patches.size(); ++q)
    {
        if (patches[q].name == info.mappedSamplePatch)
        {
            si = static_cast<label>(q);
        }
    }
    if (si < 0)
    {
        throw std::runtime_error(who + "unable to find sample patch `" + info.mappedSamplePatch + "` (samplePolyPatch, "
                                 "mappedPatchBaseI.H:70-78 and mappedPatchBase.C:1488-1510 stop there).");
    }
    const FvPatch& sp = patches[static_cast<std::size_t>(si)];
    // the sample patch's points moved by the offset: every mesh point, those of the patch the only ones read
    std::vector<vector> moved(m.points().size());
    for (std::size_t k = 0; k < moved.size(); ++k)
    {
        moved[k] = m.points()[k] + offset;
    }
    auto amiPatchOf = [&](const FvPatch& q, const std::vector<vector>* pts)
    {
        cpu::ami::Patch a;
        a.points = pts;
        a.faces.resize(static_cast<std::size_t>(q.size));
        for (label i = 0; i < q.size; ++i)
        {
            const label f = q.start + i;
            std::vector<label>& face = a.faces[static_cast<std::size_t>(i)];
            face.resize(static_cast<std::size_t>(m.faceSize(f)));
            for (label k = 0; k < m.faceSize(f); ++k)
            {
                face[static_cast<std::size_t>(k)] = m.faceVert(f, k);
            }
        }
        return a;
    };
    const cpu::ami::Patch src = amiPatchOf(p, &m.points());
    const cpu::ami::Patch tgt = amiPatchOf(sp, &moved);
    const cpu::ami::Weights w = cpu::ami::faceAreaWeight(src, tgt, nullptr, nullptr, false, requireMatch);
    static const bool whole = std::getenv("BRAE_CONTROL_MAPPED_AMI_WHOLE") != nullptr;
    Stencil s;
    s.patch = si;
    s.start.push_back(0);
    for (label i = 0; i < p.size; ++i)
    {
        const std::vector<label>& a = w.srcAddress[static_cast<std::size_t>(i)];
        const std::vector<scalar>& wt = w.srcWeights[static_cast<std::size_t>(i)];
        if (whole && !a.empty())
        {
            std::size_t big = 0;
            for (std::size_t k = 1; k < a.size(); ++k)
            {
                if (wt[k] > wt[big])
                {
                    big = k;
                }
            }
            s.face.push_back(a[big]);
            s.weight.push_back(scalar(1));
        }
        else
        {
            for (std::size_t k = 0; k < a.size(); ++k)
            {
                s.face.push_back(a[k]);
                s.weight.push_back(wt[k]);
            }
        }
        s.start.push_back(static_cast<label>(s.face.size()));
    }
    return s;
}

// mappedPatchBase's NEARESTFACE (mappedPatchBase.C:522-559): each sample point (samplePoints; an offset is required,
// .C:1414-1420), the cell whose centre is nearest to it (meshSearch::findNearestFaceTree, meshSearch.C:250-282, the cell
// tree's nearest centre, treeDataCell.C:315-330), then that cell's face whose centre is nearest (findNearer, strictly
// nearer kept). mappedField reads every boundary face's value and ZERO on every other face (mappedPatchFieldBase.C:726-
// 778: allValues starts at Zero, the boundary fields fill their faces, and an empty patch's field has no faces), so a
// sample nearest an internal face or a face of an empty patch reads zero. Refused by name: samplePatch given (OpenFOAM
// stops, .C:524-529), another region, two cell centres or two face centres as near within a relative 1e-8 (the tree's or
// the cell's face order would choose), a face of a coupled patch, and boundary faces on more than one patch (the drivers
// carry one sampled patch).
// CONTROL BRAE_CONTROL_MAPPED_NEAREST_FACE_PATCH=1: a face whose nearest face reads zero reads the sampled patch's face
// whose centre is nearest its sample instead (the fail-proof of the nearestFace arm)
inline Stencil nearestFaceStencil(
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const FvPatch& p,
    const PatchInfo& info,
    const std::vector<FvPatch>& patches)
{
    const std::string who = "brae: mapped patch '" + p.name + "' (sampleMode nearestFace): ";
    if (!info.mappedSamplePatch.empty() && info.mappedSamplePatch != "none")
    {
        throw std::runtime_error(who + "No need to supply a patch name when in nearestFace mode (OpenFOAM stops on "
                                 "samplePatch `" + info.mappedSamplePatch + "`, mappedPatchBase.C:524-529).");
    }
    if (!info.mappedSampleRegion.empty() && info.mappedSampleRegion != "region0")
    {
        throw std::runtime_error(who + "it samples region `" + info.mappedSampleRegion + "`; only the patch's own mesh "
                                 "is ported.");
    }
    if (!info.mappedOther.empty())
    {
        throw std::runtime_error(who + "`" + info.mappedOther + "` is not ported: only the offset forms (offset, "
                                 "offsets, distance).");
    }
    const std::vector<vector> samples = samplePoints(g, p, info, false, who);
    std::vector<std::vector<label>> cellFaces(static_cast<std::size_t>(m.nCells()));
    for (label f = 0; f < m.nFaces(); ++f)
    {
        cellFaces[static_cast<std::size_t>(m.owner()[f])].push_back(f);
        if (f < m.nInternalFaces())
        {
            cellFaces[static_cast<std::size_t>(m.neighbour()[f])].push_back(f);
        }
    }
    auto patchOf = [&](label f) -> label
    {
        for (std::size_t q = 0; q < patches.size(); ++q)
        {
            if (f >= patches[q].start && f < patches[q].start + patches[q].size)
            {
                return static_cast<label>(q);
            }
        }
        return -1;
    };
    auto tie = [](scalar best, scalar second)
    {
        return second >= 0 && second - best <= 1e-8*best;
    };
    static const bool control = std::getenv("BRAE_CONTROL_MAPPED_NEAREST_FACE_PATCH") != nullptr;
    // per face: the sampled patch and its face there, or -1 (zero)
    std::vector<label> onPatch(static_cast<std::size_t>(p.size), -1);
    std::vector<label> local(static_cast<std::size_t>(p.size), -1);
    label si = -1;
    for (label i = 0; i < p.size; ++i)
    {
        const vector x = samples[static_cast<std::size_t>(i)];
        const std::string at = who + "face " + std::to_string(i) + ": ";
        label cell = -1;
        scalar best = 0;
        scalar second = -1;
        for (label c = 0; c < m.nCells(); ++c)
        {
            const vector d = x - g.C()[c];
            const scalar d2 = dot(d, d);
            if (cell < 0 || d2 < best)
            {
                if (cell >= 0)
                {
                    second = best;
                }
                cell = c;
                best = d2;
            }
            else if (second < 0 || d2 < second)
            {
                second = d2;
            }
        }
        if (tie(best, second))
        {
            throw std::runtime_error(at + "its sample point is as near to two cell centres, where the cell tree's "
                                     "traversal order decides in OpenFOAM (meshSearch.C:250-262); refused rather than "
                                     "pick one.");
        }
        label face = -1;
        best = 0;
        second = -1;
        for (const label f : cellFaces[static_cast<std::size_t>(cell)])
        {
            const vector d = x - g.Cf()[f];
            const scalar d2 = dot(d, d);
            if (face < 0 || d2 < best)
            {
                if (face >= 0)
                {
                    second = best;
                }
                face = f;
                best = d2;
            }
            else if (second < 0 || d2 < second)
            {
                second = d2;
            }
        }
        if (tie(best, second))
        {
            throw std::runtime_error(at + "its sample point is as near to two face centres of cell " + std::to_string(cell)
                                     + ", where the cell's face order decides in OpenFOAM (meshSearch.C:264-279); "
                                     "refused rather than pick one.");
        }
        if (face < m.nInternalFaces())
        {
            continue;
        }
        const label q = patchOf(face);
        const FvPatch& fp = patches[static_cast<std::size_t>(q)];
        if (fp.type == "empty")
        {
            continue;
        }
        if (isCoupledInterfaceType(fp.type))
        {
            throw std::runtime_error(at + "its nearest face is on the coupled patch `" + fp.name + "`, whose values this "
                                     "sampling does not read; refused.");
        }
        if (si >= 0 && si != q)
        {
            throw std::runtime_error(at + "its nearest face is on patch `" + fp.name + "` and another face's on `"
                                     + patches[static_cast<std::size_t>(si)].name + "`; the sampling is ported over one "
                                     "patch. Refused.");
        }
        si = q;
        onPatch[static_cast<std::size_t>(i)] = q;
        local[static_cast<std::size_t>(i)] = face - fp.start;
    }
    Stencil s;
    s.patch = si;
    s.start.push_back(0);
    for (label i = 0; i < p.size; ++i)
    {
        label j = local[static_cast<std::size_t>(i)];
        if (j < 0 && control && si >= 0)
        {
            // the sampled patch's face whose centre is nearest, first of equals, with none of nearestFaceOfPatch's
            // refusals: the fixture's samples there lie beyond the boundary tree's span, and a refusal is no figure
            const FvPatch& sp = patches[static_cast<std::size_t>(si)];
            const vector& x = samples[static_cast<std::size_t>(i)];
            scalar bestD = -1;
            for (label k = 0; k < sp.size; ++k)
            {
                const vector d = g.Cf()[sp.start + k] - x;
                const scalar dd = dot(d, d);
                if (bestD < 0 || dd < bestD)
                {
                    bestD = dd;
                    j = k;
                }
            }
        }
        if (j >= 0)
        {
            s.face.push_back(j);
            s.weight.push_back(scalar(1));
        }
        s.start.push_back(static_cast<label>(s.face.size()));
    }
    return s;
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
// (interpolateXY.C:106-109). offset and fraction are the outlet's Function1s at t, evaluated in that order and only
// where OpenFOAM evaluates them, under a positive net flux (.C:350-360)
inline vector outletMappedValue(
    const std::vector<scalar>& phi,
    const std::vector<scalar>* const u[3],
    label start,
    label count,
    const std::vector<scalar>& magSf,
    const OutletMappedUniformInletPatchField::Outlet& outlet,
    scalar t)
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
        const vector offset = outlet.offsetAt(t);
        const scalar fraction = outlet.fractionAt(t);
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

// interpolateXY (interpolateXY.C:58-117) at x over the pairs (xOld, yOld) in their stored order: lo the largest xOld at
// or below x, hi the smallest at or above it, each the first of its ties; linear between them, the one value where they
// meet, the nearer end outside
inline vector interpolateXY(
    scalar x,
    const std::vector<scalar>& xOld,
    const std::vector<vector>& yOld)
{
    const std::size_t n = xOld.size();
    std::size_t lo = 0;
    for (lo = 0; lo < n && xOld[lo] > x; ++lo)
    {
    }
    if (lo < n)
    {
        for (std::size_t i = lo; i < n; ++i)
        {
            if (xOld[i] > xOld[lo] && xOld[i] <= x)
            {
                lo = i;
            }
        }
    }
    std::size_t hi = 0;
    for (hi = 0; hi < n && xOld[hi] < x; ++hi)
    {
    }
    if (hi < n)
    {
        for (std::size_t i = hi; i < n; ++i)
        {
            if (xOld[i] < xOld[hi] && xOld[i] >= x)
            {
                hi = i;
            }
        }
    }
    if (lo < n && hi < n && lo != hi)
    {
        const scalar s = (x - xOld[lo])/(xOld[hi] - xOld[lo]);
        const vector d{yOld[hi].x - yOld[lo].x, yOld[hi].y - yOld[lo].y, yOld[hi].z - yOld[lo].z};
        return vector{yOld[lo].x + s*d.x, yOld[lo].y + s*d.y, yOld[lo].z + s*d.z};
    }
    if (lo == hi)
    {
        return yOld[lo];
    }
    if (lo == n)
    {
        return yOld[hi];
    }
    return yOld[lo];
}

// One outlet's history step in outletMappedUniformInletFvPatchField::updateCoeffs, once a time index, v that outlet's
// value at t (outletMappedValue): append (t + max(timeDelay, 0), v) (.C:326-374); once t reaches the first stored time,
// the outlet's part of the inlet is the history interpolated at t, and the entries at or before t are dropped by the
// loop's own walk (.C:378-401), which removes index i and then advances i, so it skips one entry after each removal.
// Where that walk reads past the list's end (a delay of at most one step), OpenFOAM reads the list's spare capacity
// (UList::operator[] checks no bound outside FULLDEBUG), a value no input sets: refused by name. Without a timeDelay
// the pair appended is the one taken, so the part is v as it is (interpolateXY.C:106-109)
inline vector outletMappedDelayed(
    OutletMapHistory& h,
    scalar t,
    scalar timeDelay,
    const vector& v,
    const std::string& who)
{
    h.time.push_back(t + std::max(timeDelay, scalar(0)));
    h.field.push_back(v);
    if (h.time.size() != h.field.size())
    {
        throw std::runtime_error(who + ": its stored mapTime and mapField differ in length, which interpolateXY reads "
                                 "past the end of.");
    }
    vector part{0, 0, 0};
    if (t >= h.time.front())
    {
        part = interpolateXY(t, h.time, h.field);
        std::size_t i = 0;
        while (!h.time.empty())
        {
            if (i >= h.time.size())
            {
                throw std::runtime_error(who + ": the history walk of outletMappedUniformInletFvPatchField.C:392-398 "
                                         "reads past the list's end here (a timeDelay of at most one time step), a value "
                                         "OpenFOAM takes from the list's spare capacity; refused.");
            }
            if (!(t >= h.time[i]))
            {
                break;
            }
            h.time.erase(h.time.begin() + static_cast<std::ptrdiff_t>(i));
            h.field.erase(h.field.begin() + static_cast<std::ptrdiff_t>(i));
            ++i;
        }
    }
    return part;
}

// outletMappedUniformInletHeatAdditionFvPatchField::updateCoeffs (.C:123-188), with Q a constant (so Q(average) is Q):
// with the outlet's net flux above SMALL, the flux-weighted mean of the outlet's T values plus Q/(gSum(phi)*gAverage(Cp)),
// clamped to [TMin, TMax] (clamp is min(max(x, TMin), TMax)); otherwise the area-weighted mean. phi and Tb on the
// outlet's faces [start, start + count) of a flat boundary layout, Cp and magSf the outlet's own, per face; the sums in
// face order as gSum's. CONTROL BRAE_CONTROL_HEAT_ADDITION_DEFAULT_CLIP=1: the clamp at the dictionary's defaults
// (TMin 0, TMax 5000, .C:82-83) whatever the case says (the fail-proof of tests/bc_rows/rows_map4.py's clip row)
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
        static const bool defaultClip = std::getenv("BRAE_CONTROL_HEAT_ADDITION_DEFAULT_CLIP") != nullptr;
        const scalar lo = defaultClip ? scalar(0) : TMin;
        const scalar hi = defaultClip ? scalar(5000) : TMax;
        return std::min(std::max(average + Q/totalPhiCp, lo), hi);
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
