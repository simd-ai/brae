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

// mappedPatchBase's NEARESTPATCHFACE (mappedPatchBase.C:380-449): each sample point (samplePoints, :1763-1795), and the
// face of samplePatch the boundary tree finds nearest to it. Ported where the sample lands on a face centre of
// samplePatch, which is then the nearest face at distance zero whatever the tree's order (the recycled inlet a length of
// channel away); a sample anywhere else, another sampleMode or region is refused by name.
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
