#pragma once
// OpenFOAM's searchableSurfaces as a geometry dictionary builds them, for the one surface type ported --
// searchablePlane -- and the two queries surfaceDisplacement makes of them: the nearest point within a radius, and the
// first surface a line meets. The host reference.
//
// provenance:
//   openfoam: src/meshTools/searchableSurfaces/searchableSurfaces/searchableSurfaces.C:195-306 (the dictionary
//                 constructor: every entry a sub-dictionary, each surface by its `type`), :331-348
//                 (findAnyIntersection), :396-413 (findNearest)
//             src/meshTools/searchableSurfaces/searchableSurfacesQueries/searchableSurfacesQueries.C:121-179
//                 (findAnyIntersection: the surfaces in order, a point's first hit kept), :348-397 (findNearest: the
//                 radius shrunk to each hit, so a later surface wins only when it is as near or nearer)
//             src/meshTools/searchableSurfaces/searchablePlane/searchablePlane.C:36-50 (the type names
//                 searchablePlane and plane), :55-78 (findLine), :155-179 (findNearest), :198-206 (findLineAny)
//             src/OpenFOAM/primitives/Vector/VectorI.H:102-117 (distSqr)
//   tests:    tests/bc_rows/rows_point.py b_surface_displacement, against OpenFOAM v2412.
//
// NOT PORTED, refused by name where the dictionary is read: every searchable surface type but searchablePlane (a
// triSurfaceMesh, a box, a sphere, ...), whose queries -- a tree search, a closed surface's inside -- move a point
// elsewhere.
#include "cf_types.cuh"
#include "foam_dict.cuh"
#include "plane_cpp.cuh"
#include <stdexcept>
#include <string>
#include <vector>

namespace brae {

// pointIndexHit: hit or miss, and the point (set by findNearest on a miss too)
struct PointIndexHit
{
    bool hit = false;
    vector point{0, 0, 0};
};

// searchablePlane: an infinite plane
class SearchablePlane
{
public:
    explicit SearchablePlane(const Plane& p)
    :
        plane_(p)
    {}

    // findNearest for one sample: the plane's nearest point, a hit when it lies within the radius (a distance squared
    // larger than nearestDistSqr misses, :168-177)
    PointIndexHit findNearest(
        const vector& sample,
        scalar nearestDistSqr) const
    {
        PointIndexHit info;
        info.point = plane_.nearestPoint(sample);
        info.hit = !(magSqr(sample - info.point) > nearestDistSqr);
        return info;
    }

    // findLine(start, end): t along end - start where the line meets the plane, a hit for t in [0, 1]
    PointIndexHit findLine(
        const vector& start,
        const vector& end) const
    {
        PointIndexHit info;
        const vector vec = end - start;
        const scalar t = plane_.normalIntersect(start, vec);
        if (t < 0 || t > 1)
        {
            info.hit = false;
            info.point = vector{0, 0, 0};
        }
        else
        {
            info.hit = true;
            info.point = start + t*vec;
        }
        return info;
    }

private:
    Plane plane_;
};

class SearchableSurfaces
{
public:
    // searchableSurfaces(io, topDict, true): one surface per entry of `geometry`, in the dictionary's order
    static SearchableSurfaces fromDict(
        const FoamDict& topDict,
        const std::string& who)
    {
        SearchableSurfaces s;
        if (!topDict.leaves.empty())
        {
            throw std::runtime_error(who + ": `geometry` holds the entry `" + topDict.leaves.front().first + "`, which "
                                     "is not a dictionary; OpenFOAM stops (searchableSurfaces.C:212-219).");
        }
        for (const auto& entry : topDict.subs)
        {
            const std::string& name = entry.first;
            const FoamDict& d = entry.second;
            const std::string type = d.wordOr("type", "");
            if (type.empty())
            {
                throw std::runtime_error(who + ": the surface `" + name + "` of `geometry` has no `type`; OpenFOAM "
                                         "reads it with get<word> (searchableSurfaces.C:237).");
            }
            // searchablePlane registers itself as `searchablePlane` and as `plane` (searchablePlane.C:36-50)
            if (type != "searchablePlane" && type != "plane")
            {
                throw std::runtime_error(who + ": the surface `" + name + "` of `geometry` is `" + type + "`. Only "
                                         "searchablePlane (type searchablePlane or plane) is ported; another surface "
                                         "finds its nearest points and intersections by its own search; refused.");
            }
            s.surfaces_.emplace_back(Plane::fromDict(d, who + " surface " + name));
        }
        return s;
    }

    std::size_t size() const
    {
        return surfaces_.size();
    }

    // findNearest(samples, nearestDistSqr, ...): per sample, every surface in order, the radius shrunk to each hit's
    // distance squared
    std::vector<PointIndexHit> findNearest(
        const std::vector<vector>& samples,
        const std::vector<scalar>& nearestDistSqr) const
    {
        std::vector<PointIndexHit> nearestInfo(samples.size());
        std::vector<scalar> minDistSqr(nearestDistSqr);
        for (const SearchablePlane& surface : surfaces_)
        {
            for (std::size_t i = 0; i < samples.size(); ++i)
            {
                const PointIndexHit h = surface.findNearest(samples[i], minDistSqr[i]);
                if (h.hit)
                {
                    minDistSqr[i] = magSqr(samples[i] - h.point);
                    nearestInfo[i] = h;
                }
            }
        }
        return nearestInfo;
    }

    // findAnyIntersection(start, end, ...): per line, the first surface in order that it meets (findLineAny, which
    // is findLine on a plane)
    std::vector<PointIndexHit> findAnyIntersection(
        const std::vector<vector>& start,
        const std::vector<vector>& end) const
    {
        std::vector<PointIndexHit> hitInfo(start.size());
        for (std::size_t i = 0; i < start.size(); ++i)
        {
            for (const SearchablePlane& surface : surfaces_)
            {
                const PointIndexHit h = surface.findLine(start[i], end[i]);
                if (h.hit)
                {
                    hitInfo[i] = h;
                    break;
                }
            }
        }
        return hitInfo;
    }

private:
    std::vector<SearchablePlane> surfaces_;
};

} // namespace brae
