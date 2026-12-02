#pragma once
// pointToPointPlanarInterpolation, the host half -- OpenFOAM's DEFAULT mapping for timeVaryingMappedFixedValue and for
// the mappedFile PatchFunction1 (mapMethod absent or `planar*`) -- transcribed with every routine its planar branch
// reaches.
//
// provenance:
//   openfoam: src/meshTools/triSurface/triSurfaceTools/pointToPointPlanarInterpolation.C:49-130 (calcCoordinateSystem),
//                 :201-265 (calcWeights, the planar branch), :322-340 (the constructor: the coordinate system, then the
//                 weights)
//             src/meshTools/triSurface/triSurfaceTools/pointToPointPlanarInterpolationTemplates.C:33-82 (interpolate)
//             src/OpenFOAM/primitives/coordinate/systems/cartesianCS.C:83-91, coordinateSystem.C:249-262 (the
//                 coordinate system of (origin, axis, dirn): an axes rotation), coordinateSystem.H:758-761 and
//                 coordinateSystem.C:398-410 (localPosition = globalToLocal(global, true)),
//                 coordinateSystemTransform.C:39-53, :148-154 and coordinateSystemTemplates.C:89-107 (invTransform of a
//                 field, element by element), transform.H:205-208 (invTransform(tt, v) = v & tt), TensorI.H:1225-1233
//                 (v & t)
//             src/OpenFOAM/primitives/coordinate/rotation/axesRotation.C:68-155 (rotation, order E3_E1), :223-234,
//                 :260-263 (the stored axes, R())
//             src/OpenFOAM/meshes/boundBox/boundBox.C:45-49 (invertedBox), :83-93 (from points); boundBoxI.H:108-112,
//                 :193-196 (centre), :337-341 and :358-364 (add)
//             src/OpenFOAM/primitives/random/Random/RandomTemplates.C:60-71 (position) -- of_random.cuh
//             src/meshTools/triSurface/triSurfaceTools/triSurfaceTools.C:2454-2516 (delaunay2D), :2519-2545 (the
//                 weights in one triangle), :2550-2667 (calcInterpolationWeights)
//             src/meshTools/triSurface/triSurfaceTools/geompack/geompack.C (dtris2 and what it calls) -- geompack.cuh
//             src/OpenFOAM/meshes/primitiveShapes/triangle/triangleI.H:747-892 (nearestPointClassify), :162-165
//                 (centre)
//             src/OpenFOAM/primitives/Vector/VectorI.H:83-117 (magSqr, mag, distSqr, dist), :143-147 (removeCollinear),
//                 :153-176 (inner, cross); VectorSpace/VectorSpaceI.H:476-498 (mag, normalised), :781-790 (v/s)
//             src/OpenFOAM/primitives/ints/int/int.H:50-62 with Scalar/doubleFloat.H:44-59 (min, max)
//             src/OpenFOAM/primitives/Scalar/doubleScalar/doubleScalar.H:58-65 (GREAT, ROOTVGREAT, SMALL, VSMALL,
//                 ROOTVSMALL)
//             src/meshTools/PatchFunction1/MappedFile/MappedFile.C:48 (perturb: getOrDefault, 1e-5)
//   brae:     callers TimeVaryingMappedPatchField::mapPlanar (fv_patch_field.cuh) and cpu::mappedFile::faceValues
//             (mapped_file_cpp.cuh); OFRandom (of_random.cuh); geompack::dtris2 (geompack.cuh)
//
// WHY ALL OF IT. A boundaryData set is usually a regular grid or a ladder of stations, so its Delaunay triangulation is
// full of ties, and OpenFOAM breaks them by perturbing the points pseudo-randomly before geompack triangulates them.
// Which triangle a face centre falls in -- and so its value -- follows from those exact numbers and from geompack's own
// tie rules. brae's earlier version triangulated the UNPERTURBED points with its own Bowyer-Watson (a finite
// super-triangle, degenerate triangles left in its output) and weighted with clamped barycentrics outside a triangle,
// where OpenFOAM takes the nearest point on the nearest triangle. MEASURED on simpleFoam/pitzDailyExptInlet (35
// y-stations at z = 0 and the same 35 at z = 0.173; the face centres lie on the z = 0 row): its first inlet faces read
// epsilon 9813.8, 8629.2, 2008.5, 865.5 where OpenFOAM's read 9635.5, 8539.8, 3886.0, 1517.9. So the coordinate
// system, the perturbation (seed, draw order, bounding box), the triangulation, the nearest-feature weights and the
// arithmetic of each step are OpenFOAM's, in OpenFOAM's operation order.
#include "cf_types.cuh"
#include "geompack.cuh"
#include "of_random.cuh"
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace brae {
namespace planarInterp {

// doubleScalar.H:58-65
constexpr scalar ofGREAT = 1.0e+15;
constexpr scalar ofROOTVGREAT = 1.0e+150;
constexpr scalar ofSMALL = 1.0e-15;
constexpr scalar ofVSMALL = 1.0e-300;
constexpr scalar ofROOTVSMALL = 1.0e-150;

// MappedFile.C:48, `dict.getOrDefault<scalar>("perturb", 1e-5)`: the value a case gets when its entry has no `perturb`.
// The readers apply it where OpenFOAM does, at the dictionary; planarWeights always takes the case's value.
constexpr scalar defaultPerturb = 1.0e-5;

// One destination point's stencil: pointToPointPlanarInterpolation's nearestVertex_[i] and nearestVertexWeight_[i]
// (pointToPointPlanarInterpolation.H), as triSurfaceTools::calcInterpolationWeights fills them. A point inside a
// triangle uses three vertices; nearest to an edge, two, with j[2] = -1 and w[2] = -GREAT; nearest to a vertex, one,
// with j[1] = j[2] = -1 and w[1] = w[2] = -GREAT (triSurfaceTools.C:2608-2646). interpolate() reads them as
// OpenFOAM's interpolate does; a caller must not sum all three slots.
struct Weights
{
    label j[3] = {-1, -1, -1};
    scalar w[3] = {0, 0, 0};
};

// VectorSpaceI.H:488-498: v/mag(v), or zero below ROOTVSMALL
inline vector ofNormalised(const vector& v)
{
    const scalar s = mag(v);
    return s < ofROOTVSMALL ? vector{0, 0, 0} : v/s;
}

// VectorI.H:102-117, self.dist(v2): the components are taken v2 - self, x then y then z
inline scalar ofDist(
    const vector& self,
    const vector& v2)
{
    const scalar dx = v2.x - self.x;
    const scalar dy = v2.y - self.y;
    const scalar dz = v2.z - self.z;
    return std::sqrt(dx*dx + dy*dy + dz*dz);
}

// coordSystem::cartesian as calcCoordinateSystem returns it: the origin and the rotation tensor's three columns. Only
// its localPosition is needed.
struct CoordSystem
{
    vector origin{0, 0, 0};
    vector col0{1, 0, 0};
    vector col1{0, 1, 0};
    vector col2{0, 0, 1};

    // coordinateSystem.C:404-406 invTransform(global - origin_), element by element
    // (coordinateSystemTemplates.C:101-104) as transform.H:207 (v & tt) and TensorI.H:1229-1231: component c is
    // v.x*t.xc + v.y*t.yc + v.z*t.zc, the dot product with column c
    vector localPosition(const vector& global) const
    {
        const vector v = global - origin;
        return vector{dot(v, col0), dot(v, col1), dot(v, col2)};
    }
};

// axesRotation.C:68-155, rotation(axis1, axis2, E3_E1): axis1 the dominant one, local z; axis2 local x. The columns are
// (ax2, ax1 ^ ax2, ax1) (:144-151). The two branches that would guess an orthogonal axis (:89-93, :99-119) need a
// zero-length or a collinear axis2; calcCoordinateSystem hands it e1, of unit length and orthogonal to the normal by
// construction, so they cannot be reached from here -- they are refused rather than ported.
inline CoordSystem axesE3E1(
    const vector& origin,
    const vector& axis1,
    const vector& axis2)
{
    const scalar magAxis1 = mag(axis1);
    scalar magAxis2 = mag(axis2);

    if (magAxis1 < ofROOTVSMALL)
    {
        throw std::runtime_error("brae planar interpolation: the plane's normal has zero length "
                                 "(axesRotation.C:78-84 fatals: dominant coordinate axis cannot have zero length)");
    }

    const vector ax1 = axis1/magAxis1;
    vector ax2 = axis2;

    if (magAxis2 < ofROOTVSMALL)
    {
        throw std::runtime_error("brae planar interpolation: the plane's first axis has zero length; "
                                 "axesRotation.C:89-93 would guess one (findOrthogonal), which brae does not port");
    }

    // VectorI.H:143-147, removeCollinear: ax2 -= (ax2 & ax1)*ax1
    ax2 -= dot(ax2, ax1)*ax1;

    magAxis2 = mag(ax2);

    if (magAxis2 < ofSMALL)
    {
        throw std::runtime_error("brae planar interpolation: the plane's axes are collinear; axesRotation.C:99-119 "
                                 "would guess a second axis (findOrthogonal), which brae does not port");
    }

    // VectorSpaceI.H:384-390, operator/=: each component divided
    ax2 = vector{ax2.x/magAxis2, ax2.y/magAxis2, ax2.z/magAxis2};

    CoordSystem cs;
    cs.origin = origin;
    cs.col0 = ax2;
    cs.col1 = cross(ax1, ax2);
    cs.col2 = ax1;
    return cs;
}

// pointToPointPlanarInterpolation.C:49-130, calcCoordinateSystem: origin points[0]; e1 toward the farthest point; the
// normal from the point farthest from the p0-e1 line; coordSystem::cartesian(p0, n, e1) (:124-129), i.e. an axes
// rotation with the normal as local z and e1 as local x (cartesianCS.C:83-91, coordinateSystem.C:249-262)
inline CoordSystem calcCoordinateSystem(const std::vector<vector>& points)
{
    if (points.size() < 3)
    {
        throw std::runtime_error(
            "brae planar interpolation: need at least 3 non-collinear points for planar interpolation, but only had "
            + std::to_string(points.size()) + " points (pointToPointPlanarInterpolation.C:55-61 fatals identically)");
    }

    const vector& p0 = points[0];

    // Find furthest away point
    long index1 = -1;
    scalar maxDistSqr = ofROOTVSMALL;

    for (std::size_t i = 1; i < points.size(); ++i)
    {
        const scalar mag2 = magSqr(points[i] - p0);

        if (maxDistSqr < mag2)
        {
            maxDistSqr = mag2;
            index1 = static_cast<long>(i);
        }
    }
    if (index1 == -1)
    {
        throw std::runtime_error("brae planar interpolation: cannot find any point that is different from the first "
                                 "point; are all the points coincident? (pointToPointPlanarInterpolation.C:79-85 "
                                 "fatals identically)");
    }

    const vector e1 = ofNormalised(points[static_cast<std::size_t>(index1)] - p0);

    // Find point that is furthest perpendicular distance from the p0-p1 line
    long index2 = -1;
    maxDistSqr = ofROOTVSMALL;
    for (std::size_t i = 1; i < points.size(); i++)
    {
        if (static_cast<long>(i) != index1)
        {
            vector e2 = points[i] - p0;
            // VectorI.H:143-147, removeCollinear
            e2 -= dot(e2, e1)*e1;

            const scalar mag2 = magSqr(e2);

            if (maxDistSqr < mag2)
            {
                maxDistSqr = mag2;
                index2 = static_cast<long>(i);
            }
        }
    }
    if (index2 == -1)
    {
        throw std::runtime_error("brae planar interpolation: cannot find points that define a plane with a valid "
                                 "normal; are all the points on a single line instead of a plane? "
                                 "(pointToPointPlanarInterpolation.C:108-115 fatals identically)");
    }

    const vector n = ofNormalised(cross(e1, points[static_cast<std::size_t>(index2)] - p0));

    return axesE3E1(p0, n, e1);
}

// One triangle's nearest point to p, classified: triangleI.H:747-892 (Ericson, Real-time collision detection,
// p136-142). hit is true only in the face region; nearType 0 NONE, 1 POINT, 2 EDGE (triangle.H:197-202); nearLabel the
// vertex, or the edge counted from its first vertex (edge 2 runs from c to a).
struct NearestHit
{
    bool hit = false;
    vector point{0, 0, 0};
    scalar distance = 0;
    int nearType = 0;
    label nearLabel = -1;
};

constexpr int nearNONE = 0;
constexpr int nearPOINT = 1;
constexpr int nearEDGE = 2;

inline NearestHit nearestPointClassify(
    const vector& a,
    const vector& b,
    const vector& c,
    const vector& p)
{
    NearestHit r;

    // Check if P in vertex region outside A
    const vector ab = b - a;
    const vector ac = c - a;
    const vector ap = p - a;

    const scalar d1 = dot(ab, ap);
    const scalar d2 = dot(ac, ap);

    if (d1 <= 0.0 && d2 <= 0.0)
    {
        // barycentric coordinates (1, 0, 0)
        r.nearType = nearPOINT;
        r.nearLabel = 0;
        r.point = a;
        r.distance = mag(a - p);
        return r;
    }

    // Check if P in vertex region outside B
    const vector bp = p - b;
    const scalar d3 = dot(ab, bp);
    const scalar d4 = dot(ac, bp);

    if (d3 >= 0.0 && d4 <= d3)
    {
        // barycentric coordinates (0, 1, 0)
        r.nearType = nearPOINT;
        r.nearLabel = 1;
        r.point = b;
        r.distance = mag(b - p);
        return r;
    }

    // Check if P in edge region of AB, if so return projection of P onto AB
    const scalar vc = d1*d4 - d3*d2;

    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0)
    {
        if ((d1 - d3) < ofROOTVSMALL)
        {
            // Degenerate triangle, for d1 = d3, a_ and b_ are likely coincident
            r.nearType = nearPOINT;
            r.nearLabel = 0;
            r.point = a;
            r.distance = mag(a - p);
            return r;
        }

        // barycentric coordinates (1-v, v, 0)
        const scalar v = d1/(d1 - d3);

        const vector nearPt = a + v*ab;
        r.nearType = nearEDGE;
        r.nearLabel = 0;
        r.point = nearPt;
        r.distance = mag(nearPt - p);
        return r;
    }

    // Check if P in vertex region outside C
    const vector cp = p - c;
    const scalar d5 = dot(ab, cp);
    const scalar d6 = dot(ac, cp);

    if (d6 >= 0.0 && d5 <= d6)
    {
        // barycentric coordinates (0, 0, 1)
        r.nearType = nearPOINT;
        r.nearLabel = 2;
        r.point = c;
        r.distance = mag(c - p);
        return r;
    }

    // Check if P in edge region of AC, if so return projection of P onto AC
    const scalar vb = d5*d2 - d1*d6;

    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0)
    {
        if ((d2 - d6) < ofROOTVSMALL)
        {
            // Degenerate triangle, for d2 = d6, a_ and c_ are likely coincident
            r.nearType = nearPOINT;
            r.nearLabel = 0;
            r.point = a;
            r.distance = mag(a - p);
            return r;
        }

        // barycentric coordinates (1-w, 0, w)
        const scalar w = d2/(d2 - d6);

        const vector nearPt = a + w*ac;
        r.nearType = nearEDGE;
        r.nearLabel = 2;
        r.point = nearPt;
        r.distance = mag(nearPt - p);
        return r;
    }

    // Check if P in edge region of BC, if so return projection of P onto BC
    const scalar va = d3*d6 - d5*d4;

    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0)
    {
        if (((d4 - d3) + (d5 - d6)) < ofROOTVSMALL)
        {
            // Degenerate triangle, for (d4 - d3) = (d6 - d5), b_ and c_ are likely coincident
            r.nearType = nearPOINT;
            r.nearLabel = 1;
            r.point = b;
            r.distance = mag(b - p);
            return r;
        }

        // barycentric coordinates (0, 1-w, w)
        const scalar w = (d4 - d3)/((d4 - d3) + (d5 - d6));

        const vector nearPt = b + w*(c - b);
        r.nearType = nearEDGE;
        r.nearLabel = 1;
        r.point = nearPt;
        r.distance = mag(nearPt - p);
        return r;
    }

    // P inside face region. Compute Q through its barycentric coordinates (u, v, w)

    if ((va + vb + vc) < ofROOTVSMALL)
    {
        // Degenerate triangle, return the centre because no edge or points are closest. A HIT, as OpenFOAM's is
        // (triangleI.H:872-880), so calcInterpolationWeights stops at it. The centre is triangleI.H:162-165.
        const vector nearPt = (1.0/3.0)*(a + b + c);
        r.hit = true;
        r.nearType = nearNONE;
        r.nearLabel = -1;
        r.point = nearPt;
        r.distance = mag(nearPt - p);
        return r;
    }

    const scalar denom = 1.0/(va + vb + vc);
    const scalar v = vb * denom;
    const scalar w = vc * denom;

    // = u*a + v*b + w*c, u = va*denom = 1.0 - v - w

    const vector nearPt = a + ab*v + ac*w;
    r.hit = true;
    r.nearType = nearNONE;
    r.nearLabel = -1;
    r.point = nearPt;
    r.distance = mag(nearPt - p);
    return r;
}

// triSurfaceTools.C:2519-2545: the weights of p in triangle (a, b, c), each the distance from the opposite edge over
// the vertex's own, along the in-plane inward edge normal. Not normalised: their sum is 1 only to round-off.
inline void triangleWeights(
    const vector& a,
    const vector& b,
    const vector& c,
    const vector& p,
    scalar weights[3])
{
    // calculate triangle edge vectors and triangle face normal
    // the 'i':th edge is opposite node i
    vector edge[3];
    edge[0] = c - b;
    edge[1] = a - c;
    edge[2] = b - a;

    const vector triangleFaceNormal = cross(edge[1], edge[2]);

    // calculate edge normal (pointing inwards)
    vector normal[3];
    for (int i = 0; i < 3; i++)
    {
        normal[i] = ofNormalised(cross(triangleFaceNormal, edge[i]));
    }

    // max(VSMALL, x) is int.H:59-62's (x < VSMALL) ? VSMALL : x
    const scalar den0 = dot(normal[0], edge[1]);
    const scalar den1 = dot(normal[1], edge[2]);
    const scalar den2 = dot(normal[2], edge[0]);
    weights[0] = dot(p - b, normal[0]) / (den0 < ofVSMALL ? ofVSMALL : den0);
    weights[1] = dot(p - c, normal[1]) / (den1 < ofVSMALL ? ofVSMALL : den1);
    weights[2] = dot(p - a, normal[2]) / (den2 < ofVSMALL ? ofVSMALL : den2);
}

// A triSurface as delaunay2D builds it: labelledTri faces (region 0, not kept) on points (x, y, 0)
struct TriSurface
{
    std::vector<label> faces;      // 3 per triangle, in dtris2's order
    std::vector<vector> points;
};

// triSurfaceTools.C:2454-2516, delaunay2D: geompack's dtris2 on the 2-D points, then the trim to the triangles it made
// and the 1-based to 0-based vertex numbering. dtris2 permutes its copy of the points and restores it; the surface's
// points are built from the caller's list, z = 0.
inline TriSurface delaunay2D(
    const std::vector<scalar>& ptsX,
    const std::vector<scalar>& ptsY)
{
    const std::size_t nPts = ptsX.size();

    // Vertices in geompack notation
    std::vector<double> geompackVertices(2*nPts);
    std::size_t doubleI = 0;
    for (std::size_t i = 0; i < nPts; ++i)
    {
        geompackVertices[doubleI++] = ptsX[i];
        geompackVertices[doubleI++] = ptsY[i];
    }

    // Storage for triangles (:2467-2469: m2*3*n entries each)
    const int m2 = 3;
    std::vector<int> triangle_node(static_cast<std::size_t>(m2)*3*nPts);
    std::vector<int> triangle_neighbor(static_cast<std::size_t>(m2)*3*nPts);

    // Triangulate
    int nTris = 0;
    const int err = geompack::dtris2(
        static_cast<int>(nPts),
        geompackVertices.data(),
        &nTris,
        triangle_node.data(),
        triangle_neighbor.data());

    if (err != 0)
    {
        throw std::runtime_error("brae planar interpolation: Failed dtris2 with vertices:" + std::to_string(nPts)
                                 + " (geompack error " + std::to_string(err) + "; triSurfaceTools.C:2482-2487 "
                                 "aborts identically)");
    }

    // Trim
    triangle_node.resize(3*static_cast<std::size_t>(nTris));

    // Convert to triSurface.
    TriSurface s;
    s.faces.resize(3*static_cast<std::size_t>(nTris));
    for (std::size_t i = 0; i < static_cast<std::size_t>(nTris); ++i)
    {
        s.faces[3*i] = triangle_node[3*i] - 1;
        s.faces[3*i+1] = triangle_node[3*i+1] - 1;
        s.faces[3*i+2] = triangle_node[3*i+2] - 1;
    }

    s.points.resize(nPts);
    for (std::size_t i = 0; i < nPts; ++i)
    {
        s.points[i] = vector{ptsX[i], ptsY[i], 0.0};
    }

    return s;
}

// triSurfaceTools.C:2550-2667, calcInterpolationWeights: a linear search over the triangles in order. The first one
// whose face region holds the sample point wins outright; otherwise the nearest so far (strictly nearer) is kept, as
// its vertex (weight 1) or as its edge (weights 1 - s and s, s the distance along the edge, capped at 1).
inline std::vector<Weights> calcInterpolationWeights(
    const TriSurface& s,
    const std::vector<vector>& samplePts)
{
    std::vector<Weights> allWeights(samplePts.size());

    const std::vector<vector>& points = s.points;
    const std::size_t nFaces = s.faces.size()/3;

    for (std::size_t i = 0; i < samplePts.size(); ++i)
    {
        const vector& samplePt = samplePts[i];

        Weights& wt = allWeights[i];
        label* verts = wt.j;
        scalar* weights = wt.w;

        scalar minDistance = ofGREAT;
        // OpenFOAM leaves verts and weights unset when no triangle comes nearer than GREAT; that is undefined there,
        // so it is refused here
        bool found = false;

        for (std::size_t fi = 0; fi < nFaces; ++fi)
        {
            const label f[3] = {s.faces[3*fi], s.faces[3*fi+1], s.faces[3*fi+2]};
            const vector& ta = points[static_cast<std::size_t>(f[0])];
            const vector& tb = points[static_cast<std::size_t>(f[1])];
            const vector& tc = points[static_cast<std::size_t>(f[2])];

            const NearestHit nearest = nearestPointClassify(ta, tb, tc, samplePt);

            if (nearest.hit)
            {
                // samplePt inside triangle
                verts[0] = f[0];
                verts[1] = f[1];
                verts[2] = f[2];

                triangleWeights(ta, tb, tc, nearest.point, weights);
                found = true;

                break;
            }
            else if (nearest.distance < minDistance)
            {
                minDistance = nearest.distance;
                found = true;

                // Outside triangle. Store nearest.

                if (nearest.nearType == nearPOINT)
                {
                    verts[0] = f[nearest.nearLabel];
                    weights[0] = 1;
                    verts[1] = -1;
                    weights[1] = -ofGREAT;
                    verts[2] = -1;
                    weights[2] = -ofGREAT;
                }
                else if (nearest.nearType == nearEDGE)
                {
                    // f.fcIndex(nearLabel): the next vertex, wrapping
                    verts[0] = f[nearest.nearLabel];
                    verts[1] = f[nearest.nearLabel == 2 ? 0 : nearest.nearLabel + 1];
                    verts[2] = -1;

                    const vector& p0 = points[static_cast<std::size_t>(verts[0])];
                    const vector& p1 = points[static_cast<std::size_t>(verts[1])];

                    // min(1, x) is int.H:53-56's (1 < x) ? 1 : x
                    const scalar ratio = ofDist(nearest.point, p0)/ofDist(p1, p0);
                    const scalar sEdge = (1 < ratio) ? scalar(1) : ratio;

                    // Interpolate
                    weights[0] = 1 - sEdge;
                    weights[1] = sEdge;
                    weights[2] = -ofGREAT;
                }
                else
                {
                    // triangle. Can only happen because of truncation errors.
                    verts[0] = f[0];
                    verts[1] = f[1];
                    verts[2] = f[2];

                    triangleWeights(ta, tb, tc, nearest.point, weights);

                    break;
                }
            }
        }

        if (!found)
        {
            throw std::runtime_error("brae planar interpolation: no triangle lies within GREAT of destination point "
                                     + std::to_string(i) + "; OpenFOAM's weights are left unset there "
                                     "(triSurfaceTools.C:2563-2666)");
        }
    }

    return allWeights;
}

// The planar weights of each destination point from the source points: pointToPointPlanarInterpolation's constructor
// (:322-340) with nearestOnly false -- calcCoordinateSystem, then calcWeights' planar branch (:201-265). `perturb` is
// the case's MappedFile `perturb` entry (MappedFile.C:48, defaultPerturb when absent).
inline std::vector<Weights> planarWeights(
    const std::vector<vector>& srcPts,
    const std::vector<vector>& dstPts,
    scalar perturb)
{
    const CoordSystem referenceCS = calcCoordinateSystem(srcPts);

    // :203-204, the source points in the local system, 3-D
    std::vector<vector> localVertices(srcPts.size());
    for (std::size_t i = 0; i < srcPts.size(); ++i)
    {
        localVertices[i] = referenceCS.localPosition(srcPts[i]);
    }

    // :206-207, boundBox(localVertices, true): from the inverted box (boundBox.C:45-49, boundBoxI.H:108-112), each
    // point added (boundBoxI.H:337-341, :358-364) through the component-wise min and max of int.H:53-56 and :59-62 --
    // (a < b) ? a : b and (b < a) ? a : b. The reduce is a no-op on one process. centre() is 0.5*(min + max)
    // (boundBoxI.H:193-196)
    vector bbMin{ofROOTVGREAT, ofROOTVGREAT, ofROOTVGREAT};
    vector bbMax{-ofROOTVGREAT, -ofROOTVGREAT, -ofROOTVGREAT};
    for (const vector& p : localVertices)
    {
        bbMin = vector{
            (bbMin.x < p.x) ? bbMin.x : p.x,
            (bbMin.y < p.y) ? bbMin.y : p.y,
            (bbMin.z < p.z) ? bbMin.z : p.z};
        bbMax = vector{
            (p.x < bbMax.x) ? bbMax.x : p.x,
            (p.y < bbMax.y) ? bbMax.y : p.y,
            (p.z < bbMax.z) ? bbMax.z : p.z};
    }
    const vector bbMid = 0.5*(bbMin + bbMax);

    // :215-221, the perturbation that breaks ties on regular point sets: one Random(123456) per interpolator, three
    // scalar01 draws per point (x, y, z, of_random.cuh position), all of the 3-D local vector perturbed although only
    // x and y are triangulated
    // CONTROL BRAE_CONTROL_PLANAR_PERTURB_OFF=1: the points triangulated unperturbed, as brae's former port did -- the gate
    // holding the mapped values to OpenFOAM's must see it (tests/tvm_planar_vs_openfoam.sh)
    static const bool perturbOff = std::getenv("BRAE_CONTROL_PLANAR_PERTURB_OFF") != nullptr;
    OFRandom rndGen(123456);
    for (std::size_t i = 0; i < localVertices.size(); ++i)
    {
        if (!perturbOff)
        {
            localVertices[i] += perturb*(rndGen.position(bbMin, bbMax) - bbMid);
        }
    }

    // :224-231, the triangulation of the perturbed local x and y
    std::vector<scalar> localX(localVertices.size());
    std::vector<scalar> localY(localVertices.size());
    for (std::size_t i = 0; i < localVertices.size(); ++i)
    {
        localX[i] = localVertices[i].x;
        localY[i] = localVertices[i].y;
    }

    const TriSurface s = delaunay2D(localX, localY);

    // :233-234, the destination points in the local system, 3-D and unperturbed
    std::vector<vector> localFaceCentres(dstPts.size());
    for (std::size_t i = 0; i < dstPts.size(); ++i)
    {
        localFaceCentres[i] = referenceCS.localPosition(dstPts[i]);
    }

    // :259-265
    return calcInterpolationWeights(s, localFaceCentres);
}

// pointToPointPlanarInterpolationTemplates.C:51-80, interpolate: one, two or three source values, by how many vertices
// the stencil holds. Templates.C:40-46 refuses a source field whose size is not the point count; both callers have
// already refused that (foam_field_reader.cuh readTimeVaryingMapped, mapped_file_cpp.cuh faceValues).
template <typename T>
std::vector<T> interpolate(
    const std::vector<Weights>& W,
    const std::vector<T>& sourceFld)
{
    std::vector<T> fld(W.size());

    for (std::size_t i = 0; i < W.size(); ++i)
    {
        const label* verts = W[i].j;
        const scalar* w = W[i].w;

        if (verts[1] == -1)
        {
            // Use vertex (0) only
            fld[i] = sourceFld[static_cast<std::size_t>(verts[0])];
        }
        else if (verts[2] == -1)
        {
            // Use vertex (0,1)
            fld[i] =
            (
                w[0]*sourceFld[static_cast<std::size_t>(verts[0])]
              + w[1]*sourceFld[static_cast<std::size_t>(verts[1])]
            );
        }
        else
        {
            // Use vertex (0,1,2)
            fld[i] =
            (
                w[0]*sourceFld[static_cast<std::size_t>(verts[0])]
              + w[1]*sourceFld[static_cast<std::size_t>(verts[1])]
              + w[2]*sourceFld[static_cast<std::size_t>(verts[2])]
            );
        }
    }
    return fld;
}

} // namespace planarInterp
} // namespace brae
