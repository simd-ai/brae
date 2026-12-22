// OpenFOAM's faceAreaWeightAMI, the host reference -- see face_area_weight_ami_cpp.cuh.
#include "inter_phase_time.cuh"
#include <functional>
#include <queue>
#include <chrono>
#include <cstdint>
#include <exception>
#include <thread>
#include <utility>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <optional>
#include "face_area_weight_ami_cpp.cuh"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace brae {
namespace cpu {
namespace ami {

namespace {

constexpr scalar ROOTVSMALL = 1.0e-150;
constexpr scalar GREAT = 1.0e+15;
constexpr scalar PI = 3.14159265358979323846;
// faceAreaIntersect.C: Foam::scalar Foam::faceAreaIntersect::tol = 1e-6
constexpr scalar INTERSECT_TOL = 1e-6;

// VectorI.H normalise(): zero below ROOTVSMALL, else divided by its magnitude
vector normalised(const vector& v)
{
    const scalar s = mag(v);
    if (s < ROOTVSMALL)
    {
        return vector{0, 0, 0};
    }
    return v/s;
}

scalar clampUnit(scalar c)
{
    return (c < -1) ? scalar(-1) : (1 < c) ? scalar(1) : c;
}

// triangle<>::areaNormal: 0.5*((p1 - p0)^(p2 - p0))
vector triAreaNormal(
    const vector& p0,
    const vector& p1,
    const vector& p2)
{
    return 0.5*cross(p1 - p0, p2 - p0);
}

struct Tri
{
    vector p[3];
};

// triPoints::mag and ::centre are the triangle's
scalar triMag(const Tri& t)
{
    return mag(triAreaNormal(t.p[0], t.p[1], t.p[2]));
}

label fcIndex(
    label i,
    label n)
{
    return (i == n - 1) ? 0 : i + 1;
}

label rcIndex(
    label i,
    label n)
{
    return (i == 0) ? n - 1 : i - 1;
}

// face::calcEdgeVectors
std::vector<vector> edgeVectors(
    const std::vector<label>& f,
    const std::vector<vector>& points)
{
    const label n = static_cast<label>(f.size());
    std::vector<vector> e(static_cast<std::size_t>(n));
    for (label i = 0; i < n; ++i)
    {
        e[i] = normalised(points[f[fcIndex(i, n)]] - points[f[i]]);
    }
    return e;
}

// face::mostConcaveAngle
label mostConcaveAngle(
    const std::vector<label>& f,
    const std::vector<vector>& points,
    const std::vector<vector>& edges,
    scalar& maxAngle)
{
    const vector n = faceAreaNormal(f, points);
    const label nE = static_cast<label>(edges.size());
    label index = 0;
    maxAngle = -GREAT;
    for (label i = 0; i < nE; ++i)
    {
        const vector& leftEdge = edges[rcIndex(i, nE)];
        const vector& rightEdge = edges[i];
        const vector edgeNormal = cross(rightEdge, leftEdge);
        const scalar edgeCos = dot(leftEdge, rightEdge);
        const scalar edgeAngle = std::acos(clampUnit(edgeCos));
        scalar angle;
        if (dot(edgeNormal, n) > 0)
        {
            angle = PI + edgeAngle;
        }
        else
        {
            angle = PI - edgeAngle;
        }
        if (angle > maxAngle)
        {
            maxAngle = angle;
            index = i;
        }
    }
    return index;
}

// faceAreaIntersect::triSliceWithPlane
void triSliceWithPlane(
    const Tri& tri,
    const vector& origin,
    const vector& normal,
    Tri* tris,
    label& nTris,
    scalar len)
{
    scalar d[3];
    label nCoPlanar = 0;
    label nPos = 0;
    label posI = -1;
    label negI = -1;
    label copI = -1;
    for (label i = 0; i < 3; ++i)
    {
        d[i] = dot(tri.p[i] - origin, normal);
        if (std::fabs(d[i]) < INTERSECT_TOL*len)
        {
            nCoPlanar++;
            copI = i;
            d[i] = 0.0;
        }
        else
        {
            if (d[i] > 0)
            {
                nPos++;
                posI = i;
            }
            else
            {
                negI = i;
            }
        }
    }
    // faceAreaIntersectI.H planeIntersection: (dp*t[negI] - dn*t[posI])/(-dn + dp)
    auto planeIntersection = [&](label nI, label pI)
    {
        const scalar dp = d[pI];
        const scalar dn = d[nI];
        return (dp*tri.p[nI] - dn*tri.p[pI])/(-dn + dp);
    };
    auto setTri = [&](const vector& a, const vector& b, const vector& c)
    {
        Tri& t = tris[nTris++];
        t.p[0] = a;
        t.p[1] = b;
        t.p[2] = c;
    };
    if ((nPos == 3) || ((nPos == 2) && (nCoPlanar == 1)) || ((nPos == 1) && (nCoPlanar == 2)))
    {
        tris[nTris++] = tri;
    }
    else if ((nPos == 2) && (nCoPlanar == 0))
    {
        const label i0 = negI;
        const label i1 = fcIndex(i0, 3);
        const label i2 = fcIndex(i1, 3);
        const vector p01 = planeIntersection(i0, i1);
        const vector p02 = planeIntersection(i0, i2);
        setTri(tri.p[i1], tri.p[i2], p02);
        setTri(tri.p[i1], p02, p01);
    }
    else if (nPos == 1)
    {
        const label i0 = posI;
        if (nCoPlanar == 0)
        {
            const label i1 = fcIndex(i0, 3);
            const label i2 = fcIndex(i1, 3);
            const vector p01 = planeIntersection(i1, i0);
            const vector p02 = planeIntersection(i2, i0);
            setTri(tri.p[i0], p01, p02);
        }
        else
        {
            const label i1 = negI;
            const label i2 = copI;
            const vector p01 = planeIntersection(i1, i0);
            if (fcIndex(i0, 3) == i1)
            {
                setTri(tri.p[i0], p01, tri.p[i2]);
            }
            else
            {
                setTri(tri.p[i0], tri.p[i2], p01);
            }
        }
    }
}

// faceAreaIntersect::triangleIntersect, the area half (the centroid is not used by the weights)
void triangleIntersect(
    const Tri& src,
    const vector& tgt0,
    const vector& tgt1,
    const vector& tgt2,
    const vector& n,
    scalar& area)
{
    Tri workTris1[10];
    label nWorkTris1 = 0;
    Tri workTris2[10];
    label nWorkTris2 = 0;

    const scalar srcArea = triMag(src);
    if (srcArea < ROOTVSMALL)
    {
        return;
    }
    const scalar t = std::sqrt(srcArea);
    // edge 0
    {
        const scalar s = mag(tgt1 - tgt0);
        if (s < ROOTVSMALL)
        {
            return;
        }
        const vector n0 = cross(tgt0 - tgt1, (-s)*n);
        const scalar magSqrN0 = magSqr(n0);
        if (magSqrN0 < ROOTVSMALL)
        {
            return;
        }
        triSliceWithPlane(src, tgt0, n0/std::sqrt(magSqrN0), workTris1, nWorkTris1, t);
    }
    if (nWorkTris1 == 0)
    {
        return;
    }
    // edge 1
    {
        const scalar s = mag(tgt2 - tgt1);
        if (s < ROOTVSMALL)
        {
            return;
        }
        const vector n1 = cross(tgt1 - tgt2, (-s)*n);
        const scalar magSqrN1 = magSqr(n1);
        if (magSqrN1 < ROOTVSMALL)
        {
            return;
        }
        const vector nn = n1/std::sqrt(magSqrN1);
        nWorkTris2 = 0;
        for (label i = 0; i < nWorkTris1; ++i)
        {
            triSliceWithPlane(workTris1[i], tgt1, nn, workTris2, nWorkTris2, t);
        }
        if (nWorkTris2 == 0)
        {
            return;
        }
    }
    // edge 2
    {
        const scalar s = mag(tgt2 - tgt0);
        if (s < ROOTVSMALL)
        {
            return;
        }
        const vector n2 = cross(tgt2 - tgt0, (-s)*n);
        const scalar magSqrN2 = magSqr(n2);
        if (magSqrN2 < ROOTVSMALL)
        {
            return;
        }
        const vector nn = n2/std::sqrt(magSqrN2);
        nWorkTris1 = 0;
        for (label i = 0; i < nWorkTris2; ++i)
        {
            triSliceWithPlane(workTris2[i], tgt2, nn, workTris1, nWorkTris1, t);
        }
        for (label i = 0; i < nWorkTris1; ++i)
        {
            area += triMag(workTris1[i]);
        }
    }
}

struct PatchGeom
{
    std::vector<std::vector<std::vector<label>>> tris;
    std::vector<vector> normals;
    std::vector<scalar> magSf;
    // primitivePatch::faceFaces, in PrimitivePatch::calcAddressing's order: the kept topology's where one was
    // handed in (PatchTopology), this structure's own otherwise
    const std::vector<std::vector<label>>* faceFacesOf = nullptr;
    std::vector<std::vector<label>> faceFacesOwn;
    const std::vector<std::vector<label>>& faceFaces() const { return *faceFacesOf; }
};

// advancingFrontAMI::triangulatePatch with tmMesh and areaNormalisationMode project, and the face
// normals primitivePatch::faceNormals gives (face::unitNormal)
// primitivePatch::faceFaces of a patch, from its faces alone
void faceNeighbours(
    const Patch& p,
    std::vector<std::vector<label>>& faceFaces)
{
    const std::size_t n = p.faces.size();
    std::unordered_map<label, std::vector<label>> pointFaces;
    for (std::size_t f = 0; f < n; ++f)
    {
        for (const label v : p.faces[f])
        {
            pointFaces[v].push_back(static_cast<label>(f));
        }
    }
    auto edgeOf = [&](std::size_t f, std::size_t k)
    {
        const std::vector<label>& face = p.faces[f];
        return std::pair<label, label>(face[k], face[(k + 1) % face.size()]);
    };
    auto sameEdge = [](const std::pair<label, label>& a, const std::pair<label, label>& b)
    {
        return (a.first == b.first && a.second == b.second) || (a.first == b.second && a.second == b.first);
    };
    std::vector<std::vector<char>> detected(n);
    for (std::size_t f = 0; f < n; ++f)
    {
        detected[f].assign(p.faces[f].size(), 0);
    }
    faceFaces.assign(n, {});
    for (std::size_t f = 0; f < n; ++f)
    {
        for (std::size_t k = 0; k < p.faces[f].size(); ++k)
        {
            if (detected[f][k]) continue;
            const std::pair<label, label> e = edgeOf(f, k);
            for (const label nb : pointFaces[e.first])
            {
                if (nb <= static_cast<label>(f)) continue;
                const std::size_t nbi = static_cast<std::size_t>(nb);
                for (std::size_t kk = 0; kk < p.faces[nbi].size(); ++kk)
                {
                    if (sameEdge(edgeOf(nbi, kk), e))
                    {
                        faceFaces[f].push_back(nb);
                        faceFaces[nbi].push_back(static_cast<label>(f));
                        detected[nbi][kk] = 1;
                    }
                }
            }
        }
    }
}

PatchGeom geometry(
    const Patch& p,
    PatchTopology* kept)
{
    const std::vector<vector>& pts = *p.points;
    PatchGeom g;
    const std::size_t n = p.faces.size();
    std::optional<interPhase::Nested> part;
    part.emplace("ami set-up: triangles, normals and areas");
    g.tris.resize(n);
    g.normals.resize(n);
    g.magSf.resize(n);
    for (std::size_t f = 0; f < n; ++f)
    {
        const std::vector<label>& face = p.faces[f];
        faceTriangles(face, pts, g.tris[f]);
        g.normals[f] = normalised(faceAreaNormal(face, pts));
        scalar m = 0;
        for (const std::vector<label>& t : g.tris[f])
        {
            m += dot(triAreaNormal(pts[t[0]], pts[t[1]], pts[t[2]]), g.normals[f]);
        }
        g.magSf[f] = m;
    }

    // PrimitivePatch::calcAddressing (PrimitivePatchAddressing.C). Faces in order; for each edge of a
    // face (edge k = (f[k], f[k+1])) not already registered by a lower face, every HIGHER face of
    // pointFaces[edge start] -- ascending, as calcPointFaces fills it -- carrying the same edge is a
    // neighbour, recorded both ways. The advancing front walks these lists in this order, and the
    // order decides which target faces it reaches.
    part.emplace("ami set-up: the patch's face neighbours (faceFaces)");
    // BRAE_CONTROL_AMI_TOPOLOGY_REBUILT=1 builds them at every update, as before. BRAE_CONTROL_AMI_TOPOLOGY_STALE=1
    // is a gate's CONTROL, deliberately wrong: a kept topology is taken without asking whether its faces are
    // this patch's.
    static const bool rebuilt = std::getenv("BRAE_CONTROL_AMI_TOPOLOGY_REBUILT") != nullptr;
    static const bool stale = std::getenv("BRAE_CONTROL_AMI_TOPOLOGY_STALE") != nullptr;
    // BRAE_CONTROL_AMI_TOPOLOGY_CHECK=1: a kept topology that is taken is built as well and compared
    static const bool check = std::getenv("BRAE_CONTROL_AMI_TOPOLOGY_CHECK") != nullptr;
    if (kept && !rebuilt && !kept->faceFaces.empty() && (stale || kept->faces == p.faces))
    {
        if (check)
        {
            std::vector<std::vector<label>> now;
            faceNeighbours(p, now);
            for (std::size_t f = 0; f < now.size() || f < kept->faceFaces.size(); ++f)
            {
                if (f < now.size() && f < kept->faceFaces.size() && now[f] == kept->faceFaces[f]) continue;
                throw std::runtime_error(
                    "brae AMI: BRAE_CONTROL_AMI_TOPOLOGY_CHECK: the kept neighbours of face " + std::to_string(f)
                    + " are not the ones its patch's faces give.");
            }
        }
        g.faceFacesOf = &kept->faceFaces;
        return g;
    }
    std::vector<std::vector<label>>& faceFaces = kept ? kept->faceFaces : g.faceFacesOwn;
    g.faceFacesOf = &faceFaces;
    if (kept) kept->faces = p.faces;
    faceNeighbours(p, faceFaces);
    return g;
}

// faceAreaWeightAMI::calcInterArea (faceAreaWeightAMI.C:470-510). reverseTarget is the AMI's own flag: false for a
// cyclicAMI (cyclicAMIPolyPatch.C:671-676, flipNormals default false), true for the virtual plane of a digital-filter
// inlet (turbulentDigitalFilterInletFvPatchField.C:246-251). It turns the crude resultant normal and the order the
// target triangle is handed to triangleIntersect (faceAreaIntersect.C:474-498)
scalar interArea(
    const Patch& src,
    const PatchGeom& sg,
    label s,
    const Patch& tgt,
    const PatchGeom& tg,
    label t,
    bool reverseTarget)
{
    // advancingFrontAMI::isCandidate, maxDistance2 and minCosAngle at their defaults
    if (sg.magSf[s] < ROOTVSMALL || tg.magSf[t] < ROOTVSMALL)
    {
        return 0;
    }
    vector n = scalar(-1)*sg.normals[s];
    if (reverseTarget)
    {
        n = n - tg.normals[t];
    }
    else
    {
        n = n + tg.normals[t];
    }
    const scalar magN = mag(n);
    // faceAreaWeightAMI.C calcInterArea: a pair with no resultant normal is warned about and has no
    // area. The advancing front meets such pairs as it walks, so this is its answer, not a substitute.
    if (!(magN > ROOTVSMALL))
    {
        return 0;
    }
    const vector nHat = n/magN;
    const std::vector<vector>& sp = *src.points;
    const std::vector<vector>& tp = *tgt.points;
    scalar area = 0;
    // faceAreaIntersect::calc: every source triangle against every target triangle, the target's
    // vertices taken 2, 1, 0 when reverseB is false and 0, 1, 2 when it is true
    for (const std::vector<label>& a : sg.tris[s])
    {
        Tri tA;
        tA.p[0] = sp[a[0]];
        tA.p[1] = sp[a[1]];
        tA.p[2] = sp[a[2]];
        for (const std::vector<label>& b : tg.tris[t])
        {
            if (reverseTarget)
            {
                triangleIntersect(tA, tp[b[0]], tp[b[1]], tp[b[2]], nHat, area);
            }
            else
            {
                triangleIntersect(tA, tp[b[2]], tp[b[1]], tp[b[0]], nHat, area);
            }
        }
    }
    return area;
}

// AMIInterpolation::normaliseWeights (AMIInterpolation.C:159-206): a row over its sum when `conformal` (requireMatch), over
// the face's area when not (a cyclicPeriodicAMI's, cyclicPeriodicAMIPolyPatch.C:321); the sum over the area either way
void normalise(
    const std::vector<scalar>& magSf,
    std::vector<std::vector<scalar>>& w,
    std::vector<scalar>& wSum,
    bool conformal = true)
{
    wSum.assign(w.size(), scalar(0));
    for (std::size_t f = 0; f < w.size(); ++f)
    {
        if (w[f].empty())
        {
            continue;
        }
        scalar s = 0;
        for (const scalar x : w[f])
        {
            s += x;
        }
        const scalar t = s/magSf[f];
        const scalar denom = conformal ? s : magSf[f];
        for (scalar& x : w[f])
        {
            x /= denom;
        }
        wSum[f] = t;
    }
}

} // namespace


vector faceAreaNormal(
    const std::vector<label>& f,
    const std::vector<vector>& points)
{
    const std::size_t nPoints = f.size();
    if (nPoints == 3)
    {
        return triAreaNormal(points[f[0]], points[f[1]], points[f[2]]);
    }
    vector centrePoint{0, 0, 0};
    for (std::size_t i = 0; i < nPoints; ++i)
    {
        centrePoint = centrePoint + points[f[i]];
    }
    centrePoint = centrePoint/static_cast<scalar>(nPoints);
    vector n{0, 0, 0};
    for (std::size_t i = 0; i < nPoints; ++i)
    {
        const vector& nextPoint = (i < nPoints - 1) ? points[f[i + 1]] : points[f[0]];
        n = n + triAreaNormal(points[f[i]], nextPoint, centrePoint);
    }
    return n;
}


void faceTriangles(
    const std::vector<label>& f,
    const std::vector<vector>& points,
    std::vector<std::vector<label>>& tris)
{
    const label n = static_cast<label>(f.size());
    if (n < 3)
    {
        throw std::runtime_error("brae AMI: asked to split a face with fewer than three vertices.");
    }
    if (n == 3)
    {
        tris.push_back(f);
        return;
    }
    const std::vector<vector> edges = edgeVectors(f, points);
    scalar maxAngle = 0;
    const label startIndex = mostConcaveAngle(f, points, edges, maxAngle);
    if (n == 4)
    {
        // start at the point with the largest internal angle
        const label nextIndex = fcIndex(startIndex, n);
        const label splitIndex = fcIndex(nextIndex, n);
        tris.push_back({f[startIndex], f[nextIndex], f[splitIndex]});
        tris.push_back({f[splitIndex], f[fcIndex(splitIndex, n)], f[startIndex]});
        return;
    }
    // the general case: the opposite point that most nearly bisects the largest angle
    const scalar bisectAngle = maxAngle/2;
    const vector& rightEdge = edges[startIndex];
    label index = fcIndex(fcIndex(startIndex, n), n);
    label minIndex = index;
    scalar minDiff = PI;
    for (label i = 0; i < n - 3; ++i)
    {
        const vector splitEdge = normalised(points[f[index]] - points[f[startIndex]]);
        const scalar splitCos = dot(splitEdge, rightEdge);
        const scalar splitAngle = std::acos(clampUnit(splitCos));
        const scalar angleDiff = std::fabs(splitAngle - bisectAngle);
        if (angleDiff < minDiff)
        {
            minDiff = angleDiff;
            minIndex = index;
        }
        index = fcIndex(index, n);
    }
    const label diff = (minIndex > startIndex) ? minIndex - startIndex : minIndex + n - startIndex;
    const label nPoints1 = diff + 1;
    const label nPoints2 = n - diff + 1;
    std::vector<label> face1(static_cast<std::size_t>(nPoints1));
    index = startIndex;
    for (label i = 0; i < nPoints1; ++i)
    {
        face1[i] = f[index];
        index = fcIndex(index, n);
    }
    std::vector<label> face2(static_cast<std::size_t>(nPoints2));
    index = minIndex;
    for (label i = 0; i < nPoints2; ++i)
    {
        face2[i] = f[index];
        index = fcIndex(index, n);
    }
    faceTriangles(face1, points, tris);
    faceTriangles(face2, points, tris);
}


namespace {

// face::centre (face.C): the area-weighted centre of the fan about the vertex average
vector faceCentre(
    const std::vector<label>& f,
    const std::vector<vector>& pts)
{
    const std::size_t n = f.size();
    if (n == 3)
    {
        return (1.0/3.0)*(pts[f[0]] + pts[f[1]] + pts[f[2]]);
    }
    vector centrePoint{0, 0, 0};
    for (const label v : f)
    {
        centrePoint += pts[v];
    }
    centrePoint = centrePoint/scalar(n);
    scalar sumA = 0;
    vector sumAc{0, 0, 0};
    for (std::size_t i = 0; i < n; ++i)
    {
        const vector& a = pts[f[i]];
        const vector& b = pts[f[(i + 1) % n]];
        const vector ttc = a + b + centrePoint;
        const scalar ta = mag(cross(a - centrePoint, b - centrePoint));
        sumA += ta;
        sumAc += ta*ttc;
    }
    return (sumA > 1e-300) ? sumAc/(3.0*sumA) : centrePoint;
}

// |p - nearest point of triangle abc|: triangle::nearestPointClassify (Ericson's regions)
scalar triDistance(
    const vector& p,
    const vector& a,
    const vector& b,
    const vector& c)
{
    const vector ab = b - a;
    const vector ac = c - a;
    const vector ap = p - a;
    const scalar d1 = dot(ab, ap);
    const scalar d2 = dot(ac, ap);
    if (d1 <= 0 && d2 <= 0) return mag(p - a);
    const vector bp = p - b;
    const scalar d3 = dot(ab, bp);
    const scalar d4 = dot(ac, bp);
    if (d3 >= 0 && d4 <= d3) return mag(p - b);
    const scalar vc = d1*d4 - d3*d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0)
    {
        const scalar v = d1/(d1 - d3);
        return mag(p - (a + v*ab));
    }
    const vector cp = p - c;
    const scalar d5 = dot(ab, cp);
    const scalar d6 = dot(ac, cp);
    if (d6 >= 0 && d5 <= d6) return mag(p - c);
    const scalar vb = d5*d2 - d1*d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0)
    {
        const scalar w = d2/(d2 - d6);
        return mag(p - (a + w*ac));
    }
    const scalar va = d3*d6 - d5*d4;
    if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0)
    {
        const scalar w = (d4 - d3)/((d4 - d3) + (d5 - d6));
        return mag(p - (b + w*(c - b)));
    }
    const scalar denom = 1/(va + vb + vc);
    const scalar v = vb*denom;
    const scalar w = vc*denom;
    return mag(p - (a + v*ab + w*ac));
}

// face::nearestPoint's distance: the triangle itself, else the fan (f[i], f[i+1], centre)
scalar faceDistance(
    const vector& p,
    const std::vector<label>& f,
    const std::vector<vector>& pts)
{
    if (f.size() == 3)
    {
        return triDistance(p, pts[f[0]], pts[f[1]], pts[f[2]]);
    }
    const vector ctr = faceCentre(f, pts);
    scalar best = GREAT;
    for (std::size_t i = 0; i < f.size(); ++i)
    {
        const scalar d = triDistance(p, pts[f[i]], pts[f[(i + 1) % f.size()]], ctr);
        if (std::fabs(d) < std::fabs(best))
        {
            best = d;
        }
    }
    return best;
}

bool contains(
    const std::vector<label>& list,
    label x)
{
    return std::find(list.begin(), list.end(), x) != list.end();
}

// the source faces that have a seed, the lowest on top (Walk::setNextFaces)
using SeededFaces = std::priority_queue<label, std::vector<label>, std::greater<label>>;

// The advancing front of faceAreaWeightAMI (faceAreaWeightAMI.C, advancingFrontAMI.C), serial
class Walk
{
public:
    Walk(
        const Patch& src,
        const Patch& tgt,
        PatchTopology* srcKept,
        PatchTopology* tgtKept,
        bool reverseTarget)
        : src_(src),
          tgt_(tgt),
          sg_(geometry(src, srcKept)),
          tg_(geometry(tgt, tgtKept)),
          areas_(src.faces.size()),
          reverse_(reverseTarget)
    {}

    const PatchGeom& sg() const { return sg_; }
    const PatchGeom& tg() const { return tg_; }

    // THE OVERLAP AREAS, COMPUTED AHEAD OF THE WALK BY THE HOST'S THREADS. The advancing front is sequential --
    // which target face seeds the next source face, and the order a face's partners are recorded in, follow
    // from the faces before it, and that order is the order OpenFOAM sums the weights in -- but what it spends
    // its time on is not: the area of a source face and a target face is a function of the two faces alone
    // (interArea reads nothing else and keeps no state). MEASURED on RAS/mixerVesselAMI, two patches of 41,828
    // faces, ms a step: the walk 352.8 of the update's 420.0. With the areas computed here on 16 threads: 46.6
    // here, the walk 175.5, the update 292.2 (on one thread here: 250.5). What the walk still spends is its
    // own bookkeeping -- a million asks an update, the visited and queued lists, the weights' lists.
    // So: every source face's candidates are the target faces whose bounding box meets its own grown by its
    // size (a uniform grid over the target faces), each candidate's area is computed here, in parallel, by the
    // same interArea, and the walk below looks its areas up. A pair the candidates missed is computed when the
    // walk asks, as before -- the candidates decide the speed, never the result.
    // BRAE_AMI_THREADS=n sets the thread count (1: this thread alone).
    void computeAhead()
    {
        static const bool recomputed = std::getenv("BRAE_CONTROL_AMI_AREA_RECOMPUTED") != nullptr;
        if (recomputed) return;
        const std::vector<vector>& sp = *src_.points;
        const std::vector<vector>& tp = *tgt_.points;
        const std::size_t nS = src_.faces.size();
        const std::size_t nT = tgt_.faces.size();
        if (nS == 0 || nT == 0) return;
        struct Box
        {
            vector lo;
            vector hi;
        };
        const auto boxOf = [](
            const std::vector<label>& f,
            const std::vector<vector>& pts)
        {
            Box b{pts[static_cast<std::size_t>(f[0])], pts[static_cast<std::size_t>(f[0])]};
            for (const label pi : f)
            {
                const vector& q = pts[static_cast<std::size_t>(pi)];
                b.lo = vector{std::min(b.lo.x, q.x), std::min(b.lo.y, q.y), std::min(b.lo.z, q.z)};
                b.hi = vector{std::max(b.hi.x, q.x), std::max(b.hi.y, q.y), std::max(b.hi.z, q.z)};
            }
            return b;
        };
        const auto extentOf = [](const Box& b)
        {
            return std::max(b.hi.x - b.lo.x, std::max(b.hi.y - b.lo.y, b.hi.z - b.lo.z));
        };
        // the target faces' boxes, and a grid of cells one mean face size wide over them
        std::vector<Box> tBox(nT);
        vector origin = tp[static_cast<std::size_t>(tgt_.faces[0][0])];
        scalar meanExtent = 0;
        for (std::size_t t = 0; t < nT; ++t)
        {
            tBox[t] = boxOf(tgt_.faces[t], tp);
            origin = vector{std::min(origin.x, tBox[t].lo.x), std::min(origin.y, tBox[t].lo.y),
                            std::min(origin.z, tBox[t].lo.z)};
            meanExtent += extentOf(tBox[t]);
        }
        meanExtent /= static_cast<scalar>(nT);
        if (!(meanExtent > 0)) return;
        const scalar h = meanExtent;
        // the cell of a coordinate, counted from the grid's origin `o` along its axis
        const auto cellOf = [h](
            scalar x,
            scalar o)
        {
            return static_cast<long>(std::floor((x - o)/h));
        };
        const auto keyOf = [](
            long i,
            long j,
            long k)
        {
            return (static_cast<std::uint64_t>(i & 0x1fffff) << 42) | (static_cast<std::uint64_t>(j & 0x1fffff) << 21)
                 | static_cast<std::uint64_t>(k & 0x1fffff);
        };
        std::unordered_map<std::uint64_t, std::vector<label>> grid;
        grid.reserve(nT*2);
        for (std::size_t t = 0; t < nT; ++t)
        {
            for (long i = cellOf(tBox[t].lo.x, origin.x); i <= cellOf(tBox[t].hi.x, origin.x); ++i)
            {
                for (long j = cellOf(tBox[t].lo.y, origin.y); j <= cellOf(tBox[t].hi.y, origin.y); ++j)
                {
                    for (long k = cellOf(tBox[t].lo.z, origin.z); k <= cellOf(tBox[t].hi.z, origin.z); ++k)
                    {
                        grid[keyOf(i, j, k)].push_back(static_cast<label>(t));
                    }
                }
            }
        }
        // one source face: its candidates' areas, in the order found
        const auto faceAhead = [&](std::size_t si)
        {
            Box b = boxOf(src_.faces[si], sp);
            // grown by the face's own size on every side: MEASURED on RAS/mixerVesselAMI, 94% of the walk's
            // 1,003,343 asks an update are then answered from here; twice and three times the size answer
            // 99.5% and 99.9%, cost 1.7x and 3.1x as much here, and leave the walk no shorter
            const scalar grow = extentOf(b);
            b.lo = vector{b.lo.x - grow, b.lo.y - grow, b.lo.z - grow};
            b.hi = vector{b.hi.x + grow, b.hi.y + grow, b.hi.z + grow};
            std::vector<std::pair<label, scalar>>& kept = areas_[si];
            kept.reserve(32);
            for (long i = cellOf(b.lo.x, origin.x); i <= cellOf(b.hi.x, origin.x); ++i)
            {
                for (long j = cellOf(b.lo.y, origin.y); j <= cellOf(b.hi.y, origin.y); ++j)
                {
                    for (long k = cellOf(b.lo.z, origin.z); k <= cellOf(b.hi.z, origin.z); ++k)
                    {
                        const auto cell = grid.find(keyOf(i, j, k));
                        if (cell == grid.end()) continue;
                        for (const label t : cell->second)
                        {
                            const Box& q = tBox[static_cast<std::size_t>(t)];
                            if (q.hi.x < b.lo.x || q.lo.x > b.hi.x || q.hi.y < b.lo.y || q.lo.y > b.hi.y
                             || q.hi.z < b.lo.z || q.lo.z > b.hi.z) continue;
                            bool have = false;
                            for (const std::pair<label, scalar>& e : kept)
                            {
                                if (e.first == t) have = true;
                            }
                            if (have) continue;
                            kept.emplace_back(t, interArea(src_, sg_, static_cast<label>(si), tgt_, tg_, t, reverse_));
                        }
                    }
                }
            }
        };
        static const unsigned nThreads = []()
        {
            const char* e = std::getenv("BRAE_AMI_THREADS");
            const int asked = e ? std::atoi(e) : 0;
            if (e && asked < 1)
            {
                throw std::runtime_error(std::string("brae AMI: BRAE_AMI_THREADS=") + e + " is not a count of 1 "
                                         "or more.");
            }
            const unsigned have = std::max(1u, std::thread::hardware_concurrency());
            return asked > 0 ? static_cast<unsigned>(asked) : std::min(have, 16u);
        }();
        const unsigned nT_ = static_cast<unsigned>(std::min<std::size_t>(nThreads, nS));
        std::vector<std::exception_ptr> failed(nT_);
        const auto range = [&](unsigned w)
        {
            try
            {
                for (std::size_t si = nS*w/nT_; si < nS*(w + 1)/nT_; ++si)
                {
                    faceAhead(si);
                }
            }
            catch (...)
            {
                failed[w] = std::current_exception();
            }
        };
        std::vector<std::thread> workers;
        for (unsigned w = 1; w < nT_; ++w)
        {
            workers.emplace_back(range, w);
        }
        range(0);
        for (std::thread& t : workers)
        {
            t.join();
        }
        for (const std::exception_ptr& e : failed)
        {
            if (e) std::rethrow_exception(e);
        }
    }

    // calcInterArea: the area computed ahead where it was, computed now where it was not.
    // BRAE_CONTROL_AMI_AREA_RECOMPUTED=1 computes at every ask, as before; BRAE_CONTROL_AMI_AREA_CHECK=1 computes
    // at every ask AND compares it with the kept number.
    scalar area(
        label s,
        label t) const
    {
        static const bool recomputed = std::getenv("BRAE_CONTROL_AMI_AREA_RECOMPUTED") != nullptr;
        static const bool check = std::getenv("BRAE_CONTROL_AMI_AREA_CHECK") != nullptr;
        // BRAE_CONTROL_AMI_AREA_BY_SOURCE=1 is a gate's CONTROL, deliberately wrong: the kept number is looked
        // up by the source face alone, so a second target face is handed the first one's area
        static const bool bySource = std::getenv("BRAE_CONTROL_AMI_AREA_BY_SOURCE") != nullptr;
        if (recomputed)
        {
            return interArea(src_, sg_, s, tgt_, tg_, t, reverse_);
        }
        std::vector<std::pair<label, scalar>>& kept = areas_[static_cast<std::size_t>(s)];
        for (const std::pair<label, scalar>& e : kept)
        {
            if (e.first != t && !bySource) continue;
            if (check)
            {
                const scalar now = interArea(src_, sg_, s, tgt_, tg_, t, reverse_);
                if (std::memcmp(&now, &e.second, sizeof(scalar)) != 0)
                {
                    char buf[240];
                    std::snprintf(buf, sizeof(buf),
                                  "brae AMI: BRAE_CONTROL_AMI_AREA_CHECK: the kept area of source face %d and "
                                  "target face %d is %.17g and computing it gives %.17g.",
                                  static_cast<int>(s), static_cast<int>(t), e.second, now);
                    throw std::runtime_error(buf);
                }
            }
            return e.second;
        }
        const scalar a = interArea(src_, sg_, s, tgt_, tg_, t, reverse_);
        kept.emplace_back(t, a);
        return a;
    }

    // overlaps: faceAreaIntersect::overlaps stops as soon as the running area passes the threshold,
    // and the areas only accumulate, so it is the full area's test
    bool overlaps(
        label s,
        label t,
        scalar threshold) const
    {
        return area(s, t) > threshold;
    }

    // advancingFrontAMI::findTargetFace: the target face nearest the source face's bounding-box centre
    // (or one of its points), excluding `exclude`. The octree's search radius only prunes, and a miss
    // falls back to GREAT, so this is the nearest over all faces; strict < keeps the first of a tie.
    label findTargetFace(
        label s,
        const std::vector<label>& exclude,
        label srcFacePti = -1) const
    {
        const std::vector<vector>& sp = *src_.points;
        const std::vector<label>& f = src_.faces[static_cast<std::size_t>(s)];
        vector sample;
        if (srcFacePti == -1)
        {
            vector lo = sp[f[0]];
            vector hi = sp[f[0]];
            for (const label v : f)
            {
                lo = vector{std::min(lo.x, sp[v].x), std::min(lo.y, sp[v].y), std::min(lo.z, sp[v].z)};
                hi = vector{std::max(hi.x, sp[v].x), std::max(hi.y, sp[v].y), std::max(hi.z, sp[v].z)};
            }
            sample = 0.5*(lo + hi);
        }
        else
        {
            sample = sp[f[static_cast<std::size_t>(srcFacePti)]];
        }
        label best = -1;
        scalar bestD2 = GREAT*GREAT;
        for (std::size_t t = 0; t < tgt_.faces.size(); ++t)
        {
            if (contains(exclude, static_cast<label>(t))) continue;
            const scalar d = faceDistance(sample, tgt_.faces[t], *tgt_.points);
            const scalar d2 = d*d;
            if (d2 < bestD2)
            {
                bestD2 = d2;
                best = static_cast<label>(t);
            }
        }
        // ...and isCandidate, which with the default maxDistance2 and minCosAngle rejects only a face of
        // no area
        if (best >= 0 && (sg_.magSf[static_cast<std::size_t>(s)] < ROOTVSMALL
                       || tg_.magSf[static_cast<std::size_t>(best)] < ROOTVSMALL))
        {
            best = -1;
        }
        return best;
    }

    // advancingFrontAMI::appendNbrFaces: the unvisited, unqueued neighbours of face t within 89 degrees
    void appendNbrFaces(
        label t,
        const std::vector<label>& visited,
        std::vector<label>& queue) const
    {
        static const scalar thetaCos = std::cos(89.0*PI/180.0);
        for (const label nb : tg_.faceFaces()[static_cast<std::size_t>(t)])
        {
            if (contains(visited, nb) || contains(queue, nb)) continue;
            if (dot(tg_.normals[static_cast<std::size_t>(t)], tg_.normals[static_cast<std::size_t>(nb)]) > thetaCos)
            {
                queue.push_back(nb);
            }
        }
    }

    // faceAreaWeightAMI::processSourceFace: the target faces around the start, last in first out,
    // kept when the intersection passes faceAreaIntersect::tolerance() of the source face's area
    bool processSourceFace(
        label s,
        label tStart,
        std::vector<label>& queue,
        std::vector<label>& visited,
        Weights& W) const
    {
        if (tStart == -1)
        {
            return false;
        }
        queue.push_back(tStart);
        appendNbrFaces(tStart, visited, queue);
        bool processed = false;
        while (!queue.empty())
        {
            const label t = queue.back();
            queue.pop_back();
            visited.push_back(t);
            const scalar a = area(s, t);
            if (a/sg_.magSf[static_cast<std::size_t>(s)] > INTERSECT_TOL)
            {
                W.srcAddress[static_cast<std::size_t>(s)].push_back(t);
                W.srcWeights[static_cast<std::size_t>(s)].push_back(a);
                W.tgtAddress[static_cast<std::size_t>(t)].push_back(s);
                W.tgtWeights[static_cast<std::size_t>(t)].push_back(a);
                appendNbrFaces(t, visited, queue);
                processed = true;
            }
        }
        return processed;
    }

    // faceAreaWeightAMI::setNextFaces
    // `seeded`: the source faces that have a seed, lowest on top -- see the scan below
    bool setNextFaces(
        label& startSeedi,
        label& s,
        label& t,
        const std::vector<char>& mapFlag,
        label nFlagged,
        std::vector<label>& seedFaces,
        const std::vector<label>& visited,
        SeededFaces& seeded,
        bool errorOnNotFound) const
    {
        if (nFlagged == 0)
        {
            return false;
        }
        const label n = static_cast<label>(mapFlag.size());
        auto findNext = [&](label i)
        {
            for (label k = i + 1; k < n; ++k)
            {
                if (mapFlag[static_cast<std::size_t>(k)]) return k;
            }
            return label(-1);
        };
        const std::vector<label>& srcNbrFaces = sg_.faceFaces()[static_cast<std::size_t>(s)];
        t = -1;
        ++nNext_;
        bool valuesSet = false;
        const label s0 = s;
        (void)s0;
        for (const label faceS : srcNbrFaces)
        {
            if (mapFlag[static_cast<std::size_t>(faceS)] && seedFaces[static_cast<std::size_t>(faceS)] == -1)
            {
                for (const label faceT : visited)
                {
                    const scalar threshold = sg_.magSf[static_cast<std::size_t>(faceS)]*INTERSECT_TOL;
                    if (overlaps(faceS, faceT, threshold))
                    {
                        seedFaces[static_cast<std::size_t>(faceS)] = faceT;
                        if (!valuesSet)
                        {
                            s = faceS;
                            t = faceT;
                            valuesSet = true;
                        }
                    }
                }
                if (seedFaces[static_cast<std::size_t>(faceS)] != -1) seeded.push(faceS);
            }
        }
        if (valuesSet)
        {
            return true;
        }
        const SplitClock scan(tScan_);
        label facei = startSeedi;
        if (!mapFlag[static_cast<std::size_t>(startSeedi)])
        {
            facei = findNext(facei);
        }
        const label startSeedi0 = facei;
        // THE LOWEST UNMAPPED FACE THAT HAS A SEED. OpenFOAM walks the unmapped faces upward from the first one
        // until it meets one with a seed; so did this, and where the front leaves the low faces unmapped and
        // unseeded for long, every stall of the front walked them again. MEASURED on RAS/mixerVesselAMI (41,828
        // source faces): 116.3 of the front's 181.6 ms a step. Every unmapped face is at or above the first
        // one, so the face it meets is the LOWEST face that is seeded and unmapped -- the top of `seeded`, a
        // min-heap a face enters when it is given its seed, once the mapped ones on top are dropped. With it
        // the scan is 1.8 ms a step, and the update -- with the face neighbours kept (PatchTopology) -- 157.
        // BRAE_CONTROL_AMI_SEED_SCAN=1 walks, as before; BRAE_CONTROL_AMI_SEED_CHECK=1 does both and compares.
        // BRAE_CONTROL_AMI_SEED_STALE=1 is a gate's CONTROL, deliberately wrong: the mapped faces are not
        // dropped, so the top may be a face the front has already mapped.
        static const bool seedScan = std::getenv("BRAE_CONTROL_AMI_SEED_SCAN") != nullptr;
        static const bool seedCheck = std::getenv("BRAE_CONTROL_AMI_SEED_CHECK") != nullptr;
        static const bool seedStale = std::getenv("BRAE_CONTROL_AMI_SEED_STALE") != nullptr;
        if (facei != -1) startSeedi = facei;
        label scanned = -1;
        if (seedScan || seedCheck)
        {
            for (label k = facei; k != -1; k = findNext(k))
            {
                if (seedFaces[static_cast<std::size_t>(k)] != -1)
                {
                    scanned = k;
                    break;
                }
            }
        }
        label queued = -1;
        if (!seedScan)
        {
            while (!seedStale && !seeded.empty() && !mapFlag[static_cast<std::size_t>(seeded.top())])
            {
                seeded.pop();
            }
            if (!seeded.empty()) queued = seeded.top();
        }
        if (seedCheck && queued != scanned)
        {
            throw std::runtime_error(
                "brae AMI: BRAE_CONTROL_AMI_SEED_CHECK: the lowest unmapped face with a seed is "
                + std::to_string(scanned) + " by the walk over the unmapped faces and " + std::to_string(queued)
                + " by the queue of seeded faces.");
        }
        const label next = seedScan ? scanned : queued;
        if (next != -1)
        {
            s = next;
            t = seedFaces[static_cast<std::size_t>(next)];
            return true;
        }
        // the front stalled: search for a new target face
        facei = startSeedi0;
        while (facei != -1)
        {
            s = facei;
            t = findTargetFace(s, visited);
            if (t >= 0)
            {
                return true;
            }
            facei = findNext(facei);
        }
        // errorOnNotFound: requireMatch with no low-weight correction (mustMatchFaces, AMIInterpolationI.H:75-78);
        // without it the walk ends here, the faces still unmapped left uncovered (faceAreaWeightAMI.C:361-369)
        if (!errorOnNotFound)
        {
            return false;
        }
        throw std::runtime_error(
            "brae AMI: unable to set a target face for source face " + std::to_string(s) + ". OpenFOAM stops "
            "on it (faceAreaWeightAMI::setNextFaces, requireMatch).");
    }

private:
    const Patch& src_;
    const Patch& tgt_;
    PatchGeom sg_;
    PatchGeom tg_;
    // the AMI's reverseTarget (interArea)
    bool reverse_;
    // area(): the areas computed so far, a source face each -- (target face, area) in the order asked
    mutable std::vector<std::vector<std::pair<label, scalar>>> areas_;

public:
    // THE FRONT'S SPLIT (BRAE_INTER_PHASE_TIME): seconds in the seeding routine's scan for the next face, and
    // counts -- timed with the host clock alone, a step of the front being microseconds
    struct SplitClock
    {
        double& into;
        std::chrono::steady_clock::time_point t0;

        explicit SplitClock(double& slot)
        :
            into(slot)
        {
            if (interPhase::on()) t0 = std::chrono::steady_clock::now();
        }
        ~SplitClock()
        {
            if (interPhase::on())
            {
                into += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            }
        }
    };
    mutable double tScan_ = 0;
    mutable long nNext_ = 0;
};

} // namespace


Weights faceAreaWeight(
    const Patch& src,
    const Patch& tgt,
    PatchTopology* srcKept,
    PatchTopology* tgtKept,
    bool reverseTarget,
    bool requireMatch,
    bool restartUncoveredSourceFace)
{
    std::optional<interPhase::Nested> part;
    part.emplace("ami weights: the walk's set-up (geometry, the patches' face neighbours)");
    Walk walk(src, tgt, srcKept, tgtKept, reverseTarget);
    part.emplace("ami weights: the faces' overlap areas computed ahead (host threads)");
    walk.computeAhead();
    part.emplace("ami weights: the advancing front (every source face's overlaps)");
    const std::size_t nS = src.faces.size();
    const std::size_t nT = tgt.faces.size();
    Weights W;
    W.srcAddress.resize(nS);
    W.srcWeights.resize(nS);
    W.tgtAddress.resize(nT);
    W.tgtWeights.resize(nT);
    W.srcMagSf = walk.sg().magSf;
    W.tgtMagSf = walk.tg().magSf;
    if (nS == 0 || nT == 0)
    {
        throw std::runtime_error("brae AMI: a side of the pair has no faces.");
    }

    // faceAreaWeightAMI::calculate hands initialiseWalk srcFacei = tgtFacei = 0, which are not -1, so no
    // search is made: the walk starts from source face 0 seeded with target face 0
    label s = 0;
    label t = 0;

    // calcAddressing
    std::vector<label> queue;
    std::vector<label> visited;
    std::vector<label> seedFaces(nS, -1);
    seedFaces[0] = 0;
    SeededFaces seeded;
    seeded.push(label(0));
    std::vector<char> mapFlag(nS, 1);
    label nFlagged = static_cast<label>(nS);
    label startSeedi = 0;
    bool continueWalk = true;
    double tProcess = 0;
    double tNext = 0;
    do
    {
        queue.clear();
        visited.clear();
        {
            const Walk::SplitClock timed(tProcess);
            walk.processSourceFace(s, t, queue, visited, W);
        }
        if (mapFlag[static_cast<std::size_t>(s)])
        {
            mapFlag[static_cast<std::size_t>(s)] = 0;
            --nFlagged;
        }
        const Walk::SplitClock timed(tNext);
        continueWalk = walk.setNextFaces(startSeedi, s, t, mapFlag, nFlagged, seedFaces, visited, seeded, requireMatch);
    } while (continueWalk);
    interPhase::charge("ami front: a source face walked over its target faces (processSourceFace)", tProcess,
                       walk.nNext_);
    interPhase::charge("ami front: the next face seeded from this one's neighbours", tNext - walk.tScan_,
                       walk.nNext_);
    interPhase::charge("ami front: ...and where no neighbour was seeded, the scan for a seeded face", walk.tScan_,
                       walk.nNext_);

    // restartUncoveredSourceFace (on by default): a face less than 0.95 covered is searched again from
    // the target face nearest each of its points, its partners so far excluded
    part.emplace("ami weights: the uncovered faces searched again");
    const scalar minWeight = 0.95;
    for (std::size_t si = 0; si < nS && restartUncoveredSourceFace; ++si)
    {
        scalar sum = 0;
        for (const scalar a : W.srcWeights[si])
        {
            sum += a;
        }
        if (sum/W.srcMagSf[si] >= minWeight) continue;
        const std::vector<label>& f = src.faces[si];
        for (std::size_t fpi = 0; fpi < f.size(); ++fpi)
        {
            const label ti = walk.findTargetFace(static_cast<label>(si), W.srcAddress[si], static_cast<label>(fpi));
            if (ti != -1)
            {
                queue.clear();
                visited = W.srcAddress[si];
                walk.processSourceFace(static_cast<label>(si), ti, queue, visited, W);
            }
        }
    }

    part.emplace("ami weights: normalised and checked");
    // faceAreaWeightAMI.C:812, normaliseWeights(requireMatch_, true)
    normalise(W.srcMagSf, W.srcWeights, W.srcWeightsSum, requireMatch);
    normalise(W.tgtMagSf, W.tgtWeights, W.tgtWeightsSum, requireMatch);
    for (std::size_t si = 0; si < nS && requireMatch; ++si)
    {
        if (W.srcAddress[si].empty())
        {
            throw std::runtime_error(
                "brae AMI: source face " + std::to_string(si) + " overlaps no target face. With requireMatch "
                "(the cyclicAMI default) OpenFOAM stops on it; brae refuses.");
        }
    }
    return W;
}

} // namespace ami
} // namespace cpu
} // namespace brae
