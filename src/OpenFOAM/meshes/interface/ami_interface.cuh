#pragma once
// brae::AMIInterface, the cyclicAMI (Arbitrary Mesh Interface) lduInterface. Unlike cyclic (1:1 face pairing),
// the two patches are NON-CONFORMING: each SOURCE face couples to MULTIPLE neighbour cells via an area-weighted
// interpolation. Mirrors OpenFOAM AMIInterpolation (faceAreaWeightAMI) + cyclicAMIPolyPatch / cyclicAMIFvPatchField.
//
// Coupling (OF cyclicAMIFvPatchField::updateInterfaceMatrix / patchNeighbourField):
//   pnf[srcFace] = sum_j srcWeights[srcFace][j] * transform(forwardT, psi[ tgtCell[srcFace][j] ])
//   result[ownCell[srcFace]] -= coeff[srcFace] * pnf[srcFace]
// i.e. the single cyclic (own,nbr) pair becomes a weighted STENCIL (own, list of (tgtCell, weight)).
//
// Weights: an untransformed plain cyclicAMI pair takes OpenFOAM's own, cpu::ami::faceAreaWeight (the note at
// faceAreaWeightPort in buildAMIInterfaces), and so does a cyclicPeriodicAMI with a translational period, tiled as
// OpenFOAM tiles it (periodicAMIWeights). A cyclicACMI, a rotational periodic AMI and a transformed pair take this file's:
// map the target faces to the source side via the transform, project each src/tgt
// polygon pair onto the plane perpendicular to the pair's own normal, and clip (Sutherland-Hodgman) -> overlap
// area. A pair is stored when overlap/|Sf of the OWNER patch's face| > 1e-6 (faceAreaWeightAMI.C:228).
//   coverage[i]      = sum_j overlap_ij / srcMagSf[i]              (OpenFOAM's wghtSum)
//   srcWeights[i][j] = overlap_ij / sum_j overlap_ij               cyclicAMI (requireMatch, the default) and a
//                                                                  blended cyclicACMI face
//                    = overlap_ij / srcMagSf[i]                    cyclicPeriodicAMI
// (this header: host build + weights; device coupling is in device_ami.{cuh,cu}). Both directions are built here,
// each on its own; OpenFOAM builds one, on the owner, and the neighbour reads it transposed.
// NOT OpenFOAM's: the overlap is a polygon clip with no triangulation and no coplanar snap
// (faceAreaIntersect.C:69), the search is every candidate pair and not the advancing front, and a translational
// pair's separation is inferred from the two patches' mean face centres.
#include "primitive_mesh.cuh"
#include "fv_geometry.cuh"
#include "fv_patch.cuh"
#include "cf_types.cuh"
#include "interface/cyclic_interface.cuh"   // rotationTensor + transform conventions
#include "face_area_weight_ami_cpp.cuh"      // OpenFOAM's faceAreaWeightAMI, transcribed
#include <map>
#include <stdexcept>
#include <string>
#include <cstdio>
#include <vector>
#include <cmath>
#include <algorithm>
#include <utility>

namespace brae {

struct AMIInterface
{
    label patch = -1, nbrPatch = -1;            // this (source) patch and its paired (target) patch
    std::vector<label>  ownCell;                // owner cell of each SOURCE face (size = nSrc)
    std::vector<label>  srcOffset;              // CSR offsets into (nbrCell, weight), size nSrc+1
    std::vector<label>  nbrCell;                // target-face owner cell per stencil entry
    // the target FACE per stencil entry, its index within the target patch: what interpolates a per-face quantity of
    // the other side, as the non-owner side of a fixedJumpAMI reads the owner's jump (fixedJumpAMIFvPatchField.C:115-131)
    std::vector<label>  nbrFace;
    std::vector<scalar> weight;                 // normalised AMI weight per stencil entry
    // per src face: the sum of the weights the interface APPLIES. 1 on a row normalised by its sum (a covered
    // cyclicAMI face, a blended cyclicACMI face), the coverage where the rows stay area-normalised.
    std::vector<scalar> weightsSum;
    // per src face: the sum of overlap/|Sf| before any normalisation -- OpenFOAM's wghtSum
    // (AMIInterpolation.C:185-198), the number its "AMI: Patch source sum(weights)" line reports
    std::vector<scalar> coverage;
    std::vector<scalar> magSf;                  // per src face |Sf|
    std::vector<vector> Sf;                     // per src face area vector (out of ownCell)
    std::vector<scalar> deltaCoeffs;            // per src face 1/(nf & delta), delta to the AMI-interpolated nbr
    std::vector<scalar> weights;                // per src face interp weight: face = w*own + (1-w)*nbr_interp
    std::vector<vector> corrVec;                // per src face non-orth correction vector (nf - delta*deltaCoeffs)
    std::vector<vector> dOwn;                   // per src face Cf - C[own] (linearUpwind own-side reconstruction delta)
    std::vector<vector> dNbr;                   // per STENCIL ENTRY Cf_tgt - C[nbr] (UN-rotated, nbr-side reconstruction)
    // fvPatch::delta(): dOwn minus the AMI-interpolated, TRANSFORMED neighbour delta -- the vector
    // deltaCoeffs and corrVec are already built from. Stored so the TVD limiter at a coupled face reads
    // the same number instead of re-deriving the interpolation and the rotation a second time.
    std::vector<vector> delta;
    // cyclicACMI. The interface is only PARTIALLY coupled: it shares its faces with a coincident wall
    // (nonOverlapPatch), and the overlap fraction decides how the area splits between them. Partial
    // coverage is the DEFINING FEATURE here, not a defect -- so ACMI is exempt from the coverage
    // refusal below, and carries no transform (see `separation`).
    bool                acmi = false;
    std::vector<scalar> mask;                   // OF cyclicACMIPolyPatch.C:348, clamp(weightsSum, 0, 1)
    bool                translational = true;
    vector              separation{0,0,0};      // translational period (Cf_nbr - Cf_own at a matched point)
    tensor              forwardT{1,0,0,0,1,0,0,0,1};   // rotational nbr->own rotation (identity if translational)
};

namespace ami_detail {
struct vec2 { scalar x, y; };
inline scalar signedArea(const std::vector<vec2>& p)
{
    scalar a = 0;
    const int n = (int)p.size();
    for (int i = 0; i < n; ++i)
    {
        const vec2 &u = p[i], &v = p[(i+1)%n];
        a += u.x*v.y - v.x*u.y;
    }
    return 0.5*a;
}
inline void orientCCW(std::vector<vec2>& p) { if (signedArea(p) < 0) std::reverse(p.begin(), p.end()); }
inline scalar cross2(const vec2& a, const vec2& b, const vec2& c)
{
    return (b.x-a.x)*(c.y-a.y) - (b.y-a.y)*(c.x-a.x);
}
// Sutherland-Hodgman: clip `subject` (CCW) by convex `clip` (CCW). Returns the clipped polygon (CCW).
inline std::vector<vec2> clipPoly(const std::vector<vec2>& subject, const std::vector<vec2>& clip)
{
    std::vector<vec2> out = subject;
    const int nc = (int)clip.size();
    for (int e = 0; e < nc && !out.empty(); ++e)
    {
        const vec2 A = clip[e], B = clip[(e+1)%nc];                 // clip edge A->B (inside = left, CCW)
        const std::vector<vec2> in = out;
        out.clear();
        const int ni = (int)in.size();
        for (int i = 0; i < ni; ++i)
        {
            const vec2 P = in[i], Q = in[(i+1)%ni];
            const scalar sp = cross2(A,B,P), sq = cross2(A,B,Q);
            if (sp >= 0) out.push_back(P);
            if ((sp >= 0) != (sq >= 0))                            // edge P->Q crosses the clip line
            {
                const scalar t = sp / (sp - sq);
                out.push_back({P.x + t*(Q.x-P.x), P.y + t*(Q.y-P.y)});
            }
        }
    }
    return out;
}
inline scalar overlapArea(const std::vector<vec2>& a, const std::vector<vec2>& b)
{
    const std::vector<vec2> c = clipPoly(a, b);
    return c.size() < 3 ? 0.0 : std::fabs(signedArea(c));
}
// faceAreaIntersect::tol (faceAreaIntersect.C:43). faceAreaWeightAMI stores a pair when its intersection area
// over the SOURCE face's area exceeds it (faceAreaWeightAMI.C:228), and the source is the OWNER patch's face
// in both directions: the AMI is built once, on the owner (cyclicAMIPolyPatch::owner(), index() <
// neighbPatchID()), and the neighbour reads the same pairs as the target side.
constexpr scalar INTERSECT_TOL = 1e-6;
} // namespace ami_detail

// Build the cyclicAMI interfaces (both source+target sides) with faceAreaWeightAMI weights.
//
// WEIGHTS ARE NORMALISED BY g.rawMagSf(), NOT g.magSf(). They differ only on a cyclicACMI mesh, where
// the coupled area has already been scaled by the overlap mask: normalising the overlap by the scaled
// area would return 1 for every face and destroy the very mask it expresses. OF has the same separation
// for free -- its AMI is built on the primitivePatch,
// whose areas come straight from the point positions, while the SCALED areas live on the polyPatch
// ("using primitivePatch face areas since these are based on the raw point locations (not affected by
// ACMI scaling)", cyclicACMIPolyPatch.C:394).
//
// The flux areas stored on the interface (ai.Sf / ai.magSf) deliberately keep using g, i.e. the SCALED
// values -- those are the areas the interface actually transports through.
//
// NOTE ON NORMALISATION -- TWO STEPS, and cyclicACMI needs BOTH. OF normalises AMI weights two ways
// (AMIInterpolation.C:159-208), chosen by `conformal` = requireMatch:
//     requireMatch 1 (cyclicAMI) : denom = sum(overlap)  -> weights sum to exactly 1
//     requireMatch 0 (cyclicACMI): denom = face area     -> weights sum to the COVERAGE
// and the ACMI polyMesh boundary carries `requireMatch 0`, so the loop above divides by the face area
// exactly like OF. That is where the resemblance used to stop, and it was one call short: for ACMI, and
// only for ACMI, OF then RE-NORMALISES those weights back to 1 at the end of
// cyclicACMIPolyPatch::scalePatchFaceAreas, because by then the coupled Sf carries the coverage instead.
// See the block at the re-normalisation below for what keeping both costs.
//
// OF's printed weight sums are NOT evidence either way. They come from inside normaliseWeights, before
// the ACMI override: on oscillatingInletACMI2D at t = 0.292 the log says average 0.7578655102 over 40
// faces (30 covered / 1 blended / 9 uncovered = (30 + 0.3146)/40) while the weights the run then solves
// with are 1 on all 31 non-empty faces.
// UNIFORM-GRID BROAD PHASE over the target patch's face bounding boxes.
//
// The sweep this feeds used to test EVERY source face against EVERY target face. That is O(nSrc*nTgt),
// and on pimpleFoam/RAS/propeller -- 18496 against 18720 faces -- it is 3.5e8 polygon-overlap tests per
// direction, per direction pair, rebuilt every moving time step. The case never reached its first time
// step in ten minutes. OpenFOAM does not do this: it walks an advancing front from a seed face, which
// is O(n) and is why OF meshes the same interface in seconds.
//
// A uniform grid is chosen over the LBVH the GPU literature favours (Karras' Morton-code radix tree)
// for one reason: AMI patches are surfaces with near-uniform face sizes, which is the case a uniform
// grid handles as well as a hierarchy and with a fraction of the code. It is also the shape that ports
// to the device unchanged -- flat arrays, a CSR of cell -> faces, and per-source-face queries that are
// completely independent of each other. An LBVH is the better answer only if face sizes span orders of
// magnitude on one patch, which an AMI pair does not.
//
// It is a BROAD PHASE and nothing else: it discards pairs whose bounding boxes cannot touch, and every
// surviving pair goes through exactly the same projection and clip as before. The weights it produces
// are therefore bit-identical to the brute-force ones -- which is the gate it has to pass, because a
// search that MISSES a pair silently loses that face's coverage instead of failing.
namespace ami_detail {
struct FaceGrid
{
    vector lo{0,0,0}, hi{0,0,0};
    scalar inv = 1;                       // 1 / cell size
    label  nx = 1, ny = 1, nz = 1;
    scalar pad = 0;                       // query inflation: see the note in query()
    std::vector<label> off, idx;          // CSR: cell -> target-face list
    std::vector<vector> bbLo, bbHi;       // per target face, its own bounding box

    label cellOf(label ix, label iy, label iz) const { return (iz*ny + iy)*nx + ix; }
    label clampi(scalar v, scalar o, label n) const
    {
        const long k = (long)std::floor((v - o)*inv);
        return (label)std::min<long>(std::max<long>(k, 0), (long)n - 1);
    }

    void build(const std::vector<std::vector<vector>>& polys)
    {
        const std::size_t n = polys.size();
        bbLo.assign(n, vector{0,0,0});
        bbHi.assign(n, vector{0,0,0});
        if (!n) { off.assign(2, 0); return; }
        lo = vector{ 1e300, 1e300, 1e300};
        hi = vector{-1e300,-1e300,-1e300};
        scalar diagSum = 0;
        for (std::size_t j = 0; j < n; ++j)
        {
            vector a{ 1e300, 1e300, 1e300}, b{-1e300,-1e300,-1e300};
            for (const vector& v : polys[j])
            {
                a.x = std::min(a.x, v.x); a.y = std::min(a.y, v.y); a.z = std::min(a.z, v.z);
                b.x = std::max(b.x, v.x); b.y = std::max(b.y, v.y); b.z = std::max(b.z, v.z);
            }
            bbLo[j] = a; bbHi[j] = b;
            lo.x = std::min(lo.x, a.x); lo.y = std::min(lo.y, a.y); lo.z = std::min(lo.z, a.z);
            hi.x = std::max(hi.x, b.x); hi.y = std::max(hi.y, b.y); hi.z = std::max(hi.z, b.z);
            diagSum += mag(b - a);
        }
        // Cell size = the MEAN face bounding-box diagonal. Smaller cells shrink the candidate lists but
        // make a face span more of them; the mean face size is the standard balance and needs no tuning.
        const scalar cell = std::max(diagSum/(scalar)n, scalar(1e-300));
        inv = scalar(1)/cell;
        // A BARE AABB TEST IS NOT A VALID BROAD PHASE HERE, and finding out cost a run.
        //
        // The narrow phase projects each pair onto the plane perpendicular to their pair normal, which
        // DISCARDS any separation along that normal -- the same property that lets two box faces a box
        // length apart project onto each other perfectly. So two faces on a CURVED interface, sitting at
        // slightly different radii, overlap in projection while their 3-D boxes do not touch at all.
        // Rejecting those pairs is not conservative, it is wrong: on RAS/rotatingFanInRoom (a cylindrical
        // AMI) the un-padded grid dropped mean coverage to 0.5512 with 3312 of 6984 source faces under
        // 99% -- caught by the coverage refusal rather than by a wrong answer, which is the one piece of
        // luck in it.
        //
        // Padding by one mean face size restores them. It is a bound, not a fudge: on a well-formed AMI
        // the two patches are nominally coincident, so a normal offset above one face size means the
        // pair could not share area anyway.
        pad = cell;
        auto dim = [&](scalar l, scalar h)
        {
            const long k = (long)std::floor((h - l)*inv) + 1;
            return (label)std::min<long>(std::max<long>(k, 1), 512);   // cap: memory, not accuracy
        };
        nx = dim(lo.x, hi.x); ny = dim(lo.y, hi.y); nz = dim(lo.z, hi.z);
        // recompute inv so the capped dimensions still cover the box
        const scalar sx = (hi.x-lo.x)/(scalar)nx, sy = (hi.y-lo.y)/(scalar)ny, sz = (hi.z-lo.z)/(scalar)nz;
        inv = scalar(1)/std::max(std::max(std::max(sx, sy), sz), scalar(1e-300));
        nx = dim(lo.x, hi.x); ny = dim(lo.y, hi.y); nz = dim(lo.z, hi.z);

        const label nCell = nx*ny*nz;
        std::vector<label> count((std::size_t)nCell + 1, 0);
        auto span = [&](std::size_t j, label& x0, label& x1, label& y0, label& y1, label& z0, label& z1)
        {
            x0 = clampi(bbLo[j].x, lo.x, nx); x1 = clampi(bbHi[j].x, lo.x, nx);
            y0 = clampi(bbLo[j].y, lo.y, ny); y1 = clampi(bbHi[j].y, lo.y, ny);
            z0 = clampi(bbLo[j].z, lo.z, nz); z1 = clampi(bbHi[j].z, lo.z, nz);
        };
        for (std::size_t j = 0; j < n; ++j)
        {
            label x0,x1,y0,y1,z0,z1; span(j,x0,x1,y0,y1,z0,z1);
            for (label z=z0; z<=z1; ++z) for (label y=y0; y<=y1; ++y) for (label x=x0; x<=x1; ++x)
                ++count[(std::size_t)cellOf(x,y,z) + 1];
        }
        off.assign((std::size_t)nCell + 1, 0);
        for (label c = 0; c < nCell; ++c) off[(std::size_t)c+1] = off[(std::size_t)c] + count[(std::size_t)c+1];
        idx.assign((std::size_t)off[(std::size_t)nCell], 0);
        std::vector<label> cur(off.begin(), off.end() - 1);
        for (std::size_t j = 0; j < n; ++j)
        {
            label x0,x1,y0,y1,z0,z1; span(j,x0,x1,y0,y1,z0,z1);
            for (label z=z0; z<=z1; ++z) for (label y=y0; y<=y1; ++y) for (label x=x0; x<=x1; ++x)
                idx[(std::size_t)cur[(std::size_t)cellOf(x,y,z)]++] = (label)j;
        }
    }

    // Candidate target faces whose bounding box overlaps `a`..`b`. De-duplicated: a face spanning
    // several cells appears in each of them.
    void query(const vector& a, const vector& b, std::vector<label>& out, std::vector<char>& seen) const
    {
        out.clear();
        if (idx.empty()) return;
        const vector qa{a.x - pad, a.y - pad, a.z - pad};
        const vector qb{b.x + pad, b.y + pad, b.z + pad};
        const label x0 = clampi(qa.x, lo.x, nx), x1 = clampi(qb.x, lo.x, nx);
        const label y0 = clampi(qa.y, lo.y, ny), y1 = clampi(qb.y, lo.y, ny);
        const label z0 = clampi(qa.z, lo.z, nz), z1 = clampi(qb.z, lo.z, nz);
        for (label z=z0; z<=z1; ++z) for (label y=y0; y<=y1; ++y) for (label x=x0; x<=x1; ++x)
        {
            const label c = cellOf(x,y,z);
            for (label k = off[(std::size_t)c]; k < off[(std::size_t)c+1]; ++k)
            {
                const label j = idx[(std::size_t)k];
                if (seen[(std::size_t)j]) continue;
                // exact AABB test: the grid only bounds the search, it does not decide overlap
                if (bbHi[(std::size_t)j].x < qa.x || bbLo[(std::size_t)j].x > qb.x) continue;
                if (bbHi[(std::size_t)j].y < qa.y || bbLo[(std::size_t)j].y > qb.y) continue;
                if (bbHi[(std::size_t)j].z < qa.z || bbLo[(std::size_t)j].z > qb.z) continue;
                seen[(std::size_t)j] = 1;
                out.push_back(j);
            }
        }
        for (const label j : out) seen[(std::size_t)j] = 0;
    }
};
}   // namespace ami_detail


// cyclicPeriodicAMIPolyPatch::resetAMI (cyclicPeriodicAMIPolyPatch.C:225-515) on the OWNER of a periodic AMI pair whose
// periodic patch is translational: OpenFOAM's weights of the two sides as they sit (faceAreaWeightAMI, requireMatch false,
// :321), then copies of one side or the other moved a period at a time by the periodic patch's transformPosition and
// their weights appended (AMIInterpolation::append: addresses and weights concatenated, the sums added), until each
// side's average sum is within matchTolerance of 1 or maxIter copies are made. The side moved flips when a copy adds
// less than the copy before it in the other direction did, or nothing (:413-421). `portedPatch` builds a
// cpu::ami::Patch of a patch on a point list.
template<class PortedPatch>
inline cpu::ami::Weights periodicAMIWeights(
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& fvp,
    label own,
    label nbr,
    const PortedPatch& portedPatch)
{
    const std::vector<PatchInfo>& pinfo = m.patches();
    auto byName = [&](const std::string& name) -> label
    {
        for (label i = 0; i < static_cast<label>(fvp.size()); ++i)
        {
            if (fvp[static_cast<std::size_t>(i)].name == name) return i;
        }
        return -1;
    };
    const label pp = byName(pinfo[own].periodicPatch);
    const label pq = pp < 0 ? -1 : byName(pinfo[pp].neighbourPatch);
    if (pp < 0 || pq < 0)
    {
        throw std::runtime_error("brae: cyclicPeriodicAMI patch '" + fvp[own].name + "': periodicPatch '"
                                 + pinfo[own].periodicPatch + "' or its neighbourPatch is not a patch of this mesh.");
    }
    // the periodic patch's separation, Cr - Cf (coupledPolyPatch.C:396; one vector, as for a translational pair), which
    // its transformPosition subtracts (cyclicPolyPatch.C:883-900). The two halves' normals must be opposed: a pair
    // whose halves are not parallel is rotational, whatever its dictionary says.
    const FvPatch& P = fvp[static_cast<std::size_t>(pp)];
    const FvPatch& Q = fvp[static_cast<std::size_t>(pq)];
    vector cP{0, 0, 0};
    vector cQ{0, 0, 0};
    vector nP{0, 0, 0};
    vector nQ{0, 0, 0};
    for (label i = 0; i < P.size; ++i)
    {
        cP += g.Cf()[P.start + i];
        nP += g.Sf()[P.start + i]/g.magSf()[P.start + i];
    }
    for (label i = 0; i < Q.size; ++i)
    {
        cQ += g.Cf()[Q.start + i];
        nQ += g.Sf()[Q.start + i]/g.magSf()[Q.start + i];
    }
    if (P.size == 0 || Q.size == 0 || mag(nP/(scalar)P.size + nQ/(scalar)Q.size) > scalar(1e-6))
    {
        throw std::runtime_error("brae: cyclicPeriodicAMI patch '" + fvp[own].name + "': its periodicPatch '" + P.name
                                 + "' is not a translation (its halves are not parallel); a rotational period is not "
                                 "ported for a periodic AMI.");
    }
    const vector sep = cQ/(scalar)Q.size - cP/(scalar)P.size;

    // the points of each side, moved in place on a copy of the mesh's points
    auto patchPoints = [&](const FvPatch& X)
    {
        std::vector<label> idx;
        for (label i = 0; i < X.size; ++i)
        {
            const label f = X.start + i;
            for (label k = m.faceOffsets()[f]; k < m.faceOffsets()[f + 1]; ++k)
            {
                idx.push_back(m.faceVerts()[k]);
            }
        }
        std::sort(idx.begin(), idx.end());
        idx.erase(std::unique(idx.begin(), idx.end()), idx.end());
        return idx;
    };
    const std::vector<label> ownPts = patchPoints(fvp[static_cast<std::size_t>(own)]);
    const std::vector<label> nbrPts = patchPoints(fvp[static_cast<std::size_t>(nbr)]);
    auto transformPosition = [&](std::vector<vector>& pts, const std::vector<label>& idx)
    {
        for (const label q : idx)
        {
            pts[static_cast<std::size_t>(q)] = pts[static_cast<std::size_t>(q)] - sep;
        }
    };
    std::vector<vector> thisPoints0 = m.points();
    std::vector<vector> nbrPoints0 = m.points();
    // the stored number of transforms (:247-268), brought within half the sectors
    label nTransforms = pinfo[own].nTransforms;
    const label nSectors = pinfo[own].nSectors;
    if (nSectors > 0)
    {
        if (nTransforms > nSectors/2)
        {
            nTransforms -= nSectors;
        }
        else if (nTransforms < -nSectors/2)
        {
            nTransforms += nSectors;
        }
    }
    for (label i = 0; i < nTransforms; ++i)
    {
        transformPosition(thisPoints0, ownPts);
    }
    for (label i = 0; i > nTransforms; --i)
    {
        transformPosition(nbrPoints0, nbrPts);
    }
    std::vector<vector> thisPoints = thisPoints0;
    std::vector<vector> nbrPoints = nbrPoints0;
    const FvPatch& S = fvp[static_cast<std::size_t>(own)];
    const FvPatch& T = fvp[static_cast<std::size_t>(nbr)];
    cpu::ami::Weights W = cpu::ami::faceAreaWeight(portedPatch(S, &thisPoints0),
                                                   portedPatch(T, &nbrPoints0),
                                                   nullptr,
                                                   nullptr,
                                                   false,
                                                   false);
    // gAverage, serial
    auto average = [](const std::vector<scalar>& v)
    {
        scalar a = 0;
        for (const scalar x : v)
        {
            a += x;
        }
        return v.empty() ? scalar(0) : a/static_cast<scalar>(v.size());
    };
    scalar srcSum = average(W.srcWeightsSum);
    scalar tgtSum = average(W.tgtWeightsSum);
    bool direction = nTransforms >= 0;
    scalar srcSumDiff = 0;
    // CONTROL BRAE_CONTROL_AMI_PERIODIC_UNTILED=1, a gate's, deliberately wrong: no periodic copies, the two sides' weights
    // as they sit (tests/pimple_periodic_ami_refusal.sh)
    static const bool untiled = std::getenv("BRAE_CONTROL_AMI_PERIODIC_UNTILED") != nullptr;
    const label maxIter = untiled ? label(0) : pinfo[own].maxIter;
    const scalar tol = pinfo[own].matchTolerance;
    label iter = 0;
    while (iter < maxIter && ((1 - srcSum > tol) || (1 - tgtSum > tol)))
    {
        cpu::ami::Weights add;
        if (direction)
        {
            transformPosition(thisPoints, ownPts);
            add = cpu::ami::faceAreaWeight(portedPatch(S, &thisPoints), portedPatch(T, &nbrPoints0), nullptr, nullptr,
                                           false, false);
        }
        else
        {
            transformPosition(nbrPoints, nbrPts);
            add = cpu::ami::faceAreaWeight(portedPatch(S, &thisPoints0), portedPatch(T, &nbrPoints), nullptr, nullptr,
                                           false, false);
        }
        for (std::size_t i = 0; i < W.srcAddress.size(); ++i)
        {
            W.srcAddress[i].insert(W.srcAddress[i].end(), add.srcAddress[i].begin(), add.srcAddress[i].end());
            W.srcWeights[i].insert(W.srcWeights[i].end(), add.srcWeights[i].begin(), add.srcWeights[i].end());
            W.srcWeightsSum[i] += add.srcWeightsSum[i];
        }
        for (std::size_t i = 0; i < W.tgtAddress.size(); ++i)
        {
            W.tgtAddress[i].insert(W.tgtAddress[i].end(), add.tgtAddress[i].begin(), add.tgtAddress[i].end());
            W.tgtWeights[i].insert(W.tgtWeights[i].end(), add.tgtWeights[i].begin(), add.tgtWeights[i].end());
            W.tgtWeightsSum[i] += add.tgtWeightsSum[i];
        }
        const scalar srcSumNew = average(W.srcWeightsSum);
        const scalar srcSumDiffNew = srcSumNew - srcSum;
        if (srcSumDiffNew < srcSumDiff || srcSumDiffNew < scalar(1e-15))
        {
            direction = !direction;
            srcSumDiff = srcSumDiffNew;
        }
        srcSum = srcSumNew;
        tgtSum = average(W.tgtWeightsSum);
        ++iter;
    }
    // OpenFOAM's SeriousError (:451-473), which it runs on: so does this, saying so
    if (iter == maxIter)
    {
        std::fprintf(stderr, "brae: cyclicPeriodicAMI patches %s and %s do not couple to within a tolerance of %g when "
                             "transformed according to the periodic patch %s: the sums of weights are %.17g and %.17g "
                             "(OpenFOAM reports this as a SeriousError and runs on)\n",
                     S.name.c_str(), T.name.c_str(), static_cast<double>(tol), P.name.c_str(),
                     static_cast<double>(srcSum), static_cast<double>(tgtSum));
    }
    if (std::getenv("BRAE_AMI_REPORT"))
    {
        std::printf("AMI periodic (OpenFOAM's walk): %s <-> %s  copies:%d  srcSum:%.17g tgtSum:%.17g\n",
                    S.name.c_str(), T.name.c_str(), static_cast<int>(iter), static_cast<double>(srcSum),
                    static_cast<double>(tgtSum));
    }
    return W;
}

// A face's area normal as OpenFOAM's face::areaNormal sums it (face.C:576-630): a triangle's directly, any other face's
// triangles about the mean of its points, the mean point last in each.
inline vector openfoamFaceAreaNormal(
    const PrimitiveMesh& m,
    label f)
{
    const std::vector<vector>& p = m.points();
    const label b = m.faceOffsets()[f];
    const label n = m.faceOffsets()[f + 1] - b;
    auto pt = [&](label k) -> const vector&
    {
        return p[static_cast<std::size_t>(m.faceVerts()[b + k])];
    };
    // triPointRef::areaNormal, triangleI.H:175-183
    auto tri = [](const vector& p0, const vector& p1, const vector& p2)
    {
        return scalar(0.5)*cross(p1 - p0, p2 - p0);
    };
    if (n == 3) return tri(pt(0), pt(1), pt(2));
    vector c{0, 0, 0};
    for (label k = 0; k < n; ++k)
    {
        c += pt(k);
    }
    c = c/static_cast<scalar>(n);
    vector a{0, 0, 0};
    for (label k = 0; k < n; ++k)
    {
        a += tri(pt(k), pt(k + 1 < n ? k + 1 : 0), c);
    }
    return a;
}

// OpenFOAM's forwardT of a ROTATIONAL AMI pair (cyclicAMI, and the cyclicACMI and cyclicPeriodicAMI that inherit it), as
// cyclicAMIPolyPatch::calcTransforms builds it on every initGeometry (cyclicAMIPolyPatch.C:76-240, 452-502), this patch
// half0 and its neighbour half1:
//   - with the dictionary's rotationAngle (read on a rotational pair only, :704-714, in degrees, degToRad
//     unitConversion.H:48-51): revT = T + cos(a)(I - T) + sin(a)S for a and for -a, T the axis's outer product and S its
//     skew tensor (:104-127); -a taken where the neighbour's face area vectors turned by it cancel this patch's better
//     than by +a AND to within matchTolerance (:129-151), +a otherwise -- also where neither cancels, when OpenFOAM warns
//     (:153-168) and so does this;
//   - without it, each side's face furthest from the axis (findFaceNormalMaxRadius, :52-73): the frames
//     E0 = (axis, n0 ^ axis, n0) and E1 = (axis, -n1 ^ axis, -n1), revT = E1.T() & E0 (:177-213), which is the rotational
//     cyclic's construction (openfoamRotationalForwardT);
// and forwardT = revT.T() (:229), the neighbour's points turned onto this patch's (transformPosition, :1011-1023).
// brae took the angle between the two sides' FIRST faces about the axis. That is OpenFOAM's only where the two first faces
// are images of each other; on a pair faceted differently along a side that is not a radius (the sector of
// tests/bc_rows/rows_ami.py, its top graded) it was 19.8899 degrees where OpenFOAM's is 19.9837 (and 20 with
// `rotationAngle 20`): brae was 6.184e-03 from OpenFOAM after 20 iterations of simpleFoam (2.5e-03 pimpleFoam, 3.7e-03
// rhoSimpleFoam; 7.264e-03 with rotationAngle 20), as OpenFOAM itself is when it is given brae's angle (Arrhenius 6893240).
// With this rule 6.1e-11 and 4.5e-11 (6893672). CONTROL BRAE_CONTROL_AMI_FIRST_FACE_ANGLE=1: the first faces' angle,
// rotationAngle unread, as before.
inline tensor openfoamRotationalAmiForwardT(
    const PrimitiveMesh& m,
    const PatchInfo& info,
    const FvPatch& S,
    const FvPatch& T,
    const FvGeometry& g)
{
    const vector axis = info.rotationAxis/mag(info.rotationAxis);
    static const bool firstFaces = std::getenv("BRAE_CONTROL_AMI_FIRST_FACE_ANGLE") != nullptr;
    if (firstFaces)
    {
        const vector& ctr = info.rotationCentre;
        const vector po = g.Cf()[S.start] - ctr;
        const vector pn = g.Cf()[T.start] - ctr;
        const vector perpO = po - dot(po, axis)*axis;
        const vector perpN = pn - dot(pn, axis)*axis;
        return rotationTensor(axis, std::atan2(dot(cross(perpN, perpO), axis), dot(perpN, perpO)));
    }
    if (!info.rotationAngleDefined)
    {
        return openfoamRotationalForwardT(info, S, T, g);
    }
    const scalar angle = info.rotationAngle*M_PI/180.0;
    const tensor tAxis = outer(axis, axis);
    const tensor skew = {0, -axis.z, axis.y,
                         axis.z, 0, -axis.x,
                         -axis.y, axis.x, 0};
    const tensor identity = {1, 0, 0,
                             0, 1, 0,
                             0, 0, 1};
    const tensor revTPos = tAxis + std::cos(angle)*(identity - tAxis) + std::sin(angle)*skew;
    const tensor revTNeg = tAxis + std::cos(-angle)*(identity - tAxis) + std::sin(-angle)*skew;
    // the sides' face area vectors from their points (OpenFOAM's half0Areas and half1Areas, :458-468): an ACMI's areas
    // in the geometry are scaled by its mask by now, the patch's faces are not
    vector area0{0, 0, 0};
    for (label i = 0; i < S.size; ++i)
    {
        area0 += openfoamFaceAreaNormal(m, S.start + i);
    }
    vector turnedPos{0, 0, 0};
    vector turnedNeg{0, 0, 0};
    for (label j = 0; j < T.size; ++j)
    {
        const vector a1 = openfoamFaceAreaNormal(m, T.start + j);
        turnedPos += dot(a1, revTPos);
        turnedNeg += dot(a1, revTNeg);
    }
    // ROOTVSMALL, the double build's
    const scalar magArea0 = mag(area0) + scalar(1e-150);
    const scalar errorPos = mag(turnedPos + area0);
    const scalar errorNeg = mag(turnedNeg + area0);
    const scalar normErrorPos = errorPos/magArea0;
    const scalar normErrorNeg = errorNeg/magArea0;
    const bool negative = errorPos > errorNeg && normErrorNeg < info.matchTolerance;
    const scalar areaError = std::fmin(normErrorPos, normErrorNeg);
    if (areaError > info.matchTolerance)
    {
        std::fprintf(stderr, "brae: rotational AMI patch %s (neighbour %s): the patch areas are not consistent within "
                             "%g %% indicating a possible error in the specified angle of rotation: angle %.17g deg, "
                             "area error %.17g %% (OpenFOAM warns of it and runs on, cyclicAMIPolyPatch.C:153-168)\n",
                     S.name.c_str(), T.name.c_str(), static_cast<double>(100*info.matchTolerance),
                     static_cast<double>(negative ? -info.rotationAngle : info.rotationAngle),
                     static_cast<double>(100*areaError));
    }
    return transpose(negative ? revTNeg : revTPos);
}


inline std::vector<AMIInterface> buildAMIInterfaces(
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& fvp)
{
    using namespace ami_detail;
    // The image count of a periodic AMI is a property of the PAIR, not of a direction.
    //
    // Each direction runs its own adaptive tiling loop and would otherwise stop as soon as ITS coverage
    // closed, so ami1->ami2 could settle on 1 image while ami2->ami1 took 2 -- stencils of different
    // extent for the same interface. Memoising K on the pair makes the second direction reuse the
    // first's count exactly; the coverage refusal below still catches a genuine shortfall.
    //
    // OpenFOAM does not need this because it builds ONE AMI per pair, on the owner, and the neighbour
    // direction reuses that addressing transposed. brae builds both directions -- which is what lets it
    // treat every interface uniformly -- so the pair has to agree on K explicitly.
    //
    // NOTE: this is an addressing guard, not a symmetry fix. The pressure operator is not self-adjoint
    // across ANY non-conforming AMI, periodic or not, in brae and in OpenFOAM alike; that is handled by
    // selecting BiCGStab rather than PCG (device_simple_foam.cu, and test_interface_invariants_real).
    std::map<std::pair<label, label>, label> periodicImages;
    std::map<std::string, label> nameToIdx;
    for (label pi = 0; pi < (label)fvp.size(); ++pi) nameToIdx[fvp[pi].name] = pi;
    const std::vector<PatchInfo>& pinfo = m.patches();
    const std::vector<vector>& pts = m.points();
    const std::vector<label>& fv = m.faceVerts();
    const std::vector<label>& fo = m.faceOffsets();

    // face polygon (global face index) as a list of 3D vertices
    auto facePoly = [&](label gf)
    {
        std::vector<vector> P;
        for (label k = fo[gf]; k < fo[gf+1]; ++k) P.push_back(pts[fv[k]]);
        return P;
    };

    // The two controls of the 2026-10-06 change, read at each call so one test process can run both arms:
    //   BRAE_CONTROL_AMI_OVERLAP_1E14=1: a pair is kept when its overlap exceeds 1e-14 of THIS direction's own
    //     face, as before -- OpenFOAM never stores a pair under 1e-6 of the owner's face
    //   BRAE_CONTROL_AMI_AREA_NORMALISED=1: a cyclicAMI's rows stay overlap/|Sf|, as before -- OpenFOAM divides
    //     by the row's sum
    //   BRAE_CONTROL_AMI_OWN_FACE_AREA=1: a gate's CONTROL, deliberately wrong -- OpenFOAM's threshold over this
    //     direction's own face in place of the owner's
    const bool overlapControl = std::getenv("BRAE_CONTROL_AMI_OVERLAP_1E14") != nullptr;
    const bool areaNormalisedControl = std::getenv("BRAE_CONTROL_AMI_AREA_NORMALISED") != nullptr;
    const bool ownFaceControl = std::getenv("BRAE_CONTROL_AMI_OWN_FACE_AREA") != nullptr;
    // AN UNTRANSFORMED PLAIN cyclicAMI PAIR TAKES OpenFOAM's OWN WEIGHTS, cpu::ami::faceAreaWeight
    // (face_area_weight_ami_cpp.cuh: triangles clipped against triangles, the advancing front, the restart of faces
    // left under 95% covered), in place of this file's projected-polygon overlap below, which is not OpenFOAM's
    // algorithm: on pimpleFoam/RAS/rotatingFanInRoom's AMI cylinder (6984 and 7096 faces) its coverage was off
    // OpenFOAM's AMIWeights by up to 3.0e-02 on 3672 faces over 1e-6, and the port's is within 6e-08 on every face
    // (OpenFOAM's file holds Float32); run laminar on a static mesh, U went 6.3e-04 -> 1.3e-06 off OpenFOAM after three
    // steps (Arrhenius 5969958). Built once a pair, on the owner (the lower patch index, cyclicAMIPolyPatch::owner()),
    // and read transposed by the neighbour, as OpenFOAM's neighbour reads its owner's AMI. NOT a cyclicACMI, a
    // cyclicPeriodicAMI or a transformed pair, which the port refuses; those keep the overlap below. CONTROL
    // BRAE_CONTROL_AMI_PROJECTED_WEIGHTS=1: the projected-polygon overlap for every pair, as before.
    // read at each build, as the two controls above are, so a test can take the old path within one process
    const bool projectedWeightsControl = std::getenv("BRAE_CONTROL_AMI_PROJECTED_WEIGHTS") != nullptr;
    std::map<label, cpu::ami::Weights> portedByOwner;
    auto portedPatch = [&](const FvPatch& P, const std::vector<vector>* points) -> cpu::ami::Patch
    {
        cpu::ami::Patch a;
        a.points = points;
        a.faces.resize(static_cast<std::size_t>(P.size));
        for (label i = 0; i < P.size; ++i)
        {
            const label f = P.start + i;
            a.faces[static_cast<std::size_t>(i)].assign(m.faceVerts().begin() + m.faceOffsets()[f],
                                                        m.faceVerts().begin() + m.faceOffsets()[f + 1]);
        }
        return a;
    };
    std::vector<AMIInterface> out;
    for (label pi = 0; pi < (label)fvp.size(); ++pi)
    {
        const bool isACMI = (fvp[pi].type == "cyclicACMI");
        const bool isPeriodic = (fvp[pi].type == "cyclicPeriodicAMI");
        if (fvp[pi].type != "cyclicAMI" && !isACMI && !isPeriodic) continue;
        AMIInterface ai;
        ai.acmi = isACMI;
        ai.patch = pi;
        const std::string nbrName = pinfo[pi].neighbourPatch;
        const auto it = nameToIdx.find(nbrName);
        if (it == nameToIdx.end()) throw std::runtime_error("cyclicAMI: neighbourPatch '" + nbrName + "' not found");
        ai.nbrPatch = it->second;
        ai.translational = (pinfo[pi].transform != "rotational");
        const FvPatch& S = fvp[pi];
        const FvPatch& T = fvp[ai.nbrPatch];

        // transform (nbr/target -> own/source); same convention as cyclic: OpenFOAM's (openfoamRotationalAmiForwardT)
        vector ctr{0,0,0};
        if (!ai.translational)
        {
            ctr = pinfo[pi].rotationCentre;
            ai.forwardT = openfoamRotationalAmiForwardT(m, pinfo[pi], S, T, g);
        }
        // The centroid difference, mean(Cf_tgt) - mean(Cf_src), is what a plain cyclicAMI took before it read its own
        // separationVector (below); it remains the control's, and a rotational pair's unused separation.
        // cyclicACMI carries NO transform: the two patches are CO-LOCATED (OF's blockMeshDict gives
        // them the same faces) and any offset between their centroids is the physical slide of the
        // moving zone, not a period. Inferring a period there is catastrophic and silent -- measured on
        // pimpleFoam/RAS/oscillatingInletACMI2D at t=0.5, where the inlet channel has slid 0.5 in y:
        //
        //     inferred separation = (0 -0.5 0)   -> coverage 0 uncovered, 0 blended, 40 covered
        //     separation = 0                     -> coverage 19 uncovered, 1 blended, 20 covered
        //     OF's own report at t=0.5           -> 19, 1, 20
        //
        // With the inferred period the patches are re-aligned, the mask is identically 1 for all time,
        // the blockage wall gets zero area, and the sliding channel NEVER CLOSES -- a case that runs
        // clean and is entirely wrong.
        // cyclicPeriodicAMI is excluded for the SAME reason cyclicACMI is, and the evidence looked the
        // same: its two sides are CO-LOCATED (a rotor-stator station, or a sliding inlet against the duct
        // it slides along) and any centroid offset between them is the sector mismatch the periodic
        // tiling exists to cover -- not a period to subtract. Inferring one re-aligns the patches, the
        // raw overlap then comes out fully covered, the tiling loop runs ZERO images because it has
        // nothing left to do, and the interface silently couples the wrong faces to each other. That is
        // exactly what the first run showed: `images:0 srcSum:1` on a patch pair that needs images.
        // ...and a plain cyclicAMI takes a separation only under `transform translational` (cyclicAMIPolyPatch.C:242-260,
        // where it is the dictionary's separationVector). Every other transform but rotational -- noOrdering, unknown,
        // coincidentFullMatch -- is the default branch, "Assuming cyclic AMI pairs are colocated" (:262-275): no
        // separation at all. The centroid difference was taken for those too, which on two coincident but differently
        // faceted surfaces is not zero: pimpleFoam/RAS/rotatingFanInRoom's AMI cylinder (noOrdering, 6984 and 7096 faces)
        // was shifted by it, and every face within 5% of its top and bottom edges took overlaps across the edge --
        // coverage 0.934..1.151 where OpenFOAM's is 0.9998..1.0256 -- and the flux across the interface 2-2.5% off
        // (Arrhenius 5967591, 5967713). CONTROL BRAE_CONTROL_AMI_INFERRED_SEPARATION=1: the centroid difference for every
        // plain cyclicAMI, as before.
        static const bool inferredSeparation = std::getenv("BRAE_CONTROL_AMI_INFERRED_SEPARATION") != nullptr;
        const bool colocated = pinfo[pi].transform != "translational" && pinfo[pi].transform != "rotational";
        // (under BRAE_CONTROL_AMI_INFERRED_SEPARATION the pair is not colocated, and takes this file's overlap with the shift,
        // as before both changes)
        // A TRANSLATIONAL pair takes the dictionary's separationVector, as cyclicAMIPolyPatch does (it reads it MUST_READ,
        // cyclicAMIPolyPatch.C:733-735, and transformPosition subtracts it from the neighbour's points): brae took the difference
        // of the two patches' mean face centres, which is the period only where both sides are faceted alike -- two sides graded
        // differently put a cross-stream component in it, and every face was matched against shifted partners. A translational
        // pair without the entry is refused, as OpenFOAM refuses it. It then takes OpenFOAM's weights too, built on the owner's
        // neighbour points shifted by the owner's separationVector (resetAMI). CONTROL BRAE_CONTROL_AMI_INFERRED_SEPARATION=1:
        // the centroid difference, as before.
        const bool translationalPair = pinfo[pi].transform == "translational";
        if (!ai.acmi && !isPeriodic && translationalPair && !inferredSeparation && !pinfo[pi].hasSeparationVector)
        {
            throw std::runtime_error("brae AMI: patch `" + pinfo[pi].name + "` is a cyclicAMI with `transform translational` and no "
                                     "separationVector; OpenFOAM reads it MUST_READ (cyclicAMIPolyPatch.C:733-735).");
        }
        const bool faceAreaWeightPort = !projectedWeightsControl && !ai.acmi && !isPeriodic && !inferredSeparation
                                     && (colocated || translationalPair);
        if (!ai.acmi && !isPeriodic && translationalPair && !inferredSeparation)
        {
            ai.separation = pinfo[pi].separationVector;
        }
        else if (!ai.acmi && !isPeriodic && (!colocated || inferredSeparation))
        {
            vector cS{0,0,0}, cT{0,0,0};
            for (label i = 0; i < S.size; ++i) cS += g.Cf()[S.start+i];
            for (label j = 0; j < T.size; ++j) cT += g.Cf()[T.start+j];
            ai.separation = cT/(scalar)T.size - cS/(scalar)S.size;
        }
        // map a target-side point to the source side (so src & mapped-tgt overlap in the same frame)
        auto mapTtoS = [&](const vector& p) -> vector
        {
            if (ai.translational) return p - ai.separation;
            return dot(p - ctr, transpose(ai.forwardT)) + ctr;   // forwardT*(p-ctr)+ctr  (nbr->own rotation)
        };

        // average source-plane basis (e1,e2,n): n = mean source unit normal
        vector n{0,0,0};
        for (label i = 0; i < S.size; ++i) n += g.Sf()[S.start+i] / g.magSf()[S.start+i];
        n = n / std::fmax(mag(n), 1e-300);
        vector e1 = std::fabs(n.x) < 0.9 ? cross(n, vector{1,0,0}) : cross(n, vector{0,1,0});
        e1 = e1 / std::fmax(mag(e1), 1e-300);
        vector e2 = cross(n, e1);
        const vector orig = g.Cf()[S.start];
        auto proj = [&](const vector& p) -> vec2
        {
            const vector d = p - orig;
            return { dot(d,e1), dot(d,e2) };
        };

        // 3-D polygons, kept unprojected: OF picks the projection direction PER SOURCE/TARGET PAIR,
        // so there is no one plane to flatten onto up front.
        std::vector<std::vector<vector>> srcW(S.size), tgtW(T.size);
        for (label i = 0; i < S.size; ++i)
            for (const vector& v : facePoly(S.start+i)) srcW[i].push_back(v);
        for (label j = 0; j < T.size; ++j)
            for (const vector& v : facePoly(T.start+j)) tgtW[j].push_back(mapTtoS(v));
        // the target faces' raw areas, once a face (rawMagSf is a map lookup): the threshold below divides by
        // the OWNER side's face, which is the target's when this patch is the pair's neighbour
        std::vector<scalar> tgtRaw(static_cast<std::size_t>(T.size));
        for (label j = 0; j < T.size; ++j)
        {
            tgtRaw[static_cast<std::size_t>(j)] = g.rawMagSf(T.start+j);
        }
        // pairs whose overlap is between the old threshold and OpenFOAM's: [0] all of them, [1] those kept
        long bandPairs[2] = {0, 0};

        // Unit normals on the source side (the target's mapped to it), for the pair normal below.
        auto unitN = [&](label f) {
            const vector& Sf = g.Sf()[f]; const scalar a = g.magSf()[f];
            return a > 0 ? vector{Sf.x/a, Sf.y/a, Sf.z/a} : vector{0,0,0};
        };
        std::vector<vector> nSrc(S.size), nTgt(T.size);
        for (label i = 0; i < S.size; ++i) nSrc[i] = unitN(S.start+i);
        // A normal maps like a DIRECTION, not a point: unchanged under translation, rotated under a
        // rotational transform (the same forwardT the delta uses below).
        for (label j = 0; j < T.size; ++j)
        {
            const vector nj = unitN(T.start+j);
            nTgt[j] = ai.translational ? nj : dot(nj, transpose(ai.forwardT));
        }

        // OF faceAreaWeightAMI::calcInterArea (faceAreaWeightAMI.C:402-410):
        //     n = -srcNormal (+/-) tgtNormal ;  project the pair along n/|n|
        // A projection direction per PAIR, not one average plane for the whole patch. That is what
        // makes a curved interface work: each pair is locally planar even when the patch is a
        // cylinder, whose average normal nearly cancels. brae used a single source-patch average
        // plane, which collapsed opposite sides of the cylinder onto each other and lost 55% of the
        // face coverage on pimpleFoam/RAS/rotatingFanInRoom.
        auto projectPair = [&](const std::vector<vector>& poly, const vector& e1, const vector& e2,
                               const vector& orig)
        {
            std::vector<vec2> out;
            out.reserve(poly.size());
            for (const vector& v : poly)
            {
                const vector d{v.x-orig.x, v.y-orig.y, v.z-orig.z};
                out.push_back({ dot(d,e1), dot(d,e2) });
            }
            orientCCW(out);
            return out;
        };

        // ---- cyclicPeriodicAMI: the transform that TILES this interface ----------------------------
        // OF cyclicPeriodicAMIPolyPatch::resetAMI. A periodic AMI's two sides need not span the same
        // sector -- oscillatingInletPeriodicAMI2D pairs 40 faces against 96, axialTurbine a guide-vane
        // passage against a runner passage -- so the overlap of the two patches AS THEY SIT covers only
        // part of each. OF closes the gap by applying the transform of a NAMED periodic patch to one
        // side repeatedly, accumulating the extra overlaps, until the weights sum to 1.
        //
        // Coupling a source face to the periodic IMAGE of a target face is exact, not an approximation:
        // the transform is a symmetry of the solution, so the value at the image IS the value at the
        // face. That is the whole basis of the patch type.
        //
        // The periodic patch is itself a coupled pair (`cyclic` in the 2D case, a rotational `cyclicAMI`
        // in the turbine), and its transform is read the same way this function reads its own.
        bool     perRot = false;
        vector   perSep{0,0,0};
        tensor   perT{1,0,0,0,1,0,0,0,1}, perTinv{1,0,0,0,1,0,0,0,1};
        vector   perCtr{0,0,0};
        label    perMaxIter = 0;
        scalar   perTol = scalar(1e-4);
        if (isPeriodic)
        {
            const std::string ppName = pinfo[pi].periodicPatch;
            const auto pit = nameToIdx.find(ppName);
            if (ppName.empty() || pit == nameToIdx.end())
                throw std::runtime_error(
                    "brae: cyclicPeriodicAMI patch '" + fvp[pi].name + "' names periodicPatch '" + ppName
                    + "', which is not a patch of this mesh. Without its transform the interface cannot be "
                      "tiled and the two sides would coupled only where they happen to overlap.");
            const label ppi = pit->second;
            const auto pnit = nameToIdx.find(pinfo[ppi].neighbourPatch);
            if (pnit == nameToIdx.end())
                throw std::runtime_error(
                    "brae: periodicPatch '" + ppName + "' has no neighbourPatch, so it defines no transform.");
            const FvPatch& P = fvp[ppi];
            const FvPatch& Q = fvp[pnit->second];
            perMaxIter = pinfo[pi].maxIter;
            perTol     = pinfo[pi].matchTolerance;
            perRot     = (pinfo[ppi].transform == "rotational");
            if (perRot)
            {
                const vector ax = pinfo[ppi].rotationAxis / mag(pinfo[ppi].rotationAxis);
                perCtr = pinfo[ppi].rotationCentre;
                // The pitch angle, from the two halves' MEAN azimuth about the axis. Face 0 of each half
                // would do only if the two were ordered to match; a cyclicAMI periodic patch is under no
                // such obligation, and here it is exactly the patch that is not.
                auto meanPerp = [&](const FvPatch& X)
                {
                    vector acc{0,0,0};
                    for (label i = 0; i < X.size; ++i)
                    {
                        const vector r = g.Cf()[X.start+i] - perCtr;
                        const vector perp = r - dot(r, ax)*ax;
                        const scalar mp = mag(perp);
                        if (mp > scalar(0)) acc += perp/mp;
                    }
                    return acc;
                };
                const vector u = meanPerp(P), v = meanPerp(Q);
                const scalar ang = std::atan2(dot(cross(u, v), ax), dot(u, v));
                perT    = rotationTensor(ax, ang);
                perTinv = rotationTensor(ax, -ang);
            }
            else
            {
                vector cP{0,0,0}, cQ{0,0,0};
                for (label i = 0; i < P.size; ++i) cP += g.Cf()[P.start+i];
                for (label j = 0; j < Q.size; ++j) cQ += g.Cf()[Q.start+j];
                perSep = cQ/(scalar)Q.size - cP/(scalar)P.size;
            }
        }
        // A cyclicPeriodicAMI TAKES OpenFOAM's WEIGHTS TOO, cyclicPeriodicAMIPolyPatch::resetAMI (:225-515) on
        // cpu::ami::faceAreaWeight with requireMatch false (:321): built once a pair on the owner, the copies of either
        // side moved by the periodic patch's transformPosition and appended (AMIInterpolation::append), read transposed by
        // the neighbour (below, with the plain pair's). The projected-polygon tiling below was refused by every device
        // driver (its weights are not OpenFOAM's: 3.0e-02 on rotatingFanInRoom's AMI, the note at faceAreaWeightPort).
        // A TRANSLATIONAL periodic patch only: a rotational one rotates the neighbour's vectors image by image, which the
        // AMI's single forwardT does not carry, and the projected tiling (refused by the drivers) stays its path; nor a
        // periodic AMI with a transform of its own (transformPosition of the neighbour's points, :237), refused below.
        // CONTROL BRAE_CONTROL_AMI_PROJECTED_WEIGHTS=1: the projected tiling, as before.
        const bool periodicPort = isPeriodic && !projectedWeightsControl && !perRot;
        if (periodicPort && (pinfo[pi].transform == "translational" || pinfo[pi].transform == "rotational"))
        {
            throw std::runtime_error("brae: cyclicPeriodicAMI patch '" + fvp[pi].name + "' has `transform "
                                     + pinfo[pi].transform + "` of its own; OpenFOAM moves the neighbour's points by it "
                                     "before the tiling (cyclicPeriodicAMIPolyPatch.C:237), which is not ported.");
        }
        // Move a point by k periods (k may be negative). Rotational transforms are about the periodic
        // patch's own axis and centre, which need not be the AMI's.
        auto periodShift = [&](const vector& p, label k) -> vector
        {
            vector q = p;
            for (label t = 0; t < k; ++t)
                q = perRot ? (dot(q - perCtr, transpose(perT)) + perCtr) : (q + perSep);
            for (label t = 0; t > k; --t)
                q = perRot ? (dot(q - perCtr, transpose(perTinv)) + perCtr) : (q - perSep);
            return q;
        };

        // faceAreaWeightAMI: per src face, the overlap area against every candidate tgt face (OpenFOAM walks an
        // advancing front; where a face is reached by both, the pairs are the same). The entries are
        // overlap/srcMagSf here and are normalised after the sweep.
        ai.ownCell = S.faceCells;
        ai.srcOffset.assign(S.size + 1, 0);
        std::vector<std::vector<std::pair<label,scalar>>> stencil(S.size);   // per src face: (tgtFace j, weight)
        std::vector<scalar> tgtCov(T.size, scalar(0));                       // per tgt face: coverage fraction
        // One pass of the overlap sweep against a given set of (already source-frame) target polygons.
        // ACCUMULATES into stencil/tgtCov, which is what makes the periodic tiling a repeat of the same
        // computation rather than a special case of it -- OF's AMIInterpolation::append concatenates the
        // per-image addressing and adds the weight sums, exactly this.
        // BRAE_AMI_BRUTE=1 restores the exhaustive sweep. It exists so the broad phase can be proved
        // to change nothing: the two must produce identical weights, and a search that quietly drops a
        // pair would otherwise show up only as a slightly-wrong answer somewhere downstream.
        static const bool bruteForceEnv = std::getenv("BRAE_AMI_BRUTE") != nullptr;
        // THE BROAD PHASE ASSUMES THE TWO PATCHES ARE NOMINALLY COINCIDENT, and enforces it rather than
        // hoping. Its padding tolerates a normal offset of about one face -- enough for the radius
        // difference on a curved interface, which is what a real AMI has. It cannot tolerate patches
        // that are genuinely far apart, because the narrow phase PROJECTS the separation away and would
        // still find them overlapping.
        //
        // A real cyclicAMI/ACMI pair is coincident by construction, so this holds. What does not hold is
        // a pair whose sides are a domain apart and rely entirely on the projection -- which is exactly
        // what the periodic-AMI unit fixture builds, and refusing to notice would have made the grid
        // silently drop every pair. So: measure the offset, and fall back to the exhaustive sweep when
        // the assumption fails. Correct always, fast whenever the geometry allows it.
        bool bruteForce = bruteForceEnv;
        if (!bruteForce)
        {
            vector cs{0,0,0}, ct{0,0,0};
            for (label i = 0; i < S.size; ++i) cs += g.Cf()[S.start+i];
            for (label j = 0; j < T.size; ++j) ct += g.Cf()[T.start+j];
            if (S.size && T.size)
            {
                const vector d = mapTtoS(ct/(scalar)T.size) - cs/(scalar)S.size;
                scalar meanFace = 0;
                for (label i = 0; i < S.size; ++i) meanFace += std::sqrt(g.rawMagSf(S.start+i));
                meanFace /= (scalar)S.size;
                // One face: the same tolerance the padding provides. Beyond it the grid cannot be
                // trusted to find the pair, so the exhaustive sweep takes over.
                if (mag(d) > meanFace) bruteForce = true;
            }
        }
        std::vector<label> cand;
        std::vector<char>  seen(static_cast<std::size_t>(T.size), 0);
        auto accumulate = [&](const std::vector<std::vector<vector>>& tgtPoly)
        {
        ami_detail::FaceGrid grid;
        if (!bruteForce) grid.build(tgtPoly);
        for (label i = 0; i < S.size; ++i)
        {
            const scalar srcArea = g.rawMagSf(S.start+i);   // RAW: see the note on the signature
            // Candidate target faces: those whose bounding box can touch this source face's. Everything
            // else cannot overlap by any amount, so skipping it is exact, not approximate.
            if (!bruteForce)
            {
                vector a{ 1e300, 1e300, 1e300}, b{-1e300,-1e300,-1e300};
                for (const vector& v : srcW[i])
                {
                    a.x = std::min(a.x, v.x); a.y = std::min(a.y, v.y); a.z = std::min(a.z, v.z);
                    b.x = std::max(b.x, v.x); b.y = std::max(b.y, v.y); b.z = std::max(b.z, v.z);
                }
                grid.query(a, b, cand, seen);
            }
            const label nCand = bruteForce ? T.size : (label)cand.size();
            for (label c = 0; c < nCand; ++c)
            {
                const label j = bruteForce ? c : cand[(std::size_t)c];
                // per-pair projection normal (OF: -nSrc + nTgt, reversed target subtracts)
                // OF: n = -srcNormal + tgtNormal. The two AMI patches face EACH OTHER, so the mapped
                // target normal opposes the source one and the sum is ~ -2*nSrc -- a well-defined
                // direction. It degenerates only if the two point the same way, which the magN guard
                // below rejects rather than projecting onto a near-zero direction.
                vector n{-nSrc[i].x + nTgt[j].x, -nSrc[i].y + nTgt[j].y, -nSrc[i].z + nTgt[j].z};
                const scalar magN = std::sqrt(n.x*n.x + n.y*n.y + n.z*n.z);
                if (magN <= 1e-150) continue;             // OF: ROOTVSMALL -> skip the pair
                n = vector{n.x/magN, n.y/magN, n.z/magN};

                // an orthonormal basis in the plane perpendicular to n
                const vector a = (std::fabs(n.x) < 0.9) ? vector{1,0,0} : vector{0,1,0};
                vector e1{a.y*n.z - a.z*n.y, a.z*n.x - a.x*n.z, a.x*n.y - a.y*n.x};
                const scalar m1 = std::sqrt(e1.x*e1.x + e1.y*e1.y + e1.z*e1.z);
                if (m1 <= 1e-150) continue;
                e1 = vector{e1.x/m1, e1.y/m1, e1.z/m1};
                const vector e2{n.y*e1.z - n.z*e1.y, n.z*e1.x - n.x*e1.z, n.x*e1.y - n.y*e1.x};

                const vector orig = srcW[i][0];
                const scalar ov = overlapArea(projectPair(srcW[i], e1, e2, orig),
                                              projectPair(tgtPoly[j], e1, e2, orig));
                // THE STORE TEST IS OpenFOAM's: interArea/srcMagSf > faceAreaIntersect::tolerance()
                // (faceAreaWeightAMI.C:228), over the OWNER patch's face in both directions, and no pair with a
                // face of no area (advancingFrontAMI.C:129-136, ROOTVSMALL). It was `ov > 1e-14*srcArea` over
                // this direction's own face: every pair of faces that share an edge then stayed in the stencil
                // with a weight of rounding size, and a sliver between 1e-14 and 1e-6 that OpenFOAM drops was
                // kept -- on a cyclicACMI face with no other partner, as a face coupled with mask ~1e-6 and a
                // weight re-normalised to 1 where OpenFOAM has an uncovered face.
                // NOT CLOSED: OpenFOAM's `ov` is a sum over triangle pairs with a coplanar snap
                // (faceAreaIntersect.C:69), which moves a sliver thinner than 1e-6*sqrt(triangle area) wholly
                // to the main partner; this clipper has no snap. The search here is every candidate pair, not
                // the advancing front.
                const scalar ta = tgtRaw[static_cast<std::size_t>(j)];
                const scalar ownerArea = (ai.patch < ai.nbrPatch || ownFaceControl) ? srcArea : ta;
                const bool inBand = ov > 1e-14*srcArea && !(ov/srcArea > ami_detail::INTERSECT_TOL);
                const bool keep = overlapControl
                                ? ov > 1e-14*srcArea
                                : (srcArea >= 1e-150 && ta >= 1e-150 && ov/ownerArea > ami_detail::INTERSECT_TOL);
                bandPairs[0] += inBand ? 1 : 0;
                bandPairs[1] += (inBand && keep) ? 1 : 0;
                if (keep)
                {
                    stencil[i].push_back({ j, ov / srcArea });
                    if (ta > scalar(0)) tgtCov[j] += ov / ta;
                }
            }
        }
        };
        if (!faceAreaWeightPort && !periodicPort)
        {
            accumulate(tgtW);                   // the untransformed overlap: OF's first AMI.calculate()
        }

        // ---- the tiling loop, OF cyclicPeriodicAMIPolyPatch::resetAMI ------------------------------
        // Relative offset k means "the source displaced by k periods relative to the target"; OF gets it
        // by transforming one side's POINTS and pairing against the other side's originals, alternating
        // which side moves. Here the source stays put and the target images move the other way, which is
        // the same relative geometry and needs only one polygon set rebuilt per image.
        //
        // OF's direction logic is reproduced rather than simplified: it starts outward, and FLIPS as soon
        // as a step stops paying (srcSumDiffNew < srcSumDiff, or no gain at all). That is what makes the
        // images come out as 0, +1, -1, +2, ... instead of marching off in one direction -- and on a
        // patch whose neighbour lies on the other side, marching the wrong way finds nothing at all and
        // burns every iteration before the loop gives up.
        if (isPeriodic && !periodicPort && perMaxIter > 0)
        {
            auto meanCov = [&](const std::vector<std::vector<std::pair<label,scalar>>>& st)
            {
                scalar acc = 0;
                for (const auto& v : st) { scalar t = 0; for (const auto& e : v) t += e.second; acc += t; }
                return st.empty() ? scalar(1) : acc/(scalar)st.size();
            };
            auto meanTgt = [&]()
            {
                scalar acc = 0;
                for (const scalar c : tgtCov) acc += c;
                return tgtCov.empty() ? scalar(1) : acc/(scalar)tgtCov.size();
            };
            // THE IMAGE SET IS SYMMETRIC (+k AND -k together), which is NOT how OF walks it. OF builds
            // the AMI once, on the OWNER side only, and the neighbour direction reuses that same
            // addressing transposed -- so its one-directional search can stop the moment the owner is
            // covered. brae builds the two directions INDEPENDENTLY (that is what makes a conforming
            // cyclicAMI work without an owner/neighbour concept), and two independent adaptive searches
            // do not stop at the same place: measured here, ami1 closed after 2 images and ami2 after 1.
            //
            // Different image sets mean the two directions are not transposes, so the interface block of
            // the pressure matrix is ASYMMETRIC -- and brae solves an interface pressure system with
            // Jacobi-PCG, which requires symmetry. It did not merely lose accuracy: every solve ran to
            // its 50-iteration cap and the FINAL residual came out above the initial one (1.00 -> 5.14
            // on step 1). Continuity then never closed: contGlobal pinned at -0.33 for the whole run,
            // 0.1 of mass entering and 0.013 leaving.
            //
            // Adding images in +/- pairs costs nothing when one side of the pair does not overlap (it
            // contributes no stencil entries) and makes the two directions transposes by construction,
            // because image +k of the target against the source is image -k of the source against the
            // target.
            scalar srcSum = meanCov(stencil), tgtSum = meanTgt();
            const std::pair<label, label> pairKey(std::min(ai.patch, ai.nbrPatch),
                                                  std::max(ai.patch, ai.nbrPatch));
            const auto known = periodicImages.find(pairKey);
            const label fixedK = (known == periodicImages.end()) ? -1 : known->second;
            label  k = 0, iter = 0;
            while (iter < perMaxIter
                && (fixedK >= 0 ? (k < fixedK)
                                : ((scalar(1) - srcSum > perTol) || (scalar(1) - tgtSum > perTol))))
            {
                ++k;
                for (const label kk : { -k, k })
                {
                    std::vector<std::vector<vector>> shifted(T.size);
                    for (label j = 0; j < T.size; ++j)
                    {
                        shifted[j].reserve(tgtW[j].size());
                        for (const vector& v : tgtW[j]) shifted[j].push_back(periodShift(v, kk));
                    }
                    accumulate(shifted);
                }
                srcSum = meanCov(stencil);
                tgtSum = meanTgt();
                ++iter;
            }
            if (fixedK < 0) periodicImages[pairKey] = k;   // this direction sets the pair's image count
            if (std::getenv("BRAE_AMI_REPORT"))
                std::printf("AMI periodic: %s <-> %s  images:+/-%d  iters:%d  srcSum:%g tgtSum:%g\n",
                            S.name.c_str(), T.name.c_str(), (int)k, (int)iter,
                            (double)srcSum, (double)tgtSum);
        }

        if (periodicPort)
        {
            const label own = std::min(ai.patch, ai.nbrPatch);
            const label nbr = std::max(ai.patch, ai.nbrPatch);
            auto w = portedByOwner.find(own);
            if (w == portedByOwner.end())
            {
                w = portedByOwner.emplace(own, periodicAMIWeights(m, g, fvp, own, nbr, portedPatch)).first;
            }
            const bool isOwner = ai.patch == own;
            const auto& addr = isOwner ? w->second.srcAddress : w->second.tgtAddress;
            const auto& wght = isOwner ? w->second.srcWeights : w->second.tgtWeights;
            // overlap over the face's area already (normaliseWeights with conformal false), every image's entries
            // appended: the rows are not divided by their sum, here or below
            for (label i = 0; i < S.size; ++i)
            {
                const std::size_t ui = static_cast<std::size_t>(i);
                stencil[ui].clear();
                for (std::size_t k = 0; k < addr[ui].size(); ++k)
                {
                    stencil[ui].push_back({ addr[ui][k], wght[ui][k] });
                }
            }
        }
        if (faceAreaWeightPort)
        {
            const label own = std::min(ai.patch, ai.nbrPatch);
            const label nbr = std::max(ai.patch, ai.nbrPatch);
            auto w = portedByOwner.find(own);
            if (w == portedByOwner.end())
            {
                // a translational pair's neighbour points moved onto the owner by the OWNER's separationVector
                // (cyclicAMIPolyPatch::resetAMI, transformPosition: point - separation)
                std::vector<vector> shifted;
                const std::vector<vector>* nbrPoints = &m.points();
                if (pinfo[own].transform == "translational")
                {
                    const vector sep = pinfo[own].separationVector;
                    shifted = m.points();
                    for (vector& q : shifted)
                    {
                        q = vector{q.x - sep.x, q.y - sep.y, q.z - sep.z};
                    }
                    nbrPoints = &shifted;
                }
                // the owner's restartUncoveredSourceFace (PatchInfo), as OpenFOAM's neighbour reads its owner's AMI
                w = portedByOwner.emplace(own, cpu::ami::faceAreaWeight(portedPatch(fvp[own], &m.points()),
                                                                         portedPatch(fvp[nbr], nbrPoints),
                                                                         nullptr,
                                                                         nullptr,
                                                                         false,
                                                                         true,
                                                                         pinfo[own].amiRestartUncovered)).first;
            }
            const bool isOwner = ai.patch == own;
            const auto& addr = isOwner ? w->second.srcAddress : w->second.tgtAddress;
            const auto& wght = isOwner ? w->second.srcWeights : w->second.tgtWeights;
            const auto& wsum = isOwner ? w->second.srcWeightsSum : w->second.tgtWeightsSum;
            // the entries as this builder holds them until the normalisation below: overlap over the face's area,
            // OpenFOAM's normalised weight times its sum
            for (label i = 0; i < S.size; ++i)
            {
                const std::size_t ui = static_cast<std::size_t>(i);
                stencil[ui].clear();
                for (std::size_t k = 0; k < addr[ui].size(); ++k)
                {
                    stencil[ui].push_back({ addr[ui][k], wght[ui][k] * wsum[ui] });
                }
            }
        }
        for (label i = 0; i < S.size; ++i)
        {
            scalar s = 0;
            for (auto& e : stencil[i]) s += e.second;
            ai.weightsSum.push_back(s);
            ai.srcOffset[i+1] = ai.srcOffset[i] + (label)stencil[i].size();
        }
        ai.coverage = ai.weightsSum;
        // THE ACMI MASK -- OF cyclicACMIPolyPatch.C:348, srcMask_ = clamp(AMI.srcWeightsSum(), 0, 1).
        // The coverage fraction IS the mask: it decides how each face's area splits between the coupled
        // patch and its coincident nonOverlapPatch wall. Computed for every interface (it is just the
        // clamped coverage) but only meaningful, and only used, for ACMI. Taken from the coverage BEFORE
        // the ACMI re-normalisation below, which is the whole point of the mask.
        ai.mask.reserve(ai.weightsSum.size());
        for (const scalar w : ai.weightsSum)
            ai.mask.push_back(w < scalar(0) ? scalar(0) : (w > scalar(1) ? scalar(1) : w));

        // ACMI ONLY -- RE-NORMALISE THE WEIGHTS, in OF's own words (cyclicACMIPolyPatch.C:264):
        //
        //     "Re-normalise the weights since the effect of overlap is already accounted for in the area"
        //         for (scalar& w : wghts) { w /= sum; }
        //         sum = 1.0;
        //
        // and that is the LAST step of cyclicACMIPolyPatch::scalePatchFaceAreas, i.e. it happens only
        // once the coupled Sf has been multiplied by the mask. The two carry the SAME coverage, so a
        // partially covered face that keeps both applies it TWICE and transmits mask^2 of its flux.
        //
        // The note on this function ("brae divides by the face area and never renormalises, so it is on
        // OF's ACMI branch already") is right about AMIInterpolation::normaliseWeights and stops one
        // call too early: cyclicACMI overrides that branch immediately afterwards. So does the log
        // evidence -- OF prints sum(weights) from inside normaliseWeights, BEFORE the override, which is
        // why the printed average is the coverage on a run whose solved weights are 1.
        //
        // Only BLENDED faces move (0 < mask < 1). A fully covered face already sums to 1, and an
        // uncovered one has an empty stencil, which OF skips (`if (wghts.size())`) and so does this --
        // leaving its weightsSum at 0 rather than inventing a 1 for a face with nothing to read.
        //
        // BEFORE the geometry loop, not after it. The loop below AMI-interpolates the neighbour delta
        // with these same weights (OF cyclicAMIFvPatch::makeDeltaCoeffs, which runs on the already
        // re-normalised weights), so normalising afterwards would leave a blended face with a delta
        // short by its coverage -- deltaCoeffs 72.7 instead of 53.3 on the fixture below, and a face
        // interpolation weight of 0.09 instead of 0.33.
        //
        // Measured on pimpleFoam/RAS/oscillatingInletACMI2D (static mesh, 2 blended target faces of
        // 136): those two faces carried 0.118 of a full face's flux against OpenFOAM's 0.201, and the
        // resulting 3.7e-04 shortfall -- 0.9% of the 0.04 through the interface -- set up a linear
        // pressure ramp of 7 across the downstream duct and ~10% velocity error at the interface.
        if (ai.acmi)
        {
            for (label i = 0; i < S.size; ++i)
            {
                const scalar s = ai.weightsSum[i];
                if (stencil[i].empty() || !(s > scalar(0))) continue;
                for (auto& e : stencil[i]) e.second /= s;
                ai.weightsSum[i] = scalar(1);
            }
        }
        // A cyclicAMI's ROWS ARE DIVIDED BY THEIR SUM, as OpenFOAM's are: AMIInterpolation::normaliseWeights
        // with `conformal` true (AMIInterpolation.C:184-196, called with requireMatch_ at
        // faceAreaWeightAMI.C:812; requireMatch defaults to true, AMIInterpolation.C:562). They were
        // overlap/|Sf|, which sums to the coverage: 1 only to rounding on a covered face, and 1 - f on a face
        // that lost a sliver of fraction f to the store test above -- a face reading (1 - f) of its neighbour
        // value. NOT a cyclicPeriodicAMI, whose requireMatch OpenFOAM sets false
        // (cyclicPeriodicAMIPolyPatch.C:321): its rows stay overlap/|Sf|. The mesh reader does not carry a
        // patch's own `requireMatch false` to here; a cyclicAMI that sets it is not told apart.
        if (!ai.acmi && !isPeriodic && !areaNormalisedControl)
        {
            for (label i = 0; i < S.size; ++i)
            {
                const scalar s = ai.weightsSum[i];
                if (stencil[i].empty() || !(s > scalar(0))) continue;
                for (auto& e : stencil[i])
                {
                    e.second /= s;
                }
                ai.weightsSum[i] = scalar(1);
            }
        }

        // per-source-face geometry: the neighbour delta is AMI-interpolated (OF cyclicAMIFvPatch::makeDeltaCoeffs).
        // transform of a nbr DELTA to the src side: identity (translational) or forwardT (rotational).
        auto rotDelta = [&](const vector& d) -> vector
        {
            return ai.translational ? d : dot(d, transpose(ai.forwardT));
        };
        for (label i = 0; i < S.size; ++i)
        {
            const vector Sfi = g.Sf()[S.start+i];
            const scalar msf = g.magSf()[S.start+i];
            const vector nf = Sfi/msf;
            const vector patchD = g.Cf()[S.start+i] - g.C()[S.faceCells[i]];
            vector nbrDint{0,0,0};
            scalar dni = 0;
            for (const auto& e : stencil[i])
            {
                const label j = e.first;
                const vector nbrD = g.Cf()[T.start+j] - g.C()[T.faceCells[j]];
                const vector nfn  = g.Sf()[T.start+j] / g.magSf()[T.start+j];     // neighbour-side unit normal
                nbrDint += e.second * rotDelta(nbrD);                             // Sum w . transform(nbrD)  (for delta)
                dni     += e.second * dot(nfn, nbrD);                             // Sum w . (nfn & nbrD)  (OF makeWeights)
            }
            const vector delta = patchD - nbrDint;
            const scalar di = dot(nf, patchD);
            ai.magSf.push_back(msf);
            ai.Sf.push_back(Sfi);
            ai.weights.push_back(std::fabs(di + dni) > 1e-300 ? dni/(di + dni) : 0.5);
            const scalar dc = 1.0 / std::fmax(dot(nf, delta), 0.05 * mag(delta));
            ai.deltaCoeffs.push_back(dc);
            ai.corrVec.push_back(nf - delta * dc);
            ai.dOwn.push_back(patchD);   // own-side linearUpwind reconstruction delta (Cf - C_own)
            ai.delta.push_back(delta);   // fvPatch::delta(), the TVD limiter's d
            for (const auto& e : stencil[i])
            {
                const label j = e.first;
                ai.nbrCell.push_back(T.faceCells[j]);
                ai.nbrFace.push_back(j);
                ai.weight.push_back(e.second);
                ai.dNbr.push_back(g.Cf()[T.start+j] - g.C()[T.faceCells[j]]);   // nbr-side delta (Cf_tgt - C_nbr), un-rotated
            }
        }
        // COVERAGE CHECK -- for cyclicAMI ONLY.
        //
        // A cyclicAMI source face must be FULLY covered by target faces (weightsSum ~ 1) or it loses
        // that fraction of its flux across the interface. That is a mass sink: continuity grows every
        // step and the run diverges. Measured on pimpleFoam/RAS/rotatingFanInRoom, on a STATIC mesh,
        // back when brae projected both patches onto the source patch's average plane:
        //
        //     planarity |sum Sf|/sum|Sf| = 0.4206      (1.0 = planar)
        //     mean coverage weightsSum   = 0.4492      1481 of 14080 faces at ~0
        //
        // That projection has since been replaced by OF's per-source/target-pair one
        // (faceAreaWeightAMI.C:402-410), which took the same case to mean coverage 1.0001. The check
        // stays as the guard that would catch any future regression of the same kind.
        //
        // NOT APPLIED TO cyclicACMI. There, partial coverage is the entire point: a face that has slid
        // off its neighbour is SUPPOSED to read ~0 and hand its area to the nonOverlapPatch wall. OF's
        // own report on oscillatingInletACMI2D at t=0.5 is 19 uncovered, 1 blended, 20 covered -- mean
        // coverage ~0.5, which this check would refuse outright. Refusing a correct ACMI interface for
        // looking like a broken AMI one would be exactly backwards.
        //
        // REFUSED, not warned. brae was building unusable weights and running to a confident wrong
        // answer, which is the one outcome this codebase does not accept.
        if (!ai.acmi)
        {
            const std::size_t n = ai.coverage.size();
            if (n)
            {
                scalar sum = 0, lo = ai.coverage[0];
                std::size_t under = 0;
                for (const scalar w : ai.coverage)
                {
                    sum += w;
                    lo = std::min(lo, w);
                    if (w < scalar(0.99)) ++under;
                }
                const scalar mean = sum/static_cast<scalar>(n);
                // 0.99 would reject on round-off; 0.9 still catches the 0.45 failure by a wide margin
                // while leaving a genuinely conforming interface alone.
                if (mean < scalar(0.9))
                {
                    char buf[512];
                    std::snprintf(buf, sizeof(buf),
                        "brae: cyclicAMI '%s' has mean face coverage %.4f (min %.4f); %zu of %zu source "
                        "faces are less than 99%% covered, so that fraction of their flux is lost across "
                        "the interface -- a mass sink that grows the continuity error every step until the "
                        "run diverges. Refused rather than solved with a leaking interface. (A partially "
                        "overlapping interface is what cyclicACMI is for, and is not refused.)",
                        S.name.c_str(), (double)mean, (double)lo, under, n);
                    throw std::runtime_error(buf);
                }
            }
        }
        // The same report OF prints when it constructs an AMI ("AMI: Patch source sum(weights)
        // min:.. max:.. average:.."), so brae's coverage can be diffed against OpenFOAM's own log line
        // for line rather than inferred from a diverging continuity error. Env-gated: OF prints it
        // unconditionally, but brae's logs are already compared byte-wise by the test harness.
        if (std::getenv("BRAE_AMI_REPORT") && !ai.coverage.empty())
        {
            scalar lo = ai.coverage[0], hi = ai.coverage[0], sum = 0;
            for (const scalar w : ai.coverage)
            {
                lo = std::min(lo, w);
                hi = std::max(hi, w);
                sum += w;
            }
            std::fprintf(stderr,
                         "AMI: source:%s (%d faces) target:%s (%d faces) sum(weights) min:%.17g max:%.17g "
                         "average:%.17g%s\n",
                         S.name.c_str(), (int)S.size, T.name.c_str(), (int)T.size,
                         (double)lo, (double)hi, (double)(sum/(scalar)ai.coverage.size()),
                         ai.acmi ? "  [ACMI]" : "");
            // the premise of the store test's change, as a number: pairs between the old threshold and
            // OpenFOAM's, and how many of them this build kept
            std::fprintf(stderr,
                         "AMI: source:%s pairs with overlap/|Sf| in (1e-14, 1e-6]: %ld, kept %ld\n",
                         S.name.c_str(), bandPairs[0], bandPairs[1]);
            std::fprintf(stderr, "AMI: source:%s transform %s separation (%.6g %.6g %.6g)\n", S.name.c_str(),
                         pinfo[pi].transform.c_str(), (double)ai.separation.x, (double)ai.separation.y, (double)ai.separation.z);
        }
        // ...and the same coverage face by face, for a diff against OpenFOAM's AMIWeights function object (writeFields): one
        // line per source face, its index in the patch, its coverage and its number of partners
        if (const char* dir = std::getenv("BRAE_AMI_COVERAGE_DIR"))
        {
            const std::string path = std::string(dir) + "/" + S.name + "_to_" + T.name + ".txt";
            if (FILE* f = std::fopen(path.c_str(), "w"))
            {
                for (std::size_t i = 0; i < ai.coverage.size(); ++i)
                {
                    const label np = ai.srcOffset.size() > i + 1 ? ai.srcOffset[i + 1] - ai.srcOffset[i] : label(-1);
                    std::fprintf(f, "%zu %.17g %ld\n", i, (double)ai.coverage[i], (long)np);
                }
                std::fclose(f);
            }
        }
        out.push_back(std::move(ai));
    }
    return out;
}

} // namespace brae
