#pragma once
// brae::cellWallDist, OpenFOAM wallDist::New(mesh).y(): the cell-wise wall-distance field (every cell),
// used by kOmegaSST F1/F2/F3 and Spalart-Allmaras dTilda.
//
// Ported byte-for-byte from OF's DEFAULT method, meshWave (wallDist.H "method meshWave" ->
// patchDistMethods::meshWave -> patchWave -> FaceCellWave<wallPoint>):
//   1. SEED   (patchWave::setChangedFaces, patchWave.C:64): every wall-patch face f gets
//             faceInfo[f] = wallPoint(faceCentre Cf[f], distSqr 0). These are the changedFaces.
//   2. WAVE   (FaceCellWave::faceToCell / cellToFace): the front propagates origin (a wall-face CENTRE)
//             cell<->face through the mesh graph. wallPoint::update (wallPointI.H): dist2 = magSqr(pt-origin);
//             accept iff first-visit, OR strictly closer by more than propagationTol_ (= 0.01, the OF default
//             "just to limit propagation of small changes"). Each cell converges to the nearest PROPAGATED
//             wall-face centre, NOT a global Euclidean min; the front is connectivity-dependent, exactly as OF.
//   3. y      (patchWave::getValues, patchWave.C:99): y[c] = sqrt(cellInfo[c].distSqr()).
//   4. correctWalls (default true, patchWave.C:203): boundary-adjacent cells are OVERWRITTEN with the EXACT
//             near-wall distance, correctBoundaryFaceCells (point-to-face-polygon for a cell's own wall faces)
//             and correctBoundaryPointCells (point-connected). brae::nearWallDist computes exactly that and is
//             validated machine-precision vs OF's correctWalls on the gated near-wall cells (the SST-relevant
//             region). Interior cells keep the wave's face-centre distance (OF's own meshWave overestimate);
//             there F1/F2 -> 0 so the value cannot move the model (ctest treats interior as informational).
//
// This is O(nCells * frontRevisits), the FaceCellWave front, NOT the O(nCells * nWallFaces) brute force it
// replaces; on complex geometries (motorBike: ~40k wall faces) that is the difference between a multi-minute
// startup and seconds. Static geometry -> computed ONCE at setup.
#include "cf_types.cuh"
#include "primitive_mesh.cuh"
#include "fv_geometry.cuh"
#include "fv_patch.cuh"
#include "near_wall_dist.cuh"   // closestPointOnTriangle, pointToFaceDist, nwdGreat (= OF correctWalls)
#include "inter_phase_time.cuh"
#include "patch_wave_cpp.cuh"   // PatchWaveRunner: the wave run elsewhere
#include "face_area_weight_ami_cpp.cuh"   // the AMI a cyclicAMI carries the wave across
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <algorithm>
#include <unordered_map>
#include <vector>
#include <cmath>

namespace brae {

// WHAT THE NEAR-WALL CORRECTION NEEDS OF THE TOPOLOGY, kept between calls by a caller whose mesh moves: the
// combined wall patch's faces and owner cells, its points in first-appearance order, each point's combined
// faces, and each point's cells. None of it depends on where the points are. cellWallDist rebuilt all of it at
// every call -- with the point-to-cell lists of EVERY mesh point, sorted -- which on a moving RAS case is every
// step: MEASURED on DTCHullMovingCoarse (108,833 cells, kOmegaSST), 46 ms a call for the correction against 27
// for the wave. The cache is rebuilt when the mesh's sizes, owner, neighbour, face offsets or wall faces differ
// from the ones it was built for.
struct CellWallDistCache
{
    bool built = false;
    std::vector<label> own;
    std::vector<label> nei;
    std::vector<label> faceOffsets;
    label nPoints = -1;
    // combined index -> global face, and -> owner cell
    std::vector<label> wf;
    std::vector<label> wfCell;
    // the combined patch's points in first-appearance order, and each mesh point's place among them (-1: none)
    std::vector<label> meshPoints;
    std::vector<label> pointSlot;
    // per combined point: its combined faces in the order they were met, and its cells, sorted
    std::vector<std::vector<label>> pointFaces;
    std::vector<std::vector<label>> pointCells;
    // pass 1's own lists: each wall face's candidates, itself and every wall face sharing a vertex
    NearWallKept near;
};

inline std::vector<scalar> cellWallDist(
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches,
    std::vector<vector>* wallOrigin = nullptr,   // optional: nearest wall-face centre per cell (IDDES wall-normal source)
    // optional: the nearest wall face's OUTWARD unit normal, transported by the same wave.
    //
    // This is OF's wallDist::n(), and its direction is not the obvious one: wallDist seeds the wave with
    // `nbf[patchi] == patches[patchi].nf()` (wallDist.C constructn) and carries that vector along with
    // the origin (patchDataWave<wallPointData<vector>>), so a cell inherits the nearest wall face's
    // normal pointing OUT of the domain -- away from the fluid, i.e. roughly opposite to (C - origin).
    // ZDES2020 takes max(grad(nuTilda) & n, 0) with this n, so the sign is load-bearing: get it backwards
    // and the shielding fires where it should be dormant.
    std::vector<vector>* wallNormal = nullptr,
    // meshWavePatchDistMethod.C:59 reads `correctWalls` (default true) and hands it to
    // `patchWave(mesh, patchIDs, correctWalls_)` at :84. patchWave::correct() (patchWave.C:178-236)
    // always runs the wave and takes the cell value from it, and only THEN, `if (correctWalls_)`,
    // overwrites the wall-adjacent cells with the exact distance to the face POLYGON. So `false` skips
    // that block entirely and those cells keep the wave's face-CENTRE distance -- strictly less work,
    // and it changes only cells that own or touch a wall face. Hardcoded true until now, and the
    // interFoam reader refused a case that asked for false. Last, so no positional caller moves.
    bool correctWalls = true,
    // THE WAVE ELSEWHERE: handed the wall faces in seeding order, it returns the squared distance the wave
    // leaves in every cell (negative where it never reached) -- the device loop's devicePatchWave, which is
    // FaceCellWave<wallPoint> to the bit. Taken only where neither the origin nor the normal is asked for (the
    // device wave carries neither). BRAE_CONTROL_PATCH_WAVE_CHECK=1 runs the host's wave too and compares.
    const PatchWaveRunner* waveRunner = nullptr,
    // the near-wall correction's topology, kept between calls (CellWallDistCache); null builds it here
    CellWallDistCache* cache = nullptr,
    // optional: per cell, the wall face whose data wallDistAddressing maps onto it (wallDistAddressing.C:133-300), as an
    // index into the wall faces in patch order then face order (-1: the wave never reached it). The wave carries the
    // seed face's index with its origin (wallPointAddressing); a cell the near-wall correction rewrites takes the data
    // of the face that correction names instead -- in its first pass the face index OpenFOAM stores is nWalls + minFacei
    // (cellDistFuncs.C, correctBoundaryCells: two wall-patch indices added, read back as a MESH face of allFaceInfo), and
    // Map::insert keeps a cell's first; in its second pass, the nearest wall face itself. Last, so no caller moves.
    std::vector<label>* wallIndex = nullptr)
{
    const std::vector<vector>& C   = g.C();
    const std::vector<vector>& Cf  = g.Cf();
    const std::vector<label>&  own = m.owner();
    const std::vector<label>&  nei = m.neighbour();
    const label nCells = m.nCells();
    const label nFaces = m.nFaces();
    const label nIntF  = m.nInternalFaces();

    std::vector<scalar> y(nCells, nwdGreat);                  // OF wallDist: y initialised to GREAT
    if (wallOrigin) *wallOrigin = C;                          // default: cell centre (degenerate -> IDDES hwn falls back to hmax)
    if (wallIndex) wallIndex->assign(nCells, label(-1));     // no wall reached: every cell unvisited
    if (wallNormal) wallNormal->assign(nCells, vector{0, 0, 0});   // cells the wave never reaches: no wall direction

    // the wave seed: every wall-patch face (patchWave::setChangedFaces)
    std::vector<char> isWallFace(nFaces, 0);
    bool anyWall = false;
    for (const FvPatch& p : patches)
        if (p.type == "wall" && p.size > 0)
        {
            anyWall = true;
            for (label i = 0; i < p.size; ++i)
                isWallFace[p.start + i] = 1;
        }
    if (!anyWall) return y;                                   // no walls -> all GREAT (no SST near-wall branch)

    // THE WAVE CROSSES A COUPLED PAIR, as FaceCellWave's does: handleCyclicPatches, then handleAMICyclicPatches
    // (FaceCellWave.C:665-858), at the top of iterate() and at the end of every cellToFace() (:1185-1245). Without it the
    // wave stopped at the pair and a cell took the nearest wall on its own side: on pimpleFoam/RAS/rotatingFanInRoom, whose
    // fan sits inside a cyclicAMI cylinder, y differed from OpenFOAM's on 17,511 of 134,820 cells, up to 6x (0.957 where
    // OpenFOAM has 0.159, beside the room side of the AMI), and omega in those cells was 0.165 where OpenFOAM's is 0.100
    // (Arrhenius 5970242, 5969958). Ported: a plain cyclic whose transform is not rotational, and a cyclicAMI with no
    // transform (colocated, cyclicAMIPolyPatch.C:262-275), through OpenFOAM's own weights (cpu::ami::faceAreaWeight, the
    // owner's AMI, read transposed by the neighbour). Refused by name: a rotational cyclic (the origin is rotated,
    // wallPoint::transform), a transformed cyclicAMI, a cyclicACMI (its AMI does not require a match, and faces under half
    // covered are skipped) and a cyclicPeriodicAMI. CONTROL BRAE_CONTROL_WALL_DIST_UNCOUPLED=1: the wave stops at every
    // coupled patch, as before, and nothing is refused.
    struct WaveCoupled
    {
        label patch = -1;
        label nbr = -1;
        bool ami = false;
        // cyclicAMIPolyPatch::owner(): index() < neighbPatchID()
        bool owner = false;
        // the pair's AMI, built once on the owner
        std::shared_ptr<const cpu::ami::Weights> weights;
    };
    std::vector<WaveCoupled> coupled;
    static const bool uncoupledControl = std::getenv("BRAE_CONTROL_WALL_DIST_UNCOUPLED") != nullptr;
    if (!uncoupledControl)
    {
        const std::vector<PatchInfo>& pinfo = m.patches();
        auto refuse = [&](const FvPatch& p, const std::string& why)
        {
            throw std::runtime_error("brae cellWallDist: patch `" + p.name + "` is " + p.type + ": " + why
                                     + " OpenFOAM's wave crosses it (FaceCellWave.C:665-858); brae's does not, so it "
                                     "refuses rather than give the cells beyond it the nearest wall on their own side.");
        };
        auto nbrOf = [&](label pi) -> label
        {
            if (pinfo.size() != patches.size() || pinfo[(std::size_t)pi].name != patches[(std::size_t)pi].name)
            {
                throw std::runtime_error("brae cellWallDist: the mesh's patch list and the finite-volume patches differ.");
            }
            for (std::size_t q = 0; q < patches.size(); ++q)
            {
                if (patches[q].name == pinfo[(std::size_t)pi].neighbourPatch)
                {
                    return static_cast<label>(q);
                }
            }
            throw std::runtime_error("brae cellWallDist: patch `" + patches[(std::size_t)pi].name + "` names the "
                                     "neighbourPatch `" + pinfo[(std::size_t)pi].neighbourPatch + "`, which is not a patch.");
        };
        auto facesOf = [&](const FvPatch& P) -> cpu::ami::Patch
        {
            cpu::ami::Patch a;
            a.points = &m.points();
            a.faces.resize(static_cast<std::size_t>(P.size));
            for (label i = 0; i < P.size; ++i)
            {
                const label f = P.start + i;
                a.faces[static_cast<std::size_t>(i)].assign(m.faceVerts().begin() + m.faceOffsets()[f],
                                                            m.faceVerts().begin() + m.faceOffsets()[f + 1]);
            }
            return a;
        };
        std::map<label, std::shared_ptr<const cpu::ami::Weights>> amiByOwner;
        for (label pi = 0; pi < static_cast<label>(patches.size()); ++pi)
        {
            const FvPatch& p = patches[(std::size_t)pi];
            const std::string& tr = pinfo.size() == patches.size() ? pinfo[(std::size_t)pi].transform : std::string();
            if (p.type == "cyclic")
            {
                if (tr == "rotational")
                {
                    refuse(p, "a rotational cyclic, whose wave rotates the wall origin (wallPoint::transform), is not ported.");
                }
                WaveCoupled c;
                c.patch = pi;
                c.nbr = nbrOf(pi);
                c.owner = pi < c.nbr;
                coupled.push_back(c);
            }
            else if (p.type == "cyclicAMI")
            {
                if (tr == "translational" || tr == "rotational")
                {
                    refuse(p, "a transformed cyclicAMI (`transform " + tr + "`) is not ported; only a colocated pair is.");
                }
                WaveCoupled c;
                c.patch = pi;
                c.nbr = nbrOf(pi);
                c.ami = true;
                c.owner = pi < c.nbr;
                const label o = std::min(c.patch, c.nbr);
                const label n = std::max(c.patch, c.nbr);
                auto w = amiByOwner.find(o);
                if (w == amiByOwner.end())
                {
                    w = amiByOwner.emplace(o, std::make_shared<const cpu::ami::Weights>(
                            cpu::ami::faceAreaWeight(facesOf(patches[(std::size_t)o]), facesOf(patches[(std::size_t)n])))).first;
                }
                c.weights = w->second;
                coupled.push_back(c);
            }
            else if (p.type == "cyclicACMI" || p.type == "cyclicPeriodicAMI")
            {
                refuse(p, "the wave across a " + p.type + " is not ported.");
            }
        }
    }

    // the host's wave: FaceCellWave<wallPoint> from the wall faces, what it leaves in every cell
    auto hostWave = [&](
        std::vector<char>& cellSet,
        std::vector<scalar>& cellD2,
        std::vector<vector>& cellOrg,
        std::vector<vector>& cellNrm,
        std::vector<label>& cellSrc,
        std::vector<label>& faceSrcOut,
        std::vector<vector>& faceNrmOut)
    {
        // cell -> faces adjacency (OF mesh_.cells()), CSR built from owner/neighbour
        interPhase::Nested timedWave("wallDist: the cell-to-face lists and the wave (host)");
        std::vector<label> cfOff(nCells + 1, 0);
        for (label f = 0; f < nFaces; ++f)
            cfOff[own[f] + 1]++;
        for (label f = 0; f < nIntF;  ++f)
            cfOff[nei[f] + 1]++;
        for (label c = 0; c < nCells; ++c)
            cfOff[c + 1] += cfOff[c];
        std::vector<label> cfList(cfOff[nCells]);
        {
            std::vector<label> cur(cfOff.begin(), cfOff.end() - 1);
            for (label f = 0; f < nFaces; ++f)
                cfList[cur[own[f]]++] = f;
            for (label f = 0; f < nIntF;  ++f)
                cfList[cur[nei[f]]++] = f;
        }

        // FaceCellWave<wallPoint> front. origin = wall-face centre; distSqr = magSqr(pt - origin).
        const scalar tol = 0.01;                                  // OF FaceCellWave::propagationTol_
        std::vector<vector> faceOrg(nFaces);
        std::vector<vector> faceNrm(nFaces);                      // the wall normal riding along with the origin
        std::vector<label> faceSrc(nFaces, label(-1));            // ...and the seed face's wall index (wallPointAddressing)
        std::vector<scalar> faceD2(nFaces, 0.0);
        std::vector<char> faceSet(nFaces, 0);
        cellOrg.assign(nCells, vector{0, 0, 0});
        cellNrm.assign(nCells, vector{0, 0, 0});
        cellSrc.assign(nCells, label(-1));
        cellD2.assign(nCells, 0.0);
        cellSet.assign(nCells, 0);
        // already-in-changed-list flags (OF changedFace_/changedCell_)
        std::vector<char> faceQ(nFaces, 0), cellQ(nCells, 0);

        // wallPoint::update (wallPointI.H): first visit accepts any value; else accept iff strictly closer by > tol.
        auto update = [&](char& set, scalar& d2cur, vector& orgcur, vector& nrmcur, label& srccur,
                          const vector& pt, const vector& org, const vector& nrm, label src) -> bool
        {
            const scalar d2 = magSqr(pt - org);
            if (!set)
            {
                d2cur = d2;
                orgcur = org;
                nrmcur = nrm;
                srccur = src;
                set = 1;
                return true;
            }
            const scalar diff = d2cur - d2;
            if (diff < 0) return false;                                              // already nearer
            // wallPointI.H: `(diff < SMALL) || ((distSqr_ > SMALL) && (diff/distSqr_ < tol))`, SMALL = 1e-15. This
            // read 1e-300 (VSMALL) until 2026-10-04: the same answer unless a squared distance is below 1e-13.
            if (diff < 1e-15 || (d2cur > 1e-15 && diff / d2cur < tol)) return false; // improvement too small
            d2cur = d2;
            orgcur = org;
            nrmcur = nrm;
            srccur = src;
            return true;
        };

        std::vector<label> changedFaces, changedCells;
        changedFaces.reserve(nFaces / 8 + 1);
        // FaceCellWave::updateFace(facei, neighbourInfo, tol, faceInfo): the face takes the datum if wallPoint::update says
        // so, and joins the changed faces once
        auto updateFaceFrom = [&](label f, const vector& org, const vector& nrm, label src)
        {
            if (update(faceSet[f], faceD2[f], faceOrg[f], faceNrm[f], faceSrc[f], Cf[f], org, nrm, src) && !faceQ[f])
            {
                faceQ[f] = 1;
                changedFaces.push_back(f);
            }
        };
        // wallPoint::equal: the origins are the same point (an unset face's origin is point::max, equal to no wall's)
        auto sameOrigin = [&](label f, const vector& org) -> bool
        {
            return faceSet[f] && faceOrg[f].x == org.x && faceOrg[f].y == org.y && faceOrg[f].z == org.z;
        };
        auto handleCoupled = [&]()
        {
            // handleCyclicPatches: each cyclic patch in boundary order takes its neighbour's CHANGED faces
            // (getChangedPatchFaces), each origin leaving the domain at the neighbour's face centre and entering at
            // this face's (wallPoint::leaveDomain, enterDomain), merged where the origin differs (mergeFaceInfo)
            for (const WaveCoupled& c : coupled)
            {
                if (c.ami) continue;
                const FvPatch& P = patches[(std::size_t)c.patch];
                const FvPatch& N = patches[(std::size_t)c.nbr];
                std::vector<label> recvFace;
                std::vector<vector> recvOrg;
                std::vector<vector> recvNrm;
                std::vector<label> recvSrc;
                for (label i = 0; i < N.size && i < P.size; ++i)
                {
                    const label nf = N.start + i;
                    if (!faceQ[nf]) continue;
                    vector o = faceOrg[nf];
                    o = vector{o.x - Cf[nf].x, o.y - Cf[nf].y, o.z - Cf[nf].z};
                    recvFace.push_back(i);
                    recvOrg.push_back(o);
                    recvNrm.push_back(faceNrm[nf]);
                    recvSrc.push_back(faceSrc[nf]);
                }
                for (std::size_t k = 0; k < recvFace.size(); ++k)
                {
                    const label pf = P.start + recvFace[k];
                    vector& o = recvOrg[k];
                    o = vector{o.x + Cf[pf].x, o.y + Cf[pf].y, o.z + Cf[pf].z};
                }
                for (std::size_t k = 0; k < recvFace.size(); ++k)
                {
                    const label pf = P.start + recvFace[k];
                    if (!sameOrigin(pf, recvOrg[k]))
                    {
                        updateFaceFrom(pf, recvOrg[k], recvNrm[k], recvSrc[k]);
                    }
                }
            }
            // handleAMICyclicPatches: each cyclicAMI patch in boundary order takes EVERY face of its neighbour through the
            // AMI (the owner's addressing, or its transpose on the neighbour) with FaceCellWave's combine (FaceCellWave.C:
            // 47-100): per partner, in addressing order, the received datum is updated from a valid partner's at the face
            // centre of mesh face `owner ? start + i : neighbPatch().start() + i` -- on the neighbour side that is the
            // OWNER patch's face of the same local index, OpenFOAM's, reproduced -- and then merged where valid and of
            // another origin, at this patch's own face
            for (const WaveCoupled& c : coupled)
            {
                if (!c.ami) continue;
                const FvPatch& P = patches[(std::size_t)c.patch];
                const FvPatch& N = patches[(std::size_t)c.nbr];
                const std::vector<std::vector<label>>& addr = c.owner ? c.weights->srcAddress : c.weights->tgtAddress;
                if (static_cast<label>(addr.size()) != P.size)
                {
                    throw std::runtime_error("brae cellWallDist: patch `" + P.name + "`'s AMI addresses another patch's faces.");
                }
                std::vector<char> xSet(static_cast<std::size_t>(P.size), 0);
                std::vector<scalar> xD2(static_cast<std::size_t>(P.size), scalar(0));
                std::vector<vector> xOrg(static_cast<std::size_t>(P.size), vector{0, 0, 0});
                std::vector<vector> xNrm(static_cast<std::size_t>(P.size), vector{0, 0, 0});
                std::vector<label> xSrc(static_cast<std::size_t>(P.size), label(-1));
                for (label i = 0; i < P.size; ++i)
                {
                    const std::size_t ui = static_cast<std::size_t>(i);
                    const label at = c.owner ? P.start + i : N.start + i;
                    if (at >= nFaces)
                    {
                        throw std::runtime_error("brae cellWallDist: the AMI combine's face " + std::to_string(at)
                                                 + " is past the mesh's faces.");
                    }
                    for (const label j : addr[ui])
                    {
                        const label nf = N.start + j;
                        if (!faceSet[nf]) continue;
                        update(xSet[ui], xD2[ui], xOrg[ui], xNrm[ui], xSrc[ui], Cf[at], faceOrg[nf], faceNrm[nf], faceSrc[nf]);
                    }
                }
                for (label i = 0; i < P.size; ++i)
                {
                    const std::size_t ui = static_cast<std::size_t>(i);
                    const label pf = P.start + i;
                    if (xSet[ui] && !sameOrigin(pf, xOrg[ui]))
                    {
                        updateFaceFrom(pf, xOrg[ui], xNrm[ui], xSrc[ui]);
                    }
                }
            }
        };
        label wallSeed = 0;   // the seed's wall index: wall faces in patch order then face order
        std::vector<label> seedIndex(nFaces, label(-1));
        for (const FvPatch& p : patches)
        {
            if (p.type != "wall") continue;
            for (label i = 0; i < p.size; ++i)
            {
                seedIndex[p.start + i] = wallSeed++;
            }
        }
        for (label f = 0; f < nFaces; ++f)
            if (isWallFace[f])
            {
                faceOrg[f] = Cf[f];
                faceSrc[f] = seedIndex[f];
                {   // the seed datum: this wall face's OUTWARD unit normal (OF patch.nf())
                    const vector& sf = g.Sf()[f];
                    const scalar a = g.magSf()[f];
                    faceNrm[f] = (a > scalar(0)) ? vector{sf.x/a, sf.y/a, sf.z/a} : vector{0, 0, 0};
                }
                faceD2[f] = 0.0;
                faceSet[f] = 1;
                faceQ[f] = 1;
                changedFaces.push_back(f);
            }

        if (!coupled.empty())
        {
            handleCoupled();                                     // iterate(): the pairs before the first iteration
        }
        while (!changedFaces.empty())
        {
            changedCells.clear();                                // faceToCell
            for (label f : changedFaces)
            {
                faceQ[f] = 0;
                const vector org = faceOrg[f];
                const vector nrm = faceNrm[f];
                const label src = faceSrc[f];
                const label o = own[f];
                if (update(cellSet[o], cellD2[o], cellOrg[o], cellNrm[o], cellSrc[o], C[o], org, nrm, src) && !cellQ[o])
                {
                    cellQ[o] = 1;
                    changedCells.push_back(o);
                }
                if (f < nIntF)
                {
                    const label n = nei[f];
                    if (update(cellSet[n], cellD2[n], cellOrg[n], cellNrm[n], cellSrc[n], C[n], org, nrm, src) && !cellQ[n])
                    {
                        cellQ[n] = 1;
                        changedCells.push_back(n);
                    }
                }
            }
            changedFaces.clear();                                // cellToFace
            for (label c : changedCells)
            {
                cellQ[c] = 0;
                const vector org = cellOrg[c];
                const vector nrm = cellNrm[c];
                const label src = cellSrc[c];
                for (label k = cfOff[c]; k < cfOff[c + 1]; ++k)
                {
                    const label f = cfList[k];
                    if (update(faceSet[f], faceD2[f], faceOrg[f], faceNrm[f], faceSrc[f], Cf[f], org, nrm, src) && !faceQ[f])
                    {
                        faceQ[f] = 1;
                        changedFaces.push_back(f);
                    }
                }
            }
            // cellToFace() ends with the pairs; iterate() runs it only when faceToCell() changed a cell
            if (!coupled.empty() && !changedCells.empty())
            {
                handleCoupled();
            }
        }
        faceSrcOut = std::move(faceSrc);
        faceNrmOut = std::move(faceNrm);
    };
    std::vector<char> cellSet;
    std::vector<scalar> cellD2;
    std::vector<vector> cellOrg;
    std::vector<vector> cellNrm;
    std::vector<label> cellSrc;
    std::vector<label> faceSrc;
    std::vector<vector> faceNrmAll;   // the wave's normal per mesh face (allFaceInfo's data), for the near-wall cells' n
    // the face whose data the near-wall correction gives a cell (wallIndex, wallNormal), and whether it gave one
    std::vector<label> corrFace;
    std::vector<char> corrSet;
    // a runner that returns false did not run the wave at this call: the host's runs (patch_wave_cpp.cuh)
    bool ranElsewhere = false;
    // the wave run elsewhere (the device's) does not cross a coupled pair: with one, the host's runs
    if (waveRunner && *waveRunner && !wallOrigin && !wallNormal && !wallIndex && coupled.empty())
    {
        // patchWave::setChangedFaces: the wall faces, ascending
        std::vector<label> seeds;
        for (label f = 0; f < nFaces; ++f)
        {
            if (isWallFace[f]) seeds.push_back(f);
        }
        std::vector<scalar> boundaryD2;
        ranElsewhere = (*waveRunner)(m, g, seeds, cellD2, boundaryD2);
    }
    if (ranElsewhere)
    {
        if (cellD2.size() != static_cast<std::size_t>(nCells))
        {
            throw std::runtime_error("brae cellWallDist: the wave run elsewhere returned another mesh's cells.");
        }
        // wallPoint::valid: distSqr > -SMALL
        cellSet.assign(nCells, 0);
        for (label c = 0; c < nCells; ++c)
        {
            cellSet[c] = (cellD2[c] > -1.0e-15) ? 1 : 0;
        }
        static const bool check = std::getenv("BRAE_CONTROL_PATCH_WAVE_CHECK") != nullptr;
        if (check)
        {
            std::vector<char> hostSet;
            std::vector<scalar> hostD2;
            std::vector<vector> hostOrg;
            std::vector<vector> hostNrm;
            std::vector<label> hostSrc;
            std::vector<label> hostFaceSrc;
            std::vector<vector> hostFaceNrm;
            hostWave(hostSet, hostD2, hostOrg, hostNrm, hostSrc, hostFaceSrc, hostFaceNrm);
            for (label c = 0; c < nCells; ++c)
            {
                const bool same = cellSet[c] == hostSet[c]
                               && (!hostSet[c] || std::memcmp(&cellD2[c], &hostD2[c], sizeof(scalar)) == 0);
                if (same) continue;
                char line[200];
                std::snprintf(line, sizeof(line), "cell %ld of %ld: %.17g (reached %d), the host's %.17g (reached %d)",
                              (long)c, (long)nCells, cellD2[c], (int)cellSet[c], hostD2[c], (int)hostSet[c]);
                throw std::runtime_error(
                    std::string("brae cellWallDist: the wave run elsewhere is not the host's: squared distance, ")
                    + line);
            }
        }
    }
    else
    {
        hostWave(cellSet, cellD2, cellOrg, cellNrm, cellSrc, faceSrc, faceNrmAll);
    }
    for (label c = 0; c < nCells; ++c)
        if (cellSet[c]) y[c] = std::sqrt(cellD2[c]);

    if (correctWalls)
    {
    interPhase::Nested timedCorrect("wallDist: the near-wall correction (host)");
    // correctWalls = correctBoundaryFaceCells THEN correctBoundaryPointCells (cellDistFuncs.C), in that order:
    // a cell already corrected by its own wall face is NOT overwritten by the point pass.
    const std::vector<vector>& pts = m.points();
    const std::vector<label>&  fv  = m.faceVerts();
    const std::vector<label>&  fo  = m.faceOffsets();

    // correctWalls, as OpenFOAM ACTUALLY runs it. patchWave::correct() branches on a static switch:
    //
    //     if (cellDistFuncs::useCombinedWallPatch)                       // cellDistFuncs.C:42, DEFAULT TRUE
    //         correctBoundaryCells(patchIDs.sortedToc(), true, ...);     // "Correct across multiple patches"
    //     else
    //         correctBoundaryFaceCells(...); correctBoundaryPointCells(...);   // "Backwards compatible"
    //
    // The pair of functions the class is usually read for is the BACKWARDS-COMPATIBLE branch and is not
    // what runs. correctBoundaryCells builds ONE uindirectPrimitivePatch out of every wall patch's faces
    // and does both passes on that, so a point's face set spans patch boundaries. Porting the per-patch
    // branch instead measured 2847 cells off against 963 with brae then reading a median 1.239 of
    // OpenFOAM -- too LARGE, because a per-patch point sees only a fraction of the faces around it. On
    // motorBike, whose bike surface is split into 68 wall patches, that distinction is most of the story.
    //
    // Combined patch, then:
    //   faces      every wall patch's faces, in patch order then face order (the combined index)
    //   meshPoints first appearance walking those faces in order (PrimitivePatchMeshData.C), NOT sorted
    //   pass 1     for each combined face: owner cell takes smallestDist over getPointNeighbours(face),
    //              written UNCONDITIONALLY -- a cell owning several wall faces keeps the LAST, not the
    //              smallest -- and the cell is recorded in nearestFace
    //   pass 2     for each combined meshPoint in order, for each cell on it NOT already recorded:
    //              smallestDist over that point's combined faces, then the cell is LOCKED
    // ...and everything of that which is TOPOLOGY comes from the cache, built here when it is not this mesh's
    // BRAE_CONTROL_WALL_DIST_NO_CACHE=1 builds it at every call, as before -- the identity gate's other arm
    static const bool noCache = std::getenv("BRAE_CONTROL_WALL_DIST_NO_CACHE") != nullptr;
    CellWallDistCache local;
    CellWallDistCache& k = (cache && !noCache) ? *cache : local;
    // combined index -> global face, as the patches stand
    std::vector<label> wfNow;
    for (const FvPatch& p : patches)
    {
        if (p.type != "wall") continue;
        for (label i = 0; i < p.size; ++i)
        {
            wfNow.push_back(p.start + i);
        }
    }
    const bool sameTopology = k.built && k.nPoints == static_cast<label>(pts.size()) && k.own == own
                           && k.nei == nei && k.faceOffsets == fo && k.wf == wfNow;
    // the correction's three parts by name: after a topology change the first is paid again at every call
    // (RAS/motorBike, 2026-10-05: 7.7 ms a step of correction, one call a step)
    std::optional<interPhase::Nested> timedPart;
    timedPart.emplace("wallDist correction: its topology (built when the mesh's is another)");
    if (!sameTopology)
    {
        k = CellWallDistCache();
        k.own = own;
        k.nei = nei;
        k.faceOffsets = fo;
        k.nPoints = static_cast<label>(pts.size());
        k.wf = wfNow;
        for (const FvPatch& p : patches)
        {
            if (p.type != "wall") continue;
            for (label i = 0; i < p.size; ++i)
            {
                k.wfCell.push_back(p.faceCells[i]);
            }
        }
        // combined-patch point -> combined faces, plus meshPoints in first-appearance order
        k.pointSlot.assign(pts.size(), label(-1));
        k.meshPoints.reserve(k.wf.size() * 4);
        for (std::size_t i = 0; i < k.wf.size(); ++i)
        {
            for (label j = fo[k.wf[i]]; j < fo[k.wf[i] + 1]; ++j)
            {
                const label v = fv[j];
                if (k.pointSlot[v] < 0)
                {
                    k.pointSlot[v] = static_cast<label>(k.meshPoints.size());
                    k.meshPoints.push_back(v);
                    k.pointFaces.emplace_back();
                }
                k.pointFaces[k.pointSlot[v]].push_back((label)i);
            }
        }
        // point -> cells (OF mesh().pointCells()), for the combined patch's points: a cell touches a point if
        // one of its faces uses it. Sorted and unique, as the list over every mesh point was.
        k.pointCells.assign(k.meshPoints.size(), std::vector<label>());
        for (label f = 0; f < nFaces; ++f)
        {
            const label c0 = own[f];
            const label c1 = (f < nIntF ? nei[f] : -1);
            for (label j = fo[f]; j < fo[f + 1]; ++j)
            {
                const label slot = k.pointSlot[fv[j]];
                if (slot < 0) continue;
                k.pointCells[slot].push_back(c0);
                if (c1 >= 0)
                {
                    k.pointCells[slot].push_back(c1);
                }
            }
        }
        for (std::vector<label>& v : k.pointCells)
        {
            std::sort(v.begin(), v.end());
            v.erase(std::unique(v.begin(), v.end()), v.end());
        }
        k.built = true;
    }
    const std::vector<label>& wf = k.wf;
    const std::vector<label>& wfCell = k.wfCell;

    if (!wf.empty())
    {
        std::vector<char> claimed(nCells, 0);
        auto distTo = [&](const vector& Cc, label ci)
        { const label gf = wf[ci]; return pointToFaceDist(Cc, pts, fv, fo[gf], fo[gf + 1]); };

        // pass 1 -- cells with a face on the wall
        // WHAT A FACE'S CELL TAKES IS nearWallDist's NUMBER: the smallest distance from the cell's centre to the
        // face itself and to every wall face sharing a vertex with it, over the combined patch. So the faces are
        // measured by nearWallDistKept -- the candidate lists kept with the cache, the faces on the host's
        // threads -- and written here in the combined order, where the last face of a cell still wins.
        // MEASURED on RAS/motorBike, 2026-10-05 (a topology change a step): the loop below 4.6 ms a step.
        //   BRAE_CONTROL_WALL_DIST_PASS1_SERIAL=1      the loop, as before
        //   BRAE_CONTROL_WALL_DIST_PASS1_CHECK=1       every face's number compared with the loop's, bitwise
        //   BRAE_CONTROL_WALL_DIST_PASS1_SELF_ONLY=1   a gate's CONTROL, deliberately wrong: no neighbour is measured
        timedPart.emplace("wallDist correction: pass 1, the cells with a face on the wall");
        static const bool pass1Serial = std::getenv("BRAE_CONTROL_WALL_DIST_PASS1_SERIAL") != nullptr;
        static const bool pass1Check = std::getenv("BRAE_CONTROL_WALL_DIST_PASS1_CHECK") != nullptr;
        static const bool pass1SelfOnly = std::getenv("BRAE_CONTROL_WALL_DIST_PASS1_SELF_ONLY") != nullptr;
        const auto loopBest = [&](
            std::size_t i)
        {
            const vector& Cc = C[wfCell[i]];
            // getPointNeighbours "adds myself" first
            scalar best = distTo(Cc, (label)i);
            for (label j = fo[wf[i]]; j < fo[wf[i] + 1]; ++j)
            {
                for (const label nb : k.pointFaces[k.pointSlot[fv[j]]])
                {
                    if (nb != (label)i) best = std::fmin(best, distTo(Cc, nb));
                }
            }
            return best;
        };
        if (pass1Serial)
        {
            for (std::size_t i = 0; i < wf.size(); ++i)
            {
                // unconditional: last face wins, as OF does
                y[wfCell[i]] = loopBest(i);
                claimed[wfCell[i]] = 1;
            }
        }
        else
        {
            const std::vector<std::vector<scalar>> yFace =
                nearWallDistKept(m, g, patches, k.near, nearWallThreads(), pass1SelfOnly);
            std::size_t i = 0;
            for (std::size_t pi = 0; pi < patches.size(); ++pi)
            {
                if (patches[pi].type != "wall") continue;
                for (label j = 0; j < patches[pi].size; ++j)
                {
                    const scalar best = yFace[pi][static_cast<std::size_t>(j)];
                    if (pass1Check)
                    {
                        const scalar want = loopBest(i);
                        if (std::memcmp(&best, &want, sizeof(scalar)) != 0)
                        {
                            char line[240];
                            std::snprintf(line, sizeof(line),
                                          "brae cellWallDist: BRAE_CONTROL_WALL_DIST_PASS1_CHECK: patch %s, face "
                                          "%ld is %.17g and the loop gives %.17g.", patches[pi].name.c_str(),
                                          (long)j, best, want);
                            throw std::runtime_error(line);
                        }
                    }
                    // the combined order: last face wins, as OF does
                    y[wfCell[i]] = best;
                    claimed[wfCell[i]] = 1;
                    ++i;
                }
            }
        }

        // pass 1's face for wallIndex: smallestDist's minFacei over the face's candidates (strict `<`, the face itself
        // first) and nearestFace.insert(celli, nWalls + minFacei), which keeps a cell's FIRST. OpenFOAM's candidates after
        // the face itself are getPointNeighbours' (edge neighbours, then point-only ones) and these are the faces around
        // each of its points in turn: the minimum is the same, and the index differs only where two candidates other
        // than the face itself tie below it.
        if (wallIndex || wallNormal)
        {
            corrFace.assign(nCells, label(-1));
            corrSet.assign(nCells, 0);
            for (std::size_t i = 0; i < wf.size(); ++i)
            {
                const label c = wfCell[i];
                const vector& Cc = C[c];
                scalar best = distTo(Cc, (label)i);
                label arg = (label)i;
                for (label j = fo[wf[i]]; j < fo[wf[i] + 1]; ++j)
                {
                    for (const label nb : k.pointFaces[k.pointSlot[fv[j]]])
                    {
                        if (nb == (label)i) continue;
                        const scalar d = distTo(Cc, nb);
                        if (d < best)
                        {
                            best = d;
                            arg = nb;
                        }
                    }
                }
                if (!corrSet[c])
                {
                    corrFace[c] = (label)i + arg;
                    corrSet[c] = 1;
                }
            }
        }
        // pass 2 -- cells with only a point on the wall; first meshPoint to reach one wins and locks it
        timedPart.emplace("wallDist correction: pass 2, the cells with a point on the wall");
        for (std::size_t pi = 0; pi < k.meshPoints.size(); ++pi)
        {
            const std::vector<label>& faces = k.pointFaces[pi];
            for (const label c : k.pointCells[pi])
            {
                if (claimed[c]) continue;
                scalar best = nwdGreat;
                label arg = -1;
                for (const label nb : faces)
                {
                    const scalar d = distTo(C[c], nb);
                    if (d < best)
                    {
                        best = d;
                        arg = nb;
                    }
                }
                y[c] = best;
                claimed[c] = 1;
                if ((wallIndex || wallNormal) && !corrSet[c] && arg >= 0)
                {
                    corrFace[c] = wf[arg];   // nearestFace.insert(celli, wallPatch.addressing()[minFacei]): a mesh face
                    corrSet[c] = 1;
                }
            }
        }
    }

    }   // correctWalls -- patchWave.C:203

    // the wave's nearest wall-face centre per reached cell -> the IDDES wall-normal direction (C - origin). Cells the
    // wave never reached keep the default (C, degenerate). Does not alter y (the correctWalls override above is intact).
    if (wallOrigin)
        for (label c = 0; c < nCells; ++c)
            if (cellSet[c]) (*wallOrigin)[c] = cellOrg[c];
    // ...and wallDist::n(): the wave's normal, except on a cell the near-wall correction rewrote, which takes the data of
    // the face that correction names (patchDataWave.C correct(): `cellData_[celli] = faceInfo[nearestFace[celli]].data()`)
    // -- the same face wallIndex reads below, nWalls + minFacei read as a mesh face in the first pass. MEASURED on
    // pimpleFoam/LES/surfaceMountedCube: with the wave's own normal there, IDDESDelta's delta differed from OpenFOAM's in
    // 961 of 19,800 cells (a floor cell beside the cube took the floor's normal where OpenFOAM's took another face's;
    // Arrhenius 6026722). CONTROL BRAE_CONTROL_WALL_NORMAL_WAVE_ONLY=1: the wave's normal everywhere, as before.
    if (wallNormal)
    {
        static const bool waveOnly = std::getenv("BRAE_CONTROL_WALL_NORMAL_WAVE_ONLY") != nullptr;
        for (label c = 0; c < nCells; ++c)
        {
            if (!waveOnly && !corrSet.empty() && corrSet[c])
            {
                const label f = corrFace[c];
                if (f < 0 || f >= nFaces || static_cast<std::size_t>(f) >= faceNrmAll.size())
                {
                    throw std::runtime_error("brae cellWallDist: the near-wall correction names face " + std::to_string(f)
                                             + " for cell " + std::to_string(c) + ", outside the mesh's faces; refused "
                                             "rather than read past the face list.");
                }
                (*wallNormal)[c] = faceNrmAll[static_cast<std::size_t>(f)];
            }
            else if (cellSet[c])
            {
                (*wallNormal)[c] = cellNrm[c];
            }
        }
    }
    if (wallIndex)
    {
        wallIndex->assign(nCells, label(-1));
        for (label c = 0; c < nCells; ++c)
        {
            if (!corrSet.empty() && corrSet[c])
            {
                const label f = corrFace[c];
                if (f < 0 || f >= nFaces)
                {
                    throw std::runtime_error("brae cellWallDist: the near-wall correction names face " + std::to_string(f)
                                             + " for cell " + std::to_string(c) + ", outside the mesh's "
                                             + std::to_string(nFaces) + " faces (OpenFOAM's first pass adds two wall-patch "
                                             "indices, nWalls + minFacei, and reads the sum as a mesh face); refused "
                                             "rather than read past the face list.");
                }
                (*wallIndex)[c] = faceSrc[static_cast<std::size_t>(f)];
            }
            else if (cellSet[c])
            {
                (*wallIndex)[c] = cellSrc[c];
            }
        }
    }
    return y;
}

// OF wallDist `method exactDistance` (patchDistMethods::exact): the TRUE Euclidean distance from every
// cell centre to the nearest point on the WALL SURFACE, not the connectivity-propagated wave above.
//
// OF triangulates the wall patches into a distributedTriSurfaceMesh and calls findNearest on an octree.
// brae measures to the face POLYGON instead, via the same pointToFaceDist (OF face::nearestPoint's
// centre-fan) that nearWallDist uses. For a PLANAR face the two agree exactly -- any correct
// triangulation of a planar polygon covers the same point set, so the nearest point is the same. They can
// differ on a WARPED face, where the triangulations disagree about the surface between the vertices; that
// is a genuine, small difference and is noted rather than hidden.
//
// WHY A GRID. Brute force is O(nCells * nWallFaces) and the cases that ask for exactDistance are not
// small: pimpleFoam/LES/wallMountedHump is 2.3M cells. Wall faces are bucketed into a uniform grid, and
// each query expands in Chebyshev rings until the searched box is guaranteed to contain the answer --
// exact, not approximate, because the stopping bound is the distance from the query point to the OUTSIDE
// of the box already searched, and every face is bucketed into every grid cell its bounding box touches.
inline std::vector<scalar> exactCellWallDist(
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& fvp,
    // optional: the outward unit normal of the wall face the nearest point was found on -- OF's
    // wallDist::n() for this method (`surf.getNormal(info, n)`, the surface normal AT the hit). A case
    // that writes `nRequired yes` under wallDist is asking for exactly this field; NACA4412 does.
    std::vector<vector>* wallNormal = nullptr)
{
    const std::vector<vector>& pts = m.points();
    const std::vector<label>&  fv  = m.faceVerts();
    const std::vector<label>&  fo  = m.faceOffsets();
    const std::vector<vector>& C   = g.C();
    const label nC = m.nCells();

    if (wallNormal) wallNormal->assign(nC, vector{0, 0, 0});
    std::vector<label> wallFace;
    for (const FvPatch& p : fvp)
        if (p.type == "wall")
            for (label i = 0; i < p.size; ++i) wallFace.push_back(p.start + i);

    std::vector<scalar> y(nC, 0.0);
    if (wallFace.empty()) return y;   // no walls -> OF leaves y at its initial value

    // per-face bounding box + the overall one
    const label nW = static_cast<label>(wallFace.size());
    std::vector<vector> bLo(nW), bHi(nW);
    vector lo{ nwdGreat,  nwdGreat,  nwdGreat};
    vector hi{-nwdGreat, -nwdGreat, -nwdGreat};
    for (label w = 0; w < nW; ++w)
    {
        const label f = wallFace[w];
        vector a{ nwdGreat,  nwdGreat,  nwdGreat};
        vector b{-nwdGreat, -nwdGreat, -nwdGreat};
        for (label j = fo[f]; j < fo[f + 1]; ++j)
        {
            const vector& q = pts[fv[j]];
            a.x = std::fmin(a.x, q.x); a.y = std::fmin(a.y, q.y); a.z = std::fmin(a.z, q.z);
            b.x = std::fmax(b.x, q.x); b.y = std::fmax(b.y, q.y); b.z = std::fmax(b.z, q.z);
        }
        bLo[w] = a; bHi[w] = b;
        lo.x = std::fmin(lo.x, a.x); lo.y = std::fmin(lo.y, a.y); lo.z = std::fmin(lo.z, a.z);
        hi.x = std::fmax(hi.x, b.x); hi.y = std::fmax(hi.y, b.y); hi.z = std::fmax(hi.z, b.z);
    }
    // pad so a degenerate (planar/2D) extent still has a positive cell size
    const scalar span = std::fmax(std::fmax(hi.x - lo.x, hi.y - lo.y), std::fmax(hi.z - lo.z, scalar(1e-30)));
    const scalar pad  = 1e-6 * span;
    lo.x -= pad; lo.y -= pad; lo.z -= pad;
    hi.x += pad; hi.y += pad; hi.z += pad;

    // ~1 face per grid cell, capped so the grid itself stays small
    const scalar target = std::cbrt(std::fmax((hi.x-lo.x)*(hi.y-lo.y)*(hi.z-lo.z), scalar(1e-300))
                                    / std::fmax(scalar(nW), scalar(1)));
    const scalar h = std::fmax(target, span * scalar(1e-4));
    // Size the grid by its TOTAL bucket count, not per axis. A per-axis cap alone lets a 3D mesh ask for
    // 512^3 buckets -- the offsets array is then over half a gigabyte and its prefix sum dominates the
    // run. wallMountedHump (2.3M cells) sat in set-up for minutes before this was bounded.
    auto dimsFor = [&](scalar hh, int& ax, int& ay, int& az)
    {
        auto d1 = [&](scalar ext) { return std::max(1, std::min(1024, (int)std::floor(ext / hh) + 1)); };
        ax = d1(hi.x - lo.x); ay = d1(hi.y - lo.y); az = d1(hi.z - lo.z);
    };
    int nx = 1, ny = 1, nz = 1;
    {
        scalar hh = h;
        const double cap = std::max(4.0*double(nW), 1.0e5);
        for (int it = 0; it < 24; ++it)
        {
            dimsFor(hh, nx, ny, nz);
            if (double(nx)*double(ny)*double(nz) <= cap) break;
            hh *= std::cbrt(double(nx)*double(ny)*double(nz)/cap)*1.05;
        }
    }
    const vector hs{ (hi.x-lo.x)/nx, (hi.y-lo.y)/ny, (hi.z-lo.z)/nz };
    auto gidx = [&](int i, int j, int k) { return (std::size_t)((k*ny + j)*(std::size_t)nx + i); };
    auto clampi = [](int v, int n) { return v < 0 ? 0 : (v >= n ? n - 1 : v); };

    // CSR bucket: every face into every grid cell its bbox touches (count, then fill)
    std::vector<label> cnt((std::size_t)nx*ny*nz + 1, 0);
    auto range = [&](label w, int* i0, int* i1, int* j0, int* j1, int* k0, int* k1)
    {
        *i0 = clampi((int)std::floor((bLo[w].x - lo.x)/hs.x), nx);
        *i1 = clampi((int)std::floor((bHi[w].x - lo.x)/hs.x), nx);
        *j0 = clampi((int)std::floor((bLo[w].y - lo.y)/hs.y), ny);
        *j1 = clampi((int)std::floor((bHi[w].y - lo.y)/hs.y), ny);
        *k0 = clampi((int)std::floor((bLo[w].z - lo.z)/hs.z), nz);
        *k1 = clampi((int)std::floor((bHi[w].z - lo.z)/hs.z), nz);
    };
    for (label w = 0; w < nW; ++w)
    {
        int i0,i1,j0,j1,k0,k1; range(w,&i0,&i1,&j0,&j1,&k0,&k1);
        for (int k = k0; k <= k1; ++k) for (int j = j0; j <= j1; ++j) for (int i = i0; i <= i1; ++i)
            ++cnt[gidx(i,j,k) + 1];
    }
    for (std::size_t q = 1; q < cnt.size(); ++q) cnt[q] += cnt[q-1];
    std::vector<label> bucket(cnt.back());
    { std::vector<label> at(cnt.begin(), cnt.end() - 1);
      for (label w = 0; w < nW; ++w)
      {
          int i0,i1,j0,j1,k0,k1; range(w,&i0,&i1,&j0,&j1,&k0,&k1);
          for (int k = k0; k <= k1; ++k) for (int j = j0; j <= j1; ++j) for (int i = i0; i <= i1; ++i)
              bucket[at[gidx(i,j,k)]++] = w;
      } }

    for (label c = 0; c < nC; ++c)
    {
        const vector& p = C[c];
        const int ci = clampi((int)std::floor((p.x - lo.x)/hs.x), nx);
        const int cj = clampi((int)std::floor((p.y - lo.y)/hs.y), ny);
        const int ck = clampi((int)std::floor((p.z - lo.z)/hs.z), nz);
        scalar best = nwdGreat;
        label  bestFace = -1;
        const int rMax = std::max(nx, std::max(ny, nz));
        for (int r = 0; r <= rMax; ++r)
        {
            // the shell at Chebyshev radius r (r = 0 is the query's own cell)
            const int i0 = ci - r, i1 = ci + r, j0 = cj - r, j1 = cj + r, k0 = ck - r, k1 = ck + r;
            for (int k = k0; k <= k1; ++k)
            {
                if (k < 0 || k >= nz) continue;
                const bool kEdge = (k == k0 || k == k1);
                for (int j = j0; j <= j1; ++j)
                {
                    if (j < 0 || j >= ny) continue;
                    const bool jEdge = (j == j0 || j == j1);
                    const int step = (kEdge || jEdge) ? 1 : (i1 - i0 == 0 ? 1 : i1 - i0);
                    for (int i = i0; i <= i1; i += step)
                    {
                        if (i < 0 || i >= nx) continue;
                        const std::size_t gi = gidx(i,j,k);
                        for (label b = cnt[gi]; b < cnt[gi+1]; ++b)
                        {
                            const label f = wallFace[bucket[b]];
                            const scalar d = pointToFaceDist(p, pts, fv, fo[f], fo[f+1]);
                            if (d < best) { best = d; bestFace = f; }
                        }
                    }
                }
            }
            // STOP when the box already searched provably contains the nearest face. Any face not yet
            // seen lies outside that box, so it is at least this far away.
            const scalar bx = lo.x + (i0    )*hs.x, bX = lo.x + (i1 + 1)*hs.x;
            const scalar by = lo.y + (j0    )*hs.y, bY = lo.y + (j1 + 1)*hs.y;
            const scalar bz = lo.z + (k0    )*hs.z, bZ = lo.z + (k1 + 1)*hs.z;
            const scalar guard = std::fmin(std::fmin(std::fmin(p.x - bx, bX - p.x),
                                                     std::fmin(p.y - by, bY - p.y)),
                                           std::fmin(p.z - bz, bZ - p.z));
            if (best <= std::fmax(guard, scalar(0))) break;
        }
        y[c] = best;
        if (wallNormal && bestFace >= 0)
        {
            const scalar a = g.magSf()[bestFace];
            if (a > scalar(0))
            {
                const vector& sf = g.Sf()[bestFace];
                (*wallNormal)[c] = vector{sf.x/a, sf.y/a, sf.z/a};
            }
        }
    }
    return y;
}

} // namespace brae
