#pragma once
// brae::PrimitiveMesh, OpenFOAM polyMesh primitive topology.
// Mirrors src/OpenFOAM/meshes/polyMesh: points, faces (CSR), owner, neighbour, boundary
// patches. Internal faces occupy [0, nInternalFaces); boundary faces follow, grouped by
// patch. owner is non-decreasing (upper-triangular face ordering).
#include "cf_types.cuh"
#include "function1.cuh"   // cyclicACMI `scale`: the interface open-area fraction as a function of time
#include "codedPatchFunction1.cuh"   // ...or a per-face coded one
#include "foam_token_reader.cuh"
#include <cstdlib>
#include <string>
#include <stdexcept>
#include <vector>

namespace brae {

struct PatchInfo
{
    std::string name;
    std::string type;
    label       start = 0;  // first face index (startFace)
    label       size  = 0;  // number of faces (nFaces)
    std::string neighbourPatch;  // cyclic: paired patch name
    // cyclicACMI: the patch (a wall) that takes the UNCOVERED area fraction. The two are
    // geometrically COINCIDENT -- OF's blockMeshDict gives them the same faces -- and the AMI
    // overlap fraction splits the area between them (cyclicACMIPolyPatch.C:226,252). Empty for
    // every other patch type.
    std::string nonOverlapPatch;
    // cyclicPeriodicAMI: the coupled patch whose transform TILES this interface. The two sides of a
    // periodic AMI need not span the same sector, so OF covers the target by applying this patch's
    // transform to the source repeatedly until the weights sum to 1 (cyclicPeriodicAMIPolyPatch::
    // resetAMI). maxIter bounds that loop (OF default 36); matchTolerance is when to stop (OF 1e-4).
    std::string periodicPatch;
    label       maxIter = 36;
    scalar      matchTolerance = 1e-4;
    // ...and where the tiling starts: the periodic transforms already applied, and the sectors they wrap at
    // (cyclicPeriodicAMIPolyPatch.C, the dictionary constructor: nTransforms and nSectors, default 0)
    label       nTransforms = 0;
    label       nSectors = 0;
    std::vector<std::string> inGroups;  // polyBoundaryMesh groups this patch belongs to (boundaryField group match)
    std::string transform;       // cyclic: "translational" / "rotational" / "unknown"
    vector      rotationAxis{0, 0, 1};    // cyclic rotational: axis direction
    vector      rotationCentre{0, 0, 0};  // cyclic rotational: a point on the axis
    // a rotational AMI pair's rotationAngle in degrees as the file gives it (cyclicAMIPolyPatch.C:704-714 reads it on a
    // rotational pair only); rotationAngleDefined says it was given, and the transform is then built from it
    scalar      rotationAngle = 0;
    bool        rotationAngleDefined = false;
    // faceAreaWeightAMI's restartUncoveredSourceFace (faceAreaWeightAMI.C:597-600, default true): false leaves a face
    // the advancing front covered under 95% as it is (faceAreaWeightAMI.C:687)
    bool        amiRestartUncovered = true;
    // cyclicAMI translational: the dictionary's separationVector (cyclicAMIPolyPatch.C:733-735 reads it, MUST_READ), which
    // transformPosition subtracts from the neighbour's points; hasSeparationVector says it was given
    vector      separationVector{0, 0, 0};
    bool        hasSeparationVector = false;
    // mappedPatch (mappedPatchBase's dictionary, mappedPatchBase.C:1015-1140): how the patch samples. Empty strings are
    // keys the file does not give; mappedOther names a key this reader does not interpret (sampleDatabase, ...), so a
    // consumer can refuse it by name
    std::string mappedSampleMode;
    std::string mappedSampleRegion;
    std::string mappedSamplePatch;
    std::string mappedOffsetMode;
    // ...and the patch group whose other patch it samples where it names no samplePatch (coupleGroupIdentifier,
    // mappedPatchBaseI.H:42-90): createBaffles writes it on a mappedWall pair
    std::string mappedCoupleGroup;
    vector      mappedOffset{0, 0, 0};
    bool        hasMappedOffset = false;
    // ...and the other two offset forms (mappedPatchBase.C:1382-1420): offsetMode nonuniform's `offsets`, one per face,
    // and offsetMode normal's `distance`, from the boundary file or a condition's own dictionary (mapped::ownSampling:
    // mappedField, mappedMixedField)
    std::vector<vector> mappedOffsets;
    bool        hasMappedOffsets = false;
    scalar      mappedDistance = 0;
    bool        hasMappedDistance = false;
    std::string mappedOther;
    // ...and the AMI's keys (nearestPatchFaceAMI, mapped::meshAmiKeys): requireMatch, and the first tuning key the file
    // gives at other than its default (AMIInterpolation::write and its methods' write it only then, but
    // restartUncoveredSourceFace, which faceAreaWeightAMI writes at its default true too), refused by name in amiStencil
    bool        mappedRequireMatch = true;
    std::string mappedAmiOther;
    // cyclicACMI `scale` (OF cyclicACMIPolyPatch: PatchFunction1<scalar>::NewIfPresent(*this, "scale")):
    // a PRESCRIBED open-area fraction multiplying the geometric overlap mask, re-evaluated every step:
    //     scaledMask = min(1 - tol, max(tol, scale(t)*mask))
    // TJunctionSwitching closes a branch with `table ((0 1)(0.2 1)(0.3 0))`. Empty = no scaling, and
    // then the interface is the geometric overlap alone, exactly as before.
    Function1   acmiScale;
    // ...or `scale { type coded; code #{ ... #}; }`, a PatchFunction1 evaluated per FACE (RAS/
    // damBreakLeakage opens two faces of its baffle at t > 0.5). Only captured here: the one consumer
    // that evaluates it is the interFoam host loop's cyclic_acmi_cpp; applyACMIAreaScaling refuses it.
    bool                     acmiScaleCoded = false;
    CodedPatchFunction1Spec  acmiScaleCodedSpec;
    // the type the boundary file names, where `type` is the one brae runs it as: a cyclicSlip or a
    // nonuniformTransformCyclic is run as a cyclic (isCyclicAliasType). Every other patch: the same as type.
    std::string meshType;
};

// A cyclicACMI's `scale` belongs to the PAIR, not to one patch. OF keeps it on the OWNER (the half with
// the lower patch index, cyclicAMIPolyPatch::owner) and clones it onto the neighbour
// (cyclicACMIPolyPatch.C:107-110); a scale written on the slave half is discarded with a warning
// (line 838). Applied after the boundary file is read, and exposed here so a test can drive the same
// rule on an in-memory mesh instead of a copy of it.
inline void propagateACMIScale(std::vector<PatchInfo>& patches)
{
    for (std::size_t i = 0; i < patches.size(); ++i)
    {
        if (patches[i].type != "cyclicACMI") continue;
        std::size_t nbr = patches.size();
        for (std::size_t j = 0; j < patches.size(); ++j)
            if (patches[j].name == patches[i].neighbourPatch) { nbr = j; break; }
        if (nbr >= patches.size()) continue;             // dangling neighbourPatch: reported elsewhere
        if (i < nbr)                                     // this half is the owner
        {
            if (!patches[i].acmiScale.empty()) patches[nbr].acmiScale = patches[i].acmiScale;
            // a coded scale is cloned onto the neighbour PATCH (tgtScalePtr_ = srcScalePtr_.clone(
            // neighbPatch())), so the neighbour evaluates the same code on its own faces
            if (patches[i].acmiScaleCoded)
            {
                patches[nbr].acmiScaleCoded = true;
                patches[nbr].acmiScaleCodedSpec = patches[i].acmiScaleCodedSpec;
                patches[nbr].acmiScale = Function1();
            }
        }
        else if (!patches[i].acmiScale.empty() && !patches[nbr].acmiScale.empty())
        {
            patches[i].acmiScale = patches[nbr].acmiScale;   // both carry one: the owner's wins
        }
    }
}

class PrimitiveMesh
{
public:
    // Read points/faces/owner/neighbour/boundary from ONE polyMesh directory.
    void read(const std::string& polyMeshDir) { read(polyMeshDir, polyMeshDir, polyMeshDir); }

    // ...and from the THREE polyMesh's own instance resolution can give, because it resolves each file
    // separately and a moving mesh really does split them: `points` in every time directory, `faces` left
    // in constant (polyMesh.C:175-245, and cpu::timePaths::meshInstances mirrors it). owner and neighbour
    // are read beside the FACES, which is where polyMesh reads them from (faces_.instance()).
    void read(
        const std::string& pointsDir,
        const std::string& facesDir,
        const std::string& boundaryDir);

    // Construct in memory (e.g. a decomposePar local mesh). Faces must be ordered internal-first
    // (upper-triangular by owner) then boundary faces grouped by patch, exactly as read().
    void assign(
        std::vector<vector> points,
        std::vector<label> faceVerts,
        std::vector<label> faceOffsets,
        std::vector<label> owner,
        std::vector<label> neighbour,
        std::vector<PatchInfo> patches,
        label nCells)
    {
        points_ = std::move(points);
        faceVerts_ = std::move(faceVerts);
        faceOffsets_ = std::move(faceOffsets);
        owner_ = std::move(owner);
        neighbour_ = std::move(neighbour);
        patches_ = std::move(patches);
        nCells_ = nCells;
    }

    label nPoints()        const { return static_cast<label>(points_.size()); }
    label nFaces()         const { return static_cast<label>(owner_.size()); }
    label nInternalFaces() const { return static_cast<label>(neighbour_.size()); }
    label nCells()         const { return nCells_; }

    const std::vector<vector>&    points()      const { return points_; }

    // OF polyMesh::movePoints(newPoints) -- replace the point positions, keeping the topology
    // (faces, owner, neighbour, patches) untouched. The CALLER must then rebuild FvGeometry, exactly
    // as OF's fvMesh::movePoints follows polyMesh::movePoints with updateGeomNotOldVol() and
    // surfaceInterpolation::clearOut(): every derived quantity -- Sf, magSf, V, C, Cf, weights,
    // deltaCoeffs -- is a function of the points and is stale the moment they move.
    //
    // `points0` (the ORIGINAL positions) must be kept by the caller: OF's solidBodyMotionSolver
    // transforms points0 by an absolute function of t (points0MotionSolver), never the current points.
    // Transforming the current points each step would compound round-off and drift.
    void movePoints(std::vector<vector> newPoints)
    {
        if (newPoints.size() != points_.size())
            throw std::runtime_error("brae: movePoints with a different point count -- topology change "
                                     "is not supported (OF polyMesh::movePoints keeps topology fixed).");
        points_ = std::move(newPoints);
    }
    // The points alone, from <dir>/points (or points.gz): a moved mesh restarts from the start time's own polyMesh/points
    // (OF polyMesh's pointsInstance) and reads its faces and patches from constant/polyMesh.
    static std::vector<vector> readPointsAt(const std::string& dir)
    {
        PrimitiveMesh tmp;
        tmp.readPoints(dir);
        return tmp.points_;
    }
    const std::vector<label>&     faceVerts()   const { return faceVerts_; }
    const std::vector<label>&     faceOffsets() const { return faceOffsets_; }
    const std::vector<label>&     owner()       const { return owner_; }
    const std::vector<label>&     neighbour()   const { return neighbour_; }
    const std::vector<PatchInfo>& patches()     const { return patches_; }
    // Run patch i as `type`, keeping the boundary file's name in meshType (as readCyclicAlias does for a cyclic's
    // aliases): a driver that runs a mappedWall as the wall it derives from (mappedWallPolyPatch is a wallPolyPatch)
    void runPatchAs(
        std::size_t i,
        const std::string& type)
    {
        patches_.at(i).type = type;
    }

    // A mappedWall is a wall: mappedWallPolyPatch derives from wallPolyPatch (mappedWallPolyPatch.H:60-63) and
    // mappedWallFvPatch from wallFvPatch (mappedWallFvPatch.H:52-54), so OpenFOAM's wall distance (findPatchIDs
    // <wallPolyPatch>, wallDist.C:145, isA in polyBoundaryMeshTemplates.C:39), the wall functions' check (isA<wallFvPatch>,
    // nutWallFunctionFvPatchScalarField.C:47) and the turbulence models take it as one. brae keys those on type `wall`
    // and ran it as a plain patch. A solver that runs one calls this after its mesh read; meshType keeps `mappedWall`
    // for what samples through it and what is written. rhoCentralFoam refuses a mappedWall by name instead
    // (rhoCentralControls.cu) and does not call it. CONTROL BRAE_CONTROL_MAPPED_WALL_AS_PATCH=1: left as read, as before
    void runMappedWallsAsWalls()
    {
        if (std::getenv("BRAE_CONTROL_MAPPED_WALL_AS_PATCH") != nullptr)
        {
            return;
        }
        for (PatchInfo& p : patches_)
        {
            if (p.type == "mappedWall")
            {
                p.type = "wall";
            }
        }
    }

    label faceSize(label f)  const { return faceOffsets_[f + 1] - faceOffsets_[f]; }
    label faceVert(label f, label k) const { return faceVerts_[faceOffsets_[f] + k]; }

    // Public so a test can exercise the boundary parse on its own: the patch dictionary has grown
    // enough shapes (sub-dictionaries, wordLists, ACMI keys) to be worth testing without having to
    // synthesise a whole consistent polyMesh around it.
    void readBoundary(const std::string& dir);

private:
    void readPoints(const std::string& dir);
    void readFaces(const std::string& dir);
    void readOwner(const std::string& dir);
    void readNeighbour(const std::string& dir);
    // Binary mesh cache (BRAE_MESH_CACHE): the ASCII polyMesh parse is the #1 startup cost (millions of string tokens).
    // On a warm run we reload the parsed topology from a binary blob (raw fread of the POD arrays), like OpenFOAM
    // reusing its decomposePar processor* dirs. Auto-invalidated when the polyMesh/owner file is newer than the cache.
    bool loadBinary(const std::string& path);
    void writeBinary(const std::string& path) const;

    std::vector<vector>    points_;
    std::vector<label>     faceVerts_;    // CSR values
    std::vector<label>     faceOffsets_;  // CSR offsets, size nFaces+1
    std::vector<label>     owner_;
    std::vector<label>     neighbour_;
    std::vector<PatchInfo> patches_;
    label                  nCells_ = 0;
};

} // namespace brae
