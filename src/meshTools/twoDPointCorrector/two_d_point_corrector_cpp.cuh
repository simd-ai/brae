#pragma once
// OpenFOAM's twoDPointCorrector: after a motion, the two points of every edge normal to a 2-D mesh's
// plane are put back on one line normal to it, about the mid-plane. The host reference.
//
// provenance:
//   openfoam: src/meshTools/twoDPointCorrector/twoDPointCorrector.C:44 (edgeOrthogonalityTol),
//                 :49-175 (calcAddressing), :200-212 (required_: nGeometricD() == 2),
//                 :270-307 (correctPoints), :310-357 (correctDisplacement)
//             src/meshTools/meshTools/meshTools.C:628-646 (constrainToMeshCentre)
//             src/OpenFOAM/meshes/primitiveMesh/primitiveMeshEdges.C (the edges it walks)
//             src/dynamicMesh/motionSolvers/motionSolver/motionSolver.C:207-210 (twoDCorrectPoints)
//   tests:    tests/displacement_laplacian_vs_openfoam.sh -- its only caller is the displacement motion
//             solver, and that gate runs the 2D cases where this correction is what keeps the
//             empty direction flat.
//
// THE PLANE NORMAL IS TAKEN ONCE, from the first face of the first non-empty `empty` patch, when the
// corrector is first used, and kept: the corrector is a MeshObject whose movePoints() keeps its
// addressing. The mid-plane is not kept: constrainToMeshCentre reads the mesh's bounds as they are.
//
// A WEDGE (milestone K, rhoCentralFoam's movingCone): the plane normal is the first wedge patch's centreNormal, and
// each point of a normal edge is snapped to its wedge plane (snapToWedge) about the edge's mid-point constrained to the
// mesh centre. wedgePolyPatch::calcGeometry runs once, on the mesh as read (the patch keeps it as the mesh moves): n_ is
// gAverage of the face unit normals face::unitNormal(points) gives -- sum over the faces divided by their number, not
// normalised -- then centreNormal from it, normalised, cosAngle = centreNormal & n_, axis = centreNormal ^ n_
// normalised (wedgePolyPatch.C calcGeometry). brae's shared wedgeGeometry() takes the patch's Sf/magSf and normalises
// the sum; the two agree to round-off, and this file takes OpenFOAM's own arithmetic. geometricD knocks out the
// wedge's centre-normal direction (polyMesh::calcDirections), so constrainToMeshCentre centres that component.
// The odd-points/half-the-edges check is OpenFOAM's for an empty 2-D mesh only: a wedge's axis points lie on no
// normal edge and stay where the motion puts them.
#include "cf_types.cuh"
#include "fv_geometry.cuh"
#include "fv_patch.cuh"
#include "primitive_mesh.cuh"
#include <vector>

namespace brae {

class TwoDPointCorrector
{
public:
    // twoDPointCorrector::New(mesh) and its calcAddressing, on the mesh as it stands
    void build(
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<FvPatch>& patches);

    bool required() const
    {
        return required_;
    }

    // correctPoints(p), with the bounds of the mesh whose points are `meshPoints`
    void correctPoints(
        const std::vector<vector>& meshPoints,
        std::vector<vector>& p) const;

    // correctDisplacement(p, disp): the same correction on the points p + disp, written back as displacements from p
    // (the mesh's current points, whose bounds give the mid-plane), as pointConstraints::constrainDisplacement applies
    // it (pointConstraints.C:419-423)
    void correctDisplacement(
        const std::vector<vector>& meshPoints,
        std::vector<vector>& disp) const;

private:
    bool required_ = false;
    vector planeNormal_{0, 0, 0};
    // the wedge (snapToWedge): wedgePolyPatch's axis and |acos(cosAngle)|, of the first wedge patch
    bool isWedge_ = false;
    vector wedgeAxis_{0, 0, 0};
    scalar wedgeAngle_ = 0;
    // polyMesh::geometricD() == -1, per component (the empty directions, and a wedge's centre normal)
    bool emptyDir_[3] = {false, false, false};
    // the edges normal to the plane, as (start, end) point pairs
    std::vector<label> normalEdgeStart_;
    std::vector<label> normalEdgeEnd_;
};

} // namespace brae
