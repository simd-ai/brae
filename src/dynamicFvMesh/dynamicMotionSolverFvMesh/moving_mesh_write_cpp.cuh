#pragma once
// A moving mesh's AUTO_WRITE objects as OpenFOAM writes them, shared by the drivers that write a moving mesh (rhoCentralFoam's
// milestone K, pimpleFoam): <time>/polyMesh/points (vectorField), and velocityComponentLaplacian's cellMotionU<c> (cellMotion
// with its value, the point-derived constraint types without) and pointMotionU<c> (the point patches as read:
// uniformFixedValue's value and uniformValue, the constraint types bare). A list whose entries are all equal is written
// `uniform` (Field::writeEntry). Moved here unchanged from rhoCentralFoam.cu's writeMotion.
#include "cf_types.cuh"
#include "fv_patch.cuh"
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <string>
#include <vector>

namespace brae {

namespace movingMeshWrite {

inline void header(std::ostream& os, const char* cls, const std::string& loc, const std::string& obj)
{
    os << "FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       " << cls
       << ";\n    location    \"" << loc << "\";\n    object      " << obj << ";\n}\n\n";
}

inline void list(std::ostream& os, const char* key, const std::vector<scalar>& v)
{
    bool same = !v.empty();
    for (scalar x : v) same = same && (x == v.front());
    if (same) { os << key << "uniform " << v.front() << ";\n"; return; }
    os << key << "nonuniform List<scalar> \n" << v.size() << "\n(\n";
    for (scalar x : v) os << x << '\n';
    os << ")\n;\n";
}

} // namespace movingMeshWrite

// <out>/polyMesh/points, the mesh's points at the write: what a restart reads its mesh from (polyMesh's pointsInstance)
inline void writeMovedPoints(
    const std::string& out,
    const std::string& timeName,
    int prec,
    const std::vector<vector>& points)
{
    std::filesystem::create_directories(out + "/polyMesh");
    std::ofstream os(out + "/polyMesh/points");
    os << std::setprecision(prec);
    movingMeshWrite::header(os, "vectorField", timeName + "/polyMesh", "points");
    os << "\n" << points.size() << "\n(\n";
    for (const vector& q : points) os << '(' << q.x << ' ' << q.y << ' ' << q.z << ")\n";
    os << ")\n\n\n// ************************************************************************* //\n";
}

// velocityComponentLaplacian's cellMotionU<c> and pointMotionU<c>. A template on the solver so that this header does not
// include it: pimpleFoam's driver cannot (the port's volPointInterpolation and the driver's carry the same class name), and
// calls this from its own translation unit (pimple_vcl_motion.cu).
template <typename VelocitySolver>
inline void writeVelocityComponentMotion(
    const std::string& out,
    const std::string& timeName,
    int prec,
    const std::vector<FvPatch>& patches,
    const VelocitySolver& vc)
{
    using movingMeshWrite::header;
    using movingMeshWrite::list;
    const std::string c = vc.cmptName();
    {
        std::ofstream os(out + "/cellMotionU" + c);
        os << std::setprecision(prec);
        header(os, "volScalarField", timeName, "cellMotionU" + c);
        os << "dimensions      [0 1 -1 0 0 0 0];\n\n";
        list(os, "internalField   ", vc.cellMotionU());
        os << "\nboundaryField\n{\n";
        for (std::size_t pi = 0; pi < patches.size(); ++pi)
        {
            os << "    " << patches[pi].name << "\n    {\n        type            " << vc.cellMotionUTypes()[pi]
               << ";\n";
            if (vc.cellMotionUTypes()[pi] == "cellMotion")
                list(os, "        value           ", vc.cellMotionUBoundary()[pi]);
            os << "    }\n";
        }
        os << "}\n\n\n// ************************************************************************* //\n";
    }
    {
        std::ofstream os(out + "/pointMotionU" + c);
        os << std::setprecision(prec);
        header(os, "pointScalarField", timeName, "pointMotionU" + c);
        os << "dimensions      [0 1 -1 0 0 0 0];\n\n";
        list(os, "internalField   ", vc.pointMotionU());
        os << "\nboundaryField\n{\n";
        for (const auto& pp : vc.pointPatches())
        {
            os << "    " << pp.name << "\n    {\n        type            " << pp.typeName << ";\n";
            if (pp.fixesValue())
            {
                os << "        value           uniform " << pp.value << ";\n";
                if (pp.typeName == "uniformFixedValue")
                    os << "        uniformValue    constant " << pp.value << ";\n";
            }
            os << "    }\n";
        }
        os << "}\n\n\n// ************************************************************************* //\n";
    }
}

} // namespace brae
