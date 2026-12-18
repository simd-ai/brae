#pragma once
// velocityLaplacian's AUTO_WRITE fields as OpenFOAM writes them, for the drivers that run it (rhoCentralFoam, pimpleFoam's
// own translation unit pimple_vcl_motion.cu): cellMotionU (cellMotion with its value, the others bare) and pointMotionU
// (each point patch's condition with its entries). Apart from moving_mesh_write_cpp.cuh, which pimpleFoam's driver
// includes, so that the conditions' headers do not reach it.
#include "cf_types.cuh"
#include "fv_patch.cuh"
#include "moving_mesh_write_cpp.cuh"
#include "velocity_point_patch_fields_cpp.cuh"
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <vector>

namespace brae {

// the point patches with their conditions' entries in their write() order (velocity_point_patch_fields_cpp.cuh). A
// template on the solver, as writeVelocityComponentMotion is.
template <typename VelocitySolver>
inline void writeVelocityMotion(
    const std::string& out,
    const std::string& timeName,
    int prec,
    const std::vector<FvPatch>& patches,
    const VelocitySolver& vs)
{
    using movingMeshWrite::header;
    using movingMeshWrite::key;
    using movingMeshWrite::vectorList;
    using movingMeshWrite::vectorValue;
    {
        std::ofstream os(out + "/cellMotionU");
        os << std::setprecision(prec);
        header(os, "volVectorField", timeName, "cellMotionU");
        os << "dimensions      [0 1 -1 0 0 0 0];\n\n";
        vectorList(os, "internalField   ", vs.cellMotionU());
        os << "\nboundaryField\n{\n";
        for (std::size_t pi = 0; pi < patches.size(); ++pi)
        {
            os << "    " << patches[pi].name << "\n    {\n        type            " << vs.cellMotionUTypes()[pi]
               << ";\n";
            if (vs.cellMotionUTypes()[pi] == "cellMotion")
            {
                vectorList(os, key("value"), vs.cellMotionUBoundary()[pi]);
            }
            os << "    }\n";
        }
        os << "}\n\n\n// ************************************************************************* //\n";
    }
    {
        std::ofstream os(out + "/pointMotionU");
        os << std::setprecision(prec);
        header(os, "pointVectorField", timeName, "pointMotionU");
        os << "dimensions      [0 1 -1 0 0 0 0];\n\n";
        vectorList(os, "internalField   ", vs.pointMotionU());
        os << "\nboundaryField\n{\n";
        for (const auto& pp : vs.pointPatches())
        {
            os << "    " << pp.name << "\n    {\n        type            " << pp.typeName << ";\n";
            const bool valueFirst = !pp.condition || pp.condition->valueFirst();
            if (pp.fixesValue() && valueFirst)
            {
                vectorList(os, key("value"), pp.value);
            }
            if (pp.condition)
            {
                for (const PointPatchEntry& e : pp.condition->entries())
                {
                    switch (e.kind)
                    {
                        case PointPatchEntry::Kind::scalarValue:
                            os << key(e.keyword) << e.s << ";\n";
                            break;
                        case PointPatchEntry::Kind::vectorValue:
                            os << key(e.keyword);
                            vectorValue(os, e.v);
                            os << ";\n";
                            break;
                        case PointPatchEntry::Kind::vectorList:
                            vectorList(os, key(e.keyword), e.list);
                            break;
                        case PointPatchEntry::Kind::quotedText:
                            os << key(e.keyword) << '"' << e.text << "\";\n";
                            break;
                        case PointPatchEntry::Kind::raw:
                            os << key(e.keyword) << e.text << ";\n";
                            break;
                        case PointPatchEntry::Kind::block:
                        case PointPatchEntry::Kind::motionText:
                            throw std::runtime_error("brae: pointMotionU's patch " + pp.name + " (" + pp.typeName +
                                                     ") writes a sub-dictionary, which this writer does not echo.");
                    }
                }
            }
            if (pp.fixesValue() && !valueFirst)
            {
                vectorList(os, key("value"), pp.value);
            }
            os << "    }\n";
        }
        os << "}\n\n\n// ************************************************************************* //\n";
    }
}

} // namespace brae
