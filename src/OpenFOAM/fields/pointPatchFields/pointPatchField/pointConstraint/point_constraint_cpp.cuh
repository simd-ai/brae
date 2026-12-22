#pragma once
// OpenFOAM's pointConstraint: a Tuple2<label, vector> that accumulates up to three constraint directions -- the
// number of constraints and either the one normal (1), the one free direction (2) or nothing (0, 3). The host
// reference, shared by the mesh's point constraints and the rigid body's constraint tensors.
//
// provenance:
//   openfoam: src/OpenFOAM/fields/pointPatchFields/pointPatchField/pointConstraint/pointConstraintI.H:30-49
//                 (constructors: (0, Zero) by default), :60-86 (applyConstraint), :89-127 (combine),
//                 :130-148 (constraintTransformation)
//   brae:
//     callers:   point_constraints_cpp.cu (pointConstraints, applyConstraint and constraintTransformation),
//                sixdof_rigid_body_motion_cpp.cu (sixDoFRigidBodyMotion::addConstraints, every call)
//     tests:     tests/point_constraints_vs_openfoam.sh, tests/sixdof_motion_vs_openfoam.sh
//
// constraintTransformation OF A COUNT OF 0 IS THE IDENTITY (pointConstraintI.H:132-135). The mesh's point constraints
// never ask for it -- they keep only the non-zero ones (pointConstraints.C:310-340) -- but a rigid body with no
// translational constraint does: its tConstraints_ multiplies every velocity update, and a zero there freezes the body.
#include "cf_types.cuh"
#include <cmath>

namespace brae {

struct PointConstraint
{
    label  first = 0;
    vector second{0, 0, 0};
};

inline PointConstraint makePointConstraint(
    label count,
    const vector& n)
{
    PointConstraint pc;
    pc.first = count;
    pc.second = n;
    return pc;
}

// pointConstraintI.H:60-86
inline void applyConstraint(
    PointConstraint& pc,
    const vector&    cd)
{
    if (pc.first == 0)
    {
        pc.first = 1;
        pc.second = cd;
    }
    else if (pc.first == 1)
    {
        // cd ^ second(), VectorI.H:163-172
        const vector planeNormal = cross(cd, pc.second);
        const scalar magPlaneNormal =
            std::sqrt(planeNormal.x*planeNormal.x + planeNormal.y*planeNormal.y + planeNormal.z*planeNormal.z);
        if (magPlaneNormal > scalar(1e-3))
        {
            pc.first = 2;
            pc.second = vector{planeNormal.x/magPlaneNormal, planeNormal.y/magPlaneNormal,
                               planeNormal.z/magPlaneNormal};
        }
    }
    else if (pc.first == 2)
    {
        const scalar d = cd.x*pc.second.x + cd.y*pc.second.y + cd.z*pc.second.z;
        if (std::fabs(d) > scalar(1e-3))
        {
            pc.first = 3;
            pc.second = vector{0, 0, 0};
        }
    }
}

// pointConstraintI.H:89-127. A count-3 constraint absorbs everything; a count-1 one is replaced by the incoming
// constraint and then re-applied to it.
inline void combine(
    PointConstraint&       pc,
    const PointConstraint& other)
{
    if (pc.first == 0)
    {
        pc = other;
    }
    else if (pc.first == 1)
    {
        // Save single normal
        const vector n = pc.second;
        // Apply to supplied point constraint
        pc = other;
        applyConstraint(pc, n);
    }
    else if (pc.first == 2)
    {
        if (other.first == 0)
        {
        }
        else if (other.first == 1)
        {
            applyConstraint(pc, other.second);
        }
        else if (other.first == 2)
        {
            // Both constrained to line. Same (+-)direction?
            const scalar d = pc.second.x*other.second.x + pc.second.y*other.second.y + pc.second.z*other.second.z;
            if (std::fabs(d) <= (1.0 - 1e-3))
            {
                // Different directions
                pc.first = 3;
                pc.second = vector{0, 0, 0};
            }
        }
        else
        {
            pc.first = 3;
            pc.second = vector{0, 0, 0};
        }
    }
}

// pointConstraintI.H:130-148. sqr(v) is the symmTensor (x*x, x*y, x*z, y*y, y*z, z*z) (SymmTensorI.H:612-620),
// I - S negates the off-diagonals (:679-687), and the tensor is its symmetric fill (TensorI.H:74-79).
inline tensor constraintTransformation(const PointConstraint& pc)
{
    const vector& v = pc.second;
    if (pc.first == 0)
    {
        return tensor{1, 0, 0, 0, 1, 0, 0, 0, 1};
    }
    if (pc.first == 1)
    {
        const scalar xx = v.x*v.x;
        const scalar xy = v.x*v.y;
        const scalar xz = v.x*v.z;
        const scalar yy = v.y*v.y;
        const scalar yz = v.y*v.z;
        const scalar zz = v.z*v.z;
        return tensor{scalar(1) - xx, -xy, -xz,
                      -xy, scalar(1) - yy, -yz,
                      -xz, -yz, scalar(1) - zz};
    }
    if (pc.first == 2)
    {
        const scalar xx = v.x*v.x;
        const scalar xy = v.x*v.y;
        const scalar xz = v.x*v.z;
        const scalar yy = v.y*v.y;
        const scalar yz = v.y*v.z;
        const scalar zz = v.z*v.z;
        return tensor{xx, xy, xz, xy, yy, yz, xz, yz, zz};
    }
    return tensor{0, 0, 0, 0, 0, 0, 0, 0, 0};
}

} // namespace brae
