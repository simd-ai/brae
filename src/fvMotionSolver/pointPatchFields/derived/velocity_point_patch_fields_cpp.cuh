#pragma once
// The prescribed point conditions of velocityLaplacian's pointMotionU: fixedValue-derived conditions whose updateCoeffs
// computes the patch's point velocity from the time, the time step and the patch's points. The host reference.
//
// provenance:
//   openfoam: src/fvMotionSolver/pointPatchFields/derived/oscillatingVelocity/
//                 oscillatingVelocityPointPatchVectorField.C:55-80 (dictionary constructor), :141-159 (updateCoeffs),
//                 :162-169 (write)
//             src/fvMotionSolver/pointPatchFields/derived/angularOscillatingVelocity/
//                 angularOscillatingVelocityPointPatchVectorField.C:58-86, :153-180, :183-196
//             src/OpenFOAM/fields/pointPatchFields/derived/timeVaryingUniformFixedValue/
//                 timeVaryingUniformFixedValuePointPatchField.C:66-78, :111-120, :124-131
//             src/mesh/snappyHexMesh/externalDisplacementMeshMover/zeroFixedValue/zeroFixedValuePointPatchField.C:45-55
//   tests:    tests/bc_rows/rows_point.py -- pimpleFoam's and rhoCentralFoam's rows of each type, against OpenFOAM v2412.
//
// A VELOCITY THAT PUTS THE POINTS WHERE THE MOTION WANTS THEM at the end of the step: (target - localPoints)/deltaT,
// localPoints the patch's points as the mesh stands before the move (pointPatch::localPoints), deltaT the step's.
#include "cf_types.cuh"
#include "displacement_point_patch_fields_cpp.cuh"
#include "foam_dict.cuh"
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace brae {

class VelocityPointPatchCondition
{
public:
    virtual ~VelocityPointPatchCondition() = default;

    virtual std::string type() const = 0;

    // updateCoeffs at `time` with the step `deltaT`: the velocity of each of the patch's points (meshPoints order), the
    // points as the mesh stands
    virtual std::vector<vector> updateCoeffs(
        scalar time,
        scalar deltaT,
        const std::vector<vector>& localPoints) const = 0;

    // write()'s entries after `type`; `valueFirst` says whether OpenFOAM writes `value` before them
    virtual std::vector<PointPatchEntry> entries() const = 0;

    virtual bool valueFirst() const
    {
        return false;
    }

    // the condition named `type`, or null when it is not one of these. localPoints are the patch's points as the mesh
    // stands at construction
    static std::unique_ptr<VelocityPointPatchCondition> New(
        const std::string& type,
        const FoamDict& dict,
        const std::string& who,
        const std::vector<vector>& localPoints,
        const std::string& caseDir);
};

namespace velocityPointPatchDetail {

// the constructors call updateCoeffs before p0 is set when `value` is absent (oscillatingVelocity...C:67-79,
// angularOscillatingVelocity...C:73-85), on an empty p0: refused, as for angularOscillatingDisplacement
inline void requireValue(
    const FoamDict& d,
    const std::string& who,
    const std::string& type)
{
    if (!d.find("value"))
    {
        throw std::runtime_error(who + ": " + type + " without `value`: OpenFOAM's constructor then evaluates the "
                                 "condition before it has read p0; give `value`.");
    }
}

// p0: the entry, else the patch's points as the mesh stands at construction
inline std::vector<vector> p0(
    const FoamDict& d,
    const std::string& who,
    const std::vector<vector>& localPoints)
{
    if (d.find("p0"))
    {
        return displacementPointPatchDetail::requiredVectorField(d, "p0", who, localPoints.size());
    }
    return localPoints;
}

inline PointPatchEntry listEntry(
    const std::string& k,
    const std::vector<vector>& v)
{
    return listPointPatchEntry(k, v);
}

} // namespace velocityPointPatchDetail

// (p0 + amplitude*sin(omega*t) - localPoints)/deltaT
class OscillatingVelocityPointPatch : public VelocityPointPatchCondition
{
public:
    OscillatingVelocityPointPatch(
        const FoamDict& d,
        const std::string& who,
        const std::vector<vector>& localPoints)
    :
        amplitude_(displacementPointPatchDetail::requiredVector(d, "amplitude", who)),
        omega_(displacementPointPatchDetail::requiredScalar(d, "omega", who))
    {
        velocityPointPatchDetail::requireValue(d, who, type());
        p0_ = velocityPointPatchDetail::p0(d, who, localPoints);
    }

    std::string type() const override
    {
        return "oscillatingVelocity";
    }

    std::vector<vector> updateCoeffs(
        scalar time,
        scalar deltaT,
        const std::vector<vector>& localPoints) const override
    {
        // three Field operations, each its own loop: the sum, the difference, the quotient
        const vector a = amplitude_*std::sin(omega_*time);
        std::vector<vector> out(p0_.size());
        for (std::size_t i = 0; i < p0_.size(); ++i)
        {
            const vector target = p0_[i] + a;
            const vector d = target - localPoints[i];
            out[i] = vector{d.x/deltaT, d.y/deltaT, d.z/deltaT};
        }
        return out;
    }

    std::vector<PointPatchEntry> entries() const override
    {
        return {displacementPointPatchDetail::vectorEntry("amplitude", amplitude_),
                displacementPointPatchDetail::scalarEntry("omega", omega_),
                velocityPointPatchDetail::listEntry("p0", p0_)};
    }

private:
    vector amplitude_;
    scalar omega_;
    std::vector<vector> p0_;
};

// (p0 rotated about axis through origin to angle0 + amplitude*sin(omega*t), less localPoints)/deltaT
class AngularOscillatingVelocityPointPatch : public VelocityPointPatchCondition
{
public:
    AngularOscillatingVelocityPointPatch(
        const FoamDict& d,
        const std::string& who,
        const std::vector<vector>& localPoints)
    :
        axis_(displacementPointPatchDetail::requiredVector(d, "axis", who)),
        origin_(displacementPointPatchDetail::requiredVector(d, "origin", who)),
        angle0_(displacementPointPatchDetail::requiredScalar(d, "angle0", who)),
        amplitude_(displacementPointPatchDetail::requiredScalar(d, "amplitude", who)),
        omega_(displacementPointPatchDetail::requiredScalar(d, "omega", who))
    {
        velocityPointPatchDetail::requireValue(d, who, type());
        p0_ = velocityPointPatchDetail::p0(d, who, localPoints);
    }

    std::string type() const override
    {
        return "angularOscillatingVelocity";
    }

    std::vector<vector> updateCoeffs(
        scalar time,
        scalar deltaT,
        const std::vector<vector>& localPoints) const override
    {
        const scalar angle = angle0_ + amplitude_*std::sin(omega_*time);
        const vector axisHat = axis_/mag(axis_);
        const scalar c = std::cos(angle);
        const scalar s = std::sin(angle);
        std::vector<vector> out(p0_.size());
        for (std::size_t i = 0; i < p0_.size(); ++i)
        {
            // p0 + p0Rel*(cos(angle) - 1) + (axisHat ^ p0Rel*sin(angle)) + (axisHat & p0Rel)*(1 - cos(angle))*axisHat
            // - localPoints, summed left to right as the field expression is, then over deltaT
            const vector p0Rel = p0_[i] - origin_;
            const vector a = p0Rel*(c - 1);
            const vector b = cross(axisHat, p0Rel*s);
            const vector e = (dot(axisHat, p0Rel)*(1 - c))*axisHat;
            const vector d = (((p0_[i] + a) + b) + e) - localPoints[i];
            out[i] = vector{d.x/deltaT, d.y/deltaT, d.z/deltaT};
        }
        return out;
    }

    std::vector<PointPatchEntry> entries() const override
    {
        return {displacementPointPatchDetail::vectorEntry("axis", axis_),
                displacementPointPatchDetail::vectorEntry("origin", origin_),
                displacementPointPatchDetail::scalarEntry("angle0", angle0_),
                displacementPointPatchDetail::scalarEntry("amplitude", amplitude_),
                displacementPointPatchDetail::scalarEntry("omega", omega_),
                velocityPointPatchDetail::listEntry("p0", p0_)};
    }

private:
    vector axis_;
    vector origin_;
    scalar angle0_;
    scalar amplitude_;
    scalar omega_;
    std::vector<vector> p0_;
};

// a condition that reads the time alone (timeVaryingUniformFixedValue, zeroFixedValue): the displacement solver's port,
// its value taken as the velocity
class TimeOnlyVelocityPointPatch : public VelocityPointPatchCondition
{
public:
    explicit TimeOnlyVelocityPointPatch(std::unique_ptr<DisplacementPointPatchCondition> c)
    :
        c_(std::move(c))
    {}

    std::string type() const override
    {
        return c_->type();
    }

    std::vector<vector> updateCoeffs(
        scalar time,
        scalar deltaT,
        const std::vector<vector>& localPoints) const override
    {
        (void)deltaT;
        return c_->updateCoeffs(time, localPoints);
    }

    std::vector<PointPatchEntry> entries() const override
    {
        return c_->entries();
    }

    bool valueFirst() const override
    {
        return c_->valueFirst();
    }

private:
    std::unique_ptr<DisplacementPointPatchCondition> c_;
};

inline std::unique_ptr<VelocityPointPatchCondition> VelocityPointPatchCondition::New(
    const std::string& type,
    const FoamDict& dict,
    const std::string& who,
    const std::vector<vector>& localPoints,
    const std::string& caseDir)
{
    const std::string w = who + " (" + type + ")";
    if (type == "oscillatingVelocity")
    {
        return std::make_unique<OscillatingVelocityPointPatch>(dict, w, localPoints);
    }
    if (type == "angularOscillatingVelocity")
    {
        return std::make_unique<AngularOscillatingVelocityPointPatch>(dict, w, localPoints);
    }
    if (type == "timeVaryingUniformFixedValue" || type == "zeroFixedValue")
    {
        return std::make_unique<TimeOnlyVelocityPointPatch>(
            DisplacementPointPatchCondition::New(type, dict, who, localPoints, localPoints, caseDir));
    }
    return nullptr;
}

} // namespace brae
