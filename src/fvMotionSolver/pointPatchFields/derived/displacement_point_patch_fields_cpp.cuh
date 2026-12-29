#pragma once
// The prescribed point conditions of a displacement motion solver's pointDisplacement: fixedValue-derived conditions
// whose updateCoeffs computes the patch's displacement from the time and the patch's points. The host reference.
//
// provenance:
//   openfoam: src/fvMotionSolver/pointPatchFields/derived/oscillatingDisplacement/
//                 oscillatingDisplacementPointPatchVectorField.C:52-70 (dictionary constructor), :103-116 (updateCoeffs),
//                 :119-125 (write)
//             src/fvMotionSolver/pointPatchFields/derived/angularOscillatingDisplacement/
//                 angularOscillatingDisplacementPointPatchVectorField.C:58-86, :153-175, :178-191
//             src/fvMotionSolver/pointPatchFields/derived/waveDisplacement/
//                 waveDisplacementPointPatchVectorField.C:51-68, :103-121, :124-131
//             src/OpenFOAM/fields/pointPatchFields/derived/timeVaryingUniformFixedValue/
//                 timeVaryingUniformFixedValuePointPatchField.C:66-78, :111-120, :124-131
//             src/mesh/snappyHexMesh/externalDisplacementMeshMover/zeroFixedValue/zeroFixedValuePointPatchField.C
//                 (the dictionary constructor assigns Zero whatever `value` says)
//             src/dynamicMesh/motionSolvers/displacement/solidBody/pointPatchFields/derived/
//                 solidBodyMotionDisplacement/solidBodyMotionDisplacementPointPatchVectorField.C:54-75, :137-159
//                 (localPoints0: constant/polyMesh/points), :162-177, :180-190
//   tests:    tests/bc_rows/rows_point.py -- interFoam's rows of each type, against OpenFOAM v2412.
//
// THE PATCH'S POINTS ARE THE MESH'S AS IT STANDS at updateCoeffs (pointPatch::localPoints): waveDisplacement reads them,
// the others read the time alone or the points the patch had at the start (angularOscillatingDisplacement's p0, the
// solid-body motion's localPoints0).
#include "cf_types.cuh"
#include "foam_dict.cuh"
#include "interpolation_table_cpp.cuh"
#include "solid_body_motion_function_cpp.cuh"
#include <cmath>
#include <cstdlib>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace brae {

// one entry a condition's write() emits beside `type` and `value`, in OpenFOAM's order; the writer formats it. A block's
// text is its entries, already indented, written between braces under the keyword
struct PointPatchEntry
{
    enum class Kind
    {
        scalarValue,
        vectorValue,
        vectorList,
        quotedText,
        raw,
        block,
        // a sixDoF body's own entries (sixDoFRigidBodyMotion::write), which the writer asks the condition for at its
        // precision
        motionText
    };
    std::string keyword;
    Kind kind = Kind::raw;
    scalar s = 0;
    vector v{0, 0, 0};
    std::vector<vector> list;
    std::string text;
};

// The one builder of a PointPatchEntry (tools/default_audit.py's one-builder rule): every member set, the kind's own
// from the caller and the others empty, so no site leaves one at its initialiser
inline PointPatchEntry makePointPatchEntry(
    const std::string& keyword,
    PointPatchEntry::Kind kind,
    scalar s,
    const vector& v,
    const std::vector<vector>& list,
    const std::string& text)
{
    PointPatchEntry e;
    e.keyword = keyword;
    e.kind = kind;
    e.s = s;
    e.v = v;
    e.list = list;
    e.text = text;
    return e;
}

// a word or quoted string, or a sub-dictionary's text: Kind::raw, quotedText or block
inline PointPatchEntry textPointPatchEntry(
    const std::string& keyword,
    PointPatchEntry::Kind kind,
    const std::string& text)
{
    return makePointPatchEntry(keyword, kind, 0, vector{0, 0, 0}, {}, text);
}

// a list of vectors: Kind::vectorList
inline PointPatchEntry listPointPatchEntry(
    const std::string& keyword,
    const std::vector<vector>& list)
{
    return makePointPatchEntry(keyword, PointPatchEntry::Kind::vectorList, 0, vector{0, 0, 0}, list, "");
}

class DisplacementPointPatchCondition
{
public:
    virtual ~DisplacementPointPatchCondition() = default;

    virtual std::string type() const = 0;

    // updateCoeffs at `time`: the displacement of each of the patch's points (meshPoints order), the points as the mesh
    // stands
    virtual std::vector<vector> updateCoeffs(
        scalar time,
        const std::vector<vector>& localPoints) const = 0;

    // write()'s entries after `type`; `valueFirst` says whether OpenFOAM writes `value` before them
    virtual std::vector<PointPatchEntry> entries() const = 0;

    virtual bool valueFirst() const
    {
        return false;
    }

    // the condition named `type`, or null when it is not one of these. points0 are the patch's points as the mesh was
    // built (constant/polyMesh/points at meshPoints), localPoints the mesh's at the start
    static std::unique_ptr<DisplacementPointPatchCondition> New(
        const std::string& type,
        const FoamDict& dict,
        const std::string& who,
        const std::vector<vector>& points0,
        const std::vector<vector>& localPoints,
        const std::string& caseDir);
};

namespace displacementPointPatchDetail {

inline vector requiredVector(
    const FoamDict& d,
    const std::string& key,
    const std::string& who)
{
    const std::vector<std::string>* t = d.find(key);
    const std::vector<scalar> c = d.scalarListOr(key, {});
    if (!t || c.size() != 3)
    {
        throw std::runtime_error(who + ": `" + key + "` is missing or not a vector; OpenFOAM reads it with a "
                                 "mandatory lookup.");
    }
    return vector{c[0], c[1], c[2]};
}

inline scalar requiredScalar(
    const FoamDict& d,
    const std::string& key,
    const std::string& who)
{
    const std::vector<std::string>* t = d.find(key);
    if (!t || t->size() != 1)
    {
        throw std::runtime_error(who + ": `" + key + "` is missing or not a number; OpenFOAM reads it with get<scalar>.");
    }
    char* end = nullptr;
    const scalar v = std::strtod(t->front().c_str(), &end);
    if (end == t->front().c_str() || *end != '\0')
    {
        throw std::runtime_error(who + ": `" + key + " " + t->front() + "` is not a number.");
    }
    return v;
}

inline PointPatchEntry scalarEntry(
    const std::string& k,
    scalar s)
{
    return makePointPatchEntry(k, PointPatchEntry::Kind::scalarValue, s, vector{0, 0, 0}, {}, "");
}

inline PointPatchEntry vectorEntry(
    const std::string& k,
    const vector& v)
{
    return makePointPatchEntry(k, PointPatchEntry::Kind::vectorValue, 0, v, {}, "");
}

// a dictionary's entries as text, leaves then sub-dictionaries (FoamDict keeps the two apart), each leaf's tokens
// joined by one space. A quoted string stays quoted: unquoted, `"$FOAM_CASE/a.dat"` reads back as a scoped `$` name,
// which stops (ISstream.C:53-57, primitiveEntry.C:156-166)
inline std::string dictText(
    const FoamDict& d,
    int indent)
{
    std::ostringstream os;
    const std::string pad(static_cast<std::size_t>(indent), ' ');
    for (const auto& leaf : d.leaves)
    {
        os << pad << leaf.first;
        bool first = true;
        for (const std::string& t : leaf.second)
        {
            if (first && d.keyQuoted(leaf.first))
            {
                os << " \"" << t << '"';
            }
            else
            {
                os << ' ' << t;
            }
            first = false;
        }
        os << ";\n";
    }
    for (const auto& sub : d.subs)
    {
        os << pad << sub.first << "\n" << pad << "{\n" << dictText(sub.second, indent + 4) << pad << "}\n";
    }
    return os.str();
}

// vectorField(key, dict, size): `uniform (x y z)` or `nonuniform List<vector> N ((x y z) ...)` of the patch's n points
inline std::vector<vector> requiredVectorField(
    const FoamDict& d,
    const std::string& key,
    const std::string& who,
    std::size_t n)
{
    const std::vector<std::string>* t = d.find(key);
    const std::vector<scalar> c = d.scalarListOr(key, {});
    if (t && !t->empty() && t->front() == "uniform" && c.size() == 3)
    {
        return std::vector<vector>(n, vector{c[0], c[1], c[2]});
    }
    // nonuniform List<vector> N (...): the size, then three numbers a point
    if (t && !t->empty() && t->front() == "nonuniform" && c.size() == 3*n + 1 && static_cast<std::size_t>(c[0]) == n)
    {
        std::vector<vector> out(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            out[i] = vector{c[1 + 3*i], c[2 + 3*i], c[3 + 3*i]};
        }
        return out;
    }
    throw std::runtime_error(who + ": `" + key + "` is neither `uniform (x y z)` nor a nonuniform List<vector> of the "
                             "patch's " + std::to_string(n) + " points.");
}

} // namespace displacementPointPatchDetail

// amplitude*sin(omega*t) on every point
class OscillatingDisplacementPointPatch : public DisplacementPointPatchCondition
{
public:
    OscillatingDisplacementPointPatch(
        const FoamDict& d,
        const std::string& who)
    :
        amplitude_(displacementPointPatchDetail::requiredVector(d, "amplitude", who)),
        omega_(displacementPointPatchDetail::requiredScalar(d, "omega", who))
    {}

    std::string type() const override
    {
        return "oscillatingDisplacement";
    }

    std::vector<vector> updateCoeffs(
        scalar time,
        const std::vector<vector>& localPoints) const override
    {
        return std::vector<vector>(localPoints.size(), amplitude_*std::sin(omega_*time));
    }

    std::vector<PointPatchEntry> entries() const override
    {
        return {displacementPointPatchDetail::vectorEntry("amplitude", amplitude_),
                displacementPointPatchDetail::scalarEntry("omega", omega_)};
    }

private:
    vector amplitude_;
    scalar omega_;
};

// each point turned about axis through origin from its p0 to angle0 + amplitude*sin(omega*t)
class AngularOscillatingDisplacementPointPatch : public DisplacementPointPatchCondition
{
public:
    AngularOscillatingDisplacementPointPatch(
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
        // the constructor calls updateCoeffs before p0 is set when `value` is absent (:73-76), on an empty p0
        if (!d.find("value"))
        {
            throw std::runtime_error(who + ": angularOscillatingDisplacement without `value`: OpenFOAM's constructor "
                                     "then evaluates the rotation before it has read p0 (:73-85); give `value`.");
        }
        // p0: the entry, else the patch's points as the mesh stands at construction (:78-85)
        if (d.find("p0"))
        {
            p0_ = readP0(d, who, localPoints.size());
        }
        else
        {
            p0_ = localPoints;
        }
    }

    std::string type() const override
    {
        return "angularOscillatingDisplacement";
    }

    std::vector<vector> updateCoeffs(
        scalar time,
        const std::vector<vector>& localPoints) const override
    {
        (void)localPoints;
        const scalar angle = angle0_ + amplitude_*std::sin(omega_*time);
        const vector axisHat = axis_/mag(axis_);
        const scalar c = std::cos(angle);
        const scalar s = std::sin(angle);
        std::vector<vector> out(p0_.size());
        for (std::size_t i = 0; i < p0_.size(); ++i)
        {
            // p0Rel*(cos(angle) - 1) + (axisHat ^ p0Rel*sin(angle)) + (axisHat & p0Rel)*(1 - cos(angle))*axisHat,
            // summed left to right as the field expression is
            const vector p0Rel = p0_[i] - origin_;
            const vector a = p0Rel*(c - 1);
            const vector b = cross(axisHat, p0Rel*s);
            const vector e = (dot(axisHat, p0Rel)*(1 - c))*axisHat;
            out[i] = (a + b) + e;
        }
        return out;
    }

    std::vector<PointPatchEntry> entries() const override
    {
        const PointPatchEntry p0 = listPointPatchEntry("p0", p0_);
        return {displacementPointPatchDetail::vectorEntry("axis", axis_),
                displacementPointPatchDetail::vectorEntry("origin", origin_),
                displacementPointPatchDetail::scalarEntry("angle0", angle0_),
                displacementPointPatchDetail::scalarEntry("amplitude", amplitude_),
                displacementPointPatchDetail::scalarEntry("omega", omega_),
                p0};
    }

private:
    // vectorField("p0", dict, size): `uniform (x y z)` or `nonuniform List<vector> N ((x y z) ...)`
    static std::vector<vector> readP0(
        const FoamDict& d,
        const std::string& who,
        std::size_t n)
    {
        return displacementPointPatchDetail::requiredVectorField(d, "p0", who, n);
    }

    vector axis_;
    vector origin_;
    scalar angle0_;
    scalar amplitude_;
    scalar omega_;
    std::vector<vector> p0_;
};

// amplitude*cos(omega*t - waveNumber & x) at each point as it stands
class WaveDisplacementPointPatch : public DisplacementPointPatchCondition
{
public:
    WaveDisplacementPointPatch(
        const FoamDict& d,
        const std::string& who)
    :
        amplitude_(displacementPointPatchDetail::requiredVector(d, "amplitude", who)),
        omega_(displacementPointPatchDetail::requiredScalar(d, "omega", who)),
        waveNumber_(d.find("waveNumber")
                    ? displacementPointPatchDetail::requiredVector(d, "waveNumber", who)
                    : vector{0, 0, 0})
    {}

    std::string type() const override
    {
        return "waveDisplacement";
    }

    std::vector<vector> updateCoeffs(
        scalar time,
        const std::vector<vector>& localPoints) const override
    {
        std::vector<vector> out(localPoints.size());
        for (std::size_t i = 0; i < localPoints.size(); ++i)
        {
            const scalar points = dot(waveNumber_, localPoints[i]);
            out[i] = amplitude_*std::cos(omega_*time - points);
        }
        return out;
    }

    std::vector<PointPatchEntry> entries() const override
    {
        return {displacementPointPatchDetail::vectorEntry("amplitude", amplitude_),
                displacementPointPatchDetail::scalarEntry("omega", omega_),
                displacementPointPatchDetail::vectorEntry("waveNumber", waveNumber_)};
    }

private:
    vector amplitude_;
    scalar omega_;
    vector waveNumber_;
};

// the table's value at the time, on every point
class TimeVaryingUniformFixedValuePointPatch : public DisplacementPointPatchCondition
{
public:
    TimeVaryingUniformFixedValuePointPatch(
        const FoamDict& d,
        const std::string& who,
        const std::string& caseDir)
    :
        table_(d, caseDir, who)
    {}

    std::string type() const override
    {
        return "timeVaryingUniformFixedValue";
    }

    std::vector<vector> updateCoeffs(
        scalar time,
        const std::vector<vector>& localPoints) const override
    {
        return std::vector<vector>(localPoints.size(), table_(time));
    }

    // fixedValuePointPatchField::write (type, value), then interpolationTable::write (file, outOfBounds, readerType
    // where it is not openFoam)
    std::vector<PointPatchEntry> entries() const override
    {
        return {textPointPatchEntry("file", PointPatchEntry::Kind::quotedText, table_.fileName()),
                textPointPatchEntry("outOfBounds",
                                    PointPatchEntry::Kind::raw,
                                    repeatableBoundingName(table_.bounding()))};
    }

    bool valueFirst() const override
    {
        return true;
    }

private:
    InterpolationTable<vector> table_;
};

// zero, whatever `value` says
class ZeroFixedValuePointPatch : public DisplacementPointPatchCondition
{
public:
    // zeroFixedValuePointPatchField.C:45-55 (snappyHexMesh): the dictionary constructor reads nothing and sets zero,
    // whatever `value` says. BRAE_CONTROL_ZERO_FIXED_VALUE_READS_VALUE=1 takes a `uniform` value instead, as a
    // fixedValue would: the row interFoam/zeroFixedValue stages a non-zero value, so it goes red
    ZeroFixedValuePointPatch(
        const FoamDict& d,
        const std::string& who)
    {
        static const bool readsValue = std::getenv("BRAE_CONTROL_ZERO_FIXED_VALUE_READS_VALUE") != nullptr;
        if (readsValue)
        {
            const std::vector<std::string>* t = d.find("value");
            const std::vector<scalar> c = d.scalarListOr("value", {});
            if (t && !t->empty() && t->front() == "uniform" && c.size() == 3)
            {
                value_ = vector{c[0], c[1], c[2]};
            }
            else
            {
                throw std::runtime_error(who + ": the control BRAE_CONTROL_ZERO_FIXED_VALUE_READS_VALUE needs a "
                                         "`value uniform (x y z)` entry.");
            }
        }
    }

    std::string type() const override
    {
        return "zeroFixedValue";
    }

    std::vector<vector> updateCoeffs(
        scalar time,
        const std::vector<vector>& localPoints) const override
    {
        (void)time;
        return std::vector<vector>(localPoints.size(), value_);
    }

    std::vector<PointPatchEntry> entries() const override
    {
        return {};
    }

    bool valueFirst() const override
    {
        return true;
    }

private:
    vector value_ = vector{0, 0, 0};
};

// the solid-body function's transformation of the patch's points as built, less those points
class SolidBodyMotionDisplacementPointPatch : public DisplacementPointPatchCondition
{
public:
    SolidBodyMotionDisplacementPointPatch(
        const FoamDict& d,
        const std::vector<vector>& points0,
        const std::string& caseDir)
    :
        function_(SolidBodyMotionFunction::New(d, caseDir)),
        localPoints0_(points0)
    {
        const std::string t = function_->type();
        const FoamDict* coeffs = d.subDict(t + "Coeffs");
        coeffsText_ = coeffs ? displacementPointPatchDetail::dictText(*coeffs, 12) : std::string();
        coeffsInline_ = (coeffs == nullptr);
    }

    std::string type() const override
    {
        return "solidBodyMotionDisplacement";
    }

    std::vector<vector> updateCoeffs(
        scalar time,
        const std::vector<vector>& localPoints) const override
    {
        (void)localPoints;
        std::vector<vector> out = transformPoints(function_->transformation(time), localPoints0_);
        for (std::size_t i = 0; i < out.size(); ++i)
        {
            out[i] = out[i] - localPoints0_[i];
        }
        return out;
    }

    // fixedValuePointPatchField::write (type, value), `solidBodyMotionFunction <type>;`, then `<type>Coeffs` and the
    // function's writeData: its coefficients dictionary (solidBodyMotionFunction.C writeData)
    std::vector<PointPatchEntry> entries() const override
    {
        return {textPointPatchEntry("solidBodyMotionFunction", PointPatchEntry::Kind::raw, function_->type()),
                textPointPatchEntry(function_->type() + "Coeffs", PointPatchEntry::Kind::block, coeffsText_)};
    }

    bool valueFirst() const override
    {
        return true;
    }

    // the coefficients given inline, not in a <type>Coeffs block: writeData then writes the whole patch dictionary
    // (optionalSubDict returns it), which is not echoed
    bool coeffsInline() const
    {
        return coeffsInline_;
    }

private:
    std::unique_ptr<SolidBodyMotionFunction> function_;
    std::vector<vector> localPoints0_;
    std::string coeffsText_;
    bool coeffsInline_ = false;
};

inline std::unique_ptr<DisplacementPointPatchCondition> DisplacementPointPatchCondition::New(
    const std::string& type,
    const FoamDict& dict,
    const std::string& who,
    const std::vector<vector>& points0,
    const std::vector<vector>& localPoints,
    const std::string& caseDir)
{
    const std::string w = who + " (" + type + ")";
    if (type == "oscillatingDisplacement")
    {
        return std::make_unique<OscillatingDisplacementPointPatch>(dict, w);
    }
    if (type == "angularOscillatingDisplacement")
    {
        return std::make_unique<AngularOscillatingDisplacementPointPatch>(dict, w, localPoints);
    }
    if (type == "waveDisplacement")
    {
        return std::make_unique<WaveDisplacementPointPatch>(dict, w);
    }
    if (type == "timeVaryingUniformFixedValue")
    {
        return std::make_unique<TimeVaryingUniformFixedValuePointPatch>(dict, w, caseDir);
    }
    if (type == "zeroFixedValue")
    {
        return std::make_unique<ZeroFixedValuePointPatch>(dict, w);
    }
    if (type == "solidBodyMotionDisplacement")
    {
        return std::make_unique<SolidBodyMotionDisplacementPointPatch>(dict, points0, caseDir);
    }
    return nullptr;
}

} // namespace brae
