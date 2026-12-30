#pragma once
// uniformInterpolatedDisplacementPointPatchVectorField (OpenFOAM v2412,
// src/fvMotionSolver/pointPatchFields/derived/uniformInterpolatedDisplacement/
// uniformInterpolatedDisplacementPointPatchVectorField.C): the point field `field`, read from every time directory that
// holds it, weighted in time by interpolationWeights `interpolationScheme` at the run's time, and taken at the patch's
// points. Apart from displacement_point_patch_fields_cpp.cuh because it needs the whole point mesh (every point, and
// the point patches the read fields' boundary conditions are evaluated on), which the others do not.
#include "displacement_point_patch_fields_cpp.cuh"
#include "foam_dict.cuh"
#include "patch_entry_lookup.cuh"   // findPatchDict: the entry the field read gives a patch
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace brae {

// one point patch of the mesh, by name and mesh points, in the boundary's order
struct PointPatchPoints
{
    std::string name;
    std::string polyType;
    std::vector<std::string> inGroups;
    std::vector<label> meshPoints;
};

class UniformInterpolatedDisplacementPointPatch : public DisplacementPointPatchCondition
{
public:
    // :56-71: fixedValuePointPatchField(p, iF, dict) reads `value` with MUST_READ (fixedValuePointPatchField.H:83-89),
    // then `field` and `interpolationScheme` by mandatory lookups
    UniformInterpolatedDisplacementPointPatch(
        const FoamDict& d,
        const std::string& who,
        const std::string& caseDir,
        std::vector<label> meshPoints,
        std::size_t nPoints,
        std::vector<PointPatchPoints> patches)
    :
        who_(who),
        caseDir_(caseDir),
        meshPoints_(std::move(meshPoints)),
        nPoints_(nPoints),
        patches_(std::move(patches))
    {
        if (!d.found("value"))
        {
            throw std::runtime_error(who_ + ": Required entry 'value' : missing (fixedValuePointPatchField reads it "
                                     "with MUST_READ).");
        }
        fieldName_ = d.wordOr("field", "");
        if (fieldName_.empty())
        {
            throw std::runtime_error(who_ + ": no `field`. OpenFOAM reads it with a mandatory lookup (:67).");
        }
        scheme_ = d.wordOr("interpolationScheme", "");
        if (scheme_.empty())
        {
            throw std::runtime_error(who_ + ": no `interpolationScheme`. OpenFOAM reads it with a mandatory lookup "
                                     "(:68).");
        }
        // interpolationWeights::New: linear and spline are OpenFOAM's; spline's weights take four samples and a
        // different curve
        if (scheme_ != "linear")
        {
            throw std::runtime_error(who_ + ": interpolationScheme `" + scheme_ + "`. Ported: linear "
                                     "(linearInterpolationWeights); another scheme weights the times differently.");
        }
    }

    std::string type() const override
    {
        return "uniformInterpolatedDisplacement";
    }

    // :111-256 at the run's time (timeOutputValue: brae runs no userTime)
    std::vector<vector> updateCoeffs(
        scalar time,
        const std::vector<vector>& /*localPoints*/) const override
    {
        if (!listed_)
        {
            listTimes();
            listed_ = true;
        }
        std::vector<label> indices;
        std::vector<scalar> weights;
        valueWeights(time, indices, weights);
        // uniformInterpolate (uniformInterpolate.C): weights[0]*field0, then += weights[i]*field_i
        std::vector<vector> result(nPoints_);
        const std::vector<vector>& f0 = field(static_cast<std::size_t>(indices[0]));
        for (std::size_t p = 0; p < nPoints_; ++p)
        {
            result[p] = weights[0]*f0[p];
        }
        for (std::size_t i = 1; i < indices.size(); ++i)
        {
            const std::vector<vector>& fi = field(static_cast<std::size_t>(indices[i]));
            for (std::size_t p = 0; p < nPoints_; ++p)
            {
                result[p] = result[p] + weights[i]*fi[p];
            }
        }
        // :248-251: patchInternalField(result)
        std::vector<vector> out(meshPoints_.size());
        for (std::size_t i = 0; i < meshPoints_.size(); ++i)
        {
            out[i] = result[static_cast<std::size_t>(meshPoints_[i])];
        }
        return out;
    }

    // :258-264: pointPatchField::write (type), field, interpolationScheme, then the value
    std::vector<PointPatchEntry> entries() const override
    {
        return {textPointPatchEntry("field", PointPatchEntry::Kind::raw, fieldName_),
                textPointPatchEntry("interpolationScheme", PointPatchEntry::Kind::raw, scheme_)};
    }

private:
    // :119-154: Time::findTimes on the case (fileOperation::sortTimes: `constant` first at time 0, then every
    // directory named by a number, ascending), keeping the times whose directory holds the field
    void listTimes() const
    {
        std::vector<std::pair<scalar, std::string>> numeric;
        bool haveConstant = false;
        for (const auto& e : std::filesystem::directory_iterator(caseDir_))
        {
            if (!e.is_directory())
            {
                continue;
            }
            const std::string name = e.path().filename().string();
            if (name == "constant")
            {
                haveConstant = true;
                continue;
            }
            char* end = nullptr;
            const double v = std::strtod(name.c_str(), &end);
            if (!name.empty() && end != name.c_str() && *end == '\0')
            {
                numeric.emplace_back(static_cast<scalar>(v), name);
            }
        }
        std::stable_sort(numeric.begin(),
                         numeric.end(),
                         [](const std::pair<scalar, std::string>& a, const std::pair<scalar, std::string>& b)
                         {
                             return a.first < b.first;
                         });
        std::vector<std::pair<scalar, std::string>> all;
        if (haveConstant)
        {
            all.emplace_back(scalar(0), "constant");
        }
        all.insert(all.end(), numeric.begin(), numeric.end());
        for (const auto& t : all)
        {
            const std::string path = caseDir_ + "/" + t.second + "/" + fieldName_;
            if (std::filesystem::exists(path) || std::filesystem::exists(path + ".gz"))
            {
                timeVals_.push_back(t.first);
                timeNames_.push_back(t.second);
            }
        }
        // :146-151
        if (timeNames_.empty())
        {
            throw std::runtime_error(who_ + ": Did not find any times with " + fieldName_ + ".");
        }
        fields_.resize(timeNames_.size());
        loaded_.assign(timeNames_.size(), false);
    }

    // linearInterpolationWeights::valueWeights (linearInterpolationWeights.C), its index kept between calls
    void valueWeights(
        scalar t,
        std::vector<label>& indices,
        std::vector<scalar>& weights) const
    {
        const label n = static_cast<label>(timeVals_.size());
        const bool stillValid = index_ >= 0
            && index_ < n
            && timeVals_[static_cast<std::size_t>(index_)] <= t
            && (index_ == n - 1 || t <= timeVals_[static_cast<std::size_t>(index_ + 1)]);
        if (!stillValid)
        {
            index_ = findLower(t);
        }
        if (index_ == -1)
        {
            indices.assign(1, 0);
            weights.assign(1, scalar(1));
        }
        else if (index_ == n - 1)
        {
            indices.assign(1, n - 1);
            weights.assign(1, scalar(1));
        }
        else
        {
            indices = {index_, index_ + 1};
            const scalar t0 = timeVals_[static_cast<std::size_t>(index_)];
            const scalar t1 = timeVals_[static_cast<std::size_t>(index_ + 1)];
            const scalar deltaT = t1 - t0;
            const scalar w0 = (t1 - t)/deltaT;
            weights = {w0, scalar(1.0) - w0};
        }
    }

    // ListOps findLower: the last sample strictly below t, -1 if none (its binary search, the same answer on a sorted
    // list)
    label findLower(scalar t) const
    {
        label found = -1;
        for (std::size_t i = 0; i < timeVals_.size(); ++i)
        {
            if (timeVals_[i] < t)
            {
                found = static_cast<label>(i);
            }
        }
        return found;
    }

    // :188-218: ReadFields<pointVectorField>, then correctBoundaryConditions on a newly loaded field
    const std::vector<vector>& field(std::size_t k) const
    {
        if (loaded_[k])
        {
            return fields_[k];
        }
        const std::string path = caseDir_ + "/" + timeNames_[k] + "/" + fieldName_;
        const std::string at = who_ + ": " + path;
        if (!std::filesystem::exists(path))
        {
            throw std::runtime_error(at + " is compressed (.gz), which this condition's reader does not open.");
        }
        // the header's class (readDict leaves the FoamFile block out)
        std::string cls;
        {
            std::ifstream in(path);
            std::string head(4096, '\0');
            in.read(&head[0], static_cast<std::streamsize>(head.size()));
            head.resize(static_cast<std::size_t>(in.gcount()));
            const std::size_t c = head.find("class");
            if (c != std::string::npos)
            {
                std::istringstream ls(head.substr(c + 5));
                ls >> cls;
                while (!cls.empty() && cls.back() == ';')
                {
                    cls.pop_back();
                }
            }
        }
        const FoamDict d = readDict(path);
        if (cls != "pointVectorField")
        {
            throw std::runtime_error(at + " is `" + cls + "`; ReadFields<pointVectorField> reads a pointVectorField.");
        }
        std::vector<vector> f = displacementPointPatchDetail::requiredVectorField(d, "internalField", at, nPoints_);
        const FoamDict* bf = d.subDict("boundaryField");
        if (!bf)
        {
            throw std::runtime_error(at + " has no boundaryField.");
        }
        // GeometricBoundaryField::evaluate, patch by patch in the boundary's order: a value patch writes its value
        // into the points it holds (valuePointPatchField::evaluate, setInInternalField); zeroGradient, calculated and
        // empty leave them
        for (const PointPatchPoints& pp : patches_)
        {
            // the entry OpenFOAM's passes give the patch (findPatchDict), patterns included
            struct Named
            {
                std::string name;
                std::string type;
                std::vector<std::string> inGroups;
            };
            const FoamDict* e = findPatchDict(*bf, Named{pp.name, pp.polyType, pp.inGroups});
            if (!e)
            {
                if (pp.polyType == "empty")
                {
                    continue;
                }
                throw std::runtime_error(at + " has no boundaryField entry for patch `" + pp.name + "`.");
            }
            const std::string t = e->wordOr("type", "");
            if (t == "zeroGradient" || t == "calculated" || t == "empty")
            {
                continue;
            }
            if (t == "fixedValue")
            {
                const std::vector<vector> v =
                    displacementPointPatchDetail::requiredVectorField(*e, "value", at + " patch " + pp.name,
                                                                      pp.meshPoints.size());
                for (std::size_t i = 0; i < pp.meshPoints.size(); ++i)
                {
                    f[static_cast<std::size_t>(pp.meshPoints[i])] = v[i];
                }
                continue;
            }
            throw std::runtime_error(at + " patch `" + pp.name + "` is `" + t + "`. The loaded field's boundary "
                                     "conditions are evaluated before it is interpolated; ported: fixedValue, "
                                     "zeroGradient, calculated, empty.");
        }
        fields_[k] = std::move(f);
        loaded_[k] = true;
        return fields_[k];
    }

    std::string who_;
    std::string caseDir_;
    std::vector<label> meshPoints_;
    std::size_t nPoints_ = 0;
    std::vector<PointPatchPoints> patches_;
    std::string fieldName_;
    std::string scheme_;
    // what OpenFOAM's condition caches across updateCoeffs (interpolatorPtr_, timeNames_, timeVals_, the fieldsCache
    // registry): mutable, as updateCoeffs is const here
    mutable bool listed_ = false;
    mutable std::vector<scalar> timeVals_;
    mutable std::vector<std::string> timeNames_;
    mutable std::vector<std::vector<vector>> fields_;
    mutable std::vector<bool> loaded_;
    // linearInterpolationWeights::index_, -1 at construction
    mutable label index_ = -1;
};

} // namespace brae
