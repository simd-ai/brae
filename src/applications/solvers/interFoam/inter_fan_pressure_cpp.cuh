#pragma once

// fanPressure on p_rgh (OpenFOAM src/finiteVolume/fields/fvPatchFields/derived/fanPressure/
// fanPressureFvPatchScalarField.C). A totalPressure whose p0 is shifted at every updateCoeffs by the fan's pressure
// rise at the patch's current volumetric flow rate (.C:149-216):
//     dir         = 2*direction - 1                  (ffdIn = 0, ffdOut = 1: `out` is +1)
//     volFlowRate = dir*gSum(phi_p)                  (phi volumetric)
//     pdFan       = fanCurve(max(volFlowRate, 0))
//     totalPressure::updateCoeffs(p0 - dir*pdFan, U_p)
// interFoam claims it here: the shared factory builds the totalPressure face treatment for the type, and
// refuseFrozenPerStepBC stops every driver that does not shift p0 per update. This one does, at every update of
// p_rgh's totalPressure patches (updatePressurePatchesFromVelocity, which both of interFoam's loops run at the
// fvMatrix constructor's updateCoeffs).
//
// Carried: the dimensional form and nonDimensional (.C:184-212, rpm and dm at the step's time, FanNonDimensional; unit
// VTP), a `table` curve given inline or as `values` (Table.C:44-86) with OpenFOAM's defaults outOfBounds clamp and
// interpolationScheme linear (TableBase.C:72-86), a volumetric `phi`. Refused by name: a curve file, any other Function1,
// other bounding or interpolation, a mass flux.

#include "fv_patch_field.cuh"
#include "geometric_field.cuh"
#include "foam_dict.cuh"
#include "patch_entry_lookup.cuh"

#include <cstddef>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace brae {
namespace cpu {
namespace interFoam {

class FanPressurePatchField : public TotalPressurePatchField<scalar>
{
public:
    FanPressurePatchField(
        const FvPatch& p,
        bool valueUniform,
        scalar valueUval,
        std::vector<scalar> valueVals,
        std::vector<scalar> p0,
        std::vector<std::pair<scalar, scalar>> curve,
        std::string direction,
        bool nonDimensional,
        FanNonDimensional nd)
        : TotalPressurePatchField<scalar>(
              p,
              valueUniform,
              valueUval,
              std::move(valueVals),
              false,
              scalar(0),
              p0),
          p0File_(std::move(p0)),
          curve_(std::move(curve)),
          direction_(std::move(direction)),
          nonDimensional_(nonDimensional),
          nd_(std::move(nd))
    {
    }

    // the step's time, which nonDimensional reads rpm and dm at (db().time().timeOutputValue(), .C:189-190); set with
    // setPressureFamilyClock by both of interFoam's loops (setFanPressureTime)
    void setFanTime(scalar t)
    {
        time_ = t;
        timeSet_ = true;
    }

    void updateFromFlux(const std::vector<scalar>& phip) override
    {
        TotalPressurePatchField<scalar>::updateFromFlux(phip);
        phi_ = phip;
    }

    // fanPressureFvPatchScalarField::updateCoeffs (.C:149-216), the dimensional form, then totalPressure's with the
    // shifted p0 -- which is the base's update once its p0 holds p0 - dir*pdFan
    void updateFromPatchVelocity(
        const std::vector<vector>& Ub,
        const std::vector<vector>& Ucell,
        const std::vector<scalar>& rhob) override
    {
        const scalar dir = (direction_ == "out") ? scalar(1) : scalar(-1);
        scalar flux = 0;
        for (const scalar f : phi_)
        {
            flux += f;
        }
        scalar volFlowRate = dir*flux;
        // nonDimensional (.C:184-212): the rate scaled before the curve, the rise after it (FanNonDimensional)
        scalar rpm = 0;
        scalar meanDiam = 0;
        const bool scaled = nonDimensional_ && !FanNonDimensional::unscaled();
        if (scaled)
        {
            if (!timeSet_)
            {
                throw std::runtime_error("brae interFoam: fanPressure on patch `" + this->patch_.name + "` is "
                                         "nonDimensional and was updated before the step's time was given to it.");
            }
            rpm = nd_.rpm.value(time_);
            meanDiam = nd_.dm.value(time_);
            volFlowRate = 120.0*volFlowRate/FanNonDimensional::stabilised(rpm, meanDiam);
        }
        scalar pdFan = curveValue(volFlowRate > scalar(0) ? volFlowRate : scalar(0));
        if (scaled)
        {
            pdFan = FanNonDimensional::rise(pdFan, rpm, meanDiam);
        }
        // CONTROL BRAE_CONTROL_FAN_PRESSURE_UNSHIFTED=1: p0 never shifted, totalPressure at the file's p0, as the
        // other drivers' control of that name (unit VTP)
        static const bool unshifted = std::getenv("BRAE_CONTROL_FAN_PRESSURE_UNSHIFTED") != nullptr;
        std::vector<scalar> p0(p0File_.size());
        for (std::size_t i = 0; i < p0.size(); ++i)
        {
            p0[i] = unshifted ? p0File_[i] : p0File_[i] - dir*pdFan;
        }
        this->setMappedP0(p0);
        TotalPressurePatchField<scalar>::updateFromPatchVelocity(Ub, Ucell, rhob);
    }

    // the file's p0, which write() writes (totalPressureFvPatchScalarField.C:244); refValues() is the shifted one
    const std::vector<scalar>& p0File() const { return p0File_; }
    const std::vector<std::pair<scalar, scalar>>& curve() const { return curve_; }
    const std::string& direction() const { return direction_; }
    bool nonDimensional() const { return nonDimensional_; }

    // p0File_ and the curve are not mapped through a mesh change: refused by name there
    bool autoMapComplete() const override { return false; }

private:
    // TableBase<scalar>::value (TableBase.C:270-294) under clamp: the end values outside the table, else the two
    // bracketing points (findLower) weighted w0 = (x1 - x)/(x1 - x0), w1 = 1 - w0
    // (linearInterpolationWeights.C:136-148), summed w0*y0 then + w1*y1
    scalar curveValue(scalar x) const
    {
        if (x <= curve_.front().first)
        {
            return curve_.front().second;
        }
        if (x >= curve_.back().first)
        {
            return curve_.back().second;
        }
        for (std::size_t i = 1; i < curve_.size(); ++i)
        {
            if (x <= curve_[i].first)
            {
                const scalar w0 = (curve_[i].first - x)/(curve_[i].first - curve_[i - 1].first);
                const scalar w1 = scalar(1) - w0;
                // TableBase.C:287-291's `t += w1*v1` is one fused multiply-add in the aarch64 GCC build of OpenFOAM
                // v2412 (TableBase<double>::value's fmadd, Function1Ops<scalar>::addProduct in function1.cuh)
                return std::fma(w1, curve_[i].second, w0*curve_[i - 1].second);
            }
        }
        return curve_.back().second;
    }

    std::vector<scalar> p0File_;
    std::vector<std::pair<scalar, scalar>> curve_;
    std::string direction_;
    bool nonDimensional_ = false;
    FanNonDimensional nd_;
    scalar time_ = 0;
    bool timeSet_ = false;
    std::vector<scalar> phi_;
};

// the step's time to every fanPressure on p_rgh, beside setPressureFamilyClock
template <typename PatchList>
inline void setFanPressureTime(
    PatchList& boundary,
    scalar t)
{
    for (auto& b : boundary)
    {
        if (auto* f = dynamic_cast<FanPressurePatchField*>(b.get()))
        {
            f->setFanTime(t);
        }
    }
}

struct ClaimedFanPressure
{
    std::size_t pi = 0;
    PatchFieldData<scalar> data;
};

// p_rgh's fanPressure patches, checked against what FanPressurePatchField carries and claimed: the entry is handed
// to the factory as the totalPressure it builds for the type anyway, so the frozen-BC guard passes it, and
// installFanPressure replaces the built patch once the field exists.
inline std::vector<ClaimedFanPressure> claimFanPressure(
    FieldData<scalar>& prghData,
    const std::string& prghPath,
    const std::vector<FvPatch>& patches)
{
    std::vector<ClaimedFanPressure> claimed;
    bool any = false;
    for (const auto& b : prghData.boundary)
    {
        any = any || b.type == "fanPressure";
    }
    if (!any)
    {
        return claimed;
    }
    const FoamDict file = readDict(prghPath);
    const FoamDict* bf = file.subDict("boundaryField");
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        const PatchFieldData<scalar>* d = findPatchEntry(prghData.boundary, patches[pi]);
        if (!d || d->type != "fanPressure")
        {
            continue;
        }
        const std::string who = "brae interFoam: p_rgh patch `" + patches[pi].name + "` is fanPressure";
        const FoamDict* pd = bf ? bf->subDict(patches[pi].name) : nullptr;
        if (!pd)
        {
            throw std::runtime_error(who + " under a key brae cannot look up by the patch's name.");
        }
        // fanPressureFvPatchScalarField.C:96, fanFlowDirectionNames_.get: required, `in` or `out`
        if (d->fanDirection != "in" && d->fanDirection != "out")
        {
            throw std::runtime_error(who + " with direction `" + d->fanDirection + "`; OpenFOAM requires `in` or "
                                     "`out` (fanPressureFvPatchScalarField.C:96).");
        }
        // nonDimensional, a bool read through Switch (.C:92; the reader's ofSwitchToken): every spelling of false runs
        // the dimensional form, where `f` and `n` were refused here as not false. On, rpm and dm are required
        // (.C:109-113), Function1s of time the reader takes as constant, table or polynomial (geomF1)
        if (d->fanNonDimensional)
        {
            for (const char* k : {"rpm", "dm"})
            {
                const auto un = d->geomF1Unparsed.find(k);
                if (un != d->geomF1Unparsed.end())
                {
                    throw std::runtime_error(who + " and nonDimensional with `" + std::string(k) + " " + un->second
                                             + " ...`; brae reads a Function1 of time as `constant <v>`, a bare value, "
                                             "an inline table or a polynomial.");
                }
                if (d->geomF1.find(k) == d->geomF1.end())
                {
                    throw std::runtime_error(who + " and nonDimensional without `" + std::string(k) + "`, which "
                                             "OpenFOAM then requires (.C:109-113).");
                }
            }
        }
        if (pd->find("file") || !d->fanCurveFile.empty())
        {
            throw std::runtime_error(who + " with its curve in a file; brae's interFoam carries a `table` given "
                                     "inline or as `values`.");
        }
        if (d->fanCurveType != "table" || d->fanCurveValues.size() < 2)
        {
            throw std::runtime_error(who + " with fanCurve `" + d->fanCurveType + "` of "
                                     + std::to_string(d->fanCurveValues.size()) + " points; brae's interFoam "
                                     "carries a `table` of two or more.");
        }
        // the table's outOfBounds and interpolationScheme are read from the dictionary it is built on (TableBase.C:69-86):
        // for an inline `fanCurve table (...)`, fanCurveCoeffs when the patch has one, the inline list then unread, else the
        // patch dictionary itself (Function1New.C:123-132, Table.C:44-80). The reader keeps the keys of fanCurve's and
        // fanCurveCoeffs' dictionaries only, so an inline table's ran as clamp and linear whatever the patch gave
        std::string outOfBounds = d->fanCurveOutOfBounds;
        std::string scheme = d->fanCurveInterpolation;
        const std::vector<std::string>* inlineCurve = pd->subDict("fanCurve") ? nullptr : pd->find("fanCurve");
        if (inlineCurve && inlineCurve->size() > 1)
        {
            if (pd->subDict("fanCurveCoeffs"))
            {
                throw std::runtime_error(who + " with an inline table beside a `fanCurveCoeffs` dictionary, which "
                                         "OpenFOAM builds the table from, the inline list unread (Function1New.C:123-132, "
                                         "Table.C:44-80); brae's interFoam carries one or the other.");
            }
            outOfBounds = pd->wordOr("outOfBounds", "");
            scheme = pd->wordOr("interpolationScheme", "");
        }
        if ((!outOfBounds.empty() && outOfBounds != "clamp") || (!scheme.empty() && scheme != "linear"))
        {
            throw std::runtime_error(who + " with outOfBounds `" + outOfBounds + "` and interpolationScheme `" + scheme
                                     + "`; brae carries OpenFOAM's defaults, clamp and linear.");
        }
        for (std::size_t k = 1; k < d->fanCurveValues.size(); ++k)
        {
            if (!(d->fanCurveValues[k].first > d->fanCurveValues[k - 1].first))
            {
                throw std::runtime_error(who + " and its fan curve's flow rates do not increase; OpenFOAM's "
                                         "table stops on that (TableBase::check).");
            }
        }
        // the flux is volumetric only: a mass flux divides by the patch density (.C:164-168)
        if (pd->wordOr("phi", "phi") != "phi")
        {
            throw std::runtime_error(who + " on `phi " + pd->wordOr("phi", "phi") + "`; brae's interFoam carries "
                                     "the volumetric flux form.");
        }
        if (!d->hasP0)
        {
            throw std::runtime_error(who + " without `p0`, which OpenFOAM requires (totalPressure's constructor).");
        }
        // psi named: p_rgh is dimPressure, so OpenFOAM looks the field up (totalPressureFvPatchScalarField.C:165-199,
        // the lookup at :181) and stops, interFoam registering none ("failed lookup of thermo:psi", local OpenFOAM,
        // 2026-12-16). Refused here, naming fanPressure: the factory sees this patch as the totalPressure it is
        // rewritten to below, and its refusal named totalPressure (interfoam_refusals psi_fanPressure, job 6833931)
        if (d->psiName != "none")
        {
            throw std::runtime_error(who + " with psi '" + d->psiName + "', which OpenFOAM looks up on p_rgh "
                                     "(dimPressure; totalPressureFvPatchScalarField.C:165-199, :181) and interFoam does "
                                     "not register: OpenFOAM stops there.");
        }
        claimed.push_back(ClaimedFanPressure{pi, *d});
    }
    for (auto& b : prghData.boundary)
    {
        if (b.type == "fanPressure")
        {
            b.type = "totalPressure";
        }
    }
    return claimed;
}

// The built totalPressure patch replaced by the fan, from the same data the factory built it from: the value from
// `value` when the file carries one and p0 otherwise (totalPressureFvPatchScalarField.C:69-73), p0 as the
// totalPressure patch holds it
inline void installFanPressure(
    GeometricField<scalar>& p_rgh,
    const std::vector<ClaimedFanPressure>& claimed,
    const std::vector<FvPatch>& patches)
{
    for (const ClaimedFanPressure& c : claimed)
    {
        const std::vector<scalar> p0 = p_rgh.boundary[c.pi]->refValues();
        const PatchFieldData<scalar>& d = c.data;
        FanNonDimensional nd;
        if (d.fanNonDimensional)
        {
            nd.rpm = d.geomF1.at("rpm");
            nd.dm = d.geomF1.at("dm");
        }
        if (d.hasValue)
        {
            p_rgh.boundary[c.pi] = std::make_unique<FanPressurePatchField>(
                patches[c.pi],
                d.valueUniform,
                d.uniformValue,
                d.values,
                p0,
                d.fanCurveValues,
                d.fanDirection,
                d.fanNonDimensional,
                nd);
        }
        else
        {
            p_rgh.boundary[c.pi] = std::make_unique<FanPressurePatchField>(
                patches[c.pi],
                false,
                scalar(0),
                p0,
                p0,
                d.fanCurveValues,
                d.fanDirection,
                d.fanNonDimensional,
                nd);
        }
    }
}

} // namespace interFoam
} // namespace cpu
} // namespace brae
