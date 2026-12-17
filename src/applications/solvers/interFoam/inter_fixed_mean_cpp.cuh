#pragma once
// fixedMean and fixedMeanOutletInlet on interFoam's phase fraction (fixedMeanFvPatchField.C:98-127,
// fixedMeanOutletInletFvPatchField.C:107-136): the cells' values next to the patch held to an area-weighted mean
// (fixedMeanValues) at every updateCoeffs, into the value (fixedMean, operator==) or into outletInlet's refValue.
//
// THE `updated` FLAG IS THE CONDITION, as interfaceCompression's (interface_compression_cpp.cuh): fvPatchField::evaluate
// runs updateCoeffs only when the patch is not already updated, and then clears the flag (fvPatchField.C:336-345). The
// MULESCorr pre-solve's fvMatrix constructor runs updateCoeffs (fvMatrix.C:396, alphaEqn.H:103-115), so the solve's own
// correctBoundaryConditions keeps the values taken from the cells BEFORE the solve; each MULES::correct's evaluate then
// takes the corrected cells. Without MULESCorr every evaluate takes the cells it is handed.
//
// The factory builds FixedMeanPatchField (and, under the GenericUpdateScope buildInterFields opens for alpha,
// FixedMeanOutletInletPatchField); the classes below replace them on alpha once its construction-time evaluate is made,
// so that evaluate keeps the file's value as OpenFOAM's dictionary constructors do (fixedMeanFvPatchField.C:46-56, no
// evaluate; fixedMeanOutletInletFvPatchField.C:47-65, refValue = value). The device loop's alpha hooks make the
// evaluates (inter_driver_device.cu) and its divergence hook the pre-solve's updateCoeffs; the host loop refuses the two
// on alpha at its start.

#include "fv_patch_field.cuh"
#include "geometric_field.cuh"

#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace brae
{
namespace cpu
{
namespace interFoam
{

namespace fixedMeanDetail
{
// fixedMeanValues over the patch's cells as they stand (fixedMeanFvPatchField.C:106-124). CONTROL
// BRAE_CONTROL_FIXED_MEAN_ALPHA_FROZEN=1: the value the last update left (the file's), the update never made
inline std::vector<scalar> heldToMean(
    const FvPatch& q,
    scalar meanValue,
    const std::vector<scalar>& internal,
    const std::vector<scalar>& current)
{
    static const bool frozen = std::getenv("BRAE_CONTROL_FIXED_MEAN_ALPHA_FROZEN") != nullptr;
    if (frozen)
    {
        return current;
    }
    if (q.size > 0 && internal.empty())
    {
        throw std::runtime_error("brae interFoam: fixedMean on alpha patch `" + q.name + "` was updated without the "
                                 "cells its value is taken from.");
    }
    std::vector<scalar> pif(static_cast<std::size_t>(q.size));
    for (label i = 0; i < q.size; ++i)
    {
        pif[static_cast<std::size_t>(i)] = internal[static_cast<std::size_t>(q.faceCells[i])];
    }
    std::vector<scalar> out(static_cast<std::size_t>(q.size));
    if (q.size > 0)
    {
        fixedMeanValues(meanValue, q.magSf.data(), pif.data(), q.size, out.data());
    }
    return out;
}
}

class InterFixedMeanPatchField : public FixedMeanPatchField<scalar>
{
public:
    explicit InterFixedMeanPatchField(const FixedMeanPatchField<scalar>& built)
        : FixedMeanPatchField<scalar>(built.patch(), false, scalar(0), built.value(), built.meanValue(),
                                      built.meanUnheld())
    {
    }

    // fixedMeanFvPatchField::updateCoeffs (.C:98-127): the values held to the mean, operator==, then the flag set; a
    // second call before an evaluate does nothing (`if (this->updated()) return;`)
    void updateCoeffs(const std::vector<scalar>& internal)
    {
        if (updated_)
        {
            return;
        }
        store(internal);
        updated_ = true;
    }

    // fvPatchField::evaluate (fvPatchField.C:336-345): updateCoeffs when not updated, then fixedValue's (the stored
    // value), and the flag cleared
    void evaluate(const std::vector<scalar>& internal) override
    {
        if (storing_)
        {
            FixedMeanPatchField<scalar>::evaluate(internal);
            return;
        }
        if (!updated_)
        {
            store(internal);
        }
        FixedMeanPatchField<scalar>::evaluate(internal);
        updated_ = false;
    }

    bool evaluateRepeats() const override { return false; }

private:
    void store(const std::vector<scalar>& internal)
    {
        std::vector<scalar> v = fixedMeanDetail::heldToMean(this->patch_, this->meanValue(), internal, this->value());
        storing_ = true;
        this->setStoredValues(std::move(v));
        storing_ = false;
    }

    bool updated_ = false;
    bool storing_ = false;
};

class InterFixedMeanOutletInletPatchField : public FixedMeanOutletInletPatchField<scalar>
{
public:
    // refValue and value both the file's `value` (the (p, iF) outletInlet constructor's refValue = *this,
    // fixedMeanOutletInletFvPatchField.C:59-64), valueFraction 0 until the flux is pushed
    explicit InterFixedMeanOutletInletPatchField(const FixedMeanOutletInletPatchField<scalar>& built)
        : FixedMeanOutletInletPatchField<scalar>(built.patch(), false, scalar(0), built.refValues(), built.meanValue(),
                                                 built.meanUnheld())
    {
    }

    // fixedMeanOutletInletFvPatchField::updateCoeffs (.C:107-136): refValue held to the mean, then outletInlet's switch
    // (which brae's patch takes from the pushed flux, updateFromFlux) and the flag set
    void updateCoeffs(const std::vector<scalar>& internal)
    {
        if (updated_)
        {
            return;
        }
        store(internal);
        updated_ = true;
    }

    void evaluate(const std::vector<scalar>& internal) override
    {
        if (!updated_)
        {
            store(internal);
        }
        FixedMeanOutletInletPatchField<scalar>::evaluate(internal);
        updated_ = false;
    }

    bool evaluateRepeats() const override { return false; }

private:
    void store(const std::vector<scalar>& internal)
    {
        this->setRefValues(fixedMeanDetail::heldToMean(this->patch_, this->meanValue(), internal, this->refValues()));
    }

    bool updated_ = false;
};

// Replaces alpha1's fixedMean and fixedMeanOutletInlet patches with the classes above, after its construction-time
// evaluate. A meanValue brae does not hold as a constant (meanUnheld: a Function1 of time) is refused by name.
template <typename Field>
void installFixedMeanAlpha(
    Field& alpha1,
    const std::vector<FvPatch>& patches,
    const std::string& alphaName)
{
    for (std::size_t pi = 0; pi < alpha1.boundary.size() && pi < patches.size(); ++pi)
    {
        fvPatchField<scalar>* b = alpha1.boundary[pi].get();
        if (dynamic_cast<InterFixedMeanPatchField*>(b) || dynamic_cast<InterFixedMeanOutletInletPatchField*>(b))
        {
            continue;
        }
        const std::string who = "brae interFoam: " + alphaName + " patch `" + patches[pi].name + "` ";
        if (const auto* fm = dynamic_cast<const FixedMeanPatchField<scalar>*>(b))
        {
            if (!fm->meanUnheld().empty())
            {
                throw std::runtime_error(who + "is fixedMean with a meanValue that is not a constant ("
                                         + fm->meanUnheld() + "); interFoam holds a constant mean only.");
            }
            alpha1.boundary[pi] = std::make_unique<InterFixedMeanPatchField>(*fm);
            continue;
        }
        if (const auto* fmo = dynamic_cast<const FixedMeanOutletInletPatchField<scalar>*>(b))
        {
            if (!fmo->meanUnheld().empty())
            {
                throw std::runtime_error(who + "is fixedMeanOutletInlet with a meanValue that is not a constant ("
                                         + fmo->meanUnheld() + "); interFoam holds a constant mean only.");
            }
            auto r = std::make_unique<InterFixedMeanOutletInletPatchField>(*fmo);
            alpha1.boundary[pi] = std::move(r);
        }
    }
}

// The fvMatrix constructor's updateCoeffs on alpha1's fixedMean and fixedMeanOutletInlet patches (fvMatrix.C:396), at
// the MULESCorr pre-solve's assembly
template <typename Field>
void updateFixedMeanAlpha(Field& alpha1)
{
    for (auto& b : alpha1.boundary)
    {
        if (auto* fm = dynamic_cast<InterFixedMeanPatchField*>(b.get()))
        {
            fm->updateCoeffs(alpha1.internal);
        }
        else if (auto* fmo = dynamic_cast<InterFixedMeanOutletInletPatchField*>(b.get()))
        {
            fmo->updateCoeffs(alpha1.internal);
        }
    }
}

template <typename Field>
bool hasFixedMeanAlpha(const Field& alpha1)
{
    for (const auto& b : alpha1.boundary)
    {
        if (dynamic_cast<const InterFixedMeanPatchField*>(b.get())
            || dynamic_cast<const InterFixedMeanOutletInletPatchField*>(b.get()))
        {
            return true;
        }
    }
    return false;
}

} // namespace interFoam
} // namespace cpu
} // namespace brae
