#pragma once

// interfaceCompression on the phase fraction (OpenFOAM
// src/finiteVolume/fields/fvPatchFields/derived/interfaceCompression/interfaceCompressionFvPatchScalarField.C).
//
// A fixedValue whose value is pos0(alpha_c - 0.5) of its cells at every updateCoeffs (.C:96-106). It is
// claimed by interFoam alone (claimInterfaceCompression): the shared factory does not know the type, so every
// other solver keeps refusing it by name.
//
// THE `updated` FLAG IS THE CONDITION. fvPatchField::evaluate runs updateCoeffs only when the patch is not
// already updated, and then clears the flag (fvPatchField.C:336-345). fvMatrix's constructor runs updateCoeffs
// on alpha1's patches when the MULESCorr pre-solve matrix is built (alphaEqn.H:103-115), so the solve's own
// correctBoundaryConditions keeps the value taken from the cells BEFORE the solve; MULES::correct's evaluate
// (CMULESTemplates.C:75) then takes the corrected cells. A plain per-evaluate recompute would give the pre-solve
// pass the solved cells.

#include "fv_patch_field.cuh"

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace brae {
namespace cpu {
namespace interFoam {

class InterfaceCompressionPatchField : public FixedValuePatchField<scalar>
{
public:
    explicit InterfaceCompressionPatchField(const FvPatch& p)
        : FixedValuePatchField<scalar>(p, true, scalar(0), std::vector<scalar>())
    {
    }

    // interfaceCompressionFvPatchScalarField::updateCoeffs (.C:96-106): operator==(pos0(patchInternalField - 0.5)),
    // then the flag set. A second call before an evaluate does nothing (`if (updated()) return;`).
    void updateCoeffs(const std::vector<scalar>& internal)
    {
        if (updated_)
        {
            return;
        }
        store(internal);
        updated_ = true;
    }

    // fvPatchField::evaluate (fvPatchField.C:336-345): updateCoeffs when not updated, then fixedValue's evaluate
    // (the stored value) and the flag cleared
    void evaluate(const std::vector<scalar>& internal) override
    {
        if (storing_)
        {
            FixedValuePatchField<scalar>::evaluate(internal);
            return;
        }
        if (!updated_)
        {
            store(internal);
        }
        FixedValuePatchField<scalar>::evaluate(internal);
        updated_ = false;
    }

    // NOT a repeat: an evaluate after an updateCoeffs keeps the value from the cells updateCoeffs read, and the
    // next takes the cells as they then stand
    bool evaluateRepeats() const override { return false; }

private:
    void store(const std::vector<scalar>& internal)
    {
        // an evaluate handed no cells cannot take them (a caller that evaluates for the stored value alone)
        if (this->patch_.size > 0 && internal.empty())
        {
            throw std::runtime_error(
                "brae interFoam: interfaceCompression on patch `" + this->patch_.name + "` was evaluated without "
                "the cells its value is taken from.");
        }
        std::vector<scalar> v(static_cast<std::size_t>(this->patch_.size));
        for (label i = 0; i < this->patch_.size; ++i)
        {
            // pos0(s) = (s >= 0) ? 1 : 0 (Scalar.H)
            v[static_cast<std::size_t>(i)] =
                (internal[static_cast<std::size_t>(this->patch_.faceCells[i])] - scalar(0.5) >= scalar(0))
                    ? scalar(1)
                    : scalar(0);
        }
        storing_ = true;
        this->setStoredValues(std::move(v));
        storing_ = false;
    }

    bool updated_ = false;
    bool storing_ = false;
};

// The patches of alpha1 whose file names interfaceCompression, claimed on the reader's copy of the data before
// the shared factory sees it: the entry becomes a placeholder fixedValue (the type carries no `value`, and its
// dictionary constructor reads none, .C:45-55) and the index is returned, for installInterfaceCompression to
// replace once the field is built.
template <typename Data>
std::vector<std::size_t> claimInterfaceCompression(
    Data& alphaData,
    const std::vector<FvPatch>& patches)
{
    std::vector<std::size_t> claimed;
    for (auto& b : alphaData.boundary)
    {
        if (b.type != "interfaceCompression")
        {
            continue;
        }
        b.type = "fixedValue";
        b.valueUniform = true;
        b.uniformValue = scalar(0);
        b.values.clear();
        for (std::size_t pi = 0; pi < patches.size(); ++pi)
        {
            if (patches[pi].name == b.name)
            {
                claimed.push_back(pi);
            }
        }
    }
    return claimed;
}

// Replaces each claimed patch's placeholder with the condition. The dictionary constructor ends in evaluate()
// (.C:55), so the caller's evaluateBoundary() on alpha1 that follows sets the value from the read cells.
template <typename Field>
void installInterfaceCompression(
    Field& alpha1,
    const std::vector<std::size_t>& claimed,
    const std::vector<FvPatch>& patches)
{
    for (const std::size_t pi : claimed)
    {
        alpha1.boundary[pi] = std::make_unique<InterfaceCompressionPatchField>(patches[pi]);
    }
}

// The fvMatrix constructor's updateCoeffs on alpha1's interfaceCompression patches (fvMatrix.C:396), at the
// MULESCorr pre-solve's assembly
template <typename Field>
void updateInterfaceCompression(Field& alpha1)
{
    for (auto& b : alpha1.boundary)
    {
        auto* ic = dynamic_cast<InterfaceCompressionPatchField*>(b.get());
        if (ic)
        {
            ic->updateCoeffs(alpha1.internal);
        }
    }
}

} // namespace interFoam
} // namespace cpu
} // namespace brae
