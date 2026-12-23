// fv_patch_field.cuh, family pressure:
//     fixedFluxPressure, fixedFluxExtrapolatedPressure, constrainHbyA's rule
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

class FixedFluxPressurePatchField : public FixedGradientPatchField<scalar>
{
public:
    // autoMap: TRUE from FixedGradientPatchField, correctly. The gradient is TOLD here (constrainPressure
    // hands it over), but it is stored in the base's grad_ and mapped there, and constrainPressure re-tells
    // it at every pressure assembly before anything reads it.
    using FixedGradientPatchField<scalar>::FixedGradientPatchField;
    bool updateableSnGrad() const override { return true; }
    void updateSnGrad(const std::vector<scalar>& g) override
    {
        // OF guards re-entry with a per-timeIndex updated() flag; the mirror calls this exactly once
        // per assembly, so only the never-called refusal below is reproduced -- that is the failure
        // that actually occurs (a driver without constrainPressure).
        grad_ = g;
        everUpdated_ = true;
    }
    bool snGradEverSet() const override { return everUpdated_; }
    std::vector<scalar> valueInternalCoeffs() const override
    { requireUpdated(); return FixedGradientPatchField<scalar>::valueInternalCoeffs(); }
    std::vector<scalar> valueBoundaryCoeffs() const override
    { requireUpdated(); return FixedGradientPatchField<scalar>::valueBoundaryCoeffs(); }
    std::vector<scalar> gradientInternalCoeffs() const override
    { requireUpdated(); return FixedGradientPatchField<scalar>::gradientInternalCoeffs(); }
    std::vector<scalar> gradientBoundaryCoeffs() const override
    { requireUpdated(); return FixedGradientPatchField<scalar>::gradientBoundaryCoeffs(); }

private:
    void requireUpdated() const
    {
        if (!everUpdated_)
            throw std::runtime_error(
                "brae: fixedFluxPressure patch '" + this->patch_.name + "' reached the pressure "
                "assembly without updateSnGrad() -- this driver never ran constrainPressure, so the "
                "prescribed-flux gradient would be stale or zero under the boundary's name. OpenFOAM "
                "fatals identically (fixedFluxPressureFvPatchScalarField.C:150-163).");
    }
    bool everUpdated_ = false;
};

// fixedFluxExtrapolatedPressure (OF fixedFluxExtrapolatedPressureFvPatchScalarField): fixedFluxPressure in every member,
// its constructors the base's and nothing overridden (fixedFluxExtrapolatedPressureFvPatchScalarField.C:33-104). What
// tells the two apart is constrainHbyA, which asks for this type on p's patch and then leaves HbyA's own extrapolated
// value there where U fixes its value (constrainHbyA.C:56-67), so constrainPressure's gradient carries the cells' HbyA
// flux through the face. A driver asks constrainHbyATakesU below.
class FixedFluxExtrapolatedPressurePatchField : public FixedFluxPressurePatchField
{
public:
    FixedFluxExtrapolatedPressurePatchField(
        const FvPatch& p,
        bool gradientUniform,
        scalar gradientValue,
        const std::vector<scalar>& gradientValues)
        : FixedFluxPressurePatchField(p, gradientUniform, gradientValue, gradientValues)
    {
    }
};

// constrainHbyA's rule for one patch (constrainHbyA.C:56-67): HbyA takes U's patch value where U is not assignable
// and p is not fixedFluxExtrapolatedPressure there; everywhere else it keeps rAU*UEqn.H()'s, which is extrapolated (the
// cell's). CONTROL BRAE_CONTROL_FFEP_HBYA_U=1: U's value on fixedFluxExtrapolatedPressure's patches too, as
// fixedFluxPressure takes it
inline bool constrainHbyATakesU(
    const fvPatchField<vector>& U,
    const fvPatchField<scalar>& p)
{
    static const bool ffepAsFfp = std::getenv("BRAE_CONTROL_FFEP_HBYA_U") != nullptr;
    if (U.assignable()) return false;
    return ffepAsFfp || dynamic_cast<const FixedFluxExtrapolatedPressurePatchField*>(&p) == nullptr;
}

