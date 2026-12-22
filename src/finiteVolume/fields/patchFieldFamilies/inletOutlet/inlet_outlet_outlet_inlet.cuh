// fv_patch_field.cuh, family inletOutlet:
//     outletInlet
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// outletInlet (freestreamPressure base): the flux-OPPOSITE of inletOutlet, outflow phi>=0 -> fixedValue(outletValue),
// inflow phi<0 -> zeroGradient. Device category 4 (oioMask). value() = outletValue (= refValue).
template <typename T>
class OutletInletPatchField : public MixedPatchField<T>   // value()/refValue = outletValue (= freestreamValue)
{
public:
    // autoMap: TRUE from MixedPatchField, correctly, and OpenFOAM derives it the same way (its only member
    // is phiName_). valueFraction comes from the flux at every assembly and the flux is not stored;
    // outletValue is the dictionary's, so it must be carried, and refValue is where the base carries it.
    // FALSE, and unlike inletOutlet this one really does inherit it: outletInletFvPatchField declares no
    // assignable() of its own, so mixedFvPatchField's false stands (mixedFvPatchField.H:200).
    bool assignable() const override { return false; }   // OF: outletInlet does NOT override mixed
    // The same construction rule as inletOutlet (outletInletFvPatchField.C: refValue from outletValue,
    // then readValueEntry or extrapolateInternal) -- see InletOutletPatchField.
    OutletInletPatchField(
        const FvPatch& p,
        bool uniform,
        T uval,
        std::vector<T> vals,
        std::vector<T> readValue = {},
        bool extrapolateIfAbsent = false)
        : MixedPatchField<T>(p, uniform, uval, std::move(vals), /*velocitySign=*/true, /*freestream=*/false,
                             readValue),
          extrapolatePending_(extrapolateIfAbsent && readValue.size() != static_cast<std::size_t>(p.size))
    {
        // SEED THE VALUE FRACTION AT ZERO, not at the mixed base's 0.5. That 0.5 is the FREESTREAM
        // seed -- a half-and-half flow-angle blend waiting for updateMixedFreestream -- and it is
        // meaningless for a flux-conditional patch, which is either fully zeroGradient or fully
        // fixedValue per face and never in between. Zero is the outflow branch, which is what this
        // patch behaved as before it became mixed, so a field whose flux has not been pushed in yet is
        // unchanged rather than half-fixed. Getting this wrong reports valueInternalCoeffs = 0.5 where
        // OpenFOAM has 1, which measured 2.8e-01 on the momentum internalCoeffs.
        this->vf_.assign(p.size, 0.0);
    }

    // outletInletFvPatchField::updateCoeffs -- valueFraction = pos0(phi), the exact opposite switch.
    void updateFromFlux(const std::vector<scalar>& phip) override
    {
        std::vector<scalar> vf(this->patch_.size, 0.0);
        for (label i = 0; i < this->patch_.size && i < (label)phip.size(); ++i)
            vf[i] = (phip[i] >= 0.0) ? 1.0 : 0.0;
        this->setValueFraction(std::move(vf));
    }
    // extrapolateInternal() for a `value`-less entry -- see InletOutletPatchField::evaluate.
    // the first evaluate with cells may only extrapolate (a `value`-less entry); from the next on it repeats
    bool evaluateRepeats() const override { return !extrapolatePending_; }
    void evaluate(const std::vector<T>& internal) override
    {
        if (extrapolatePending_ && !internal.empty())
        {
            extrapolatePending_ = false;
            if (!this->valueFractionComputed())
            {
                this->value_ = this->patchInternalField(internal);
                return;
            }
        }
        MixedPatchField<T>::evaluate(internal);
    }
    int bcCategory() const override { return 4; }                  // outletInlet (device: per-face fixedValue|zeroGradient, opposite switch)

private:
    bool extrapolatePending_ = false;
};

