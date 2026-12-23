// fv_patch_field.cuh, family inletOutlet:
//     inletOutlet and freestream with a freestreamBC
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// inletOutlet: flux-conditional mix (OF mixed, valueFraction = neg(phi), refValue = inletValue, refGrad = 0).
// Per face: inflow (phi<0) -> fixedValue = inletValue; outflow (phi>=0) -> zeroGradient. The host evaluate()
// does not see the flux; the DEVICE recomputes the per-face fixedValue|zeroGradient choice every iteration from
// the patch flux (deviceUpdateInletOutlet). value()/refValue = inletValue (also the rest-start boundary value);
// bcCategory()=3 marks the face inletOutlet for the device builder. (Device-resident solver path; the host CPU
// assembly path treats category 3 as its zeroGradient base default, see scope in PORTING_INLETOUTLET_BC.md.)
template <typename T>
class InletOutletPatchField : public MixedPatchField<T>   // value()/refValue = inletValue
{
public:
    // OpenFOAM OVERRIDES operator= here, so this does NOT inherit mixed's false
    // (inletOutletFvPatchField.C:143-152): value = valueFraction*refValue + (1-valueFraction)*rhs.
    // That is a plain copy of the right-hand side exactly when valueFraction is 0 or 1, which it
    // always is -- updateCoeffs sets it to 1 - pos0(phip). A fractional one would need the blend.
    bool ofAssignmentWritesValue() const override { return true; }
    // TRUE, and this is NOT an oversight in OpenFOAM. mixedFvPatchField::assignable() is false
    // (mixedFvPatchField.H:200), but inletOutletFvPatchField OVERRIDES it back to true
    // (inletOutletFvPatchField.H:163-164) -- "True: this patch field is altered by assignment".
    // outletInlet, which also derives from mixed, does NOT override and so really is false; the two
    // differ on purpose. Inferring this from the base class instead of reading the derived one made
    // constrainHbyA take U at every inletOutlet patch, which OpenFOAM does not do: measured on
    // rhoSimpleFoam's pcEqn, HbyA's boundary was 1.3e-03 out and the resulting phiHbyA 3.5e-03, while the
    // internal field was exact to 1.4e-15.
    bool assignable() const override { return true; }    // OF inletOutletFvPatchField.H:164
    bool isInletOutlet() const override { return true; }
    // The mixed base takes a velocity-sign flag and a freestream flag for the far-field family; neither
    // applies here, so the flux-conditional families get their own constructor and the valueFraction
    // comes from updateFromFlux instead.
    //
    // THE VALUE IS NOT THE inletValue. OpenFOAM's dictionary constructor (inletOutletFvPatchField.C:
    // refValue.assign("inletValue"), then `if (!readValueEntry(dict)) extrapolateInternal()`) keeps the
    // file's `value` when there is one and otherwise extrapolates the face cells; inletValue only ever
    // becomes the refValue. brae used inletValue for both, which a start from rest cannot see
    // (`inletValue $internalField` there, and the internal field is uniform) and a RESTART cannot miss:
    // squareBendLiqNoNewtonian restarted from OpenFOAM's own iteration 5 had U = (0 0 0) on all 400
    // outlet faces at the first assembly where OpenFOAM held the written values, and T = 300 where the
    // written T_b was the face cells' -- U 1.55e-05, T 5.64e-06, rho 4.60e-07 at the first restarted
    // iteration against OpenFOAM, the same digits with or without a viscosity model.
    //   readValue             the file's `value`, per face (empty = the entry is absent)
    //   extrapolateIfAbsent   absent `value` -> the face cells at the first evaluate that has them, as
    //                         extrapolateInternal(); false keeps the refValue (freestream's rule)
    InletOutletPatchField(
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

    // inletOutletFvPatchField::updateCoeffs -- valueFraction = neg(phi): 1 where the flux ENTERS the
    // domain (fixedValue on inletValue), 0 where it leaves (zeroGradient). `neg`, not `1 - pos0`: they
    // agree everywhere except at phi exactly 0, where OpenFOAM takes the outflow branch.
    void updateFromFlux(const std::vector<scalar>& phip) override
    {
        std::vector<scalar> vf(this->patch_.size, 0.0);
        for (label i = 0; i < this->patch_.size && i < (label)phip.size(); ++i)
            vf[i] = (phip[i] < 0.0) ? 1.0 : 0.0;
        this->setValueFraction(std::move(vf));
    }
    // extrapolateInternal() for a `value`-less entry, done at the first evaluate that carries the internal
    // field -- construction time in OpenFOAM's sense, so only while no flux has reached the patch. Once one
    // has, the mixed blend is defined and is what OpenFOAM's evaluate gives.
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
    int bcCategory() const override { return 3; }                  // inletOutlet (device: per-face fixedValue|zeroGradient)

    // inletOutlet holds nothing per-face beyond mixed's three, and OpenFOAM gives it no autoMap of its
    // own for the same reason
    bool autoMapComplete() const override { return true; }

private:
    bool extrapolatePending_ = false;
};

// freestream whose free-stream value comes from a condition of its own, the `freestreamBC` sub-dictionary
// (freestreamFvPatchField.C:73-82): OpenFOAM builds that condition on the same patch (fvPatchField::New), and at every
// updateCoeffs evaluates it and takes its values as the refValue (:178-182) before inletOutlet's switch (:184). The patch's
// own value is the entry's `value`, which OpenFOAM requires in this form (:79-81, MUST_READ). The factory builds the
// sub-condition (makeFreestreamBC) and puts its evaluated values in the refValue; a timeVaryingMappedFixedValue with a
// boundaryData time table is re-evaluated by the driver at every update of the field (freestreamBCTableFields), as the
// same condition on the patch itself is.
template <typename T>
class FreestreamBCPatchField : public InletOutletPatchField<T>
{
public:
    FreestreamBCPatchField(
        const FvPatch& p,
        std::shared_ptr<fvPatchField<T>> sub,
        std::vector<T> refValue,
        std::vector<T> readValue,
        bool subEvaluated)
        : InletOutletPatchField<T>(p, false, T{}, std::move(refValue), std::move(readValue), false),
          sub_(std::move(sub)),
          subEvaluated_(subEvaluated)
    {
    }
    // the sub-condition as built: its entries for the writer, its evaluate for a driver that runs it at every update
    const fvPatchField<T>& freestreamBC() const { return *sub_; }
    // false under the factory's control, which holds the patch's value as the free stream: a driver then evaluates nothing
    bool subEvaluated() const { return subEvaluated_; }
    // the sub-condition is built on the patch as constructed: a mesh change maps it too in OpenFOAM (autoMap, :142-149),
    // which this class does not, so a mesh change is refused
    bool autoMapComplete() const override { return false; }

private:
    std::shared_ptr<fvPatchField<T>> sub_;
    bool subEvaluated_ = true;
};

