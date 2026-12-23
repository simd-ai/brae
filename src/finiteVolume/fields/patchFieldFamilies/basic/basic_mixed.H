// fv_patch_field.cuh, family basic:
//     mixed
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// mixed (Robin) BC, OF mixedFvPatchField (refGrad = 0). value = (1-vf)*internal + vf*refValue; the per-face
// valueFraction vf blends linearly between zeroGradient (vf=0) and fixedValue (vf=1) in BOTH the value and the
// matrix coeffs (gradientInternalCoeffs = -vf*dc, valueInternalCoeffs = 1-vf, etc.). freestreamVelocity /
// freestreamPressure are mixed with vf = 0.5 -/+ 0.5*(U.n)/|U| (continuous flow-angle blend, NOT the binary
// inletOutlet switch). OF mixedFvPatchField::fixesValue() == true -> references the pressure (needReference false).
// The valueFraction is NOT a constant for the freestream family: OF recomputes it every updateCoeffs from
// the flow angle, and updateMixedFreestream below is the host form of that (the device has
// deviceUpdateMixedFreestream). Leaving it at the seed 0.5 makes every far-field face a half-and-half
// blend regardless of whether it is inflow or outflow, which on a case whose whole far field is
// freestream -- airFoil2D -- measured 665x on the momentum residual and 3551x on pressure against
// OpenFOAM's own converged state.
template <typename T>
class MixedPatchField : public ExtrapolatedValuePatchField<T>     // value() = refValue (freestreamValue); base evaluate() sets it
{
public:
    bool assignable() const override { return false; }   // OF: mixed
    // OF mixedFvPatchField.H:303-305 -- operator= is declared and EMPTY. INHERITED by outletInlet and
    // by variableHeightFlowRate, which is the one alpha BC in the interFoam tutorials where this
    // differs from an evaluate: on an outflow face its valueFraction is 0, so mixed's evaluate would
    // return the cell value, and OpenFOAM instead keeps the POST-MULES one.
    // inletOutlet overrides assignable() back to true AND overrides operator= (a re-blend that is a
    // copy for a 0/1 valueFraction), so it does NOT inherit this false -- see its own class.
    bool ofAssignmentWritesValue() const override { return false; }
    MixedPatchField(
        const FvPatch& p,
        bool uniform,
        T uval,
        std::vector<T> vals,
        bool velocitySign,
        // The freestream family (freestreamVelocity/freestreamPressure) is the one whose valueFraction
        // brae actually maintains -- see evaluate() for why that gates the blend.
        bool freestream = false,
        // The file's own `value` entry, per face, when it had one. OF's mixed constructor READS it and
        // does not re-evaluate, so a restart resumes with the field OpenFOAM wrote rather than with a
        // blend of a valueFraction no iteration has computed yet. refValue stays freestreamValue; only
        // value() carries this, which is why the device builder had to be taught to ask for the
        // reference explicitly (refValues()) instead of reading value().
        std::vector<T> readValue = {})
        : ExtrapolatedValuePatchField<T>(p, uniform, uval, std::move(vals)),
          velocitySign_(velocitySign), freestream_(freestream), vf_(p.size, 0.5)
    {
        if (readValue.size() == static_cast<std::size_t>(p.size)) this->value_ = std::move(readValue);
    }
    bool fixesValue() const override { return true; }               // OF mixedFvPatchField::fixesValue() == true
    bool freestreamValueFraction() const override { return freestream_; }
    // the blend of the cells and the reference by a fraction updateFromFlux set: nothing of its own value
    bool evaluateRepeats() const override { return true; }
    int  bcCategory() const override { return 5; }                  // device: mixed (per-face valueFraction blend)

    // OF mixedFvPatchField::evaluate -- a BLEND, not the refValue:
    //     value = lerp(patchInternalField + refGrad/deltaCoeffs, refValue, valueFraction)
    // Taking refValue outright puts a far-field patch at freestreamValue everywhere instead of the field
    // OpenFOAM converges to; on airFoil2D its inlet p runs 0.74 to -1.77 across the patch, and the
    // pressure residual at OpenFOAM's own converged state was 17x worse without this.
    //
    // GATED ON `vfUpdated_`, and the reason is not caution. OF's evaluate calls updateCoeffs() FIRST, so
    // a blend is only defined once a real valueFraction has been computed for these faces. The freestream
    // family gets one from updateMixedFreestream, inletOutlet/outletInlet from updateFromFlux, a plain
    // `mixed` from its own dictionary at construction, and the `mixed` T patch basicThermo maps onto
    // mixedEnergy gets all three of refValue/refGrad/valueFraction rebuilt in ENERGY space every energy
    // assembly (energy_boundary.cuh, stage H3.3). An earlier version of this comment said brae carried no
    // such conversion and that blending without it measurably disagreed (mx_vs_openfoam, hotWall: OF
    // 467.8 against a blended 367.9); the conversion exists now and is gated at 0.0 against OpenFOAM's
    // own coefficients by tests/energy_bc_vs_openfoam.sh.
    void evaluate(const std::vector<T>& internal) override
    {
        // OF's evaluate calls updateCoeffs() FIRST, and for this family updateCoeffs IS the flow-angle
        // valueFraction -- so a blend is only defined once that has run. Until then (construction, and the
        // evaluateBoundary that follows a field read) the value stands as read: on a restart the file's
        // `value` is already OpenFOAM's converged blend, and re-blending it against the 0.5 seed threw it
        // away (restart_vs_openfoam, p L2rel 4.8e-03 against a 1e-03 bound).
        // The gate is `vfUpdated_`, NOT the family. What makes the blend defined is whether a REAL
        // valueFraction has been computed for these faces: the freestream family gets one from
        // updateMixedFreestream, and inletOutlet/outletInlet get one from updateFromFlux. The plain
        // `mixed`/mixedEnergy shape sets neither -- brae carries no thermo conversion for it -- so it
        // still falls through here and keeps the value as read, exactly as before.
        (void)freestream_;
        if (!vfUpdated_ || internal.empty()) return;

        const std::vector<T> pif = this->patchInternalField(internal);
        for (label i = 0; i < this->patch_.size; ++i)
        {
            T inner = pif[i];
            if (!refGrad_.empty()) inner = inner + refGrad_[i] * (1.0 / this->patch_.deltaCoeffs[i]);
            this->value_[i] = inner * (1.0 - vf_[i]) + this->refValue(i) * vf_[i];
        }
        // the evaluate has replaced the file's value (startFromValue)
        startPending_ = false;
    }
    // uniformMixed's `value` (finishGenericEntry gives the entry mixed's type; the factory hands the value over only under
    // that genericType): the file's value until the field's first evaluate, refValue, refGrad and valueFraction zero until
    // the first update (fvPatchField::startHeldToEvaluate). MEASURED on the bc_rows channel (p's inlet, uniformValue 30,
    // uniformGradient 0, uniformValueFraction 0.3, value 30): simpleFoam p 4.649e-02 from OpenFOAM at step 20 with the
    // blend from the start (Arrhenius 6712045); held, 3.8e-11 (6715969). CONTROL BRAE_CONTROL_START_VALUE_EVALUATED=1: the
    // blend from the start (4.649e-02 again, 6715593).
    void setStartValue(std::vector<T> v)
    {
        startValue_ = std::move(v);
    }
    void startFromValue() override
    {
        static const bool atConstruction = std::getenv("BRAE_CONTROL_START_VALUE_EVALUATED") != nullptr;
        if (atConstruction || startPending_ || startValue_.size() != static_cast<std::size_t>(this->patch_.size))
        {
            return;
        }
        this->value_ = startValue_;
        startPending_ = true;
    }
    bool startPending() const override { return startPending_; }
    bool startHeldToEvaluate() const override { return startPending_; }
    bool keepsFileValue() const override { return startValue_.size() == static_cast<std::size_t>(this->patch_.size); }
    const std::vector<scalar>* valueFractionPtr() const override { return &vf_; }
    // mixedEnergy / an external-convection wall carries refGradient beside refValue. Stored per face and
    // handed to DeviceBoundary::refGrad through the same hook fixedGradient uses (B5); the kernels apply
    // OF's (1-vf) weight, so a mixed patch with refGradient 0 stays bit-identical to before.
    const std::vector<T>* refGradPtr() const override { return refGrad_.empty() ? nullptr : &refGrad_; }
    void setRefGrad(std::vector<T> g) { refGrad_ = std::move(g); }
    // A plain `mixed` patch STATES its valueFraction; only the freestream family recomputes it per step.
    // Recording that it HAS been recomputed is what licenses evaluate() to blend -- see there.
    void setValueFraction(std::vector<scalar> f)
    {
        vf_ = std::move(f);
        vfUpdated_ = true;
    }
    // A derived class's CONSTRUCTOR valueFraction -- OpenFOAM's `valueFraction() = 0` in its dictionary
    // constructor -- which snGrad() and the matrix coefficients read before the first update. It does NOT
    // license evaluate() to blend: OpenFOAM's constructors do not evaluate, so the value stays the file's.
    void seedValueFraction(scalar f)
    {
        vf_.assign(vf_.size(), f);
        ctorFullyFixed_ = (f == scalar(1));
    }
    bool constructedFullyFixed() const override { return ctorFullyFixed_; }
    bool mixedVelocitySign() const override { return velocitySign_; }
    // OF mixed coeffs with refGrad = 0 (host correctness; the device blends the same way in its kernels):
    // OF mixedFvPatchField::snGrad() = lerp(refGrad, (refValue - patchInternalField)*deltaCoeffs,
    // valueFraction) -- built here from the coefficients, which OF defines to sum to exactly that. THE
    // valueFraction IS THE CURRENT ONE, which is the whole point: value() still carries the blend of the
    // previous one until the next evaluate. See fvPatchField::snGrad above for what that cost on naca0012.
    std::vector<T> snGrad(const std::vector<T>& internal) const override
    {
        return this->snGradFromCoeffs(internal);
    }
    std::vector<T> gradientInternalCoeffs() const override        // -vf*deltaCoeffs
    {
        std::vector<T> r(this->patch_.size);
        for (label i = 0; i < this->patch_.size; ++i)
            r[i] = tUniform<T>(-vf_[i] * this->patch_.deltaCoeffs[i]);
        return r;
    }
    // OF mixedFvPatchField.C: lerp(refGrad, deltaCoeffs*refValue, vf) = (1-vf)*refGrad + vf*dc*refValue.
    // The (1-vf)*refGrad half was missing here and from valueBoundaryCoeffs below, while evaluate() above
    // DID carry it -- so the patch VALUE was right and the coefficients it hands the matrix were not.
    // Measured against OpenFOAM's own dumped coefficients on validation/bcoeffBox's `mixed` patch:
    // 1.822e-01 before, machine precision after. The device path was already correct, so this was the
    // same host-only hole as FixedGradientPatchField's, in the class next door.
    std::vector<T> gradientBoundaryCoeffs() const override        // (1-vf)*refGrad + vf*deltaCoeffs*refValue
    {
        std::vector<T> r(this->patch_.size);
        for (label i = 0; i < this->patch_.size; ++i)
        {
            r[i] = this->refValue(i) * (vf_[i] * this->patch_.deltaCoeffs[i]);
            if (!refGrad_.empty()) r[i] = r[i] + refGrad_[i] * (1.0 - vf_[i]);
        }
        return r;
    }
    std::vector<T> valueInternalCoeffs() const override           // 1-vf
    {
        std::vector<T> r(this->patch_.size);
        for (label i = 0; i < this->patch_.size; ++i)
            r[i] = tUniform<T>(1.0 - vf_[i]);
        return r;
    }
    // OF: lerp(refGrad/deltaCoeffs, refValue, vf) = (1-vf)*refGrad/deltaCoeffs + vf*refValue.
    std::vector<T> valueBoundaryCoeffs() const override           // (1-vf)*refGrad/dc + vf*refValue
    {
        std::vector<T> r(this->patch_.size);
        for (label i = 0; i < this->patch_.size; ++i)
        {
            r[i] = this->refValue(i) * vf_[i];
            if (!refGrad_.empty())
                r[i] = r[i] + refGrad_[i] * ((1.0 - vf_[i]) / this->patch_.deltaCoeffs[i]);
        }
        return r;
    }
protected:
    // PROTECTED, not private, so a derived flux-conditional patch can SEED the valueFraction without
    // going through setValueFraction() -- which also sets vfUpdated_, and that flag is what tells
    // evaluate() a real blend is available. Seeding through it would make the first evaluateBoundary()
    // after a field read blend against a fraction no iteration has computed, throwing away the value
    // OpenFOAM wrote on a restart. The seed is a starting point; vfUpdated_ is a statement about
    // whether the flow has been consulted, and the two are not the same thing.
    std::vector<scalar> vf_;            // per-face valueFraction (freestream seed 0.5; flux-conditional 0)
    // Read-only view of vfUpdated_ for the flux-conditional patches' construction-time extrapolation,
    // which must not overwrite a value once a real blend exists.
    bool valueFractionComputed() const { return vfUpdated_; }

    // mixedFvPatchField<Type>::autoMap (:180-190): the base, then refValue, refGrad and valueFraction.
    // brae's refValue lives in the ExtrapolatedValue base's `values_`, which that class maps.
    bool autoMapComplete() const override { return true; }
    void autoMap(const FvPatchFieldMapping& pm, const std::vector<T>& internal) override
    {
        ExtrapolatedValuePatchField<T>::autoMap(pm, internal);
        mapFieldThrough(vf_, pm, scalar(0));
        if (!refGrad_.empty()) mapFieldThrough(refGrad_, pm, T{});
    }

    std::vector<T> mappedRefValues() const override { return this->refValues(); }
    std::vector<scalar> mappedValueFraction() const override { return vf_; }

    void setMappedRefValues(const std::vector<T>& v) override { this->setRefValues(v); }
    void setMappedValueFraction(const std::vector<scalar>& v) override { vf_ = v; }

private:
    bool                velocitySign_;  // true: vf=0.5-0.5 U.n/|U| (velocity); false: 0.5+0.5 ... (pressure)
    bool                freestream_;    // this class also serves the plain `mixed`/mixedEnergy shape
    bool                vfUpdated_ = false;   // has a real valueFraction been computed yet?
    bool                ctorFullyFixed_ = false;   // seedValueFraction(1): the constructor's valueFraction is 1

    std::vector<T> refGrad_;
    std::vector<T> startValue_;   // uniformMixed's `value`, empty otherwise
    bool           startPending_ = false;
};

