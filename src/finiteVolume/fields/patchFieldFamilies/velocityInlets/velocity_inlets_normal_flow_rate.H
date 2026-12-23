// fv_patch_field.cuh, family velocityInlets:
//     surfaceNormalFixedValue and flowRateInletVelocity
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// surfaceNormalFixedValue / uniformNormalFixedValue (velocity U only): U_b = refValue * face_normal
// (OF surfaceNormalFixedValueFvPatchVectorField: refValue_*patch().nf()). refValue is a SCALAR (signed normal-velocity
// magnitude; <0 = inflow). A plain fixedValue once built, the normals are geometric, refValue is constant for steady;
// any time-`ramp`/Function1 is ignored (the converged value, ramp->1 at endTime). Vector field only. bcCategory()=1.
class SurfaceNormalFixedValuePatchField : public FixedValuePatchField<vector>
{
public:
    SurfaceNormalFixedValuePatchField(
        const FvPatch& p,
        bool uniform,
        scalar uval,
        std::vector<scalar> vals)
        : FixedValuePatchField<vector>(p, false, vector{}, build(p, uniform, uval, vals)),
          refValue_(expand(p, uniform, uval, vals)) {}

    // THE PER-FACE SCALAR IS KEPT. OpenFOAM stores `refValue_` (a scalarField) and re-forms the vector as
    // `refValue_*patch().nf()` at EVERY updateCoeffs (surfaceNormalFixedValueFvPatchVectorField.C:155-166),
    // so its autoMap maps the SCALAR (`refValue_.autoMap(mapper)`, .C:131-135) and the normals come from
    // the patch as it then is.
    //
    // THIS CLASS USED TO DISCARD IT: build() multiplied by p.nf once at construction and kept only the
    // product, so the value could never be re-formed against a normal that had changed. Be exact about what
    // that costs, because the easy claim is the wrong one -- hexRef8 splits a boundary face into COPLANAR
    // children with the identical unit normal, so under pure refinement the mapped product and a re-formed
    // one are the same number and no refinement fixture can witness the difference. What the discarded
    // scalar cost is any change that MOVES the patch: a mesh whose points move gives every face a new nf,
    // and nothing here could rebuild the value from it. The evaluate() below is where OpenFOAM's
    // per-assembly re-form now lives, and that is what makes keeping the scalar worth anything.
    void evaluate(const std::vector<vector>& internal) override
    {
        // setStoredValues evaluates, which lands back here; the inner call is the fixedValue's own
        if (storing_)
        {
            FixedValuePatchField<vector>::evaluate(internal);
            return;
        }
        storing_ = true;
        this->setStoredValues(form());
        storing_ = false;
        // the update has replaced the file's value (startFromValue)
        startPending_ = false;
    }

    // uniformNormalFixedValue's `value` entry. OpenFOAM's dictionary constructor reads it and evaluates only without one
    // (uniformNormalFixedValueFvPatchVectorField.C:56-63, readValueEntry), so createPhi's flux and validate()'s grad(U)
    // read it, and the condition's refValue*nf replaces it at the first fvMatrix on U (fvMatrix.C:396). Never given for
    // surfaceNormalFixedValue: its constructor forms refValue*nf whatever the file says
    // (surfaceNormalFixedValueFvPatchVectorField.C:57-68). MEASURED on the bc_rows channel (uniformValue -12 against a
    // value (10 0 0)): simpleFoam p 6.6e-03 and pimpleFoam k 2.3e-04 from OpenFOAM at step 20 when the formed value
    // stood from the start, 2e-11 with the value entry set to the formed one (Arrhenius 6698956, 6700367).
    // CONTROL BRAE_CONTROL_START_VALUE_EVALUATED=1: the formed value from the start, as before.
    void setStartValue(std::vector<vector> v)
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
        firstUpdate_ = form();
        storing_ = true;
        this->setStoredValues(startValue_);
        storing_ = false;
        startPending_ = true;
    }
    bool startPending() const override { return startPending_; }
    const std::vector<vector>& firstUpdateValues() const override
    {
        return startPending_ ? firstUpdate_ : this->value();
    }
    // the per-face scalar as it stands (refValue_ / refValueFunc_'s values), for a writer
    const std::vector<scalar>& normalRefValue() const { return refValue_; }
    bool autoMapComplete() const override { return true; }
    void autoMap(const FvPatchFieldMapping& pm, const std::vector<vector>& internal) override
    {
        FixedValuePatchField<vector>::autoMap(pm, internal);
        // ZERO on an unmapped face, which is OpenFOAM's own choice rather than this port's: its mapping
        // constructor sets `refValue_(ptf.refValue_, mapper, pTraits<scalar>::zero)` (.C:70-95, with its own
        // comment on why), so such a face ends at 0*nf = 0 -- NOT at the internal value the base map would
        // otherwise leave. hexRef8 refinement is a direct map with no unmapped faces, so this branch is
        // reached only by another kind of change.
        mapFieldThrough(refValue_, pm, scalar(0));
        // AND NOTHING ELSE. The value is NOT re-formed here, because OpenFOAM does not re-form it here:
        // its autoMap maps value_ and refValue_ and stops, and the product is rebuilt at the next
        // updateCoeffs -- which is the evaluate() above. Re-forming inside the map would make brae's
        // post-map state differ from OpenFOAM's in exactly the window a mapper gate reads.
    }

private:
    static std::vector<scalar> expand(
        const FvPatch& p,
        bool uniform,
        scalar uval,
        const std::vector<scalar>& vals)
    {
        std::vector<scalar> r(static_cast<std::size_t>(p.size));
        for (label i = 0; i < p.size; ++i)
        {
            r[static_cast<std::size_t>(i)] =
                uniform ? uval : (i < (label)vals.size() ? vals[static_cast<std::size_t>(i)] : scalar(0));
        }
        return r;
    }
    static std::vector<vector> build(
        const FvPatch& p,
        bool uniform,
        scalar uval,
        const std::vector<scalar>& vals)
    {
        std::vector<vector> v(p.size);
        for (label i = 0; i < p.size; ++i)
            v[i] = (uniform ? uval : (i < (label)vals.size() ? vals[i] : scalar(0))) * p.nf[i];
        return v;
    }

    std::vector<vector> form() const
    {
        std::vector<vector> v = formUnramped();
        if (ramped_)
        {
            for (vector& x : v)
            {
                x = x * rampFactor_;
            }
        }
        return v;
    }

public:
    // refValue*nf before the ramp: what the driver multiplies by ramp(t) at every update of U
    std::vector<vector> formUnramped() const
    {
        std::vector<vector> v(static_cast<std::size_t>(this->patch_.size));
        for (label i = 0; i < this->patch_.size; ++i)
        {
            const std::size_t k = static_cast<std::size_t>(i);
            v[k] = this->patch_.nf[k] * ((k < refValue_.size()) ? refValue_[k] : scalar(0));
        }
        return v;
    }
    // The `ramp` Function1's value at the time the driver evaluates it: OpenFOAM's constructor multiplies by
    // ramp(startTime) (surfaceNormalFixedValueFvPatchVectorField.C:63-65) and updateCoeffs by ramp(t), after
    // the product refValue*nf (tvalues.ref() *= ramp). The value is re-formed here at once.
    void setRampFactor(scalar f)
    {
        ramped_ = true;
        rampFactor_ = f;
        storing_ = true;
        this->setStoredValues(form());
        storing_ = false;
    }

private:
    bool storing_ = false;
    bool ramped_ = false;
    scalar rampFactor_ = 1;
    std::vector<scalar> refValue_;   // per face, as OpenFOAM keeps it
    std::vector<vector> startValue_;    // uniformNormalFixedValue's `value` entry, empty without one
    std::vector<vector> firstUpdate_;   // refValue*nf, while the file's value stands (startPending_)
    bool startPending_ = false;
};

// flowRateInletVelocity (OF flowRateInletVelocityFvPatchVectorField). The default (extrapolateProfile
// false) branch is, verbatim from updateValues():
//
//     avgU = -flowRate / gSum(rho*patch().magSf());   operator==(avgU*n)      n = patch().nf() (OUTWARD)
//
// so a POSITIVE flow rate gives inflow, because n points out of the domain. Two branches, selected by
// which key the dict carries (updateCoeffs()):
//   volumetricFlowRate -> rho == 1, the sum is pure area and the value is GEOMETRIC (never changes);
//   massFlowRate       -> rho is the registered rho patch field, so the value moves with the solution
//                         and must be recomputed every outer iteration (bcCategory 9 does that).
// rhoInlet is NOT an override: OF uses it only when no rho field is registered. rhoSimpleFoam registers
// one, so it is the seed here and the live rho takes over on the first update.
class FlowRateInletVelocityPatchField : public FixedValuePatchField<vector>
{
public:
    // autoMap: TRUE from FixedValuePatchField, correctly, and OpenFOAM overrides none either -- its members
    // are five per-patch numbers and words. The per-face profile is rebuilt from the rate, magSf and nf at
    // every assembly (flowRateInletVelocityFvPatchVectorField.C:196), and the density it needs is an
    // argument this class throws on rather than a told value it keeps.
    // The patch VALUE starts as the case's own `value` entry, exactly as OF does. OF's
    // flowRateInletVelocity is a fixedValue whose value is only replaced when updateCoeffs() first runs --
    // which happens when the momentum equation is assembled, i.e. AFTER createFields.H has already built
    // phi from the seeded field. On angledDuct (`value uniform (0 0 0)`, massFlowRate 0.1) that makes OF's
    // inlet mass flux EXACTLY 0 in the first momentum equation and -0.1 from the second onward (measured).
    //
    // brae used to compute avgU*n here, in the constructor, so its very first flux was already -0.1. Every
    // coefficient agreed (sum|iC| to 8 s.f., avgU to 5 s.f.) but the convective boundaryCoeffs did not:
    // OF's bC = -phi_b*U_b vanishes at iteration 1 while brae's did not, leaving sum|bC| 303x apart.
    //
    // A TIME-DEPENDENT RATE (a `coded` Function1) has no value to build with before a time is known, so
    // the placeholder is a zero inlet instead; the invariant on build() below is what makes that safe --
    // updateAtConstruction replaces it on the drivers that carry a time, and every other driver reads the
    // rate through flowRateValue(), which refuses.
    FlowRateInletVelocityPatchField(
        const FvPatch& p,
        Function1 flowRate,
        bool isMass,
        scalar rhoInlet,
        bool valueUniform,
        const vector& uniformValue,
        const std::vector<vector>& values)
        : FixedValuePatchField<vector>(
              p,
              // OF's dict constructor: if the case gives a `value`, that IS the starting field; if it does
              // not, OF calls evaluate() -> updateCoeffs() and starts from the computed avgU*n
              // (flowRateInletVelocityFvPatchVectorField.C). Both branches matter and they differ per case:
              // angledDuct gives `value uniform (0 0 0)` (so OF's first inlet flux is 0), squareBend gives
              // no value at all (so OF's first inlet flux is already -mdot). Taking only the first branch
              // segfaulted squareBend on an empty value list; taking only the second was the 303x bC error.
              (valueUniform || !values.empty()) ? valueUniform : false,
              uniformValue,
              (valueUniform || !values.empty())
                  ? values
                  : build(p, flowRate.isConstant() ? flowRate.value(0) : scalar(0), isMass, rhoInlet)),
          isMass_(isMass),
          flowRate_(std::move(flowRate)),
          rhoInlet_(rhoInlet),
          hadValue_(valueUniform || !values.empty())
    {}

    void updateAtConstruction(
        const std::vector<scalar>& rhop,
        scalar                     time = std::numeric_limits<scalar>::quiet_NaN()) override
    {
        if (hadValue_) return;      // OF keeps the case's `value` until the first momentum assembly
        updateFromDensity(rhop, time);
    }
    // 9 = flowRateInletVelocity: refValue recomputed per step from the live boundary rho (mass form only).
    // 9 stays the MASS form's category, because five drivers key on it to mean exactly that and only
    // the OF-mirror device path has been taught the volumetric divisor. isFlowRateInlet() is the
    // question a driver should ask; see the base class.
    int bcCategory() const override { return isMass_ ? 9 : 1; }
    scalar flowRateValue() const override
    {
        if (!flowRate_.isConstant())
            throw std::runtime_error(
                std::string("flowRateInletVelocity on patch '") + this->patch_.name + "': the flow rate is a `" +
                flowRate_.typeName() + "` Function1, which OpenFOAM evaluates at the current time at every "
                "updateCoeffs. This driver takes the rate as ONE number for the whole run; only the "
                "rhoSimpleFoam OF-mirror arms (BRAE_RHOSIMPLEFOAM_MIRROR=1 or cuda) evaluate it per "
                "iteration. Refusing rather than freezing it.");
        return flowRate_.value(0);
    }
    scalar flowRateAt(scalar time) const override
    {
        if (flowRate_.isConstant()) return flowRate_.value(0);
        if (time != time)
            throw std::runtime_error(
                std::string("flowRateInletVelocity on patch '") + this->patch_.name + "': the flow rate is a `" +
                flowRate_.typeName() + "` Function1 of time and the caller supplied no time. Refusing rather "
                "than evaluating it at an invented one.");
        return flowRate_.value(time);
    }
    bool isFlowRateInlet() const override { return true; }
    bool flowRateIsMass()  const override { return isMass_; }
    scalar flowRateRhoInlet() const override { return rhoInlet_; }
    // the registered field a mass rate divides by, `rho` unless the entry names one the driver carries (flowRateDensity)
    const std::string& densityField() const { return densityField_; }
    void setDensityField(const std::string& name) { densityField_ = name; }
    bool flowRateHadValue()   const override { return hadValue_; }
    const char* patchName()   const override { return this->patch_.name.c_str(); }

    // OF updateValues(rho), verbatim. Called where OpenFOAM calls updateCoeffs -- when the momentum
    // equation is assembled -- so the inlet moves with the solution instead of staying at the seed the
    // constructor built. The VOLUMETRIC branch is recomputed too: OF passes one{} rather than skipping,
    // which matters when a case supplies both `volumetricFlowRate` and a `value` that disagrees with it.
    void updateFromDensity(
        const std::vector<scalar>& rhop,
        scalar                     time = std::numeric_limits<scalar>::quiet_NaN()) override
    {
        const label n = this->patch_.size;
        if (n == 0) return;
        // REFUSE rather than treat a missing density as 1. Silently using the volumetric form for a
        // massFlowRate inlet rescales the whole inlet by rho, which is the shape of the angledDuct defect.
        if (isMass_ && rhop.size() < static_cast<std::size_t>(n))
        {
            throw std::runtime_error(
                std::string("flowRateInletVelocity on patch '") + this->patch_.name
                + "': massFlowRate needs rho on every face of the patch, and was given fewer. "
                  "Refusing rather than falling back to a density this case did not ask for.");
        }
        scalar sumRhoA = 0.0;
        for (label i = 0; i < n; ++i)
        {
            sumRhoA += (isMass_ ? rhop[i] : scalar(1)) * this->patch_.magSf[i];
        }
        if (!(sumRhoA > 0.0))
        {
            throw std::runtime_error(
                std::string("flowRateInletVelocity on patch '") + this->patch_.name
                + "': gSum(rho*magSf) is not positive, so no inlet velocity can be formed from the "
                  "prescribed flow rate.");
        }
        // flowRate_->value(t) at THIS updateCoeffs (flowRateInletVelocityFvPatchVectorField.C:201-237).
        const scalar avgU = -flowRateAt(time) / sumRhoA;
        std::vector<vector> v(n);
        for (label i = 0; i < n; ++i) v[i] = avgU * this->patch_.nf[i];
        this->setStoredValues(std::move(v));
    }

private:
    bool      isMass_;
    Function1 flowRate_;
    // Kept, not just forwarded to build(): the DEVICE drivers need it, because on an incompressible solver
    // no rho field is registered and rhoInlet IS OpenFOAM's divisor (.C:233).
    scalar rhoInlet_ = -1.0;
    bool   hadValue_ = false;
    std::string densityField_ = "rho";

    static std::vector<vector> build(
        const FvPatch& p,
        scalar flowRate,
        bool isMass,
        scalar rhoInlet)
    {
        // gSum(rho*magSf). Volumetric -> rho = 1, which is what OpenFOAM uses too (one{}, .C:208-210),
        // so that branch is exact. Mass -> a PLACEHOLDER (rhoInlet if the case gave one, else 1),
        // because this runs while U is being read and no solver has registered a density yet, whereas
        // OpenFOAM's constructor evaluates against the rho createFields.H built before U.
        //
        // THE INVARIANT EVERY CONSUMER OWES: a mass-form placeholder must be REPLACED before it can
        // reach an answer, or the case must be REFUSED. The compressible drivers replace it (their
        // construction re-seed, and updateFlowRateInlets at every momentum assembly); the incompressible
        // ones refuse when there is no positive rhoInlet, which is exactly where OpenFOAM FatalErrors.
        // simpleFoam v2 did neither for a while -- no flow-rate code and no refusal -- and ran
        // validation/incFR at the file's seed, 3.28e-02 off OpenFOAM. Do not add a consumer that only
        // reads this.
        const scalar rhoSeed = (!isMass) ? scalar(1) : (rhoInlet > 0.0 ? rhoInlet : scalar(1));
        scalar sumRhoA = 0.0;
        for (label i = 0; i < p.size; ++i) sumRhoA += rhoSeed * p.magSf[i];
        const scalar avgU = (sumRhoA > 0.0) ? -flowRate / sumRhoA : scalar(0);
        std::vector<vector> v(p.size);
        for (label i = 0; i < p.size; ++i) v[i] = avgU * p.nf[i];
        return v;
    }
};

