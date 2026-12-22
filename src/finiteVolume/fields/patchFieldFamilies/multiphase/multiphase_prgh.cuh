// fv_patch_field.cuh, family multiphase:
//     the p_rgh conditions, phaseHydrostaticPressure, interstitialInletVelocity
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// prghPermeableAlphaTotalPressure (OF prghPermeableAlphaTotalPressureFvPatchScalarField): the pressure
// half of the same wall. A mixed condition that constrainPressure drives through updateSnGrad(snGradp),
// as it drives fixedFluxPressure (.C:151-212):
//     refValue      = p0 - 0.5*rho_p*neg(phi_p)*magSqr(U_p) - rho_p*((g & Cf) - ghRef)
//     refGrad       = snGradp
//     valueFraction = 1 - pos(alpha_p - alphaMin)            (left at 0 without an `alpha`)
// so a WET face takes the flux-consistent gradient a wall takes, and a DRY one the total pressure in
// p_rgh's terms. The dictionary constructor seeds refValue ONE, refGrad 0, valueFraction 0, and the
// value is the file's `value` or, without one, that refValue of 1 (.C:88-95).
class PrghPermeableAlphaTotalPressurePatchField : public MixedPatchField<scalar>
{
public:
    // THE TOLD STATE IS MAPPED, and this is the one of the three where OpenFOAM DOES override autoMap:
    // prghPermeableAlphaTotalPressureFvPatchScalarField::autoMap (.C:142-153) is
    // `mixedFvPatchField<scalar>::autoMap(m); if (p0_) p0_->autoMap(m);` -- the one extra member being a
    // PatchFunction1 for p0, which brae holds as a uniform scalar, so brae has nothing there to map. What
    // brae must map instead is alpha_, standing in for the lookup OpenFOAM's updateCoeffs does itself.
    //
    // NO rebuild() CALL: unlike the other two, refValue/refGrad/valueFraction here are re-told at every
    // pressure corrector (updatePermeableTotalPressure + updateSnGrad from the pEqn), and that path THROWS
    // by name on a short input rather than returning -- so refinement already failed closed. The hole this
    // closes is COARSENING, where a long stale alpha_ passed the length test and decided valueFraction per
    // face at old face indices.
    //
    // everUpdated_ SURVIVES THE MAP. MixedPatchField::autoMap maps a real refGrad_, so clearing the latch
    // would mark a genuine gradient as never-set; OpenFOAM leaves its own analogue curTimeIndex_ (.H:135)
    // untouched in autoMap for the same reason.
    bool autoMapComplete() const override { return true; }
    void autoMap(const FvPatchFieldMapping& pm, const std::vector<scalar>& internal) override
    {
        MixedPatchField<scalar>::autoMap(pm, internal);
        if (!alpha_.empty()) mapFieldThrough(alpha_, pm, scalar(0));
    }

    PrghPermeableAlphaTotalPressurePatchField(
        const FvPatch& p,
        scalar p0,
        std::string alphaName,
        scalar alphaMin,
        std::vector<scalar> readValue)
        : MixedPatchField<scalar>(p, /*uniform=*/true, scalar(1), {}, /*velocitySign=*/false,
                                  /*freestream=*/false,
                                  readValue.size() == static_cast<std::size_t>(p.size)
                                      ? readValue
                                      : std::vector<scalar>(static_cast<std::size_t>(p.size), scalar(1))),
          p0_(p0),
          alphaName_(std::move(alphaName)),
          alphaMin_(alphaMin)
    {
        this->vf_.assign(static_cast<std::size_t>(p.size), scalar(0));
    }
    bool updateableSnGrad() const override { return true; }
    bool snGradEverSet() const override { return everUpdated_; }
    bool isPrghPermeableAlphaTotalPressure() const override { return true; }
    bool needsAlphaPatchValues() const override { return alphaName_ != "none"; }
    const std::string& alphaFieldName() const override { return alphaName_; }

    void updateFromAlphaValues(const std::vector<scalar>& alphap) override { alpha_ = alphap; }

    void updatePermeableTotalPressure(
        const std::vector<scalar>& rhop,
        const std::vector<scalar>& phip,
        const std::vector<vector>& Up,
        const std::vector<scalar>& ghp) override
    {
        const std::size_t n = static_cast<std::size_t>(this->patch_.size);
        const bool withAlpha = alphaName_ != "none";
        if (rhop.size() < n || phip.size() < n || Up.size() < n || ghp.size() < n || (withAlpha && alpha_.size() < n))
            throw std::runtime_error(
                "brae: prghPermeableAlphaTotalPressure on patch '" + this->patch_.name + "' needs rho, phi, "
                "U and gh on every face of the patch" + (withAlpha ? ", and the phase fraction" : "")
                + "; it was handed fewer.");
        std::vector<scalar> ref(n);
        std::vector<scalar> vf(n, scalar(0));
        for (std::size_t i = 0; i < n; ++i)
        {
            const scalar inflow = (phip[i] < scalar(0)) ? scalar(1) : scalar(0);
            const scalar magSqrU = Up[i].x*Up[i].x + Up[i].y*Up[i].y + Up[i].z*Up[i].z;
            ref[i] = p0_ - scalar(0.5)*rhop[i]*inflow*magSqrU - rhop[i]*ghp[i];
            if (withAlpha)
            {
                vf[i] = scalar(1) - ((alpha_[i] - alphaMin_ > scalar(0)) ? scalar(1) : scalar(0));
            }
        }
        this->setRefValues(std::move(ref));
        this->setValueFraction(std::move(vf));
    }
    void updateSnGrad(const std::vector<scalar>& g) override
    {
        // CONTROL BRAE_CONTROL_PRGH_PERMEABLE_GRADIENT_ZERO=1: refGrad left at the constructor's 0, the gradient
        // constrainPressure hands it dropped -- without `alpha` (valueFraction 0, .C:74-76) the whole of the condition
        static const bool gradientZero = std::getenv("BRAE_CONTROL_PRGH_PERMEABLE_GRADIENT_ZERO") != nullptr;
        this->setRefGrad(gradientZero ? std::vector<scalar>(g.size(), scalar(0)) : g);
        everUpdated_ = true;
    }

private:
    scalar p0_;
    std::string alphaName_;
    scalar alphaMin_;
    std::vector<scalar> alpha_;
    bool everUpdated_ = false;
};

// prghPressure, prghTotalPressure and alphaFixedPressure: a fixedValue whose updateCoeffs turns a pressure into p_rgh
// at the patch, from rho's patch values as they stand there:
//   prghPressure        p  - rho_p*((g & Cf) - ghRef)                                (prghPressureFvPatchScalarField.C:136-162)
//   prghTotalPressure   p0 - 0.5*rho_p*neg(phi_p)*magSqr(U_p) - rho_p*((g & Cf) - ghRef)
//                                                                                    (prghTotalPressureFvPatchScalarField.C:142-179)
//   alphaFixedPressure  p  - rho_p*(g & Cf), no ghRef                    (alphaFixedPressureFvPatchScalarField.C:133-148)
// ghRef is g & (cmptMag(g)/mag(g))*hRef (prghPressureFvPatchScalarField.C:152-157), the case's. The dictionary
// constructors read p (p0) as a scalarField and the `value`, or take p (p0) without one (prghPressure...C:59-65,
// prghTotalPressure...C:62-68, alphaFixedPressure...C:73-79), so the file's value stands until the first update, which
// the fvMatrix constructor runs at every p_rgh assembly (fvMatrix.C:396). The driver calls updatePrghPressure there.
// CONTROL BRAE_CONTROL_PRGH_GH_DROPPED=1: the rho*gh term left out (the rows' wrong forms fixedValue and totalPressure)
class PrghFixedPressurePatchField : public FixedValuePatchField<scalar>
{
public:
    enum class Form
    {
        Prgh,
        PrghTotal,
        AlphaFixed
    };

    PrghFixedPressurePatchField(
        const FvPatch& p,
        Form form,
        std::vector<scalar> pRef,
        std::vector<scalar> fileValue)
        : FixedValuePatchField<scalar>(
              p,
              false,
              scalar(0),
              fileValue.size() == static_cast<std::size_t>(p.size) ? fileValue : pRef),
          form_(form),
          p_(std::move(pRef))
    {
    }
    bool isPrghPressureFamily() const override { return true; }
    Form form() const { return form_; }

    void updatePrghPressure(
        const std::vector<scalar>& rhop,
        const std::vector<scalar>& phip,
        const std::vector<vector>& Up,
        const vector& g,
        scalar ghRef) override
    {
        static const bool ghDropped = std::getenv("BRAE_CONTROL_PRGH_GH_DROPPED") != nullptr;
        const std::size_t n = static_cast<std::size_t>(this->patch_.size);
        const bool total = form_ == Form::PrghTotal;
        if (rhop.size() < n || p_.size() < n || (total && (phip.size() < n || Up.size() < n)))
        {
            throw std::runtime_error("brae: p_rgh patch '" + this->patch_.name + "' needs rho's patch values"
                                     + std::string(total ? ", phi and U" : "") + " on every face; it was handed fewer.");
        }
        std::vector<scalar> v(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            const vector& c = this->patch_.Cf[i];
            const scalar gCf = g.x*c.x + g.y*c.y + g.z*c.z;
            const scalar gh = ghDropped ? scalar(0) : (form_ == Form::AlphaFixed ? gCf : gCf - ghRef);
            if (total)
            {
                const scalar inflow = (phip[i] < scalar(0)) ? scalar(1) : scalar(0);
                const scalar magSqrU = Up[i].x*Up[i].x + Up[i].y*Up[i].y + Up[i].z*Up[i].z;
                v[i] = p_[i] - scalar(0.5)*rhop[i]*inflow*magSqrU - rhop[i]*gh;
            }
            else
            {
                v[i] = p_[i] - rhop[i]*gh;
            }
        }
        this->setStoredValues(std::move(v));
    }

    // p (p0) is mapped with the field (prghPressureFvPatchScalarField.C:118-131 autoMap/rmap), and written (:165-171)
    std::vector<scalar> mappedP0() const override { return p_; }
    void setMappedP0(const std::vector<scalar>& v) override { p_ = v; }
    bool autoMapComplete() const override { return true; }
    void autoMap(const FvPatchFieldMapping& pm, const std::vector<scalar>& internal) override
    {
        FixedValuePatchField<scalar>::autoMap(pm, internal);
        mapFieldThrough(p_, pm, scalar(0));
    }

private:
    Form form_;
    std::vector<scalar> p_;
};

// phaseHydrostaticPressure (OF phaseHydrostaticPressureFvPatchScalarField): a mixed condition whose updateCoeffs sets
//     valueFraction = clamp(alpha_p, 0, 1)
//     refValue      = pRefValue + rho*((g & Cf) - (g & pRefPoint))
// (.C:130-153), alpha the field its `phaseFraction` names (default `alpha`, .C:66), its stored patch values, and rho
// the condition's own constant. The dictionary constructor sets refValue to pRefValue, refGrad 0 and valueFraction 0,
// and the value is the file's or, without one, refValue (.C:71-81). The driver tells it the phase fraction
// (pushAlphaToPatches) and calls updatePrghPressure at every p_rgh assembly, where the fvMatrix constructor runs
// updateCoeffs (fvMatrix.C:396).
// CONTROL BRAE_CONTROL_PHASE_HYDROSTATIC_FRACTION_ZERO=1: valueFraction left at 0, zeroGradient everywhere (the
// row's wrong form)
class PhaseHydrostaticPressurePatchField : public MixedPatchField<scalar>
{
public:
    PhaseHydrostaticPressurePatchField(
        const FvPatch& p,
        std::string phaseFraction,
        scalar rho,
        scalar pRefValue,
        const vector& pRefPoint,
        std::vector<scalar> fileValue)
        : MixedPatchField<scalar>(
              p,
              true,
              pRefValue,
              {},
              false,
              false,
              fileValue.size() == static_cast<std::size_t>(p.size)
                  ? fileValue
                  : std::vector<scalar>(static_cast<std::size_t>(p.size), pRefValue)),
          phaseFraction_(std::move(phaseFraction)),
          rho_(rho),
          pRefValue_(pRefValue),
          pRefPoint_(pRefPoint)
    {
        // refGrad 0 is MixedPatchField's empty refGrad_
        this->seedValueFraction(scalar(0));
    }
    bool isPrghPressureFamily() const override { return true; }
    bool needsAlphaPatchValues() const override { return true; }
    const std::string& alphaFieldName() const override { return phaseFraction_; }
    void updateFromAlphaValues(const std::vector<scalar>& alphap) override { alpha_ = alphap; }

    void updatePrghPressure(
        const std::vector<scalar>&,
        const std::vector<scalar>&,
        const std::vector<vector>&,
        const vector& g,
        scalar) override
    {
        static const bool fractionZero = std::getenv("BRAE_CONTROL_PHASE_HYDROSTATIC_FRACTION_ZERO") != nullptr;
        const std::size_t n = static_cast<std::size_t>(this->patch_.size);
        if (alpha_.size() < n)
        {
            throw std::runtime_error("brae: phaseHydrostaticPressure on patch '" + this->patch_.name + "' needs the "
                                     "phase fraction `" + phaseFraction_ + "` on every face; it was told fewer.");
        }
        const scalar gRef = g.x*pRefPoint_.x + g.y*pRefPoint_.y + g.z*pRefPoint_.z;
        std::vector<scalar> vf(n);
        std::vector<scalar> ref(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            const vector& c = this->patch_.Cf[i];
            const scalar gCf = g.x*c.x + g.y*c.y + g.z*c.z;
            vf[i] = fractionZero ? scalar(0) : std::fmin(std::fmax(alpha_[i], scalar(0)), scalar(1));
            ref[i] = pRefValue_ + rho_*(gCf - gRef);
        }
        this->setValueFraction(std::move(vf));
        this->setRefValues(std::move(ref));
    }
    const std::string& phaseFraction() const { return phaseFraction_; }
    scalar rho() const { return rho_; }
    scalar pRefValue() const { return pRefValue_; }
    const vector& pRefPoint() const { return pRefPoint_; }

    // OpenFOAM maps the mixed coefficients only (phaseHydrostaticPressureFvPatchScalarField.C has no autoMap); alpha_
    // stands in for the lookup its updateCoeffs makes, so it is mapped with the faces
    void autoMap(const FvPatchFieldMapping& pm, const std::vector<scalar>& internal) override
    {
        MixedPatchField<scalar>::autoMap(pm, internal);
        if (!alpha_.empty())
        {
            mapFieldThrough(alpha_, pm, scalar(0));
        }
    }

private:
    std::string phaseFraction_;
    scalar rho_;
    scalar pRefValue_;
    vector pRefPoint_;
    std::vector<scalar> alpha_;
};

// interstitialInletVelocity (OF interstitialInletVelocityFvPatchVectorField): a fixedValue whose updateCoeffs sets
// inletVelocity/alpha_p, alpha the field its `alpha` names (default `alpha`, .C:75), its stored patch values
// (.C:131-142). The dictionary constructor reads the `value` (fixedValueFvPatchVectorField(p, iF, dict), .C:72), so
// the file's value stands until U's first updateCoeffs, the momentum assembly (fvMatrix.C:396), and createPhi's flux
// reads it. The driver calls updateFromAlphaPatch at every momentum assembly; U.correctBoundaryConditions() in between
// finds the phase fraction unchanged, so the stored value is OpenFOAM's there too.
// CONTROL BRAE_CONTROL_INTERSTITIAL_UNDIVIDED=1: inletVelocity, the division left out (the row's wrong form)
class InterstitialInletVelocityPatchField : public FixedValuePatchField<vector>
{
public:
    InterstitialInletVelocityPatchField(
        const FvPatch& p,
        std::vector<vector> inletVelocity,
        std::string alphaName,
        std::vector<vector> fileValue)
        : FixedValuePatchField<vector>(p, false, vector{}, std::move(fileValue)),
          inletVelocity_(std::move(inletVelocity)),
          alphaName_(std::move(alphaName))
    {
    }
    bool isInterstitialInletVelocity() const override { return true; }
    const std::string& alphaFieldName() const override { return alphaName_; }
    const std::vector<vector>& inletVelocity() const { return inletVelocity_; }

    void updateFromAlphaPatch(
        const std::vector<scalar>& alphap,
        scalar) override
    {
        static const bool undivided = std::getenv("BRAE_CONTROL_INTERSTITIAL_UNDIVIDED") != nullptr;
        const std::size_t n = static_cast<std::size_t>(this->patch_.size);
        if (alphap.size() < n || inletVelocity_.size() < n)
        {
            throw std::runtime_error("brae: interstitialInletVelocity on patch '" + this->patch_.name + "' needs the "
                                     "phase fraction `" + alphaName_ + "` on every face; it was given fewer.");
        }
        std::vector<vector> v(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            const vector& u = inletVelocity_[i];
            const scalar a = undivided ? scalar(1) : alphap[i];
            v[i] = vector{u.x/a, u.y/a, u.z/a};
        }
        this->setStoredValues(std::move(v));
    }

    // inletVelocity is mapped with the field (.C:105-125 autoMap/rmap)
    bool autoMapComplete() const override { return true; }
    void autoMap(const FvPatchFieldMapping& pm, const std::vector<vector>& internal) override
    {
        FixedValuePatchField<vector>::autoMap(pm, internal);
        mapFieldThrough(inletVelocity_, pm, vector{});
    }

private:
    std::vector<vector> inletVelocity_;
    std::string alphaName_;
};

