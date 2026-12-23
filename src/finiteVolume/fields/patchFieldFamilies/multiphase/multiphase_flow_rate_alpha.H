// fv_patch_field.cuh, family multiphase:
//     variableHeightFlowRate(InletVelocity), outletPhaseMeanVelocity, permeableAlphaPressureInletOutletVelocity
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// variableHeightFlowRate (OF variableHeightFlowRateFvPatchScalarField): the phase fraction at an inlet
// whose water level is free to move. A mixed condition, refGrad 0, that updateCoeffs rebuilds per face from
// the flux and the face CELL (variableHeightFlowRateFvPatchField.C:125-164):
//     phi < -SMALL   valueFraction 1, refValue = 0 where alpha_c < lowerBound, 1 where > upperBound,
//                    else alpha_c itself -- inflow carries in what the cell already holds, clipped
//     otherwise      valueFraction 0, refValue 0 -- zeroGradient
// It does NOT override assignable() (mixed: false). The dictionary constructor keeps the file's `value` or
// extrapolates the cell when there is none (:84-88), and seeds refValue, refGrad and valueFraction at 0.
// brae's patches cannot look the flux or the cell up: the flux arrives through updateFromFlux and the
// cell through evaluate(), which is where OpenFOAM's evaluate runs updateCoeffs too.
class VariableHeightFlowRatePatchField : public MixedPatchField<scalar>
{
public:
    // THE TOLD STATE IS MAPPED, and that is what makes this class complete. The three told-state patches
    // (this one, permeable-alpha U and prghPermeableAlpha p) each hold per-face values brae is HANDED
    // rather than able to look up, and each used to refuse a mesh change by name because a short one made
    // rebuild() return, leaving the mapped refValue and valueFraction of the PREVIOUS mesh standing under
    // this condition's own name.
    //
    // OpenFOAM has nothing to map here -- variableHeightFlowRateFvPatchField overrides no autoMap, because
    // its updateCoeffs LOOKS the flux and the cell up on the spot (.C:128-165) and so always has the new
    // mesh's. brae's equivalent is to map the told flux through the SAME addressing the phi field's own
    // patch arrays go through (mapSurfaceField, dynamic_refine_fv_mesh_cpp.cu:2119-2129: a direct copy with
    // a zero on an unmapped face), which is mapFieldThrough face for face, and to RECOMPUTE pif_ from the
    // `internal` handed here, which is already the new mapped cell field.
    //
    // A CLEAR WOULD BE WORSE THAN A MAP, not safer: it trips rebuild()'s own length guard and freezes the
    // mapped coefficients until the next push, which the driver does not guarantee before the next alpha
    // equation (the post-change pushFluxToPatches sits inside `if (f.correctPhi && !skipCorrectPhi)`).
    //
    // COARSENING was the direction nothing guarded: every guard is `size() < n`, so a SHRINKING patch left
    // a long stale vector that passed and decided refValue per face at old face indices with no diagnostic.
    bool autoMapComplete() const override { return true; }
    void autoMap(const FvPatchFieldMapping& pm, const std::vector<scalar>& internal) override
    {
        MixedPatchField<scalar>::autoMap(pm, internal);
        mapFieldThrough(phi_, pm, scalar(0));
        pif_ = this->patchInternalField(internal);
        // NO rebuild() HERE. OpenFOAM's post-map state is the MAPPED refValue and valueFraction -- its
        // updateCoeffs runs at the next assembly, on the flux as it is THEN. Recomputing here would make
        // brae's mapped state differ from OpenFOAM's in exactly the window a mapper gate reads.
    }

    VariableHeightFlowRatePatchField(
        const FvPatch& p,
        scalar lowerBound,
        scalar upperBound,
        std::vector<scalar> readValue)
        : MixedPatchField<scalar>(p, /*uniform=*/false, scalar(0),
                                  std::vector<scalar>(static_cast<std::size_t>(p.size), scalar(0)),
                                  /*velocitySign=*/true, /*freestream=*/false, readValue),
          lowerBound_(lowerBound),
          upperBound_(upperBound),
          extrapolatePending_(readValue.size() != static_cast<std::size_t>(p.size))
    {
        this->vf_.assign(static_cast<std::size_t>(p.size), scalar(0));
    }
    bool isVariableHeightFlowRate() const override { return true; }

    void updateFromFlux(const std::vector<scalar>& phip) override
    {
        phi_ = phip;
        rebuild();
    }
    // the first evaluate with cells may only extrapolate (a `value`-less entry); from the next on it repeats
    bool evaluateRepeats() const override { return !extrapolatePending_; }
    void evaluate(const std::vector<scalar>& internal) override
    {
        if (!internal.empty())
        {
            pif_ = this->patchInternalField(internal);
            if (extrapolatePending_)
            {
                // extrapolateInternal() for a `value`-less entry, at the first evaluate that has the cells
                extrapolatePending_ = false;
                if (!this->valueFractionComputed())
                {
                    this->value_ = pif_;
                    return;
                }
            }
            rebuild();
        }
        MixedPatchField<scalar>::evaluate(internal);
    }

private:
    // updateCoeffs. SMALL is OpenFOAM's 1e-15 for a double scalar.
    void rebuild()
    {
        const std::size_t n = static_cast<std::size_t>(this->patch_.size);
        if (phi_.size() < n || pif_.size() < n) return;
        std::vector<scalar> ref(n, scalar(0));
        std::vector<scalar> vf(n, scalar(0));
        for (std::size_t i = 0; i < n; ++i)
        {
            if (!(phi_[i] < scalar(-1e-15))) continue;
            const scalar a = pif_[i];
            ref[i] = (a < lowerBound_) ? scalar(0) : ((a > upperBound_) ? scalar(1) : a);
            vf[i] = scalar(1);
        }
        this->setRefValues(std::move(ref));
        this->setValueFraction(std::move(vf));
    }

    scalar lowerBound_;
    scalar upperBound_;
    bool extrapolatePending_;
    std::vector<scalar> phi_;
    std::vector<scalar> pif_;
};

// variableHeightFlowRateInletVelocity (OF ...InletVelocityFvPatchVectorField): a fixedValue that
// updateCoeffs rebuilds from the phase field's values ON THIS PATCH, clipped to [0, 1]
// (variableHeightFlowRateInletVelocityFvPatchVectorField.C:103-139):
//     avgU = -flowRate(t)/gSum(magSf*alpha_p),   U_p = n*avgU*alpha_p
// so the prescribed VOLUME rate of water enters through the wet part of the inlet only, whatever height
// that is. The constructor is fixedValue's: the file's `value`, mandatory, stands until the first
// updateCoeffs. brae's patch cannot look alpha up; the driver hands it over where OpenFOAM's updateCoeffs
// runs, the momentum assembly.
// outletPhaseMeanVelocity (outletPhaseMeanVelocityFvPatchVectorField.C:130-163): a mixed U condition that
// holds the outflow's PHASE-MEAN normal speed at Umean. Its updateCoeffs clips the named phase field's
// stored patch values to [0, 1], forms Uzgmean = gSum(alpha*(Sf & Uzg))/gSum(alpha*magSf) from the face
// cells Uzg AS THEY STAND, and sets ONE valueFraction for the patch:
//     Uzgmean >= Umean:  refValue = 0,                    valueFraction = 1 - Umean/Uzgmean
//     otherwise:         refValue = (Umean + Uzgmean)*nf, valueFraction = 1 - Uzgmean/Umean
// then mixed's evaluate blends. Everything else is mixed's: fixesValue true, assignable false, operator=
// empty. autoMap: TRUE from ExtrapolatedValuePatchField -- refValue and valueFraction are rebuilt at every
// updateCoeffs from the fields, and the read value is mapped as the base maps it.
class OutletPhaseMeanVelocityPatchField : public MixedPatchField<vector>
{
public:
    OutletPhaseMeanVelocityPatchField(
        const FvPatch& p,
        scalar Umean,
        std::string alphaName,
        std::vector<vector> readValue)
        : MixedPatchField<vector>(p, true, vector{0, 0, 0}, {}, /*velocitySign=*/false, /*freestream=*/false,
                                  std::move(readValue)),
          Umean_(Umean),
          alphaName_(std::move(alphaName))
    {
        // outletPhaseMeanVelocityFvPatchVectorField.C, dictionary constructor: refValue 0, refGrad 0,
        // valueFraction 0 -- so snGrad() is 0 until the first updateCoeffs. MixedPatchField seeds 0.5.
        // MEASURED on RAS/DTCHull with `cache { grad(U); }`: kOmegaSST's validate forms grad(U) before that
        // update, gaussGrad's boundary correction takes this snGrad(), and the first UEqn reuses the
        // field; with 0.5 the outlet's boundary gradient was 1.7 off and p_rgh 5.5e-06, k 2.7e-02 against
        // OpenFOAM at the first step. Uncached, nothing reads the coefficients before the update.
        this->seedValueFraction(scalar(0));
    }
    bool isOutletPhaseMeanVelocity() const override { return true; }
    const std::string& alphaFieldName() const override { return alphaName_; }

    void updatePhaseMean(
        const std::vector<scalar>& alphaPatch,
        const std::vector<vector>& internal,
        const std::vector<vector>& Sf,
        const std::vector<scalar>& magSf) override
    {
        const label n = this->patch_.size;
        if (n == 0) return;
        if (alphaPatch.size() != static_cast<std::size_t>(n))
            throw std::runtime_error(
                "brae: outletPhaseMeanVelocity on patch " + this->patch_.name + ": the phase field `"
                + alphaName_ + "` has no values on this patch.");
        const std::vector<vector> Uzg = this->patchInternalField(internal);
        // gSum in face order, of alphap*(Sf & Uzg) and alphap*magSf; alphap = min(max(alpha, 0), 1)
        scalar sumFlux = 0;
        scalar sumArea = 0;
        for (label i = 0; i < n; ++i)
        {
            const std::size_t fi = static_cast<std::size_t>(this->patch_.start + i);
            scalar a = alphaPatch[static_cast<std::size_t>(i)];
            a = (a > scalar(0)) ? a : scalar(0);
            a = (a < scalar(1)) ? a : scalar(1);
            const vector& S = Sf[fi];
            const vector& u = Uzg[static_cast<std::size_t>(i)];
            sumFlux += a*(S.x*u.x + S.y*u.y + S.z*u.z);
            sumArea += a*magSf[fi];
        }
        if (!(sumArea > scalar(0)))
            throw std::runtime_error(
                "brae: outletPhaseMeanVelocity on patch " + this->patch_.name + ": no `" + alphaName_ + "` on "
                "the patch, so gSum(alpha*magSf) is 0 and OpenFOAM's phase mean is 0/0; refusing.");
        const scalar Uzgmean = sumFlux/sumArea;
        std::vector<vector> ref(static_cast<std::size_t>(n), vector{0, 0, 0});
        scalar vf;
        if (Uzgmean >= Umean_)
        {
            vf = 1.0 - Umean_/Uzgmean;
        }
        else
        {
            vf = 1.0 - Uzgmean/Umean_;
            const scalar s = Umean_ + Uzgmean;
            for (label i = 0; i < n; ++i)
            {
                // patch().nf() is Sf()/magSf(), formed here from the same arrays
                const std::size_t fi = static_cast<std::size_t>(this->patch_.start + i);
                const vector nf{Sf[fi].x/magSf[fi], Sf[fi].y/magSf[fi], Sf[fi].z/magSf[fi]};
                ref[static_cast<std::size_t>(i)] = vector{s*nf.x, s*nf.y, s*nf.z};
            }
        }
        if (!std::isfinite(vf))
            throw std::runtime_error(
                "brae: outletPhaseMeanVelocity on patch " + this->patch_.name + ": the valueFraction is not "
                "finite (Umean " + std::to_string(Umean_) + ", phase mean " + std::to_string(Uzgmean) + ").");
        this->setRefValues(std::move(ref));
        this->setValueFraction(std::vector<scalar>(static_cast<std::size_t>(n), vf));
    }

private:
    scalar      Umean_;
    std::string alphaName_;
};

class VariableHeightFlowRateInletVelocityPatchField : public FixedValuePatchField<vector>
{
public:
    // autoMap: TRUE from FixedValuePatchField, correctly -- and note the contrast with the SCALAR patch of
    // nearly the same name above, which needed its own map. This one DISCARDS the alpha it is handed (it is
    // a by-value argument, and a short one throws) and rebuilds the whole profile at every assembly;
    // the scalar one STORES its flux, which is what had to be mapped.
    VariableHeightFlowRateInletVelocityPatchField(
        const FvPatch& p,
        Function1 flowRate,
        std::string alphaName,
        bool valueUniform,
        const vector& uniformValue,
        const std::vector<vector>& values)
        : FixedValuePatchField<vector>(p, valueUniform, uniformValue, values),
          flowRate_(std::move(flowRate)),
          alphaName_(std::move(alphaName))
    {}
    bool isVariableHeightFlowRateInlet() const override { return true; }
    const std::string& alphaFieldName() const override { return alphaName_; }

    void updateFromAlphaPatch(
        const std::vector<scalar>& alphap,
        scalar time) override
    {
        const label n = this->patch_.size;
        if (n == 0) return;
        if (alphap.size() < static_cast<std::size_t>(n))
            throw std::runtime_error(
                std::string("variableHeightFlowRateInletVelocity on patch '") + this->patch_.name
                + "': needs the phase fraction on every face of the patch, and was given fewer.");
        if (!flowRate_.isConstant() && time != time)
            throw std::runtime_error(
                std::string("variableHeightFlowRateInletVelocity on patch '") + this->patch_.name
                + "': the flow rate is a function of time and the caller supplied no time.");
        std::vector<scalar> a(static_cast<std::size_t>(n));
        scalar wetArea = 0;
        for (label i = 0; i < n; ++i)
        {
            a[i] = std::fmin(std::fmax(alphap[i], scalar(0)), scalar(1));
            wetArea += this->patch_.magSf[i] * a[i];
        }
        // OpenFOAM divides whatever the sum is; a dry inlet is a division by zero there and a refusal here
        if (!(wetArea > scalar(0)))
            throw std::runtime_error(
                std::string("variableHeightFlowRateInletVelocity on patch '") + this->patch_.name
                + "': gSum(magSf*alpha) is not positive -- the inlet holds no water to carry the flow rate.");
        const scalar avgU = -flowRate_.value(flowRate_.isConstant() ? scalar(0) : time) / wetArea;
        std::vector<vector> v(static_cast<std::size_t>(n));
        for (label i = 0; i < n; ++i)
        {
            v[i] = this->patch_.nf[i] * (avgU * a[i]);
        }
        this->setStoredValues(std::move(v));
    }

private:
    Function1 flowRate_;
    std::string alphaName_;
};

// permeableAlphaPressureInletOutletVelocity (OF pressurePermeableAlphaInletOutletVelocityFvPatchVectorField,
// whose TypeName is the name above): a wall that is a WALL where it is wet and OPEN where it is dry. A
// mixed condition with a SCALAR valueFraction, refGrad 0 (.C:127-178):
//     refValue      = (phi/magSf)*n
//     valueFraction = neg(phi)
//     with `alpha`: valueFraction = max(pos(alpha_p - alphaMin), valueFraction), and refValue = 0 on
//                   every face where that is 1
// so a wet face, and any face the flux ENTERS through, holds U = 0, and a dry face the flux leaves
// through is zeroGradient. pos is STRICT in this OpenFOAM (Scalar.H:243, s > 0). The dictionary
// constructor reads `value` (mandatory) and seeds refValue 0, refGrad 0, valueFraction 1 (.C:86-90).
// assignable() is TRUE (.H:185), overriding mixed. phi is the VOLUMETRIC flux here; a mass flux would
// divide by rho and is refused where the patch is built.
// NOT PORTED: operator=(pvf), which stores lerp(pvf, n*(n & pvf), valueFraction) (.C:199-207). The one
// assignment interFoam makes to U is followed at once by U.correctBoundaryConditions() (pEqn.H:58-59),
// which replaces what it stored; the wall's U agrees with the `value` OpenFOAM writes to 1e-13.
class PermeableAlphaPressureInletOutletVelocityPatchField : public MixedPatchField<vector>
{
public:
    // THE TOLD STATE IS MAPPED -- see the note on variableHeightFlowRate above, which this follows. Both
    // the flux and the phase fraction go through the mapper the fields they came from go through: phi's
    // patch arrays by mapSurfaceField and alpha1's patch field by this same FvPatchFieldMapping, in the
    // scalar loop that runs BEFORE this vector one (dynamic_refine_fv_mesh_cpp.cu:2089-2113).
    //
    // OpenFOAM's pressurePermeableAlphaInletOutletVelocity overrides no autoMap either: its members are
    // four words and scalars (.H:107-116) and its updateCoeffs looks phi and alpha up every call
    // (.C:135,163-165). mixedFvPatchField::autoMap (mixedFvPatchField.C:198-209) is all it inherits.
    //
    // correctUphiBCs DOES NOT COVER THIS PATCH, so it is not re-told before the change is seen: it skips
    // `!Up.fixesValue()` (inter_correct_phi_cpp.cu:114) and a mixed field fixes no value.
    bool autoMapComplete() const override { return true; }
    void autoMap(const FvPatchFieldMapping& pm, const std::vector<vector>& internal) override
    {
        MixedPatchField<vector>::autoMap(pm, internal);
        mapFieldThrough(phi_, pm, scalar(0));
        if (!alpha_.empty()) mapFieldThrough(alpha_, pm, scalar(0));
        if (!rho_.empty())
        {
            mapFieldThrough(rho_, pm, scalar(0));
        }
        // NO rebuild() HERE, for the reason given on variableHeightFlowRate: OpenFOAM's post-map
        // coefficients are the mapped ones, and its updateCoeffs runs at the next assembly.
    }

    // OpenFOAM OVERRIDES operator= here too, so this does not inherit mixed's false
    // (pressurePermeableAlphaInletOutletVelocityFvPatchVectorField.C): the assigned value is
    // lerp(rhs, n*(n & rhs), valueFraction()) -- the normal component alone where the fraction is 1.
    bool ofAssignmentWritesValue() const override { return true; }
    PermeableAlphaPressureInletOutletVelocityPatchField(
        const FvPatch& p,
        std::string alphaName,
        scalar alphaMin,
        std::vector<vector> readValue)
        : MixedPatchField<vector>(p, /*uniform=*/false, vector{0, 0, 0},
                                  std::vector<vector>(static_cast<std::size_t>(p.size), vector{0, 0, 0}),
                                  /*velocitySign=*/true, /*freestream=*/false, readValue),
          alphaName_(std::move(alphaName)),
          alphaMin_(alphaMin)
    {
        this->vf_.assign(static_cast<std::size_t>(p.size), scalar(1));
    }
    bool assignable() const override { return true; }
    bool needsAlphaPatchValues() const override { return alphaName_ != "none"; }
    const std::string& alphaFieldName() const override { return alphaName_; }

    void updateFromFlux(const std::vector<scalar>& phip) override
    {
        phi_ = phip;
        rebuild();
    }
    void updateFromAlphaValues(const std::vector<scalar>& alphap) override
    {
        alpha_ = alphap;
        rebuild();
    }
    // The MASS-flux form, for a solver whose phi is one (rhoCentralFoam): refValue (phi/(rho*magSf))*n with rho's
    // PATCH field as the solver holds it at this update (the .C's dimMass/dimTime branch, :142-147). Not reached
    // through updateFromFlux, which interFoam calls with its volumetric flux, nor through updateFromDensity, which
    // interFoam calls on every U patch for flowRateInletVelocity; the caller names this class.
    void updateFromMassFlux(
        const std::vector<scalar>& phip,
        const std::vector<scalar>& rhop)
    {
        if (rhop.size() != phip.size())
        {
            throw std::runtime_error("brae: permeableAlphaPressureInletOutletVelocity on patch " + this->patch_.name
                                     + ": the mass flux and rho's patch values are not one per face each.");
        }
        rho_ = rhop;
        phi_ = phip;
        rebuild();
    }

private:
    void rebuild()
    {
        const std::size_t n = static_cast<std::size_t>(this->patch_.size);
        const bool withAlpha = alphaName_ != "none";
        if (phi_.size() < n || (withAlpha && alpha_.size() < n)) return;
        // CONTROL BRAE_CONTROL_PERMEABLE_RHO_DROPPED=1: a mass flux taken as the volumetric one, phi/magSf (the
        // .C's dimVolume/dimTime branch on the wrong flux) -- the one difference of the mass form
        static const bool rhoDropped = std::getenv("BRAE_CONTROL_PERMEABLE_RHO_DROPPED") != nullptr;
        const bool massFlux = !rho_.empty() && !rhoDropped;
        std::vector<vector> ref(n, vector{0, 0, 0});
        std::vector<scalar> vf(n, scalar(0));
        for (std::size_t i = 0; i < n; ++i)
        {
            const label f = static_cast<label>(i);
            const scalar un = massFlux ? phi_[i] / (rho_[i] * this->patch_.magSf[f]) : phi_[i] / this->patch_.magSf[f];
            ref[i] = this->patch_.nf[f] * un;
            vf[i] = (phi_[i] < scalar(0)) ? scalar(1) : scalar(0);
            if (withAlpha)
            {
                const scalar cut = (alpha_[i] - alphaMin_ > scalar(0)) ? scalar(1) : scalar(0);
                vf[i] = std::fmax(cut, vf[i]);
                if (vf[i] == scalar(1))
                {
                    ref[i] = vector{0, 0, 0};
                }
            }
        }
        this->setRefValues(std::move(ref));
        this->setValueFraction(std::move(vf));
    }

    std::string alphaName_;
    scalar alphaMin_;
    std::vector<scalar> phi_;
    std::vector<scalar> alpha_;
    // rho's patch values of the mass-flux form (updateFromMassFlux); empty under a volumetric flux
    std::vector<scalar> rho_;
};

