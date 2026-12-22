// fv_patch_field.cuh, family velocityInlets:
//     the flow-rate outlets' scaled profile, and the geometric inlets (swirl, cylindrical, swirlFlowRate)
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// THE FLOW-RATE OUTLETS, AND flowRateInletVelocity's EXTRAPOLATED PROFILE: the cells' velocity, its normal component
// clipped to the patch's direction of flow and scaled to a flow rate -- or shifted, where the clipped profile carries half
// the rate or less -- its tangential component kept:
//   flowRateOutletVelocity         nUp = max(n & U_c, 0), the rate volumetricFlowRate|massFlowRate
//                                  (flowRateOutletVelocityFvPatchVectorField.C:143-182)
//   matchedFlowRateOutletVelocity  the same, the rate -gSum(rho_in*(Sf_in & U_in)) on the inletPatch's stored values
//                                  (matchedFlowRateOutletVelocityFvPatchVectorField.C:125-185)
//   flowRateInletVelocity with extrapolateProfile true
//                                  nUp = min(n & U_c, 0), the estimate and the shift negated
//                                  (flowRateInletVelocityFvPatchVectorField.C:162-191)
// with every sum weighted by rho_b under a mass rate: the registered rho's patch values, else the condition's constant
// rhoOutlet|rhoInlet (flowRateOutletVelocityFvPatchVectorField.C:192-217, flowRateInletVelocity...C:208-233). Each is a
// fixedValue whose updateCoeffs ends in operator==, carried as a mixed field of valueFraction 1 (fixedValue's four
// coefficients); none overrides assignable() or operator=, so constrainHbyA puts U_b on HbyA's faces and an assignment
// leaves the value. The value is read (MUST_READ for the rows brae takes: without one OpenFOAM evaluates from the cells at
// construction, which brae refuses) and stands until the first updateCoeffs, the momentum assembly. The driver hands the
// update its inputs: the cells' velocity, rho_b, and the matched outlet's rate (updateFromCells).
enum class ScaledProfileKind : int
{
    Outlet = 1,
    MatchedOutlet = 2,
    InletExtrapolated = 3
};

class ScaledProfileVelocityPatchField : public MixedPatchField<vector>
{
public:
    ScaledProfileVelocityPatchField(
        const FvPatch& p,
        ScaledProfileKind kind,
        scalar rate,
        bool mass,
        scalar rhoFallback,
        std::string inletPatch,
        std::vector<vector> readValue)
        : MixedPatchField<vector>(p, /*uniform=*/false, vector{0, 0, 0}, readValue,
                                  /*velocitySign=*/true, /*freestream=*/false, readValue),
          kind_(kind),
          rate_(rate),
          mass_(mass),
          rhoFallback_(rhoFallback),
          inletPatch_(std::move(inletPatch))
    {
        this->vf_.assign(static_cast<std::size_t>(p.size), scalar(1));
    }
    bool autoMapComplete() const override { return true; }
    ScaledProfileKind kind() const { return kind_; }
    // the outlet's and the extrapolated inlet's rate (a constant Function1: the factory takes no other)
    scalar rate() const { return rate_; }
    // a mass rate, its sums weighted by rho_b
    bool mass() const { return mass_; }
    // rhoOutlet|rhoInlet, the density where no rho is registered; negative where the case gave none
    scalar rhoFallback() const { return rhoFallback_; }
    // the registered field a mass rate is weighted by, `rho` unless the entry names one the driver carries
    // (flowRateDensity)
    const std::string& densityField() const { return densityField_; }
    void setDensityField(const std::string& name) { densityField_ = name; }
    const std::string& inletPatch() const { return inletPatch_; }
    // the clipping direction: +1 an outlet's outflow, -1 the inlet's inflow
    scalar sign() const { return kind_ == ScaledProfileKind::InletExtrapolated ? scalar(-1) : scalar(1); }

    // updateCoeffs. `pif` the patch's cells' velocity; `rhoB` the registered rho's patch values, EMPTY where no rho is
    // registered; `rate` the rate this update matches (the matched outlet's from its inlet patch, rate() otherwise).
    // CONTROL BRAE_CONTROL_SCALED_PROFILE_U_FROZEN=1: never rebuilt, the file's value for the whole run
    void updateFromCells(
        const std::vector<vector>& pif,
        const std::vector<scalar>& rhoB,
        scalar rate)
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_SCALED_PROFILE_U_FROZEN") != nullptr;
        if (frozen)
        {
            return;
        }
        const std::size_t n = static_cast<std::size_t>(this->patch_.size);
        if (pif.size() != n || (mass_ && !rhoB.empty() && rhoB.size() != n))
        {
            throw std::runtime_error("brae: a flow-rate velocity patch was handed cell or density values of the wrong "
                                     "size");
        }
        std::vector<scalar> rho(n, scalar(1));
        if (mass_)
        {
            for (std::size_t i = 0; i < n; ++i)
            {
                rho[i] = rhoB.empty() ? rhoFallback_ : rhoB[i];
            }
        }
        const scalar s = sign();
        std::vector<vector> Up(n);
        std::vector<scalar> nUp(n);
        scalar estimated = 0;
        scalar rhoArea = 0;
        for (std::size_t i = 0; i < n; ++i)
        {
            const label f = static_cast<label>(i);
            const vector nf = this->patch_.nf[f];
            const scalar un = nf.x*pif[i].x + nf.y*pif[i].y + nf.z*pif[i].z;
            Up[i] = pif[i] - nf*un;
            nUp[i] = s > 0 ? std::max(un, scalar(0)) : std::min(un, scalar(0));
            estimated += rho[i]*(this->patch_.magSf[f]*nUp[i]);
            rhoArea += rho[i]*this->patch_.magSf[f];
        }
        estimated = s*estimated;
        for (std::size_t i = 0; i < n; ++i)
        {
            if (estimated > scalar(0.5)*rate)
            {
                nUp[i] *= (std::abs(rate)/std::abs(estimated));
            }
            else
            {
                nUp[i] += s*((rate - estimated)/rhoArea);
            }
            Up[i] = Up[i] + this->patch_.nf[static_cast<label>(i)]*nUp[i];
        }
        this->value_ = Up;
        this->setRefValues(std::move(Up));
    }

private:
    ScaledProfileKind kind_;
    scalar rate_;
    bool mass_;
    scalar rhoFallback_;
    std::string inletPatch_;
    std::string densityField_ = "rho";
};

// THE GEOMETRIC VELOCITY INLETS: a fixedValue formed from the faces' positions about an axis.
//   swirlInletVelocity          axial(r)*axisHat + radial(r)*rHat + tangential(r)*(axisHat ^ rHat), the Function1s of
//                               the radius r in the plane of rotation (swirlInletVelocityFvPatchVectorField.C:124-151)
//   cylindricalInletVelocity    ((omega*axisHat) ^ d) + axisHat*axial + radial*d/|d|, d the face centre's offset from
//                               the axis, omega = rpm*pi/30 (cylindricalInletVelocityFvPatchVectorField.C:125-150)
//   swirlFlowRateInletVelocity  (axisHat ^ omega*(Cf - origin)) + n*(-flowRate/gSum(magSf)) under a volumetric flux
//                               (swirlFlowRateInletVelocityFvPatchVectorField.C:145-198); origin and axis default to the
//                               patch's area-weighted centre and -gSum(Sf)/gSum(magSf) (.C:56-88)
// cylindrical's and swirlFlowRate's Function1s are of TIME (.C:135, :156); brae takes them constant only, which the
// factory enforces, so the formed value is the same at every update. swirlInlet's are of the radius alone. Each reads
// its `value` (fixedValueFvPatchField's dictionary constructor, MUST_READ), and OpenFOAM keeps it until the first
// updateCoeffs: the start-value mechanism of uniformNormalFixedValue (startFromValue below) carries that.
enum class GeometricInletKind : int
{
    Swirl = 1,
    Cylindrical = 2,
    SwirlFlowRate = 3
};

class GeometricInletVelocityPatchField : public FixedValuePatchField<vector>
{
public:
    GeometricInletVelocityPatchField(
        const FvPatch& p,
        GeometricInletKind kind,
        vector origin,
        vector axis,
        std::map<std::string, Function1> f1,
        std::vector<vector> readValue)
        : FixedValuePatchField<vector>(p, false, vector{}, form(p, kind, origin, axis, f1)),
          kind_(kind),
          origin_(origin),
          axis_(axis),
          f1_(std::move(f1)),
          startValue_(std::move(readValue))
    {
    }

    // updateCoeffs' value at every evaluate; setStoredValues evaluates, which lands back here.
    // CONTROL BRAE_CONTROL_GEOMETRIC_INLET_UNFORMED=1: the file's `value` for the whole run, the profile never formed
    void evaluate(const std::vector<vector>& internal) override
    {
        if (storing_)
        {
            FixedValuePatchField<vector>::evaluate(internal);
            return;
        }
        static const bool unformed = std::getenv("BRAE_CONTROL_GEOMETRIC_INLET_UNFORMED") != nullptr;
        storing_ = true;
        this->setStoredValues(unformed ? startValue_ : form(this->patch_, kind_, origin_, axis_, f1_));
        storing_ = false;
        startPending_ = false;
    }
    // CONTROL BRAE_CONTROL_START_VALUE_EVALUATED=1: the formed value from the start (uniformNormalFixedValue's control)
    void startFromValue() override
    {
        static const bool atConstruction = std::getenv("BRAE_CONTROL_START_VALUE_EVALUATED") != nullptr;
        if (atConstruction || startPending_ || startValue_.size() != static_cast<std::size_t>(this->patch_.size))
        {
            return;
        }
        static const bool unformed = std::getenv("BRAE_CONTROL_GEOMETRIC_INLET_UNFORMED") != nullptr;
        firstUpdate_ = unformed ? startValue_ : form(this->patch_, kind_, origin_, axis_, f1_);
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
    GeometricInletKind kind() const { return kind_; }
    // swirlFlowRateInletVelocity naming `rho thermo:rho`: its mass-flux update divides by that field's patch values
    // (swirlFlowRateInletVelocityFvPatchVectorField.C:181-184 lookupPatchField(rhoName_)), heRhoThermo's thermo:rho
    bool thermoRho() const { return thermoRho_; }
    void setThermoRho(bool on) { thermoRho_ = on; }
    const vector& origin() const { return origin_; }
    const vector& axis() const { return axis_; }
    // swirlFlowRateInletVelocity's two terms, axisHat ^ omega*(Cf - origin) and n*avgU
    // (swirlFlowRateInletVelocityFvPatchVectorField.C:159-170), for a driver whose flux is a mass flux: there the second is
    // divided by rho_b at every update (.C:181-184). The rate and rpm are constant in time (the factory's check)
    void swirlFlowRateTerms(
        std::vector<vector>& tangential,
        std::vector<vector>& normal) const
    {
        const std::size_t n = static_cast<std::size_t>(this->patch_.size);
        tangential.assign(n, vector{0, 0, 0});
        normal.assign(n, vector{0, 0, 0});
        if (kind_ != GeometricInletKind::SwirlFlowRate)
        {
            return;
        }
        const auto rate = f1_.find("flowRate");
        const auto rpm = f1_.find("rpm");
        scalar totArea = 0;
        for (std::size_t i = 0; i < n; ++i)
        {
            totArea += this->patch_.magSf[i];
        }
        const scalar avgU = -(rate == f1_.end() ? scalar(0) : rate->second.value(0))/totArea;
        const scalar omega = (rpm == f1_.end() ? scalar(0) : rpm->second.value(0))*M_PI/30.0;
        const vector axisHat = axis_/mag(axis_);
        for (std::size_t i = 0; i < n; ++i)
        {
            tangential[i] = cross(axisHat, omega*(this->patch_.Cf[i] - origin_));
            normal[i] = this->patch_.nf[i]*avgU;
        }
    }
    const std::map<std::string, Function1>& function1s() const { return f1_; }

    // swirlFlowRateInletVelocity's defaults, from the patch (.C:66-83): gSum(Cf*magSf)/gSum(magSf) and
    // -gSum(Sf)/gSum(magSf), summed in face order; Sf is nf*magSf, the host patch keeping no Sf
    static vector areaCentre(const FvPatch& p)
    {
        vector sum{0, 0, 0};
        scalar area = 0;
        for (label i = 0; i < p.size; ++i)
        {
            sum += p.Cf[static_cast<std::size_t>(i)]*p.magSf[static_cast<std::size_t>(i)];
            area += p.magSf[static_cast<std::size_t>(i)];
        }
        return sum/area;
    }
    static vector inwardAxis(const FvPatch& p)
    {
        vector sum{0, 0, 0};
        scalar area = 0;
        for (label i = 0; i < p.size; ++i)
        {
            sum += p.nf[static_cast<std::size_t>(i)]*p.magSf[static_cast<std::size_t>(i)];
            area += p.magSf[static_cast<std::size_t>(i)];
        }
        return (vector{0, 0, 0} - sum)/area;
    }

private:
    static std::vector<vector> form(
        const FvPatch& p,
        GeometricInletKind kind,
        const vector& origin,
        const vector& axis,
        const std::map<std::string, Function1>& f1)
    {
        auto fn = [&](const char* key, scalar x)
        {
            const auto it = f1.find(key);
            return it == f1.end() ? scalar(0) : it->second.value(x);
        };
        const std::size_t n = static_cast<std::size_t>(p.size);
        std::vector<vector> v(n, vector{0, 0, 0});
        const vector axisHat = axis/mag(axis);
        if (kind == GeometricInletKind::Swirl)
        {
            for (std::size_t i = 0; i < n; ++i)
            {
                vector r = p.Cf[i] - origin;
                r -= dot(axisHat, r)*axisHat;
                const scalar magr = mag(r);
                const vector rHat = r/magr;
                v[i] = fn("axialVelocity", magr)*axisHat + fn("radialVelocity", magr)*rHat
                     + fn("tangentialVelocity", magr)*cross(axisHat, rHat);
            }
        }
        else if (kind == GeometricInletKind::Cylindrical)
        {
            // constant in time (the factory's check): the value at t = 0 is the value at every t
            const scalar axial = fn("axialVelocity", 0);
            const scalar radial = fn("radialVelocity", 0);
            const scalar omega = fn("rpm", 0)*M_PI/30.0;
            for (std::size_t i = 0; i < n; ++i)
            {
                const vector r = p.Cf[i] - origin;
                const vector d = r - dot(axisHat, r)*axisHat;
                const vector tangVel = cross(omega*axisHat, d);
                v[i] = tangVel + axisHat*axial + (radial*d)/mag(d);
            }
        }
        else
        {
            scalar totArea = 0;
            for (std::size_t i = 0; i < n; ++i)
            {
                totArea += p.magSf[i];
            }
            const scalar avgU = -fn("flowRate", 0)/totArea;
            const scalar omega = fn("rpm", 0)*M_PI/30.0;
            for (std::size_t i = 0; i < n; ++i)
            {
                v[i] = cross(axisHat, omega*(p.Cf[i] - origin)) + p.nf[i]*avgU;
            }
        }
        return v;
    }

    bool thermoRho_ = false;
    GeometricInletKind kind_;
    vector origin_;
    vector axis_;
    std::map<std::string, Function1> f1_;
    bool storing_ = false;
    std::vector<vector> startValue_;    // the file's `value`
    std::vector<vector> firstUpdate_;   // the formed value, while the file's value stands (startPending_)
    bool startPending_ = false;
};

