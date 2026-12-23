// fv_patch_field.cuh, family multiphase:
//     the contact angles (constant, dynamic, timeVarying)
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// constantAlphaContactAngle (OF alphaContactAngleTwoPhaseFvPatchScalarField + constantAlphaContactAngle):
// a fixedGradient alpha whose gradient interfaceProperties::correctContactAngle sets every curvature
// evaluation, exactly as constrainPressure sets fixedFluxPressure's. The BC itself carries no formula
// beyond theta0 and the LIMIT.
//
// THE LIMIT IS FOUR DIFFERENT evaluate() BODIES, not a safety net
// (alphaContactAngleTwoPhaseFvPatchScalarField.C:~150):
//
//   gradient      cap the gradient so the face value it implies stays in [0,1], BEFORE evaluating
//   zeroGradient  discard the contact angle's gradient entirely at evaluation time
//   alpha         evaluate, then clamp the resulting face VALUE
//   none          neither
//
// capillaryRise -- the only shipped tutorial with a contact angle -- says `limit gradient`. Defaulting
// to `none` would run the same theta0 through a different boundary, and the difference shows up as
// alpha creeping outside [0,1] at the wall, which reads as a MULES failure a long way from here.
//
// NOTE the limiter uses `*this` -- the patch value as it stands, from the PREVIOUS evaluation -- and
// not patchInternalField(). That is OpenFOAM's own expression and it is transcribed rather than
// tidied, because the two differ on the first evaluation of every step.
class ConstantAlphaContactAnglePatchField : public FixedGradientPatchField<scalar>
{
public:
    // autoMap: TRUE from FixedGradientPatchField, correctly. theta0 is per-patch; the gradient the contact
    // angle produces is written into that base's per-face grad_, which it maps.
    enum class Limit { none, gradient, zeroGradient, alpha };

    // WHAT THE FILE GIVES IT IS ITS `gradient`, where it has one, and never its `value`
    // (alphaContactAngleTwoPhaseFvPatchScalarField.C:61-83): the dictionary constructor reads the gradient
    // and evaluates the fixed gradient -- value = patchInternalField + gradient/deltaCoeffs -- or, with no
    // such entry, takes the cells' value and a zero gradient; constantAlphaContactAngle's own constructor
    // then calls the limiting evaluate() once (constantAlphaContactAngleFvPatchScalarField.C:56-60). A
    // directory OpenFOAM or brae WROTE holds the gradient, so a restart begins with the wall gradient the
    // run had, and the first curvature pass reads it (gaussGrad's patch correction takes snGrad()).
    // This took the file's `value` and a zero gradient: a restart began with a cold contact line.
    // `hasGradient` false: the file has no `gradient` entry (a tutorial's 0 directory).
    ConstantAlphaContactAnglePatchField(
        const FvPatch& p,
        scalar theta0Deg,
        const std::string& limitWord,
        bool hasGradient,
        bool gradientUniform,
        scalar gradientValue,
        const std::vector<scalar>& gradientValues,
        const std::string& typeName = "constantAlphaContactAngle")
        : FixedGradientPatchField<scalar>(
              p,
              hasGradient ? gradientUniform : true,
              hasGradient ? gradientValue : scalar(0),
              hasGradient ? gradientValues : std::vector<scalar>{}),
          theta0_(theta0Deg),
          limit_(parseLimit(limitWord, p.name, typeName))
    {
        this->value_.assign(static_cast<std::size_t>(p.size), scalar(0));
    }

    scalar contactAngleTheta0() const override { return theta0_; }
    // the gradient is rewritten by every curvature pass, and `limit gradient` reads the value back
    bool evaluateRepeats() const override { return false; }

    void evaluate(const std::vector<scalar>& internal) override
    {
        // THE CONSTRUCTOR'S HALF, at the first call -- which is the case reader's evaluate of the field it
        // has just built, where OpenFOAM constructs the patch: the fixed gradient evaluated on the file's
        // gradient (or on none). The limiting body below is then the derived constructor's evaluate().
        if (!constructed_)
        {
            constructed_ = true;
            FixedGradientPatchField<scalar>::evaluate(internal);
        }
        const std::vector<scalar>& dc = this->patch_.deltaCoeffs;
        if (limit_ == Limit::gradient)
        {
            for (std::size_t i = 0; i < this->grad_.size(); ++i)
            {
                const scalar implied = this->value_[i] + this->grad_[i]/dc[i];
                const scalar clamped = implied < scalar(0) ? scalar(0)
                                     : (implied > scalar(1) ? scalar(1) : implied);
                this->grad_[i] = dc[i] * (clamped - this->value_[i]);
            }
        }
        else if (limit_ == Limit::zeroGradient)
        {
            std::fill(this->grad_.begin(), this->grad_.end(), scalar(0));
        }

        FixedGradientPatchField<scalar>::evaluate(internal);

        if (limit_ == Limit::alpha)
            for (scalar& v : this->value_)
                v = v < scalar(0) ? scalar(0) : (v > scalar(1) ? scalar(1) : v);
    }

private:
    static Limit parseLimit(
        const std::string& w,
        const std::string& patchName,
        const std::string& typeName)
    {
        // `limit` has no default: limitControlNames_.get("limit", dict)
        // (alphaContactAngleTwoPhaseFvPatchScalarField.C:71). A missing one ran as `none`.
        if (w.empty())
        {
            throw std::runtime_error(
                "brae: patch '" + patchName + "' is " + typeName + " and has no `limit`. OpenFOAM reads "
                "it with no default (alphaContactAngleTwoPhaseFvPatchScalarField.C:71) and stops; it is one of "
                "none, gradient, zeroGradient, alpha.");
        }
        if (w == "none")
        {
            return Limit::none;
        }
        if (w == "gradient")
        {
            return Limit::gradient;
        }
        if (w == "zeroGradient")
        {
            return Limit::zeroGradient;
        }
        if (w == "alpha")
        {
            return Limit::alpha;
        }
        throw std::runtime_error(
            "brae: patch '" + patchName + "' is " + typeName + " with `limit " + w +
            "`, which is not one of none/gradient/zeroGradient/alpha.");
    }

    scalar theta0_;
    Limit  limit_;
    // the dictionary constructor's evaluate has run -- see evaluate()
    bool   constructed_ = false;
};

// THE MOVING CONTACT ANGLES: alphaContactAngleTwoPhase's limit and gradient, as constantAlphaContactAngle's, with an
// angle of their own that interfaceProperties' correctContactAngle asks for at every curvature pass,
// acap.theta(U_.boundaryField()[patchi], nHatp) with nHatp the interface normal on the patch before the correction
// (interfaceProperties.C:72-75). What they read is told by the driver before every pass (tellContactAngle): U on the
// patch and in its face cells, and the time. contactAngleTheta0() stays the static angle, which is what the drivers
// ask it for: whether the patch IS a contact angle.
// CONTROL BRAE_CONTROL_CONTACT_ANGLE_STATIC=1: the static angle on every face (theta0, thetaT0), the rows' wrong form

// dynamicAlphaContactAngle (OF dynamicAlphaContactAngleFvPatchScalarField): theta0 + (thetaA - thetaR)*tanh(uwall/
// uTheta) on each face, uwall the face cells' velocity relative to the wall, in the wall's plane, along the interface
// normal's projection on it; theta0 alone where uTheta < SMALL (.C:117-146). theta0, uTheta, thetaA and thetaR are
// read with no default (.C:75-78).
class DynamicAlphaContactAnglePatchField : public ConstantAlphaContactAnglePatchField
{
public:
    DynamicAlphaContactAnglePatchField(
        const FvPatch& p,
        scalar theta0Deg,
        scalar uTheta,
        scalar thetaADeg,
        scalar thetaRDeg,
        const std::string& limitWord,
        bool hasGradient,
        bool gradientUniform,
        scalar gradientValue,
        const std::vector<scalar>& gradientValues)
        : ConstantAlphaContactAnglePatchField(
              p,
              theta0Deg,
              limitWord,
              hasGradient,
              gradientUniform,
              gradientValue,
              gradientValues,
              "dynamicAlphaContactAngle"),
          uTheta_(uTheta),
          thetaA_(thetaADeg),
          thetaR_(thetaRDeg)
    {
    }
    bool contactAngleNeedsTelling() const override { return true; }
    void tellContactAngle(
        const std::vector<vector>& Up,
        const std::vector<vector>& Uc,
        scalar) override
    {
        Up_ = Up;
        Uc_ = Uc;
    }
    std::vector<scalar> contactAngleThetaDeg(const std::vector<vector>& nHatp) const override
    {
        static const bool held = std::getenv("BRAE_CONTROL_CONTACT_ANGLE_STATIC") != nullptr;
        const std::size_t n = nHatp.size();
        const scalar theta0 = this->contactAngleTheta0();
        // OpenFOAM's SMALL in double precision (doubleScalar.H)
        const scalar small = scalar(1e-15);
        if (held || uTheta_ < small)
        {
            return std::vector<scalar>(n, theta0);
        }
        if (Up_.size() < n || Uc_.size() < n || this->patch_.nf.size() < n)
        {
            throw std::runtime_error("brae: dynamicAlphaContactAngle on patch '" + this->patch_.name + "' was not told "
                                     "U on the patch and in its face cells before the curvature pass.");
        }
        std::vector<scalar> theta(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            const vector& nf = this->patch_.nf[i];
            // Uwall = Up.patchInternalField() - Up; Uwall -= (nf & Uwall)*nf
            vector Uw{Uc_[i].x - Up_[i].x, Uc_[i].y - Up_[i].y, Uc_[i].z - Up_[i].z};
            const scalar nU = nf.x*Uw.x + nf.y*Uw.y + nf.z*Uw.z;
            Uw = vector{Uw.x - nU*nf.x, Uw.y - nU*nf.y, Uw.z - nU*nf.z};
            // nWall = nHat - (nf & nHat)*nf; nWall /= (mag(nWall) + SMALL)
            const vector& nh = nHatp[i];
            const scalar nN = nf.x*nh.x + nf.y*nh.y + nf.z*nh.z;
            vector nW{nh.x - nN*nf.x, nh.y - nN*nf.y, nh.z - nN*nf.z};
            const scalar d = std::sqrt(nW.x*nW.x + nW.y*nW.y + nW.z*nW.z) + small;
            nW = vector{nW.x/d, nW.y/d, nW.z/d};
            const scalar uwall = nW.x*Uw.x + nW.y*Uw.y + nW.z*Uw.z;
            theta[i] = theta0 + (thetaA_ - thetaR_)*std::tanh(uwall/uTheta_);
        }
        return theta;
    }
    scalar uTheta() const { return uTheta_; }
    scalar thetaA() const { return thetaA_; }
    scalar thetaR() const { return thetaR_; }

private:
    scalar uTheta_;
    scalar thetaA_;
    scalar thetaR_;
    std::vector<vector> Up_;
    std::vector<vector> Uc_;
};

// timeVaryingAlphaContactAngle (OF timeVaryingAlphaContactAngleFvPatchScalarField): thetaT0 before t0, thetaTe after
// te, and thetaT0 + (t - t0)*(thetaTe - thetaT0)/(te - t0) between, t the time's value (.C:104-128). t0, thetaT0, te
// and thetaTe are read with no default (.C:79-82). OpenFOAM's mapping constructor sets thetaTe_ from te_ (.C:65): a
// mapped patch (fvMeshSubset, decomposePar, reconstructPar, mapFields) ramps to te in degrees there. No serial
// interFoam run reaches that constructor (old-time levels take the copy constructor, .C:87-99, and a refinement maps
// the patch in place, MapGeometricFields.H:128), so brae carries no mapped form of it.
class TimeVaryingAlphaContactAnglePatchField : public ConstantAlphaContactAnglePatchField
{
public:
    TimeVaryingAlphaContactAnglePatchField(
        const FvPatch& p,
        scalar t0,
        scalar thetaT0Deg,
        scalar te,
        scalar thetaTeDeg,
        const std::string& limitWord,
        bool hasGradient,
        bool gradientUniform,
        scalar gradientValue,
        const std::vector<scalar>& gradientValues)
        : ConstantAlphaContactAnglePatchField(
              p,
              thetaT0Deg,
              limitWord,
              hasGradient,
              gradientUniform,
              gradientValue,
              gradientValues,
              "timeVaryingAlphaContactAngle"),
          t0_(t0),
          te_(te),
          thetaTe_(thetaTeDeg)
    {
    }
    bool contactAngleNeedsTelling() const override { return true; }
    void tellContactAngle(
        const std::vector<vector>&,
        const std::vector<vector>&,
        scalar time) override
    {
        time_ = time;
        told_ = true;
    }
    std::vector<scalar> contactAngleThetaDeg(const std::vector<vector>& nHatp) const override
    {
        static const bool held = std::getenv("BRAE_CONTROL_CONTACT_ANGLE_STATIC") != nullptr;
        const scalar thetaT0 = this->contactAngleTheta0();
        if (held)
        {
            return std::vector<scalar>(nHatp.size(), thetaT0);
        }
        if (!told_)
        {
            throw std::runtime_error("brae: timeVaryingAlphaContactAngle on patch '" + this->patch_.name + "' was not "
                                     "told the time before the curvature pass.");
        }
        const scalar t = time_;
        scalar theta0 = thetaT0;
        if (t < t0_)
        {
            theta0 = thetaT0;
        }
        else if (t > te_)
        {
            theta0 = thetaTe_;
        }
        else
        {
            theta0 = thetaT0 + (t - t0_)*(thetaTe_ - thetaT0)/(te_ - t0_);
        }
        return std::vector<scalar>(nHatp.size(), theta0);
    }
    scalar t0() const { return t0_; }
    scalar te() const { return te_; }
    scalar thetaTe() const { return thetaTe_; }

private:
    scalar t0_;
    scalar te_;
    scalar thetaTe_;
    scalar time_ = 0;
    bool told_ = false;
};

