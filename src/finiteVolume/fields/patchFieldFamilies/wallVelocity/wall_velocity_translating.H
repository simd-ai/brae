// fv_patch_field.cuh, family wallVelocity:
//     translatingWallVelocity and fixedNormalInletOutletVelocity
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// translatingWallVelocity (unit U12): a fixedValue whose value is U(t) - n (n & U(t)) at every updateCoeffs
// (translatingWallVelocityFvPatchVectorField.C:102-117); the dictionary constructor reads no `value` and calls
// updateCoeffs (:47-60), so the patch starts at that value whatever the file says. U is a Function1 of time; brae
// takes its constant forms only (the factory refuses the others), so the value moves only with the normals.
class TranslatingWallVelocityPatchField : public FixedValuePatchField<vector>
{
public:
    TranslatingWallVelocityPatchField(
        const FvPatch& p,
        const vector& U)
        : FixedValuePatchField<vector>(p, false, vector{0, 0, 0}, wallVelocity(p, U)),
          U_(U)
    {
        this->value_ = wallVelocity(p, U);
    }
    void evaluate(const std::vector<vector>& internal) override
    {
        // setStoredValues stores and evaluates, which lands back here: the inner call is fixedValue's own
        if (storing_)
        {
            FixedValuePatchField<vector>::evaluate(internal);
            return;
        }
        storing_ = true;
        this->setStoredValues(wallVelocity(this->patch_, U_));
        storing_ = false;
    }
    const vector& wallU() const { return U_; }

private:
    static std::vector<vector> wallVelocity(
        const FvPatch& p,
        const vector& U)
    {
        // CONTROL BRAE_CONTROL_TRANSLATING_WALL_UNPROJECTED=1: U itself, its normal component left in (the row's
        // wrong form, fixedValue at U): the bc_rows translatingWallVelocity rows, 7.0e-12 (simpleFoam) to 3.5e-14
        // (rhoCentralFoam) from OpenFOAM, go to their premise's distance, 1.96e+01 to 1.19e-01 (Arrhenius 6715930, 6715932)
        static const bool unprojected = std::getenv("BRAE_CONTROL_TRANSLATING_WALL_UNPROJECTED") != nullptr;
        std::vector<vector> v(static_cast<std::size_t>(p.size));
        for (std::size_t i = 0; i < v.size(); ++i)
        {
            const vector& n = p.nf[i];
            v[i] = unprojected ? U : U - n*dot(n, U);
        }
        return v;
    }
    vector U_;
    bool storing_ = false;
};

// fixedNormalInletOutletVelocity (unit U12): a directionMixed whose refValue is its normalVelocity condition's value and
// whose valueFraction is n n, plus neg(phi)*(I - n n) where fixTangentialInflow is set
// (fixedNormalInletOutletVelocityFvPatchVectorField.C:155-176): the normal component fixed to the normalVelocity's
// everywhere, and the tangential ones extrapolated on outflow and, with fixTangentialInflow, fixed on inflow. Its
// updateCoeffs ends in evaluate (:174-175), as pressureInletOutletVelocity's does, so it takes the flux at the same
// instants and the device updates it in the same kernel (piovMask 2 or 3, deviceUpdatePressureInletOutletVelocity).
// directionMixed's evaluate, snGrad and transform diagonal sqrt|vf_kk| (directionMixedFvPatchField.C:139-201) over
// transformFvPatchField's coefficients (transformFvPatchField.C:100-150). Assignable (the .H:188 override; the base's
// is false, directionMixedFvPatchField.H:133) and fixing a value (directionMixedFvPatchField.H:130). The valueFraction
// is zero until the first updateCoeffs (.C:77): until the first flux the value is the file's, and the snGrad zero.
// normalVelocity is brae's fixedValue only, its value constant; the factory refuses any other.
class FixedNormalInletOutletVelocityPatchField : public fvPatchField<vector>
{
public:
    FixedNormalInletOutletVelocityPatchField(
        const FvPatch& p,
        bool fixTangentialInflow,
        std::vector<vector> normalVelocity,
        std::vector<vector> value)
        : fvPatchField<vector>(p),
          fixTangentialInflow_(fixTangentialInflow),
          normalVelocity_(std::move(normalVelocity))
    {
        this->value_ = std::move(value);
        if (normalVelocity_.size() != static_cast<std::size_t>(p.size)
            || this->value_.size() != static_cast<std::size_t>(p.size))
        {
            throw std::runtime_error(
                "brae: patch '" + p.name + "' (fixedNormalInletOutletVelocity): normalVelocity or value is not one "
                "vector per face.");
        }
    }

    int bcCategory() const override { return 6; }
    bool fixesValue() const override { return true; }
    bool assignable() const override { return true; }
    bool updateCoeffsEvaluates() const override { return true; }
    int fixedNormalInletOutletMode() const override
    {
        if (fixEveryComponent())
        {
            return 3;
        }
        return fixTangential() ? 2 : 1;
    }
    const std::vector<vector>* slipReferencePtr() const override { return &normalVelocity_; }

    void updateFromFlux(const std::vector<scalar>& phip) override
    {
        phi_ = phip;
        started_ = true;
    }

    void evaluate(const std::vector<vector>& internal) override
    {
        if (internal.empty())
        {
            return;
        }
        pif_ = this->patchInternalField(internal);
        if (!started_)
        {
            return;
        }
        for (std::size_t i = 0; i < pif_.size(); ++i)
        {
            this->value_[i] = directionMixedValue(i, pif_[i]);
        }
    }

    // Its updateCoeffs ends in directionMixed's evaluate (.C:175-176), so the value moves at the momentum assembly too,
    // where interFoam's loops evaluate no patch: they hand the cells' velocity here instead
    // (updateVelocityPatchesFromCells), as they do pressureInletOutletVelocity's. Without it the first step's assembly
    // read the file's value: MEASURED on bc_rows interFoam/fixedNormalInletOutletVelocity, U 2.3e-04 from OpenFOAM at
    // step 20 (Arrhenius 6716119). CONTROL BRAE_CONTROL_FNIOV_NO_ASSEMBLY_EVALUATE=1: the update skipped, as before.
    void updateFromPatchVelocity(
        const std::vector<vector>& /*Ub*/,
        const std::vector<vector>& Ucell,
        const std::vector<scalar>& /*rhob*/) override
    {
        static const bool skip = std::getenv("BRAE_CONTROL_FNIOV_NO_ASSEMBLY_EVALUATE") != nullptr;
        const std::size_t n = static_cast<std::size_t>(this->patch_.size);
        if (skip || n == 0)
        {
            return;
        }
        if (Ucell.size() < n)
        {
            throw std::runtime_error(
                "brae fixedNormalInletOutletVelocity: patch `" + this->patch_.name + "` has " + std::to_string(n)
                + " faces and was handed the velocity of " + std::to_string(Ucell.size()) + " face cells.");
        }
        pif_.assign(Ucell.begin(), Ucell.begin() + static_cast<std::ptrdiff_t>(n));
        started_ = true;
        for (std::size_t i = 0; i < n; ++i)
        {
            this->value_[i] = directionMixedValue(i, pif_[i]);
        }
    }
    bool readsPatchCellVelocity() const override
    {
        return true;
    }

    std::vector<vector> snGrad(const std::vector<vector>& internal) const override
    {
        const std::vector<vector> c = this->patchInternalField(internal);
        std::vector<vector> r(c.size(), vector{0, 0, 0});
        if (!started_)
        {
            return r;
        }
        for (std::size_t i = 0; i < c.size(); ++i)
        {
            r[i] = (directionMixedValue(i, c[i]) - c[i])*this->patch_.deltaCoeffs[i];
        }
        return r;
    }
    std::vector<vector> valueInternalCoeffs() const override
    {
        std::vector<vector> r(static_cast<std::size_t>(this->patch_.size));
        for (std::size_t i = 0; i < r.size(); ++i)
        {
            const vector d = transformDiag(i);
            r[i] = vector{scalar(1) - d.x, scalar(1) - d.y, scalar(1) - d.z};
        }
        return r;
    }
    std::vector<vector> valueBoundaryCoeffs() const override
    {
        const std::vector<vector> vic = valueInternalCoeffs();
        std::vector<vector> r(vic.size());
        for (std::size_t i = 0; i < r.size(); ++i)
        {
            const vector& c = pifAt(i);
            r[i] = vector{this->value_[i].x - vic[i].x*c.x,
                          this->value_[i].y - vic[i].y*c.y,
                          this->value_[i].z - vic[i].z*c.z};
        }
        return r;
    }
    std::vector<vector> gradientInternalCoeffs() const override
    {
        std::vector<vector> r(static_cast<std::size_t>(this->patch_.size));
        for (std::size_t i = 0; i < r.size(); ++i)
        {
            const vector d = transformDiag(i);
            const scalar dc = this->patch_.deltaCoeffs[i];
            r[i] = vector{-dc*d.x, -dc*d.y, -dc*d.z};
        }
        return r;
    }
    std::vector<vector> gradientBoundaryCoeffs() const override
    {
        const std::vector<vector> gic = gradientInternalCoeffs();
        std::vector<vector> r(gic.size());
        for (std::size_t i = 0; i < r.size(); ++i)
        {
            const vector& c = pifAt(i);
            const vector sn = started_ ? (directionMixedValue(i, c) - c)*this->patch_.deltaCoeffs[i] : vector{0, 0, 0};
            r[i] = vector{sn.x - gic[i].x*c.x, sn.y - gic[i].y*c.y, sn.z - gic[i].z*c.z};
        }
        return r;
    }

    bool fixTangentialInflow() const { return fixTangentialInflow_; }
    const std::vector<vector>& normalVelocity() const { return normalVelocity_; }

private:
    // CONTROL BRAE_CONTROL_FNIOV_FLIP_TANGENTIAL=1: fixTangentialInflow read the other way (the row's wrong form), on the
    // host and on the device (fixedNormalInletOutletMode)
    bool fixTangential() const
    {
        static const bool flip = std::getenv("BRAE_CONTROL_FNIOV_FLIP_TANGENTIAL") != nullptr;
        return flip ? !fixTangentialInflow_ : fixTangentialInflow_;
    }
    // CONTROL BRAE_CONTROL_FNIOV_FIX_ALL=1: valueFraction I on every face whatever the flux, a fixedValue at normalVelocity's
    // value (the outflow arm's wrong form), on the host and on the device (mode 3, piovMask 4)
    static bool fixEveryComponent()
    {
        static const bool all = std::getenv("BRAE_CONTROL_FNIOV_FIX_ALL") != nullptr;
        return all;
    }
    // valueFraction = sqr(nf), += neg(phi)*(I - valueFraction) with fixTangentialInflow (.C:165-173), as a symmetric
    // tensor xx xy xz yy yz zz; zero before the first updateCoeffs
    void valueFraction(
        std::size_t i,
        scalar vf[6]) const
    {
        for (int k = 0; k < 6; ++k)
        {
            vf[k] = scalar(0);
        }
        if (!started_)
        {
            return;
        }
        const vector& n = this->patch_.nf[i];
        vf[0] = n.x*n.x;
        vf[1] = n.x*n.y;
        vf[2] = n.x*n.z;
        vf[3] = n.y*n.y;
        vf[4] = n.y*n.z;
        vf[5] = n.z*n.z;
        const bool inflow = i < phi_.size() && phi_[i] < scalar(0);
        if ((fixTangential() && inflow) || fixEveryComponent())
        {
            const scalar one = scalar(1);
            vf[0] = vf[0] + (one - vf[0]);
            vf[1] = vf[1] + (-vf[1]);
            vf[2] = vf[2] + (-vf[2]);
            vf[3] = vf[3] + (one - vf[3]);
            vf[4] = vf[4] + (-vf[4]);
            vf[5] = vf[5] + (one - vf[5]);
        }
    }
    // directionMixed's evaluate (directionMixedFvPatchField.C:164-172): (vf & refValue) + ((I - vf) & (pif + 0))
    vector directionMixedValue(
        std::size_t i,
        const vector& c) const
    {
        scalar vf[6];
        valueFraction(i, vf);
        const vector& R = normalVelocity_[i];
        const scalar one = scalar(1);
        const vector a{vf[0]*R.x + vf[1]*R.y + vf[2]*R.z,
                       vf[1]*R.x + vf[3]*R.y + vf[4]*R.z,
                       vf[2]*R.x + vf[4]*R.y + vf[5]*R.z};
        const vector b{(one - vf[0])*c.x + (-vf[1])*c.y + (-vf[2])*c.z,
                       (-vf[1])*c.x + (one - vf[3])*c.y + (-vf[4])*c.z,
                       (-vf[2])*c.x + (-vf[4])*c.y + (one - vf[5])*c.z};
        return a + b;
    }
    // directionMixedFvPatchField.C:180-201: sqrt(mag(vf_kk)) per component
    vector transformDiag(std::size_t i) const
    {
        scalar vf[6];
        valueFraction(i, vf);
        return vector{std::sqrt(std::fabs(vf[0])), std::sqrt(std::fabs(vf[3])), std::sqrt(std::fabs(vf[5]))};
    }
    const vector& pifAt(std::size_t i) const
    {
        static const vector zero{0, 0, 0};
        return i < pif_.size() ? pif_[i] : zero;
    }

    bool fixTangentialInflow_;
    std::vector<vector> normalVelocity_;
    std::vector<scalar> phi_;
    std::vector<vector> pif_;
    bool started_ = false;
};

