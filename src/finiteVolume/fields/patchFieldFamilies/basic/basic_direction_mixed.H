// fv_patch_field.cuh, family basic:
//     directionMixed
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// directionMixed (directionMixedFvPatchField): refValue, refGradient and a symmTensor valueFraction, read once by the
// dictionary constructor (.C:73-87), which evaluates the value from the cells there: `value` is not read
// (transformFvPatchField.C:58-67, NO_READ). No updateCoeffs of its own moves any of them. evaluate and snGrad
// (.C:136-175), the transform diagonal sqrt|vf_kk| (.C:178-199), transformFvPatchField's coefficients over it
// (transformFvPatchField.C:93-136); it fixes a value and is not assignable (directionMixedFvPatchField.H:130, 133). A
// vector field only (the factory refuses another). The host evaluates any valueFraction; the device builder carries
// a diagonal one whose entries are 0 or 1, where every component is a fixedValue or a fixedGradient
// (deviceVectorBoundaryArrays), and refuses any other by name.
class DirectionMixedPatchField : public fvPatchField<vector>
{
public:
    DirectionMixedPatchField(
        const FvPatch& p,
        std::vector<vector> refValue,
        std::vector<vector> refGrad,
        std::vector<symmTensor> valueFraction)
        : fvPatchField<vector>(p),
          refValue_(std::move(refValue)),
          refGrad_(std::move(refGrad)),
          valueFraction_(std::move(valueFraction))
    {
        const std::size_t n = static_cast<std::size_t>(p.size);
        if (refValue_.size() != n || refGrad_.size() != n || valueFraction_.size() != n)
        {
            throw std::runtime_error(
                "brae: patch '" + p.name + "' (directionMixed): refValue, refGradient or valueFraction is not one "
                "value per face.");
        }
        // until the first evaluate with cells: the refValue blend over a zero cell value, which no read reaches
        // before the drivers' first evaluateBoundary
        this->value_ = refValue_;
    }

    int bcCategory() const override { return 5; }
    bool fixesValue() const override { return true; }
    bool assignable() const override { return false; }

    void evaluate(const std::vector<vector>& internal) override
    {
        if (internal.empty())
        {
            return;
        }
        pif_ = this->patchInternalField(internal);
        for (std::size_t i = 0; i < pif_.size(); ++i)
        {
            this->value_[i] = directionMixedValue(i, pif_[i]);
        }
    }
    std::vector<vector> snGrad(const std::vector<vector>& internal) const override
    {
        const std::vector<vector> c = this->patchInternalField(internal);
        std::vector<vector> r(c.size());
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
            const vector sn = (directionMixedValue(i, c) - c)*this->patch_.deltaCoeffs[i];
            r[i] = vector{sn.x - gic[i].x*c.x, sn.y - gic[i].y*c.y, sn.z - gic[i].z*c.z};
        }
        return r;
    }

    const std::vector<vector>& directionRefValue() const { return refValue_; }
    const std::vector<vector>& directionRefGrad() const { return refGrad_; }
    const std::vector<symmTensor>& directionValueFraction() const { return valueFraction_; }

private:
    // .C:164-172: transform(vf, refValue) + transform(I - vf, pif + refGrad/deltaCoeffs), transform(S, v) = S & v
    vector directionMixedValue(
        std::size_t i,
        const vector& c) const
    {
        const symmTensor& f = valueFraction_[i];
        const vector& R = refValue_[i];
        const scalar dc = this->patch_.deltaCoeffs[i];
        const vector g{c.x + refGrad_[i].x/dc, c.y + refGrad_[i].y/dc, c.z + refGrad_[i].z/dc};
        const scalar one = scalar(1);
        const vector a{f.xx*R.x + f.xy*R.y + f.xz*R.z,
                       f.xy*R.x + f.yy*R.y + f.yz*R.z,
                       f.xz*R.x + f.yz*R.y + f.zz*R.z};
        const vector b{(one - f.xx)*g.x + (-f.xy)*g.y + (-f.xz)*g.z,
                       (-f.xy)*g.x + (one - f.yy)*g.y + (-f.yz)*g.z,
                       (-f.xz)*g.x + (-f.yz)*g.y + (one - f.zz)*g.z};
        return a + b;
    }
    // .C:178-199: sqrt(mag(vf_kk)) per component
    vector transformDiag(std::size_t i) const
    {
        const symmTensor& f = valueFraction_[i];
        return vector{std::sqrt(std::fabs(f.xx)), std::sqrt(std::fabs(f.yy)), std::sqrt(std::fabs(f.zz))};
    }
    const vector& pifAt(std::size_t i) const
    {
        static const vector zero{0, 0, 0};
        return i < pif_.size() ? pif_[i] : zero;
    }

    std::vector<vector> refValue_;
    std::vector<vector> refGrad_;
    std::vector<symmTensor> valueFraction_;
    std::vector<vector> pif_;
};

