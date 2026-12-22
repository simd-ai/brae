// fv_patch_field.cuh, family constraint:
//     symmetryPlane, symmetry, slip, partialSlip, fixedNormalSlip, maxwellSlipU
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// symmetryPlane / symmetry: a slip plane. For a SCALAR (p,k,epsilon,nut) the normal gradient is zero, so the
// boundary value == the adjacent internal cell value (identical to zeroGradient). For a VECTOR (U) the
// wall-normal component is reflected and the tangential components are mirrored: the boundary value is the
// tangential projection v - n(n.v) (OF basicSymmetry value = (v + (I-2nn)&v)/2 = v - n(n.v)), and the
// snGrad is -n(n.v)*deltaCoeffs. The matrix coupling (per-component fixedValue-0 on the normal axis,
// zeroGradient on the tangential axes) is applied on the device by buildDeviceVectorBoundary, which keys on
// isSymmetry() + the face normal. The vector specialisation below is axis-agnostic for value()/output.
template <typename T>
class SymmetryPlanePatchField : public fvPatchField<T>
{
public:
    // THIS RETURNS FALSE WHERE OPENFOAM'S RETURNS TRUE, deliberately, and the pair is why.
    //
    // OpenFOAM: symmetry and symmetryPlane are basicSymmetryFvPatchField -> transformFvPatchField,
    // whose assignable() is TRUE (transformFvPatchField.H:120) and which neither overrides; `slip`
    // is the same transform and DOES override it to false (slipFvPatchField.H:135-139), as
    // partialSlip does (partialSlipFvPatchField.H:167). So of the three BCs this class serves, only
    // slip is non-assignable there.
    //
    // WHAT assignable() DECIDES HERE is constrainHbyA (pEqn.H:3): HbyA's patch value is replaced by
    // U's on a NON-assignable patch. OpenFOAM does not need that on a symmetry patch because HbyA
    // CARRIES THE CONSTRAINT PATCH TYPE -- the field algebra keeps it -- so its own symmetry patch
    // evaluates to the tangential projection and the normal flux is zero. brae's HbyA has no patch
    // fields: `HbyAb[pi][i] = takeU ? ub[i] : HbyA[faceCells[i]]` (inter_peqn_cpp.cu, and the same
    // three lines in simpleFoam and rhoSimpleFoam), so the alternative here is the raw CELL value,
    // whose normal component is not zero.
    //
    // The two differences compose to the same number: `Sf & U_b` on a symmetry patch is zero, and so
    // is `Sf & (tangential HbyA)`, and the flux is the only thing HbyAb feeds. Correcting this one
    // alone is what a reading of the class hierarchy suggests, and it is wrong: MEASURED, with
    // assignable() returning OpenFOAM's true and the rest unchanged, RAS/damBreakLeakage reads U
    // 6.1507e-01, p_rgh 1.0143e+00, alpha 5.4567e-01 and LES/nozzleFlow2D fails with it -- the
    // spurious normal flux of an unprojected HbyA on every symmetry face.
    //
    // Lifting it means giving HbyA the constraint patch fields OpenFOAM gives it, in all four
    // solvers and both arms, and then this becomes `return slip_` -- which is why the flag is here.
    // tests/test_symmetry_assignable.cu pins the composition, so neither half moves alone.
    explicit SymmetryPlanePatchField(const FvPatch& p, bool slip = false)
        : fvPatchField<T>(p), slip_(slip) {}
    bool assignable() const override { return false; }

    // OF basicSymmetryFvPatchField. For a SCALAR the normal gradient is zero and this is zeroGradient,
    // which is what the base coefficients already give. For a VECTOR it is a TRANSFORM patch field and
    // neither the value nor the coefficients are the scalar ones:
    //
    //   evaluate:  value = (iF + transform(I - 2*sqr(n), iF))/2 = iF - (n & iF)*n   (the TANGENTIAL part)
    //   snGrad  =  (transform(I - 2*sqr(n), iF) - iF)*deltaCoeffs/2 = -(n & iF)*n*deltaCoeffs
    //
    // and, from transformFvPatchField.C with snGradTransformDiag = cmptMag(nf)
    // (basicSymmetryFvPatchField.C:121-126):
    //
    //   valueInternalCoeffs    =  1 - cmptMag(n)
    //   valueBoundaryCoeffs    =  value - cmptMultiply(valueInternalCoeffs, iF)
    //   gradientInternalCoeffs = -deltaCoeffs*cmptMag(n)
    //   gradientBoundaryCoeffs =  snGrad - cmptMultiply(gradientInternalCoeffs, iF)
    //
    // This class used to return the scalar value for every type and the BASE coefficients (1, 0, 0, 0),
    // so a slip patch on a vector field got the full internal velocity and a matrix contribution that
    // ignored the plane entirely. It is invisible to any gate that compares FIELDS, because OpenFOAM
    // writes no `value` for a transform patch; angledDuct's momentum coefficients found it at exactly
    // 1.0 on the slip patch with every other patch at 1e-14.
    void evaluate(const std::vector<T>& internal) override
    {
        pif_ = this->patchInternalField(internal);
        if constexpr (std::is_same<T, vector>::value)
        {
            this->value_.resize(this->patch_.size);
            for (label i = 0; i < this->patch_.size; ++i)
            {
                const vector& n = this->patch_.nf[i];
                const scalar nd = n.x*pif_[i].x + n.y*pif_[i].y + n.z*pif_[i].z;
                this->value_[i] = vector{ pif_[i].x - nd*n.x,
                                          pif_[i].y - nd*n.y,
                                          pif_[i].z - nd*n.z };
            }
        }
        else
        {
            this->value_ = pif_;                               // scalar: zeroGradient
        }
    }

    std::vector<T> valueInternalCoeffs() const override
    {
        if constexpr (!std::is_same<T, vector>::value)
        {
            return fvPatchField<T>::valueInternalCoeffs();
        }
        else
        {
        std::vector<T> r(this->patch_.size);
        for (label i = 0; i < this->patch_.size; ++i)
        {
            const vector& n = this->patch_.nf[i];
            r[i] = vector{ 1.0 - std::fabs(n.x), 1.0 - std::fabs(n.y), 1.0 - std::fabs(n.z) };
        }
        return r;
        }
    }

    std::vector<T> valueBoundaryCoeffs() const override
    {
        if constexpr (!std::is_same<T, vector>::value)
        {
            return fvPatchField<T>::valueBoundaryCoeffs();
        }
        else
        {
        const std::vector<T> vic = valueInternalCoeffs();
        std::vector<T> r(this->patch_.size);
        for (label i = 0; i < this->patch_.size; ++i)
        {
            const T& p = pifAt(i);
            r[i] = vector{ this->value_[i].x - vic[i].x*p.x,
                           this->value_[i].y - vic[i].y*p.y,
                           this->value_[i].z - vic[i].z*p.z };
        }
        return r;
        }
    }

    std::vector<T> gradientInternalCoeffs() const override
    {
        if constexpr (!std::is_same<T, vector>::value)
        {
            return fvPatchField<T>::gradientInternalCoeffs();
        }
        else
        {
        std::vector<T> r(this->patch_.size);
        for (label i = 0; i < this->patch_.size; ++i)
        {
            const vector& n = this->patch_.nf[i];
            const scalar dc = this->patch_.deltaCoeffs[i];
            r[i] = vector{ -dc*std::fabs(n.x), -dc*std::fabs(n.y), -dc*std::fabs(n.z) };
        }
        return r;
        }
    }

    std::vector<T> gradientBoundaryCoeffs() const override
    {
        if constexpr (!std::is_same<T, vector>::value)
        {
            return fvPatchField<T>::gradientBoundaryCoeffs();
        }
        else
        {
        const std::vector<T> gic = gradientInternalCoeffs();
        std::vector<T> r(this->patch_.size);
        for (label i = 0; i < this->patch_.size; ++i)
        {
            const vector& n = this->patch_.nf[i];
            const T& p = pifAt(i);
            const scalar dc = this->patch_.deltaCoeffs[i];
            const scalar nd = n.x*p.x + n.y*p.y + n.z*p.z;
            const vector sn { -nd*n.x*dc, -nd*n.y*dc, -nd*n.z*dc };   // snGrad
            r[i] = vector{ sn.x - gic[i].x*p.x, sn.y - gic[i].y*p.y, sn.z - gic[i].z*p.z };
        }
        return r;
        }
    }

    bool fixesValue() const override { return false; }
    bool evaluateRepeats() const override { return true; }
    bool isSymmetry() const override { return true; }

    // OpenFOAM's symmetry/symmetryPlane chain (basicSymmetry -> transform -> fvPatchField) overrides no
    // autoMap and holds no per-face data: every normal is fetched live (basicSymmetryFvPatchField.C:106-115
    // calls patch().nf() on the spot), so fvPatchField<Type>::autoMap -- the value, plus a zero-gradient
    // fill on unmapped faces -- is the whole of it. brae's base map is that same code.
    //
    // pif_ is brae's own: OpenFOAM's coefficient methods call patchInternalField() themselves, brae's take
    // no arguments and read this cache. It is RECOMPUTED rather than mapped, because `internal` here is
    // already the new mapped cell field and patch_ the new patch, so the recompute is exact where a map
    // would zero-fill. Without it a grown patch reads its tail through pifAt's silent zero -- the
    // coefficients would be built against pif = 0 on every added face and nothing would say so.
    bool autoMapComplete() const override { return true; }
    void autoMap(const FvPatchFieldMapping& pm, const std::vector<T>& internal) override
    {
        fvPatchField<T>::autoMap(pm, internal);
        pif_ = this->patchInternalField(internal);
    }

private:
    // which of the three BCs this is: `slip` alone is not assignable (see the class note)
    bool slip_ = false;
    // The patch internal field, cached at evaluate(). OpenFOAM's coefficient methods call
    // patchInternalField() directly; brae's take no arguments, so it is kept here instead.
    std::vector<T> pif_;
    const T& pifAt(label i) const
    {
        static const T zero{};
        return (i < static_cast<label>(pif_.size())) ? pif_[i] : zero;
    }
};

// The vector case used to live here as an explicit specialization. It computed the right VALUE
// (v - n(n.v)) but nothing else, so it silently shadowed the in-class evaluate above -- which is the one
// that caches the patch internal field the four transform coefficients are built from. The value agreed
// with OpenFOAM while every coefficient was computed against a zero internal field: valueBoundaryCoeffs
// came out equal to value_ and gradientBoundaryCoeffs came out exactly zero. Kept as a comment because
// "the value is right so evaluate() is right" is what made this take a while to find.

// partialSlip and fixedNormalSlip (unit U12): the two transform conditions that are the symmetry projection plus a
// value, on a vector field. OpenFOAM v2412:
//
//   partialSlip      value = lerp((I - nn) & pif, refValue, valueFraction)      partialSlipFvPatchField.C:160-184
//                    snGradTransformDiag = vf*one + (1 - vf)*cmptMag(n)          :187-197
//   fixedNormalSlip  value = n (n & fixedValue) + (I - nn) & pif                fixedNormalSlipFvPatchField.C:148-168
//                    snGradTransformDiag = cmptMag(n)                           :171-178
//
// and transformFvPatchField's coefficients over that diagonal (transformFvPatchField.C:100-150): valueInternalCoeffs
// 1 - diag, valueBoundaryCoeffs value - cmptMultiply(vic, pif), gradientInternalCoeffs -deltaCoeffs*diag,
// gradientBoundaryCoeffs snGrad() - cmptMultiply(gic, pif). Both are NOT assignable (partialSlipFvPatchField.H:167,
// fixedNormalSlipFvPatchField.H:179): constrainHbyA puts U's patch value into HbyA, so the wall flux is
// v*(n & refValue) and (n & fixedValue) per unit area, which the symmetry projection's zero does not give for the second.
// One class holds both as value = (1 - v)*((I - nn) & pif) + v*R + n*un, partialSlip with un = 0 and fixedNormalSlip
// with v = 0, R = 0 and un = n & fixedValue; the device's symmetry update takes the same three per face.
class TransformSlipPatchField : public fvPatchField<vector>
{
public:
    TransformSlipPatchField(
        const FvPatch& p,
        bool partial,
        std::vector<scalar> fraction,
        std::vector<vector> reference,
        std::vector<vector> fixedValue)
        : fvPatchField<vector>(p),
          partial_(partial),
          fraction_(std::move(fraction)),
          reference_(std::move(reference)),
          fixedValue_(std::move(fixedValue))
    {
        const std::size_t n = static_cast<std::size_t>(p.size);
        if (fraction_.size() != n || reference_.size() != n || fixedValue_.size() != n)
        {
            throw std::runtime_error(
                "brae: patch '" + p.name + "' (" + typeName() + ") has an entry that is not one value per face.");
        }
        normalSpeed_.resize(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            normalSpeed_[i] = partial_ ? scalar(0) : dot(p.nf[i], fixedValue_[i]);
        }
    }

    // the value of either condition from the patch internal field
    void evaluate(const std::vector<vector>& internal) override
    {
        pif_ = this->patchInternalField(internal);
        this->value_ = transformedValue(pif_);
    }

    std::vector<vector> valueInternalCoeffs() const override
    {
        const std::vector<vector> diag = transformDiag();
        std::vector<vector> r(diag.size());
        for (std::size_t i = 0; i < diag.size(); ++i)
        {
            r[i] = vector{scalar(1) - diag[i].x, scalar(1) - diag[i].y, scalar(1) - diag[i].z};
        }
        return r;
    }
    std::vector<vector> valueBoundaryCoeffs() const override
    {
        const std::vector<vector> vic = valueInternalCoeffs();
        std::vector<vector> r(vic.size());
        for (std::size_t i = 0; i < vic.size(); ++i)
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
        const std::vector<vector> diag = transformDiag();
        std::vector<vector> r(diag.size());
        for (std::size_t i = 0; i < diag.size(); ++i)
        {
            const scalar dc = this->patch_.deltaCoeffs[i];
            r[i] = vector{-dc*diag[i].x, -dc*diag[i].y, -dc*diag[i].z};
        }
        return r;
    }
    std::vector<vector> gradientBoundaryCoeffs() const override
    {
        const std::vector<vector> gic = gradientInternalCoeffs();
        const std::vector<vector> t = transformedValue(pif_);
        std::vector<vector> r(gic.size());
        for (std::size_t i = 0; i < gic.size(); ++i)
        {
            const vector& c = pifAt(i);
            const scalar dc = this->patch_.deltaCoeffs[i];
            const vector sn = (t[i] - c)*dc;
            r[i] = vector{sn.x - gic[i].x*c.x, sn.y - gic[i].y*c.y, sn.z - gic[i].z*c.z};
        }
        return r;
    }
    std::vector<vector> snGrad(const std::vector<vector>& internal) const override
    {
        const std::vector<vector> c = this->patchInternalField(internal);
        const std::vector<vector> t = transformedValue(c);
        std::vector<vector> r(t.size());
        for (std::size_t i = 0; i < t.size(); ++i)
        {
            r[i] = (t[i] - c[i])*this->patch_.deltaCoeffs[i];
        }
        return r;
    }

    bool fixesValue() const override { return false; }
    bool assignable() const override { return false; }
    bool evaluateRepeats() const override { return true; }
    bool isSymmetry() const override { return true; }
    const std::vector<scalar>* slipFractionPtr() const override { return &fraction_; }
    const std::vector<vector>* slipReferencePtr() const override { return &reference_; }
    const std::vector<scalar>* slipNormalSpeedPtr() const override { return &normalSpeed_; }

    bool partial() const { return partial_; }
    const std::vector<vector>& fixedValue() const { return fixedValue_; }

private:
    std::string typeName() const { return partial_ ? "partialSlip" : "fixedNormalSlip"; }

    // the evaluate() formula on a given patch internal field, in OpenFOAM's operation order
    std::vector<vector> transformedValue(const std::vector<vector>& c) const
    {
        std::vector<vector> v(c.size());
        for (std::size_t i = 0; i < c.size(); ++i)
        {
            const vector& n = this->patch_.nf[i];
            // transform(I - sqr(n), c) = (I - nn) & c, row by row of the tensor
            const vector t{(scalar(1) - n.x*n.x)*c[i].x + (-n.x*n.y)*c[i].y + (-n.x*n.z)*c[i].z,
                           (-n.y*n.x)*c[i].x + (scalar(1) - n.y*n.y)*c[i].y + (-n.y*n.z)*c[i].z,
                           (-n.z*n.x)*c[i].x + (-n.z*n.y)*c[i].y + (scalar(1) - n.z*n.z)*c[i].z};
            if (partial_)
            {
                const scalar f = fraction_[i];
                v[i] = t*(scalar(1) - f) + reference_[i]*f;
            }
            else
            {
                v[i] = n*dot(n, fixedValue_[i]) + t;
            }
        }
        return v;
    }
    std::vector<vector> transformDiag() const
    {
        std::vector<vector> d(static_cast<std::size_t>(this->patch_.size));
        for (std::size_t i = 0; i < d.size(); ++i)
        {
            const vector& n = this->patch_.nf[i];
            const vector m{std::fabs(n.x), std::fabs(n.y), std::fabs(n.z)};
            if (partial_)
            {
                const scalar f = fraction_[i];
                d[i] = vector{f, f, f} + m*(scalar(1) - f);
            }
            else
            {
                d[i] = m;
            }
        }
        return d;
    }
    const vector& pifAt(std::size_t i) const
    {
        static const vector zero{0, 0, 0};
        return i < pif_.size() ? pif_[i] : zero;
    }

    bool partial_;
    std::vector<scalar> fraction_;      // partialSlip's valueFraction (0 for fixedNormalSlip)
    std::vector<vector> reference_;     // partialSlip's refValue (0 for fixedNormalSlip)
    std::vector<vector> fixedValue_;    // fixedNormalSlip's fixedValue (0 for partialSlip)
    std::vector<scalar> normalSpeed_;   // n & fixedValue per face (0 for partialSlip)
    std::vector<vector> pif_;
};

// maxwellSlipU (rhoCentralFoam's BCs, librhoCentralFoam) where the solver does not build its own: a partialSlip whose
// valueFraction and refValue its updateCoeffs recomputes from the patch's mu, rho and psi (maxwellSlipUFvPatchVectorField.C:
// 148-192), which the driver does at those updates (DeviceSimpleSolver::updateMaxwellSlipU). Built as the partialSlip it is
// between them, from the constructor's state (:76-123): refValue and valueFraction as written beside a value, else the
// value and 1. It keeps the value it was read with: the first assembly's fvc::grad(U) reads it, nothing having evaluated U
class MaxwellSlipUPatchField : public TransformSlipPatchField
{
public:
    MaxwellSlipUPatchField(
        const FvPatch& p,
        std::vector<scalar> fraction,
        std::vector<vector> reference,
        std::vector<vector> Uwall,
        scalar accommodationCoeff,
        bool thermalCreep,
        std::vector<vector> value)
        : TransformSlipPatchField(
              p,
              true,
              std::move(fraction),
              std::move(reference),
              std::vector<vector>(static_cast<std::size_t>(p.size), vector{0, 0, 0})),
          Uwall_(std::move(Uwall)),
          accommodationCoeff_(accommodationCoeff),
          thermalCreep_(thermalCreep),
          value0_(std::move(value))
    {
    }

    const std::vector<vector>& Uwall() const { return Uwall_; }
    scalar accommodationCoeff() const { return accommodationCoeff_; }
    bool thermalCreep() const { return thermalCreep_; }
    const std::vector<vector>& readValue() const { return value0_; }

private:
    std::vector<vector> Uwall_;
    scalar accommodationCoeff_;
    bool thermalCreep_;
    std::vector<vector> value0_;
};

