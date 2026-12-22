// fv_patch_field.cuh, family pressureVelocity:
//     pressureInletOutletVelocity
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// pressureInletOutletVelocity (OF directionMixedFvPatchVectorField): an outlet that allows backflow. Per face by the
// flux sign (valueFraction = neg(phi)*(I - n n); value = vf&refValue + (I-vf)&pif): outflow (phi>=0) -> zeroGradient
// (full extrapolation); inflow (phi<0) -> the TANGENTIAL velocity is fixed to refValue (default 0) while the NORMAL
// component is zeroGradient, so the pressure sets the inflow speed (value = n*(n.U_cell)). The DEVICE recomputes the
// per-face inflow value each step (deviceUpdatePressureInletOutletVelocity); bcCategory()=6 marks it. Vector-only.
// A `tangentialVelocity` entry is REFUSED by the factory for every solver; interFoam's host claims it and
// hands it over with setTangentialVelocity, and the device builder refuses a patch that carries one.
//
// THE MATRIX SIDE. directionMixed is a transform patch field, and its coefficients are not the
// zeroGradient ones this class used to inherit for every component: with
// snGradTransformDiag_k = sqrt|vf_kk| = neg(phi)*sqrt(1 - n_k^2) (directionMixedFvPatchField.C:180-200),
// transformFvPatchField.C:95-135 gives
//   valueInternalCoeffs_k    = 1 - d_k
//   valueBoundaryCoeffs_k    = value_k - (1 - d_k)*pif_k
//   gradientInternalCoeffs_k = -deltaCoeffs*d_k
//   gradientBoundaryCoeffs_k = snGrad_k - gradientInternalCoeffs_k*pif_k,   snGrad = (value - pif)*deltaCoeffs
// so on an axis-aligned inflow face the normal component is zeroGradient and each tangential one is a
// fixedValue 0 -- the diffusive coupling that holds the inflow normal to the patch. Extrapolating every
// component left the tangential momentum next to the inlet uncoupled from the patch; on rhoTP at t=1
// with the patch VALUES already OpenFOAM's that alone read U 9.8e-03 / p 6.4e-05 relL2 against OpenFOAM
// (host), and the inlet's written normal velocity 13.13 against 13.44.
template <typename T>
class PressureInletOutletVelocityPatchField : public ExtrapolatedValuePatchField<T>   // value() = written seed
{
public:
    // TRUE, and the derivation is a trap. pressureInletOutletVelocity derives from directionMixed, whose
    // assignable() is false (directionMixedFvPatchField.H:133) -- but OpenFOAM OVERRIDES it back to true
    // in the derived class (pressureInletOutletVelocityFvPatchVectorField.H:162, "True: this patch field
    // is altered by assignment"). Reading only the base is how this was got wrong.
    //
    // It is the SAME defect this file already carries a note about for inletOutlet, which is false in
    // `mixed` and true in inletOutletFvPatchField.H:164, and which cost 1.3e-03 on HbyA's boundary and
    // 3.5e-03 on phiHbyA until the pcEqn gate found it. constrainHbyA.C:56-69 assigns
    // HbyA_b = U_b only where !assignable(), so a wrong `false` here makes constrainHbyA overwrite HbyA
    // at every pressureInletOutletVelocity patch -- an outlet that is supposed to let the pressure set
    // its own inflow.
    bool assignable() const override { return true; }
    // pressureInletOutletVelocityFvPatchVectorField.C, updateCoeffs: its last line is
    // directionMixedFvPatchVectorField::evaluate()
    bool updateCoeffsEvaluates() const override { return true; }
    // TRUE AS WELL, and for the same reason: directionMixedFvPatchField.H:130 says so and the derived
    // class does not override it. correctUphiBCs (CorrectPhi) re-evaluates exactly the velocity patches
    // that fix a value and writes phi there from U_b & Sf; ddtCorr zeroes its coefficient on them; and
    // adjustPhi counts their outflow as fixed. This class answered false until correctPhi was ported,
    // and switching it moved nothing on the damBreak, waves or capillaryRise gates, host or device.
    bool fixesValue() const override { return true; }
    using ExtrapolatedValuePatchField<T>::ExtrapolatedValuePatchField;
    int bcCategory() const override { return 6; }                  // device: pressureInletOutletVelocity (outlet, adjustable flux)

    void updateFromFlux(const std::vector<scalar>& phip) override { phi_ = phip; }

    // The value is still the stored one (see updateFromPatchVelocity); evaluate() only caches the patch
    // internal field the transform coefficients below are built from, as SymmetryPlanePatchField does.
    // setStoredValues() re-evaluates with an EMPTY internal field (the value does not depend on it), so
    // the cache is refreshed only from a real one -- gathering from the empty one read past its end.
    void evaluate(const std::vector<T>& internal) override
    {
        if (!internal.empty()) pif_ = this->patchInternalField(internal);
        ExtrapolatedValuePatchField<T>::evaluate(internal);
    }

    std::vector<T> valueInternalCoeffs() const override           // 1 - d_k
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
                const vector d = transformDiag(i);
                r[i] = vector{ 1.0 - d.x, 1.0 - d.y, 1.0 - d.z };
            }
            return r;
        }
    }

    std::vector<T> valueBoundaryCoeffs() const override           // value - (1 - d_k)*pif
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

    std::vector<T> gradientInternalCoeffs() const override        // -deltaCoeffs*d_k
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
                const vector d = transformDiag(i);
                const scalar dc = this->patch_.deltaCoeffs[i];
                r[i] = vector{ -dc*d.x, -dc*d.y, -dc*d.z };
            }
            return r;
        }
    }

    // OF directionMixedFvPatchField::snGrad() (directionMixedFvPatchField.C) =
    //     (transform(vf, refValue) + transform(I - vf, pif + refGrad/deltaCoeffs) - pif)*deltaCoeffs,
    // with this class's refValue = refGrad = 0 and vf = neg(phi)*(I - nn), Zero until the first
    // updateCoeffs (pressureInletOutletVelocityFvPatchVectorField.C:47-49, :95-99, :180). That is
    //     -neg(phi)*(pif - n*(n & pif))*deltaCoeffs
    // and it NEVER READS THE STORED VALUE. This returned snGradFromCoeffs, which is
    // (value - pif)*deltaCoeffs: the same number once the value has been refreshed from the cell, and a
    // different one before that. interFoam's waterChannel constructs kOmegaSST over an atmosphere whose
    // file value is (0 0 0) above cells moving at (1 0 0): OpenFOAM's correctNut reads a boundary
    // grad(U) with snGrad 0 there and writes nut = k/omega = 3.33e-02, and brae read a shear of 1/d and
    // wrote 3.7e-05 -- the patch 100% out, the first p_rgh residual of the run 7.1e-03 with it.
    std::vector<T> snGrad(const std::vector<T>& internal) const override
    {
        if constexpr (!std::is_same<T, vector>::value)
        {
            return this->snGradFromCoeffs(internal);
        }
        else
        {
            const std::vector<T> pif = this->patchInternalField(internal);
            std::vector<T> r(static_cast<std::size_t>(this->patch_.size), T{});
            for (label i = 0; i < this->patch_.size; ++i)
            {
                const bool inflow = i < static_cast<label>(phi_.size()) && phi_[i] < scalar(0);
                if (!inflow)
                {
                    continue;
                }
                const vector& nf = this->patch_.nf[i];
                const scalar dc = this->patch_.deltaCoeffs[i];
                if (!tangentialRef_.empty() && !controlDropRefFromSnGrad_)
                {
                    // directionMixedFvPatchField.C:139-153 with a refValue: refGrad is zero, so
                    // pif + refGrad/deltaCoeffs is pif exactly
                    const vector v = inflowValueWithRef(i, pif[i]);
                    r[i] = vector{ (v.x - pif[i].x)*dc, (v.y - pif[i].y)*dc, (v.z - pif[i].z)*dc };
                    continue;
                }
                const scalar nd = nf.x*pif[i].x + nf.y*pif[i].y + nf.z*pif[i].z;
                r[i] = vector{ -(pif[i].x - nd*nf.x)*dc, -(pif[i].y - nd*nf.y)*dc, -(pif[i].z - nd*nf.z)*dc };
            }
            return r;
        }
    }
    std::vector<T> gradientBoundaryCoeffs() const override        // snGrad - gic_k*pif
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
                const T& p = pifAt(i);
                const scalar dc = this->patch_.deltaCoeffs[i];
                const vector sn { (this->value_[i].x - p.x)*dc,
                                  (this->value_[i].y - p.y)*dc,
                                  (this->value_[i].z - p.z)*dc };
                r[i] = vector{ sn.x - gic[i].x*p.x, sn.y - gic[i].y*p.y, sn.z - gic[i].z*p.z };
            }
            return r;
        }
    }

    // OF pressureInletOutletVelocityFvPatchVectorField::updateCoeffs -- valueFraction = neg(phi)*(I - nn).
    // OUTFLOW (phi >= 0) has valueFraction 0 and extrapolates entirely. INFLOW fixes only the TANGENTIAL
    // part to refValue. Without a tangentialVelocity refValue is zero and the value is the NORMAL
    // projection of the cell velocity, n*(n & U_cell) -- the pressure sets the inflow speed and the
    // tangential component is dropped. With one (claimed by interFoam, setTangentialVelocity) the value is
    // directionMixed's evaluate term for term, (vf & refValue) + ((I - vf) & pif); the refValue-free
    // arithmetic above is left exactly as it was, so no gated case without the entry moves.
    //
    // Written through setStoredValues rather than by overriding evaluate(), so this class behaves
    // EXACTLY as before for any caller that does not invoke the update. The incompressible lineage has
    // four piov fixtures (validation/piov, piov_of, piov_cf, simpleCar) and its device path computes
    // this itself; changing evaluate() would have altered their host behaviour as a side effect.
    void updateFromPatchVelocity(
        const std::vector<vector>& /*Ub*/,
        const std::vector<vector>& Ucell,
        const std::vector<scalar>& /*rhob*/) override
    {
        if constexpr (std::is_same<T, vector>::value)
        {
            const label n = this->patch_.size;
            if (n == 0) return;
            // A SHORT LIST IS REFUSED, where it used to be ignored: a caller that gathers the cells' velocity
            // only for a class that says it reads it (readsPatchCellVelocity, below) hands every other class
            // an empty one, and a patch of THIS class given one would keep its old value without a word.
            if (static_cast<label>(Ucell.size()) < n)
                throw std::runtime_error(
                    "brae pressureInletOutletVelocity: patch `" + this->patch_.name + "` has "
                    + std::to_string(n) + " faces and was handed the velocity of " + std::to_string(Ucell.size())
                    + " face cells. Its value is formed from them; a caller that does not gather them would "
                    "leave it frozen.");
            std::vector<T> v(static_cast<std::size_t>(n));
            for (label i = 0; i < n; ++i)
            {
                const bool inflow = i < (label)phi_.size() && phi_[i] < scalar(0);
                v[i] = valueAt(i, inflow, Ucell[i]);
            }
            this->setStoredValues(std::move(v));
        }
    }
    // The value at face i from the velocity x behind it, inflow or not as the flux an updateCoeffs read gave the
    // valueFraction: the evaluate above (x the face cell's velocity), and also this class's operator=
    // (pressureInletOutletVelocityFvPatchVectorField.C:205-213), transform(vf, refValue) + transform(I - vf, x), the
    // same arithmetic with x the assigned value. A mapped interpolation stencil reads the operator='s value at a
    // pressure corrector, with the flux of this patch's LAST updateCoeffs (interFoam, inter_mapped_cpp.cuh)
    vector valueAt(
        label i,
        bool inflow,
        const vector& x) const
    {
        if (!inflow)
        {
            return x;                                            // outflow: zeroGradient
        }
        if (!tangentialRef_.empty() && !controlDropRefFromValue_)
        {
            return inflowValueWithRef(i, x);
        }
        const vector& nf = this->patch_.nf[i];
        const scalar nd = nf.x*x.x + nf.y*x.y + nf.z*x.z;
        return vector{ nd*nf.x, nd*nf.y, nd*nf.z };              // inflow: normal component only
    }
    // the flux its last updateFromFlux handed it: what its valueFraction is formed from
    const std::vector<scalar>& flux() const
    {
        return phi_;
    }
    // ...and this is the class that reads `Ucell`, on a vector field
    bool readsPatchCellVelocity() const override
    {
        return std::is_same<T, vector>::value;
    }

    // pressureInletOutletVelocityFvPatchVectorField::autoMap (:160-170) maps directionMixed's refValue,
    // refGrad and valueFraction and then tangentialVelocity. Without a tangentialVelocity brae stores none
    // of those: its refValue and refGrad are identically zero and its valueFraction is rebuilt from the
    // flux at every updateCoeffs. `phi_` and `pif_` are that per-step input and the patch's internal
    // field. WITH one the refValue and the tangentialVelocity would have to be mapped too, which is not
    // ported: autoMapComplete() answers false and the topology change refuses.
    //
    // phi_ IS MAPPED, NOT ZEROED. It used to be resized to zeros on the argument that the next
    // updateFromFlux overwrites it first -- true on the interFoam path, where correctUphiBCs tells every
    // value-fixing U patch its flux before evaluating, but a call-ordering invariant nothing states. A
    // zeroed flux is not neutral: snGrad and transformDiag read `phi_[i] < 0` for inflow, so every face
    // would read as OUTFLOW (full zeroGradient, a zero transform diagonal) until the next tell. The map is
    // the same direct copy the phi field's own patch arrays take, so there is no window in which the two
    // disagree.
    bool autoMapComplete() const override { return tangentialVelocity_.empty(); }
    void autoMap(const FvPatchFieldMapping& pm, const std::vector<T>& internal) override
    {
        ExtrapolatedValuePatchField<T>::autoMap(pm, internal);
        mapFieldThrough(phi_, pm, scalar(0));
        pif_ = this->patchInternalField(internal);
    }

    // pressureInletOutletVelocityFvPatchVectorField::setTangentialVelocity (:130-136), which the
    // dictionary constructor calls (:86-92) and nothing else does: refValue = tv - n*(n & tv) with the
    // patch normals AS THEY ARE NOW. It is never recomputed -- not by updateCoeffs, not by a mesh move --
    // so on a moving mesh OpenFOAM keeps the construction-time projection, and so does this.
    void setTangentialVelocity(std::vector<T> tv)
    {
        if constexpr (!std::is_same<T, vector>::value)
        {
            throw std::runtime_error(
                "brae: patch " + this->patch_.name + ": tangentialVelocity is a vector entry; "
                "pressureInletOutletVelocity is registered for fvPatchVectorField only (.C:220-224).");
        }
        else
        {
            const label n = this->patch_.size;
            if (static_cast<label>(tv.size()) != n)
            {
                throw std::runtime_error(
                    "brae: patch " + this->patch_.name + ": tangentialVelocity has "
                    + std::to_string(tv.size()) + " values for " + std::to_string((long)n) + " faces.");
            }
            tangentialRef_.resize(static_cast<std::size_t>(n));
            for (label i = 0; i < n; ++i)
            {
                const vector& nf = this->patch_.nf[i];
                const vector& t = tv[static_cast<std::size_t>(i)];
                // Vector::inner (VectorI.H:153-158), then n*s subtracted component by component
                const scalar s = nf.x*t.x + nf.y*t.y + nf.z*t.z;
                tangentialRef_[static_cast<std::size_t>(i)] =
                    vector{ t.x - nf.x*s, t.y - nf.y*s, t.z - nf.z*s };
            }
            tangentialVelocity_ = std::move(tv);
        }
    }
    const std::vector<T>* tangentialVelocityPtr() const override
    {
        return tangentialVelocity_.empty() ? nullptr : &tangentialVelocity_;
    }
    const std::vector<T>& tangentialRefValue() const { return tangentialRef_; }
    const std::vector<T>* tangentialRefPtr() const override
    {
        return tangentialRef_.empty() ? nullptr : &tangentialRef_;
    }
    // A GATE CONTROL, set only by interFoam's claim from BRAE_CONTROL_PIOV_TV: the refValue dropped from
    // the stored inflow value (`value`) or from snGrad alone (`sngrad`), so the gate can say which half it
    // witnesses. Never set on a normal run.
    void setTangentialControl(
        bool dropFromValue,
        bool dropFromSnGrad)
    {
        controlDropRefFromValue_ = dropFromValue;
        controlDropRefFromSnGrad_ = dropFromSnGrad;
    }

private:
    std::vector<scalar> phi_;
    // the case's tangentialVelocity and OpenFOAM's refValue made from it at construction; both empty
    // unless a solver claimed the entry
    std::vector<T>      tangentialVelocity_;
    std::vector<T>      tangentialRef_;
    bool                controlDropRefFromValue_ = false;
    bool                controlDropRefFromSnGrad_ = false;
    // directionMixedFvPatchField.C:157-175 on an INFLOW face, with vf = neg(phi)*(I - sqr(nf)) as
    // pressureInletOutletVelocityFvPatchVectorField.C:180 forms it (neg = 1 here):
    //     (vf & refValue) + ((I - vf) & pif)
    // sqr(n) = (nx*nx, nx*ny, nx*nz, ny*ny, ny*nz, nz*nz) (SymmTensorI.H:612-620), I - S negates the
    // off-diagonals (:679-687), and symmTensor & vector is row by row (SymmTensorI.H:779-787).
    vector inflowValueWithRef(label i, const T& pif) const
    {
        if constexpr (!std::is_same<T, vector>::value)
        {
            return vector{};
        }
        else
        {
            const vector& n = this->patch_.nf[i];
            const vector& rv = tangentialRef_[static_cast<std::size_t>(i)];
            const scalar one = scalar(1);
            const scalar vxx = one*(one - n.x*n.x);
            const scalar vxy = one*(-(n.x*n.y));
            const scalar vxz = one*(-(n.x*n.z));
            const scalar vyy = one*(one - n.y*n.y);
            const scalar vyz = one*(-(n.y*n.z));
            const scalar vzz = one*(one - n.z*n.z);
            const scalar ixx = one - vxx;
            const scalar ixy = -vxy;
            const scalar ixz = -vxz;
            const scalar iyy = one - vyy;
            const scalar iyz = -vyz;
            const scalar izz = one - vzz;
            const vector a{ vxx*rv.x + vxy*rv.y + vxz*rv.z,
                            vxy*rv.x + vyy*rv.y + vyz*rv.z,
                            vxz*rv.x + vyz*rv.y + vzz*rv.z };
            const vector b{ ixx*pif.x + ixy*pif.y + ixz*pif.z,
                            ixy*pif.x + iyy*pif.y + iyz*pif.z,
                            ixz*pif.x + iyz*pif.y + izz*pif.z };
            return vector{ a.x + b.x, a.y + b.y, a.z + b.z };
        }
    }
    // The patch internal field, cached at evaluate() -- see SymmetryPlanePatchField for why.
    std::vector<T>      pif_;
    const T& pifAt(label i) const
    {
        static const T zero{};
        return (i < static_cast<label>(pif_.size())) ? pif_[i] : zero;
    }
    // snGradTransformDiag: neg(phi)*sqrt(1 - n_k^2) per component. Zero on an outflow face (every
    // component zeroGradient) and, on an axis-aligned inflow face, exactly 0 on the normal component
    // and 1 on the tangential ones.
    vector transformDiag(label i) const
    {
        const bool inflow = i < static_cast<label>(phi_.size()) && phi_[i] < scalar(0);
        if (!inflow) return vector{ 0.0, 0.0, 0.0 };
        const vector& n = this->patch_.nf[i];
        return vector{ std::sqrt(std::max(scalar(0), scalar(1) - n.x*n.x)),
                       std::sqrt(std::max(scalar(0), scalar(1) - n.y*n.y)),
                       std::sqrt(std::max(scalar(0), scalar(1) - n.z*n.z)) };
    }
};

