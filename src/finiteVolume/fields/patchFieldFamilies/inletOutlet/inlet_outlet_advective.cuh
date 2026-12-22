// fv_patch_field.cuh, family inletOutlet:
//     advective (and acousticWaveTransmissive)
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// advective (advectiveFvPatchField.C): a mixed condition whose refValue and valueFraction updateCoeffs rebuilds at every
// assembly and at every evaluate that finds it not updated() (mixedFvPatchField.C:234-237), from the field's OLD-TIME
// patch values, the outflow speed w = max(phi_b/|Sf|, 0) (advectionSpeed, .C:151-166, :195) and the ddt scheme named for
// the FIELD (.C:180-183: mesh.ddtScheme(<field name>), the bare name, not ddt(<field>)):
//     alpha = w*deltaT*deltaCoeffs
//     Euler, CrankNicolson: refValue = U_0,                     valueFraction = 1/(1 + alpha)
//     backward:             refValue = (2*U_0 - 0.5*U_00)/1.5,  valueFraction = 1.5/(1.5 + alpha)
// and, with lInf > 0, a relaxation towards fieldInf with k = w*deltaT/lInf (.C:204-264). Any other scheme is fatal there
// (.C:259, :309). The device recomputes both (deviceUpdateAdvective, called by DeviceSimpleSolver); this class holds the
// dictionary constructor's state (.C:77-115): the value read, or the face cells without one, refValue = that value, refGrad 0 and
// valueFraction 0. A velocity on gpuPimpleFoam is the one ported use; the factory refuses it on any other field, and the
// drivers that do not maintain it refuse it by name (frozen_bc_guard.cuh).
// acousticWaveTransmissive (acousticWaveTransmissiveFvPatchField.C) is this class with a constant speed: its advectionSpeed()
// is the `advectiveSpeed` entry on every face (.C:103-107), its updateCoeffs advective's. constantSpeed() says which.
// interFoam's patches are updated on the host (its U hook): updateFromFlux keeps the flux the patch would look up,
// keepOldTimeValues the old-time level at the top of a step, and updateAdvectiveCoeffs forms refValue and valueFraction
// from them as the device kernel does (advectiveUpdateKernel), Euler's form only (the driver refuses the others).
template <typename T>
class AdvectivePatchField : public MixedPatchField<T>
{
public:
    AdvectivePatchField(
        const FvPatch& p,
        std::vector<T> readValue,
        scalar lInf,
        T fieldInf,
        bool constantSpeed = false,
        scalar speed = 0)
        : MixedPatchField<T>(p, /*uniform=*/false, T{}, readValue, /*velocitySign=*/true, /*freestream=*/false, readValue),
          lInf_(lInf),
          fieldInf_(fieldInf),
          constantSpeed_(constantSpeed),
          speed_(speed),
          extrapolatePending_(readValue.size() != static_cast<std::size_t>(p.size))
    {
        this->vf_.assign(p.size, 0.0);
    }
    // acousticWaveTransmissive: its advectionSpeed() is advectiveU_ on every face, the flux unread
    // (acousticWaveTransmissiveFvPatchField.C:103-107)
    bool constantSpeed() const
    {
        return constantSpeed_;
    }
    scalar advectiveSpeed() const
    {
        return speed_;
    }
    // the flux on the patch as OpenFOAM's advectionSpeed() would look it up (advectiveFvPatchField.C:153-154), handed over
    // by the driver (pushFluxToPatches)
    void updateFromFlux(const std::vector<scalar>& phip) override
    {
        phiB_ = phip;
    }
    // field.oldTime().boundaryField()[patchi] (.C:186-191, :275): the patch values as the step starts, which the driver
    // takes at the top of each time step, before any update of the step
    void keepOldTimeValues()
    {
        old_ = this->value();
    }
    // updateCoeffs on the host, Euler's (and CrankNicolson's) form (.C:195-220, :269-278): w = max(advectionSpeed, 0),
    // alpha = w*deltaT*deltaCoeffs, then refValue and valueFraction, with the relaxation towards fieldInf where lInf > 0.
    // A volumetric flux only: the driver that calls it (interFoam's) has no mass-flux U patch. lInfIgnored is the lInf
    // arm's fail-proof (BRAE_CONTROL_ADVECTIVE_LINF_IGNORED)
    void updateAdvectiveCoeffs(
        scalar deltaT,
        bool lInfIgnored)
    {
        const std::size_t n = static_cast<std::size_t>(this->patch_.size);
        if (old_.size() != n)
        {
            throw std::runtime_error("brae: advective patch '" + this->patch_.name + "' reached its update before the "
                                     "step's old-time patch values were kept (keepOldTimeValues)");
        }
        if (!constantSpeed_ && phiB_.size() != n)
        {
            throw std::runtime_error("brae: advective patch '" + this->patch_.name + "' reached its update with no flux "
                                     "(updateFromFlux)");
        }
        std::vector<T> ref(n);
        std::vector<scalar> vf(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            const scalar speed = constantSpeed_ ? speed_ : phiB_[i]/this->patch_.magSf[i];
            const scalar w = (speed > scalar(0)) ? speed : scalar(0);
            const scalar wdt = w*deltaT;
            const scalar alpha = wdt*this->patch_.deltaCoeffs[i];
            if (lInf_ > 0 && !lInfIgnored)
            {
                const scalar k = wdt/lInf_;
                const T kf = k*fieldInf_;
                ref[i] = (old_[i] + kf)/(1.0 + k);
                vf[i] = (1.0 + k)/((1.0 + alpha) + k);
            }
            else
            {
                ref[i] = old_[i];
                vf[i] = 1.0/(1.0 + alpha);
            }
        }
        this->setRefValues(ref);
        this->setValueFraction(vf);
    }
    // -GREAT (-1e+15, doubleScalar.H:58) when the entry is absent (.C:89), which is no relaxation (`if (lInf_ > 0)`)
    scalar lInf() const
    {
        return lInf_;
    }
    const T& fieldInf() const
    {
        return fieldInf_;
    }
    bool isAdvective() const override
    {
        return true;
    }
    // extrapolateInternal() for a `value`-less entry (.C:92-95), at the first evaluate that carries the cells: refValue is
    // then the extrapolated value too (`this->refValue() = *this`)
    bool evaluateRepeats() const override
    {
        return !extrapolatePending_;
    }
    void evaluate(const std::vector<T>& internal) override
    {
        if (extrapolatePending_ && !internal.empty())
        {
            extrapolatePending_ = false;
            if (!this->valueFractionComputed())
            {
                this->value_ = this->patchInternalField(internal);
                this->setRefValues(this->value_);
                return;
            }
        }
        MixedPatchField<T>::evaluate(internal);
    }
    // lInf_ and fieldInf_ are uniform; refValue and valueFraction are rebuilt at the next updateCoeffs. The old-time patch
    // values the device keeps are not mapped, so a topological change is refused rather than run on unmapped levels
    bool autoMapComplete() const override
    {
        return false;
    }

private:
    scalar lInf_;
    T      fieldInf_;
    bool   constantSpeed_ = false;
    scalar speed_ = 0;
    bool   extrapolatePending_ = false;
    std::vector<scalar> phiB_;
    std::vector<T>      old_;
};

