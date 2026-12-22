// fv_patch_field.cuh, family pressure:
//     totalPressure (and fanPressure)
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// totalPressure (incompressible, rho=none/psi=none): a fixedValue p whose value is recomputed each step from the patch
// velocity and the boundary flux:  p_b = p0 - 0.5*neg(phi_b)*magSqr(U_b)   (OF totalPressureFvPatchScalarField).
// Inflow (phi<0): p = p0 - 0.5|U|^2 (static = total - dynamic head); outflow (phi>=0): p = p0. The host build uses p0
// as the fixedValue base (value() = p0); the DEVICE recomputes the per-face refValue each step (deviceUpdateTotalPressure).
// bcCategory()=7 marks the face for the device builder. Pressure (scalar) only.
template <typename T>
class TotalPressurePatchField : public FixedValuePatchField<T>
{
public:
    // The VALUE and p0 arrive separately, as OpenFOAM's dictionary constructor keeps them: the patch
    // value is the `value` entry when the file carries one and p0 otherwise
    // (totalPressureFvPatchScalarField.C:69-73 readValueEntry, else operator=(p0_);
    // uniformTotalPressureFvPatchScalarField.C:70-75 the same). One slot used to serve both, seeded from
    // p0, so a RESTART from OpenFOAM's written directory started the inlet at p0 (100200 on rhoTP) where
    // OpenFOAM's continuation reads the written value (100094.86): the first momentum assembly after the
    // restart saw a different grad(p) and both arms read U 1.1e-01 against OpenFOAM at t = 2 (queue 20).
    TotalPressurePatchField(
        const FvPatch& p,
        bool valueUniform,
        T valueUval,
        std::vector<T> valueVals,
        bool p0Uniform,
        T p0Uval,
        std::vector<T> p0Vals)
        : FixedValuePatchField<T>(p, valueUniform, valueUval, valueVals)
    {
        // p0 from the CONSTRUCTOR'S OWN DATA -- never this->value(): value_ is filled by evaluate(),
        // which has not run at construction, so capturing it here stored an EMPTY p0 and every update
        // ran p = 0 - 0.5*rho*|U|^2 (measured -14.52 Pa on a 100050 Pa totalPressure inlet at
        // iteration 1 -- the whole rhoTP divergence, hidden because the DEVICE arm reads its own p0
        // buffer and the only tp gate ran that arm).
        p0_.resize(static_cast<std::size_t>(p.size));
        for (label i = 0; i < p.size; ++i)
            p0_[static_cast<std::size_t>(i)] =
                p0Uniform ? p0Uval
                          : (static_cast<std::size_t>(i) < p0Vals.size() ? p0Vals[static_cast<std::size_t>(i)] : T{});
    }
    int bcCategory() const override { return 7; }                   // device: totalPressure (per-step refValue)
    // The REFERENCE this patch blends from is p0, not its current value: the device projection reads
    // refValues() into its p0 buffer (device_boundary.cuh), and value() is the written value on a restart.
    std::vector<T> refValues() const override { return p0_; }

    void updateFromFlux(const std::vector<scalar>& phip) override { phi_ = phip; }

    // OF totalPressureFvPatchScalarField::updateCoeffs, the psiName_ == "none" branch, which is the one a
    // compressible case takes unless it names psi:  operator==(p0p - 0.5*rho*(neg(phip))*magSqr(Up)).
    // neg(phi) is 1 for INFLOW (phi < 0) and 0 otherwise, so an outflow face sits at p0 exactly.
    void updateFromPatchVelocity(
        const std::vector<vector>& Ub,
        const std::vector<vector>& /*Ucell*/,
        const std::vector<scalar>& rhob) override
    {
        if constexpr (std::is_same<T, scalar>::value)
        {
            const label n = this->patch_.size;
            if (n == 0 || p0_.empty()) return;
            std::vector<T> v(static_cast<std::size_t>(n));
            for (label i = 0; i < n; ++i)
            {
                const scalar p0 = i < (label)p0_.size() ? p0_[i] : p0_.back();
                const bool inflow = i < (label)phi_.size() && phi_[i] < scalar(0);
                scalar u2 = 0;
                if (inflow && i < (label)Ub.size())
                    u2 = Ub[i].x*Ub[i].x + Ub[i].y*Ub[i].y + Ub[i].z*Ub[i].z;
                // rho defaults to 1 when the caller supplies none, which is OF's INCOMPRESSIBLE form
                // (dimensions p/rho). A compressible caller must pass rho: the two differ by a factor of
                // rho, and on rhoTP that is ~1.2.
                const scalar rw = i < (label)rhob.size() ? rhob[i] : scalar(1);
                v[i] = p0 - scalar(0.5) * rw * (inflow ? scalar(1) : scalar(0)) * u2;
            }
            this->setStoredValues(std::move(v));
        }
    }

    // totalPressureFvPatchScalarField::autoMap (:161-168): the fixedValue base, then `p0_`. `phi_` is not
    // mapped by OpenFOAM and is not state: updateFromFlux overwrites it from the live flux at every
    // updateCoeffs, so it is only RESIZED here.
    bool autoMapComplete() const override { return true; }
    void autoMap(const FvPatchFieldMapping& pm, const std::vector<T>& internal) override
    {
        FixedValuePatchField<T>::autoMap(pm, internal);
        mapFieldThrough(p0_, pm, T{});
        phi_.assign(static_cast<std::size_t>(this->patch_.size), scalar(0));
    }

    std::vector<T> mappedP0() const override { return p0_; }

    void setMappedP0(const std::vector<T>& v) override { p0_ = v; }

private:
    std::vector<T>      p0_;
    std::vector<scalar> phi_;
};

