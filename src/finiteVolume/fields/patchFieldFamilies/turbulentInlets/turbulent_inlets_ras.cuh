// fv_patch_field.cuh, family turbulentInlets:
//     the RAS inlets derived from inletOutlet
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// The two RAS inlets that derive from inletOutlet in OpenFOAM and recompute their refValue every
// updateCoeffs. They differ from a plain inletOutlet in exactly that: the flux switch is the base's, the
// inflow VALUE is not read from the case file but computed from the current U (for k) or the current k
// (for epsilon/omega). Reading the file's `value` and keeping it is what a solver does when it never calls
// updateCoeffs, and it leaves the inlet frozen at whatever state the case was written in.
//   turbulentIntensityKineticEnergyInletFvPatchScalarField.C:      refValue = 1.5*sqr(intensity)*magSqr(Up)
//   turbulentMixingLengthDissipationRateInletFvPatchScalarField.C: refValue = (Cmu^0.75/L)*pow(kp, 1.5)
//   turbulentMixingLengthFrequencyInletFvPatchScalarField.C:       refValue = sqrt(kp)/(Cmu^0.25*L)
//
// WHOSE Cmu. Queue item 13d read these as taking their own patch `Cmu`; the source says the model's
// comes first. The dissipation inlet reads a patch `Cmu` (default 0.09) at construction
// (...DissipationRateInlet...C:91) and then, every updateCoeffs, replaces it with the turbulence
// model's coeffDict entry when there is one (:149, `coeffDict().getOrDefault("Cmu", Cmu_)`; the header
// spells the precedence out at .H:84-85). The frequency inlet never reads a patch entry:
// `coeffDict().getOrDefault("Cmu", 0.09)` (...FrequencyInlet...C:137-138). Neither reads betaStar.
// kEpsilon's constructor ADDS Cmu to its coeffDict (kEpsilon.C:102-108 getOrAddToDict, which writes the
// default into the dict when absent, dimensionedType.C:389), so under kEpsilon the patch entry is dead
// and the inlet's Cmu is the model's; kOmegaSST adds none, so the omega inlet takes kOmegaSSTCoeffs
// { Cmu } or 0.09 -- brae handed it betaStar, which is 0.09 at the defaults and not otherwise. Measured
// on rhoSST at t=1 with kOmegaSSTCoeffs { Cmu 0.12; }: the inlet omega 399.30 where OpenFOAM writes
// 371.59 (7.5e-02), the field 1.73e-03; with { betaStar 0.11; }: 379.76 against 399.30 (4.9e-02), the
// field 1.21e-03 (tests/rho_turbinlet_cmu_vs_openfoam.sh).
template <typename T>
class TurbulentInletPatchField : public InletOutletPatchField<T>
{
public:
    // autoMap: TRUE from InletOutletPatchField -> MixedPatchField, correctly. All three OpenFOAM inlets this
    // serves hold per-patch scalars only and override no autoMap; refValue is rebuilt from U or k and
    // valueFraction from the flux at every assembly, and a short input throws. (OpenFOAM's OTHER
    // turbulentInlet -- the random-fluctuation one -- is a different class, unported, and it DOES need its
    // own map: turbulentInletFvPatchField.C:121-129 maps referenceField_ and leaves the RNG state alone.)
    enum Kind { intensityK, mixingLengthEpsilon, mixingLengthOmega };

    TurbulentInletPatchField(
        const FvPatch& p,
        bool           uniform,
        T              uval,
        std::vector<T> vals,
        Kind           kind,
        scalar         coefficient,
        scalar         patchCmu)
        : InletOutletPatchField<T>(p, uniform, uval, std::move(vals)),
          kind_(kind),
          coefficient_(coefficient),
          patchCmu_(patchCmu)
    {}

    // OpenFOAM's precedence, per inlet: the model's coeffDict entry when it has one, else the patch's
    // own (dissipation, :91/:149) or the literal 0.09 (frequency, :137-138).
    scalar effectiveCmu(
        scalar coeffDictCmu,
        bool   coeffDictHasCmu) const
    {
        if (coeffDictHasCmu) return coeffDictCmu;
        return (kind_ == mixingLengthEpsilon) ? patchCmu_ : scalar(0.09);
    }

    void updateTurbulentInlet(
        const std::vector<vector>& Up,
        const std::vector<scalar>& kp,
        scalar                     coeffDictCmu,
        bool                       coeffDictHasCmu) override
    {
        if constexpr (std::is_same<T, scalar>::value)
        {
            const scalar Cmu = effectiveCmu(coeffDictCmu, coeffDictHasCmu);
            const bool fromU = (kind_ == intensityK);
            const std::size_t have = fromU ? Up.size() : kp.size();
            // REFUSE rather than fill what is missing with zeros. A short source array here would leave
            // part of the inlet at refValue = 0 -- a silent no-turbulence inlet, which is exactly the
            // kind of substitution that took four measurements to find the last time it happened.
            if (have < static_cast<std::size_t>(this->patch_.size))
            {
                throw std::runtime_error(
                    std::string("turbulent inlet on patch '") + this->patch_.name
                    + "': updateCoeffs needs " + (fromU ? "U" : "k")
                    + " on every face of the patch, and was given fewer. Refusing rather than "
                      "computing an inlet value from a field that is not there.");
            }
            std::vector<scalar> r(this->patch_.size, scalar{0});
            for (label i = 0; i < this->patch_.size; ++i)
            {
                if (fromU)
                {
                    r[i] = 1.5 * (coefficient_ * coefficient_) * magSqr(Up[i]);
                }
                else if (kind_ == mixingLengthEpsilon)
                {
                    r[i] = (std::pow(Cmu, 0.75) / coefficient_) * std::pow(kp[i], 1.5);
                }
                else
                {
                    r[i] = std::sqrt(kp[i]) / (std::pow(Cmu, 0.25) * coefficient_);
                }
            }
            this->setRefValues(std::move(r));
        }
        else
        {
            (void)Up;
            (void)kp;
            (void)coeffDictCmu;
            (void)coeffDictHasCmu;
        }
    }

    int    turbulentInletKind() const override { return static_cast<int>(kind_); }
    scalar turbulentInletCoefficient() const override { return coefficient_; }

private:
    Kind   kind_;
    scalar coefficient_;      // intensity, or mixingLength
    scalar patchCmu_;         // the dissipation inlet's own `Cmu` entry (default 0.09); see effectiveCmu
};


