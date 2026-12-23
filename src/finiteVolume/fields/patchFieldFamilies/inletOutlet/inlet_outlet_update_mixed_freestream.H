// fv_patch_field.cuh, family inletOutlet:
//     updateMixedFreestream, the freestream valueFraction update
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// OF freestreamVelocity::updateCoeffs / freestreamPressure::updateCoeffs -- the host form.
//
//   velocity: valueFraction = 0.5 - 0.5*(Up & nf)/mag(Up)
//   pressure: valueFraction = 0.5 + 0.5*(Up & nf)/mag(Up)
//
// `Up` is the patch's CURRENT velocity, i.e. whatever the previous evaluate left there, so calling this
// before the field is re-evaluated reproduces OpenFOAM's own one-iteration lag. A face with no flow
// (mag(Up) == 0) is refused by name: OpenFOAM divides by mag(Up) unguarded
// (freestreamVelocityFvPatchVectorField.C:106, freestreamPressureFvPatchScalarField.C:119), and the 0.5 this
// kept there is a blend it never forms. CONTROL BRAE_CONTROL_FREESTREAM_ZERO_UP_HALF=1: the 0.5, as before.
//
// Only patches that ARE mixed are touched; everything else is left alone.
template <typename T>
void updateMixedFreestream(
    std::vector<std::unique_ptr<fvPatchField<T>>>& boundary,
    const std::vector<std::vector<vector>>&        Ubnd,
    const std::vector<FvPatch>&                    patches)
{
    for (std::size_t pi = 0; pi < patches.size() && pi < boundary.size(); ++pi)
    {
        MixedPatchField<T>* mp = dynamic_cast<MixedPatchField<T>*>(boundary[pi].get());
        if (!mp) continue;
        // ONLY the freestream family, which is bcCategory 5. This used to be implied by the dynamic_cast
        // -- freestreamVelocity/freestreamPressure were the only mixed patches brae had -- and stopped
        // being implied when inletOutlet and outletInlet were reparented onto MixedPatchField to give
        // them the Robin coefficients. They are governed by the FLUX SIGN, a binary switch, not by the
        // continuous flow-angle blend below; applying this to them overwrites the valueFraction their own
        // updateFromFlux just set. Measured on sbMatched, whose outlet is inletOutlet: rAU 1.24e-02 and
        // the momentum internalCoeffs 2.76e-01 against OpenFOAM.
        if (mp->bcCategory() != 5) continue;
        if (pi >= Ubnd.size() || Ubnd[pi].size() != static_cast<std::size_t>(patches[pi].size)) continue;

        static const bool zeroUpHalf = std::getenv("BRAE_CONTROL_FREESTREAM_ZERO_UP_HALF") != nullptr;
        const scalar sign = mp->mixedVelocitySign() ? -1.0 : 1.0;
        std::vector<scalar> vf(patches[pi].size, 0.5);
        for (label i = 0; i < patches[pi].size; ++i)
        {
            const vector& Up = Ubnd[pi][i];
            const scalar mu = mag(Up);
            if (mu > 0.0)
            {
                vf[i] = 0.5 + sign * 0.5 * dot(Up, patches[pi].nf[i]) / mu;
            }
            else if (!zeroUpHalf)
            {
                throw std::runtime_error(
                    "brae: " + std::string(mp->mixedVelocitySign() ? "freestreamVelocity" : "freestreamPressure")
                    + " on patch " + patches[pi].name + ": the patch velocity is zero on face " + std::to_string(i)
                    + ". OpenFOAM's valueFraction there divides by mag(Up) = 0 "
                    "(freestreamVelocityFvPatchVectorField.C:106, freestreamPressureFvPatchScalarField.C:119), which it "
                    "does not guard; refused rather than taking 0.5.");
            }
        }
        mp->setValueFraction(std::move(vf));
    }
}

