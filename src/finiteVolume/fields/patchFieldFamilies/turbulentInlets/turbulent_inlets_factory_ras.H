// makePatchFieldImpl (fv_patch_field.cuh), family turbulentInlets:
//     the RAS inlets
// A fragment of the factory's body, included there once at its place in the chain of branches; the chain
// is first-match, so its order is the factory's. It uses the function's parameters and the locals
// declared before it, and is not a header of its own.

    // turbulent-inlet BCs (inletOutlet-derived): inflow value computed from U/k by the solver (applyTurbulentInlets);
    // here we build an inletOutlet placeholder from the written `value` so buildField succeeds.
    if (d.type == "turbulentIntensityKineticEnergyInlet" || d.type == "turbulentMixingLengthDissipationRateInlet"
        || d.type == "turbulentMixingLengthFrequencyInlet")
    {
        // The file's `value` is the SEED only. OF recomputes refValue in updateCoeffs from the current U
        // or k, so the patch carries the rule and its coefficient rather than the written number.
        const bool ki = (d.type == "turbulentIntensityKineticEnergyInlet");
        const auto kind = ki ? TurbulentInletPatchField<T>::intensityK
                             : (d.type == "turbulentMixingLengthDissipationRateInlet"
                                ? TurbulentInletPatchField<T>::mixingLengthEpsilon
                                : TurbulentInletPatchField<T>::mixingLengthOmega);
        // OpenFOAM's own construction checks on the dissipation inlet: mixingLength >= SMALL (:89,
        // getCheck ge(SMALL)) and Cmu >= SMALL (:91, getCheckOrDefault) are FatalIOErrors there.
        if (kind == TurbulentInletPatchField<T>::mixingLengthEpsilon)
        {
            if (!(d.mixingLength >= 1e-15))
                throw std::runtime_error(
                    "brae: turbulentMixingLengthDissipationRateInlet on patch '" + d.name
                    + "': mixingLength must be >= SMALL (OpenFOAM refuses it at construction).");
            if (!(d.Cmu >= 1e-15))
                throw std::runtime_error(
                    "brae: turbulentMixingLengthDissipationRateInlet on patch '" + d.name
                    + "': Cmu must be >= SMALL (OpenFOAM refuses it at construction).");
        }
        return std::make_unique<TurbulentInletPatchField<T>>(
            p, d.valueUniform, d.uniformValue, d.values, kind, ki ? d.intensity : d.mixingLength, d.Cmu);
    }
