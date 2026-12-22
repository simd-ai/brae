// makePatchFieldImpl (fv_patch_field.cuh), family basic:
//     mixed, mixedEnergy
// A fragment of the factory's body, included there once at its place in the chain of branches; the chain
// is first-match, so its order is the factory's. It uses the function's parameters and the locals
// declared before it, and is not a header of its own.

    // Plain `mixed` (Robin): refValue + refGradient + valueFraction, all given by the case. Unlike
    // freestream*/inletOutlet the valueFraction is FIXED, not recomputed from the flux, so the device does
    // not need a per-step update -- the seeded vf is the answer. This is the shape basicThermo maps a
    // `mixed` T patch onto (-> mixedEnergy), which is how an external-convection wall is written.
    if (d.type == "mixed" || d.type == "mixedEnergy")
    {
        if (!d.hasValueFraction)
            throw std::runtime_error(
                "brae: patch " + p.name + " is `mixed` but has no `valueFraction` entry. OF requires all "
                "three of refValue, refGradient and valueFraction; running with a guessed blend would "
                "silently solve a different boundary condition.");
        auto mp = std::make_unique<MixedPatchField<T>>(p, d.refValueUniform, d.refValueUniformValue,
                                                      d.refValues, /*velocitySign*/ true);
        {
            std::vector<scalar> f(static_cast<std::size_t>(p.size), d.vfUniform ? d.vfUniformValue : scalar(0));
            if (!d.vfUniform)
                for (std::size_t i = 0; i < f.size() && i < d.vfValues.size(); ++i) f[i] = d.vfValues[i];
            mp->setValueFraction(std::move(f));
        }
        if (d.hasGradient)
        {
            std::vector<T> g(static_cast<std::size_t>(p.size),
                             d.gradientUniform ? d.gradientUniformValue : T{});
            if (!d.gradientUniform)
                for (std::size_t i = 0; i < g.size() && i < d.gradientValues.size(); ++i) g[i] = d.gradientValues[i];
            mp->setRefGrad(std::move(g));
        }
        // uniformMixed reads its `value` (uniformMixedFvPatchField.C:111-118); plain mixed does not (NO_READ,
        // mixedFvPatchField.C:123) and evaluates at once (:129-136)
        if (d.genericType == "uniformMixed" && d.hasValue)
        {
            if (d.valueUniform)
            {
                mp->setStartValue(std::vector<T>(static_cast<std::size_t>(p.size), d.uniformValue));
            }
            else if (d.values.size() == static_cast<std::size_t>(p.size))
            {
                mp->setStartValue(d.values);
            }
        }
        return mp;
    }
