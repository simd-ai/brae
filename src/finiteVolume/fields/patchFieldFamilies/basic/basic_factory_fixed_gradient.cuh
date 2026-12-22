// makePatchFieldImpl (fv_patch_field.cuh), family basic:
//     fixedGradient, gradientEnergy
// A fragment of the factory's body, included there once at its place in the chain of branches; the chain
// is first-match, so its order is the factory's. It uses the function's parameters and the locals
// declared before it, and is not a header of its own.

    if (d.type == "fixedGradient" || d.type == "gradientEnergy")
    {
        if (!d.hasGradient)
            throw std::runtime_error("brae: patch " + p.name + " is fixedGradient but has no 'gradient' entry.");
        auto fg = std::make_unique<FixedGradientPatchField<T>>(p, d.gradientUniform, d.gradientUniformValue, d.gradientValues);
        // uniformFixedGradient reads its `value` (uniformFixedGradientFvPatchField.C:74-81); plain fixedGradient does not
        // (NO_READ, fixedGradientFvPatchField.C:88) and evaluates at once (:91-94)
        if (d.genericType == "uniformFixedGradient" && d.hasValue)
        {
            if (d.valueUniform)
            {
                fg->setStartValue(std::vector<T>(static_cast<std::size_t>(p.size), d.uniformValue));
            }
            else if (d.values.size() == static_cast<std::size_t>(p.size))
            {
                fg->setStartValue(d.values);
            }
        }
        return fg;
    }
