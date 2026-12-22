// makePatchFieldImpl (fv_patch_field.cuh), family basic:
//     directionMixed and the fixedValue family
// A fragment of the factory's body, included there once at its place in the chain of branches; the chain
// is first-match, so its order is the factory's. It uses the function's parameters and the locals
// declared before it, and is not a header of its own.

    if (d.type == "directionMixed")
    {
        if constexpr (std::is_same_v<T, vector>)
        {
            // refValue, refGradient and valueFraction are all read with Field(name, dict, size), which requires
            // them (directionMixedFvPatchField.C:82-84)
            if (!d.hasRefValue || !d.hasGradient || !d.hasDmVf)
            {
                throw std::runtime_error("brae: directionMixed on patch " + p.name + " lacks `refValue`, "
                                         "`refGradient` or `valueFraction`, which OpenFOAM requires "
                                         "(directionMixedFvPatchField.C:82-84).");
            }
            const std::size_t n = static_cast<std::size_t>(p.size);
            const auto perFace = [&](bool uniform, const auto& u, const auto& list, const char* what)
            {
                using V = std::decay_t<decltype(u)>;
                if (uniform)
                {
                    return std::vector<V>(n, u);
                }
                if (list.size() != n)
                {
                    throw std::runtime_error("brae: directionMixed on patch " + p.name + ": `" + what + "` has "
                                             + std::to_string(list.size()) + " values for " + std::to_string(n)
                                             + " faces.");
                }
                return std::vector<V>(list.begin(), list.end());
            };
            // BRAE_CONTROL_DIRECTION_MIXED_FIX_ALL=1: a gate's CONTROL, deliberately wrong -- valueFraction I on every
            // face, every component fixed at refValue (the bc row's wrong form)
            static const bool fixAll = std::getenv("BRAE_CONTROL_DIRECTION_MIXED_FIX_ALL") != nullptr;
            std::vector<symmTensor> vf = perFace(d.dmVfUniform, d.dmVfUniformValue, d.dmVfValues, "valueFraction");
            if (fixAll)
            {
                vf.assign(n, symmTensor{1, 0, 0, 1, 0, 1});
            }
            return std::make_unique<DirectionMixedPatchField>(
                p,
                perFace(d.refValueUniform, d.refValueUniformValue, d.refValues, "refValue"),
                perFace(d.gradientUniform, d.gradientUniformValue, d.gradientValues, "refGradient"),
                std::move(vf));
        }
        else
        {
            throw std::runtime_error("brae: patch " + p.name + " is directionMixed on a field that is not a vector; "
                                     "brae carries directionMixed on a vector field only.");
        }
    }
    if (d.type == "fixedValue" && d.hasProfile)
        return makeFixedProfile<T>(p, d);
    if (d.type == "fixedValue" || d.type == "uniformFixedValue" || d.type == "codedFixedValue"
     || d.type == "fixedEnergy")   // fixedEnergy: fixedValue on he -- see the energy-family note above
        // uniformFixedValue: steady constant = fixedValue. codedFixedValue: seed with `value`; the NVRTC device kernel
        // (device_coded_bc) OVERWRITES this patch's refValue each step from the compiled `code` snippet (the driver
        // parses the code + wires the solver's coded-BC apply). Building it as fixedValue makes buildField/buildDeviceBoundary succeed.
        return std::make_unique<FixedValuePatchField<T>>(p, d.valueUniform, d.uniformValue, d.values);
