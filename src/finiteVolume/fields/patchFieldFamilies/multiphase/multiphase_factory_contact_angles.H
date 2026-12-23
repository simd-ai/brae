// makePatchFieldImpl (fv_patch_field.cuh), family multiphase:
//     the contact angles
// A fragment of the factory's body, included there once at its place in the chain of branches; the chain
// is first-match, so its order is the factory's. It uses the function's parameters and the locals
// declared before it, and is not a header of its own.

    if constexpr (std::is_same_v<T, scalar>)
    {
        if (d.type == "constantAlphaContactAngle")
        {
            if (d.contactTheta0 < scalar(0))
                throw std::runtime_error(
                    "brae: patch " + p.name + " is constantAlphaContactAngle but has no `theta0`. "
                    "OpenFOAM reads it with get<scalar> and has no default; a contact angle nobody "
                    "chose would set the wall's wetting behaviour.");
            //   BRAE_CONTROL_CONTACT_ANGLE_GRADIENT_IGNORED=1: a gate's CONTROL, deliberately wrong -- the
            //   file's gradient dropped, so a restart begins with a zero wall gradient.
            static const bool gradientIgnored =
                std::getenv("BRAE_CONTROL_CONTACT_ANGLE_GRADIENT_IGNORED") != nullptr;
            return std::make_unique<ConstantAlphaContactAnglePatchField>(
                p,
                d.contactTheta0,
                d.contactLimit,
                d.hasGradient && !gradientIgnored,
                d.gradientUniform,
                d.gradientUniformValue,
                d.gradientValues);
        }
        // the moving contact angles (DynamicAlphaContactAnglePatchField, TimeVaryingAlphaContactAnglePatchField): their
        // scalars read with dict.get<scalar>, no default (dynamicAlphaContactAngleFvPatchScalarField.C:75-78,
        // timeVaryingAlphaContactAngleFvPatchScalarField.C:79-82), the limit and the gradient as the constant angle's
        if (d.type == "dynamicAlphaContactAngle" || d.type == "timeVaryingAlphaContactAngle")
        {
            const std::string who = "brae: " + d.type + " on patch " + p.name + ": ";
            const FoamDict e = patchEntryDict(d.sourcePath, p.name, who);
            const std::string where = d.type + "FvPatchScalarField.C, no default";
            if (d.type == "dynamicAlphaContactAngle")
            {
                return std::make_unique<DynamicAlphaContactAnglePatchField>(
                    p,
                    requiredScalarEntry(e, "theta0", who, where),
                    requiredScalarEntry(e, "uTheta", who, where),
                    requiredScalarEntry(e, "thetaA", who, where),
                    requiredScalarEntry(e, "thetaR", who, where),
                    d.contactLimit,
                    d.hasGradient,
                    d.gradientUniform,
                    d.gradientUniformValue,
                    d.gradientValues);
            }
            return std::make_unique<TimeVaryingAlphaContactAnglePatchField>(
                p,
                requiredScalarEntry(e, "t0", who, where),
                requiredScalarEntry(e, "thetaT0", who, where),
                requiredScalarEntry(e, "te", who, where),
                requiredScalarEntry(e, "thetaTe", who, where),
                d.contactLimit,
                d.hasGradient,
                d.gradientUniform,
                d.gradientUniformValue,
                d.gradientValues);
        }
    }
