// makePatchFieldImpl (fv_patch_field.cuh), family velocityInlets:
//     the flow-rate outlets and inlet, surfaceNormalFixedValue
// A fragment of the factory's body, included there once at its place in the chain of branches; the chain
// is first-match, so its order is the factory's. It uses the function's parameters and the locals
// declared before it, and is not a header of its own.

    if (d.type == "flowRateOutletVelocity" || d.type == "matchedFlowRateOutletVelocity")
    {
        if constexpr (std::is_same_v<T, vector>)
        {
            const std::string who = "brae: " + d.type + " on patch " + p.name;
            if (d.type == "flowRateOutletVelocity")
            {
                if (!d.hasFlowRate)
                {
                    throw std::runtime_error(who + " has neither 'volumetricFlowRate' nor 'massFlowRate' (OpenFOAM "
                                             "stops the same way, flowRateOutletVelocityFvPatchVectorField.C:79-85).");
                }
                // `rho <name>` this solver does not register: the constant rhoOutlet (.C:207-217); one it carries: that
                // field's patch values (.C:199-205)
                const FlowRateDensity rd = flowRateDensity(p, d, d.rhoOutlet, "rhoOutlet");
                if (rd.constant > 0)
                {
                    return makeScaledProfileVelocity(p, d, ScaledProfileKind::Outlet, false, d.rhoOutlet, rd.constant);
                }
                const bool isMass = d.flowRateIsMass && d.flowRateRhoName != "none";
                return makeScaledProfileVelocity(p, d, ScaledProfileKind::Outlet, isMass, d.rhoOutlet, 1, rd.field);
            }
            if (d.inletPatchName.empty())
            {
                throw std::runtime_error(who + " has no `inletPatch`, which OpenFOAM requires "
                                         "(matchedFlowRateOutletVelocityFvPatchVectorField.C:59).");
            }
            if (!d.matchedVolumetric && d.flowRateRhoName != "rho")
            {
                throw std::runtime_error(who + " asks for density field '" + d.flowRateRhoName + "'; brae looks up "
                                         "the registered 'rho' only.");
            }
            return makeScaledProfileVelocity(p, d, ScaledProfileKind::MatchedOutlet, !d.matchedVolumetric, -1.0);
        }
        else throw std::runtime_error("brae: " + d.type + " is a velocity (vector) condition");
    }
    if (d.type == "flowRateInletVelocity")
    {
        if constexpr (std::is_same_v<T, vector>)
        {
            if (!d.hasFlowRate)
                throw std::runtime_error("brae: flowRateInletVelocity on patch " + p.name +
                    " has neither 'volumetricFlowRate' nor 'massFlowRate' (OF fails the same way).");
            // `rho none;` takes OpenFOAM's volumetric branch whatever the rate was called
            // (flowRateInletVelocityFvPatchVectorField.C:208: `volumetric_ || rhoName_ == "none"` -> updateValues(one{})).
            // `rho <name>` this solver does not register: the constant rhoInlet (.C:223-233), the volumetric update at
            // the rate F/rhoInlet; one the driver carries: that field's patch values (.C:215-221); any other registered
            // one is refused (flowRateDensity)
            const FlowRateDensity rd = flowRateDensity(p, d, d.rhoInlet, "rhoInlet");
            const scalar rhoConst = rd.constant;
            const bool isMass = d.flowRateIsMass && d.flowRateRhoName != "none" && !(rhoConst > 0);
            // `extrapolateProfile true`: the cells' profile scaled to the rate (ScaledProfileVelocityPatchField), for a
            // constant rate and a read value only
            if (d.extrapolateProfile)
            {
                return makeScaledProfileVelocity(p, d, ScaledProfileKind::InletExtrapolated, isMass, d.rhoInlet,
                                                 rhoConst > 0 ? rhoConst : scalar(1), rd.field);
            }
            if (rhoConst > 0)
            {
                const Function1 f = d.flowRateFunction1.empty() ? Function1::constant(d.flowRate) : d.flowRateFunction1;
                if (!f.isConstant())
                {
                    throw std::runtime_error("brae: flowRateInletVelocity on patch " + p.name + " gives its mass rate as "
                                             "a " + std::string(f.typeName()) + " over the constant rhoInlet of `rho "
                                             + d.flowRateRhoName + "`; brae takes a constant rate there.");
                }
                return std::make_unique<FlowRateInletVelocityPatchField>(
                    p,
                    Function1::constant(f.value(0) / rhoConst),
                    false,
                    d.rhoInlet,
                    d.valueUniform,
                    d.uniformValue,
                    d.values);
            }
            // The Function1 the reader built -- `constant` or `coded`. A PatchFieldData assembled by hand
            // (the harnesses) carries only the number, which is the constant it always meant.
            auto fr = std::make_unique<FlowRateInletVelocityPatchField>(
                p,
                d.flowRateFunction1.empty() ? Function1::constant(d.flowRate) : d.flowRateFunction1,
                isMass,
                d.rhoInlet,
                d.valueUniform,
                d.uniformValue,
                d.values);
            fr->setDensityField(rd.field);
            return fr;
        }
        else throw std::runtime_error("brae: flowRateInletVelocity is a velocity (vector) BC");
    }
    if (d.type == "surfaceNormalFixedValue" || d.type == "uniformNormalFixedValue")   // U_b = refValue(scalar) * n
    {
        // OF takes a full PatchFunction1 here, sampled every updateCoeffs
        // (surfaceNormalFixedValueFvPatchVectorField.C). The reader marks the forms brae cannot
        // evaluate; building past the mark used an EMPTY value array, so every face got U_b = 0*n --
        // a silent zero inlet. The class comment said "any Function1 is ignored" and nothing enforced
        // it: the unhonoured-contract pattern this tree keeps finding.
        if (d.unsupportedFunction1 == "ramp")
            throw std::runtime_error(
                "brae: patch " + p.name + " has " + d.type + " with a time `ramp`, which this driver does not "
                "apply at every update (only simpleFoam's default driver does, on surfaceNormalFixedValue). "
                "Running would hold U_b at refValue*n with no ramp.");
        if (!d.unsupportedFunction1.empty())
            throw std::runtime_error(
                "brae: patch " + p.name + " has " + d.type + " with a "
                + (d.type == "surfaceNormalFixedValue" ? "refValue" : "uniformValue") + " brae cannot "
                "evaluate ('" + d.unsupportedFunction1 + "'). Only uniform/constant/nonuniform forms "
                "are implemented; running would set U_b = 0*n on every face where the case prescribed "
                "a variation. Replace it with a constant.");
        // OF refuses the missing entry too (PatchFunction1::New reads it unconditionally); without
        // this the same zero-inlet substitution arrives through a typo instead of a table.
        if (!d.hasNormalRef)
            throw std::runtime_error(
                "brae: patch " + p.name + " has " + d.type + " without the "
                + (d.type == "surfaceNormalFixedValue" ? "refValue" : "uniformValue") + " entry "
                "OpenFOAM requires. Building would silently run U_b = 0.");
        if constexpr (std::is_same_v<T, vector>)
        {
            auto sn = std::make_unique<SurfaceNormalFixedValuePatchField>(p, d.normalRefUniform, d.normalRefUniformValue, d.normalRefValues);
            // uniformNormalFixedValue keeps its `value` entry until the first update (see setStartValue)
            if (d.type == "uniformNormalFixedValue" && d.hasValue)
            {
                if (d.valueUniform)
                {
                    sn->setStartValue(std::vector<vector>(static_cast<std::size_t>(p.size), d.uniformValue));
                }
                else if (d.values.size() == static_cast<std::size_t>(p.size))
                {
                    sn->setStartValue(d.values);
                }
                else
                {
                    // readValueEntry assigns the list at the patch's size (fvPatchField.C:47-52, Field::assign), which
                    // fails on another
                    throw std::runtime_error("brae: uniformNormalFixedValue on patch " + p.name + " has a `value` of "
                                             + std::to_string(d.values.size()) + " values for "
                                             + std::to_string(p.size) + " faces. OpenFOAM refuses this too.");
                }
            }
            return sn;
        }
        else throw std::runtime_error("brae: surfaceNormalFixedValue/uniformNormalFixedValue is a velocity (vector) BC");
    }
