// makePatchFieldImpl (fv_patch_field.cuh), family pressureVelocity:
//     the pressure-driven velocity inlets
// A fragment of the factory's body, included there once at its place in the chain of branches; the chain
// is first-match, so its order is the factory's. It uses the function's parameters and the locals
// declared before it, and is not a header of its own.

    if (d.type == "pressureInletVelocity" || d.type == "pressureInletUniformVelocity"
        || d.type == "pressureDirectedInletVelocity" || d.type == "pressureDirectedInletOutletVelocity"
        || d.type == "pressureNormalInletOutletVelocity")
    {
        if constexpr (std::is_same_v<T, vector>)
        {
            const std::string who = "brae: " + d.type + " on patch " + p.name;
            if (!d.hasValue)
                throw std::runtime_error(who + " has no `value`, which OpenFOAM reads MUST_READ.");
            // the flux is looked up by name (its .C, lookupPatchField(phiName_)): brae's drivers hand it `phi` only
            if (d.phiName != "phi")
                throw std::runtime_error(who + " names `phi " + d.phiName + "`; brae hands this condition the "
                                         "solver's `phi` only.");
            // ...and under a mass flux it divides by the registered rho's patch values, looked up by `rho`
            if (d.flowRateRhoName != "rho")
                throw std::runtime_error(who + " names `rho " + d.flowRateRhoName + "`; brae divides a mass flux by "
                                         "the registered `rho` only.");
            const bool directed = d.type == "pressureDirectedInletVelocity"
                               || d.type == "pressureDirectedInletOutletVelocity";
            std::vector<vector> dir;
            if (directed)
            {
                if (!d.inletDirectionForm.empty())
                    throw std::runtime_error(who + " gives `inletDirection` starting `" + d.inletDirectionForm
                                             + "`; OpenFOAM reads a vectorField there (uniform or nonuniform).");
                if (!d.hasInletDirection)
                    throw std::runtime_error(who + " has no `inletDirection`, which OpenFOAM requires.");
                dir = d.inletDirectionUniform
                    ? std::vector<vector>(static_cast<std::size_t>(p.size), d.inletDirectionUniformValue)
                    : d.inletDirectionValues;
                if (dir.size() != static_cast<std::size_t>(p.size))
                    throw std::runtime_error(who + " has an `inletDirection` of " + std::to_string(dir.size())
                                             + " vectors for " + std::to_string(p.size) + " faces.");
            }
            std::vector<vector> readValue = d.valueUniform
                ? std::vector<vector>(static_cast<std::size_t>(p.size), d.uniformValue) : d.values;
            if (readValue.size() != static_cast<std::size_t>(p.size))
                throw std::runtime_error(who + " has a `value` of " + std::to_string(readValue.size())
                                         + " vectors for " + std::to_string(p.size) + " faces.");
            const PressureFluxKind kind =
                d.type == "pressureInletVelocity" ? PressureFluxKind::Inlet
                : d.type == "pressureInletUniformVelocity" ? PressureFluxKind::InletUniform
                : d.type == "pressureDirectedInletVelocity" ? PressureFluxKind::Directed
                : d.type == "pressureDirectedInletOutletVelocity" ? PressureFluxKind::DirectedInletOutlet
                : PressureFluxKind::NormalInletOutlet;
            return std::make_unique<PressureFluxVelocityPatchField>(p, kind, std::move(dir), std::move(readValue));
        }
        else
        {
            throw std::runtime_error("brae: " + d.type + " on patch " + p.name
                                     + " is a VELOCITY condition and the field is not a vector.");
        }
    }
