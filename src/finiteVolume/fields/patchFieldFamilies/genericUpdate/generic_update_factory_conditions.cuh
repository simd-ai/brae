// makePatchFieldImpl (fv_patch_field.cuh), family genericUpdate:
//     fixedShearStress, pressurePIDControlInletVelocity, fluxCorrectedVelocity
// A fragment of the factory's body, included there once at its place in the chain of branches; the chain
// is first-match, so its order is the factory's. It uses the function's parameters and the locals
// declared before it, and is not a header of its own.

    // fixedShearStress (fixedShearStressFvPatchVectorField.C:49-60): `tau` getOrDefault Zero, `value` not read
    if (d.type == "fixedShearStress")
    {
        if constexpr (std::is_same<T, vector>::value)
        {
            const std::string who = "brae: U patch '" + p.name + "' (fixedShearStress): ";
            if (!(genericUpdateCarried() & carriesFixedShearStress))
            {
                throw std::runtime_error(who + "its value is recomputed from the momentum transport's nuEff on the patch "
                                         "and the cells at every updateCoeffs (fixedShearStressFvPatchVectorField.C:99-126), "
                                         "which this solver does not do. Refusing rather than hold the patch at its cells' "
                                         "values.");
            }
            const FoamDict e = patchEntryDict(d.sourcePath, p.name, who);
            vector tau0{0, 0, 0};
            if (literalEntry(e, "tau"))
            {
                tau0 = requiredVectorEntry(e, "tau", who, "fixedShearStressFvPatchVectorField.C:57");
            }
            return std::make_unique<FixedShearStressPatchField>(
                p,
                tau0);
        }
        else
        {
            throw std::runtime_error("brae: fixedShearStress is a vector condition (patch " + p.name + ").");
        }
    }
    // pressurePIDControlInletVelocity (pressurePIDControlInletVelocityFvPatchVectorField.C:125-150)
    if (d.type == "pressurePIDControlInletVelocity")
    {
        if constexpr (std::is_same<T, vector>::value)
        {
            const std::string who = "brae: U patch '" + p.name + "' (pressurePIDControlInletVelocity): ";
            if (!(genericUpdateCarried() & carriesPressurePIDControl))
            {
                throw std::runtime_error(who + "its inflow is recomputed by a PID controller on the pressure drop between "
                                         "two face zones at every updateCoeffs, with its error carried from one time step "
                                         "to the next (pressurePIDControlInletVelocityFvPatchVectorField.C:211-332), which "
                                         "this solver does not do. Refusing rather than hold the patch at its file value.");
            }
            const FoamDict e = patchEntryDict(d.sourcePath, p.name, who);
            const auto word = [&](
                const std::string& key,
                const std::string& dflt,
                bool required) -> std::string
            {
                const std::vector<std::string>* v = literalEntry(e, key);
                if (!v || v->empty())
                {
                    if (required)
                    {
                        throw std::runtime_error(who + "Required entry '" + key + "' missing (.C:" +
                                                 std::string(key == "upstream" ? "134" : "135") + ").");
                    }
                    return dflt;
                }
                return v->back();
            };
            const auto optionalScalar = [&](
                const std::string& key,
                scalar dflt) -> scalar
            {
                return literalEntry(e, key) ? requiredScalarEntry(e, key, who, "pressurePIDControlInletVelocity") : dflt;
            };
            PressurePIDControlInletVelocityPatchField::Controls c;
            c.upstream = word("upstream", "", true);
            c.downstream = word("downstream", "", true);
            c.deltaP = requiredScalarEntry(e, "deltaP", who, ".C:138");
            c.shapeFactor = optionalScalar("shapeFactor", 0);
            c.pName = word("p", "p", false);
            c.rhoName = word("rho", "none", false);
            c.P = requiredScalarEntry(e, "P", who, ".C:141");
            c.I = requiredScalarEntry(e, "I", who, ".C:142");
            c.D = requiredScalarEntry(e, "D", who, ".C:143");
            c.error = optionalScalar("error", 0);
            c.errorIntegral = optionalScalar("errorIntegral", 0);
            // CONTROL BRAE_CONTROL_PID_RESTART_STATE_UNREAD=1: a restart's error and errorIntegral left at zero (the restart
            // arm's control; a start from a file without them is unchanged)
            static const bool stateUnread = std::getenv("BRAE_CONTROL_PID_RESTART_STATE_UNREAD") != nullptr;
            if (stateUnread)
            {
                c.error = 0;
                c.errorIntegral = 0;
            }
            // the drivers that carry it hand it their own p and flux; another name would be another field
            if (c.pName != "p")
            {
                throw std::runtime_error(who + "names `p " + c.pName + "`; brae hands it the solver's own p.");
            }
            if (d.phiName != "phi")
            {
                throw std::runtime_error(who + "names `phi " + d.phiName + "`; brae hands it the solver's own flux, phi.");
            }
            const std::map<std::string, std::vector<label>> zones = readCaseFaceZones(d.sourcePath, who);
            const auto zoneFaces = [&](const std::string& name) -> std::vector<label>
            {
                const auto it = zones.find(name);
                if (it == zones.end())
                {
                    // mesh.faceZones()[name] stops on a zone that is not there (.C:40 of the Templates)
                    throw std::runtime_error(who + "faceZone '" + name + "' is not in constant/polyMesh/faceZones.");
                }
                return it->second;
            };
            c.upstreamFaces = zoneFaces(c.upstream);
            c.downstreamFaces = zoneFaces(c.downstream);
            return std::make_unique<PressurePIDControlInletVelocityPatchField>(
                p,
                d.valueUniform,
                d.uniformValue,
                d.values,
                std::move(c));
        }
        else
        {
            throw std::runtime_error("brae: pressurePIDControlInletVelocity is a vector condition (patch " + p.name + ").");
        }
    }
    // fluxCorrectedVelocity (fluxCorrectedVelocityFvPatchVectorField.C:68-78): zeroGradient's dictionary constructor,
    // `phi` and `rho` getOrDefault "phi" and "rho"
    if (d.type == "fluxCorrectedVelocity")
    {
        if constexpr (std::is_same<T, vector>::value)
        {
            const std::string who = "brae: U patch '" + p.name + "' (fluxCorrectedVelocity): ";
            if (!(genericUpdateCarried() & carriesFluxCorrectedVelocity))
            {
                throw std::runtime_error(who + "its evaluate replaces the normal component with the flux's at every "
                                         "evaluate (fluxCorrectedVelocityFvPatchVectorField.C:90-121), which this solver does "
                                         "not do. Refusing rather than run it as the zeroGradient it derives from.");
            }
            // phi and rho name the fields its evaluate looks up (.C:76-77, :104, :114); the drivers that carry it hand it
            // their own flux and registered rho
            if (d.phiName != "phi")
            {
                throw std::runtime_error(who + "names `phi " + d.phiName + "`; brae hands it the solver's own flux, phi.");
            }
            if (d.flowRateRhoName != "rho")
            {
                throw std::runtime_error(who + "names `rho " + d.flowRateRhoName + "`; brae hands it the registered rho.");
            }
            return std::make_unique<FluxCorrectedVelocityPatchField>(p);
        }
        else
        {
            throw std::runtime_error("brae: fluxCorrectedVelocity is a vector condition (patch " + p.name + ").");
        }
    }
