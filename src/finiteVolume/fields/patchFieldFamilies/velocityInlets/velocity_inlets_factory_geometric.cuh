// makePatchFieldImpl (fv_patch_field.cuh), family velocityInlets:
//     swirlInletVelocity, cylindricalInletVelocity, swirlFlowRateInletVelocity
// A fragment of the factory's body, included there once at its place in the chain of branches; the chain
// is first-match, so its order is the factory's. It uses the function's parameters and the locals
// declared before it, and is not a header of its own.

    if (d.type == "swirlInletVelocity" || d.type == "cylindricalInletVelocity" || d.type == "swirlFlowRateInletVelocity")
    {
        if constexpr (std::is_same_v<T, vector>)
        {
            const std::string who = "brae: " + d.type + " on patch " + p.name;
            if (!d.hasValue)
                throw std::runtime_error(who + " has no `value`, which OpenFOAM reads MUST_READ.");
            if (p.Cf.size() < static_cast<std::size_t>(p.size) || p.nf.size() < static_cast<std::size_t>(p.size))
                throw std::runtime_error(who + ": the patch carries no face centres or normals to form it from.");
            const bool swirl = d.type == "swirlInletVelocity";
            const bool cylindrical = d.type == "cylindricalInletVelocity";
            std::vector<std::string> keys;
            if (swirl)
            {
                keys = {"axialVelocity", "radialVelocity", "tangentialVelocity"};
            }
            else if (cylindrical)
            {
                keys = {"axialVelocity", "radialVelocity", "rpm"};
            }
            else
            {
                keys = {"flowRate", "rpm"};
            }
            std::map<std::string, Function1> f1;
            for (const std::string& k : keys)
            {
                const auto bad = d.geomF1Unparsed.find(k);
                if (bad != d.geomF1Unparsed.end())
                    throw std::runtime_error(who + " gives `" + k + "` as `" + bad->second + "`; brae reads `constant`, "
                                             "a bare value, `table` and `polynomial` there.");
                const auto it = d.geomF1.find(k);
                if (it == d.geomF1.end())
                {
                    if (swirl && k == "tangentialVelocity" && d.tvUnparsed)
                        throw std::runtime_error(who + " gives `tangentialVelocity` before its `type`; brae reads it "
                                                 "after the type only.");
                    throw std::runtime_error(who + " has no `" + k + "`, which OpenFOAM requires (Function1::New).");
                }
                // the time Function1s are sampled at each updateCoeffs (cylindricalInletVelocity...C:135,
                // swirlFlowRateInletVelocity...C:156), which no driver here repeats for this patch
                if (!swirl && !it->second.isConstant())
                    throw std::runtime_error(who + " gives `" + k + "` as a " + it->second.typeName() + " of time; brae "
                                             "forms this condition once and takes constant Function1s only. Refusing "
                                             "rather than holding it at one time's value.");
                f1.emplace(k, it->second);
            }
            // swirlFlowRate looks phi up to tell a volumetric flux from a mass one (.C:168-190); brae's drivers that
            // accept it hand a volumetric one (frozen_bc_guard.cuh)
            if (!swirl && !cylindrical && d.phiName != "phi")
                throw std::runtime_error(who + " names `phi " + d.phiName + "`; brae reads the solver's `phi` only.");
            vector origin = d.geomOrigin;
            vector axis = d.geomAxis;
            if (swirl || cylindrical)
            {
                if (!d.hasGeomOrigin)
                    throw std::runtime_error(who + " has no `origin`, which OpenFOAM requires.");
                if (!d.hasGeomAxis)
                    throw std::runtime_error(who + " has no `axis`, which OpenFOAM requires.");
            }
            else
            {
                if (!d.hasGeomOrigin)
                {
                    origin = GeometricInletVelocityPatchField::areaCentre(p);
                }
                if (!d.hasGeomAxis)
                {
                    axis = GeometricInletVelocityPatchField::inwardAxis(p);
                }
            }
            // a zero axis is a division by zero in swirlInlet and cylindrical (axis_/mag(axis_)); swirlFlowRate leaves
            // its value untouched then (.C:152). Neither is carried.
            if (mag(axis) == scalar(0))
                throw std::runtime_error(who + " has a zero `axis`.");
            std::vector<vector> readValue = d.valueUniform
                ? std::vector<vector>(static_cast<std::size_t>(p.size), d.uniformValue) : d.values;
            if (readValue.size() != static_cast<std::size_t>(p.size))
                throw std::runtime_error(who + " has a `value` of " + std::to_string(readValue.size())
                                         + " vectors for " + std::to_string(p.size) + " faces.");
            const GeometricInletKind kind = swirl ? GeometricInletKind::Swirl
                                          : (cylindrical ? GeometricInletKind::Cylindrical
                                                         : GeometricInletKind::SwirlFlowRate);
            auto made = std::make_unique<GeometricInletVelocityPatchField>(p, kind, origin, axis, std::move(f1),
                                                                           std::move(readValue));
            made->setThermoRho(kind == GeometricInletKind::SwirlFlowRate && d.flowRateRhoName == "thermo:rho");
            return made;
        }
        else
        {
            throw std::runtime_error("brae: " + d.type + " on patch " + p.name
                                     + " is a VELOCITY condition and the field is not a vector.");
        }
    }
