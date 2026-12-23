// makePatchFieldImpl (fv_patch_field.cuh), family constraint:
//     maxwellSlipU, partialSlip, fixedNormalSlip
// A fragment of the factory's body, included there once at its place in the chain of branches; the chain
// is first-match, so its order is the factory's. It uses the function's parameters and the locals
// declared before it, and is not a header of its own.

    // maxwellSlipU (rhoCentralFoam's BCs), on a solver that does not build its own: built where the driver recomputes it
    // (MaxwellSlipScope, rhoSimpleFoam), from its dictionary constructor (maxwellSlipUFvPatchVectorField.C:76-123)
    if (d.type == "maxwellSlipU")
    {
        if constexpr (std::is_same<T, vector>::value)
        {
            const std::string who = "brae: U patch '" + p.name + "' (maxwellSlipU): ";
            if (!maxwellSlipCarried())
            {
                throw std::runtime_error(who + "its valueFraction and refValue are recomputed from mu, rho and psi at "
                                         "every update (maxwellSlipUFvPatchVectorField.C:148-192), which this driver does "
                                         "not do; rhoSimpleFoam and rhoCentralFoam carry it. Refusing rather than hold the "
                                         "patch at the values it was built with.");
            }
            const FoamDict e = patchEntryDict(d.sourcePath, p.name, who);
            const std::pair<const char*, const char*> names[] = {{"T", "T"}, {"rho", "rho"}, {"psi", "thermo:psi"},
                                                                 {"mu", "thermo:mu"}, {"tauMC", "tauMC"}};
            for (const auto& nm : names)
            {
                const std::vector<std::string>* v = literalEntry(e, nm.first);
                if (v && !v->empty() && v->front() != nm.second)
                {
                    throw std::runtime_error(who + "it names " + nm.first + " `" + v->front() + "`; this solver's is `"
                                             + nm.second + "`.");
                }
            }
            const scalar a = requiredScalarEntry(e, "accommodationCoeff", who, "maxwellSlipUFvPatchVectorField.C:91");
            if (std::fabs(a) < 1.0e-15 || std::fabs(a) > 2.0)
            {
                throw std::runtime_error(who + "unphysical accommodationCoeff_ specified(0 < accommodationCoeff_ <= 1) "
                                         "(maxwellSlipUFvPatchVectorField.C:96-106).");
            }
            // thermalCreep and curvature default on (:93-94). The curvature term reads tauMC (:182-189), a field only
            // rhoCentralFoam registers (rhoCentralFoam.C:221): OpenFOAM's rhoSimpleFoam stops at its first update with
            // "failed lookup of tauMC" (v2412, run 2026-12-15). Thermal creep (:170-180) the driver forms
            // (DeviceSimpleSolver::updateMaxwellSlipU)
            if (e.switchOr("curvature", true))
            {
                throw std::runtime_error(who + "curvature is on (its default): the term reads tauMC, which only "
                                         "rhoCentralFoam registers (rhoCentralFoam.C:221), so OpenFOAM's own run of this "
                                         "solver stops at the patch's first update (failed lookup of tauMC).");
            }
            const bool thermalCreep = e.switchOr("thermalCreep", true);
            // Uwall, a vectorField (:92): the uniform form, the one its write gives a uniform wall velocity
            const std::vector<std::string>* uw = literalEntry(e, "Uwall");
            std::vector<scalar> uwc;
            if (uw && uw->size() > 1 && uw->front() == "uniform")
            {
                std::string joined;
                for (std::size_t i = 1; i < uw->size(); ++i)
                {
                    joined += " " + (*uw)[i];
                }
                static const std::regex num(R"([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)");
                for (std::sregex_iterator it(joined.begin(), joined.end(), num), end; it != end; ++it)
                {
                    uwc.push_back(foamReadScalar(it->str()));
                }
            }
            if (uwc.size() != 3)
            {
                throw std::runtime_error(who + "its Uwall is not `uniform (x y z)`, the only form this port reads.");
            }
            if (!d.hasValue)
            {
                throw std::runtime_error(who + "it has no `value`: OpenFOAM's constructor then leaves the patch's values "
                                         "unset (maxwellSlipUFvPatchVectorField.C:108-122).");
            }
            const std::size_t n = static_cast<std::size_t>(p.size);
            const bool both = d.hasRefValue && d.hasValueFraction;
            std::vector<vector> value(n);
            std::vector<scalar> fraction(n);
            std::vector<vector> reference(n);
            for (std::size_t i = 0; i < n; ++i)
            {
                value[i] = d.valueUniform ? d.uniformValue : d.values.at(i);
                fraction[i] = both ? (d.vfUniform ? d.vfUniformValue : d.vfValues.at(i)) : scalar(1);
                reference[i] = both ? (d.refValueUniform ? d.refValueUniformValue : d.refValues.at(i)) : value[i];
            }
            return std::make_unique<MaxwellSlipUPatchField>(
                p,
                std::move(fraction),
                std::move(reference),
                std::vector<vector>(n, vector{uwc[0], uwc[1], uwc[2]}),
                a,
                thermalCreep,
                std::move(value));
        }
        else
        {
            throw std::runtime_error("brae: maxwellSlipU on patch " + p.name + " of a non-vector field.");
        }
    }
    if (d.type == "partialSlip" || d.type == "fixedNormalSlip")
    {
        if constexpr (std::is_same<T, vector>::value)
        {
            const std::size_t n = static_cast<std::size_t>(p.size);
            const bool partial = d.type == "partialSlip";
            std::vector<scalar> fraction(n, scalar(0));
            std::vector<vector> reference(n, vector{0, 0, 0});
            std::vector<vector> fixedValue(n, vector{0, 0, 0});
            if (partial)
            {
                // valueFraction is MUST_READ (partialSlipFvPatchField.C:74); refValue LAZY_READ, zero when absent
                // (:73, :79-80)
                if (!d.hasValueFraction)
                {
                    throw std::runtime_error(
                        "brae: partialSlip on patch " + p.name + " has no `valueFraction`, which OpenFOAM requires "
                        "(partialSlipFvPatchField.C:74).");
                }
                for (std::size_t i = 0; i < n; ++i)
                {
                    fraction[i] = d.vfUniform ? d.vfUniformValue : d.vfValues.at(i);
                }
                if (d.hasRefValue)
                {
                    for (std::size_t i = 0; i < n; ++i)
                    {
                        reference[i] = d.refValueUniform ? d.refValueUniformValue : d.refValues.at(i);
                    }
                }
            }
            else
            {
                if (!d.hasFnsValue)
                {
                    throw std::runtime_error(
                        "brae: fixedNormalSlip on patch " + p.name + " has no `fixedValue`, which OpenFOAM requires "
                        "(fixedNormalSlipFvPatchField.C:71).");
                }
                for (std::size_t i = 0; i < n; ++i)
                {
                    fixedValue[i] = d.fnsUniform ? d.fnsUniformValue : d.fnsValues.at(i);
                }
            }
            return std::make_unique<TransformSlipPatchField>(
                p,
                partial,
                std::move(fraction),
                std::move(reference),
                std::move(fixedValue));
        }
        else
        {
            // OpenFOAM instantiates both for every type; on a scalar the transform is the identity and the condition
            // a different one (a lerp to refValue, or the fixedValue's normal part of nothing), which brae does not build
            throw std::runtime_error(
                "brae: " + d.type + " on patch " + p.name + " of a non-vector field; brae builds it on a velocity "
                "only.");
        }
    }
