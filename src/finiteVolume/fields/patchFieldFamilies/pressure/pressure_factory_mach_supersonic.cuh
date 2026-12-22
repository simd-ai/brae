// makePatchFieldImpl (fv_patch_field.cuh), family pressure:
//     outletMachNumberPressure, supersonicFreestream
// A fragment of the factory's body, included there once at its place in the chain of branches; the chain
// is first-match, so its order is the factory's. It uses the function's parameters and the locals
// declared before it, and is not a header of its own.

    // outletMachNumberPressure (outletMachNumberPressureFvPatchScalarField.C:58-76): its entries, and the file's `value`,
    // which fixedValueFvPatchField's dictionary constructor requires; built for a driver that makes its update
    if (d.type == "outletMachNumberPressure")
    {
        if constexpr (std::is_same_v<T, scalar>)
        {
            const std::string who = "brae: outletMachNumberPressure patch '" + p.name + "': ";
            const std::string where = "outletMachNumberPressureFvPatchScalarField.C:58-76";
            if (!(pressureFamilyCarried() & carriesOutletMachNumber))
            {
                throw std::runtime_error(who + thermalRefusal(d.type) + ". Refused.");
            }
            const FoamDict e = patchEntryDict(d.sourcePath, p.name, who);
            OutletMachNumberPressureCoeffs c;
            c.pBack = requiredScalarEntry(e, "pBack", who, where);
            const auto optional = [&](const char* k)
            {
                return literalEntry(e, k) ? requiredScalarEntry(e, k, who, where) : scalar(0);
            };
            c.M = optional("M");
            c.c1 = optional("c1");
            c.A1 = optional("A1");
            c.relax = optional("relax");
            if (!literalEntry(e, "choked"))
            {
                throw std::runtime_error(who + "Required entry 'choked' missing (" + where + ").");
            }
            c.choked = e.switchOr("choked", false);
            // the fields it looks up by name (.C:70-72): this port hands it the solver's own
            const std::pair<const char*, const char*> names[] = {{"phi", "phi"}, {"rho", "rho"}, {"U", "U"}};
            for (const auto& nm : names)
            {
                const std::vector<std::string>* w = literalEntry(e, nm.first);
                if (w && !w->empty() && w->front() != nm.second)
                {
                    throw std::runtime_error(who + "it names `" + nm.first + " " + w->front() + "`; brae hands it the "
                                             "solver's own `" + nm.second + "`.");
                }
            }
            if (!d.hasValue)
            {
                throw std::runtime_error(who + "Required entry 'value' missing (fixedValueFvPatchField's dictionary "
                                         "constructor, which outletMachNumberPressure's calls).");
            }
            return std::make_unique<OutletMachNumberPressurePatchField>(p, d.valueUniform, d.uniformValue, d.values, c);
        }
        else
        {
            throw std::runtime_error("brae: outletMachNumberPressure on patch " + p.name + " is a scalar (pressure) BC.");
        }
    }
    // supersonicFreestream (supersonicFreestreamFvPatchVectorField.C:58-95): UInf, pInf, TInf and gamma, pInf >= SMALL, the
    // file's `value` as refValue; built for a driver that makes its update
    if (d.type == "supersonicFreestream")
    {
        if constexpr (std::is_same_v<T, vector>)
        {
            const std::string who = "brae: supersonicFreestream patch '" + p.name + "': ";
            const std::string where = "supersonicFreestreamFvPatchVectorField.C:58-95";
            if (!(genericUpdateCarried() & carriesSupersonicFreestream))
            {
                throw std::runtime_error(who + thermalRefusal(d.type) + ". Refused.");
            }
            const FoamDict e = patchEntryDict(d.sourcePath, p.name, who);
            SupersonicFreestreamCoeffs c;
            c.UInf = requiredVectorEntry(e, "UInf", who, where);
            c.pInf = requiredScalarEntry(e, "pInf", who, where);
            c.TInf = requiredScalarEntry(e, "TInf", who, where);
            c.gamma = requiredScalarEntry(e, "gamma", who, where);
            // the fields it looks up by name (.C:66-68): this port hands it the solver's own
            const std::pair<const char*, const char*> names[] = {{"T", "T"}, {"p", "p"}, {"psi", "thermo:psi"}};
            for (const auto& nm : names)
            {
                const std::vector<std::string>* w = literalEntry(e, nm.first);
                if (w && !w->empty() && w->front() != nm.second)
                {
                    throw std::runtime_error(who + "it names `" + nm.first + " " + w->front() + "`; brae hands it the "
                                             "solver's own `" + nm.second + "`.");
                }
            }
            // doubleScalar SMALL (.C:86-94)
            if (c.pInf < 1.0e-15)
            {
                throw std::runtime_error(who + "unphysical pInf specified (pInf <= 0.0) (supersonicFreestreamFvPatchVector"
                                         "Field.C:86-94).");
            }
            // without one OpenFOAM extrapolates the cells (extrapolateInternal, .C:72-75), which this port does not
            if (!d.hasValue)
            {
                throw std::runtime_error(who + "no `value` entry: OpenFOAM starts it from the cells (extrapolateInternal, "
                                         "supersonicFreestreamFvPatchVectorField.C:72-75), which this port does not carry. "
                                         "Refused.");
            }
            std::vector<vector> v = d.valueUniform ? std::vector<vector>(static_cast<std::size_t>(p.size), d.uniformValue)
                                                   : d.values;
            if (v.size() != static_cast<std::size_t>(p.size))
            {
                throw std::runtime_error(who + "its `value` has " + std::to_string(v.size()) + " entries for "
                                         + std::to_string(p.size) + " faces.");
            }
            return std::make_unique<SupersonicFreestreamPatchField>(p, d.valueUniform, d.uniformValue, d.values,
                                                                    std::move(v), c);
        }
        else
        {
            throw std::runtime_error("brae: supersonicFreestream on patch " + p.name + " is a vector (velocity) BC.");
        }
    }
