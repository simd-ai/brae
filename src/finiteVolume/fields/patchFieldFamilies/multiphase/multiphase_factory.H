// makePatchFieldImpl (fv_patch_field.cuh), family multiphase:
//     the p_rgh and phase conditions
// A fragment of the factory's body, included there once at its place in the chain of branches; the chain
// is first-match, so its order is the factory's. It uses the function's parameters and the locals
// declared before it, and is not a header of its own.

    // U10: the p_rgh conditions that turn a pressure into p_rgh at the patch (PrghFixedPressurePatchField). p and p0 are
    // scalarFields, `uniform` or `nonuniform` (Field.C:214-267); prghPressure and prghTotalPressure name rho (and U,
    // phi) with defaults (prghPressureFvPatchScalarField.C:58, prghTotalPressureFvPatchScalarField.C:59-61);
    // alphaFixedPressure looks up `rho` (alphaFixedPressureFvPatchScalarField.C:141). brae hands them interFoam's own.
    if (d.type == "prghPressure" || d.type == "prghTotalPressure" || d.type == "alphaFixedPressure")
    {
        if constexpr (std::is_same_v<T, scalar>)
        {
            const std::string who = "brae: " + d.type + " on patch " + p.name + ": ";
            if (!(pressureFamilyCarried() & carriesPhaseConditions))
            {
                throw std::runtime_error(who + "it reads the mixture's rho and g at every update, which interFoam's "
                                         "p_rgh carries and this solver does not.");
            }
            const FoamDict e = patchEntryDict(d.sourcePath, p.name, who);
            const std::vector<std::string> names = d.type == "prghTotalPressure"
                                                 ? std::vector<std::string>{"rho", "U", "phi"}
                                                 : (d.type == "prghPressure" ? std::vector<std::string>{"rho"}
                                                                             : std::vector<std::string>{});
            for (const std::string& k : names)
            {
                const std::vector<std::string>* w = literalEntry(e, k);
                if (w && !(w->size() == 1 && (*w)[0] == k))
                {
                    throw std::runtime_error(who + "it names `" + k + "` other than `" + k + "`; brae hands it "
                                             "interFoam's own " + k + " only.");
                }
            }
            const std::size_t n = static_cast<std::size_t>(p.size);
            std::vector<scalar> pRef;
            if (d.type == "prghTotalPressure")
            {
                if (!d.hasP0)
                {
                    throw std::runtime_error(who + "Required entry 'p0' missing (prghTotalPressureFvPatchScalarField.C:59).");
                }
                if (d.totalRefKey != "p0")
                {
                    throw std::runtime_error(who + "`p0` is not `uniform` or `nonuniform`: it is a scalarField, and "
                                             "OpenFOAM stops on any other form (Field.C:214-267).");
                }
                pRef = d.inletUniform ? std::vector<scalar>(n, d.inletUniformValue) : d.inletValues;
            }
            else
            {
                if (d.prghPForm.empty())
                {
                    throw std::runtime_error(who + "Required entry 'p' missing (" + d.type + "FvPatchScalarField.C).");
                }
                if (d.prghPForm != "uniform" && d.prghPForm != "nonuniform")
                {
                    throw std::runtime_error(who + "`p` begins `" + d.prghPForm + "`: it is a scalarField, `uniform` or "
                                             "`nonuniform`, and OpenFOAM stops on any other form (Field.C:214-267).");
                }
                pRef = d.prghPForm == "uniform" ? std::vector<scalar>(n, d.prghP)
                                                : (d.prghPListUniform ? std::vector<scalar>(n, d.prghPListUniformValue)
                                                                      : d.prghPList);
            }
            if (pRef.size() != n)
            {
                throw std::runtime_error(who + "its pressure has " + std::to_string(pRef.size()) + " values for "
                                         + std::to_string(n) + " faces.");
            }
            std::vector<scalar> fileValue;
            if (d.hasValue)
            {
                fileValue = d.valueUniform ? std::vector<scalar>(n, d.uniformValue) : d.values;
            }
            const PrghFixedPressurePatchField::Form form =
                d.type == "prghPressure" ? PrghFixedPressurePatchField::Form::Prgh
                                         : (d.type == "prghTotalPressure" ? PrghFixedPressurePatchField::Form::PrghTotal
                                                                          : PrghFixedPressurePatchField::Form::AlphaFixed);
            return std::make_unique<PrghFixedPressurePatchField>(p, form, std::move(pRef), std::move(fileValue));
        }
        else
        {
            throw std::runtime_error("brae: " + d.type + " on patch " + p.name
                                     + " is a PRESSURE condition and the field is not a scalar.");
        }
    }
    // phaseHydrostaticPressure: phaseFraction (default `alpha`), rho, pRefValue and pRefPoint read with no default
    // (phaseHydrostaticPressureFvPatchScalarField.C:66-69)
    if (d.type == "phaseHydrostaticPressure")
    {
        if constexpr (std::is_same_v<T, scalar>)
        {
            const std::string who = "brae: phaseHydrostaticPressure on patch " + p.name + ": ";
            if (!(pressureFamilyCarried() & carriesPhaseConditions))
            {
                throw std::runtime_error(who + "it reads the phase fraction and g at every update, which interFoam's "
                                         "p_rgh carries and this solver does not.");
            }
            const FoamDict e = patchEntryDict(d.sourcePath, p.name, who);
            const std::string where = "phaseHydrostaticPressureFvPatchScalarField.C:66-69";
            const std::vector<std::string>* pf = literalEntry(e, "phaseFraction");
            if (pf && pf->size() != 1)
            {
                throw std::runtime_error(who + "`phaseFraction` is not one word.");
            }
            const std::size_t n = static_cast<std::size_t>(p.size);
            std::vector<scalar> fileValue;
            if (d.hasValue)
            {
                fileValue = d.valueUniform ? std::vector<scalar>(n, d.uniformValue) : d.values;
            }
            return std::make_unique<PhaseHydrostaticPressurePatchField>(
                p,
                pf ? (*pf)[0] : std::string("alpha"),
                requiredScalarEntry(e, "rho", who, where),
                requiredScalarEntry(e, "pRefValue", who, where),
                requiredVectorEntry(e, "pRefPoint", who, where),
                std::move(fileValue));
        }
        else
        {
            throw std::runtime_error("brae: phaseHydrostaticPressure on patch " + p.name
                                     + " is a PRESSURE condition and the field is not a scalar.");
        }
    }
    // interstitialInletVelocity: `value` read (a fixedValue's dictionary constructor), inletVelocity a vectorField
    // and alpha (default `alpha`) (interstitialInletVelocityFvPatchVectorField.C:72-75)
    if (d.type == "interstitialInletVelocity")
    {
        if constexpr (std::is_same_v<T, vector>)
        {
            const std::string who = "brae: interstitialInletVelocity on patch " + p.name + ": ";
            if (!(pressureFamilyCarried() & carriesPhaseConditions))
            {
                throw std::runtime_error(who + "it divides by the phase fraction at every update, which interFoam's "
                                         "U carries and this solver does not.");
            }
            const std::size_t n = static_cast<std::size_t>(p.size);
            if (!d.hasValue && n > 0)
            {
                throw std::runtime_error(who + "Required entry 'value' missing: it is constructed as a fixedValue, "
                                         "whose `value` is mandatory (interstitialInletVelocityFvPatchVectorField.C:72).");
            }
            const FoamDict e = patchEntryDict(d.sourcePath, p.name, who);
            const std::vector<std::string>* iv = literalEntry(e, "inletVelocity");
            if (!iv && n > 0)
            {
                throw std::runtime_error(who + "Required entry 'inletVelocity' missing "
                                         "(interstitialInletVelocityFvPatchVectorField.C:73).");
            }
            std::vector<vector> inletVelocity;
            if (iv)
            {
                if (iv->empty() || (*iv)[0] != "uniform")
                {
                    throw std::runtime_error(who + "`inletVelocity` is not `uniform (x y z)`; brae reads that form of "
                                             "the vectorField only.");
                }
                inletVelocity.assign(n, requiredVectorEntry(e, "inletVelocity", who, "a uniform vectorField"));
            }
            const std::vector<std::string>* an = literalEntry(e, "alpha");
            if (an && an->size() != 1)
            {
                throw std::runtime_error(who + "`alpha` is not one word.");
            }
            std::vector<vector> fileValue;
            if (d.hasValue)
            {
                fileValue = d.valueUniform ? std::vector<vector>(n, d.uniformValue) : d.values;
            }
            return std::make_unique<InterstitialInletVelocityPatchField>(
                p,
                std::move(inletVelocity),
                an ? (*an)[0] : std::string("alpha"),
                std::move(fileValue));
        }
        else
        {
            throw std::runtime_error("brae: interstitialInletVelocity on patch " + p.name
                                     + " is a VELOCITY condition and the field is not a vector.");
        }
    }
    if (d.type == "prghPermeableAlphaTotalPressure")
    {
        if constexpr (std::is_same_v<T, scalar>)
        {
            if (!d.prghPUnsupported.empty())
                throw std::runtime_error("brae: prghPermeableAlphaTotalPressure on patch " + p.name +
                    " gives `p` as `" + d.prghPUnsupported + "`. It is a PatchFunction1; brae reads "
                    "`uniform <value>` and a bare value, and refuses anything that varies.");
            if (!d.hasPrghP)
                throw std::runtime_error("brae: prghPermeableAlphaTotalPressure on patch " + p.name +
                    " has no `p` entry, which OpenFOAM's PatchFunction1::New makes mandatory.");
            std::vector<scalar> readValue;
            if (d.hasValue)
            {
                readValue = d.valueUniform ? std::vector<scalar>(static_cast<std::size_t>(p.size), d.uniformValue)
                                           : d.values;
            }
            return std::make_unique<PrghPermeableAlphaTotalPressurePatchField>(
                p, d.prghP, d.vhAlphaName.empty() ? std::string("none") : d.vhAlphaName,
                d.hasAlphaMin ? d.alphaMin : scalar(1), std::move(readValue));
        }
        else
        {
            throw std::runtime_error("brae: prghPermeableAlphaTotalPressure on patch " + p.name +
                                     " is a PRESSURE condition and the field is not a scalar.");
        }
    }
    if (d.type == "outletPhaseMeanVelocity")
    {
        if constexpr (std::is_same_v<T, vector>)
        {
            if (!d.hasOpmvUmean || d.vhAlphaName.empty())
                throw std::runtime_error("brae: outletPhaseMeanVelocity on patch " + p.name +
                    " needs both `Umean` and `alpha` (OpenFOAM reads both without a default, "
                    "outletPhaseMeanVelocityFvPatchVectorField.C:74-75).");
            // OpenFOAM extrapolates the face cells when `value` is absent (.C:83-86), which this factory,
            // holding no cells, cannot; refused by name rather than started from zero
            if (!d.hasValue)
                throw std::runtime_error("brae: outletPhaseMeanVelocity on patch " + p.name +
                    " has no `value`; OpenFOAM would start from the face cells, which brae's factory cannot.");
            std::vector<vector> v = d.valueUniform ? std::vector<vector>(static_cast<std::size_t>(p.size), d.uniformValue)
                                                   : d.values;
            if (v.size() != static_cast<std::size_t>(p.size))
                throw std::runtime_error("brae: outletPhaseMeanVelocity on patch " + p.name +
                    ": its `value` has " + std::to_string(v.size()) + " entries for " + std::to_string(p.size)
                    + " faces.");
            return std::make_unique<OutletPhaseMeanVelocityPatchField>(p, d.opmvUmean, d.vhAlphaName, std::move(v));
        }
        else
        {
            throw std::runtime_error("brae: outletPhaseMeanVelocity on patch " + p.name +
                                     " is a VELOCITY condition and the field is not a vector.");
        }
    }
    if (d.type == "variableHeightFlowRateInletVelocity")
    {
        if constexpr (std::is_same_v<T, vector>)
        {
            if (!d.hasVhFlowRate || d.vhAlphaName.empty())
                throw std::runtime_error("brae: variableHeightFlowRateInletVelocity on patch " + p.name +
                    " needs both `flowRate` and `alpha` (OpenFOAM reads both without a default).");
            if (!d.hasValue)
                throw std::runtime_error("brae: variableHeightFlowRateInletVelocity on patch " + p.name +
                    " has no `value`. It is constructed as a fixedValue, whose `value` is mandatory.");
            return std::make_unique<VariableHeightFlowRateInletVelocityPatchField>(
                p, d.vhFlowRateFunction1, d.vhAlphaName, d.valueUniform, d.uniformValue, d.values);
        }
        else
        {
            throw std::runtime_error("brae: variableHeightFlowRateInletVelocity on patch " + p.name +
                                     " is a VELOCITY condition and the field is not a vector.");
        }
    }
    if (d.type == "variableHeightFlowRate")
    {
        if constexpr (std::is_same_v<T, scalar>)
        {
            if (!d.hasLowerBound || !d.hasUpperBound)
                throw std::runtime_error("brae: variableHeightFlowRate on patch " + p.name +
                    " needs both `lowerBound` and `upperBound` (OpenFOAM reads both without a default).");
            std::vector<scalar> readValue;
            if (d.hasValue)
            {
                readValue = d.valueUniform ? std::vector<scalar>(static_cast<std::size_t>(p.size), d.uniformValue)
                                           : d.values;
            }
            return std::make_unique<VariableHeightFlowRatePatchField>(p, d.lowerBound, d.upperBound, readValue);
        }
        else
        {
            throw std::runtime_error("brae: variableHeightFlowRate on patch " + p.name +
                                     " is a PHASE-FRACTION condition and the field is not a scalar.");
        }
    }
