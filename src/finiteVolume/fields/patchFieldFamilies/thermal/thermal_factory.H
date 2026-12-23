// makePatchFieldImpl (fv_patch_field.cuh), family thermal:
//     the thermal conditions on T and the Marshak conditions on G
// A fragment of the factory's body, included there once at its place in the chain of branches; the chain
// is first-match, so its order is the factory's. It uses the function's parameters and the locals
// declared before it, and is not a header of its own.

    // THE THERMAL CONDITIONS OF U09 (thermalPatchesCarried): built as what they are between updates -- the mixed four as
    // mixed, inletOutletTotalTemperature as inletOutlet, totalTemperature as fixedValue -- each holding its `value`, which
    // OpenFOAM's dictionary constructors read (and the thermo is built on) until the first update (they do not evaluate
    // when the value is given). The coefficients they are built with stand only until that update, which replaces every
    // one before anything reads them; the driver sets them again at every update.
    // fixedIncidentRadiation (fixedIncidentRadiationFvPatchScalarField.C:67-85): a fixedGradient whose gradient the radiation
    // model's emissivity, qrIncident and kappa give at every update (:145-169). Built as a mixed condition of valueFraction 0,
    // whose value and snGrad are fixedGradient's, holding its `value` and `gradient` when both are given (:80); without
    // them OpenFOAM takes the face cells' values and a zero gradient at construction (:80-84), which brae does not
    if (d.type == "fixedIncidentRadiation")
    {
        if constexpr (std::is_same_v<T, scalar>)
        {
            const std::string who = "brae: patch " + p.name + " is `" + d.type + "`: ";
            if (!thermalPatchesCarried())
            {
                throw std::runtime_error(who + "its gradient follows the radiation model at every update of T's patches; "
                                         "only rhoSimpleFoam's default device path carries it, on T. Refused.");
            }
            const std::size_t n = static_cast<std::size_t>(p.size);
            if (!d.hasValue || !d.hasGradient)
            {
                throw std::runtime_error(who + "it gives no `value` and `gradient` pair; OpenFOAM then evaluates it from the "
                                         "cells at construction (fixedIncidentRadiationFvPatchScalarField.C:80-84), which "
                                         "brae does not. Give the patch both.");
            }
            std::vector<scalar> value = d.valueUniform ? std::vector<scalar>(n, d.uniformValue) : d.values;
            std::vector<scalar> gradient = d.gradientUniform ? std::vector<scalar>(n, d.gradientUniformValue)
                                                             : d.gradientValues;
            if (value.size() != n || gradient.size() != n)
            {
                throw std::runtime_error(who + "its value or gradient has the wrong number of entries for " + std::to_string(n)
                                         + " faces.");
            }
            auto mp = std::make_unique<NonFixingMixedPatchField>(p, false, scalar(0), value, /*velocitySign*/ true,
                                                                 /*freestream*/ false, value);
            mp->seedValueFraction(scalar(0));
            mp->setRefGrad(gradient);
            mp->setStartValue(value);
            return mp;
        }
    }
    if (d.type == "wallHeatTransfer" || d.type == "externalWallHeatFluxTemperature"
     || d.type == "lumpedMassWallTemperature" || d.type == "totalFlowRateAdvectiveDiffusive"
     || d.type == "inletOutletTotalTemperature" || d.type == "totalTemperature" || d.type == "smoluchowskiJumpT")
    {
        if constexpr (std::is_same_v<T, scalar>)
        {
            const std::string who = "brae: patch " + p.name + " is `" + d.type + "`: ";
            if (!thermalPatchesCarried())
            {
                throw std::runtime_error(who + "OpenFOAM recomputes it at every update of T's patches from the turbulence "
                                         "model's kappaEff, the flux or U (thermoTools; totalTemperature, finiteVolume), and "
                                         "only rhoSimpleFoam's default device path and rhoCentralFoam's CUDA arm carry it on "
                                         "T; this solver or field would hold the values it was built with. Refused.");
            }
            const std::size_t n = static_cast<std::size_t>(p.size);
            std::vector<scalar> value;
            if (d.hasValue)
            {
                value = d.valueUniform ? std::vector<scalar>(n, d.uniformValue) : d.values;
                if (value.size() != n)
                {
                    throw std::runtime_error(who + "its value has " + std::to_string(value.size()) + " entries for "
                                             + std::to_string(n) + " faces.");
                }
            }
            if (d.type == "totalTemperature" || d.type == "inletOutletTotalTemperature")
            {
                if (!d.hasInletValue || d.totalRefKey != "T0")
                {
                    throw std::runtime_error(who + "Required entry 'T0' missing (totalTemperatureFvPatchScalarField.C:81).");
                }
                std::vector<scalar> T0 = d.inletUniform ? std::vector<scalar>(n, d.inletUniformValue) : d.inletValues;
                if (T0.size() != n)
                {
                    throw std::runtime_error(who + "its T0 has " + std::to_string(T0.size()) + " entries for "
                                             + std::to_string(n) + " faces.");
                }
                // without a value, T0 (totalTemperatureFvPatchScalarField.C:83-86, inletOutletTotalTemperature...C:91-94)
                if (value.empty())
                {
                    value = T0;
                }
                if (d.type == "totalTemperature")
                {
                    return std::make_unique<FixedValuePatchField<scalar>>(p, false, scalar(0), value);
                }
                // refValue T0 where OpenFOAM's constructor sets 0 (:89): the first update replaces it on every face before
                // anything reads it, and he(0) in the energy boundary's construction would be no temperature at all
                return std::make_unique<InletOutletPatchField<scalar>>(p, false, scalar(0), T0, value, false);
            }
            if (value.empty())
            {
                // totalFlowRateAdvectiveDiffusive takes its refValue 1 (.C:73-77); the others require one, or evaluate
                // from the cells at construction (wallHeatTransferFvPatchScalarField.C:79-82, smoluchowskiJumpTFvPatch
                // ScalarField.C:106-110), which brae does not
                if (d.type != "totalFlowRateAdvectiveDiffusive")
                {
                    throw std::runtime_error(who + "it gives no `value`; OpenFOAM "
                                             + std::string(d.type == "wallHeatTransfer" || d.type == "smoluchowskiJumpT"
                                                           ? "then evaluates it from the cells at construction, which brae "
                                                             "does not. Give the patch a value."
                                                           : "requires one (readValueEntry MUST_READ)."));
                }
                value.assign(n, scalar(1));
            }
            std::unique_ptr<MixedPatchField<scalar>> mp;
            if (d.type == "externalWallHeatFluxTemperature")
            {
                mp = std::make_unique<NonFixingMixedPatchField>(p, false, scalar(0), value, /*velocitySign*/ true,
                                                                /*freestream*/ false, value);
            }
            else
            {
                mp = std::make_unique<MixedPatchField<scalar>>(p, false, scalar(0), value, /*velocitySign*/ true,
                                                               /*freestream*/ false, value);
            }
            // valueFraction 1 and refValue the value (externalWallHeatFluxTemperature without mixed entries,
            // lumpedMassWallTemperature), 0 for the other two (wallHeatTransferFvPatchScalarField.C:75-77,
            // totalFlowRateAdvectiveDiffusiveFvPatchScalarField.C:70-72)
            const bool fixed = d.type == "externalWallHeatFluxTemperature" || d.type == "lumpedMassWallTemperature";
            mp->seedValueFraction(fixed ? scalar(1) : scalar(0));
            mp->setRefGrad(std::vector<scalar>(n, scalar(0)));
            mp->setStartValue(value);
            return mp;
        }
        else
        {
            throw std::runtime_error("brae: patch " + p.name + " is `" + d.type + "`, a condition of a scalar T.");
        }
    }
    // THE MARSHAK CONDITIONS ON G (radiationPatchesCarried): built as the mixed condition their dictionary constructors
    // make -- refGrad 0, valueFraction 1 -- holding the value OpenFOAM's constructor leaves: MarshakRadiation's `value`, 0
    // without one (MarshakRadiationFvPatchScalarField.C:76-89). MarshakRadiationFixedTemperature's value is 4 sigma
    // Trad^4 (MarshakRadiationFixedTemperatureFvPatchScalarField.C:77-86), which the P1 model sets as it reads Trad.
    if (d.type == "MarshakRadiation" || d.type == "MarshakRadiationFixedTemperature")
    {
        if constexpr (std::is_same_v<T, scalar>)
        {
            const std::string who = "brae: patch " + p.name + " is `" + d.type + "`: ";
            if (!radiationPatchesCarried())
            {
                throw std::runtime_error(who + "OpenFOAM recomputes it at every update of G from the temperature, the P1 "
                                         "model's gammaRad and the patch emissivity (MarshakRadiationFvPatchScalarField.C:"
                                         "121-165), and only the P1 radiation model of rhoSimpleFoam carries it, on its G; "
                                         "this solver or field would hold the values it was built with. Refused.");
            }
            const std::size_t n = static_cast<std::size_t>(p.size);
            std::vector<scalar> value(n, scalar(0));
            if (d.hasValue && d.type == "MarshakRadiation")
            {
                value = d.valueUniform ? std::vector<scalar>(n, d.uniformValue) : d.values;
                if (value.size() != n)
                {
                    throw std::runtime_error(who + "its value has " + std::to_string(value.size()) + " entries for "
                                             + std::to_string(n) + " faces.");
                }
            }
            auto mp = std::make_unique<MixedPatchField<scalar>>(p, false, scalar(0), value, /*velocitySign*/ true,
                                                                /*freestream*/ false, value);
            mp->seedValueFraction(scalar(1));
            mp->setRefGrad(std::vector<scalar>(n, scalar(0)));
            return mp;
        }
        else
        {
            throw std::runtime_error("brae: patch " + p.name + " is `" + d.type + "`, a condition of the scalar G.");
        }
    }
    if (d.type == "compressible::externalWallHeatFluxTemperature")
    {
        // OpenFOAM v2412 registers the condition as externalWallHeatFluxTemperature only (thermoTools'
        // makePatchTypeField); this older spelling is not a type it reads
        throw std::runtime_error(
            "brae: patch " + p.name + " uses compressible::externalWallHeatFluxTemperature, a spelling OpenFOAM v2412 "
            "does not register (its type is externalWallHeatFluxTemperature, which rhoSimpleFoam and rhoCentralFoam "
            "carry on T).");
    }
