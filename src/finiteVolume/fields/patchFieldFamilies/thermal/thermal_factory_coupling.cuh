// makePatchFieldImpl (fv_patch_field.cuh), family thermal:
//     the coupled thermal conditions, fixedRho, their refusals
// A fragment of the factory's body, included there once at its place in the chain of branches; the chain
// is first-match, so its order is the factory's. It uses the function's parameters and the locals
// declared before it, and is not a header of its own.

    // THE COUPLED THERMAL CONDITIONS (thermalCouplingCarried): built as the mixed patch they are between updates, holding
    // the `value` every one of their dictionary constructors requires (readValueEntry MUST_READ), with the constructors'
    // coefficients where the entry carries no mixed ones: refValue the value, refGrad 0, valueFraction 1 (turbulent
    // TemperatureCoupledBaffleMixedFvPatchScalarField.C:146-158, turbulentTemperatureRadCoupledMixedFvPatchScalarField.C
    // :300-310, humidityTemperatureCoupledMixedFvPatchScalarField.C:319-328), 0 for thermalBaffle1D (thermalBaffle1D
    // FvPatchScalarField.C:130-140). A written restart's refValue, refGradient and valueFraction (readMixedEntries) are not
    // read: neither rhoSimpleFoam nor rhoCentralFoam reads them before the first update replaces all three (rhoCentral
    // Foam.C:265 is T's first update in a step, and nothing before it reads e's or T's coefficients), and the value is
    // the file's.
    if (isThermalCouplingType(d.type) && thermalCouplingCarried())
    {
        if constexpr (std::is_same_v<T, scalar>)
        {
            const std::string who = "brae: patch " + p.name + " is `" + d.type + "`: ";
            const std::size_t n = static_cast<std::size_t>(p.size);
            if (!d.hasValue)
            {
                throw std::runtime_error(who + "Required entry 'value' missing (readValueEntry MUST_READ).");
            }
            std::vector<scalar> value = d.valueUniform ? std::vector<scalar>(n, d.uniformValue) : d.values;
            if (value.size() != n)
            {
                throw std::runtime_error(who + "its value has " + std::to_string(value.size()) + " entries for "
                                         + std::to_string(n) + " faces.");
            }
            auto mp = std::make_unique<MixedPatchField<scalar>>(p, false, scalar(0), value, /*velocitySign*/ true,
                                                                /*freestream*/ false, value);
            const bool baffle1D = d.type == "compressible::thermalBaffle1D<hConstSolidThermoPhysics>"
                               || d.type == "compressible::thermalBaffle1D<hPowerSolidThermoPhysics>";
            mp->seedValueFraction(baffle1D ? scalar(0) : scalar(1));
            mp->setRefGrad(std::vector<scalar>(n, scalar(0)));
            mp->setStartValue(value);
            return mp;
        }
        else
        {
            throw std::runtime_error("brae: patch " + p.name + " is `" + d.type + "`, a condition of a scalar T.");
        }
    }
    // fixedRho on the solver's rho (fixedRhoCarried): a fixedValue whose updateCoeffs sets psi_b p_b
    // (fixedRhoFvPatchScalarField.C:100-113). rhoSimpleFoam never updates rho's patches: `rho = thermo.rho()` is
    // GeometricField::operator=, which leaves a fixedValue patch as it is (fixedValueFvPatchField.H:202-216), and
    // rho.relax()'s operator== blends it with its own prevIter. So the patch holds the file's value for the whole run
    // (MEASURED, local OpenFOAM v2412 on the bc_rows rho fixture: the inlet's 1.5 written at iteration 20, where
    // `calculated` wrote thermo's 1.1589). Its value is required (fixedValueFvPatchField's MUST_READ)
    if (d.type == "fixedRho" && fixedRhoCarried())
    {
        if constexpr (std::is_same_v<T, scalar>)
        {
            const std::string who = "brae: patch " + p.name + " is `fixedRho`: ";
            const std::size_t n = static_cast<std::size_t>(p.size);
            if (!d.hasValue)
            {
                throw std::runtime_error(who + "Required entry 'value' missing (fixedValueFvPatchField MUST_READ).");
            }
            std::vector<scalar> value = d.valueUniform ? std::vector<scalar>(n, d.uniformValue) : d.values;
            if (value.size() != n)
            {
                throw std::runtime_error(who + "its value has " + std::to_string(value.size()) + " entries for "
                                         + std::to_string(n) + " faces.");
            }
            // the names its updateCoeffs would look up: none is read on this path, but a case naming other fields
            // states a condition this driver does not run (fixedRhoFvPatchScalarField.C:73-75)
            const FoamDict e = patchEntryDict(d.sourcePath, p.name, who);
            const std::vector<std::string>* pn = literalEntry(e, "p");
            const std::vector<std::string>* psin = literalEntry(e, "psi");
            if ((pn && !(pn->size() == 1 && pn->front() == "p"))
                || (psin && !(psin->size() == 1 && psin->front() == "thermo:psi")))
            {
                throw std::runtime_error(who + "it names p or psi other than `p` and `thermo:psi`; this solver's are "
                                         "those. Refused.");
            }
            // ...evaluated here: the base's value is only set by evaluate(), and the driver seeds the registered rho's
            // boundary from value() before any evaluation (MEASURED: unevaluated, the inlet's rho_b was 0 and T NaN after the
            // first energy solve, Ekp's p_b/rho_b; Arrhenius 6801182)
            auto f = std::make_unique<FixedValuePatchField<scalar>>(p, false, scalar(0), value);
            f->evaluate({});
            return f;
        }
        else
        {
            throw std::runtime_error("brae: patch " + p.name + " is `fixedRho`, a condition of a scalar rho.");
        }
    }
    // the rest of U09's family, refused by name with the reason (thermalRefusal)
    if (d.type == "compressible::thermalBaffle1D<hConstSolidThermoPhysics>"
     || d.type == "compressible::thermalBaffle1D<hPowerSolidThermoPhysics>"
     || d.type == "compressible::turbulentTemperatureCoupledBaffleMixed"
     || d.type == "compressible::turbulentTemperatureRadCoupledMixed"
     || d.type == "humidityTemperatureCoupledMixed" || d.type == "fixedRho")
    {
        throw std::runtime_error("brae: patch " + p.name + " is `" + d.type + "`: " + thermalRefusal(d.type)
                                 + ". Refused.");
    }
