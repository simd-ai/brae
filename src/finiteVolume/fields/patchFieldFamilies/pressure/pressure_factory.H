// makePatchFieldImpl (fv_patch_field.cuh), family pressure:
//     fixedFluxPressure to totalPressure: the pressure family
// A fragment of the factory's body, included there once at its place in the chain of branches; the chain
// is first-match, so its order is the factory's. It uses the function's parameters and the locals
// declared before it, and is not a header of its own.

    // fixedFluxPressure. The old mapping to zeroGradient leaned on the constrainHbyA cancellation --
    // at a NON-assignable-U patch phiHbyA_b == rho_b*(Sf&U_b) identically, so the gradient is exactly 0
    // -- which is real, but only where it holds: at an assignable-U patch (inletOutlet,
    // pressureInletOutletVelocity) the numerator does not cancel, and under MRF a wall's relative flux
    // does not either. Those cases ran zeroGradient under fixedFluxPressure's name. The class now
    // carries the gradient path and REFUSES at assembly on any driver that never runs constrainPressure.
    if (d.type == "fixedFluxPressure")
    {
        // OF seeds the gradient from the file entry when present, else extrapolates with Zero
        // (fixedFluxPressureFvPatchScalarField.C:55-63); either way the SOLVER overwrites it each
        // assembly through constrainPressure. Scalar (pressure) only.
        if constexpr (std::is_same_v<T, scalar>)
            return std::make_unique<FixedFluxPressurePatchField>(
                p,
                d.hasGradient ? d.gradientUniform : true,
                d.hasGradient ? d.gradientUniformValue : scalar(0),
                d.hasGradient ? d.gradientValues : std::vector<scalar>{});
        else
            throw std::runtime_error("brae: fixedFluxPressure on patch " + p.name + " is a scalar (pressure) BC.");
    }
    // uniformDensityHydrostaticPressure: rho, pRefValue and pRefPoint from the patch's own entry (the reader keeps none
    // of them: its `rho` is read as a field name), g from the case's constant/g
    if (d.type == "uniformDensityHydrostaticPressure")
    {
        if constexpr (std::is_same_v<T, scalar>)
        {
            const std::string who = "brae: uniformDensityHydrostaticPressure patch '" + p.name + "': ";
            const std::string where = "uniformDensityHydrostaticPressureFvPatchScalarField.C:60-64";
            const FoamDict e = patchEntryDict(d.sourcePath, p.name, who);
            const scalar rho = requiredScalarEntry(e, "rho", who, where);
            const scalar pRefValue = requiredScalarEntry(e, "pRefValue", who, where);
            const vector pRefPoint = requiredVectorEntry(e, "pRefPoint", who, where);
            const vector g = caseGravity(d.sourcePath, who);
            std::vector<scalar> fileValues;
            if (d.hasValue)
            {
                fileValues = d.valueUniform ? std::vector<scalar>(static_cast<std::size_t>(p.size), d.uniformValue)
                                            : d.values;
                if (fileValues.size() != static_cast<std::size_t>(p.size))
                {
                    throw std::runtime_error(who + "its value has " + std::to_string(fileValues.size()) + " entries for "
                                             + std::to_string(p.size) + " faces.");
                }
            }
            return std::make_unique<UniformDensityHydrostaticPressurePatchField>(p, rho, pRefValue, pRefPoint, g,
                                                                                 std::move(fileValues));
        }
        else
        {
            throw std::runtime_error("brae: uniformDensityHydrostaticPressure on patch " + p.name + " is a scalar "
                                     "(pressure) BC.");
        }
    }
    // fixedFluxExtrapolatedPressure: fixedFluxPressure's dictionary constructor (its own .C:56-66 calls it), so the same
    // seed; the drivers' constrainHbyA tells it apart (constrainHbyATakesU)
    if (d.type == "fixedFluxExtrapolatedPressure")
    {
        if constexpr (std::is_same_v<T, scalar>)
        {
            return std::make_unique<FixedFluxExtrapolatedPressurePatchField>(
                p,
                d.hasGradient ? d.gradientUniform : true,
                d.hasGradient ? d.gradientUniformValue : scalar(0),
                d.hasGradient ? d.gradientValues : std::vector<scalar>{});
        }
        else
        {
            throw std::runtime_error("brae: fixedFluxExtrapolatedPressure on patch " + p.name + " is a scalar (pressure) "
                                     "BC.");
        }
    }
    // rotatingTotalPressure: totalPressure's dictionary constructor (its own .C:57-72 calls it) and omega, a
    // Function1<vector>; the rotation is evaluated by the drivers that carry it (carriesRotatingTotalPressure)
    if (d.type == "rotatingTotalPressure")
    {
        if constexpr (std::is_same_v<T, scalar>)
        {
            const std::string who = "brae: rotatingTotalPressure patch '" + p.name + "': ";
            if (!(pressureFamilyCarried() & carriesRotatingTotalPressure))
            {
                throw std::runtime_error(who + "this solver does not add the rotation velocity to U_b at the pressure "
                                         "update (rotatingTotalPressureFvPatchScalarField.C:101-122). Refusing rather than "
                                         "run it as totalPressure.");
            }
            // on a kinematic p psi is never read (totalPressureFvPatchScalarField.C:203-207): the case runs
            if (d.psiName != "none" && !totalPressurePsiCarried() && !kinematicPressureBuilt())
            {
                throw std::runtime_error(who + "it names psi '" + d.psiName + "' (the high-speed branch, "
                                         "totalPressureFvPatchScalarField.C:175-197), which this solver does not carry.");
            }
            // with psi named, gamma is required (totalPressureFvPatchScalarField.C:66, dict.get), on a kinematic p too:
            // the reader's default 1 would run the linearised form in place of the case's gas
            if (d.psiName != "none" && !d.gammaGiven)
            {
                throw std::runtime_error(who + "it names psi '" + d.psiName + "' without `gamma`, which OpenFOAM then "
                                         "requires (totalPressureFvPatchScalarField.C:66).");
            }
            if (!d.hasP0 || !d.hasInletValue)
            {
                throw std::runtime_error(who + "Required entry 'p0' missing (totalPressureFvPatchScalarField.C:67).");
            }
            const FoamDict e = patchEntryDict(d.sourcePath, p.name, who);
            VectorFunction1 omega = VectorFunction1::read(e, "omega", who);
            const auto p0 = inletOrValue(d);
            if (d.hasValue)
            {
                return std::make_unique<RotatingTotalPressurePatchField>(
                    p, d.valueUniform, d.uniformValue, d.values, p0.uniform, p0.uniformValue, p0.values, std::move(omega));
            }
            return std::make_unique<RotatingTotalPressurePatchField>(
                p, p0.uniform, p0.uniformValue, p0.values, p0.uniform, p0.uniformValue, p0.values, std::move(omega));
        }
        else
        {
            throw std::runtime_error("brae: rotatingTotalPressure on patch " + p.name + " is a scalar (pressure) BC.");
        }
    }
    // syringePressure and plenumPressure: the dictionary's entries from the patch's own entry (the reader keeps none of
    // them), the state advanced by the drivers that carry them
    if (d.type == "syringePressure" || d.type == "plenumPressure")
    {
        if constexpr (std::is_same_v<T, scalar>)
        {
            const bool syringe = d.type == "syringePressure";
            const std::string who = "brae: " + d.type + " patch '" + p.name + "': ";
            const std::string where = d.type + "FvPatchScalarField.C:" + (syringe ? "56-67" : "70-87");
            if (!(pressureFamilyCarried() & (syringe ? carriesSyringePressure : carriesPlenumPressure)))
            {
                throw std::runtime_error(who + "this solver does not advance its state at the pressure update ("
                                         + d.type + "FvPatchScalarField.C, updateCoeffs). Refusing rather than hold the "
                                         "patch at a fixed value.");
            }
            const FoamDict e = patchEntryDict(d.sourcePath, p.name, who);
            const auto num = [&](const char* k)
            {
                return requiredScalarEntry(e, k, who, where);
            };
            const std::vector<std::string>* phiName = literalEntry(e, "phi");
            if (phiName && !phiName->empty() && phiName->front() != "phi")
            {
                throw std::runtime_error(who + "it names `phi " + phiName->front() + "`; brae hands it the solver's own "
                                         "`phi`.");
            }
            if (syringe)
            {
                SyringeState st;
                st.Ap = num("Ap");
                st.Sp = num("Sp");
                st.VsI = num("VsI");
                st.tas = num("tas");
                st.tae = num("tae");
                st.tds = num("tds");
                st.tde = num("tde");
                st.psI = num("psI");
                st.psi = num("psi");
                st.ams = num("ams");
                st.ams0 = st.ams;
                return std::make_unique<SyringePressurePatchField>(p, st, pressureFamilyStartTime());
            }
            const std::vector<std::string>* U = literalEntry(e, "U");
            if (U && !U->empty() && U->front() != "U")
            {
                throw std::runtime_error(who + "it names `U " + U->front() + "`; brae hands it the solver's own `U`.");
            }
            const std::vector<std::string>* ts = literalEntry(e, "timeScale");
            if (ts && !ts->empty() && std::stod(ts->back()) != 0)
            {
                throw std::runtime_error(who + "it sets `timeScale " + ts->back() + "`, which relaxes the value with p's "
                                         "old time (plenumPressureFvPatchScalarField.C:295-300); brae carries timeScale 0.");
            }
            if (!d.hasValue)
            {
                throw std::runtime_error(who + "Required entry 'value' missing (fixedValueFvPatchField's dictionary "
                                         "constructor, which plenumPressure's calls).");
            }
            PlenumState st;
            st.gamma = num("gamma");
            st.R = num("R");
            st.supplyMassFlowRate = num("supplyMassFlowRate");
            st.supplyTotalTemperature = num("supplyTotalTemperature");
            st.plenumVolume = num("plenumVolume");
            st.plenumDensity = num("plenumDensity");
            st.plenumTemperature = num("plenumTemperature");
            st.inletAreaRatio = num("inletAreaRatio");
            st.inletDischargeCoefficient = num("inletDischargeCoefficient");
            if (literalEntry(e, "rho"))
            {
                st.rho = num("rho");
                st.hasRho = true;
            }
            return std::make_unique<PlenumPressurePatchField>(p, d.valueUniform, d.uniformValue, d.values, st);
        }
        else
        {
            throw std::runtime_error("brae: " + d.type + " on patch " + p.name + " is a scalar (pressure) BC.");
        }
    }
    // uniformTotalPressure is totalPressure with a TIME-VARYING p0 -- OF's own class differs only in
    // that p0 comes from a Function1 (uniformTotalPressureFvPatchScalarField.C:149 samples it every
    // updateCoeffs). The face treatment is identical: p_b = p0 - 0.5*neg(phi)*magSqr(U). So it builds
    // the same patch field, and the solver refreshes p0 per step from the table.
    // fanPressure is totalPressure with p0 shifted by a fan curve: OF's updateCoeffs computes the patch
    // volumetric flow rate, looks up the pressure rise, and calls totalPressure::updateCoeffs(p0 - dir*pdFan)
    // (fanPressureFvPatchScalarField.C). The FACE treatment is identical, so it builds the same patch field
    // seeded with p0, and the solver shifts p0 per step. Same split as uniformTotalPressure above.
    if (d.type == "totalPressure" || d.type == "uniformTotalPressure" || d.type == "fanPressure")   // p0 read into the inletValue slot
    {
        // OF has three branches. Every driver runs the two that share one expression (kinematic, and the
        // compressible low-speed form with rho). The high-speed branch a named psi selects is different
        // physics, carried by rhoSimpleFoam (carriesTotalPressurePsi) and rhoCentralFoam (its own nozzle
        // update); anywhere else it is refused rather than approximated -- it would converge and be wrong at
        // the inlet. On a kinematic p (simpleFoam's, pimpleFoam's: kinematicPressureBuilt) OpenFOAM never reads psi
        // (totalPressureFvPatchScalarField.C:203-207) and the case runs the kinematic form, which brae does; interFoam's
        // p_rgh is dimPressure, where OpenFOAM looks the named psi up (:181) and stops on a field interFoam does not
        // register. With psi named, gamma is required (totalPressureFvPatchScalarField.C:66, uniformTotalPressure
        // FvPatchScalarField.C:67, dict.get; fanPressure's is totalPressure's), on a kinematic p too: the reader's
        // default 1 would run the linearised form in place of the case's gas, and OpenFOAM stops without it
        if (d.psiName != "none" && (totalPressurePsiCarried() || kinematicPressureBuilt()) && !d.gammaGiven)
        {
            throw std::runtime_error("brae: " + d.type + " with psi '" + d.psiName + "' on patch " + p.name
                                     + " has no `gamma`, which OpenFOAM then requires (totalPressureFvPatchScalarField"
                                     ".C:66).");
        }
        if (d.psiName != "none" && !totalPressurePsiCarried() && !kinematicPressureBuilt())
        {
            throw std::runtime_error(
                "brae: " + d.type + " with psi '" + d.psiName + "' on patch " + p.name +
                " selects OpenFOAM's high-speed branch (p0/(1+0.5*psi*gM1ByG*|U|^2)^(1/gM1ByG)), which this "
                "solver does not carry (rhoSimpleFoam and rhoCentralFoam do). Remove the psi entry to use the "
                "low-speed form, which brae reproduces exactly.");
        }
        // p0 from its own slot; the VALUE from the `value` entry when the file has one (a restart from
        // OpenFOAM's output always does), else from p0 -- totalPressureFvPatchScalarField.C:69-73.
        const auto p0 = inletOrValue(d);
        // uniformTotalPressure's p0 as the Function1 it is, for a driver that evaluates the patch object (interFoam's)
        if constexpr (std::is_same_v<T, scalar>)
        {
            if (d.type == "uniformTotalPressure" && d.hasP0Function1)
            {
                if (d.hasValue)
                {
                    return std::make_unique<UniformTotalPressurePatchField>(p, d.valueUniform, d.uniformValue, d.values,
                                                                            p0.uniform, p0.uniformValue, p0.values,
                                                                            d.p0Function1);
                }
                return std::make_unique<UniformTotalPressurePatchField>(p, p0.uniform, p0.uniformValue, p0.values,
                                                                        p0.uniform, p0.uniformValue, p0.values,
                                                                        d.p0Function1);
            }
        }
        if (d.hasValue)
            return std::make_unique<TotalPressurePatchField<T>>(
                p, d.valueUniform, d.uniformValue, d.values, p0.uniform, p0.uniformValue, p0.values);
        return std::make_unique<TotalPressurePatchField<T>>(
            p, p0.uniform, p0.uniformValue, p0.values, p0.uniform, p0.uniformValue, p0.values);
    }
