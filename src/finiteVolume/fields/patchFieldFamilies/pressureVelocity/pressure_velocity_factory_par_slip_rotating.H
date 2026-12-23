// makePatchFieldImpl (fv_patch_field.cuh), family pressureVelocity:
//     pressureInletOutletParSlipVelocity, rotatingPressureInletOutletVelocity
// A fragment of the factory's body, included there once at its place in the chain of branches; the chain
// is first-match, so its order is the factory's. It uses the function's parameters and the locals
// declared before it, and is not a header of its own.

    if (d.type == "pressureInletOutletParSlipVelocity")
    {
        if constexpr (std::is_same<T, vector>::value)
        {
            const std::string who = "brae: pressureInletOutletParSlipVelocity on patch " + p.name + ": ";
            // value MUST_READ (pressureInletOutletParSlipVelocityFvPatchVectorField.C:83)
            if (!d.hasValue)
            {
                throw std::runtime_error(who + "no `value`, which OpenFOAM requires (readValueEntry MUST_READ, .C:83).");
            }
            // phi and rho name the fields its updateCoeffs looks up (.C:79-80, :124, :139); the drivers that carry it
            // hand it their own flux and registered rho
            if (d.phiName != "phi")
            {
                throw std::runtime_error(who + "names `phi " + d.phiName + "`; brae hands it the solver's own flux, phi.");
            }
            if (d.flowRateRhoName != "rho")
            {
                throw std::runtime_error(who + "names `rho " + d.flowRateRhoName + "`; brae hands it the registered rho.");
            }
            std::vector<vector> readValue = d.valueUniform
                ? std::vector<vector>(static_cast<std::size_t>(p.size), d.uniformValue)
                : d.values;
            return std::make_unique<PressureInletOutletParSlipVelocityPatchField>(
                p,
                std::move(readValue));
        }
        else
        {
            throw std::runtime_error(
                "brae: pressureInletOutletParSlipVelocity is a vector condition (patch " + p.name + ").");
        }
    }
    if (d.type == "rotatingPressureInletOutletVelocity")
    {
        // pressureInletOutletVelocity whose refValue is the tangential part of -omega ^ (Cf - axis (axis & Cf)), set at
        // construction (rotatingPressureInletOutletVelocityFvPatchVectorField.C:35-50, :92-94): the tangentialVelocity
        // the piov branch above builds for the drivers that carry it, and interFoam claims before the factory runs
        // (inter_case_cpp.cu, claimTangentialVelocity) and builds as that pressureInletOutletVelocity. A
        // `tangentialVelocity` entry of the rotating type's own is read by the base constructor (pressureInletOutlet
        // VelocityFvPatchVectorField.C:86-92) and overwritten by this refValue (:97), its write leaving it out
        // (:127-136): read and never used, so it is not parsed here either (foam_field_reader.cuh, tvUnparsed).
        // A driver whose update forms the directionMixed value from the refValue (carriesRotatingPiov: simpleFoam's,
        // pimpleFoam's and rhoSimpleFoam's DeviceSimpleSolver) is handed the same pressureInletOutletVelocity here,
        // the tangential velocity formed as interFoam's claim forms it.
        if constexpr (std::is_same<T, vector>::value)
        {
            if (genericUpdateCarried() & carriesRotatingPiov)
            {
                const std::string who = "brae: patch " + p.name + " is rotatingPressureInletOutletVelocity ";
                if (!d.rpOmegaForm.empty() || !d.hasRpOmega)
                {
                    throw std::runtime_error(
                        who + (d.hasRpOmega ? std::string("with `omega` as `") + d.rpOmegaForm + " ...`"
                                            : std::string("with no `omega`"))
                        + "; OpenFOAM requires it (Function1<vector>::New, .C:92) and brae reads its `constant (x y z)` "
                          "form only.");
                }
                if (!(mag(d.rpOmega) > scalar(0)))
                {
                    // OpenFOAM divides by mag(omega) unguarded (.C:41): the axis of a zero rate is undefined
                    throw std::runtime_error(who + "with a zero `omega`, whose axis OpenFOAM forms as omega/mag(omega) "
                                             "(.C:41).");
                }
                auto piov = std::make_unique<PressureInletOutletVelocityPatchField<T>>(
                    p,
                    d.valueUniform,
                    d.uniformValue,
                    d.values);
                // BRAE_CONTROL_ROTATING_PIOV_NO_ROTATION=1: the rotation left out, a plain pressureInletOutletVelocity --
                // the rows' wrong form (as interFoam's claim)
                static const bool noRotation = std::getenv("BRAE_CONTROL_ROTATING_PIOV_NO_ROTATION") != nullptr;
                if (!noRotation && p.size > 0)
                {
                    const vector om = d.rpOmega;
                    const vector axisHat = om/mag(om);
                    std::vector<vector> tv(static_cast<std::size_t>(p.size));
                    for (std::size_t i = 0; i < tv.size(); ++i)
                    {
                        const vector& cf = p.Cf[i];
                        tv[i] = cross(om*scalar(-1), cf - axisHat*dot(axisHat, cf));
                    }
                    piov->setTangentialVelocity(std::move(tv));
                }
                return piov;
            }
        }
        throw std::runtime_error(
            "brae: patch " + p.name + " is rotatingPressureInletOutletVelocity, a pressureInletOutletVelocity with a "
            "tangential inflow velocity from `omega`, which this solver does not apply -- it would silently run with zero "
            "tangential velocity. Only interFoam and the drivers on DeviceSimpleSolver carry it.");
    }
