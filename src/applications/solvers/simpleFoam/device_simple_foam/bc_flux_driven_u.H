// the flux-driven U patches: permeable, pressure-driven inlets, swirlFlowRate (mass), scaled profiles
// In place in device_simple_foam.cu, at namespace scope.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
    // pressurePermeableAlphaInletOutletVelocity (alpha `none`): its updateCoeffs on the boundary flux as it stands, at the
    // momentum assembly and at the U.correctBoundaryConditions() after the pressure correction. refValue (phi/magSf)*n,
    // or phi/(rho_b*magSf)*n under rhoSimpleFoam, whose phi is a mass flux and whose rho_b is the registered rho's
    // (lookupPatchField(rhoName_), .C:142-147: rhoBndP_), and valueFraction neg(phi) (.C:127-176). brae built the patch
    // at its constructor's state (valueFraction 1, refValue 0, .C:86-90) and never updated it: a no-slip wall where
    // OpenFOAM lets the flux in. MEASURED on the bc_rows permeable rows at step 20: simpleFoam 3.3e-09, pimpleFoam 9.2e-12,
    // rhoSimpleFoam 8.9e-11 from OpenFOAM; under this control 7.1e+04, 6.3 and 0.94 (Arrhenius 6710996). CONTROL
    // BRAE_CONTROL_PERMEABLE_U_FROZEN=1: the constructor's state, as before.
    void DeviceSimpleSolver::updatePermeableU()
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_PERMEABLE_U_FROZEN") != nullptr;
        if (!hasPermeableU_ || frozen)
        {
            return;
        }
        const DeviceBuffer<scalar>* rhoB = nullptr;
        if (compressible_)
        {
            if (rhoBndP_.size() != static_cast<std::size_t>(dbU_.comp[0].n))
            {
                throw std::runtime_error("brae: permeableAlphaPressureInletOutletVelocity under a mass flux reached its update "
                                         "before the registered rho's patch values were set");
            }
            rhoB = &rhoBndP_;
        }
        deviceUpdatePermeableAlphaPiov(dbU_, permMaskU_, permNx_, permNy_, permNz_, phiBnd_, rhoB);
        // pressureInletOutletParSlipVelocity reads U's cells as they stand at its updateCoeffs (.C:130-131), and this is
        // called at those instants. CONTROL BRAE_CONTROL_PARSLIP_NO_TANGENTIAL=1: the cells left out, so the refValue is
        // the flux's normal velocity alone (the permeable wall's form)
        if (hasParSlipU_)
        {
            static const bool noTangential = std::getenv("BRAE_CONTROL_PARSLIP_NO_TANGENTIAL") != nullptr;
            DeviceBuffer<scalar> cells[3];
            if (!noTangential)
            {
                for (int k = 0; k < 3; ++k)
                {
                    deviceGatherPatchInternal(dbU_.comp[k], Uk_[k], cells[k]);
                }
            }
            deviceUpdateParSlipPiov(dbU_,
                                    permMaskU_,
                                    permNx_,
                                    permNy_,
                                    permNz_,
                                    phiBnd_,
                                    rhoB,
                                    noTangential ? nullptr : cells);
        }
    }

    // The pressure-driven velocity inlets (PressureFluxVelocityPatchField): their updateCoeffs on the boundary flux as it
    // stands -- refValue n*phi/magSf, inletDir*phi/((n & inletDir)*magSf), divided by rho_b under a mass flux, and
    // valueFraction 1 or neg(phi) by kind; pressureInletUniformVelocity's mean over its patch -- at the points
    // updatePermeableU runs. CONTROL BRAE_CONTROL_PRESSURE_FLUX_U_FROZEN=1: the dictionary's state for the whole run.
    void DeviceSimpleSolver::updatePressureFluxU()
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_PRESSURE_FLUX_U_FROZEN") != nullptr;
        if (!hasPressureFluxU_ || frozen)
        {
            return;
        }
        const DeviceBuffer<scalar>* rhoB = nullptr;
        if (compressible_)
        {
            if (rhoBndP_.size() != static_cast<std::size_t>(dbU_.comp[0].n))
            {
                throw std::runtime_error("brae: a pressure-driven velocity inlet under a mass flux reached its update "
                                         "before the registered rho's patch values were set");
            }
            rhoB = &rhoBndP_;
        }
        deviceUpdatePressureFluxVelocity(dbU_, pfKindU_, pfN_, pfDir_, phiBnd_, rhoB, pfUniformStart_, pfUniformCount_);
        // The three fixedValue kinds end their updateCoeffs in operator== (pressureInletVelocityFvPatchVectorField.C:119,
        // pressureInletUniformVelocityFvPatchVectorField.C:103, pressureDirectedInletVelocityFvPatchVectorField.C:151): the
        // STORED value moves with it, and the momentum assembly's fvc::grad(U) reads the stored values on the mixed-mask
        // faces (UbStored_, deviceStoredFreestreamValues), these among them. The inlet-outlet pair are mixed: their stored
        // value waits for the evaluate. MEASURED on the bc_rows simpleFoam channel, pressureDirectedInletVelocity with
        // inletDirection (1 0.2 0) and value (10 0 0), whose first update forms (10 2 0): U 5.6e-02 (relative) from
        // OpenFOAM after one iteration and the row's gate 1.9e-02 at iteration 20 (Arrhenius 6715582, 6715943); with the
        // file's value (10 2 0), 1.7e-13 after one (6715977); with the stored value moved here, the gate 4.2e-12
        // (6716067). CONTROL BRAE_CONTROL_PRESSURE_FLUX_U_STORED_AS_READ=1: the stored value left until the corrector's
        // evaluate
        static const bool storedAsRead = std::getenv("BRAE_CONTROL_PRESSURE_FLUX_U_STORED_AS_READ") != nullptr;
        if (freestreamStored() && !storedAsRead)
        {
            deviceStoreRefValues(dbU_, pfFixedU_, UbStored_);
        }
    }

    // swirlFlowRateInletVelocity's updateCoeffs where phi is a mass flux: tangentialVelocity + n*avgU/rho_b, rho_b the
    // registered rho's patch values (rhoBndP_, what lookupPatchField returns) at every call
    // (swirlFlowRateInletVelocityFvPatchVectorField.C:178-184). A volumetric flux needs nothing here: the condition's value
    // is constant in time and formed at its first update (.C:176). CONTROL BRAE_CONTROL_SWIRL_FLOW_RATE_VOLUMETRIC=1: the
    // volumetric form under a mass flux too
    void DeviceSimpleSolver::updateSwirlFlowRateMassU()
    {
        static const bool volumetric = std::getenv("BRAE_CONTROL_SWIRL_FLOW_RATE_VOLUMETRIC") != nullptr;
        if (!hasSwirlFlowRateU_ || !compressible_ || volumetric)
        {
            return;
        }
        if (rhoBndP_.size() != static_cast<std::size_t>(dbU_.comp[0].n))
        {
            throw std::runtime_error("brae: swirlFlowRateInletVelocity under a mass flux reached its update before the "
                                     "registered rho's patch values were set");
        }
        // a patch naming `rho thermo:rho` divides by that field's patch values (.C:181-184): rho's with those runs replaced.
        // CONTROL BRAE_CONTROL_SWIRL_FLOW_RATE_RHO_REGISTERED=1: the registered rho everywhere, the name dropped
        static const bool registeredOnly = std::getenv("BRAE_CONTROL_SWIRL_FLOW_RATE_RHO_REGISTERED") != nullptr;
        const DeviceBuffer<scalar>& rho = (swThermoRho_.empty() || registeredOnly)
                                        ? rhoBndP_
                                        : withThermoRhoRuns(rhoBndP_, swThermoRho_, swRhoNamed_);
        deviceSetRefValuesOverRho(dbU_, swMask_, swTang_, swNormal_, rho);
    }

    // The flow-rate outlets and flowRateInletVelocity's extrapolated profile (ScaledProfileVelocityPatchField): their
    // updateCoeffs on the cells as they stand, a mass rate weighted by the registered rho's patch values (rhoBndP_, the
    // field lookupPatchField returns) or, on a solver that registers none, by the condition's rhoOutlet|rhoInlet; the
    // matched outlets after the others, off their inlet patch's value. CONTROL BRAE_CONTROL_SCALED_PROFILE_U_FROZEN=1:
    // the file's value for the whole run.
    void DeviceSimpleSolver::updateScaledProfileU()
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_SCALED_PROFILE_U_FROZEN") != nullptr;
        if (!hasScaledProfileU_ || frozen)
        {
            return;
        }
        const bool registered = compressible_;
        if (registered && rhoBndP_.size() != static_cast<std::size_t>(dbU_.comp[0].n))
        {
            throw std::runtime_error("brae: a flow-rate velocity patch under a mass rate reached its update before the "
                                     "registered rho's patch values were set");
        }
        for (std::size_t k = 0; k < spName_.size(); ++k)
        {
            if (!spMass_[k] || registered)
            {
                continue;
            }
            // flowRateOutletVelocityFvPatchVectorField.C:209-215 and flowRateInletVelocity...C:225-231: no registered rho
            // and no positive constant; matchedFlowRateOutletVelocity...C:228-231: no registered rho at all
            if (spMatched_[k] || spRhoFallback_[k] < 0)
            {
                throw std::runtime_error("brae: the flow-rate velocity patch '" + spName_[k] + "' gives a mass rate and "
                                         "this solver registers no density field" + std::string(spMatched_[k] ? "" :
                                         ", nor does the patch give a positive rhoOutlet|rhoInlet")
                                         + "; OpenFOAM stops there.");
            }
        }
        // a patch naming `rho thermo:rho` weights its sums by that field's patch values (flowRateOutletVelocityFvPatch
        // VectorField.C:199-205), the others by rho's: one buffer on the boundary layout, rho's with those runs replaced
        const DeviceBuffer<scalar>* rhoB = registered ? &rhoBndP_ : nullptr;
        if (!spThermoRho_.empty())
        {
            const std::vector<scalar> tr = thermoRhoBoundary(spName_.front()).host();
            std::vector<scalar> rho = rhoBndP_.host();
            for (const auto& run : spThermoRho_)
            {
                for (label j = 0; j < run.second; ++j)
                {
                    const std::size_t f = static_cast<std::size_t>(run.first + j);
                    rho[f] = tr[f];
                }
            }
            spRho_.copyFrom(rho);
            rhoB = &spRho_;
        }
        deviceUpdateScaledProfileVelocity(dbU_, spStart_, spCount_, spSign_, spRate_, spMassD_, spRhoFallbackD_,
                                          spInStart_, spInCount_, spN_, Uk_[0], Uk_[1], Uk_[2],
                                          rhoB);
        // each is a fixedValue whose updateCoeffs ends in operator== (flowRateOutletVelocityFvPatchVectorField.C:181,
        // matchedFlowRateOutletVelocity...C:184, flowRateInletVelocity...C:191): the stored value the assembly's
        // fvc::grad(U) reads moves with it, as updatePressureFluxU's fixedValue kinds' does.
        // CONTROL BRAE_CONTROL_SCALED_PROFILE_U_STORED_AS_READ=1: the stored value left until the corrector's evaluate
        static const bool storedAsRead = std::getenv("BRAE_CONTROL_SCALED_PROFILE_U_STORED_AS_READ") != nullptr;
        if (freestreamStored() && !storedAsRead)
        {
            deviceStoreRefValues(dbU_, spFaceU_, UbStored_);
        }
    }
