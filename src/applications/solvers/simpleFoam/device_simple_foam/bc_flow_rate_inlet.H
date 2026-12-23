// flowRateInletVelocity's updateCoeffs
// In place in device_simple_foam.cu, at namespace scope.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
    // flowRateInletVelocity's updateCoeffs. OpenFOAM runs it inside the momentum matrix constructor
    // (fvMatrix.C:396 -> flowRateInletVelocityFvPatchVectorField.C:201-238), where it ASSIGNS the patch
    // value outright -- `operator==(avgU*n)` at .C:195-196 -- so the case file's `value` survives only
    // until the first assembly. This lives here, in the one method all three steps enter
    // (step / rhoSimpleStep / pimpleStep), beside the other updateCoeffs equivalents.
    //
    // It used to be called ONLY from rhoSimpleStep and from revalidateAfterThermo, both compressible: on
    // the incompressible and PIMPLE lineages frMagSf_ was built and never read, so a flowRateInletVelocity
    // inlet of EITHER form stayed at the file's seed for the whole run. Measured on a laminar duct against
    // real simpleFoam, seed (5 0 0) against OpenFOAM's 5.166: U 1.10e-02 at iteration 1 growing to
    // 3.28e-02, and 7.02e-01 on a mass-form case whose rhoInlet is not 1.
    void DeviceSimpleSolver::updateFlowRateInlets()
    {
        if (frPatches_.empty()) return;
        // The registered rho, when there is one. rhoBndP_ is the solver's RELAXED boundary density and is
        // what OF's lookupPatchField returns; rhoBnd_ is the thermo one. Feeding the thermo density where
        // the flux uses the relaxed one is the angledDuct defect -- see the note in rhoSimpleStep.
        const DeviceBuffer<scalar>& frRho =
            (rhoBndP_.size() == static_cast<std::size_t>(dbP_.n)) ? rhoBndP_ : rhoBnd_;
        const bool rhoRegistered = compressible_ && frRho.size() == static_cast<std::size_t>(dbP_.n);
        for (std::size_t k = 0; k < frPatches_.size(); ++k)
        {
            const FlowRatePatch& fp = frPatches_[k];
            scalar sumRhoA = 0.0;
            if (!fp.isMass)
            {
                // The volumetric branch: rho is literally one{} (.C:208-210), so the divisor is pure area.
                // deviceSumMag and a plain sum coincide -- the mask is magSf on the patch, 0 elsewhere.
                sumRhoA = deviceSumMag(frMagSf_[k]);
            }
            else if (rhoRegistered)
            {
                // `rho thermo:rho`: that registered field's patch values (.C:215-221), heRhoThermo's
                const DeviceBuffer<scalar>& rho = fp.thermoRho ? thermoRhoBoundary(fp.name) : frRho;
                sumRhoA = deviceDot(rho, frMagSf_[k]);              // .C:215-220
            }
            else if (fp.thermoRho)
            {
                thermoRhoBoundary(fp.name);
            }
            else if (fp.rhoInlet > 0.0)
            {
                sumRhoA = fp.rhoInlet * deviceSumMag(frMagSf_[k]);    // .C:233
            }
            else
            {
                // No usable density: OpenFOAM FatalErrors when `rhoInlet` is absent (.C:225-231), and
                // with `rhoInlet 0` it passes that guard, divides by zero and writes inf/nan while
                // exiting 0 -- checked on validation/incFR. Neither is a run worth producing, and
                // silently taking rho = 1 instead would be a wrong inlet velocity with no message.
                throw std::runtime_error(
                    "brae: flowRateInletVelocity on patch '" + fp.name + "' gives a massFlowRate, and "
                    "this solver registers no density field to divide it by. OpenFOAM needs a positive "
                    "`rhoInlet` here and fails without one (flowRateInletVelocityFvPatchVectorField.C:"
                    "225-231); with `rhoInlet 0` it divides by zero and writes inf. Supply a positive "
                    "rhoInlet, or use volumetricFlowRate.");
            }
            if (sumRhoA <= 0.0) continue;
            deviceUpdateFlowRateInlet(dbU_, frMagSf_[k], -fp.mdot / sumRhoA, frNx_, frNy_, frNz_);
        }
    }
