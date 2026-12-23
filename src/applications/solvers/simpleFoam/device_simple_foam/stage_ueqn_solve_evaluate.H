// the momentum solve's U.correctBoundaryConditions()
// In place in device_simple_foam.cu, inside DeviceSimpleSolver::solveMomentumPredictor.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
        // fluxCorrectedVelocity's evaluate, the solved cells' value with the flux's normal component
        // (fluxCorrectedVelocityFvPatchVectorField.C:90-121), first: it is part of the same U.correctBoundaryConditions()
        // whose stored copies follow. fixedShearStress is still updated() and keeps the assembly's value
        if (ctl_.momentumPredictor)
        {
            updateFluxCorrectedU();
        }
        // the momentum solve's U.correctBoundaryConditions(): the freestream faces' stored value is now the
        // blend of the solved cells under the valueFraction this assembly built
        if (freestreamStored() && ctl_.momentumPredictor)
        {
            for (int k = 0; k < 3; ++k) deviceBCValue(dbU_.comp[k], Uk_[k], UbStored_[k]);
        }
        // ...and the inletOutlet faces': the blend under the valueFraction this assembly switched
        if (ioStoredU() && ctl_.momentumPredictor)
        {
            for (int k = 0; k < 3; ++k)
            {
                deviceBCValue(dbU_.comp[k], Uk_[k], UbIo_[k]);
            }
        }
        // ...and a held uniformFixedGradient or uniformMixed face, whose file value that evaluate replaces
        if (ctl_.momentumPredictor)
        {
            releaseHeldStart(0);
        }
        // ...and a coded U patch's evaluate (codedUpdate)
        if (ctl_.momentumPredictor)
        {
            codedEvaluate(0);
        }
