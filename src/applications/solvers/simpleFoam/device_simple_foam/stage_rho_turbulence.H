// rhoSimpleFoam's turbulence correction: its patch inputs, correctNut's patch nut, alphat's thermal update
// In place in device_simple_foam.cu, inside DeviceSimpleSolver::rhoSimpleStep.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
        // What kEpsilon|kOmegaSST::correct() reads at the patches: mu_b as the EEqn's thermo.correct() left it and nu(patchi)
        // = mu_b/rho_b, rho the one pEqn.H just assigned. They were the step's top values: thermo's rho from before the pressure
        // solve, and T_b from before the energy solve, which a zeroGradient T wall moves (squareBend: k 1.1e-05 off OpenFOAM at
        // iteration 1, Arrhenius 6291525). Under BRAE_CONTROL_RHO_TURB_THERMO_STATE=1 the step's top values, as before.
        if (turbRegistered && compressible_ && rhoBndP_.size() == TBnd_.size())
        {
            deviceThermoMuBoundary(TBnd_, tc_, muBnd_);
            deviceDivide(nuWallBnd_, muBnd_, rhoBndP_);
            deviceGatherWallNu(wfBndIdx_, nuWallBnd_, wfNu_);
        }
        correctTurbulence();
        refreshNutBoundary();   // correctNut's patch nut, as OpenFOAM writes it
        // correctNut's alphat_.correctBoundaryConditions() on alphat's thermal conditions, after the patch nut it reads
        if (alphatThermalValidated_ && ctl_.turbulenceOn)
        {
            updateAlphatThermal();
        }
