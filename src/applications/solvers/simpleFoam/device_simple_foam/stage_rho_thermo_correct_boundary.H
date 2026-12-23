// thermo.correct()'s patches after the energy solve: T_b, an inletOutlet T held, heRhoThermo's rho_b
// In place in device_simple_foam.cu, inside DeviceSimpleSolver::rhoSimpleStep.
// It declares heRhoLag, which the function reads after it.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
        // ...and its patches: T_b from the solved energy, an inletOutlet face's held (the transonic pressure equation's psi_b
        // reads it), and a heRhoThermo's rho_b from the p before the pressure solve, which pEqn.H's `rho = thermo.rho()` takes.
        // squareBend (heRhoThermo, zeroGradient p on its inlet and walls) took rho_b from the solved p instead.
        // CONTROL BRAE_CONTROL_HERHO_RHO_BOUNDARY_POST_SOLVE=1: rho_b from the solved p, as before.
        static const bool heRhoPostSolve = std::getenv("BRAE_CONTROL_HERHO_RHO_BOUNDARY_POST_SOLVE") != nullptr;
        const bool heRhoLag = ofUpdatePoints_ && compressible_ && tc_.rhoThermoType && !heRhoPostSolve;
        if (ofUpdatePoints_ && compressible_)
        {
            deviceThermoTBoundary(dbP_, dp_, dbHe_, th_.he, tc_, &th_.T, &TFixMask_, &TFixBnd_, TBnd_);
            if (tIoHold)
            {
                holdInletOutletT(TBnd_);
            }
            if (heRhoLag)
            {
                // ...on p's patch values as the field holds them (pBoundaryHeld)
                DeviceBuffer<scalar> pbHeld;
                pBoundaryHeld(pbHeld);
                deviceThermoRhoBoundaryFromValues(pbHeld, TBnd_, tc_, rhoBndEEqn_);
            }
        }
