// rhoSimpleFoam's patch thermo for the iteration: T_b, mu_b and nu_w, an inletOutlet T held
// In place in device_simple_foam.cu, inside DeviceSimpleSolver::rhoSimpleStep.
// It declares tIoHold and turbRegistered, which the function reads after it.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
        // Boundary rho and mu for this iteration. Both are T-dependent, so they move with the solution and
        // must be refreshed here rather than seeded once. nuBndConst_ becomes mu_b, which turns the boundary
        // expression nuEffBnd = nuBndConst_ + nut_b into muEff_b = mu_b + rho_b*nut_b once the wall nut is
        // rho_b-weighted (see addWallNutToMuEff).
        // One T_b for all three, as in OF's single boundary loop -- not three separate inversions of he_b.
        // CONTROL BRAE_CONTROL_RHO_T_INLETOUTLET_POST_SOLVE=1: an inletOutlet T's patch value from the solved energy, as before
        static const bool tIoPostSolve = std::getenv("BRAE_CONTROL_RHO_T_INLETOUTLET_POST_SOLVE") != nullptr;
        const bool tIoHold = ofUpdatePoints_ && !tIoPostSolve;
        static const bool turbThermoState = std::getenv("BRAE_CONTROL_RHO_TURB_THERMO_STATE") != nullptr;
        const bool turbRegistered = ofUpdatePoints_ && !turbThermoState;
        deviceThermoTBoundary(dbP_, dp_, dbHe_, th_.he, tc_, &th_.T, &TFixMask_, &TFixBnd_, TBnd_);
        if (tIoHold)
        {
            holdInletOutletT(TBnd_);
        }
        {
            // rho_b = rho(p_b, T_b) on p's patch values as the field holds them (pBoundaryHeld)
            DeviceBuffer<scalar> pbHeld;
            pBoundaryHeld(pbHeld);
            deviceThermoRhoBoundaryFromValues(pbHeld, TBnd_, tc_, rhoBnd_);
        }
        deviceThermoMuBoundary(TBnd_, tc_, muBnd_);
        // OF nu(patchi) = mu_b/rho_b, rho the registered field (turbulenceRhoBnd): the last correctNut's, whose wall nut the
        // momentum assembly below makes again
        if (turbRegistered && rhoBndP_.size() == muBnd_.size())
        {
            deviceDivide(nuWallBnd_, muBnd_, rhoBndP_);
        }
        else
        {
            deviceThermoNuBoundary(dbP_, dp_, TBnd_, tc_, nuWallBnd_);   // OF nu(patchi), for the wall functions
        }
        deviceGatherWallNu(wfBndIdx_, nuWallBnd_, wfNu_);   // same nu, in the wall-face ordering omega/G0 uses
        deviceCopy(nuBndConst_, muBnd_);
