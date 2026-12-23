// pcEqn.H's `rho = thermo.rho()` at the top of the corrector, on the patches: rho_b, fixedRho held
// In place in device_simple_foam.cu, inside DeviceSimpleSolver::correctPressureVelocity.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
        // ...and rho's BOUNDARY with them: `rho = thermo.rho()` is GeometricField::operator=, patch values included, so on
        // rhoSimpleStep's points the registered rho_b is thermo's from here to the tail. Three readers take it: the phiHbyA
        // weighting below, the transonic phid, and the flowRateInletVelocity that U.correctBoundaryConditions() re-evaluates
        // after the correction (flowRateInletVelocityFvPatchVectorField.C:210-220). A heRhoThermo's thermo.rho() is the rho_
        // its EEqn's thermo.correct() made (rhoBndEEqn_); a psiThermo's is p_b psi_b, the current p_b and the T_b thermo.correct()
        // left. brae kept the previous tail's. MEASURED on squareBend (S1 of tests/rho_update_points_vs_openfoam.sh), every solve
        // pinned: with the previous tail's rho_b, p 2.2e-02 and nut 1.9e-02 from OpenFOAM at iteration 2; with this, p below
        // 2.6e-04 and nut 6.8e-03, the rest of the gap then the inlet U written from the assembly (Arrhenius 6296225).
        // CONTROL BRAE_CONTROL_PCEQN_RHO_BOUNDARY_LAG=1: the previous tail's rho_b, as before.
        static const bool pcEqnRhoBoundaryLag = std::getenv("BRAE_CONTROL_PCEQN_RHO_BOUNDARY_LAG") != nullptr;
        if (ctl_.consistent && compressible_ && ofUpdatePoints_ && !pcEqnRhoBoundaryLag
            && rhoBndP_.size() == static_cast<std::size_t>(dbP_.n))
        {
            if (tc_.rhoThermoType && rhoBndEEqn_.size() == rhoBndP_.size())
            {
                deviceCopy(rhoBndP_, rhoBndEEqn_);
            }
            else
            {
                deviceThermoRhoBoundary(dbP_, dp_, TBnd_, tc_, rhoBndP_);
            }
            // ...but a fixedRho patch, which the assignment leaves as it is (holdFixedRho)
            holdFixedRho();
        }
