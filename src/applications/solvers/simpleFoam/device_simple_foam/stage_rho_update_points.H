// rhoSimpleFoam's step takes OpenFOAM's update points
// In place in device_simple_foam.cu, inside DeviceSimpleSolver::rhoSimpleStep.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
        // rhoSimpleFoam's boundary updates at OpenFOAM's points, as step() takes them: rhoSimpleFoam.C:75-87 runs UEqn, EEqn,
        // pEqn (or pcEqn) and turbulence->correct(), each boundary moving in the constructor or evaluate of its own field's
        // equation (fvMatrix.C:396, fvPatchField.C:336-344), and the energy equation moves none of the boundaries below. So
        // k, epsilon and omega switch, and the turbulent inlets take U's and k's patch values (turbulentIntensityKinetic
        // EnergyInlet.C:129-145, turbulentMixingLengthDissipationRateInlet.C:127-142), at the turbulence correction on the flux
        // the pressure equation produced; pressureInletOutletVelocity evaluates after the momentum solve and after
        // U.correctBoundaryConditions() in pEqn.H, and HbyA on it is constrainHbyA's; totalPressure moves at the pressure
        // assembly and p.relax() blends its value. The momentum assembly took them all before, from the flux the iteration
        // started with and the refValue form of the inlets. CONTROL BRAE_CONTROL_RHO_UPDATE_POINTS_LEGACY=1: the momentum
        // assembly's points, as before.
        static const bool rhoLegacyPoints = std::getenv("BRAE_CONTROL_RHO_UPDATE_POINTS_LEGACY") != nullptr;
        if (!rhoLegacyPoints)
        {
            enterOpenFoamUpdatePoints();
        }
