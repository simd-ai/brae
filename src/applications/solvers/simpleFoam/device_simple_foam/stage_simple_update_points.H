// simpleFoam's step takes OpenFOAM's update points
// In place in device_simple_foam.cu, inside DeviceSimpleSolver::step.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
        // simpleFoam's boundary updates at OpenFOAM's points, pimpleStep's (simpleFoam.C:112-117 is pimpleFoam's order with one
        // outer and one inner corrector, and the same fvMatrix constructors and evaluates move the same boundaries): k and
        // epsilon|omega|nuTilda switched, and the turbulent inlets made from U's and k's patch values, at the turbulence
        // correction; the limiters' gradients on the stored values; totalPressure and p inletOutlet at the pressure assembly;
        // pressureInletOutletVelocity after the momentum solve and the correction; the wall nut held from correctNut. The
        // momentum assembly took them all before, from the flux the iteration started with and the refValue form of the
        // inlets. MEASURED against OpenFOAM v2412, every solve pinned: incompressible/simpleFoam/squareBend from rest (a
        // turbulentIntensityKineticEnergyInlet and turbulentMixingLengthDissipationRateInlet), iteration 1, nut on the inlet
        // 3.4 from OpenFOAM, 4.2e-04 with these points; windAroundBuildings from OpenFOAM's iteration 20 at p relaxation 1,
        // U on its pressureInletOutletVelocity outlet 9.2e-04, 7.4e-08 (Arrhenius 5870755, 5870922). pitzDaily, which has
        // no such patch, is the same to the bit either way. rhoSimpleStep takes the same points (see there). CONTROL
        // BRAE_CONTROL_STEADY_UPDATE_POINTS_LEGACY=1: the momentum assembly's points, as before.
        static const bool legacyPoints = std::getenv("BRAE_CONTROL_STEADY_UPDATE_POINTS_LEGACY") != nullptr;
        if (!legacyPoints)
        {
            enterOpenFoamUpdatePoints();
        }
