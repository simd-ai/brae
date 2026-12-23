// the pressure solve's p.correctBoundaryConditions(): a held p face released, coded p evaluated
// In place in device_simple_foam.cu, inside DeviceSimpleSolver::correctPressureVelocity, in the block of `for (int
// nonOrthPass = 0; nonOrthPass < nPass; ++nonOrthPass)`.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
            // the solve's p.correctBoundaryConditions() (fvMatrix::solve) evaluates a held face
            releaseHeldStart(1);
            pHeldValid_ = false;   // ...and the faces setHeldPressureFaces holds
            pHeldStart_ = false;
            // ...and a coded p patch (codedUpdate)
            if (codedPAtPressure())
            {
                codedEvaluate(1);
            }
