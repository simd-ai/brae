// each later non-orthogonal pass's pEqn constructor: fixedMean, coded/expr and outletMachNumber on p again
// In place in device_simple_foam.cu, inside DeviceSimpleSolver::correctPressureVelocity, in the block of `for (int
// nonOrthPass = 0; nonOrthPass < nPass; ++nonOrthPass)`.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
            // fixedMean again, on the cells the last pass solved, before this pass's gradient reads its faces. CONTROL
            // BRAE_CONTROL_FIXED_MEAN_ONCE_PER_CORRECTOR=1: the first pass's value kept through the later ones
            static const bool fixedMeanOncePerCorrector = std::getenv("BRAE_CONTROL_FIXED_MEAN_ONCE_PER_CORRECTOR") != nullptr;
            if (fixedMeanAtPressure && nonOrthPass > 0 && !fixedMeanOncePerCorrector)
            {
                updateFixedMean();
            }
            // ...and p's coded and expression conditions, which this pass's constructor updates again after the last
            // pass's evaluate cleared their flag (fvMatrix.C:396, fvPatchField.C:336-345)
            if (nonOrthPass > 0 && codedPAtPressure())
            {
                updateCodedAndExprP();
            }
            // ...and outletMachNumberPressure's: the last pass's evaluate cleared its flag, and in the process's first
            // iteration p's old level now holds the first pass's value (updateOutletMachP)
            if (nonOrthPass > 0)
            {
                updateOutletMachP(1);
            }
