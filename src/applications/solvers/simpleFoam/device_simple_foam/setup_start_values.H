// set-up: U's and p's start-from-value patches (mapped starts, held starts)
// In place in device_simple_foam.cu, inside DeviceSimpleSolver::DeviceSimpleSolver.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
        mappedStartPending_[0] = collectMappedStart(U, fvp, mappedStartIdx_[0], mappedStartVal_[0]);
        mappedStartPending_[1] = collectMappedStart(p, fvp, mappedStartIdx_[1], mappedStartVal_[1]);
        // uniformFixedGradient and uniformMixed with a `value` on U or p: the file's value until the field's first evaluate,
        // the coefficients zero until its first update (holdStartUpdate, releaseHeldStart). OpenFOAM's createPhi flux,
        // validate()'s grad(U), the first momentum assembly's grad(p) and SIMPLEC's snGrad(p) read that state
        {
            DeviceBoundary* uc[3] = {&dbU_.comp[0], &dbU_.comp[1], &dbU_.comp[2]};
            DeviceBoundary* pc[3] = {&dbP_, nullptr, nullptr};
            heldStartUpdatePending_[0] = holdStartFaces(U, fvp, uc, heldStartIdx_[0], heldStartGrad_[0], heldStartRef_[0],
                                                        heldStartFrac_[0]);
            heldStartUpdatePending_[1] = holdStartFaces(p, fvp, pc, heldStartIdx_[1], heldStartGrad_[1], heldStartRef_[1],
                                                        heldStartFrac_[1]);
            heldStartValuePending_[0] = heldStartUpdatePending_[0];
            heldStartValuePending_[1] = heldStartUpdatePending_[1];
        }
