// set-up: a wedge's value as its constructor leaves it
// In place in device_simple_foam.cu, inside DeviceSimpleSolver::DeviceSimpleSolver.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
        // a wedge's value as its constructor leaves it: wedgeFvPatchField's dictionary constructor never reads `value` (NO_READ)
        // and evaluates the rotated cell (wedgeFvPatchField.C). The descriptor comes with refValue the value read, whose blend
        // with the cell is not that, and every reader before the first momentum assembly's update took the blend: the start's
        // Uf, fvc::interpolate(U) (enableUf), and the old level the first step stores (advanceTime), both of which fvc::ddtCorr
        // reads. MEASURED on movingCone restarted at index 3 (Arrhenius 6179748): the first step's U 7.4e-8 from OpenFOAM's
        // restart on the blend. CONTROL BRAE_CONTROL_WEDGE_START_BLEND=1: the blend
        static const bool wedgeStartBlend = std::getenv("BRAE_CONTROL_WEDGE_START_BLEND") != nullptr;
        if (hasWedge_ && !wedgeStartBlend)
        {
            deviceUpdateWedge(dbU_, Uk_[0], Uk_[1], Uk_[2]);
        }
