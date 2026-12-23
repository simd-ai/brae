// the fan's jump as this corrector's pressure assembly will compute it
// In place in device_simple_foam.cu, inside DeviceSimpleSolver::correctPressureVelocity.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
        // pcEqn.H:1, `rho = thermo.rho()`, before the assembly below reads rho's patch value on a jump pair; and a fan naming
        // `rho thermo:rho` reads that field under SIMPLE as well
        bool fanThermoRho = false;
        for (const FanPair& f : fanPairs_)
        {
            fanThermoRho = fanThermoRho || (f.isFan && f.curve.thermoRho);
        }
        if (compressible_ && (ctl_.consistent || fanThermoRho) && !fanPairs_.empty())
        {
            formPairRhoThermo();
        }
        // the fan's jump, as p's updateCoeffs at this corrector's assembly will compute it: from `phi` as the corrector
        // finds it (the previous corrector's, or the previous step's), before phiHbyA takes the pair's flux below
        computeFanJump();
        // CONTROL BRAE_CONTROL_FAN_JUMP_AT_TOP=1: applied here, so the SIMPLEC snGrad(p) reads it too
        static const bool fanJumpAtTop = std::getenv("BRAE_CONTROL_FAN_JUMP_AT_TOP") != nullptr;
        if (fanJumpAtTop)
        {
            applyFanJump();
        }
