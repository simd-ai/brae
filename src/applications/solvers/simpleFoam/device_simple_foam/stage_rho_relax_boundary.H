// rho.relax()'s boundary half: T_b, rho_b relaxed, fixedRho held
// In place in device_simple_foam.cu, inside DeviceSimpleSolver::rhoSimpleStep.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
        // ...and the BOUNDARY half of the same field, with the same factor. OF's rho.relax() relaxes the
        // internal and boundary values of one field together; brae keeps them in two buffers, so both
        // have to be stepped here or the pressure equation reads a relaxed rho inside and an unrelaxed
        // one on the patches.
        if (compressible_)
        {
            deviceThermoTBoundary(dbP_, dp_, dbHe_, th_.he, tc_, &th_.T, &TFixMask_, &TFixBnd_, TBnd_);
            if (tIoHold)
            {
                holdInletOutletT(TBnd_);
            }
            if (heRhoLag && rhoBndEEqn_.size() == static_cast<std::size_t>(dbP_.n))
            {
                deviceCopy(rhoBndP_, rhoBndEEqn_);
            }
            else
            {
                deviceThermoRhoBoundary(dbP_, dp_, TBnd_, tc_, rhoBndP_);
            }
            if (rhoBndPPrev_.size() != rhoBndP_.size()) deviceCopy(rhoBndPPrev_, rhoBndP_);   // never on the
            deviceRhoRelaxBuffer(rhoBndP_, rhoBndPPrev_, tc_);                                 // seeded path
            // a fixedRho patch keeps its value through both (holdFixedRho)
            holdFixedRho();
        }
