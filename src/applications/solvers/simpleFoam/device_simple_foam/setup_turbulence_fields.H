// set-up: the turbulence fields' boundaries (k|nuTilda, epsilon|omega, the transition fields)
// In place in device_simple_foam.cu, inside DeviceSimpleSolver::DeviceSimpleSolver.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
        if (ctl_.turbulent)
        {
            nv = nut->internal;   // nut is the ONLY turbulence field for pure LES (Smagorinsky); read it for every model.
            if (!ctl_.les)        // RAS/DES transport scalars: pure-LES Smagorinsky is ALGEBRAIC (no k/epsilon/omega/nuTilda, no wall distance).
            {
                refuseHeldStart(*k, fvp, ctl_.sa ? "nuTilda" : "k");
                if (!ctl_.sa)
                {
                    refuseHeldStart(*eps, fvp, ctl_.sst ? "omega" : "epsilon");
                }
                dbK_   = buildDeviceBoundary(*k, fvp, g);        // SA: the "k" slot holds nuTilda
                dk_.copyFrom(k->internal);
                ioFreshCtor_[0] = ioFreshAtConstruction(*k, fvp);
                mappedStartPending_[2] = collectMappedStart(*k, fvp, mappedStartIdx_[2], mappedStartVal_[2]);
                if (!ctl_.sa)
                {
                    // fixedInternalValue on omega: the kOmegaSST family's omega equation holds the patch's cells
                    // (deviceKOmegaSSTCorrect, omegaManipMask). The epsilon equations and kOmegaSSTLM's do not here.
                    const std::vector<label> fiv = fixedInternalValueCells<scalar>(eps->boundary, fvp, nC_);
                    if (!fiv.empty() && (!ctl_.sst || ctl_.lm))
                    {
                        refuseFixedInternalValue<scalar>(eps->boundary, fvp, ctl_.sst ? "omega" : "epsilon",
                                                         std::string("This driver's ")
                                                         + (ctl_.lm ? "kOmegaSSTLM" : "epsilon") + " equation");
                    }
                    if (!fiv.empty())
                    {
                        omegaFivMask_.copyFrom(fiv);
                    }
                    dbEps_ = buildDeviceBoundary(*eps, fvp, g);
                    de_.copyFrom(eps->internal);   // 2nd scalar (omega/eps); SA has none
                    ioFreshCtor_[1] = ioFreshAtConstruction(*eps, fvp);
                    mappedStartPending_[3] = collectMappedStart(*eps, fvp, mappedStartIdx_[3], mappedStartVal_[3]);
                }
                if (ctl_.sst || ctl_.sa)
                {
                    ctorMark("pre-wallDist");
                    computeWallDistance(m, g, fvp);
                }
                if (ctl_.lm && ReThetat && gammaInt)   // kOmegaSSTLM transition fields
                {
                    dbReThetat_ = buildDeviceBoundary(*ReThetat, fvp, g);
                    ReThetat_.copyFrom(ReThetat->internal);
                    dbGammaInt_ = buildDeviceBoundary(*gammaInt, fvp, g);
                    gammaInt_.copyFrom(gammaInt->internal);
                    gammaIntEff_.copyFrom(std::vector<scalar>(nC_, 0.0));   // OF kOmegaSSTLM ctor: gammaIntEff_ = Zero (no Pk on iter 1, before correctReThetatGammaInt updates it)
                }
            }
        }
