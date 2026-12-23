// UEqn's fvMatrix constructor: every patch's updateCoeffs at the momentum assembly
// In place in device_simple_foam.cu, inside DeviceSimpleSolver::solveMomentumPredictor.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
        // inletOutlet BCs: resolve each IO face to fixedValue|zeroGradient from the PREVIOUS step's boundary flux
        // (OF updateCoeffs uses the prior corrector's phi). No-op when a boundary has no inletOutlet faces.
        deviceUpdateInletOutlet(dbU_, phiBnd_);
        // p's inletOutlet: pimpleStep and step() switch it at every pressure assembly instead, where OpenFOAM does (see
        // the pressure corrector), rhoSimpleStep too; the legacy points keep this one
        static const bool pIOAtMomentum = std::getenv("BRAE_CONTROL_P_IO_AT_MOMENTUM") != nullptr;
        if (!ofUpdatePoints_ || pIOAtMomentum)
        {
            deviceUpdateInletOutlet(dbP_, phiBnd_);
        }
        // flowRateInletVelocity, at OpenFOAM's own point for it -- see updateFlowRateInlets.
        updateFlowRateInlets();
        // The ENERGY boundary too. dbHe_ inherits T's BC types, so an `inletOutlet` T outlet -- which
        // every stock rhoSimpleFoam tutorial has -- arrives here masked as inletOutlet and MUST be
        // resolved per iteration like the others. It was omitted: the mask was set at build time and
        // never consulted, so the outlet enthalpy stayed clamped at fixedValue(inletValue) with full
        // convection AND laplacian coupling, where OF switches to zeroGradient on outflow. It propagated
        // straight into rhoBnd_ (built from dbHe_), hence the outlet density, the outlet mass flux and
        // the pressure field.
        if (compressible_ && dbHe_.n) deviceUpdateInletOutlet(dbHe_, phiBnd_);
        // NOTE: the turbulent-inlet refresh does NOT belong here. It moved into correctTurbulence(),
        // which is where OF updates it -- see the comment there.
        // pimpleStep switches kEpsilon's, the kOmegaSST family's and the SpalartAllmaras family's k and epsilon|omega
        // (nuTilda) at the turbulence correction
        // instead (correctTurbulence)
        static const bool turbSwitchAtMomentum = std::getenv("BRAE_CONTROL_TURB_SWITCH_AT_MOMENTUM") != nullptr;
        if (ctl_.turbulent && !ctl_.les)   // pure LES has no k/epsilon/omega boundaries (algebraic nut)
        {
            if (!ofUpdatePoints_ || turbSwitchAtMomentum || !switchesAtTurbulenceCorrection(ctl_))
            {
                deviceUpdateInletOutlet(dbK_, phiBnd_);
                deviceUpdateInletOutlet(dbEps_, phiBnd_);
            }
            if (ctl_.lm)
            {
                deviceUpdateInletOutlet(dbReThetat_, phiBnd_);
                deviceUpdateInletOutlet(dbGammaInt_, phiBnd_);
            }
        }
        // simple.loop()'s storePrevIterFields: p's prevIter, boundary included (pimpleControl.C:243, 259: once an outer
        // iteration, before the momentum predictor)
        deviceCopy(pPrevIter_, dp_);
        if (freestreamStored()) deviceCopy(pbPrev_, pbStored_);
        if (hasTotalP_) deviceCopy(tpPrev_, dbP_.refValue);
        if (!fixedMean_.empty()) deviceCopy(fmPrev_, dbP_.refValue);
        if (!relaxFacesP_.empty()) deviceCopy(uhPrev_, dbP_.refValue);
        if (!pTables_.empty()) deviceCopy(ptPrev_, dbP_.refValue);
        // ...and a fixedFluxPressure face's: p_c + gradient/deltaCoeffs, the last evaluate's
        if (dbP_.nSnGradFaces > 0) deviceBCValue(dbP_, dp_, ffpPrev_);
        // ...and the held faces' (setHeldPressureFaces): what they hold, where the last p.relax() left them
        if (pHeldMask_.size())
        {
            deviceBCValue(dbP_, dp_, pHeldPrev_);
            heldPressureFaces(pHeldPrev_);
        }
        // mixed freestreamVelocity: updateCoeffs inside the momentum fvMatrix constructor rebuilds its
        // valueFraction from the STORED patch velocity (UbStored_, what the last evaluate left). Its pressure
        // partner moves at the pressure assembly instead (correctPressureVelocity). The control re-derives
        // Up from the cells and moves both here, once an iteration, as this driver did before: on the boxy5
        // UAV that left iteration 1's Ux at 0.534657 against OpenFOAM's 0.553727.
        if (hasMixed_)
        {
            if (freestreamStored())
                deviceUpdateMixedFreestream(dbU_, dbP_, phiBnd_, Uk_[0], Uk_[1], Uk_[2],
                                            compressible_ ? &rhoBnd_ : nullptr, /*which=*/1,
                                            &UbStored_[0], &UbStored_[1], &UbStored_[2]);
            else
                deviceUpdateMixedFreestream(dbU_, dbP_, phiBnd_, Uk_[0], Uk_[1], Uk_[2],
                                            compressible_ ? &rhoBnd_ : nullptr);   // phiBnd_ is a MASS flux
        }
        // turbulentDigitalFilterInlet: updateCoeffs inside this assembly's fvMatrix constructor draws the step's value, once a
        // time index; fvc::grad(U) and the flux the correctors build read it from here on
        if (!dfm_.empty() || !dfsem_.empty() || !turbInlet_.empty())
        {
            updateDfmInlets();
        }
        // mapped: its updateCoeffs inside this assembly's fvMatrix constructor samples the U the iteration starts from;
        // ...and the rest of the family (unit MAP2), in the same constructor: the mixed pair's coefficients, the internal-value
        // kinds' values and their cells, which this assembly then reads, mappedVelocityFlux's values and its flux, which the
        // convection term reads (the constructor runs before any term reads phi's patch: fvOptions(U) builds an fvMatrix too).
        // All in boundary order (updateMappedFamilyU)
        updateMappedFamilyU(/*atAssembly=*/true);
        // U.oldTime() exists from here to the end of the time step (updateMapped2U wrote it where it is created)
        UOldCreationPending_ = false;
        // the rest of the mapped family on U, in the same constructor: mappedFlowRate from the flux the last corrector left,
        // outletMappedUniformInlet from it and the outlets' values (the first update of the time index), the
        // timeVaryingMappedFixedValue table at the iteration's time
        updateMappedFlowRateU();
        updateOutletMappedU();
        updateTimeVaryingMappedU();
        // advective: its updateCoeffs runs inside this assembly's fvMatrix constructor, on the flux the last corrector left and
        // this step's old-time patch values (advectiveFvPatchField.C:171-319). The assembly's fvc::grad(U) then reads the
        // stored values on its faces (they are in the mixed mask), not the new blend
        if (hasAdvective_)
        {
            updateAdvective();
        }
        if (hasPiov_)  deviceUpdatePressureInletOutletVelocity(dbU_, phiBnd_, Uk_[0], Uk_[1], Uk_[2], /*directionMixed=*/true);
        updatePermeableU();   // its updateCoeffs inside this assembly's fvMatrix constructor (fvMatrix.C:396)
        updatePressureFluxU();   // the same, for the pressure-driven velocity inlets
        updateSwirlFlowRateMassU();   // ...and a swirlFlowRateInletVelocity under a mass flux
        updateScaledProfileU();   // ...and for the flow-rate outlets, from the cells as the iteration starts
        updateFixedMeanU();   // ...and fixedMean / fixedMeanOutletInlet on U, the same
        updatePIDControlU();   // ...and pressurePIDControlInletVelocity, on the p this assembly reads
        updateMaxwellSlipU();   // ...and maxwellSlipU's valueFraction, before the symmetry update blends it
        // ...and supersonicFreestream's refValue and valueFraction, on p's patch values as the last iteration left them
        if (!supersonicU_.empty())
        {
            DeviceBuffer<scalar> pbNow;
            deviceBCValue(dbP_, dp_, pbNow);
            if (freestreamStored())
            {
                deviceStoredFreestreamValues(dbP_, pbStored_, pbNow);
            }
            heldPressureFaces(pbNow);
            updateSupersonicFreestreamU(pbNow);
        }
        if (hasSym_)   deviceUpdateSymmetry(dbU_, Uk_[0], Uk_[1], Uk_[2]);
        if (hasWedge_) deviceUpdateWedge(dbU_, Uk_[0], Uk_[1], Uk_[2]);   // axisymmetric: the rotated cell velocity
        // totalPressure p: here, from U's patch values as the start of the iteration left them, off OpenFOAM's update
        // points only (ofUpdatePoints_ false, as rhoSimpleStep under BRAE_CONTROL_RHO_UPDATE_POINTS_LEGACY=1 leaves it)
        // or under the control below. pimpleStep, step() and rhoSimpleStep move it to the pressure assembly
        // (enterOpenFoamUpdatePoints), where OpenFOAM's pEqn.H constructs fvm::laplacian(rAtU, p) and the patch's
        // updateCoeffs reads U_b and phi.
        static const bool totalPAtMomentumCtl = std::getenv("BRAE_CONTROL_TOTAL_PRESSURE_AT_MOMENTUM") != nullptr;
        if (hasTotalP_ && (!ofUpdatePoints_ || totalPAtMomentumCtl)) updateTotalPressure();
        // fixedMean p: pimpleStep, step() and rhoSimpleStep move it to the pressure assembly (ofUpdatePoints_), as
        // totalPressure above
        static const bool fixedMeanAtMomentumCtl = std::getenv("BRAE_CONTROL_FIXED_MEAN_AT_MOMENTUM") != nullptr;
        if (!fixedMean_.empty() && (!ofUpdatePoints_ || fixedMeanAtMomentumCtl))
        {
            updateFixedMean();
        }
        // a p table, on the same points
        if (!pTables_.empty() && !ofUpdatePoints_)
        {
            updatePTables();
        }
        // surfaceNormalFixedValue's ramp(t), in U's fvMatrix constructor, as the coded BCs below
        if (!normalRamps_.empty())
        {
            updateNormalRamps();
        }
        // NVRTC device-coded BCs (codedFixedValue, codedMixed): run each compiled snippet over its patch faces at this
        // updateCoeffs point, from the stored state (device_coded_bc.cu), with the iteration's time and time step (the
        // driver's setTime and setPressureFamilyClock: OpenFOAM's runTime++ precedes the assembly, so the snippet's
        // this->db().time() is the new time). codedMixed writes refValue, refGrad and valueFraction, which the device
        // mixed blend and coefficients read (device_boundary_assembly.cu, type 5). Where the path takes OpenFOAM's update
        // points, p's are set at the pressure assembly (codedPAtPressure) and k's and epsilon's or omega's in the turbulence
        // correction (codedTurbulenceAtClosure); elsewhere here, persisting into the turbulence phase of this corrector.
        for (SolverCodedBC& cbc : codedBCs_)
        {
            if (cbc.target == 0)         // U (vector): the coded patch's updateCoeffs, in U's fvMatrix constructor
            {
                codedUpdate(cbc);
            }
            else                         // scalar: p (1), k/nuTilda (2), second omega|epsilon (3)
            {
                if (cbc.target == 1 && codedPAtPressure())
                {
                    continue;
                }
                if (cbc.target != 1 && codedTurbulenceAtClosure())
                {
                    continue;
                }
                launchCodedScalar(cbc);
            }
        }
        // ...and the expression conditions (exprFixedValue, exprMixed), by the same rule
        if (!exprBCs_.empty())
        {
            const unsigned pMask = codedPAtPressure() ? 0u : (1u << 1);
            const unsigned turbMask = codedTurbulenceAtClosure() ? 0u : ((1u << 2) | (1u << 3));
            evaluateExprBCs(pMask | turbMask);
        }
