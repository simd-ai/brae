// pressureControl's limit and p.correctBoundaryConditions() after it
// In place in device_simple_foam.cu, inside DeviceSimpleSolver::rhoSimpleStep.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
        // pEqn.H:102-105, `if (pLimited || closedVolume) p.correctBoundaryConditions();`: pressureControl::limit returns true
        // whenever pMin or pMax is set, clipped or not (pressureControl.C:231-258), so p's patches evaluate again here on the
        // corrected U_b and the new flux. A totalPressure face goes back to p0 - 0.5 rho_b |U_b|^2, unrelaxed, rho_b the
        // registered rho from before `rho = thermo.rho()` below. MEASURED on validation/rhoTP (pMin 1000, p relaxation 0.3) at
        // iteration 1: the inlet 100149.3 Pa against OpenFOAM's 100094.8 (Arrhenius 6291525). CONTROL
        // BRAE_CONTROL_RHO_P_LIMIT_NO_BC_EVAL=1: not evaluated again, as before.
        static const bool pLimitNoEval = std::getenv("BRAE_CONTROL_RHO_P_LIMIT_NO_BC_EVAL") != nullptr;
        if ((rc_.limitMaxP || rc_.limitMinP) && ofUpdatePoints_ && !pLimitNoEval && hasTotalP_)
        {
            updateTotalPressure();
        }
        if ((rc_.limitMaxP || rc_.limitMinP) && ofUpdatePoints_ && !pLimitNoEval)
        {
            updateHydrostaticP();
            updatePressureFamilyState();
            // outletMachNumberPressure's on the corrected U_b, replacing p.relax()'s blend of the face (updateOutletMachP)
            updateOutletMachP(2);
        }
        // ...and a fan's or porousBafflePressure's jump: that evaluate finds the pair not updated() (the solve's evaluate
        // cleared the flag), so calcFanJump runs again on the corrected flux and rho's patch value from before `rho =
        // thermo.rho()` below (coupledFvPatchField.C:134-139, fanFvPatchField.C:182-193, porousBafflePressureFvPatchField.C:
        // 131-188), and the next momentum predictor's grad(p) and the write take that jump. MEASURED on the bc rows' fan
        // (rhoSimpleFoam, pMinFactor and pMaxFactor set): OpenFOAM's written jump at iterations 10 and 20 is the curve at the
        // written, corrected phi to 5.8e-16 (local v2412 runs). CONTROL BRAE_CONTROL_RHO_P_LIMIT_NO_FAN_EVAL=1: the jump of
        // the pressure assembly kept
        static const bool pLimitNoFanEval = std::getenv("BRAE_CONTROL_RHO_P_LIMIT_NO_FAN_EVAL") != nullptr;
        if ((rc_.limitMaxP || rc_.limitMinP) && ofUpdatePoints_ && !pLimitNoEval && !pLimitNoFanEval && !fanPairs_.empty())
        {
            computeFanJump();
            applyFanJump();
        }
        // ...and p's two sides of a swirlFanVelocity pair: the same evaluate leaves them the limited cells' with the jump just
        // applied (jumpCyclicFvPatchField.C:95-128), what the next momentum assembly's calcFanJump and EEqn's
        // thermo.correct() read; the corrector's U.correctBoundaryConditions() read them before the limiter. Equal to that
        // read unless the limiter clipped a cell beside the pair (none on the bc_rows baffle)
        if ((rc_.limitMaxP || rc_.limitMinP) && ofUpdatePoints_ && !pLimitNoEval && !swirlPairs_.empty())
        {
            evaluateSwirlPressure();
        }
        // ...and p's coded and expression conditions: that evaluate finds them not updated(), so an exprFixedValue face takes
        // its expression again over p.relax()'s blend (exprFixedValueFvPatchField.C:187-223), and a coded one's redirect
        // runs the snippet and is left updated(), the next pEqn constructor copying that state (codedUpdate). MEASURED on
        // the bc_rows rhoSimpleFoam exprFixedValue p_outlet_time arm (p relaxation 0.3, pMinFactor and pMaxFactor set):
        // without it the outlet held the blend, 100176.69 Pa at step 20 where OpenFOAM's is the expression's 100200, U
        // 4.222e-03 off (Arrhenius 6730351, again 6738231); with it 2.8e-12 (6738230). CONTROL
        // BRAE_CONTROL_RHO_P_LIMIT_NO_CODED_EVAL=1: not evaluated again, as before
        static const bool pLimitNoCodedEval = std::getenv("BRAE_CONTROL_RHO_P_LIMIT_NO_CODED_EVAL") != nullptr;
        if ((rc_.limitMaxP || rc_.limitMinP) && !pLimitNoEval && !pLimitNoCodedEval && codedPAtPressure())
        {
            codedEvaluate(1);
            if (!exprBCs_.empty())
            {
                evaluateExprBCs(1u << 1);
            }
        }
        // ...and fixedMean's and fixedMeanOutletInlet's: that evaluate finds them not updated() and runs their updateCoeffs on
        // the relaxed, limited cells (fixedMeanFvPatchField.C:98-127, fixedMeanOutletInletFvPatchField.C:107-136), which
        // replaces p.relax()'s blend of the face. MEASURED on the bc rows' outlet (p relaxation 0.3, pMinFactor 0.1) with
        // the blend kept: U 1.9e-06 from OpenFOAM at iteration 20 (Arrhenius 6740246). CONTROL
        // BRAE_CONTROL_RHO_FIXED_MEAN_RELAXED_KEPT=1: the blend kept
        static const bool fmRelaxedKept = std::getenv("BRAE_CONTROL_RHO_FIXED_MEAN_RELAXED_KEPT") != nullptr;
        if ((rc_.limitMaxP || rc_.limitMinP) && ofUpdatePoints_ && !pLimitNoEval && !fmRelaxedKept && !fixedMean_.empty())
        {
            updateFixedMean();
        }
        // ...and a freestreamPressure face: that evaluate finds it not updated() (the solve's evaluate cleared the flag), so
        // its updateCoeffs takes the valueFraction from U's patch values as U.correctBoundaryConditions() just left them
        // (freestreamPressureFvPatchScalarField.C:109-121) and the blend is of the relaxed, limited cells
        // (mixedFvPatchField.C:232-250). The face held p.relax()'s blend of the solved face with prevIter until now, and
        // kept it into the next iteration's momentum assembly, its prevIter and the write. MEASURED on the bc_rows
        // rhoSimpleFoam freestreamPressure row (p relaxation 0.3, pMinFactor 0.1, pMaxFactor 2): at iteration 1 every field
        // within ~1e-12 of OpenFOAM's but p on the freestreamPressure face, 2.6e-08, and alphat 2.830e-05 off by
        // iteration 20 (Arrhenius 6711691); with this evaluate 2.2e-12 on freestreamPressure and freestreamVelocity, 2.8e-12 on
        // freestream (6715584). CONTROL BRAE_CONTROL_RHO_FREESTREAM_P_RELAXED_KEPT=1: the relaxed blend kept, as before
        // (2.830e-05 again, 6715596).
        static const bool fsRelaxedKept = std::getenv("BRAE_CONTROL_RHO_FREESTREAM_P_RELAXED_KEPT") != nullptr;
        if ((rc_.limitMaxP || rc_.limitMinP) && ofUpdatePoints_ && !pLimitNoEval && !fsRelaxedKept && freestreamStored())
        {
            deviceUpdateMixedFreestream(
                dbU_,
                dbP_,
                phiBnd_,
                Uk_[0],
                Uk_[1],
                Uk_[2],
                compressible_ ? &rhoBnd_ : nullptr,
                /*which=*/2,
                &UbStored_[0],
                &UbStored_[1],
                &UbStored_[2]);
            DeviceBuffer<scalar> pbEval;
            deviceBCValue(dbP_, dp_, pbEval);
            deviceCopy(pbStored_, pbEval);
        }
