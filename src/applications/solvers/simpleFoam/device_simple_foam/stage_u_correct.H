// pEqn.H's U.correctBoundaryConditions(): every U patch's evaluate after the correction
// In place in device_simple_foam.cu, inside DeviceSimpleSolver::correctPressureVelocity.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
        // pEqn.H's U.correctBoundaryConditions(): swirlFanVelocity's updateCoeffs runs at every evaluate (it never sets
        // updated(), swirlFanVelocityFvPatchField.C:242-250) on p's pair as the solve's evaluate left it
        evaluateSwirlPressure();
        updateSwirlJump(time_, true);
        // the assignment's boundary value on a patch a mapped U patch samples, before the evaluate below (unit MAP2)
        captureMapped2Assigned(rAtU, gn, pbv2);
        // pEqn.H's U.correctBoundaryConditions() evaluates a held face (the first, with no momentum predictor)
        releaseHeldStart(0);
        if (hasWedge_) deviceUpdateWedge(dbU_, Uk_[0], Uk_[1], Uk_[2]);   // pEqn.H's U.correctBoundaryConditions()
        // maxwellSlipU: the solve's evaluate cleared updated(), so this evaluate runs its updateCoeffs first, on T_b as this
        // iteration's thermo.correct() left it (maxwellSlipUFvPatchVectorField.C:148-192); the value it leaves is what the
        // next assembly's fvc::grad(U) reads (UbMaxwell_). setMaxwellSlip refuses the pass with no momentum predictor,
        // where the patch would still be updated() here
        updateMaxwellSlipU();
        // supersonicFreestream by the same rule, on the corrected cells and p's patch values after p.relax() (pbv2)
        updateSupersonicFreestreamU(pbv2);
        if (hasSym_)   deviceUpdateSymmetry(dbU_, Uk_[0], Uk_[1], Uk_[2]); // ...for the symmetry patches too (item 13)
        if (!maxwell_.empty())
        {
            for (int k = 0; k < 3; ++k)
            {
                deviceBCValue(dbU_.comp[k], Uk_[k], UbMaxwell_[k]);
            }
        }
        // advective, before the stored values below take the blend: that same evaluate finds the patch not updated() whenever
        // U was evaluated since the assembly -- by the momentum solve, or by the corrector before -- and runs updateCoeffs on
        // the flux this corrector made before it blends (mixedFvPatchField.C:234-237). The first corrector of a pass with no
        // momentum predictor keeps the assembly's coefficients, as inletOutlet's switch below does.
        // CONTROL BRAE_CONTROL_ADVECTIVE_ASSEMBLY_ONLY=1: the assembly's coefficients for the whole pass
        static const bool advAssemblyOnly = std::getenv("BRAE_CONTROL_ADVECTIVE_ASSEMBLY_ONLY") != nullptr;
        // mapped, at the same evaluate and by the same rule: it samples the corrected U unless the patch is still updated()
        // from the assembly (mappedFixedValueFvPatchField.C:114-135). CONTROL BRAE_CONTROL_MAPPED_ASSEMBLY_ONLY=1: the
        // assembly's sample for the whole pass
        static const bool mappedAssemblyOnly = std::getenv("BRAE_CONTROL_MAPPED_ASSEMBLY_ONLY") != nullptr;
        // ...and the rest of the family (unit MAP2), by the same rule, all in boundary order (updateMappedFamilyU)
        if ((!mapped_.empty() || !mapped2U_.empty()) && !mappedAssemblyOnly
            && (ctl_.innerCorrector > 0 || ctl_.momentumPredictor))
        {
            updateMappedFamilyU(/*atAssembly=*/false);
        }
        // ...and mappedFlowRate, from the corrected flux (mappedFlowRateFvPatchVectorField.C:107-182). outletMappedUniformInlet
        // keeps its value through the time index (.C:298) and the timeVaryingMappedFixedValue table its time: neither moves
        if (!mappedFlowRateU_.empty() && !mappedAssemblyOnly && (ctl_.innerCorrector > 0 || ctl_.momentumPredictor))
        {
            updateMappedFlowRateU();
        }
        if (hasAdvective_ && !advAssemblyOnly && (ctl_.innerCorrector > 0 || ctl_.momentumPredictor))
        {
            updateAdvective();
        }
        // ...and permeableAlphaPressureInletOutletVelocity: the solve's evaluate cleared updated(), so this
        // U.correctBoundaryConditions() re-runs its updateCoeffs (mixedFvPatchField.C:234-237) on the flux just corrected,
        // and the value it stores is blended with those coefficients. So it runs before U's stored patch values are taken
        // below: taken first, they kept the momentum assembly's valueFraction, and the next assembly's fvc::grad(U) (the
        // stress term's, mixedMask faces from UbStored_) read the cell value where OpenFOAM's reads phi/magSf*n. MEASURED
        // on the bc_rows simpleFoam permeable fixture at iteration 2: d(Ux)/dx in an inlet cell 320.6 against OpenFOAM's
        // -8032.5, the momentum source off in the 16 inlet cells and their neighbours alone (Arrhenius 6710411); with the
        // update here the three permeable rows are green (Arrhenius 6710996). CONTROL
        // BRAE_CONTROL_PERMEABLE_U_AFTER_STORED=1: the update after the stored values are taken, as before.
        static const bool permAfterStored = std::getenv("BRAE_CONTROL_PERMEABLE_U_AFTER_STORED") != nullptr;
        if (!permAfterStored)
        {
            updatePermeableU();
        }
        // ...and the pressure-driven velocity inlets, by the same rule: the solve's evaluate cleared updated(), so this
        // U.correctBoundaryConditions() runs their updateCoeffs on the corrected flux (fvPatchField::evaluate,
        // mixedFvPatchField.C:234-237), and the value it leaves is what the next assembly's grad(U) and the write read.
        // The first corrector of a pass with no momentum predictor is the exception, as for advective above: nothing has
        // evaluated U since the assembly, so the patch is still updated() and keeps the assembly's coefficients.
        // CONTROL BRAE_CONTROL_PRESSURE_FLUX_U_ASSEMBLY_ONLY=1: the momentum assembly's coefficients for the whole pass.
        static const bool pfAssemblyOnly = std::getenv("BRAE_CONTROL_PRESSURE_FLUX_U_ASSEMBLY_ONLY") != nullptr;
        if (!pfAssemblyOnly && (ctl_.innerCorrector > 0 || ctl_.momentumPredictor))
        {
            updatePressureFluxU();
        }
        // ...but where the patch is still updated() a fixedValue kind keeps what the corrector's `U = HbyA -
        // rAtU*fvc::grad(p)` assigns it through its own operator=, n*(n & U_b) or its kin
        // (pressureInletVelocityFvPatchVectorField.C:152-158, pressureInletUniformVelocity...C:109-115,
        // pressureDirectedInletVelocity...C:188-194), U_b that assignment's patch value. This driver does not form it
        // (interFoam's loops do, from their own assignment: assignFromCellsWhileUpdated), so it refuses by name rather
        // than keep the assembly's value.
        else if (pfHasFixedKind_ && !pfAssemblyOnly)
        {
            throw std::runtime_error("brae: a pressureInletVelocity, pressureInletUniformVelocity or "
                                     "pressureDirectedInletVelocity U patch under `momentumPredictor no`: at the first "
                                     "corrector OpenFOAM keeps the value U's assignment gives it through the condition's "
                                     "operator=, which this driver does not form. Refusing rather than keeping the "
                                     "momentum assembly's value.");
        }
        // ...and a coded U patch's evaluate, at every corrector's U.correctBoundaryConditions() (codedUpdate)
        codedEvaluate(0);
        // ...and a swirlFlowRateInletVelocity under a mass flux, by the same rule: its updateCoeffs reads rho's patch values
        // as they stand (swirlFlowRateInletVelocityFvPatchVectorField.C:181-184)
        if (ctl_.innerCorrector > 0 || ctl_.momentumPredictor)
        {
            updateSwirlFlowRateMassU();
        }
        // ...and the flow-rate outlets, by the same rule, from the corrected cells (their updateCoeffs reads
        // patchInternalField, flowRateOutletVelocityFvPatchVectorField.C:154). CONTROL
        // BRAE_CONTROL_SCALED_PROFILE_U_ASSEMBLY_ONLY=1: the momentum assembly's profile for the whole pass.
        static const bool spAssemblyOnly = std::getenv("BRAE_CONTROL_SCALED_PROFILE_U_ASSEMBLY_ONLY") != nullptr;
        if (!spAssemblyOnly && (ctl_.innerCorrector > 0 || ctl_.momentumPredictor))
        {
            updateScaledProfileU();
        }
        // ...and fixedMean / fixedMeanOutletInlet on U, by the same rule: their updateCoeffs reads patchInternalField
        // (fixedMeanFvPatchField.C:108, fixedMeanOutletInletFvPatchField.C:117), so U.correctBoundaryConditions() after
        // U = HbyA - rAU*grad(p) takes the corrected cells. MEASURED on the bc rows' inlet with the assembly's values kept:
        // U 4.8e-04 (simpleFoam) and p 1.9e-03 (pimpleFoam) from OpenFOAM at step 20 (Arrhenius 6740253). CONTROL
        // BRAE_CONTROL_FIXED_MEAN_U_ASSEMBLY_ONLY=1: the momentum assembly's values for the whole pass
        static const bool fmUAssemblyOnly = std::getenv("BRAE_CONTROL_FIXED_MEAN_U_ASSEMBLY_ONLY") != nullptr;
        if (!fmUAssemblyOnly && (ctl_.innerCorrector > 0 || ctl_.momentumPredictor))
        {
            updateFixedMeanU();
        }
        // ...and fixedShearStress by the same rule, from the corrected cells and nuEff on the patch
        // (fixedShearStressFvPatchVectorField.C:99-126); where the patch is still updated() it keeps the assembly's value,
        // fixedValue's operator= being disabled (fixedValueFvPatchField.H). CONTROL
        // BRAE_CONTROL_FIXED_SHEAR_STRESS_ASSEMBLY_ONLY=1: the assembly's value for the whole pass
        static const bool fssAssemblyOnly = std::getenv("BRAE_CONTROL_FIXED_SHEAR_STRESS_ASSEMBLY_ONLY") != nullptr;
        if (!fssAssemblyOnly && (ctl_.innerCorrector > 0 || ctl_.momentumPredictor))
        {
            updateFixedShearStressU();
        }
        // ...and pressurePIDControlInletVelocity by the same rule, on the corrected p (.C:211-348). CONTROL
        // BRAE_CONTROL_PID_CONTROL_ASSEMBLY_ONLY=1: the assembly's value for the whole pass
        static const bool pidAssemblyOnly = std::getenv("BRAE_CONTROL_PID_CONTROL_ASSEMBLY_ONLY") != nullptr;
        if (!pidAssemblyOnly && (ctl_.innerCorrector > 0 || ctl_.momentumPredictor))
        {
            updatePIDControlU();
        }
        // ...and fluxCorrectedVelocity's evaluate at every corrector: it re-forms the value from the cells and the corrected
        // flux whether or not the patch is updated() (.C:96-121)
        updateFluxCorrectedU();
        // ...and the freestream faces: that evaluate finds them not updated() (the momentum solve's evaluate
        // cleared the flag), so it runs updateCoeffs first -- the valueFraction from the stored Up the momentum
        // solve left -- and then blends the corrected cells. The closures read U's boundary after this.
        if (freestreamStored())
        {
            deviceUpdateMixedFreestream(dbU_, dbP_, phiBnd_, Uk_[0], Uk_[1], Uk_[2],
                                        compressible_ ? &rhoBnd_ : nullptr, /*which=*/1,
                                        &UbStored_[0], &UbStored_[1], &UbStored_[2]);
            for (int k = 0; k < 3; ++k) deviceBCValue(dbU_.comp[k], Uk_[k], UbStored_[k]);
        }
        // ...AND THE FLUX-CONDITIONAL CLASSES, which that same correctBoundaryConditions moves.
        // inletOutlet's valueFraction is neg(phi) and pressureInletOutletVelocity's typing is the flux
        // sign, both set inside updateCoeffs -- which evaluate() runs whenever the patch is not still
        // updated() (mixedFvPatchField.C:234-237). This loop applied them ONCE per outer iteration, at
        // the momentum assembly, so correctors 2..N ran on the switch the assembly left while
        // OpenFOAM's had moved to the flux each corrector produced. THE FIRST corrector of a pass with
        // no momentum predictor is the exception, and is OpenFOAM's own: nothing has evaluated U since
        // the assembly, so its patches are still updated() and keep the assembly's coefficients -- the
        // rule interFoam's loop carries as DeviceUBoundaryCall::evaluateStillUpdated. With a momentum
        // predictor its solve ends in an evaluate, which clears the flag, so every corrector switches.
        // BRAE_IO_NO_CORRECTOR_REFRESH=1 restores the behaviour before this correction -- the switch
        // left at the momentum assembly's flux for the whole pass. An instrument, not a mode, and it
        // is the CONTROL a gate for this needs: THERE IS NO SUCH GATE YET, and here is why, measured
        // on RAS/TJunction (two inletOutlet outlets, nCorrectors 2) with the flips COUNTED. Of the 50
        // io faces, exactly 25 ever change type, once, at corrector 0 of the FIRST step -- and they
        // change from the zeroGradient the assembly's phi = 0 implies to fixedValue at the inletValue,
        // with the case starting from rest, so U_cell is itself ~0 = inletValue and the two states
        // COINCIDE. Every later step: 0 of 50. Three stagings were built to force more (a p0 table
        // crossing the outlet's own pressure, and a large reversal at ten times the step) and each
        // read the same digits with the refresh and without it.
        // WHAT A DISCRIMINATING CASE NEEDS, from that: the flip must happen WITHIN a step, between
        // correctors -- a flip between steps is caught by the assembly call above and this one never
        // sees it -- AND the patch's velocity must be far from the inletValue when it happens, which
        // means a developed flow reversing at an outlet face that still carries a large tangential
        // velocity. Until such a case exists this correction is faithful-but-unwitnessed, and saying
        // so is the point of this comment.
        static const bool ioRefreshOff = (std::getenv("BRAE_IO_NO_CORRECTOR_REFRESH") != nullptr);
        if (!ioRefreshOff && (ctl_.innerCorrector > 0 || ctl_.momentumPredictor))
        {
            deviceUpdateInletOutlet(dbU_, phiBnd_);
            // ...and U's stored patch values are that evaluate's, taken after the switch: the next corrector's
            // freestreamPressure reads them as Up (freestreamPressureFvPatchScalarField.C:115-119), and on a face this
            // corrector turned to inflow OpenFOAM's is the inletValue where the stored values above, taken before the
            // switch, held the cell's. MEASURED on the bc_rows pimpleFoam/freestream row (U freestream, p freestreamPressure
            // on the top): 5 of the 40 top faces inflow after step 1's first corrector in OpenFOAM, step 1's second p
            // solve starting from residual 0.06620 in brae against OpenFOAM's 0.06608, k 2.738e-03 off by step 20
            // (Arrhenius 6711137), 1.8e-11 with the values after the switch (6715727). CONTROL
            // BRAE_CONTROL_FREESTREAM_UP_BEFORE_SWITCH=1: the values from before the switch, as before (2.738e-03 again,
            // 6715728)
            static const bool upBeforeSwitch = std::getenv("BRAE_CONTROL_FREESTREAM_UP_BEFORE_SWITCH") != nullptr;
            if (freestreamStored() && !upBeforeSwitch)
            {
                for (int k = 0; k < 3; ++k)
                {
                    deviceBCValue(dbU_.comp[k], Uk_[k], UbStored_[k]);
                }
            }
        }
        // pEqn.H's U.correctBoundaryConditions() is an evaluate whatever the switch did: the inletOutlet faces' stored
        // value is now the blend of the corrected cells, what the next momentum assembly's grad(U) reads
        if (ioStoredU())
        {
            for (int k = 0; k < 3; ++k)
            {
                deviceBCValue(dbU_.comp[k], Uk_[k], UbIo_[k]);
            }
        }
        // pressureInletOutletVelocity moves here too, on pimpleStep and step(). Its updateCoeffs ends in its own
        // evaluate (pressureInletOutletVelocityFvPatchVectorField.C:180-183), which clears updated(), so
        // every U.correctBoundaryConditions() re-runs it, the first corrector's included: valueFraction
        // neg(phi)(I - nn) from the flux this corrector just made, then the blend of the corrected cells.
        // Left at the momentum assembly's switch, the patch stayed zeroGradient through all of step 1 on
        // RAS/TJunction, where phi starts at zero: brae's tangential inlet velocity was -1.69e-6 at the
        // edge faces where OpenFOAM's is 0, and the next corrector's total pressure read it. Same
        // directionMixed form as the assembly's call; rhoSimpleStep takes it too. step() kept the assembly's switch
        // while the form re-applied here was the LEGACY one (every inflow component fixed at n(n.U_cell)), which on
        // TJunction moved U from 7.078e-03 to 7.690e-02 against OpenFOAM, ten steps of 0.002; with the directionMixed
        // form it takes this point (windAroundBuildings, step()). CONTROL BRAE_CONTROL_PIOV_ASSEMBLY_ONLY=1: the
        // assembly's switch for the whole step, as before.
        static const bool piovAssemblyOnly = (std::getenv("BRAE_CONTROL_PIOV_ASSEMBLY_ONLY") != nullptr);
        if (hasPiov_ && ofUpdatePoints_ && !piovAssemblyOnly)
        {
            deviceUpdatePressureInletOutletVelocity(dbU_, phiBnd_, Uk_[0], Uk_[1], Uk_[2], /*directionMixed=*/true);
        }
        if (permAfterStored)
        {
            updatePermeableU();
        }
        // ...and flowRateInletVelocity, on rhoSimpleStep: the same U.correctBoundaryConditions() re-runs its updateCoeffs
        // (flowRateInletVelocityFvPatchVectorField.C:201-238, the updated flag cleared by the solve's evaluate) against rho's
        // patch values as they stand there, which on the SIMPLEC path are pcEqn.H's first line's, not the previous tail's the
        // momentum assembly read. That value is what OpenFOAM writes, and what the turbulence correction's inlets read
        // (turbulentIntensityKineticEnergyInlet's 1.5 (I |U_b|)^2). MEASURED on squareBend (S1 of
        // tests/rho_update_points_vs_openfoam.sh), every solve pinned: with heRhoThermo's registered rho_b from the p before the
        // solve, the assembly's inlet U was written, 7.2e-02 off OpenFOAM at iteration 2 (Arrhenius 6296225). A pEqn.H case
        // reads the same rho_b at both points, and an incompressible step the same rate. CONTROL
        // BRAE_CONTROL_FLOWRATE_ASSEMBLY_ONLY=1: the momentum assembly's value, as before.
        static const bool flowRateAssemblyOnly = std::getenv("BRAE_CONTROL_FLOWRATE_ASSEMBLY_ONLY") != nullptr;
        if (compressible_ && ofUpdatePoints_ && !flowRateAssemblyOnly)
        {
            updateFlowRateInlets();
        }
