// inter_device_bc_u_updates.H -- U's patch updates: the assembly and each U.correctBoundaryConditions()
//
// PART OF runInterFoamDevice (inter_driver_device.cu), INCLUDED IN PLACE inside it; not a standalone header.
// The body of the U hook (H.updateUBoundary) up to the device boundary, at every DeviceUBoundaryCall: the
// momentum assembly's updateCoeffs (the fvMatrix constructor, fvMatrix.C:396; UEqn.H:3-10), the predictor solve's
// and each pressure corrector's U.correctBoundaryConditions() (UEqn.H:18-30, pEqn.H:59). In order: the flux to the
// patches, U down, the swirl fan's jump, the per-type updateCoeffs (waves, synthetic-turbulence inlets,
// outletPhaseMean, freestream, scaled profiles, advective, shear/parSlip/PID, mapped, coded), the evaluate, the time
// tables and the pressure family's clock, the start values, the flow-rate and phase-fraction inlets, and
// MRF.correctBoundaryVelocity (UEqn.H:1).
//
// These lines were cut verbatim from inter_driver_device.cu by tools/split/split_interfoam_bc.py. They compile in the
// enclosing function's scope, read and write its locals, and the names they declare stay in scope after the
// #include. A change here is a change to that function; tools/split/check_tu_identity.py compares the
// translation unit with an unsplit one.
//
// ---- inter_driver_device.cu, verbatim ----
        // the valueFraction a sampled inletOutlet patch holds before this call's flux reaches it, which pEqn.H's
        // assignment blended with (InterMappedU::noteFractions)
        mappedU.noteFractions(f.U);
        part.emplace("U hook: the flux to the patches");
        // p_rgh's and alpha's patches take the new flux at every call; U's do not at the one call
        // where OpenFOAM's are still updated() -- see DeviceUBoundaryCall
        pushFlux(call == DeviceUBoundaryCall::evaluateStillUpdated);
        // ...and on a MOVING mesh U's patches read the ABSOLUTE flux at the corrector's
        // correctBoundaryConditions (pEqn.H:61, ahead of makeRelative at :69) -- see tellUAbsoluteFlux
        // -- and where the patches are still updated(), only the classes pushFlux itself tells there
        if (call == DeviceUBoundaryCall::evaluate || call == DeviceUBoundaryCall::evaluateStillUpdated)
        {
            tellUAbsoluteFlux(call == DeviceUBoundaryCall::evaluateStillUpdated);
        }
        part.emplace("U hook: U down to the host field");
        uDown(ux, uy, uz);
        // swirlFanVelocity's updateCoeffs, at every call (formInterSwirlJump), before the evaluate below reads the jump
        if (swirlCyc && !swirlPairs.empty())
        {
            formInterSwirlJump(swirlPairs, swirlPStartPending, stepTime, f, *swirlCyc);
        }
        part.emplace("U hook: the patches' updates and evaluate");
        // where the patches that are not empty sit in the boundary's numbering; the empty faces stay on the
        // device when there are any and the boundary is in the device mesh's numbering
        const UBoundaryPlan plan = uBoundaryPlan();
        const bool emptyLeft = plan.emptyOnDevice && !uEmptyCheck && !uEmptyHostEvaluates;
        // waveVelocity's updateCoeffs, at the STEP's clock: the first call of a step is UEqn's, where
        // the model -- last updated inside the alpha sub-cycles -- updates again from the alpha they
        // left (f.alpha1 is the alpha hooks' last copy) and the U the step started on. Every later
        // call of the step is the same time index and re-assigns the same values.
        updateWaveVelocity(f.waves, f.alpha1, f.U, stepTime, stepIndex, m, g, fvp);
        // the synthetic-turbulence inlets' updateCoeffs, at the step's clock: the first call of a step is UEqn's, where
        // each draws for the new index (turbulentDigitalFilterInletFvPatchField.C:376-403,
        // turbulentDFSEMInletFvPatchVectorField.C:873-984, turbulentInletFvPatchField.C:149-189); every later call of the
        // step finds the index drawn. CONTROL BRAE_CONTROL_INTER_TURBULENT_INLET_ONCE=1: the first step's index throughout,
        // so each draws once and holds that value
        if (!turbulentInlets.empty())
        {
            static const bool inletOnce = std::getenv("BRAE_CONTROL_INTER_TURBULENT_INLET_ONCE") != nullptr;
            turbulentInlets.update(f.U, static_cast<long>(f.startTimeIndex) + (inletOnce ? 1 : static_cast<long>(stepIndex)),
                                   stepDeltaT, !f.lts && f.timeCtl.base.adjustTimeStep);
        }
        // THE ASSEMBLY IS NOT AN EVALUATE. At the momentum assembly OpenFOAM's patches update their
        // coefficients and keep their STORED values, which is what the host loop does at the same
        // point (inter_driver_cpp.cu:602-611: the wave model, then the classes whose updateCoeffs
        // ends in evaluate(), and nothing else). Evaluating here is the same value bit for bit while
        // nothing a patch reads has moved since the last corrector's evaluate -- and the phase
        // fraction HAS, on a permeable wall: MEASURED on damBreakPermeable's staged wet wall, at the
        // step where the first face goes dry (81 of 140), U 1.3e-03 and p_rgh 1.5e-01 from the host
        // loop in that one step, from 2e-13 the step before.
        // outletPhaseMeanVelocity's updateCoeffs, from the phase field's stored patch values and U's face
        // cells as they stand (outletPhaseMeanVelocityFvPatchVectorField.C:130-163), at the host loop's
        // instants: the assembly, and each pressure corrector's correctBoundaryConditions BEFORE its
        // evaluate -- but not where the patch is still updated(): the first corrector of a pass with no
        // predictor (PressureStepInput::uPatchesUpdatedAtEntry) and the predictor solve's own evaluate.
        const bool opmvNow = call == DeviceUBoundaryCall::assembly || call == DeviceUBoundaryCall::evaluate
                          || (call == DeviceUBoundaryCall::evaluateStillUpdated && opmvIgnoreLag);
        if (opmvNow && !opmvFrozen)
        {
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (!f.U.boundary[pi]->isOutletPhaseMeanVelocity()) continue;
                if (f.U.boundary[pi]->alphaFieldName() != f.alphaName)
                    throw std::runtime_error(
                        "brae interFoam: U patch `" + fvp[pi].name + "` is an outletPhaseMeanVelocity naming "
                        "`alpha " + f.U.boundary[pi]->alphaFieldName() + "`, and this case's phase field is `"
                        + f.alphaName + "`. OpenFOAM looks the named field up and stops without it.");
                f.U.boundary[pi]->updatePhaseMean(f.alpha1.boundary[pi]->value(), f.U.internal, g.Sf(), g.magSf());
            }
        }
        // a freestreamVelocity's updateCoeffs: at the assembly and wherever the patch is no longer updated(),
        // from the value the last evaluate left on it, before this call's evaluate (inter_freestream_cpp.cuh)
        if (call == DeviceUBoundaryCall::assembly || call == DeviceUBoundaryCall::evaluate)
        {
            updateFreestreamValueFraction(f.U.boundary, f.U, fvp);
        }
        // the flow-rate outlets' and the extrapolated flowRateInletVelocity's updateCoeffs, from U's face cells as they
        // stand, at the instants outletPhaseMeanVelocity's runs: not where the patch is still updated()
        // (ScaledProfileVelocityPatchField, updateScaledProfilePatches)
        if (call == DeviceUBoundaryCall::assembly || call == DeviceUBoundaryCall::evaluate)
        {
            updateScaledProfilePatches(f.U, f.rhoBnd, fvp);
        }
        // advective's and acousticWaveTransmissive's updateCoeffs (advectiveFvPatchField.C:171-319): refValue and
        // valueFraction from the step's old-time patch values and the flux pushFlux has just handed them, at the
        // momentum assembly (the fvMatrix constructor) and at each corrector's U.correctBoundaryConditions() that finds
        // the patch no longer updated() -- not at the one that still is (evaluateStillUpdated), whose evaluate blends with
        // the assembly's coefficients
        if (call == DeviceUBoundaryCall::assembly || call == DeviceUBoundaryCall::evaluate)
        {
            updateAdvectivePatches(f.U, stepDeltaT);
        }
        // fixedShearStress's, pressureInletOutletParSlipVelocity's and pressurePIDControlInletVelocity's updateCoeffs at
        // the same instants, on U's cells since uDown and the flux pushFlux has just brought down
        // (inter_velocity_updates_cpp.cuh)
        if (call == DeviceUBoundaryCall::assembly || call == DeviceUBoundaryCall::evaluate)
        {
            if (velocityShear)
            {
                updateFixedShearStress(f.U, velocityNuEff(), fvp);
            }
            updateParSlip(f.U, f.phi.boundary, g, fvp);
            if (velocityPid)
            {
                updatePidControl(f.U, m, g, fvp, pidP, static_cast<long>(f.startTimeIndex) + static_cast<long>(stepIndex),
                                 stepDeltaT);
            }
        }
        if (velocityPid && pForHooks && pForHooks->size() == static_cast<std::size_t>(m.nCells()))
        {
            pForHooks->copyTo(pidP);
        }
        // the mapped family's updateCoeffs (inter_mapped_cpp.cuh) at the same instants, in the boundary's order, on U's
        // cells since uDown and the flux pushFlux has just brought down; the internal-value pair's cells and
        // mappedVelocityFlux's flux go to the device here, before anything of the step reads them
        if (!mappedU.empty() && (call == DeviceUBoundaryCall::assembly || call == DeviceUBoundaryCall::evaluate))
        {
            mappedU.setTime(stepTime);
            // rho as the interfaceForces hook brought it down this outer corrector (device_inter_step.cu calls it before
            // the assembly's boundary update)
            mappedU.setWeightCells(&f.rho);
            const InterMappedU::Writes w = mappedU.update(
                call == DeviceUBoundaryCall::assembly,
                static_cast<long>(f.startTimeIndex) + static_cast<long>(stepIndex),
                f.U,
                f.phi.boundary);
            if (!w.cells.empty())
            {
                if (mappedUCells[0] != &ux || mappedUCells[1] != &uy || mappedUCells[2] != &uz)
                {
                    throw std::runtime_error("brae interFoam: a mapped internal-value U patch writes U's cells, and the "
                                             "U hook was handed buffers that are not the step's own.");
                }
                // each cell once, with the host's value after every write (the last face, then the last patch, wins
                // as OpenFOAM's assignments in order leave it)
                std::vector<label> cells(w.cells);
                std::sort(cells.begin(), cells.end());
                cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
                std::vector<scalar> xyz;
                for (const label c : cells)
                {
                    const vector& v = f.U.internal[static_cast<std::size_t>(c)];
                    xyz.push_back(v.x);
                    xyz.push_back(v.y);
                    xyz.push_back(v.z);
                }
                DeviceBuffer<label> dc(cells);
                DeviceBuffer<scalar> dv(xyz);
                const int nw = static_cast<int>(cells.size());
                // the cells, and at the run's first assembly the old level OpenFOAM creates after the write (see
                // mappedUOld where it is declared)
                static const bool oldBefore = std::getenv("BRAE_CONTROL_MAPPED_OLD_BEFORE_WRITE") != nullptr;
                const bool toOld = call == DeviceUBoundaryCall::assembly && !mappedFirstAssemblyDone && !mappedUOldRead
                                && !oldBefore;
                if (toOld && (!mappedUOld[0] || mappedUOld[0]->size() != mappedUCells[0]->size()))
                {
                    throw std::runtime_error("brae interFoam: a mapped internal-value U patch's first write has no old-time "
                                             "level of U's size to reach.");
                }
                for (int level = 0; level < (toOld ? 2 : 1); ++level)
                {
                    DeviceBuffer<scalar>* const* to = level == 0 ? mappedUCells : mappedUOld;
                    scatterCellVectorKernel<<<(nw + 255)/256, 256, 0, cudaStreamPerThread>>>(
                        nw,
                        dc.data(),
                        dv.data(),
                        to[0]->data(),
                        to[1]->data(),
                        to[2]->data());
                    cudaCheck(cudaGetLastError(), "scatterCellVectorKernel");
                }
                cudaCheck(cudaStreamSynchronize(cudaStreamPerThread), "mapped internal-value write");
            }
            if (call == DeviceUBoundaryCall::assembly)
            {
                mappedFirstAssemblyDone = true;
            }
            for (const auto& q : w.phi)
            {
                // dPhiB holds the non-coupled patches in order (flattenPatches)
                std::size_t off = 0;
                for (std::size_t pi = 0; pi < q.first; ++pi)
                {
                    if (!isCoupledInterfaceType(fvp[pi].type))
                    {
                        off += static_cast<std::size_t>(fvp[pi].size);
                    }
                }
                if (off + q.second.size() > dPhiB.size())
                {
                    throw std::runtime_error("brae interFoam: mappedVelocityFlux's flux runs past phi's boundary array.");
                }
                cudaCheck(cudaMemcpy(dPhiB.data() + off, q.second.data(), q.second.size()*sizeof(scalar),
                                     cudaMemcpyHostToDevice),
                          "mappedVelocityFlux's flux");
            }
        }
        // the coded U patches (inter_coded_bc_cpp.cuh): their updateCoeffs at the momentum assembly (fvMatrix.C:396),
        // their evaluate at every U.correctBoundaryConditions() -- the one where OpenFOAM's are still updated() included,
        // which the redirect's flags carry -- on U's cells as f.U.internal holds them since uDown
        if (call == DeviceUBoundaryCall::assembly)
        {
            coded.uAssembly(stepTime, stepDeltaT);
        }
        else
        {
            coded.uEvaluate(stepTime, stepDeltaT);
        }
        // pEqn.H's `U = HbyA + ...` on a patch still updated() from the assembly, where a fixedValue class that
        // overrides operator= keeps the assigned value through the evaluate (fvPatchField::assignFromCellsWhileUpdated):
        // the cells' velocity, which f.U.internal holds since uDown
        if (call == DeviceUBoundaryCall::evaluateStillUpdated)
        {
            assignPatchesFromCellsWhileUpdated(f.U, fvp);
        }
        if (call != DeviceUBoundaryCall::assembly)
        {
            if (emptyLeft)
            {
                f.U.evaluateBoundaryWhere(notEmptyPatch);
                uEmptyStale = true;
                static bool said = false;
                if (!said)
                {
                    said = true;
                    std::printf("  U boundary:%s the host does not evaluate an empty patch the GPU mirrors; "
                                "BRAE_CONTROL_U_EMPTY_HOST_EVALUATES=1 evaluates it at every call\n",
                                uEmptyPoison ? " [its host values POISONED with NaN]" : "");
                }
                if (uEmptyPoison)
                {
                    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                    {
                        if (!emptyPatch(pi)) continue;
                        f.U.boundary[pi]->setValue(std::vector<vector>(
                            static_cast<std::size_t>(fvp[pi].size),
                            vector{std::numeric_limits<scalar>::quiet_NaN(),
                                   std::numeric_limits<scalar>::quiet_NaN(),
                                   std::numeric_limits<scalar>::quiet_NaN()}));
                    }
                }
            }
            else
            {
                f.U.evaluateBoundary();
                uEmptyStale = false;
            }
            // fluxCorrectedVelocity's evaluate past its zeroGradient one, at every U.correctBoundaryConditions()
            evaluateFluxCorrected(f.U, f.phi.boundary, g, fvp);
        }
        updateVelocityPatches(f.U, fvp);
        // U.boundaryFieldRef().updateCoeffs() for a flowRateInletVelocity, which the fvMatrix constructor
        // runs at every momentum assembly (fvMatrix.C:396): the rate at THIS time and, for a
        // massFlowRate, the field named `rho` on the patch, which in interFoam is the mixture's
        // (flowRateInletVelocity...C:201-237). The host driver does exactly this
        // (inter_driver_cpp.cu:715-720) and f.rhoBnd is the same blended boundary rho the device step
        // wrote; without it the inlet keeps the file's `value`, which on RAS/angledDuct is (0 0 0).
        // a uniformFixedValue over a time table the same way (inter_uniform_fixed_value_cpp.cuh), as the host
        // driver does at the same point
        updateUniformFixedValueTables(f.U, stepTime);
        // ...and a timeVaryingMappedFixedValue, its first mapped value or its boundaryData table at this time
        updateTimeVaryingMappedU(f.U, stepTime);
        // ...and the time uniformTotalPressure's p0 and rotatingTotalPressure's omega read at this step's pressure
        // assemblies (uniformTotalPressureFvPatchScalarField.C:151, rotatingTotalPressureFvPatchScalarField.C:108), and
        // the deltaT syringePressure and plenumPressure integrate their state over
        setPressureFamilyClock(f.p_rgh.boundary, stepTime, stepDeltaT);
        // ...and fanPressure's, which reads rpm and dm at it when nonDimensional
        interFoam::setFanPressureTime(f.p_rgh.boundary, stepTime);
        // ...and a condition still holding the file's `value` (buildInterFields' startFromValue) forms its own at the
        // first call, the assembly, as the host loop does there; every later call finds none pending. Not one held to the
        // first evaluate (startHeldToEvaluate: its updateCoeffs moves only its coefficients; this call's evaluate, or the
        // first corrector's, replaces its value)
        f.U.evaluateBoundaryWhere([&](std::size_t pi)
        {
            return f.U.boundary[pi]->startPending() && !f.U.boundary[pi]->startHeldToEvaluate();
        });
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (f.U.boundary[pi]->isFlowRateInlet())
            {
                f.U.boundary[pi]->updateFromDensity(f.rhoBnd[pi], stepTime);
            }
            // ...and a variableHeightFlowRateInletVelocity rebuilds itself there too, from the STORED
            // values of the phase field it names on this patch
            // (variableHeightFlowRateInletVelocityFvPatchVectorField.C:103-139), which is what the host
            // driver does at the same point (inter_driver_cpp.cu:722-735). f.alpha1's patch values are
            // the alpha hooks' last, which is the step's own alpha.
            if (f.U.boundary[pi]->isVariableHeightFlowRateInlet())
            {
                if (f.U.boundary[pi]->alphaFieldName() != f.alphaName)
                {
                    throw std::runtime_error(
                        "brae interFoam: U patch `" + fvp[pi].name + "` is a "
                        "variableHeightFlowRateInletVelocity naming `alpha "
                        + f.U.boundary[pi]->alphaFieldName() + "`, and this case's phase field is `"
                        + f.alphaName + "`. OpenFOAM looks the named field up and stops without it.");
                }
                f.U.boundary[pi]->updateFromAlphaPatch(f.alpha1.boundary[pi]->value(), stepTime);
            }
            // ...and an interstitialInletVelocity, inletVelocity over the phase field it names, its stored values on
            // this patch (interstitialInletVelocityFvPatchVectorField.C:131-142), as the host driver does there
            if (f.U.boundary[pi]->isInterstitialInletVelocity())
            {
                if (f.U.boundary[pi]->alphaFieldName() != f.alphaName)
                {
                    throw std::runtime_error(
                        "brae interFoam: U patch `" + fvp[pi].name + "` is an interstitialInletVelocity naming `alpha "
                        + f.U.boundary[pi]->alphaFieldName() + "`, and this case's phase field is `" + f.alphaName
                        + "`. OpenFOAM looks the named field up and stops without it.");
                }
                f.U.boundary[pi]->updateFromAlphaPatch(f.alpha1.boundary[pi]->value(), stepTime);
            }
        }
        // MRF.correctBoundaryVelocity(U), UEqn.H:1, where the host driver has it
        // (inter_driver_cpp.cu:741-745): it overwrites U's values on the INCLUDED patches with the frame
        // velocity Omega x (Cf - origin) (MRFZone.C:499-526), so it has to run on the HOST field the
        // snapshot below is taken from -- once dbU exists the values are already copied. This is the
        // same precondition rhoSimpleFoam's device arm states (rhoUEqn.cuh:72-75).
        if (!f.mrfZones.empty())
        {
            MRF::correctBoundaryVelocity(f.U, f.mrfZones, fvp);
        }
