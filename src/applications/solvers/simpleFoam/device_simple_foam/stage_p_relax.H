// p.relax() and its boundary: the relaxed patch values, p's evaluate after it
// In place in device_simple_foam.cu, inside DeviceSimpleSolver::correctPressureVelocity.
// It declares heldRelax and pbv2, which the function reads after it.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
        // The last pass's solve ended in p.correctBoundaryConditions(), so p's freestream faces hold the blend
        // of the SOLVED cells under this pressure assembly's valueFraction; p.relax() then relaxes that boundary
        // value with the field. A blend of the relaxed cells is another number wherever the valueFraction
        // moved since prevIter was stored.
        if (freestreamStored())
        {
            DeviceBuffer<scalar> pbSolved;
            deviceBCValue(dbP_, dp_, pbSolved);
            deviceCopy(pbStored_, pbSolved);
            deviceScale(pbStored_, ctl_.pRelax());
            deviceAxpy(1.0 - ctl_.pRelax(), pbPrev_, pbStored_);
        }
        // ...and a totalPressure face, a fixedValue whose value the pressure assembly's updateCoeffs set: p.relax() blends it
        // with prevIter too, and that blend is what U = HbyA - rAtU*grad(p) reads below, what the next momentum assembly's
        // grad(p) and SIMPLEC terms read, and what OpenFOAM writes, until the next pressure assembly sets it again. On the
        // points that set it there (ofUpdatePoints_). MEASURED on incompressible/simpleFoam/windAroundBuildings from
        // OpenFOAM's iteration 20 under the tutorial's p relaxation 0.3, one iteration, every solve pinned: an outlet face
        // turning from inflow (-0.2309) to outflow wrote 0 where OpenFOAM writes 0.7 x -0.2309 = -0.1616 (the entry 1.0
        // off), and U on the outlet 2.6e-03 from OpenFOAM's (Arrhenius 5870755). CONTROL
        // BRAE_CONTROL_TOTAL_PRESSURE_UNRELAXED=1: the value the assembly set, unrelaxed, as before.
        static const bool tpUnrelaxed = std::getenv("BRAE_CONTROL_TOTAL_PRESSURE_UNRELAXED") != nullptr;
        if (hasTotalP_ && ofUpdatePoints_ && !tpUnrelaxed && ctl_.pRelax() < 1)
        {
            deviceRelaxTotalPressure(dbP_, tpPrev_, ctl_.pRelax());
        }
        // ...and a fixedMean face the same way: p.relax() blends the value this pressure assembly set with prevIter.
        // Under BRAE_CONTROL_FIXED_MEAN_AT_MOMENTUM the value is the momentum assembly's, unrelaxed, as before. CONTROL
        // BRAE_CONTROL_FIXED_MEAN_UNRELAXED=1: the pressure assembly's value, unrelaxed
        static const bool fixedMeanUnrelaxed = std::getenv("BRAE_CONTROL_FIXED_MEAN_UNRELAXED") != nullptr;
        if (fixedMeanAtPressure && !fixedMeanUnrelaxed && ctl_.pRelax() < 1 && fmPrev_.size() == dbP_.refValue.size())
        {
            const scalar alpha = ctl_.pRelax();
            const std::vector<scalar> prev = fmPrev_.host();
            std::vector<scalar> rv = dbP_.refValue.host();
            for (const auto& e : fixedMean_)
            {
                if (e.start < 0 || e.start + e.count > (label)rv.size())
                {
                    continue;
                }
                for (label i = e.start; i < e.start + e.count; ++i)
                {
                    // GeometricField::relax: prevIter + alpha*(value - prevIter), the same order of operations
                    rv[i] = prev[i] + alpha*(rv[i] - prev[i]);
                }
            }
            dbP_.refValue.copyFrom(rv);
        }
        // ...and a uniformDensityHydrostaticPressure, syringePressure or plenumPressure face: p.relax() blends the value the
        // assembly set with prevIter, which for the first is the file's value at the first iteration (its dictionary
        // constructor reads it, .C:66-69). MEASURED on the bc row rhoSimpleFoam/uniformDensityHydrostaticPressure (p
        // relaxation 0.3) with the formula unrelaxed: alphat 1.17e-06 from OpenFOAM on the outlet (Arrhenius 6724584).
        // CONTROL BRAE_CONTROL_HYDROSTATIC_P_UNRELAXED=1: unrelaxed
        static const bool uhUnrelaxed = std::getenv("BRAE_CONTROL_HYDROSTATIC_P_UNRELAXED") != nullptr;
        if (!relaxFacesP_.empty() && !uhUnrelaxed && ctl_.pRelax() < 1 && uhPrev_.size() == dbP_.refValue.size())
        {
            const scalar alpha = ctl_.pRelax();
            const std::vector<scalar> prev = uhPrev_.host();
            std::vector<scalar> rv = dbP_.refValue.host();
            for (const label f : relaxFacesP_)
            {
                // GeometricField::relax: prevIter + alpha*(value - prevIter)
                rv[f] = prev[f] + alpha*(rv[f] - prev[f]);
            }
            dbP_.refValue.copyFrom(rv);
        }
        // ...and a p table's faces the same way (GeometricField::relax, GeometricField.C:1099-1114, boundary included).
        // CONTROL BRAE_CONTROL_P_TABLE_UNRELAXED=1: the pressure assembly's value, unrelaxed
        static const bool pTablesUnrelaxed = std::getenv("BRAE_CONTROL_P_TABLE_UNRELAXED") != nullptr;
        if (pTablesAtPressure && !pTablesUnrelaxed && ctl_.pRelax() < 1 && ptPrev_.size() == dbP_.refValue.size())
        {
            const scalar alpha = ctl_.pRelax();
            const std::vector<scalar> prev = ptPrev_.host();
            std::vector<scalar> rv = dbP_.refValue.host();
            for (const PTable& e : pTables_)
            {
                for (label i = e.start; i < e.start + e.count; ++i)
                {
                    const std::size_t j = static_cast<std::size_t>(i);
                    rv[j] = prev[j] + alpha*(rv[j] - prev[j]);
                }
            }
            dbP_.refValue.copyFrom(rv);
        }
        // ...and a fixedFluxPressure face too: p.relax() assigns it prevIter + alpha*(solved - prevIter) (operator==), and
        // U = HbyA - rAU*grad(p) reads that blend; only then does `if (pLimited) p.correctBoundaryConditions()` set it back
        // to p_c + gradient/deltaCoeffs (rhoSimpleFoam pEqn.H:83-103, pcEqn.H:97-115; pressureControl.C:231-258 returns
        // true whenever pMin or pMax is set). brae read p_c + gradient/deltaCoeffs at the correction, which differs by
        // (1 - alpha)(g_new - g_prevIter)/deltaCoeffs. MEASURED on the bc_rows rho fixture's fixedFluxPressure row (p
        // relaxation 0.3), every iteration written: iteration 1 within 2.8e-12 of OpenFOAM in every field (the gradient
        // starts and stays ~0), iteration 2 p and phi within 2.5e-11 but U 1.9e-04 off, 6.6e-02 in k by iteration 20
        // (Arrhenius 6703550, 6703247). Under no pressure limit OpenFOAM keeps the blend until the next solve, which this
        // does not carry, so it is taken only where the limit re-evaluates. CONTROL BRAE_CONTROL_FIXED_FLUX_PRESSURE_UNRELAXED=1:
        // p_c + gradient/deltaCoeffs at the correction, as before.
        static const bool ffpUnrelaxed = std::getenv("BRAE_CONTROL_FIXED_FLUX_PRESSURE_UNRELAXED") != nullptr;
        const bool ffpRelax = compressible_
                           && (rc_.limitMaxP || rc_.limitMinP)
                           && ofUpdatePoints_
                           && !ffpUnrelaxed
                           && ctl_.pRelax() < 1
                           && dbP_.nSnGradFaces > 0
                           && ffpPrev_.size() == static_cast<std::size_t>(dbP_.n);
        // ...and, in an incompressible run, the held faces (setHeldPressureFaces): the fixedFluxPressure family's and p's
        // inletOutlet and outletInlet faces keep the blend until the next p solve, which the corrector's grad(p), the next
        // momentum predictor's, prevIter and the write read (pEqn.H:44-47). CONTROL BRAE_CONTROL_P_HELD_FACES_UNRELAXED=1:
        // their evaluate from the relaxed cells, as before
        static const bool heldUnrelaxed = std::getenv("BRAE_CONTROL_P_HELD_FACES_UNRELAXED") != nullptr;
        const bool heldRelax = !compressible_
                            && !heldUnrelaxed
                            && ctl_.pRelax() < 1
                            && pHeldMask_.size() == static_cast<std::size_t>(dbP_.n)
                            && pHeldPrev_.size() == static_cast<std::size_t>(dbP_.n);
        if (heldRelax)
        {
            // GeometricField::relax's order of operations: prevIter + alpha*(this - prevIter), on the solve's evaluate
            deviceBCValue(dbP_, dp_, pHeld_);
            deviceAxpy(-1.0, pHeldPrev_, pHeld_);
            deviceScale(pHeld_, ctl_.pRelax());
            deviceAxpy(1.0, pHeldPrev_, pHeld_);
        }
        DeviceBuffer<scalar> ffpBlend;
        if (ffpRelax)
        {
            // GeometricField::relax's order of operations: prevIter + alpha*(this - prevIter)
            deviceBCValue(dbP_, dp_, ffpBlend);
            deviceAxpy(-1.0, ffpPrev_, ffpBlend);
            deviceScale(ffpBlend, ctl_.pRelax());
            deviceAxpy(1.0, ffpPrev_, ffpBlend);
        }
        deviceScale(dp_, ctl_.pRelax());
        deviceAxpy(1.0 - ctl_.pRelax(), pPrev, dp_);
        if (stageDumpActive() && stageDumpFirstOnly("pRelaxed")) stageDump("stage_pRelaxed", dp_);
        if (pTraceActive()) pTraceDump("P4_pRelaxed", pTraceIt_, dp_);   // after p.relax()
        DeviceBuffer<scalar> pbv2;
        deviceBCValue(dbP_, dp_, pbv2);
        if (freestreamStored()) deviceStoredFreestreamValues(dbP_, pbStored_, pbv2);
        if (ffpRelax)
        {
            takeMaskedK<<<nBlocks(dbP_.n), TPB>>>(
                dbP_.n,
                dbP_.snGradMask.data(),
                ffpBlend.data(),
                pbv2.data());
            cudaCheck(cudaGetLastError(), "fixedFluxPressure relaxed boundary");
        }
