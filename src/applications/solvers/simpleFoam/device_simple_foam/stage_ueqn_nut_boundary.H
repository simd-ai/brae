// UEqn's nuEff on the patches (held from correctNut, or evaluated), and fixedShearStress
// In place in device_simple_foam.cu, inside DeviceSimpleSolver::solveMomentumPredictor.
// It declares nuEffBnd, which the function reads after it.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
        // nuEff at boundary FACES, and the boundary nut with it (nutBndAll_, dnutBndWall_): boundaryNuEff, or the values the
        // last turbulence correction made of these same fields (refreshNutBoundary), once
        DeviceBuffer<scalar> nuEffBnd;
        // pimpleStep holds them until the next correctNut, as OpenFOAM holds nut's patch values: its momentum assembly reads
        // them (divDevSigma's nuEff) at every outer corrector, and only correctNut evaluates them again. Evaluated once more at
        // the second outer corrector, a wall function that depends on U (nutUSpaldingWallFunction) moved with the corrected U
        // and restarted its next Newton from there: the 3-D step under SpalartAllmaras with nOuterCorrectors 2 had nut on the
        // walls 2.2e-04 from OpenFOAM at step 1 (see tests/pimple_des_step_vs_openfoam.sh). nutkWallFunction depends on k
        // alone, which does not move between the two, so the kEpsilon and kOmegaSST cases could not show it. The first
        // evaluation of a run is held the same way (OpenFOAM's validate()). CONTROL BRAE_CONTROL_NUT_BOUNDARY_ONE_USE=1: used
        // once and evaluated again at the next assembly, as before.
        static const bool nutBndOneUse = std::getenv("BRAE_CONTROL_NUT_BOUNDARY_ONE_USE") != nullptr;
        const bool holdNutBnd = ofUpdatePoints_ && !compressible_ && !nutBndOneUse;
        if (rhoHoldNut && rhoNutBndHeldValid_ && rhoNutBndHeld_.size() == nuBndConst_.size())
        {
            // rhoSimpleStep: nut's patch values from the last correctNut, mu's and the registered rho's as they stand at this
            // assembly -- muEff() = mu() + rho*nut, boundaryNuEff's own sum
            deviceCopy(nuEffBnd, nuBndConst_);
            DeviceBuffer<scalar> mutB;
            deviceHadamard(mutB, turbulenceRhoBnd(), rhoNutBndHeld_);
            deviceAxpy(1.0, mutB, nuEffBnd);
            deviceCopy(nutBndAll_, rhoNutBndHeld_);
        }
        else if (nuEffBndHeldValid_)
            deviceCopy(nuEffBnd, nuEffBndHeld_);
        else
        {
            // validate()'s boundary nut and alphat thermal update, made here for rhoSimpleStep (rhoHoldNut), from the cells
            // as read: the cells the first assembly's internal-value kinds rewrote are put back around both (cellsAsRead_;
            // the thermal update reads them through alphatJayatillekeWallFunction's magUp). MEASURED on the bc_rows
            // rhoSimpleFoam channel, its inlet mappedFixedPushedInternalValue scaled to 0.9 of the inflow: alphat on the
            // inlet 6.560e-05 from OpenFOAM at iteration 20 (Arrhenius 6832568); the inlet's muEff 0.02722 against
            // OpenFOAM's 0.00478 at iteration 1 with the first write moving the cells from 22 to 20 (Arrhenius 6844615,
            // OpenFOAM's tools/dumpPEqn)
            std::vector<DeviceBuffer<scalar>> written;
            if (rhoHoldNut)
            {
                for (const CellsAsRead& r : cellsAsRead_)
                {
                    for (int k = 0; k < 3; ++k)
                    {
                        written.emplace_back();
                        deviceGatherCells(Uk_[k], r.cells, written.back());
                        deviceScatterCells(r.values[k], r.cells, Uk_[k]);
                    }
                }
            }
            boundaryNuEff(nuEff, nuEffBnd);
            if (holdNutBnd)
            {
                deviceCopy(nuEffBndHeld_, nuEffBnd);
                nuEffBndHeldValid_ = true;
            }
            if (rhoHoldNut)
            {
                // validate()'s correctNut, from U's patch values as read; the turbulence correction's replaces it
                deviceCopy(rhoNutBndHeld_, nutBndAll_);
                rhoNutBndHeldValid_ = true;
                // ...and its alphat_.correctBoundaryConditions() on the thermal conditions, which lag alphat's file value
                if (anyAlphatThermal_ && !alphatThermalValidated_)
                {
                    updateAlphatThermal();
                    alphatThermalValidated_ = true;
                }
                for (int k = 0; k < 3; ++k)
                {
                    UbRead_[k] = DeviceBuffer<scalar>();
                    UbReadSn_[k] = DeviceBuffer<scalar>();
                }
            }
            if (!written.empty())
            {
                std::size_t w = 0;
                for (const CellsAsRead& r : cellsAsRead_)
                {
                    for (int k = 0; k < 3; ++k)
                    {
                        deviceScatterCells(written[w], r.cells, Uk_[k]);
                        ++w;
                    }
                }
            }
            cellsAsRead_.clear();
        }
        if (!holdNutBnd)
        {
            nuEffBndHeldValid_ = false;
        }
        // fixedShearStress's updateCoeffs in U's fvMatrix constructor, before divDevReff's fvc::grad(U) reads the value it
        // sets: nuEff(patchi) from nut's patch values as they now stand (fixedShearStressFvPatchVectorField.C:99-126)
        updateFixedShearStressU();
