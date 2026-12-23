// pEqn's fvMatrix constructor: p's updateCoeffs at the pressure assembly
// In place in device_simple_foam.cu, inside DeviceSimpleSolver::correctPressureVelocity.
// It declares fixedMeanAtPressure and pTablesAtPressure, which the function reads after it.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
        // freestreamPressure's updateCoeffs, inside the pressure fvMatrix constructor: its valueFraction from
        // U's STORED patch velocity, which the momentum solve's evaluate left (UbStored_). Every non-orthogonal
        // pass rebuilds the matrix from that same Up, so once here is each pass's number.
        if (freestreamStored())
            deviceUpdateMixedFreestream(dbU_, dbP_, phiBnd_, Uk_[0], Uk_[1], Uk_[2],
                                        compressible_ ? &rhoBnd_ : nullptr, /*which=*/2,
                                        &UbStored_[0], &UbStored_[1], &UbStored_[2]);
        // ...and totalPressure's, in the same constructor (uniformTotalPressureFvPatchScalarField.C:151-218): p0 at
        // this time, U's patch values as the last evaluate left them (the momentum solve's for the first
        // corrector, the previous corrector's U.correctBoundaryConditions() after that), and phi as it stands,
        // which this corrector has not yet replaced. Every non-orthogonal pass reads the same three. Done once
        // at the momentum assembly instead, p_b took U_b from the end of the PREVIOUS step and the flux from
        // before this step's first corrector: on RAS/TJunction p_b = p0 exactly at step 1 (OpenFOAM's p0 - p_b
        // 2.28e-4 on the middle inlet face, tight solves) and lagged a step after. CONTROL
        // BRAE_CONTROL_TOTAL_PRESSURE_AT_MOMENTUM=1: the momentum assembly's point, as before.
        static const bool totalPAtMomentum = std::getenv("BRAE_CONTROL_TOTAL_PRESSURE_AT_MOMENTUM") != nullptr;
        if (hasTotalP_ && ofUpdatePoints_ && !totalPAtMomentum) updateTotalPressure();
        // ...and uniformDensityHydrostaticPressure's, in the same constructor: its formula again, over the blend p.relax()
        // left (below)
        updateHydrostaticP();
        // ...and syringePressure's and plenumPressure's: their state advanced on phi as it stands and the values the faces
        // hold
        updatePressureFamilyState();
        // ...and outletMachNumberPressure's, on p's old level, U's patch values as the momentum solve's evaluate left them
        // and the registered rho's (updateOutletMachP); each pass's constructor runs it again (below)
        updateOutletMachP(1);
        // ...and fixedMean's (fixedMeanFvPatchField.C:99-126): the face values from p's cells as they stand, which this
        // corrector has not yet solved. Done once at the momentum assembly instead, every corrector after the first read
        // the cells of the step before. Unlike totalPressure's, the cells it reads move between non-orthogonal passes, and
        // OpenFOAM's evaluate after each solve clears the patch's updated flag, so the next pass's constructor runs it
        // again (in the loop below). CONTROL BRAE_CONTROL_FIXED_MEAN_AT_MOMENTUM=1: the momentum assembly's point, as before.
        static const bool fixedMeanAtMomentum = std::getenv("BRAE_CONTROL_FIXED_MEAN_AT_MOMENTUM") != nullptr;
        const bool fixedMeanAtPressure = !fixedMean_.empty() && ofUpdatePoints_ && !fixedMeanAtMomentum;
        // ...and a p table's, in the same constructor: its value at this time, the same for every non-orthogonal pass
        const bool pTablesAtPressure = !pTables_.empty() && ofUpdatePoints_;
        if (pTablesAtPressure)
        {
            updatePTables();
        }
        if (fixedMeanAtPressure)
        {
            updateFixedMean();
        }
        // ...and p's coded and expression conditions (codedPAtPressure)
        const bool codedPMoved = codedPAtPressure() && updateCodedAndExprP();
        // ...and a mapped p patch's first update (timeVaryingMappedFixedValue: the file's value until here)
        applyMappedStart(1);
        // ...and a fan's jump, in the same constructor (fanFvPatchField.C:182-193)
        const bool fanJumpMoved = applyFanJump();
        // ...and the gradient the first corrector's non-orthogonal correction reads. OpenFOAM takes fvc::grad(p) for it inside
        // fvm::laplacian(rAtU, p), after this constructor's updateCoeffs, and totalPressure's updateCoeffs writes its face
        // value at once (operator==), while a mixed patch's only moves its valueFraction. Pass 0 of the first corrector
        // reuses the momentum predictor's gradient, which read the totalPressure faces as they were stored. So it is taken
        // again here, before p's inletOutlet switch below, freestream faces at their stored values. MEASURED on
        // incompressible/simpleFoam/windAroundBuildings from OpenFOAM's iteration 20 (two outlet faces outflow with the
        // relaxed -0.231 and -0.096 still stored), one iteration at p relaxation 1, every solve pinned: HbyA and phiHbyA
        // OpenFOAM's to 1.6e-15, the pressure system's coefficients to 1.7e-16, the solved p 1.5e-08 off (U on the outlet
        // 7.4e-08); exact (9.7e-12) once those stored values are zero (Arrhenius 5872167, 5872277). CONTROL
        // BRAE_CONTROL_PASS0_GRAD_BEFORE_TOTAL_PRESSURE=1: the momentum predictor's gradient, as before.
        static const bool pass0GradBeforeTp = std::getenv("BRAE_CONTROL_PASS0_GRAD_BEFORE_TOTAL_PRESSURE") != nullptr;
        // a fan's new jump moves the gradient on the pair's cells the same way, and so does a p table's new value or a
        // coded p's update, and uniformDensityHydrostaticPressure's: its updateCoeffs in that constructor (fvMatrix.C:396)
        // writes the formula (uniformDensityHydrostaticPressureFvPatchScalarField.C:126-130) over the value the momentum
        // predictor read, the `value` entry at the first iteration and p.relax()'s blend after it. MEASURED on the bc rows
        // <solver>/uniformDensityHydrostaticPressure_skew: simpleFoam 3.7e-03 (p relaxed 0.3: 1.6e-04), pimpleFoam 7.4e-06
        // and rhoSimpleFoam 5.4e-07 from OpenFOAM with the predictor's gradient; 5.8e-12 (1.1e-11), 3.2e-10 (the sheared
        // pimpleFoam fixture's own floor is 2.6e-10) and 2.0e-13 with this one. The control above restores the predictor's
        // gradient.
        if (((hasTotalP_ && ofUpdatePoints_ && !totalPAtMomentum) || fanJumpMoved || fixedMeanAtPressure
             || pTablesAtPressure || codedPMoved || !outletMachP_.empty() || !uhFacesP_.empty())
            && ctl_.nonOrth && ctl_.innerCorrector == 0 && !pass0GradBeforeTp)
        {
            DeviceBuffer<scalar> pbvTp;
            deviceBCValue(dbP_, dp_, pbvTp);
            if (freestreamStored())
            {
                deviceStoredFreestreamValues(dbP_, pbStored_, pbvTp);
            }
            heldPressureFaces(pbvTp);   // no solve yet in this iteration: the held faces as p.relax() left them
            deviceGradOf(dm, dp_, pbvTp, ctl_.gradPLeastSq, scalar(0), gx, gy, gz);
            if (hasCyclic_)
            {
                deviceCyclicAddGrad(cyc_, dp_, dm.V, gx, gy, gz, pJumpPtr());
            }
            if (hasAMI_)
            {
                interfaceAddGrad(ami_, dp_, dm.V, gx, gy, gz, pAmiJumpPtr());
            }
        }
        // ...and p's inletOutlet, in the same constructor (inletOutletFvPatchField.C updateCoeffs: valueFraction =
        // 1 - pos0(phip)) on the flux as it stands; every non-orthogonal pass reads the same flux. Switched once at the
        // momentum assembly instead, a corrector after the first kept the switch from the flux before the step: RAS/TJunction
        // with outlet1's p inletOutlet (inletValue 10) started zeroGradient on step 1's zero flux and stayed so through the
        // second corrector, where OpenFOAM's is fixed at 10 on every inflow face -- p outlet1 4.9e-01 at step 1 (Arrhenius
        // 5797202). CONTROL BRAE_CONTROL_P_IO_AT_MOMENTUM=1: once at the momentum assembly, as before.
        static const bool pIOAtMomentum = std::getenv("BRAE_CONTROL_P_IO_AT_MOMENTUM") != nullptr;
        if (ofUpdatePoints_ && !pIOAtMomentum)
        {
            deviceUpdateInletOutlet(dbP_, phiBnd_);
        }
