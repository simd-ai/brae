// UEqn's fvMatrix constructor, first: outletMachNumber's old levels, baffles, mapped start, swirl fan
// In place in device_simple_foam.cu, inside DeviceSimpleSolver::solveMomentumPredictor.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
        // outletMachNumberPressure's old levels from the second iteration of the process on: p and U as the last iteration
        // left them, which UEqn's matrix (U) and constrainPressure (p) store before anything changes either (updateOutletMachP)
        updateOutletMachP(0);
        // the opening baffles' update, which that same updateCoeffs makes and which moves the areas every term below
        // reads (updateActiveBaffles)
        updateActiveBaffles();
        // a mapped U patch's first update: UEqn's first fvm term constructs an fvMatrix, whose constructor runs U's
        // updateCoeffs before anything here reads U's patch values (timeVaryingMappedFixedValue: the file's value until here)
        applyMappedStart(0);
        // ...and swirlFanVelocity's: calcFanJump from p's patch values as they stand -- the last corrector's evaluate, or
        // the start's -- at this time (swirlFanVelocityFvPatchField.C:242-250)
        updateSwirlJump(time_, false);
