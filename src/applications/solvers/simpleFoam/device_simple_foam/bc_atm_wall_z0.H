// the atmospheric wall functions' z0 at the step's time
// In place in device_simple_foam.cu, at namespace scope.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
    // z0 tables of time on the atmospheric wall functions, at the step's time: OpenFOAM evaluates z0_->value(t) in the wall
    // updates of turbulence->correct() and in its correctNut (atmNutkWallFunctionFvPatchScalarField.C:71-72,
    // atmEpsilonWallFunctionFvPatchScalarField.C:68-69), so the wall nut the next momentum assembly reads is this step's
    void DeviceSimpleSolver::applyAtmZ0Time()
    {
        deviceApplyAtmZ0(wall_.wfAtmZ0, atmWallZ0Slots_, time_);
        deviceApplyAtmZ0(atmNutkZ0Bnd_, atmNutkZ0Slots_, time_);
        deviceApplyAtmZ0(nutLawFace_, nutLawZ0Slots_, time_);
    }
