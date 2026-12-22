// makePatchFieldImpl (fv_patch_field.cuh), family inletOutlet:
//     the freestream family
// A fragment of the factory's body, included there once at its place in the chain of branches; the chain
// is first-match, so its order is the factory's. It uses the function's parameters and the locals
// declared before it, and is not a header of its own.

    // base `freestream` (e.g. k/omega) derives from inletOutlet in OF -> BINARY flux switch (kept).
    // freestreamFvPatchField.C: `if (!readValueEntry(dict)) operator=(freestreamValue())` -- the file's
    // value when present, else the refValue (no extrapolation, unlike its inletOutlet base).
    if (d.type == "freestream" || d.type == "freestreamVelocity" || d.type == "freestreamPressure")
        requireInletKey("freestreamValue");
    // freestream without freestreamValue: OpenFOAM builds the `freestreamBC` sub-dictionary's condition and copies its
    // evaluated value into freestreamValue at every updateCoeffs (freestreamFvPatchField.C:59-82, :174-181); with
    // neither entry dict.subDict("freestreamBC") stops it (:76-77). With freestreamValue present the sub-dictionary is
    // never read (:59-71). brae does not build a condition inside another, and before this refusal it ran the switch
    // to a zero free stream.
    if (d.type == "freestream" && d.inletKey.empty())
    {
        if (d.hasFreestreamBC)
        {
            return makeFreestreamBC(p, d);
        }
        throw std::runtime_error(
            "brae: patch '" + p.name + "' is `freestream` with neither `freestreamValue` nor a `freestreamBC` "
            "sub-dictionary; OpenFOAM stops on it (freestreamFvPatchField.C:76-77, dict.subDict(\"freestreamBC\")).");
    }
    if (d.type == "freestream")
        return std::make_unique<InletOutletPatchField<T>>(p, d.inletUniform, d.inletUniformValue, d.inletValues,
                                                          readValueOf(), /*extrapolateIfAbsent=*/false);
    // freestreamVelocity / freestreamPressure derive from mixedFvPatchField in OF -> CONTINUOUS Robin blend
    // vf = 0.5 -/+ 0.5*(U.n)/|U| (flow-angle, not the binary switch). The device recomputes vf each step.
    // readValueOf: OF's mixed constructor keeps the file's `value` verbatim on read.
    // Until the first update, the valueFraction is the dictionary constructor's, which snGrad() and the matrix coefficients
    // read: 1 on freestreamVelocity (freestreamVelocityFvPatchVectorField.C:55), 0 on freestreamPressure
    // (freestreamPressureFvPatchScalarField.C:61); seedValueFraction keeps the file's value (no blend). The SIMPLE driver
    // reads p's before the first pressure assembly, in SIMPLEC's fvc::snGrad(p) (simpleFoam pEqn.H:14; device_simple_foam.cu,
    // deviceBCLaplacianCoeffs on dbP_), so a restart's first iteration took this class's 0.5. MEASURED on the VFUV
    // simpleFoam/freestream-freestreamBCtable restart (Arrhenius 6838874; local OpenFOAM v2412 on the kept case): the first
    // restarted iteration's momentum solve OpenFOAM's (Ux 0.209089, Uy 0.553808 initial residuals), the pressure's initial
    // residual 0.287587 against OpenFOAM's 0.383535, and 3.2e-01 off OpenFOAM's restart at step 20. U's is read by the
    // turbulence model's validate(), in fvc::grad(U)'s patch snGrad (device_simple_foam.cu, UbReadSn_). interFoam
    // (seedFreestreamValueFraction) and rhoCentralFoam (rhoCentralStep.cu) seeded these already.
    // CONTROL BRAE_CONTROL_FREESTREAM_SEED_HALF=1: 0.5 (freestreamSeedHalf).
    if (d.type == "freestreamVelocity")   // mixed, velocity sign (0.5 - 0.5 U.n/|U|)
    {
        auto mp = std::make_unique<MixedPatchField<T>>(
            p,
            d.inletUniform,
            d.inletUniformValue,
            d.inletValues,
            true,
            /*freestream*/ true,
            readValueOf());
        if (!freestreamSeedHalf())
        {
            mp->seedValueFraction(scalar(1));
        }
        return mp;
    }
    if (d.type == "freestreamPressure")   // mixed, pressure sign (0.5 + 0.5 U.n/|U|)
    {
        auto mp = std::make_unique<MixedPatchField<T>>(
            p,
            d.inletUniform,
            d.inletUniformValue,
            d.inletValues,
            false,
            /*freestream*/ true,
            readValueOf());
        if (!freestreamSeedHalf())
        {
            mp->seedValueFraction(scalar(0));
        }
        return mp;
    }
