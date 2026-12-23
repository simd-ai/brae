// inter_case_bc_start_values.H -- the construction-time evaluates and start values
//
// PART OF buildInterFields (inter_case_cpp.cu), INCLUDED IN PLACE inside it; not a standalone header.
// What the fields' constructors leave on the patches: the freestream valueFraction and fanPressure installed,
// alpha1's, U's and p_rgh's construction-time evaluates, fixedMean on alpha installed after its evaluate, alpha2's
// patch values (twoPhaseMixture.C), the conditions that keep the file's value until their first update or evaluate,
// and the p_rgh and contact-angle types refused on a moving or adaptive mesh.
//
// These lines were cut verbatim from inter_case_cpp.cu by tools/split/split_interfoam_bc.py. They compile in the
// enclosing function's scope, read and write its locals, and the names they declare stay in scope after the
// #include. A change here is a change to that function; tools/split/check_tu_identity.py compares the
// translation unit with an unsplit one.
//
// ---- inter_case_cpp.cu, verbatim ----
    // the dictionary constructors' valueFraction, read by the coefficients until the first updateCoeffs
    seedFreestreamValueFraction(f.p_rgh.boundary);
    installFanPressure(f.p_rgh, fanClaims, patches);
    f.alpha1.evaluateBoundary();
    // fixedMean and fixedMeanOutletInlet on alpha, which the device loop's alpha hooks update
    // (inter_fixed_mean_cpp.cuh): installed after that evaluate, which keeps the file's value as their dictionary
    // constructors do
    installFixedMeanAlpha(f.alpha1, patches, f.alphaName);
    if (f.meshIsDynamic && hasFixedMeanAlpha(f.alpha1))
    {
        throw std::runtime_error("brae interFoam: fixedMean or fixedMeanOutletInlet on " + f.alphaName + " on a moving or "
                                 "adaptive mesh is not ported (its mean is taken over the faces' areas as built).");
    }
    // alpha2 IS CONSTRUCTED HERE, as 1.0 - alpha1 (twoPhaseMixture.C:55-64): its patch values are alpha1's as
    // alpha1's own construction left them, BEFORE interfaceProperties' first curvature pass moves a contact
    // angle's. The first corrector's compressive flux reads them (AlphaStepInput::alpha2Bnd), and
    // createFields.H's rho takes them for its rho2 half.
    f.alpha2Bnd.resize(f.alpha1.boundary.size());
    for (std::size_t pi = 0; pi < f.alpha1.boundary.size(); ++pi)
    {
        const std::vector<scalar>& ab = f.alpha1.boundary[pi]->value();
        f.alpha2Bnd[pi].resize(ab.size());
        for (std::size_t i = 0; i < ab.size(); ++i)
        {
            f.alpha2Bnd[pi][i] = scalar(1) - ab[i];
        }
    }
    f.U.evaluateBoundary();
    // ...but a geometric velocity inlet and uniformNormalFixedValue keep the file's `value` until U's first
    // updateCoeffs, the momentum assembly (their dictionary constructors read it: swirlInletVelocity...C:76,
    // cylindricalInletVelocity...C:80, swirlFlowRateInletVelocity...C:63, uniformNormalFixedValue...C:56-63), and
    // createPhi's flux below reads it; initCorrectPhi does not evaluate U on a static mesh (correctUphiBCs.C:41).
    // The assembly forms it (startPending, in both loops' U updates there).
    for (auto& pf : f.U.boundary)
    {
        fvPatchField<vector>* b = static_cast<fvPatchField<vector>*>(pf.get());
        // ...and timeVaryingMappedFixedValue (.C:69-76), whose mapped values updateTimeVaryingMappedU hands over there.
        // CONTROL BRAE_CONTROL_MAPPED_AT_CONSTRUCTION=1 keeps it mapped at construction (startFromValue does nothing)
        if (dynamic_cast<GeometricInletVelocityPatchField*>(b) || dynamic_cast<SurfaceNormalFixedValuePatchField*>(b)
            || dynamic_cast<TimeVaryingMappedPatchField<vector>*>(b))
        {
            b->startFromValue();
        }
    }
    // ...and a uniformFixedGradient or uniformMixed with a `value` keeps that value until U's first EVALUATE, not its
    // first update: their dictionary constructors read it and evaluate only without one
    // (uniformFixedGradientFvPatchField.C:74-81, uniformMixedFvPatchField.C:111-118), and updateCoeffs moves only the
    // coefficients (uniformFixedGradientFvPatchField.C:131-151). So createPhi's flux below, the first assembly's
    // grad(U) and the step's old-time U read the file's value; the first U.correctBoundaryConditions() (pEqn.H, or the
    // predictor's solve) evaluates it. MEASURED on the bc_rows interFoam fixture (uniformGradient (0.04 0 0) on U's
    // outlet, value (0 0 0)): U 8.673e-01 from OpenFOAM at step 20 with the evaluated value from the start, and
    // OpenFOAM's own plain fixedGradient 4.9e-10 from that brae run (Arrhenius 6712045). The two loops' assembly-time
    // evaluate of a pending start leaves these out (startHeldToEvaluate). CONTROL BRAE_CONTROL_START_VALUE_EVALUATED=1:
    // the evaluated value from the start, as before (the classes' startFromValue).
    startHeldFromValue<vector>(f.U.boundary);
    f.p_rgh.evaluateBoundary();
    // uniformDensityHydrostaticPressure p_rgh patches: the device boundary holds the values the class formed on the face
    // centres the mesh starts with, where OpenFOAM's updateCoeffs reads patch().Cf() as it moves
    // (uniformDensityHydrostaticPressureFvPatchScalarField.C:126-142). Refused by name on a dynamic mesh
    if (f.meshIsDynamic)
    {
        for (const auto& b : f.p_rgh.boundary)
        {
            if (dynamic_cast<const UniformDensityHydrostaticPressurePatchField*>(b.get()))
            {
                throw std::runtime_error("brae interFoam: a uniformDensityHydrostaticPressure p_rgh patch on a moving or "
                                         "adaptive mesh is not ported (its values are formed once, on the face centres "
                                         "the mesh starts with).");
            }
            // ...and rotatingTotalPressure's rotation, formed on the patch's face centres as built
            // (rotatingTotalPressureFvPatchScalarField.C:108-119 reads patch().Cf() as it moves)
            if (dynamic_cast<const RotatingTotalPressurePatchField*>(b.get()))
            {
                throw std::runtime_error("brae interFoam: a rotatingTotalPressure p_rgh patch on a moving or adaptive mesh "
                                         "is not ported (its rotation is formed on the face centres the mesh starts "
                                         "with).");
            }
            // ...and syringePressure's and plenumPressure's state, integrated from phi, relative to the faces at one
            // point of the step and absolute at another on a moving mesh: not verified
            if (dynamic_cast<const SyringePressurePatchField*>(b.get())
                || dynamic_cast<const PlenumPressurePatchField*>(b.get()))
            {
                throw std::runtime_error("brae interFoam: a syringePressure or plenumPressure p_rgh patch on a moving or "
                                         "adaptive mesh is not ported (its state is integrated from phi, whose relative "
                                         "form there is not verified).");
            }
            // ...and U10's prghPressure, prghTotalPressure, alphaFixedPressure and phaseHydrostaticPressure, whose
            // g & Cf is formed on the patch's face centres as the factory built it, where OpenFOAM's updateCoeffs
            // reads patch().Cf() as it moves: not verified
            if (b->isPrghPressureFamily())
            {
                throw std::runtime_error("brae interFoam: a prghPressure, prghTotalPressure, alphaFixedPressure or "
                                         "phaseHydrostaticPressure p_rgh patch on a moving or adaptive mesh is not ported "
                                         "(g & Cf on the moving face centres is not verified).");
            }
        }
        // ...and a moving contact angle, whose angle is told before each curvature pass of a step: the pass a mesh
        // motion or a refinement makes (inter_driver_cpp.cu, inter_amr_cpp.cu) would read the last step's
        for (const auto& b : f.alpha1.boundary)
        {
            if (b->contactAngleNeedsTelling())
            {
                throw std::runtime_error("brae interFoam: a dynamicAlphaContactAngle or timeVaryingAlphaContactAngle "
                                         "alpha patch on a moving or adaptive mesh is not ported (the curvature pass of "
                                         "the mesh change would read the angle told for the previous step).");
            }
        }
    }
