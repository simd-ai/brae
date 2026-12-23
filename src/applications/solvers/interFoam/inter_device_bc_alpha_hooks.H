// inter_device_bc_alpha_hooks.H -- alpha1's boundary through the alpha sub-cycle
//
// PART OF runInterFoamDevice (inter_driver_device.cu), INCLUDED IN PLACE inside it; not a standalone header.
// alpha1's boundary at the alpha sub-cycle's instants (VoF/alphaEqnSubCycle.H, VoF/alphaEqn.H):
// alpha1.correctBoundaryConditions() after the MULESCorr pre-solve (:122) and after each MULES solve (:210), the
// relaxed corrector's assignment (:202), mixture.correct() (:154, :225) with the flux pushed first, the stored values
// at the top of the step, the host state the repeat check reads, and waveAlpha's updateCoeffs at the sub-cycle's
// clock.
//
// These lines were cut verbatim from inter_driver_device.cu by tools/split/split_interfoam_bc.py. They compile in the
// enclosing function's scope, read and write its locals, and the names they declare stay in scope after the
// #include. A change here is a change to that function; tools/split/check_tu_identity.py compares the
// translation unit with an unsplit one.
//
// ---- inter_driver_device.cu, verbatim ----
    H.alpha.updateBoundary =
        [&](const DeviceBuffer<scalar>& a, DeviceBuffer<scalar>& aBnd, DeviceBuffer<scalar>& nBnd)
    {
        interPhase::Nested timed("hook alpha.updateBoundary");
        std::optional<interPhase::Nested> part;
        part.emplace("alpha hook: the flux to the patches");
        pushFlux();
        part.emplace("alpha hook: alpha down, the patches evaluated, their values up");
        a.copyTo(f.alpha1.internal);
        const HooksEmptyPlan ep = hooksEmptyPlan();
        alphaBoundaryUp(ep, AlphaUp::evaluated, &a, aBnd);
        part.emplace("alpha hook: the mixture's boundary and alpha's fixes");
        // The boundary viscosity from alpha's patch values as they stand HERE, before the curvature
        // pass below rewrites the contact-angle gradient: mixture.correct() is calcNu() and THEN
        // interfaceProperties::correct(). The last call of a step is the one UEqn reads. See the host
        // driver's mixtureCorrect stage for the measurement.
        mixtureBoundary(ep);
        refreshAlphaFixes();
        part.emplace("alpha hook: the boundary normal");
        SurfaceScalarField nHb;
        boundaryNHat(nHb, a);
        part.emplace("alpha hook: the normal up");
        normalUp(ep, nHb, nBnd);
        part.reset();
    };
    H.alpha.refreshBoundary =
        [&](const DeviceBuffer<scalar>& a, DeviceBuffer<scalar>& aBnd)
    {
        interPhase::Nested timed("hook alpha.refreshBoundary");
        pushFlux();
        a.copyTo(f.alpha1.internal);
        alphaBoundaryUp(hooksEmptyPlan(), AlphaUp::evaluated, &a, aBnd);
    };
    // ...and the top of the alpha step, which evaluates nothing: the host field's patch values as the
    // last evaluate left them (every evaluate of this loop goes through f.alpha1, so they are current)
    if (std::getenv("BRAE_CONTROL_DEVICE_ALPHA_TOP_EVALUATE") == nullptr)
    {
        H.alpha.storedBoundary = [&](DeviceBuffer<scalar>& aBnd)
        {
            interPhase::Nested timed("hook alpha.storedBoundary");
            alphaBoundaryUp(hooksEmptyPlan(), AlphaUp::stored, nullptr, aBnd);
        };
    }
    else
    {
        std::printf("  *** CONTROL MODE: alpha's boundary is evaluated at the top of the alpha step. This run "
                    "is deliberately wrong. ***\n");
    }
    // A RELAXED CORRECTOR'S BOUNDARY, as the host corrector takes it (alpha_eqn_cpp.cu): MULES's own
    // evaluate on the cells it left, then the relaxation's assignment through each patch's operator=.
    // f.alpha1's patch values on entry are alpha10's -- the last mixture.correct() left them, contact
    // angle included, and `volScalarField alpha10("alpha10", alpha1)` (VoF/alphaEqn.H:181) copies
    // exactly that.
    H.alpha.relaxBoundary =
        [&](const DeviceBuffer<scalar>& postMules, const DeviceBuffer<scalar>& relaxed,
            DeviceBuffer<scalar>& aBnd)
    {
        interPhase::Nested timed("hook alpha.relaxBoundary");
        pushFlux();
        // (an empty patch kept on the GPU takes no part on the host: no alpha10 is copied for it, it is not
        // evaluated, relaxAlphaBoundary leaves it, and its entry is the relaxed cells' -- hooksEmptyPlan)
        const HooksEmptyPlan ep = hooksEmptyPlan();
        const bool leftOut = ep.kept && !hooksEmptyCheck;
        std::vector<std::vector<scalar>> alpha10B(f.alpha1.boundary.size());
        for (std::size_t pi = 0; pi < f.alpha1.boundary.size(); ++pi)
        {
            if (leftOut && fvp[pi].type == "empty") continue;
            alpha10B[pi] = f.alpha1.boundary[pi]->value();
        }
        postMules.copyTo(f.alpha1.internal);
        if (leftOut)
        {
            f.alpha1.evaluateBoundaryWhere(notEmptyPatch);
        }
        else
        {
            f.alpha1.evaluateBoundary();
        }
        relaxed.copyTo(f.alpha1.internal);
        cpu::interFoam::relaxAlphaBoundary(f.alpha1, alpha10B);
        alphaBoundaryUp(ep, AlphaUp::relaxed, &relaxed, aBnd);
    };
    // ...and updateBoundary's mixture.correct() WITHOUT its evaluate, which would overwrite that
    // assignment with the relaxed cells' evaluate
    H.alpha.mixtureCorrect =
        [&](const DeviceBuffer<scalar>& a, DeviceBuffer<scalar>& aBnd, DeviceBuffer<scalar>& nBnd)
    {
        interPhase::Nested timed("hook alpha.mixtureCorrect");
        pushFlux();
        a.copyTo(f.alpha1.internal);
        const HooksEmptyPlan ep = hooksEmptyPlan();
        alphaBoundaryUp(ep, AlphaUp::stored, nullptr, aBnd);
        mixtureBoundary(ep);
        refreshAlphaFixes();
        SurfaceScalarField nHb;
        boundaryNHat(nHb, a);
        normalUp(ep, nHb, nBnd);
    };
    // ...and all that is left of that hook where the pass after the sub-cycle is left out
    // (DeviceInterAlphaHooks::mixtureRepeatLeftOut): its flux push, of which the only NEWER inputs than the
    // last corrector's had are alpha's patch values as that corrector's evaluate left them and, where a p_rgh
    // or U patch names rhoPhi, the boundary of rhoPhi the sub-cycle has just summed -- there the push is made
    // whole, as the hook's first statement was
    H.alpha.mixtureRepeatLeftOut = [&]()
    {
        interPhase::Nested timed("hook alpha.mixtureRepeatLeftOut");
        if (namesRhoPhi)
        {
            pushFlux();
            return;
        }
        pushAlphaToPatches(f, fvp);
    };
    // ...and what those hooks write on the host, for the check that the pass repeats: the two fluxes' patches,
    // every alpha patch's value, reference, valueFraction and gradient, the mixture's boundary, and what the
    // flux push tells p_rgh's and U's patches (their reference and valueFraction are what a told flux or a
    // told alpha moves)
    H.alpha.mixtureHostState = [&]()
    {
        std::vector<scalar> s;
        auto add = [&](const std::vector<scalar>& v)
        {
            s.insert(s.end(), v.begin(), v.end());
        };
        auto addVectors = [&](const std::vector<vector>& v)
        {
            for (const vector& u : v)
            {
                s.push_back(u.x);
                s.push_back(u.y);
                s.push_back(u.z);
            }
        };
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (pi < f.phi.boundary.size())
            {
                add(f.phi.boundary[pi]);
            }
            if (pi < f.rhoPhi.boundary.size())
            {
                add(f.rhoPhi.boundary[pi]);
            }
            const fvPatchField<scalar>& ap = *f.alpha1.boundary[pi];
            add(ap.value());
            add(ap.refValues());
            if (const std::vector<scalar>* vf = ap.valueFractionPtr())
            {
                add(*vf);
            }
            if (const std::vector<scalar>* rg = ap.refGradPtr())
            {
                add(*rg);
            }
            if (pi < f.rhoBnd.size() && pi < f.muBnd.size() && pi < f.nuBnd.size())
            {
                add(f.rhoBnd[pi]);
                add(f.muBnd[pi]);
                add(f.nuBnd[pi]);
            }
            const fvPatchField<scalar>& pp = *f.p_rgh.boundary[pi];
            add(pp.refValues());
            if (const std::vector<scalar>* vf = pp.valueFractionPtr())
            {
                add(*vf);
            }
            const fvPatchField<vector>& up = *f.U.boundary[pi];
            addVectors(up.refValues());
            if (const std::vector<scalar>* vf = up.valueFractionPtr())
            {
                add(*vf);
            }
        }
        add(f.alpha1.internal);
        return s;
    };
    if (f.waves.any)
    {
        H.alpha.updateModelledBoundary =
            [&](int subCycle, const DeviceBuffer<scalar>& a, DeviceBuffer<scalar>& aBnd)
        {
            // waveAlpha's updateCoeffs at the SUB-CYCLE's clock. The model reads alpha's and U's cell
            // values: alpha's are the device's, and f.U's are the last updateUBoundary's.
            interPhase::Nested timed("hook alpha.updateModelledBoundary");
            a.copyTo(f.alpha1.internal);
            const SubCycleClock clock = subCycleClock(stepTime, stepDeltaT, stepIndex,
                                                      f.alphaCtl.nAlphaSubCycles, subCycle);
            updateWaveAlpha(f.waves, f.alpha1, f.U, clock.t, clock.timeIndex, m, g, fvp);
            alphaBoundaryUp(hooksEmptyPlan(), AlphaUp::evaluated, &a, aBnd);
        };
    }
