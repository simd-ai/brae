// inter_device_bc_flux_push.H -- the boundary flux the host patches are told
//
// PART OF runInterFoamDevice (inter_driver_device.cu), INCLUDED IN PLACE inside it; not a standalone header.
// The boundary flux the host patches are told before every hook updates or evaluates them (pushFlux: phi's
// patches, the pair's own faces, rhoPhi's patches; OpenFOAM's flux-conditional patches look phi up at each
// updateCoeffs), the run-by-run download that leaves an empty patch's list alone, and the absolute flux U's patches
// read on a moving mesh at the corrector's U.correctBoundaryConditions() (pEqn.H:59, before makeRelative at :70).
// Also declares the step's rhoPhi, localEuler and grad(U) cache buffers, which sit between them.
//
// These lines were cut verbatim from inter_driver_device.cu by tools/split/split_interfoam_bc.py. They compile in the
// enclosing function's scope, read and write its locals, and the names they declare stay in scope after the
// #include. A change here is a change to that function; tools/split/check_tu_identity.py compares the
// translation unit with an unsplit one.
//
// ---- inter_driver_device.cu, verbatim ----
    // THE BOUNDARY FLUX, declared above the hooks because they read it. OpenFOAM's flux-conditional
    // patches look phi up whenever they update; brae's are told, and the device path holds the only
    // current copy. See pushFluxToPatches for what not telling them cost on capillaryRise.
    DeviceBuffer<scalar> dPhiB(flattenPatches(f.phi.boundary, fvp));
    // rhoPhi, which the alpha step writes. Declared HERE because pushFlux reads its boundary: a
    // condition may name `phi rhoPhi;` (three tutorials' totalPressure top does), and the device holds
    // the only current copy. Empty until the first alpha step, when the host's -- built at rest by
    // buildInterFields -- is the field.
    DeviceBuffer<scalar> dRpI, dRpB;
    // localEuler's per-cell rDeltaT, uploaded each step from the host setRDeltaT, and ddtCorr's face field
    // interpolate(rDeltaT) beside it; empty otherwise
    DeviceBuffer<scalar> dRDeltaT, dRDeltaTfI, dRDeltaTfB;
    // fvSolution's cached grad(U) on this loop -- see DeviceGradUCache
    DeviceGradUCache dGradUCache;
    // ...U's among them. U's patches are EVALUATED on the host too (the updateUBoundary hook), told their
    // flux by pushFlux -- and with U the only one naming rhoPhi, this used to leave the host's rhoPhi at the
    // value it started the run with: MEASURED on laminar/damBreak with U alone naming it, device U 2.6e-07
    // from the host, which the refusal of this case recorded and attributed to the device's switch.
    bool namesRhoPhi = false;
    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
    {
        if (f.p_rgh.boundary[pi]->fluxName() == "rhoPhi" || f.alpha1.boundary[pi]->fluxName() == "rhoPhi"
         || f.U.boundary[pi]->fluxName() == "rhoPhi")
        {
            namesRhoPhi = true;
        }
    }
    // EVERY PATCH'S FACES COME DOWN, AN EMPTY ONE'S TOO, and into a fresh vector. Two cheaper forms were TRIED
    // 2026-10-05 and are NOT TAKEN -- pushFlux runs this seven times a step, and on a 2-D mesh the array is mostly
    // the empty patches' faces (320,000 of laminar/waves/streamFunction's 324,160; 0.7 + 0.6 ms a step in the
    // alpha and U hooks):
    //   * leaving an empty patch's list as it stands (the two rows 0.7 + 0.6 -> 0.1 + 0.0 ms). NOT EXACT. Those
    //     lists ARE read -- fvm::div's boundary coefficients under MULESCorr, the host closure, a dynamic mesh's
    //     next update: with NaN written into them alpha, p and U were NaN on RAS/damBreakPorousBaffle and on
    //     laminar/waves/waveMakerPiston -- and the device does not hold zeros there: -8.0e-42 on the wave maker's
    //     `front` (the mesh flux's rounding), 4.2e-37 on laminar/capillaryRise's with its empty patch put first.
    //     A list that is left is neither unread nor equal. What would make it so is no reader taking an empty
    //     face at all, as OpenFOAM has none: a change of every such reader, held to OpenFOAM, not a copy saved.
    //   * a vector kept between calls in place of the fresh one (exact, the same bytes): 0.8 + 0.6 -> 0.6 + 0.5
    //     ms in the two rows, the step 37.2-37.3 -> 36.6-37.2 over three pairs -- inside the step's own spread.
    //
    // THE FLUX PUSH BRINGS DOWN THE PATCHES THAT ARE NOT `empty`, RUN BY RUN (2026-10-06), which is the first of
    // the two forms above made exact: the three readers of an empty patch's list are given what they read.
    //   * alpha's divCoeffs hook takes the flux of every face from the DEVICE (H.alpha.divCoeffs), not from the
    //     host's copy;
    //   * the host closure and a dynamic mesh's update are handed a WHOLE push (the two calls say so), as is the
    //     end-of-run report.
    // An empty patch's host list is then whatever the last whole push left, and nothing reads it: held by
    // BRAE_CONTROL_FLUX_EMPTY_POISON=1, which writes NaN into those lists after every push by runs
    // (tests/interfoam_write/identity/flux_empty_by_runs.sh; a census of the 42 tutorials with it).
    //   BRAE_CONTROL_FLUX_EMPTY_FROM_HOST=1: every push whole, as before
    //   BRAE_CONTROL_FLUX_DIVCOEFFS_FROM_HOST_COPY=1: a gate's CONTROL, deliberately wrong -- divCoeffs takes
    //     the host's copy while the pushes go by runs
    //   BRAE_CONTROL_FLUX_DYNAMIC_PUSH_BY_RUNS=1: another -- a dynamic mesh's push goes by runs too
    static const bool fluxEmptyFromHost = std::getenv("BRAE_CONTROL_FLUX_EMPTY_FROM_HOST") != nullptr;
    static const bool fluxEmptyPoison = std::getenv("BRAE_CONTROL_FLUX_EMPTY_POISON") != nullptr;
    static const bool fluxDivFromHostCopy = std::getenv("BRAE_CONTROL_FLUX_DIVCOEFFS_FROM_HOST_COPY") != nullptr;
    static const bool fluxDynamicByRuns = std::getenv("BRAE_CONTROL_FLUX_DYNAMIC_PUSH_BY_RUNS") != nullptr;
    if (fluxDivFromHostCopy || fluxDynamicByRuns)
    {
        std::printf("  *** CONTROL MODE: a reader of an empty patch's flux takes the host's stale copy (%s). This run "
                    "is deliberately wrong. ***\n", fluxDivFromHostCopy ? "alpha's divCoeffs" : "a dynamic mesh");
    }
    auto unflatten = [&](
        const DeviceBuffer<scalar>& d,
        std::vector<std::vector<scalar>>& out,
        bool whole = true,
        bool poisonEmpty = false)
    {
        out.resize(fvp.size());
        if (!whole)
        {
            // one blocking copy a run of neighbouring patches that are not empty (a copy costs its call, not
            // its bytes: pressureHostRuns' rule), sliced into the patches' own lists
            std::size_t at = 0;
            std::size_t runAt = 0;
            std::vector<std::size_t> runPatches;
            std::vector<scalar> run;
            const auto flush = [&]()
            {
                std::size_t n = 0;
                for (const std::size_t pi : runPatches)
                {
                    n += static_cast<std::size_t>(fvp[pi].size);
                }
                if (n == 0) return;
                run.resize(n);
                cudaCheck(cudaMemcpy(run.data(), d.data() + runAt, n*sizeof(scalar), cudaMemcpyDeviceToHost),
                          "the flux's patches, a run");
                std::size_t off = 0;
                for (const std::size_t pi : runPatches)
                {
                    const std::size_t np = static_cast<std::size_t>(fvp[pi].size);
                    out[pi].assign(run.begin() + off, run.begin() + off + np);
                    off += np;
                }
                runPatches.clear();
            };
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                const std::size_t n = static_cast<std::size_t>(fvp[pi].size);
                if (fvp[pi].type == "empty")
                {
                    flush();
                    // sized, and otherwise as it stands: no reader takes it (the poison says so)
                    if (out[pi].size() != n || poisonEmpty)
                    {
                        out[pi].assign(n, poisonEmpty ? std::numeric_limits<scalar>::quiet_NaN() : scalar(0));
                    }
                }
                else if (n > 0)
                {
                    if (runPatches.empty())
                    {
                        runAt = at;
                    }
                    runPatches.push_back(pi);
                }
                at += n;
            }
            flush();
            return;
        }
        std::vector<scalar> flat;
        d.copyTo(flat);
        // ...and a coupled patch is NOT in the array, so its entry keeps whatever the host holds and
        // the offset does not advance over it. Walking every patch here reads the faces of the next
        // patch and runs off the end at the last.
        std::size_t off = 0;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type)) continue;
            const std::size_t n = static_cast<std::size_t>(fvp[pi].size);
            out[pi].assign(flat.begin() + off, flat.begin() + off + n);
            off += n;
        }
    };
    auto pushFlux = [&](
        bool uCoefficientsKept = false,
        bool whole = false)
    {
        const bool everyFace = whole || fluxEmptyFromHost;
        static bool saidRuns = false;
        if (!saidRuns)
        {
            saidRuns = true;
            std::printf(fluxEmptyFromHost
                ? "  flux push%s: every boundary face comes down to the host (BRAE_CONTROL_FLUX_EMPTY_FROM_HOST)\n"
                : "  flux push%s: the patches that are not empty come down to the host, run by run; "
                  "BRAE_CONTROL_FLUX_EMPTY_FROM_HOST=1 brings every face\n",
                (fluxEmptyPoison && !fluxEmptyFromHost) ? " [an empty patch's host list POISONED with NaN]" : "");
        }
        unflatten(dPhiB, f.phi.boundary, everyFace, fluxEmptyPoison);
        // ...and the PAIR's own faces, which that array does not carry. Without this a
        // porousBafflePressure computes its jump from a flux that is still zero: measured on the
        // gate's `jump` profile, max|jump| 0 at every assembly and the device running the
        // plain-cyclic answer (alpha 4.9e-02 from the host, exactly the control's distance).
        if (cycPhiForHost && !cyclics.empty())
        {
            std::vector<scalar> pif;
            cycPhiForHost->copyTo(pif);
            std::size_t off = 0;
            for (const CyclicInterface& c : cyclics)
            {
                const std::size_t pi = static_cast<std::size_t>(c.patch);
                const std::size_t n = c.faceCells.size();
                if (pi < f.phi.boundary.size() && off + n <= pif.size())
                {
                    f.phi.boundary[pi].assign(pif.begin() + off, pif.begin() + off + n);
                }
                off += n;
            }
        }
        if (namesRhoPhi && dRpB.size() == dPhiB.size())
        {
            unflatten(dRpB, f.rhoPhi.boundary, everyFace, fluxEmptyPoison);
        }
        pushFluxToPatches(f, fvp, uCoefficientsKept);
    };

    // U's FLUX-CONDITIONAL PATCHES ON A MOVING MESH, told the ABSOLUTE flux the pressure step handed back
    // before it made phi relative (C.phiAbsBndOut). No-op on a mesh that does not move, where the two are
    // one flux, and for a condition that names rhoPhi. BRAE_CONTROL_DEVICE_U_PATCH_RELATIVE=1 leaves them on
    // the relative flux -- the gate's control.
    DeviceBuffer<scalar>* phiAbsBndForU = nullptr;
    const bool uPatchRelativeControl = std::getenv("BRAE_CONTROL_DEVICE_U_PATCH_RELATIVE") != nullptr;
    if (uPatchRelativeControl)
    {
        std::printf("  *** CONTROL MODE: U's patches read the RELATIVE flux after the pressure corrector on a moving "
                    "mesh. This run is deliberately wrong. ***\n");
    }
    auto tellUAbsoluteFlux = [&](bool uCoefficientsKept)
    {
        if (!phiAbsBndForU || uPatchRelativeControl) return;
        std::vector<scalar> flat;
        phiAbsBndForU->copyTo(flat);
        std::size_t off = 0;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type)) continue;
            const std::size_t n = static_cast<std::size_t>(fvp[pi].size);
            if (off + n > flat.size()) return;
            // the same patches pushFluxToPatches tells: a still-updated() patch keeps the flux its assembly
            // read unless its updateCoeffs evaluates. MEASURED on the permeable tube mixer (no predictor),
            // telling every patch here: device U 2.8e-03 from OpenFOAM, 4.1e-11 with this test.
            const bool tellU = !uCoefficientsKept || f.U.boundary[pi]->updateCoeffsEvaluates();
            if (tellU && f.U.boundary[pi]->fluxName() != "rhoPhi")
            {
                f.U.boundary[pi]->updateFromFlux(std::vector<scalar>(flat.begin() + off, flat.begin() + off + n));
            }
            off += n;
        }
    };
