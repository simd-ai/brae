// inter_case_bc_build_alpha_u.H -- the claimed conditions, alpha1's and U's patch fields built
//
// PART OF buildInterFields (inter_case_cpp.cu), INCLUDED IN PLACE inside it; not a standalone header.
// The conditions interFoam claims before the shared factory runs (the wave conditions, pressureInletOutletVelocity's
// tangentialVelocity, interfaceCompression, a uniformFixedValue time table), alpha1's and U's patch fields built under
// the scopes that tell the factory what this driver updates, the claimed conditions installed, and the
// movingWallVelocity patches marked.
//
// These lines were cut verbatim from inter_case_cpp.cu by tools/split/split_interfoam_bc.py. They compile in the
// enclosing function's scope, read and write its locals, and the names they declare stay in scope after the
// #include. A change here is a change to that function; tools/split/check_tu_identity.py compares the
// translation unit with an unsplit one.
//
// ---- inter_case_cpp.cu, verbatim ----
    f.waves = readInterWaves(caseDir, startDir, alphaData, UData, patches, f.g, f.alphaName);
    const std::vector<ClaimedTangentialVelocity> tvClaims = claimTangentialVelocity(UData, patches, caseDir);
    // interfaceCompression on alpha, claimed as the waves are: the shared factory does not build it
    const std::vector<std::size_t> icClaims = claimInterfaceCompression(alphaData, patches);
    // ...and a uniformFixedValue over a time table on U, which both loops update at the momentum assembly
    const std::vector<ClaimedUniformFixedValue> ufvClaims =
        claimUniformFixedValueTable(UData, startDir + "/U", patches, [&startDir]()
                                    {
                                        return startTimeOf(startDir);
                                    });
    {
        // fixedMeanOutletInlet on alpha, whose refValue the device loop's alpha hooks update (inter_fixed_mean_cpp.cuh)
        GenericUpdateScope updated(carriesFixedMeanOutletInlet);
        f.alpha1 = buildField<scalar>(alphaData, patches, nC);
    }
    installInterfaceCompression(f.alpha1, icClaims, patches);
    {
        // interstitialInletVelocity's division by the phase fraction, which both loops make at the momentum assembly
        // (updateFromAlphaPatch)
        PressureFamilyScope carried(carriesPhaseConditions,
                                    std::function<scalar()>([&startDir]()
                                    {
                                        return startTimeOf(startDir);
                                    }));
        // ...and fixedShearStress, fluxCorrectedVelocity and pressurePIDControlInletVelocity, whose updates the device
        // loop's U hook makes (inter_velocity_updates_cpp.cuh); the host loop refuses them at its start
        // ...and swirlFanVelocity, whose jump the device loop's U hook forms from p_rgh (InterSwirlFan)
        // ...and the opening baffles, whose open fraction and areas the device loop moves (interBaffleUpdate)
        GenericUpdateScope updated(carriesFixedShearStress | carriesFluxCorrectedVelocity | carriesPressurePIDControl
                                   | carriesSwirlFanVelocity | carriesActiveBaffle);
        f.U = buildField<vector>(UData, patches, nC);
    }
    seedFreestreamValueFraction(f.U.boundary);
    installUniformFixedValueTable(f.U, ufvClaims, patches);
    for (const ClaimedTangentialVelocity& c : tvClaims)
    {
        auto* piov = dynamic_cast<PressureInletOutletVelocityPatchField<vector>*>(f.U.boundary[c.pi].get());
        if (!piov)
        {
            throw std::runtime_error(
                "brae interFoam: patch " + patches[c.pi].name + " claimed a tangentialVelocity and was "
                "not built as pressureInletOutletVelocity.");
        }
        piov->setTangentialVelocity(c.tv);
        // tests/interfoam_dtchullmoving_vs_openfoam.sh's controls: which half of the patch field the gate
        // witnesses, the stored inflow value or snGrad
        if (const char* ctl = std::getenv("BRAE_CONTROL_PIOV_TV"))
        {
            const std::string mode(ctl);
            if (mode != "value" && mode != "sngrad")
            {
                throw std::runtime_error(
                    "brae interFoam: BRAE_CONTROL_PIOV_TV is `" + mode + "`; it takes `value` or `sngrad`.");
            }
            std::printf("brae interFoam: CONTROL MODE BRAE_CONTROL_PIOV_TV=%s on patch %s\n",
                        mode.c_str(), patches[c.pi].name.c_str());
            piov->setTangentialControl(mode == "value", mode == "sngrad");
        }
    }
    f.movingWallVelocityPatch.assign(patches.size(), 0);
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        const PatchFieldData<vector>* entry = findPatchEntry(UData, patches[pi]);
        if (entry && entry->type == "movingWallVelocity")
        {
            f.movingWallVelocityPatch[pi] = 1;
        }
    }
