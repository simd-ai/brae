// inter_device_bc_swirl_pairs.H -- swirlFanVelocity's pairs and the file's jump
//
// PART OF runInterFoamDevice (inter_driver_device.cu), INCLUDED IN PLACE inside it; not a standalone header.
// swirlFanVelocity on U: the pairs, and the device pair's U jump from the owner's file `jump`, read until U's first
// updateCoeffs at the first momentum assembly.
//
// These lines were cut verbatim from inter_driver_device.cu by tools/split/split_interfoam_bc.py. They compile in the
// enclosing function's scope, read and write its locals, and the names they declare stay in scope after the
// #include. A change here is a change to that function; tools/split/check_tu_identity.py compares the
// translation unit with an unsplit one.
//
// ---- inter_driver_device.cu, verbatim ----
    // swirlFanVelocity on U: the pairs, and the device pair's U jump from the owner's file `jump` (fixedJumpFvPatchField.C:
    // 83-88), which fvc::grad(U) reads until U's first updateCoeffs at the first momentum assembly
    swirlPairs = buildInterSwirlPairs(f, cyclics, dCyc, fvp);
    if (!swirlPairs.empty())
    {
        for (int k = 0; k < 3; ++k)
        {
            dCyc.uJump[k] = DeviceBuffer<scalar>(static_cast<std::size_t>(dCyc.n));
        }
        dCyc.uJumpOn = true;
        std::vector<std::vector<vector>> fileJumps;
        for (const InterSwirlPair& s : swirlPairs)
        {
            const std::vector<vector>* j = f.U.boundary[s.ownPatch]->coupledJump();
            fileJumps.push_back(j ? *j : std::vector<vector>(static_cast<std::size_t>(s.n), vector{0, 0, 0}));
        }
        uploadInterSwirlJump(swirlPairs, fileJumps, dCyc);
        swirlCyc = &dCyc;
        if (std::getenv("BRAE_CONTROL_SWIRL_JUMP_IGNORED") != nullptr)
        {
            std::printf("  *** CONTROL MODE (BRAE_CONTROL_SWIRL_JUMP_IGNORED): swirlFanVelocity's jump is never formed, "
                        "the file's held. This run is deliberately wrong. ***\n");
        }
    }
