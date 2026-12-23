// inter_device_bc_prgh_support.H -- the pressure hooks' switches and host runs
//
// PART OF runInterFoamDevice (inter_driver_device.cu), INCLUDED IN PLACE inside it; not a standalone header.
// The pressure hooks' switches and the runs of the device's boundary arrays the host's p_rgh patches are
// copied in.
//
// These lines were cut verbatim from inter_driver_device.cu by tools/split/split_interfoam_bc.py. They compile in the
// enclosing function's scope, read and write its locals, and the names they declare stay in scope after the
// #include. A change here is a change to that function; tools/split/check_tu_identity.py compares the
// translation unit with an unsplit one.
//
// ---- inter_driver_device.cu, verbatim ----
    // the pressure hooks' switches (the comment in pressureCoeffs says what each does)
    static const bool pEmptyFromHost = std::getenv("BRAE_CONTROL_PRESSURE_EMPTY_FROM_HOST") != nullptr;
    static const bool pEmptyCheck = std::getenv("BRAE_CONTROL_PRESSURE_EMPTY_CHECK") != nullptr;
    static const bool pEmptyCoeffsWrong = std::getenv("BRAE_CONTROL_PRESSURE_EMPTY_COEFFS_WRONG") != nullptr;
    static const bool pEmptyNoMirror = std::getenv("BRAE_CONTROL_PRESSURE_EMPTY_NO_MIRROR") != nullptr;
    // THE HOST'S PATCHES GO DOWN AND UP A RUN AT A TIME. The hooks below copied each patch's faces between the
    // device's boundary arrays and the host on their own -- two copies down and two up a patch in pressureCoeffs,
    // one up in boundaryValues -- and a copy is a synchronous call whose cost does not depend on its length.
    // MEASURED on RAS/motorBike, 2026-10-05 (62 patches the host handles, 4,649 boundary faces, six assemblies a
    // step): 1,860 copies a step, 4.1 ms down and 3.4 up in pressureCoeffs and 1.6 in boundaryValues, of a
    // 143 ms step. Patches that follow one another in the device's numbering are ONE range of it: copied once
    // and sliced on the host. An `empty` patch (the GPU's own, see pressureCoeffs) ends a run.
    //   BRAE_CONTROL_PRESSURE_PATCH_COPIES=1   a patch at a time, as before
    //   BRAE_CONTROL_PRESSURE_RUN_SHIFTED=1    a gate's CONTROL, deliberately wrong: a run's coefficients go up
    //                                          one face late
    static const bool pPatchCopies = std::getenv("BRAE_CONTROL_PRESSURE_PATCH_COPIES") != nullptr;
    static const bool pRunShifted = std::getenv("BRAE_CONTROL_PRESSURE_RUN_SHIFTED") != nullptr;
    struct HostRun
    {
        std::size_t at = 0;
        std::size_t n = 0;
        std::vector<std::size_t> patches;
    };
    const auto pressureHostRuns = [&]()
    {
        std::vector<HostRun> runs;
        std::size_t at = 0;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type)) continue;
            const std::size_t n = static_cast<std::size_t>(fvp[pi].size);
            if (n > 0 && (pEmptyFromHost || fvp[pi].type != "empty"))
            {
                if (runs.empty() || runs.back().at + runs.back().n != at)
                {
                    runs.emplace_back();
                    runs.back().at = at;
                }
                runs.back().n += n;
                runs.back().patches.push_back(pi);
            }
            at += n;
        }
        static bool said = false;
        if (!said && !pPatchCopies)
        {
            said = true;
            std::size_t nPatches = 0;
            for (const HostRun& r : runs)
            {
                nPatches += r.patches.size();
            }
            std::printf("  p_rgh boundary: the host's %zu patches are copied as %zu run(s) of the boundary arrays; "
                        "BRAE_CONTROL_PRESSURE_PATCH_COPIES=1 copies a patch at a time\n", nPatches, runs.size());
            if (pRunShifted)
            {
                std::printf("  *** CONTROL MODE: a run's laplacian coefficients go up one face late. This run is "
                            "deliberately wrong. ***\n");
            }
        }
        return runs;
    };
