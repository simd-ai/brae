// inter_device_bc_u_support.H -- the U hook's state and helpers
//
// PART OF runInterFoamDevice (inter_driver_device.cu), INCLUDED IN PLACE inside it; not a standalone header.
// The U hook's state and helpers: which device boundary it last built whole, the empty-patch plan and the record
// of a whole build made outside the hook, U down to the host in one block, the empty patches' host values and their
// bitwise check, fixedShearStress's and pressurePIDControlInletVelocity's setup, nuEff on U's patches.
//
// These lines were cut verbatim from inter_driver_device.cu by tools/split/split_interfoam_bc.py. They compile in the
// enclosing function's scope, read and write its locals, and the names they declare stay in scope after the
// #include. A change here is a change to that function; tools/split/check_tu_identity.py compares the
// translation unit with an unsplit one.
//
// ---- inter_driver_device.cu, verbatim ----
    // which device boundary object updateUBoundary last built whole, and on which addressing
    const DeviceVectorBoundary* uBoundaryBuiltIn = nullptr;
    DeviceVectorBoundaryShape uBoundaryBuiltShape;
    unsigned long long uBoundaryBuiltEpoch = 0;
    unsigned long long uBoundaryBuiltAddressing = 0;
    // AN `empty` PATCH'S ENTRIES STAY ON THE GPU. brae's empty patch mirrors its cells, the kernels read its
    // entries, and on a 2-D mesh the two empty patches hold two faces a cell: the hook built their key, their
    // state and their values on the host and uploaded them at every call. Now the key leaves them out (they
    // change only with the mesh: meshGeometryEpoch and the addressing say when), the state refresh and the
    // values go up for the other patches only, run by run, and the empty faces are mirrored from the device's
    // own U by a kernel at the calls where the host patch evaluates -- every call but the assembly's, where
    // OpenFOAM's patches keep their stored values and so do these. MEASURED on waveMakerPiston refined to
    // 896,000 cells, ms a step: the key 29, the state refresh 58 and the values 22 before.
    // BRAE_CONTROL_U_EMPTY_FROM_HOST=1 builds and uploads them on the host as before -- the identity gate's
    // other arm; BRAE_CONTROL_U_EMPTY_NO_MIRROR=1 skips the kernel -- its control.
    const bool uEmptyFromHost = std::getenv("BRAE_CONTROL_U_EMPTY_FROM_HOST") != nullptr;
    const bool uEmptyNoMirror = std::getenv("BRAE_CONTROL_U_EMPTY_NO_MIRROR") != nullptr;
    // where the patches that are not empty sit in the boundary's numbering, and whether the empty faces stay on
    // the device: when there are any and the boundary is in the device mesh's numbering. One reading, for the
    // hook and for whoever builds the boundary whole outside it.
    struct UBoundaryPlan
    {
        std::vector<DeviceBoundaryRange> ranges;
        std::size_t nBndAll = 0;
        std::size_t nHostFaces = 0;
        bool emptyOnDevice = false;
    };
    auto uBoundaryPlan = [&]()
    {
        UBoundaryPlan plan;
        plan.ranges = deviceNonEmptyBoundaryRanges(fvp, plan.nBndAll);
        for (const DeviceBoundaryRange& r : plan.ranges)
        {
            plan.nHostFaces += r.n;
        }
        plan.emptyOnDevice = !uEmptyFromHost && plan.nHostFaces < plan.nBndAll
                          && plan.nBndAll == static_cast<std::size_t>(dm.nBndFaces);
        return plan;
    };
    // A WHOLE BUILD MADE OUTSIDE THE HOOK IS THE HOOK'S. After a mesh move (and after a refinement) this loop
    // builds U's device boundary whole from the new geometry -- and the momentum hook, at its first call after
    // it, found its key changed and built the same boundary whole again, from the same geometry and the same
    // patches. The first build is now recorded as the hook's (its key, the geometry count, the addressing), and
    // the hook refreshes the state on it, which is all that can have moved in between. MEASURED on
    // waveMakerPiston refined to 896,000 cells: each whole build 44 ms, two a step.
    // BRAE_CONTROL_U_BOUNDARY_REBUILT_IN_HOOK=1 leaves the build unrecorded, as before -- the identity gate's
    // other arm.
    const bool uRebuiltInHook = std::getenv("BRAE_CONTROL_U_BOUNDARY_REBUILT_IN_HOOK") != nullptr;
    // BRAE_CONTROL_U_BOUNDARY_OLD_GEOMETRY=1 is the gate's CONTROL, deliberately wrong: after a mesh move the
    // boundary is NOT built again and is recorded as if it had been, so the hook keeps the old mesh's patch
    // deltas, areas and normals -- what would happen if the record were ever made for a boundary that is not
    // the moved mesh's.
    const bool uOldGeometry = std::getenv("BRAE_CONTROL_U_BOUNDARY_OLD_GEOMETRY") != nullptr;
    if (uOldGeometry)
    {
        std::printf("  *** CONTROL MODE: U's device boundary keeps the geometry it had before each mesh move. "
                    "This run is deliberately wrong. ***\n");
    }
    auto recordUBoundaryBuilt = [&](DeviceVectorBoundary& db)
    {
        if (uRebuiltInHook) return;
        static bool said = false;
        if (!said)
        {
            said = true;
            std::printf("  U boundary: the one built whole after a mesh change is the momentum hook's too; "
                        "BRAE_CONTROL_U_BOUNDARY_REBUILT_IN_HOOK=1 builds it again there\n");
        }
        uBoundaryBuiltIn = &db;
        uBoundaryBuiltShape = deviceVectorBoundaryShape(f.U, fvp, g, uBoundaryPlan().emptyOnDevice);
        uBoundaryBuiltEpoch = meshGeometryEpoch;
        uBoundaryBuiltAddressing = dm.addressingId;
    };
    // BRAE_CONTROL_U_EMPTY_CHECK=1: at every call the host builds every face's state and values as it used to,
    // and one bit's difference from what the device now holds stops the run and names the entry -- the gate's
    // oracle. The WRITTEN FILES cannot be it: the kernels multiply an empty face's entries by zero, so a run
    // with the mirror skipped writes the same bytes (measured on weirOverflow, waveMakerPiston, capillaryRise).
    const bool uEmptyCheck = std::getenv("BRAE_CONTROL_U_EMPTY_CHECK") != nullptr;
    DeviceBuffer<scalar> uValuesStage;
    // U DOWN TO THE HOST AS ONE BLOCK. The hook brought the three components down in three copies into three
    // new vectors and then walked the cells to write the host's vectors; the device now lays x, y and z of a
    // cell side by side (interleaveVectorKernel) and one copy lands in the host field's own storage.
    // MEASURED 2026-10-06, the row in ms a step: streamFunction (160,000 cells) 0.8 -> 0.3, stokesII 0.2 -> 0.1.
    // BRAE_CONTROL_U_DOWN_BY_COMPONENT=1 is the three copies and the walk -- the identity gate's other arm.
    static_assert(sizeof(vector) == 3*sizeof(scalar), "a vector is three scalars side by side");
    const bool uDownByComponent = std::getenv("BRAE_CONTROL_U_DOWN_BY_COMPONENT") != nullptr;
    DeviceBuffer<scalar> uDownStage;
    auto uDown = [&](
        const DeviceBuffer<scalar>& ux,
        const DeviceBuffer<scalar>& uy,
        const DeviceBuffer<scalar>& uz)
    {
        if (uDownByComponent || f.U.internal.size() != static_cast<std::size_t>(nC))
        {
            std::vector<scalar> x, y, z;
            ux.copyTo(x);
            uy.copyTo(y);
            uz.copyTo(z);
            f.U.internal.resize(static_cast<std::size_t>(nC));
            for (label c = 0; c < nC; ++c)
            {
                f.U.internal[c] = vector{x[c], y[c], z[c]};
            }
            return;
        }
        uDownStage.resize(3*static_cast<std::size_t>(nC));
        interleaveVectorKernel<<<(nC + 255)/256, 256, 0, cudaStreamPerThread>>>(
            nC,
            ux.data(),
            uy.data(),
            uz.data(),
            uDownStage.data());
        cudaCheck(cudaGetLastError(), "interleaveVectorKernel");
        cudaCheck(cudaMemcpy(f.U.internal.data(), uDownStage.data(), 3*static_cast<std::size_t>(nC)*sizeof(scalar),
                             cudaMemcpyDeviceToHost), "U down to the host field");
    };
    // THE HOST LEAVES U'S EMPTY PATCHES WHERE THE DEVICE MIRRORS THEM. EmptyPatchField::evaluate copies each
    // face's cell, two faces a cell on a 2-D mesh, and the hook evaluated them at two of its three calls a step
    // for values the device boundary no longer takes from the host. So the hook evaluates the other patches
    // only (evaluateBoundaryWhere) and marks the host's copies stale; a reader of them calls uEmptyCurrent
    // first, which evaluates them from the host's cells as they stand: the whole build of the device boundary,
    // the whole values out, U.oldTime's host snapshot at a refinement and the closure's grad(U) cache.
    // MEASURED 2026-10-06, the evaluate's row in ms a step: streamFunction 0.7 -> 0.1; with the one block down,
    // the step 24.8 -> 23.4 there, stokesV 10.2 -> 9.8, stokesI 8.4 -> 8.1, stokesII 7.1 -> 6.8. The poison
    // found no reader that does not ask: 42 tutorials without a write and 42 with one every ten steps (118
    // directories, none holding a NaN).
    // BRAE_CONTROL_U_EMPTY_HOST_EVALUATES=1 evaluates them at every call, as before -- the identity gate's
    // other arm (the bitwise check does too: it compares with what the host builds).
    // BRAE_CONTROL_U_EMPTY_POISON=1 writes NaN over the copies the hook leaves, so that a reader that does not
    // ask first carries it into the run -- how the list above was drawn up, and the gate's proof of it.
    const bool uEmptyHostEvaluates = std::getenv("BRAE_CONTROL_U_EMPTY_HOST_EVALUATES") != nullptr;
    const bool uEmptyPoison = std::getenv("BRAE_CONTROL_U_EMPTY_POISON") != nullptr;
    // BRAE_CONTROL_U_EMPTY_NOT_ASKED=1 is the poison's CONTROL, deliberately wrong: uEmptyCurrent does nothing
    const bool uEmptyNotAsked = std::getenv("BRAE_CONTROL_U_EMPTY_NOT_ASKED") != nullptr;
    bool uEmptyStale = false;
    auto uEmptyCurrent = [&]()
    {
        if (!uEmptyStale || uEmptyNotAsked) return;
        f.U.evaluateBoundaryWhere(emptyPatch);
        uEmptyStale = false;
    };
    // the mesh the last evaluated call mirrored the empty patches' values on (see the hook's values out)
    unsigned long long uMirroredOnAddressing = 0;
    bool uMirroredOnce = false;
    auto sameOnDevice = [](
        const char* what,
        int k,
        const DeviceBuffer<scalar>& d,
        const std::vector<scalar>& h)
    {
        std::vector<scalar> got;
        d.copyTo(got);
        if (got.size() == h.size() && (h.empty() || std::memcmp(got.data(), h.data(), h.size()*sizeof(scalar)) == 0))
        {
            return;
        }
        std::size_t at = 0;
        while (at < got.size() && at < h.size() && std::memcmp(&got[at], &h[at], sizeof(scalar)) == 0)
        {
            ++at;
        }
        char line[200];
        std::snprintf(line, sizeof(line), "%s, component %d, boundary face %zu of %zu (host %zu): the device holds "
                      "%.17g, the host builds %.17g", what, k, at, got.size(), h.size(),
                      at < got.size() ? got[at] : 0.0, at < h.size() ? h[at] : 0.0);
        throw std::runtime_error(std::string("brae interFoam: U's boundary kept on the GPU is not the host's: ")
                                 + line);
    };
    // fixedShearStress, fluxCorrectedVelocity, pressureInletOutletParSlipVelocity and pressurePIDControlInletVelocity on
    // U (inter_velocity_updates_cpp.cuh). fluxCorrectedVelocity's value is the flux's normal velocity where its
    // coefficients are zeroGradient's, and the device closure takes U's patch values for its grad(U) from those
    // coefficients (deviceBCValue on dbU) where OpenFOAM's closure reads the stored value: refused under it
    const bool velocityShear = hasFixedShearStress(f.U);
    const bool velocityPid = hasPidControl(f.U);
    if (deviceClosure)
    {
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (dynamic_cast<const FluxCorrectedVelocityPatchField*>(f.U.boundary[pi].get()))
            {
                throw std::runtime_error(
                    "brae interFoam: U patch `" + fvp[pi].name + "` is fluxCorrectedVelocity under a turbulence model. "
                    "Its value (fluxCorrectedVelocityFvPatchVectorField.C:94-121) is not what its zeroGradient "
                    "coefficients give, and the device closure's grad(U) takes U's patch values from those "
                    "coefficients; not ported.");
            }
        }
    }
    if (velocityPid)
    {
        startPidControl(f.U, m, g, fvp, static_cast<long>(f.startTimeIndex));
    }
    // p's cells as OpenFOAM's registered p stands at each U update: pEqn.H runs U.correctBoundaryConditions() BEFORE
    // `p == p_rgh + rho*gh`, where the device step has formed the corrector's p before this hook, so the controller reads
    // the p the hook's PREVIOUS call saw -- createFields' p at the first (createFields.H, p_rgh + rho*gh)
    std::vector<scalar> pidP = velocityPid ? f.p : std::vector<scalar>();
    // nuEff on U's patches, the momentum transport's nuEff(patchi): nut_b + the mixture's nu_b
    // (incompressibleTwoPhaseMixture.H:151-154), the device closure's nut where it runs
    auto velocityNuEff = [&]() -> std::vector<std::vector<scalar>>
    {
        std::vector<std::vector<scalar>> nuEffB;
        if (deviceClosure)
        {
            std::vector<std::vector<scalar>> nutB;
            unflatten(dTurb.nutBnd, nutB);
            nuEffB = f.nuBnd;
            for (std::size_t pi = 0; pi < nuEffB.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type) || fvp[pi].type == "empty") continue;
                for (std::size_t i = 0; i < nuEffB[pi].size(); ++i)
                {
                    nuEffB[pi][i] = nutB[pi][i] + f.nuBnd[pi][i];
                }
            }
            return nuEffB;
        }
        std::vector<scalar> nuEff;
        interNuEff(f.turbulence, f.nu, f.nuBnd, nuEff, nuEffB);
        return nuEffB;
    };
