// inter_device_bc_prgh_evaluate.H -- p_rgh's stored values, adjustPhi, p_rgh.correctBoundaryConditions()
//
// PART OF runInterFoamDevice (inter_driver_device.cu), INCLUDED IN PLACE inside it; not a standalone header.
// p_rgh's stored patch values for the corrected laplacian's grad(p_rgh) (H.pressure.boundaryValues), adjustPhi
// (pEqn.H:24, H.pressure.adjustPhi), and p_rgh.correctBoundaryConditions() after the solve (pEqn.H:50, in
// fvMatrix::solve; H.pressure.updateBoundary), the coded patches' evaluate in it.
//
// These lines were cut verbatim from inter_driver_device.cu by tools/split/split_interfoam_bc.py. They compile in the
// enclosing function's scope, read and write its locals, and the names they declare stay in scope after the
// #include. A change here is a change to that function; tools/split/check_tu_identity.py compares the
// translation unit with an unsplit one.
//
// ---- inter_driver_device.cu, verbatim ----
    // p_rgh's stored patch values, for the corrected laplacian's grad(p_rgh): what the host's
    // gradOf(p_rgh) reads, after pressureCoeffs has run the patches' updates
    H.pressure.boundaryValues = [&](const DeviceBuffer<scalar>& pr, DeviceBuffer<scalar>& bval)
    {
        interPhase::Nested timed("hook pressure.boundaryValues");
        if (pEmptyFromHost)
        {
            std::vector<scalar> flat;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                const std::vector<scalar>& v = f.p_rgh.boundary[pi]->value();
                flat.insert(flat.end(), v.begin(), v.end());
            }
            bval.copyFrom(flat);
            return;
        }
        // an empty patch's entries are its cells' values (EmptyPatchField::evaluate): taken from the device's
        // own p_rgh; every other patch's stored values go up to their run
        const int nB = dm.nBndFaces;
        bval.resize(static_cast<std::size_t>(nB));
        if (nB > 0)
        {
            mirrorEmptyScalarKernel<<<(nB + 255)/256, 256, 0, cudaStreamPerThread>>>(
                nB,
                dm.bndIsEmpty.data(),
                dm.bndCell.data(),
                pr.data(),
                bval.data(),
                pEmptyNoMirror ? 0 : 1);
            cudaCheck(cudaGetLastError(), "mirrorEmptyScalarKernel");
            cudaCheck(cudaStreamSynchronize(cudaStreamPerThread), "mirrorEmptyScalarKernel sync");
        }
        if (!pPatchCopies)
        {
            // a run's stored values gathered into one list and up in one copy (pressureHostRuns)
            std::vector<scalar> vRun;
            for (const HostRun& r : pressureHostRuns())
            {
                vRun.clear();
                vRun.reserve(r.n);
                for (const std::size_t pi : r.patches)
                {
                    const std::vector<scalar>& v = f.p_rgh.boundary[pi]->value();
                    if (v.size() != static_cast<std::size_t>(fvp[pi].size))
                    {
                        throw std::runtime_error(
                            "brae interFoam (device): boundaryValues: p_rgh patch `" + fvp[pi].name + "` holds "
                            + std::to_string(v.size()) + " values for " + std::to_string(fvp[pi].size) + " faces.");
                    }
                    vRun.insert(vRun.end(), v.begin(), v.end());
                }
                cudaCheck(cudaMemcpy(bval.data() + r.at, vRun.data(), r.n*sizeof(scalar), cudaMemcpyHostToDevice),
                          "boundaryValues of a run");
            }
        }
        std::size_t at = 0;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type)) continue;
            const std::size_t n = static_cast<std::size_t>(fvp[pi].size);
            if (pPatchCopies && n > 0 && fvp[pi].type != "empty")
            {
                const std::vector<scalar>& v = f.p_rgh.boundary[pi]->value();
                cudaCheck(cudaMemcpy(bval.data() + at, v.data(), n*sizeof(scalar), cudaMemcpyHostToDevice),
                          "boundaryValues of a patch");
            }
            at += n;
        }
        if (pEmptyCheck)
        {
            // the oracle: every patch's values as the host holds them, an empty patch's as
            // EmptyPatchField::evaluate gives them from the p_rgh the kernel was handed
            std::vector<scalar> cells, have, want;
            pr.copyTo(cells);
            bval.copyTo(have);
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                if (fvp[pi].type == "empty")
                {
                    for (label i = 0; i < fvp[pi].size; ++i)
                    {
                        want.push_back(cells[static_cast<std::size_t>(fvp[pi].faceCells[i])]);
                    }
                    continue;
                }
                const std::vector<scalar>& v = f.p_rgh.boundary[pi]->value();
                want.insert(want.end(), v.begin(), v.end());
            }
            for (std::size_t b = 0; b < want.size(); ++b)
            {
                if (b >= have.size() || std::memcmp(&want[b], &have[b], sizeof(scalar)) != 0)
                {
                    char buf[320];
                    std::snprintf(buf, sizeof(buf),
                                  "brae interFoam (device): BRAE_CONTROL_PRESSURE_EMPTY_CHECK: boundary face %zu's "
                                  "stored p_rgh is %.17g on the device and %.17g as the host holds it.",
                                  b, b < have.size() ? have[b] : 0.0, want[b]);
                    throw std::runtime_error(buf);
                }
            }
        }
    };
    // adjustPhi(phiHbyA, U, p_rgh) through the host's own function, on the boundary flux the device
    // step hands over: U's patch TYPES decide which faces are adjustable (adjustPhi reads no U values),
    // and those live on the host. Coupled patches are not in the device array and stay empty here, which
    // adjustPhi.C:57 skips anyway.
    H.pressure.adjustPhi = [&](const DeviceBuffer<scalar>& phiHI, DeviceBuffer<scalar>& phiHB)
    {
        SurfaceScalarField ph;
        phiHI.copyTo(ph.internal);
        unflatten(phiHB, ph.boundary);
        cpu::interFoam::adjustPhi(ph, f.U, true, fvp);
        phiHB.copyFrom(flattenPatches(ph.boundary, fvp));
    };
    H.pressure.updateBoundary = [&](const DeviceBuffer<scalar>& pr)
    {
        interPhase::Nested timed("hook pressure.updateBoundary");
        std::optional<interPhase::Nested> hookPart;
        hookPart.emplace("p hook: p_rgh down to the host field");
        pr.copyTo(f.p_rgh.internal);
        // p_rgh's pair holds its file `value` no longer: a swirlFanVelocity reads the evaluate from here on
        swirlPStartPending = false;
        hookPart.emplace("p hook: p_rgh's patches evaluated (host)");
        // the coded p_rgh patches' evaluate in the solve's p_rgh.correctBoundaryConditions() (inter_coded_bc_cpp.cuh)
        coded.prghEvaluate(stepTime, stepDeltaT);
        if (pEmptyFromHost)
        {
            f.p_rgh.evaluateBoundary();
        }
        else
        {
            // an empty patch's stored values are its cells' -- the device takes them from the cells where it
            // reads them (boundaryValues above), and nothing on the host reads them between two writes
            f.p_rgh.evaluateBoundaryWhere(
                [&](std::size_t pi)
                {
                    return fvp[pi].type != "empty";
                });
        }
    };
