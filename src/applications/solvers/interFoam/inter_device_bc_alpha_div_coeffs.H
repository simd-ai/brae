// inter_device_bc_alpha_div_coeffs.H -- alpha1's fvMatrix updateCoeffs and fvm::div's patch coefficients
//
// PART OF runInterFoamDevice (inter_driver_device.cu), INCLUDED IN PLACE inside it; not a standalone header.
// alpha1's fvMatrix constructor updateCoeffs (fvMatrix.C:396) at the MULESCorr pre-solve (VoF/alphaEqn.H:103-119):
// interfaceCompression's and fixedMean's/fixedMeanOutletInlet's update, and fvm::div's patch coefficients from the
// device's flux (an empty face's by a kernel).
//
// These lines were cut verbatim from inter_driver_device.cu by tools/split/split_interfoam_bc.py. They compile in the
// enclosing function's scope, read and write its locals, and the names they declare stay in scope after the
// #include. A change here is a change to that function; tools/split/check_tu_identity.py compares the
// translation unit with an unsplit one.
//
// ---- inter_driver_device.cu, verbatim ----
    // (the flux of the patches that are not empty, as the divergence hook last brought it down: kept between
    // calls so that an empty patch's list is sized once)
    std::vector<std::vector<scalar>> divFluxBnd;
    H.alpha.divCoeffs =
        [&](const DeviceBuffer<scalar>& a, DeviceBuffer<scalar>& iC, DeviceBuffer<scalar>& bC,
            const DeviceBuffer<scalar>* phiCNBnd)
    {
        interPhase::Nested timed("hook alpha.divCoeffs");
        a.copyTo(f.alpha1.internal);
        // (the coefficients below are the patches' own and read no patch value; the device's array is not this
        // hook's to write, so an empty patch kept on the GPU is not evaluated here either)
        const HooksEmptyPlan ep = hooksEmptyPlan();
        if (ep.kept && !hooksEmptyCheck)
        {
            f.alpha1.evaluateBoundaryWhere(notEmptyPatch);
        }
        else
        {
            f.alpha1.evaluateBoundary();
        }
        // ...and the fvMatrix constructor's updateCoeffs (fvMatrix.C:396), which an interfaceCompression patch
        // remembers: the pre-solve's correctBoundaryConditions (the next alpha.updateBoundary) keeps the value
        // from these cells. Its value here is unchanged -- the evaluate above has just taken the same cells.
        updateInterfaceCompression(f.alpha1);
        // ...and fixedMean's and fixedMeanOutletInlet's, which remember it the same way (inter_fixed_mean_cpp.cuh)
        updateFixedMeanAlpha(f.alpha1);
        // fvm::div's PATCH coefficients alone (fvm.cuh, the uncoupled branch): the patch flux times the field's
        // valueInternal/BoundaryCoeffs, for the uncoupled patches in the device's boundary order -- every one of
        // them, or the ones that are not empty
        const auto patchCoeffs = [&](
            const std::vector<std::vector<scalar>>& flux,
            bool skipEmpty,
            std::vector<scalar>& i2,
            std::vector<scalar>& b2)
        {
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                if (skipEmpty && fvp[pi].type == "empty") continue;
                if (pi >= flux.size() || flux[pi].size() != static_cast<std::size_t>(fvp[pi].size))
                {
                    throw std::runtime_error("brae: the alpha divergence hook has no flux on patch '" + fvp[pi].name
                                             + "' of its size; fvm::div's patch coefficients are that flux's");
                }
                const std::vector<scalar> vIC = f.alpha1.boundary[pi]->valueInternalCoeffs();
                const std::vector<scalar> vBC = f.alpha1.boundary[pi]->valueBoundaryCoeffs();
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    const scalar pf = flux[pi][static_cast<std::size_t>(i)];
                    i2.push_back(pf * vIC[static_cast<std::size_t>(i)]);
                    b2.push_back((-pf) * vBC[static_cast<std::size_t>(i)]);
                }
            }
        };
        static const bool fluxDivCheck = std::getenv("BRAE_CONTROL_FLUX_DIVCOEFFS_CHECK") != nullptr;
        // WITH AN EMPTY PATCH'S ENTRIES KEPT ON THE GPU (hooksEmptyPlan): the other patches' flux comes down run
        // by run, their coefficients go up run by run, and an empty face's two are written by a kernel from the
        // device's own flux. Every face's flux came down, was multiplied here by push_back and went up: MEASURED
        // on damBreak refined to 580,608 cells (1,161,216 of its boundary faces empty), 6.3 ms a call.
        if (ep.kept && !fluxEmptyFromHost && !fluxDivFromHostCopy && !fluxDivCheck)
        {
            const DeviceBuffer<scalar>& fluxDev = phiCNBnd ? *phiCNBnd : dPhiB;
            unflatten(fluxDev, divFluxBnd, false);
            std::vector<scalar> i2;
            std::vector<scalar> b2;
            i2.reserve(ep.nHostFaces);
            b2.reserve(ep.nHostFaces);
            patchCoeffs(divFluxBnd, true, i2, b2);
            iC.resize(ep.nBndAll);
            bC.resize(ep.nBndAll);
            runsUp(iC.data(), i2, ep, "alpha's divergence coefficients");
            runsUp(bC.data(), b2, ep, "alpha's divergence coefficients");
            const int nB = dm.nBndFaces;
            emptyFacesDivCoeffsKernel<<<(nB + 255)/256, 256>>>(
                nB,
                dm.bndIsEmpty.data(),
                fluxDev.data(),
                scalar(1),
                scalar(0),
                hooksEmptyWrong == "divCoeffs" ? scalar(1) : scalar(0),
                iC.data(),
                bC.data());
            cudaCheck(cudaGetLastError(), "emptyFacesDivCoeffs");
            if (hooksEmptyCheck)
            {
                std::vector<std::vector<scalar>> whole(fvp.size());
                unflatten(fluxDev, whole);
                std::vector<scalar> i2Whole;
                std::vector<scalar> b2Whole;
                patchCoeffs(whole, false, i2Whole, b2Whole);
                hooksHeld("alpha's divergence coefficients, the diagonal's", iC, 0, i2Whole);
                hooksHeld("alpha's divergence coefficients, the source's", bC, 0, b2Whole);
            }
            return;
        }
        // the flux the coefficients are built from: phiCN's patch values under CrankNicolson (a
        // coupled patch keeps the host's -- the device array holds none, and the pre-solve adds the
        // pair's coefficients itself), phi's otherwise
        // ...and EVERY FACE'S, AN EMPTY ONE'S TOO, FROM THE DEVICE: the loop below multiplies an empty face's
        // flux by its patch's coefficients as any other's (EmptyPatchField's are the base's), and the host's
        // copy of an empty patch's flux is stale once the pushes go by runs (pushFlux). The other patches' are
        // the device's as last pushed either way.
        //   BRAE_CONTROL_FLUX_DIVCOEFFS_CHECK=1: the host's copy, pushed whole, is taken as well and compared
        //     with the device's, bitwise, on every face
        std::vector<std::vector<scalar>> fluxBnd = f.phi.boundary;
        if (phiCNBnd)
        {
            unflatten(*phiCNBnd, fluxBnd);
        }
        else if (!fluxEmptyFromHost && !fluxDivFromHostCopy)
        {
            unflatten(dPhiB, fluxBnd);
        }
        if (fluxDivCheck && !phiCNBnd)
        {
            pushFlux(false, true);
            static long compared = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                const std::vector<scalar>& h = f.phi.boundary[pi];
                const std::vector<scalar>& d = fluxBnd[pi];
                if (h.size() != d.size()
                 || (!h.empty() && std::memcmp(h.data(), d.data(), h.size()*sizeof(scalar)) != 0))
                {
                    throw std::runtime_error(
                        "brae interFoam: BRAE_CONTROL_FLUX_DIVCOEFFS_CHECK: the flux alpha's divergence hook "
                        "takes from the device is not the host's whole push on patch `" + fvp[pi].name + "`.");
                }
                compared += static_cast<long>(h.size());
            }
            static long calls = 0;
            static scalar largestOnEmpty = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (fvp[pi].type != "empty") continue;
                for (const scalar v : fluxBnd[pi])
                {
                    largestOnEmpty = std::max(largestOnEmpty, std::abs(v));
                }
            }
            ++calls;
            long decade = 1;
            while (decade*10 <= calls)
            {
                decade *= 10;
            }
            if (calls == decade)
            {
                std::printf("  flux divCoeffs check: %ld calls, %ld faces' flux the host's whole push, bitwise; the "
                            "largest on an empty face %.3e\n", calls, compared, (double)largestOnEmpty);
            }
        }
        // Nothing here reads the internal faces, so the whole-mesh assembly this was is not built -- MEASURED on
        // RAS/DTCHull: 9.9 ms a call with it.
        // The device's boundary arrays hold the UNCOUPLED patches only, as its mesh does
        // (device_mesh.cuh:41-44): a coupled patch's coefficients are the interface's, and the alpha
        // pre-solve adds those itself from the pair. Flattening every patch here made the array longer
        // than the device's boundary-face count and the pre-solve refused it by size.
        std::vector<scalar> i2;
        std::vector<scalar> b2;
        patchCoeffs(fluxBnd, false, i2, b2);
        iC.copyFrom(i2);
        bC.copyFrom(b2);
    };
