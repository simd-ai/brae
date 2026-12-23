// inter_device_bc_prgh_assembly_in.H -- p_rgh's assembly: its inputs down
//
// PART OF runInterFoamDevice (inter_driver_device.cu), INCLUDED IN PLACE inside it; not a standalone header.
// The first part of p_rgh's assembly hook (H.pressure.pressureCoeffs): the pair's flux, phiHbyA's and rAUf's
// patch faces down, a run at a time.
//
// These lines were cut verbatim from inter_driver_device.cu by tools/split/split_interfoam_bc.py. They compile in the
// enclosing function's scope, read and write its locals, and the names they declare stay in scope after the
// #include. A change here is a change to that function; tools/split/check_tu_identity.py compares the
// translation unit with an unsplit one.
//
// ---- inter_driver_device.cu, verbatim ----
        hookPart.emplace("p hook: the pair's flux, phiHbyA and rAUf of the boundary down");
        // THE PAIR'S FLUX, as it stands at THIS assembly. porousBafflePressure's jump is built from it
        // below and the host pEqn takes it from the phi the LAST CORRECTOR wrote, so it is refreshed
        // here rather than left to the step's own pushFlux, which runs once per corrector and not once
        // per non-orthogonal pass.
        if (cycPhiForHost && !cyclics.empty())
        {
            std::vector<scalar> pif;
            cycPhiForHost->copyTo(pif);
            std::size_t off = 0;
            for (const CyclicInterface& c : cyclics)
            {
                const std::size_t pj = static_cast<std::size_t>(c.patch);
                const std::size_t n = c.faceCells.size();
                if (pj < f.phi.boundary.size() && off + n <= pif.size())
                {
                    f.phi.boundary[pj].assign(pif.begin() + off, pif.begin() + off + n);
                }
                off += n;
            }
        }
        // ONLY THE BOUNDARY'S rAUf comes down -- the hook reads no internal face -- and rAU's cells only where a
        // coupled patch interpolates them. MEASURED on RAS/DTCHull (845,536 cells, 69,887 boundary faces): the
        // whole of both, and the whole-mesh fvm::laplacian below it, made this hook 34 ms a step.
        // ...AND NOT AN `empty` PATCH'S FACES. A 2-D mesh's two empty patches are a face a cell each: on
        // waveMakerPiston at 896,000 cells 1,792,000 of the 1,796,320 boundary faces. This hook, the stored
        // values below it and the patches' evaluation walked them all on the host at every assembly -- 41 ms a
        // step in the three -- to produce zeros and copies of cell values. Their entries are written on the GPU
        // (emptyPressureCoeffsKernel, mirrorEmptyScalarKernel) and the host handles the other patches' faces,
        // patch by patch.
        //   BRAE_CONTROL_PRESSURE_EMPTY_FROM_HOST=1    every face on the host, as before
        //   BRAE_CONTROL_PRESSURE_EMPTY_CHECK=1        the host builds every face's entry as well and compares
        //   BRAE_CONTROL_PRESSURE_EMPTY_COEFFS_WRONG=1 a gate's CONTROL: the empty faces' coefficients are 1
        //   BRAE_CONTROL_PRESSURE_EMPTY_NO_MIRROR=1    a gate's CONTROL: the empty faces' values are zeroed
        const std::size_t nBnd = rAUfAll.size() - static_cast<std::size_t>(nIf);
        if (!pEmptyFromHost)
        {
            static bool said = false;
            if (!said)
            {
                said = true;
                std::size_t nAllFaces = 0;
                std::size_t nHost = 0;
                for (const DeviceBoundaryRange& r : deviceNonEmptyBoundaryRanges(fvp, nAllFaces))
                {
                    nHost += r.n;
                }
                std::printf("  p_rgh boundary: an empty patch's entries are written on the GPU (%zu of %zu boundary "
                            "faces are the host's); BRAE_CONTROL_PRESSURE_EMPTY_FROM_HOST=1 builds and uploads "
                            "them all\n", nHost, nAllFaces);
            }
        }
        // a patch's own run of the device's boundary arrays, for the patches the host handles
        const auto hostsPatch = [&](std::size_t pi)
        {
            return !isCoupledInterfaceType(fvp[pi].type) && fvp[pi].size > 0
                && (pEmptyFromHost || fvp[pi].type != "empty");
        };
        std::vector<std::vector<scalar>> hBp(fvp.size()), rAp(fvp.size());
        std::vector<scalar> rAUc;
        const std::vector<HostRun> runs = pPatchCopies ? std::vector<HostRun>() : pressureHostRuns();
        {
            std::size_t at = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                const std::size_t n = static_cast<std::size_t>(fvp[pi].size);
                if (pPatchCopies && hostsPatch(pi))
                {
                    hBp[pi].resize(n);
                    rAp[pi].resize(n);
                    cudaCheck(cudaMemcpy(hBp[pi].data(), phiHB.data() + at, n*sizeof(scalar),
                                         cudaMemcpyDeviceToHost), "pressureCoeffs phiHbyA of a patch");
                    cudaCheck(cudaMemcpy(rAp[pi].data(), rAUfAll.data() + nIf + at, n*sizeof(scalar),
                                         cudaMemcpyDeviceToHost), "pressureCoeffs rAUf of a patch");
                }
                at += n;
            }
            if (at != nBnd)
            {
                throw std::runtime_error("brae interFoam (device): pressureCoeffs: the patches hold "
                                         + std::to_string(at) + " boundary faces and rAUf's array "
                                         + std::to_string(nBnd) + ".");
            }
            // a run down in two copies, and each of its patches its own slice of them
            std::vector<scalar> hRun;
            std::vector<scalar> rRun;
            for (const HostRun& r : runs)
            {
                hRun.resize(r.n);
                rRun.resize(r.n);
                cudaCheck(cudaMemcpy(hRun.data(), phiHB.data() + r.at, r.n*sizeof(scalar), cudaMemcpyDeviceToHost),
                          "pressureCoeffs phiHbyA of a run");
                cudaCheck(cudaMemcpy(rRun.data(), rAUfAll.data() + nIf + r.at, r.n*sizeof(scalar),
                                     cudaMemcpyDeviceToHost), "pressureCoeffs rAUf of a run");
                std::ptrdiff_t o = 0;
                for (const std::size_t pi : r.patches)
                {
                    const std::ptrdiff_t n = static_cast<std::ptrdiff_t>(fvp[pi].size);
                    hBp[pi].assign(hRun.begin() + o, hRun.begin() + o + n);
                    rAp[pi].assign(rRun.begin() + o, rRun.begin() + o + n);
                    o += n;
                }
            }
        }
        if (!cyclics.empty())
        {
            rAUCell.copyTo(rAUc);
        }
