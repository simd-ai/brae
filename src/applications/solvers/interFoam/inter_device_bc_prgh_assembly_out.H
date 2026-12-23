// inter_device_bc_prgh_assembly_out.H -- p_rgh's assembly: the laplacian's patch coefficients up
//
// PART OF runInterFoamDevice (inter_driver_device.cu), INCLUDED IN PLACE inside it; not a standalone header.
// The rest of p_rgh's assembly hook: fvm::laplacian's patch coefficients from the patches' gradient
// coefficients, up a run at a time (an empty face's by a kernel), the bitwise check, and p_rgh's jump on the pair.
//
// These lines were cut verbatim from inter_driver_device.cu by tools/split/split_interfoam_bc.py. They compile in the
// enclosing function's scope, read and write its locals, and the names they declare stay in scope after the
// #include. A change here is a change to that function; tools/split/check_tu_identity.py compares the
// translation unit with an unsplit one.
//
// ---- inter_driver_device.cu, verbatim ----
        // fvm::laplacian's PATCH coefficients alone (fvm.cuh, the uncoupled branch): gamma*magSf times the
        // patch field's gradient coefficients. The pair's are the interface's, and nothing here reads the
        // internal faces, so the whole-mesh assembly this was is not built.
        hookPart.emplace("p hook: the laplacian's patch coefficients (host)");
        // ...a patch at a time, each to its own run of the device arrays; the empty patches' runs by the kernel
        iC.resize(nBnd);
        bC.resize(nBnd);
        if (static_cast<std::size_t>(dm.nBndFaces) != nBnd)
        {
            throw std::runtime_error("brae interFoam (device): pressureCoeffs: the device mesh has "
                                     + std::to_string(dm.nBndFaces) + " boundary faces and rAUf's array "
                                     + std::to_string(nBnd) + ".");
        }
        if (!pEmptyFromHost && nBnd > 0)
        {
            const int nB = dm.nBndFaces;
            emptyPressureCoeffsKernel<<<(nB + 255)/256, 256, 0, cudaStreamPerThread>>>(
                nB,
                dm.bndIsEmpty.data(),
                iC.data(),
                bC.data(),
                pEmptyCoeffsWrong ? scalar(1) : scalar(0));
            cudaCheck(cudaGetLastError(), "emptyPressureCoeffsKernel");
            cudaCheck(cudaStreamSynchronize(cudaStreamPerThread), "emptyPressureCoeffsKernel sync");
        }
        // a run's coefficients built into one list and up in two copies
        for (const HostRun& r : runs)
        {
            std::vector<scalar> i2(r.n);
            std::vector<scalar> b2(r.n);
            std::size_t o = 0;
            for (const std::size_t pi : r.patches)
            {
                const std::size_t n = static_cast<std::size_t>(fvp[pi].size);
                const std::vector<scalar> gIC = f.p_rgh.boundary[pi]->gradientInternalCoeffs();
                const std::vector<scalar> gBC = f.p_rgh.boundary[pi]->gradientBoundaryCoeffs();
                for (std::size_t i = 0; i < n; ++i)
                {
                    const scalar pGamma = rfB[pi][i]
                                        * g.magSf()[static_cast<std::size_t>(fvp[pi].start) + i];
                    const std::size_t k = pRunShifted ? (o + i + 1) % r.n : o + i;
                    i2[k] = pGamma * gIC[i];
                    b2[k] = (-pGamma) * gBC[i];
                }
                o += n;
            }
            hookPart.emplace("p hook: the coefficients and the jump up");
            cudaCheck(cudaMemcpy(iC.data() + r.at, i2.data(), r.n*sizeof(scalar), cudaMemcpyHostToDevice),
                      "pressureCoeffs internal coefficients of a run");
            cudaCheck(cudaMemcpy(bC.data() + r.at, b2.data(), r.n*sizeof(scalar), cudaMemcpyHostToDevice),
                      "pressureCoeffs boundary coefficients of a run");
            hookPart.emplace("p hook: the laplacian's patch coefficients (host)");
        }
        if (pPatchCopies)
        {
            std::vector<scalar> i2, b2;
            std::size_t at = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;   // the pair's are the interface's
                const std::size_t n = static_cast<std::size_t>(fvp[pi].size);
                if (hostsPatch(pi))
                {
                    const std::vector<scalar> gIC = f.p_rgh.boundary[pi]->gradientInternalCoeffs();
                    const std::vector<scalar> gBC = f.p_rgh.boundary[pi]->gradientBoundaryCoeffs();
                    i2.resize(n);
                    b2.resize(n);
                    for (std::size_t i = 0; i < n; ++i)
                    {
                        const scalar pGamma = rfB[pi][i]
                                            * g.magSf()[static_cast<std::size_t>(fvp[pi].start) + i];
                        i2[i] = pGamma * gIC[i];
                        b2[i] = (-pGamma) * gBC[i];
                    }
                    hookPart.emplace("p hook: the coefficients and the jump up");
                    cudaCheck(cudaMemcpy(iC.data() + at, i2.data(), n*sizeof(scalar), cudaMemcpyHostToDevice),
                              "pressureCoeffs internal coefficients of a patch");
                    cudaCheck(cudaMemcpy(bC.data() + at, b2.data(), n*sizeof(scalar), cudaMemcpyHostToDevice),
                              "pressureCoeffs boundary coefficients of a patch");
                    hookPart.emplace("p hook: the laplacian's patch coefficients (host)");
                }
                at += n;
            }
        }
        if (pEmptyCheck && !pEmptyFromHost)
        {
            // every face's entry as the host builds it -- an empty patch's too -- against the device's arrays
            std::vector<scalar> rAll(nBnd);
            cudaCheck(cudaMemcpy(rAll.data(), rAUfAll.data() + nIf, nBnd*sizeof(scalar), cudaMemcpyDeviceToHost),
                      "pressureCoeffs check rAUf");
            std::vector<scalar> wantI, wantB, haveI, haveB;
            std::size_t at = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                const std::vector<scalar> gIC = f.p_rgh.boundary[pi]->gradientInternalCoeffs();
                const std::vector<scalar> gBC = f.p_rgh.boundary[pi]->gradientBoundaryCoeffs();
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    const scalar pGamma = rAll[at + static_cast<std::size_t>(i)]
                                        * g.magSf()[static_cast<std::size_t>(fvp[pi].start + i)];
                    wantI.push_back(pGamma * gIC[static_cast<std::size_t>(i)]);
                    wantB.push_back((-pGamma) * gBC[static_cast<std::size_t>(i)]);
                }
                at += static_cast<std::size_t>(fvp[pi].size);
            }
            iC.copyTo(haveI);
            bC.copyTo(haveB);
            for (std::size_t b = 0; b < nBnd; ++b)
            {
                if (std::memcmp(&wantI[b], &haveI[b], sizeof(scalar)) != 0
                 || std::memcmp(&wantB[b], &haveB[b], sizeof(scalar)) != 0)
                {
                    char buf[320];
                    std::snprintf(buf, sizeof(buf),
                                  "brae interFoam (device): BRAE_CONTROL_PRESSURE_EMPTY_CHECK: boundary face %zu's "
                                  "laplacian coefficients are (%.17g, %.17g) on the device and (%.17g, %.17g) as "
                                  "the host builds them.", b, haveI[b], haveB[b], wantI[b], wantB[b]);
                    throw std::runtime_error(buf);
                }
            }
        }
        hookPart.emplace("p hook: the coefficients and the jump up");

        // p_rgh's JUMP on the pair, as the updates above have just left it. porousBafflePressure
        // recomputes it in updateCoeffs from THIS assembly's flux and viscosity, so it is taken here
        // and not once at the start. The value a patch returns is already signed -- the owner's on
        // the owner side and its negative on the other (fixedJumpFvPatchField::jump, and
        // fv_patch_field.cuh's setOwnerJump) -- which is the sign the matrix wants.
        std::vector<scalar> jf;
        bool anyJump = false;
        for (const CyclicInterface& c : cyclics)
        {
            const std::size_t pj = static_cast<std::size_t>(c.patch);
            const std::vector<scalar>* j = f.p_rgh.boundary[pj]->coupledJump();
            if (j && !j->empty())
            {
                anyJump = true;
            }
            for (std::size_t i = 0; i < c.faceCells.size(); ++i)
            {
                jf.push_back((j && i < j->size()) ? (*j)[i] : scalar(0));
            }
        }
        if (anyJump)
        {
            cycJump.copyFrom(jf);
        }
        else
        {
            cycJump.resize(0);        // no jump on this pair: the kernels take the plain neighbour
        }
