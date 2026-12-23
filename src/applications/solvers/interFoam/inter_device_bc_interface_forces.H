// inter_device_bc_interface_forces.H -- the forces hook at the momentum assembly
//
// PART OF runInterFoamDevice (inter_driver_device.cu), INCLUDED IN PLACE inside it; not a standalone header.
// The forces hook (H.interfaceForces), at the momentum assembly ahead of U's updateCoeffs: the opening baffles'
// update, the surface-tension flux, snGrad(rho) and snGrad(p_rgh) with their patch faces (a contact-angle wall's
// only route into the equations; UEqn.H:24-28, pEqn.H:28-34), the mixture's boundary on a coupled pair, nuEff's
// patch values.
//
// These lines were cut verbatim from inter_driver_device.cu by tools/split/split_interfoam_bc.py. They compile in the
// enclosing function's scope, read and write its locals, and the names they declare stay in scope after the
// #include. A change here is a change to that function; tools/split/check_tu_identity.py compares the
// translation unit with an unsplit one.
//
// ---- inter_driver_device.cu, verbatim ----
    H.interfaceForces =
        [&](const DeviceBuffer<scalar>& a, const DeviceBuffer<scalar>& Kd,
            const DeviceBuffer<scalar>& rd, const DeviceBuffer<scalar>& rhoBd,
            DeviceBuffer<scalar>& stf, DeviceBuffer<scalar>& snRho,
            DeviceBuffer<scalar>& nuC, DeviceBuffer<scalar>& nuB, DeviceBuffer<scalar>& snP)
    {
        interPhase::Nested timed("hook interfaceForces");
        // ...and NOT alpha's boundary: alphaEqnSubCycle.H evaluates alpha nowhere after the sub-cycle,
        // and the alpha step's last hook left f.alpha1's patch values as OpenFOAM's stand -- after a
        // relaxed corrector that is an ASSIGNMENT, which an evaluate here overwrote (the host driver
        // dropped the same line, inter_driver_cpp.cu's alphaSubCycle stage). MEASURED on
        // RAS/electrostaticDeposition at step two: 240 variableHeightFlowRate faces 5.1256e-10 from the
        // value OpenFOAM wrote, exactly on its owner cell.
        // THE OPENING BAFFLES' UPDATE, here: UEqn.H's first term, fvm::ddt(rho, U), constructs U's fvMatrix, whose
        // constructor runs U's updateCoeffs (fvMatrix.C:396) and so moves the areas -- after the alpha step and
        // mixture.correct() (interFoam.C), which read the last step's, and before surfaceTensionForce(), snGrad(rho) and
        // snGrad(p_rgh), whose corrected snGrad reads the gradient and so the new ones. This hook forms those three.
        if (baffleUpdate)
        {
            baffleUpdate();
        }
        std::optional<interPhase::Nested> forcesPart;
        forcesPart.emplace("forces hook: alpha, K and rho down");
        a.copyTo(f.alpha1.internal);
        Kd.copyTo(f.K);
        rd.copyTo(f.rho);
        forcesPart.reset();
        // THE FACE LOOPS ON THE DEVICE where no pair is in them: the internal faces of the surface-tension
        // flux and of snGrad(rho) by the kernels above, the patch faces by the host's own branch. MEASURED on
        // RAS/DTCHull (845,536 cells): this hook 57 ms a step on the host, of which snGrad(rho) and its upload
        // 25, snGrad(alpha) 12 and the flux's product and upload 11. BRAE_CONTROL_FORCES_HOST=1 keeps the host's
        // whole -- the identity check's other arm.
        // ...AND WHERE ONE IS (2026-10-05): the gradient takes the pair's terms (deviceGradOf's cyc), the patch
        // faces the host forms are the uncoupled ones, and the pair's own faces are the device's -- snGrad
        // across the pair (deviceCyclicSnGrad) and sigma*K interpolated on its weights. A coupled mesh took the
        // host's whole: MEASURED on RAS/mixerVesselAMI (894,950 cells), snGrad(alpha) 33.8 and snGrad(rho) 39.0
        // ms a step. BRAE_CONTROL_FORCES_PAIR_HOST=1 keeps a coupled mesh on the host, as before.
        static const bool forcesPairHost = std::getenv("BRAE_CONTROL_FORCES_PAIR_HOST") != nullptr;
        // ...not where a correction's gradient is cell-limited: the limiter's range across a pair is the
        // caller's to supply (deviceGradOf), and this hook does not
        const bool limitedAcrossPair = f.snGradScheme.corrected
                                    && (f.gradAlpha1.cellLimitK > scalar(0) || f.gradRho.cellLimitK > scalar(0));
        const bool pairOnDevice = !cyclics.empty() && cycForHooks != nullptr && !forcesPairHost
                               && !limitedAcrossPair;
        const bool forcesOnDevice = (cyclics.empty() || pairOnDevice)
                                 && std::getenv("BRAE_CONTROL_FORCES_HOST") == nullptr;
        // BRAE_CONTROL_FORCES_NO_CORRECTION=1 drops the non-orthogonal correction from the device's face loop --
        // the identity gate's control, which has to show the comparison can fail
        static const bool forcesNoCorrection = std::getenv("BRAE_CONTROL_FORCES_NO_CORRECTION") != nullptr;
        const bool snCorrD = f.snGradScheme.corrected;
        const scalar snLimD = f.snGradScheme.limitCoeff;
        const bool snNonOrthD = f.snGradScheme.nonOrthCoeffs;
        const int blocksIf = (nIf + 255)/256;
        auto deviceSnGradInternal = [&](
            const DeviceBuffer<scalar>& v,
            const DeviceBuffer<scalar>& bval,
            const GradChoice& gradChoice,
            DeviceBuffer<scalar>& gx,
            DeviceBuffer<scalar>& gy,
            DeviceBuffer<scalar>& gz,
            DeviceBuffer<scalar>& out)
        {
            out.resize(static_cast<std::size_t>(nIf));
            if (snCorrD)
            {
                deviceGradOf(dm, v, bval, gradChoice.leastSquares, gradChoice.cellLimitK, gx, gy, gz,
                             pairOnDevice ? cycForHooks : nullptr);
                // a Gauss gradient's terms on the pair's faces are the caller's to add (deviceGradOf hands the
                // pair to the least-squares scheme alone), as the alpha step adds them
                if (pairOnDevice && !gradChoice.leastSquares)
                {
                    deviceCyclicAddGrad(*cycForHooks, v, dm.V, gx, gy, gz);
                }
            }
            const DeviceBuffer<scalar>& dcf = (snCorrD || snNonOrthD) ? dm.nonOrthDc : dm.dc;
            snGradInternalKernel<<<blocksIf, 256>>>(
                nIf, dm.owner.data(), dm.nei.data(), dcf.data(), v.data(), dm.w.data(),
                snCorrD ? gx.data() : nullptr, snCorrD ? gy.data() : nullptr, snCorrD ? gz.data() : nullptr,
                dm.corrVecX.data(), dm.corrVecY.data(), dm.corrVecZ.data(),
                (snCorrD && !forcesNoCorrection) ? 1 : 0, snLimD, out.data());
            cudaCheck(cudaGetLastError(), "snGradInternal");
        };
        auto appendBoundary = [&](DeviceBuffer<scalar>& full, const DeviceBuffer<scalar>& internal,
                                  const std::vector<scalar>& bnd)
        {
            full.resize(static_cast<std::size_t>(nIf) + bnd.size());
            cudaCheck(cudaMemcpyAsync(full.data(), internal.data(), static_cast<std::size_t>(nIf)*sizeof(scalar),
                                      cudaMemcpyDeviceToDevice, cudaStreamPerThread), "forces internal copy");
            if (!bnd.empty())
            {
                cudaCheck(cudaMemcpyAsync(full.data() + nIf, bnd.data(), bnd.size()*sizeof(scalar),
                                          cudaMemcpyHostToDevice, cudaStreamPerThread), "forces boundary copy");
                cudaCheck(cudaStreamSynchronize(cudaStreamPerThread), "forces boundary sync");
            }
        };
        // ...and with an empty patch's entries kept on the GPU (hooksEmptyPlan): the other patches' run by run,
        // the caller's kernel after it
        const HooksEmptyPlan ep = hooksEmptyPlan();
        auto appendBoundaryRuns = [&](
            DeviceBuffer<scalar>& full,
            const DeviceBuffer<scalar>& internal,
            const std::vector<scalar>& packed,
            const char* what)
        {
            full.resize(static_cast<std::size_t>(nIf) + ep.nBndAll);
            cudaCheck(cudaMemcpyAsync(full.data(), internal.data(), static_cast<std::size_t>(nIf)*sizeof(scalar),
                                      cudaMemcpyDeviceToDevice, cudaStreamPerThread), "forces internal copy");
            runsUp(full.data() + nIf, packed, ep, what);
        };
        // a scalar's patch values for a corrected snGrad's gradient, the one reader (deviceSnGradInternal)
        auto valuesForGradient = [&](
            const GeometricField<scalar>& vf,
            const DeviceBuffer<scalar>& cells,
            const char* name,
            DeviceBuffer<scalar>& bval)
        {
            if (!ep.kept)
            {
                bval.copyFrom(patchValues(vf, fvp));
                return;
            }
            if (!snCorrD) return;
            bval.resize(ep.nBndAll);
            runsUp(bval.data(), packValues(vf), ep, "a field's patch values for its gradient");
            emptyMirror(bval.data(), cells, name);
        };
        // BRAE_CONTROL_FORCES_CHECK=1: the host's whole as well, and every face compared -- internal, patch and
        // pair. Within a bound relative to each field's largest value: the device's sums differ from the host's
        // in a last bit, and a coupled mesh's runs cannot be compared file for file.
        static const bool forcesCheck = std::getenv("BRAE_CONTROL_FORCES_CHECK") != nullptr;
        // `floor`: an absolute allowance beside the relative one. A pair's snGrad is dc*(pnf - p_own) with pnf a
        // weighted sum over the other side; where the field is uniform that is the sum's rounding and nothing
        // else, the same size on the host and on the device and not the same number -- MEASURED on
        // RAS/mixerVesselAMI's first step, snGrad(p_rgh) on the pair -8.4e-09 for -2.1e-08 with p_rgh at rest.
        // pairFloor(field) is eight rounding units of the field's largest value times the pair's largest dc.
        const auto pairFloor = [&](const std::vector<scalar>& cells)
        {
            scalar largest = 0;
            for (const scalar v : cells)
            {
                largest = std::max(largest, std::abs(v));
            }
            scalar dcMax = 0;
            for (const FvPatch& q : fvp)
            {
                if (!q.coupled) continue;
                for (const scalar d : q.nonOrthDeltaCoeffs)
                {
                    dcMax = std::max(dcMax, std::abs(d));
                }
            }
            return scalar(8)*std::numeric_limits<scalar>::epsilon()*largest*dcMax;
        };
        const auto held = [](
            const char* what,
            const DeviceBuffer<scalar>& have,
            const std::vector<scalar>& want,
            scalar floor = scalar(0))
        {
            const std::vector<scalar> h = have.host();
            if (h.size() != want.size())
            {
                throw std::runtime_error(std::string("brae interFoam: BRAE_CONTROL_FORCES_CHECK: ") + what
                                         + " has " + std::to_string(h.size()) + " faces on the device and "
                                         + std::to_string(want.size()) + " on the host.");
            }
            scalar largest = 0;
            scalar widest = 0;
            std::size_t at = 0;
            for (std::size_t i = 0; i < want.size(); ++i)
            {
                largest = std::max(largest, std::abs(want[i]));
                if (std::abs(h[i] - want[i]) > widest)
                {
                    widest = std::abs(h[i] - want[i]);
                    at = i;
                }
            }
            static std::map<std::string, scalar> seen;
            const scalar ratio = largest > 0 ? widest/largest : scalar(0);
            if (ratio > seen[what])
            {
                seen[what] = ratio;
                std::printf("  forces check: %s, the widest gap so far %.3e of its largest %.3e\n", what,
                            widest, largest);
            }
            // MEASURED on RAS/mixerVesselAMI over two steps, the widest gap of each as a part of its
            // largest value: the flux 5.3e-17, snGrad(rho) 1.1e-16, the flux on the pair 1.9e-14,
            // snGrad(rho) on the pair 2.7e-13. The bound is a decade above the widest of the four. With
            // the correction dropped from the device's face loops the flux is 2.2e-01 off.
            if (widest > scalar(3e-12)*largest + floor)
            {
                char buf[300];
                std::snprintf(buf, sizeof(buf),
                              "brae interFoam: BRAE_CONTROL_FORCES_CHECK: %s, face %zu is %.17g on the "
                              "device and %.17g on the host (largest %.3e).", what, at, h[at], want[at],
                              largest);
                throw std::runtime_error(buf);
            }
        };
        if (forcesOnDevice)
        {
            // surfaceTensionForce() = interpolate(sigma*K)*snGrad(alpha1)
            forcesPart.emplace("forces hook (device): the surface-tension flux");
            DeviceBuffer<scalar> alphaBval;
            valuesForGradient(f.alpha1, a, "alpha", alphaBval);
            DeviceBuffer<scalar> stfInternal;
            DeviceBuffer<scalar> gAx;
            DeviceBuffer<scalar> gAy;
            DeviceBuffer<scalar> gAz;
            deviceSnGradInternal(a, alphaBval, f.gradAlpha1, gAx, gAy, gAz, stfInternal);
            surfaceTensionInternalKernel<<<blocksIf, 256>>>(
                nIf, dm.owner.data(), dm.nei.data(), dm.w.data(), Kd.data(), f.interface.sigma, stfInternal.data());
            cudaCheck(cudaGetLastError(), "surfaceTensionInternal");
            const auto stfBoundary = [&](bool skipEmpty)
            {
                const std::vector<scalar> snAB = snGradBoundary(f.alpha1, fvp, true, skipEmpty);
                std::vector<scalar> stfB(snAB.size());
                std::size_t k = 0;
                for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                {
                    if (isCoupledInterfaceType(fvp[pi].type)) continue;
                    if (skipEmpty && fvp[pi].type == "empty") continue;
                    for (label i = 0; i < fvp[pi].size; ++i, ++k)
                    {
                        const scalar sKb = f.interface.sigma*f.K[static_cast<std::size_t>(fvp[pi].faceCells[i])];
                        stfB[k] = sKb*snAB[k];
                    }
                }
                return stfB;
            };
            if (ep.kept)
            {
                appendBoundaryRuns(stf, stfInternal, stfBoundary(true), "the surface-tension flux");
                emptyCellTimesZero(stf.data() + nIf, Kd, f.interface.sigma, "flux");
                if (hooksEmptyCheck)
                {
                    hooksHeld("the surface-tension flux's patch faces", stf, static_cast<std::size_t>(nIf),
                              stfBoundary(false));
                }
            }
            else
            {
                appendBoundary(stf, stfInternal, stfBoundary(false));
            }
            if (pairOnDevice)
            {
                // ...and on the pair's faces: interpolate(sigma*K) on the pair's weights times snGrad(alpha)
                // across it, what fvc::interpolate and fvc::snGrad fill a coupled patch with
                const int nPairFaces = cycForHooks->n;
                DeviceBuffer<scalar> sKd(static_cast<std::size_t>(m.nCells()));
                scaledCopyKernel<<<(m.nCells() + 255)/256, 256>>>(m.nCells(), f.interface.sigma, Kd.data(),
                                                                  sKd.data());
                cudaCheck(cudaGetLastError(), "sigma*K");
                DeviceBuffer<scalar> sKfPair;
                deviceCyclicFaceValue(*cycForHooks, sKd, sKfPair);
                DeviceBuffer<scalar> snAPair;
                deviceCyclicSnGrad(*cycForHooks, a, gAx, gAy, gAz, snCorrD && !forcesNoCorrection, snLimD,
                                   snNonOrthD, snAPair);
                dStfIf.resize(static_cast<std::size_t>(nPairFaces));
                if (nPairFaces > 0)
                {
                    faceProductKernel<<<(nPairFaces + 255)/256, 256>>>(nPairFaces, sKfPair.data(), snAPair.data(),
                                                                      dStfIf.data());
                    cudaCheck(cudaGetLastError(), "the pair's surface-tension flux");
                }
            }

            // rho's CALCULATED patch values, from the device's own blend -- see the host branch below, whose
            // walk this is: the device's boundary array has no coupled patch in it, and a coupled patch's rho is
            // its two cells interpolated
            forcesPart.emplace("forces hook (device): snGrad(rho)");
            // ...straight into the list the closure and the writer read after the step, the patches that are
            // not empty run by run where an empty patch's entries stay on the GPU: its list keeps its size and
            // is read by nobody (the poison says so)
            const bool rhoByRuns = ep.kept && !hooksEmptyCheck;
            unflatten(rhoBd, stepRhoBnd, !rhoByRuns, hooksEmptyPoison);
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                const FvPatch& q = fvp[pi];
                if (!isCoupledInterfaceType(q.type)) continue;
                stepRhoBnd[pi].resize(static_cast<std::size_t>(q.size));
                for (label i = 0; i < q.size; ++i)
                {
                    stepRhoBnd[pi][static_cast<std::size_t>(i)] = coupledLinear(q, i, f.rho);
                }
            }
            if (deviceClosure)
            {
                deviceCopy(dStepRhoBnd, rhoBd);
            }
            const GeometricField<scalar> rhoF = rhoWithPatchValues(f.rho, stepRhoBnd, fvp, !rhoByRuns);
            DeviceBuffer<scalar> snRhoInternal;
            DeviceBuffer<scalar> gRx;
            DeviceBuffer<scalar> gRy;
            DeviceBuffer<scalar> gRz;
            deviceSnGradInternal(rd, rhoBd, f.gradRho, gRx, gRy, gRz, snRhoInternal);
            if (ep.kept)
            {
                appendBoundaryRuns(snRho, snRhoInternal, snGradBoundary(rhoF, fvp, true, true), "snGrad(rho)");
                emptySet(snRho.data() + nIf, scalar(0), "snGradRho");
                if (hooksEmptyCheck)
                {
                    hooksHeld("snGrad(rho)'s patch faces", snRho, static_cast<std::size_t>(nIf),
                              snGradBoundary(rhoF, fvp, true));
                }
            }
            else
            {
                appendBoundary(snRho, snRhoInternal, snGradBoundary(rhoF, fvp, true));
            }
            if (pairOnDevice)
            {
                deviceCyclicSnGrad(*cycForHooks, rd, gRx, gRy, gRz, snCorrD && !forcesNoCorrection, snLimD,
                                   snNonOrthD, dSnRhoIf);
            }
            if (forcesCheck)
            {
                forcesPart.emplace("forces hook: BRAE_CONTROL_FORCES_CHECK");
                std::vector<scalar> sK;
                interfaceProps::sigmaK(f.K, f.interface.sigma, sK);
                const SurfaceScalarField sKf = fvc::interpolate(sK, m, g, fvp);
                const SurfaceScalarField snA = fvc::snGrad(f.alpha1, m, g, fvp, snCorrD,
                                                           f.gradAlpha1.leastSquares, f.gradAlpha1.cellLimitK,
                                                           snLimD, snNonOrthD);
                SurfaceScalarField t;
                t.internal.resize(static_cast<std::size_t>(nIf));
                for (label i = 0; i < nIf; ++i)
                {
                    t.internal[i] = sKf.internal[i]*snA.internal[i];
                }
                t.boundary.resize(fvp.size());
                for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                {
                    for (label i = 0; i < fvp[pi].size; ++i)
                    {
                        t.boundary[pi].push_back(sKf.boundary[pi][i]*snA.boundary[pi][i]);
                    }
                }
                const SurfaceScalarField snRhoF = fvc::snGrad(rhoF, m, g, fvp, snCorrD, f.gradRho.leastSquares,
                                                              f.gradRho.cellLimitK, snLimD, snNonOrthD);
                held("the surface-tension flux", stf, fullFace(t, fvp));
                held("snGrad(rho)", snRho, fullFace(snRhoF, fvp));
                if (pairOnDevice)
                {
                    held("the surface-tension flux on the pair", dStfIf, coupledFace(t, cyclics));
                    held("snGrad(rho) on the pair", dSnRhoIf, coupledFace(snRhoF, cyclics), pairFloor(f.rho));
                }
            }
        }
        else
        {
            // surfaceTensionForce() = interpolate(sigma*K)*snGrad(alpha1), boundary INCLUDED -- at a
            // contact-angle wall that boundary term is the contact angle's only route into the equations.
            forcesPart.emplace("forces hook (host): interpolate(sigma*K)");
            std::vector<scalar> sK;
            interfaceProps::sigmaK(f.K, f.interface.sigma, sK);
            const SurfaceScalarField sKf = fvc::interpolate(sK, m, g, fvp);
            // ...under the case's snGradSchemes, each correction through that field's own gradSchemes entry,
            // as the host driver takes them (inter_driver_cpp.cu, the UEqn stage). This read `false` -- the
            // orthogonal form -- whatever the case said; the mesh refusal below kept that from being a
            // silent substitution, and the three calls here are what lifts it.
            const bool snCorr = f.snGradScheme.corrected;
            const scalar snLim = f.snGradScheme.limitCoeff;
            // ...and WHICH delta coefficients: `uncorrected` and `limited 0` take nonOrthDeltaCoeffs
            // without the correction (uncorrectedSnGrad.H:113-119), which `orthogonal` does not
            const bool snNonOrth = f.snGradScheme.nonOrthCoeffs;
            // (the host's gradient reads every patch's value: an empty patch's, left to the GPU, first)
            if (ep.kept && !hooksEmptyCheck)
            {
                hooksHostWhole();
            }
            forcesPart.emplace("forces hook (host): snGrad(alpha), its gradient with it");
            const SurfaceScalarField snA = fvc::snGrad(f.alpha1, m, g, fvp, snCorr,
                                                       f.gradAlpha1.leastSquares, f.gradAlpha1.cellLimitK, snLim,
                                                       snNonOrth);
            forcesPart.emplace("forces hook (host): the surface-tension flux and its upload");
            SurfaceScalarField t;
            t.internal.resize(static_cast<std::size_t>(nIf));
            for (label i = 0; i < nIf; ++i) t.internal[i] = sKf.internal[i]*snA.internal[i];
            t.boundary.resize(fvp.size());
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                for (label i = 0; i < fvp[pi].size; ++i)
                    t.boundary[pi].push_back(sKf.boundary[pi][i]*snA.boundary[pi][i]);
            stf.copyFrom(fullFace(t, fvp));
            // ...and its half ON THE PAIR, which fullFace drops because the device's boundary arrays
            // exclude coupled patches. fvc::interpolate and fvc::snGrad both fill a coupled patch above,
            // so this is the same number the host reference reads there.
            if (!cyclics.empty()) dStfIf.copyFrom(coupledFace(t, cyclics));

            // rho's CALCULATED patch values, from the device's own blend (which carries alpha2's
            // one-pass-older patch values) -- not a zeroGradient copy. See rhoWithPatchValues.
            forcesPart.emplace("forces hook (host): rho's patch values");
            std::vector<scalar> rbFlat;
            rhoBd.copyTo(rbFlat);
            std::vector<std::vector<scalar>> rb(fvp.size());
            {
                // THE DEVICE'S BOUNDARY ARRAY HAS NO COUPLED PATCHES IN IT (device_mesh.cuh:41-44), so
                // walking every patch here reads the wrong faces for every patch after the first coupled
                // one and past the end of the array at the last. MEASURED on validation/interFoamCyclic,
                // where it put rho's wall values on the pair: p_rgh's shape 2.4e+02 of 1.6e+03 away from
                // the host at the FIRST step, with alpha still identical; damBreak, which has no pair,
                // read 5.3e-12 at the same point. A coupled patch's rho is its own two cells interpolated,
                // which is what its patch field returns and what rhoWithPatchValues builds there.
                std::size_t off = 0;
                for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                {
                    const FvPatch& q = fvp[pi];
                    const std::size_t n = static_cast<std::size_t>(q.size);
                    if (isCoupledInterfaceType(q.type))
                    {
                        rb[pi].resize(n);
                        for (label i = 0; i < q.size; ++i)
                        {
                            rb[pi][static_cast<std::size_t>(i)] = coupledLinear(q, i, f.rho);
                        }
                        continue;
                    }
                    rb[pi].assign(rbFlat.begin() + off, rbFlat.begin() + off + n);
                    off += n;
                }
            }
            // ...kept: the closure reads rho's patch values after the step, and these are the device's
            stepRhoBnd = rb;
            if (deviceClosure)
            {
                deviceCopy(dStepRhoBnd, rhoBd);
            }
            forcesPart.emplace("forces hook (host): snGrad(rho), its gradient with it, and the upload");
            const GeometricField<scalar> rhoF = rhoWithPatchValues(f.rho, rb, fvp);
            const SurfaceScalarField snRhoF = fvc::snGrad(rhoF, m, g, fvp, snCorr, f.gradRho.leastSquares,
                                                          f.gradRho.cellLimitK, snLim, snNonOrth);
            snRho.copyFrom(fullFace(snRhoF, fvp));
            if (!cyclics.empty()) dSnRhoIf.copyFrom(coupledFace(snRhoF, cyclics));
        }

        // the mixture's own nu. NOTE mixtureNu's second argument is mu, not alpha2.
        forcesPart.emplace("forces hook: the mixture's mu and nu, the pair's share, nu up");
        cpu::twoPhase::mixtureMu(f.alpha1.internal, f.mixture.phases, f.mu);
        cpu::twoPhase::mixtureNu(f.alpha1.internal, f.mu, f.mixture.phases, f.nu);
        // ...and the COUPLED patches' share of the mixture boundary, which is the two CELLS'
        // interpolated (updateMixtureBoundary's coupled branch, inter_case_cpp.cu:141-163) and so is
        // only as current as f.rho, f.mu and f.nu -- which this hook has just rebuilt. The alpha hook
        // ran updateMixtureBoundary one stage earlier, on the PREVIOUS step's cell fields, and its
        // ordering there is deliberate: a contact-angle wall must be blended before the curvature
        // pass moves alpha's patch value. So only the pair is refreshed here, where the host's single
        // call already has current cells (inter_driver_cpp.cu:552).
        //
        // MEASURED on validation/interFoamCyclic's `jump` profile, where porousBafflePressure reads
        // exactly these patch values: without this the device's nu and rho on the pair stayed at their
        // step-one values (nu 7.90e-06 against the host's 1.08e-06 at step two), the jump came out 1%
        // wrong on its largest face, and U was 3.8e-03 from the host by step ten.
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (!fvp[pi].coupled) continue;
            const std::size_t n = f.rhoBnd.size() > pi ? f.rhoBnd[pi].size() : 0;
            for (std::size_t i = 0; i < n; ++i)
            {
                const label k = static_cast<label>(i);
                f.rhoBnd[pi][i] = coupledLinear(fvp[pi], k, f.rho);
                f.muBnd[pi][i]  = coupledLinear(fvp[pi], k, f.mu);
                f.nuBnd[pi][i]  = coupledLinear(fvp[pi], k, f.nu);
            }
        }
        // f.nuBnd is the alpha hook's, taken BEFORE its curvature pass. Rebuilding it here would read
        // alpha's patch values one contact-angle pass too late.
        // nuEff = nut + nu: the mixture's nu alone on a laminar case. nut is the closure's, as the
        // LAST step's correct() left it -- or validate()'s, or the case file's, at the first.
        // ...its patch values the other patches' alone where an empty patch's entries stay on the GPU, and an
        // empty face's the cell's nu just uploaded: the mixture's boundary there was nu of the cell's alpha
        const auto nuBoundaryUp = [&](const std::vector<std::vector<scalar>>& lists)
        {
            if (!ep.kept)
            {
                nuB.copyFrom(flattenPatches(lists, fvp));
                return;
            }
            nuB.resize(ep.nBndAll);
            runsUp(nuB.data(), packLists(lists), ep, "nu's patch values");
            emptyMirror(nuB.data(), nuC, "nu");
            if (hooksEmptyCheck)
            {
                hooksHeld("nu's patch values", nuB, 0, flattenPatches(lists, fvp));
            }
        };
        if (deviceClosure)
        {
            // the mixture's nu alone: the step adds the device's nut (DeviceInterStepControls::nutCell)
            nuC.copyFrom(f.nu);
            nuBoundaryUp(f.nuBnd);
            deviceCopy(dStepNu, nuC);
            deviceCopy(dStepNuBnd, nuB);
        }
        else if (!f.turbulence.on && ep.kept)
        {
            // laminar: nuEff IS the mixture's nu (interNuEff copies both lists and returns)
            nuC.copyFrom(f.nu);
            nuBoundaryUp(f.nuBnd);
        }
        else
        {
            std::vector<scalar> nuEff;
            std::vector<std::vector<scalar>> nuEffB;
            interNuEff(f.turbulence, f.nu, f.nuBnd, nuEff, nuEffB);
            nuC.copyFrom(nuEff);
            nuBoundaryUp(nuEffB);
        }

        // snGrad(p_rgh) is read ONLY when the case runs a momentum predictor; it is explicit there and
        // implicit in the pressure equation, and carrying it into both would count it twice.
        forcesPart.emplace("forces hook: snGrad(p_rgh) for the momentum predictor");
        if (f.momentumPredictorOn)
        {
            // the gradient the last constrainPressure left, and zero only before the first -- see the
            // host driver's UEqn stage for what zeroing it every step cost
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (!f.p_rgh.boundary[pi]->updateableSnGrad()) continue;
                if (f.p_rgh.boundary[pi]->snGradEverSet()) continue;
                f.p_rgh.boundary[pi]->updateSnGrad(
                    std::vector<scalar>(static_cast<std::size_t>(fvp[pi].size), scalar(0)));
            }
            // ON THE DEVICE, as the two above: the internal faces by the kernel on the device's own p_rgh, the
            // uncoupled patch faces by the host (the same gradient coefficients fvc::snGrad reads), a pair's
            // faces by deviceCyclicSnGrad. It was the host's whole on every mesh: MEASURED on
            // RAS/mixerVesselAMI, 38.6 ms a step. NOT where a jump crosses a pair (the neighbour value is then
            // the cell's less the jump, which the pair's kernel does not carry), nor where the correction's
            // gradient is cell-limited across a pair. BRAE_CONTROL_FORCES_PRGH_HOST=1 keeps the host's.
            static const bool prghHost = std::getenv("BRAE_CONTROL_FORCES_PRGH_HOST") != nullptr;
            bool pairJump = false;
            for (const CyclicInterface& c : cyclics)
            {
                const std::vector<scalar>* j = f.p_rgh.boundary[static_cast<std::size_t>(c.patch)]->coupledJump();
                if (j && !j->empty()) pairJump = true;
            }
            const bool prghLimitedAcrossPair = !cyclics.empty() && f.snGradScheme.corrected
                                            && f.gradPrgh.cellLimitK > scalar(0);
            const bool prghOnDevice = !prghHost && forcesOnDevice && prghForHooks != nullptr
                                   && prghForHooks->size() == static_cast<std::size_t>(m.nCells())
                                   && !pairJump && !prghLimitedAcrossPair;
            if (prghOnDevice)
            {
                DeviceBuffer<scalar> pBval;
                valuesForGradient(f.p_rgh, *prghForHooks, "prgh", pBval);
                DeviceBuffer<scalar> snPInternal;
                DeviceBuffer<scalar> gPx;
                DeviceBuffer<scalar> gPy;
                DeviceBuffer<scalar> gPz;
                deviceSnGradInternal(*prghForHooks, pBval, f.gradPrgh, gPx, gPy, gPz, snPInternal);
                if (ep.kept)
                {
                    appendBoundaryRuns(snP, snPInternal, snGradBoundary(f.p_rgh, fvp, true, true), "snGrad(p_rgh)");
                    emptySet(snP.data() + nIf, scalar(0), "snGradPrgh");
                    if (hooksEmptyCheck)
                    {
                        hooksHeld("snGrad(p_rgh)'s patch faces", snP, static_cast<std::size_t>(nIf),
                                  snGradBoundary(f.p_rgh, fvp, true));
                    }
                }
                else
                {
                    appendBoundary(snP, snPInternal, snGradBoundary(f.p_rgh, fvp, true));
                }
                if (pairOnDevice)
                {
                    deviceCyclicSnGrad(*cycForHooks, *prghForHooks, gPx, gPy, gPz,
                                       f.snGradScheme.corrected && !forcesNoCorrection, f.snGradScheme.limitCoeff,
                                       f.snGradScheme.nonOrthCoeffs, dSnPrghIf);
                }
                if (forcesCheck)
                {
                    const SurfaceScalarField snPF = fvc::snGrad(f.p_rgh, m, g, fvp, f.snGradScheme.corrected,
                                                                f.gradPrgh.leastSquares, f.gradPrgh.cellLimitK,
                                                                f.snGradScheme.limitCoeff,
                                                                f.snGradScheme.nonOrthCoeffs);
                    held("snGrad(p_rgh)", snP, fullFace(snPF, fvp));
                    if (pairOnDevice)
                    {
                        held("snGrad(p_rgh) on the pair", dSnPrghIf, coupledFace(snPF, cyclics),
                             pairFloor(f.p_rgh.internal));
                    }
                }
            }
            else
            {
                const SurfaceScalarField snPF = fvc::snGrad(f.p_rgh, m, g, fvp, f.snGradScheme.corrected,
                                                            f.gradPrgh.leastSquares, f.gradPrgh.cellLimitK,
                                                            f.snGradScheme.limitCoeff,
                                                            f.snGradScheme.nonOrthCoeffs);
                snP.copyFrom(fullFace(snPF, fvp));
                if (!cyclics.empty()) dSnPrghIf.copyFrom(coupledFace(snPF, cyclics));
            }
        }
        else snP.resize(0);
    };
