// inter_device_bc_alpha_normal.H -- the boundary normal and the contact angles (mixture.correct())
//
// PART OF runInterFoamDevice (inter_driver_device.cu), INCLUDED IN PLACE inside it; not a standalone header.
// The boundary normal the alpha hooks hand the device, with the moving contact angles told first
// (tellContactAngles) and applied in the curvature pass: interfaceProperties::correct() inside mixture.correct(),
// after each alpha correction (VoF/alphaEqn.H:154, :225) and after the sub-cycle (interFoam.C:154).
//
// These lines were cut verbatim from inter_driver_device.cu by tools/split/split_interfoam_bc.py. They compile in the
// enclosing function's scope, read and write its locals, and the names they declare stay in scope after the
// #include. A change here is a change to that function; tools/split/check_tu_identity.py compares the
// translation unit with an unsplit one.
//
// ---- inter_driver_device.cu, verbatim ----
    // THE BOUNDARY NORMAL the alpha hooks hand the device: calculateK's boundary half alone where that
    // reproduces it (interfaceProps::calculateNHatBoundary), the whole calculateK otherwise. MEASURED on
    // RAS/DTCHull (845,536 cells): calculateK 37 ms a call and four calls a step, for a boundary normal; with
    // this the alpha step is 112 ms a step against 310, every written file byte-identical. NOT ALWAYS TO THE
    // BIT: on capillaryRise (contact angle, 8000 cells) the boundary cells' gradient differs from the full
    // pass's by one ulp in a few cells -- the compiler fuses the multiply-adds of the two loops differently on
    // this aarch64 build -- and the written fields by 2.3e-16 at most.
    // The stencil is the mesh's addressing's, rebuilt when buildDeviceMesh stamps a new addressingId.
    // BRAE_CONTROL_NHAT_FULL=1 takes the whole calculateK every time -- the identity check's other arm.
    interfaceProps::NHatBoundaryStencil nHatStencil;
    unsigned long long nHatStencilId = 0;
    bool nHatStencilBuilt = false;
    const bool nHatFull = std::getenv("BRAE_CONTROL_NHAT_FULL") != nullptr;
    // ...and its first half, each boundary cell's internal-face sum, on the GPU from the hook's own device alpha
    // (nHatStencilInternalKernel), the host taking it from there. BRAE_CONTROL_NHAT_HOST_GRADIENT=1 forms it on
    // the host -- the identity check's other arm.
    const bool nHatHostGradient = std::getenv("BRAE_CONTROL_NHAT_HOST_GRADIENT") != nullptr;
    // BRAE_CONTROL_NHAT_DEVICE_OWNER_ONLY=1 drops the neighbour side's terms in the kernel -- the identity
    // check's control, which has to show the comparison sees the GPU half
    const bool nHatOwnerOnly = std::getenv("BRAE_CONTROL_NHAT_DEVICE_OWNER_ONLY") != nullptr;
    // AN `empty` PATCH IS LEFT OUT of the stencil and takes zeros (NHatBoundaryStencil::skipEmpty): OpenFOAM has
    // no faces there, and what reads the boundary normal on the device skips them or multiplies them by a zero
    // flux. On a 2-D mesh the stencil was every cell. BRAE_CONTROL_NHAT_EMPTY_CELLS=1 keeps them in, as before
    // -- the identity gate's other arm.
    const bool nHatEmptyCells = std::getenv("BRAE_CONTROL_NHAT_EMPTY_CELLS") != nullptr;
    DeviceBuffer<label> dStCells;
    DeviceBuffer<label> dStStart;
    DeviceBuffer<label> dStFaces;
    // the three components in one buffer, so they come down in ONE copy: three blocking copies were 1.5 ms a
    // call, most of it each copy's wait (RAS/DTCHull)
    DeviceBuffer<scalar> dStAcc;
    auto nHatStencilCurrent = [&]()
    {
        if (nHatFull || (nHatStencilBuilt && nHatStencilId == dm.addressingId)) return;
        nHatStencil = interfaceProps::nHatBoundaryStencil(m, fvp, !nHatEmptyCells);
        nHatStencilId = dm.addressingId;
        nHatStencilBuilt = true;
        dStCells.copyFrom(nHatStencil.cells);
        dStStart.copyFrom(nHatStencil.start);
        dStFaces.copyFrom(nHatStencil.faces);
    };
    auto boundaryNHat = [&](SurfaceScalarField& nHb, const DeviceBuffer<scalar>& aDev)
    {
        // a moving contact angle's U and time for this pass: the host's U is the last corrector's (each U hook brings
        // it down), and the alpha hooks run inside a step, on its clock
        tellContactAngles(f, fvp, stepTime);
        nHatStencilCurrent();
        if (!nHatFull && interfaceProps::nHatBoundaryOnlyApplies(f.interface, false, nHatStencil))
        {
            static bool announced = false;
            if (!announced)
            {
                announced = true;
                std::printf("  nHat: the alpha hooks take the boundary normal from the boundary's own cells%s "
                            "(%zu of %ld); BRAE_CONTROL_NHAT_FULL=1 takes calculateK whole\n",
                            nHatEmptyCells ? "" : ", an empty patch's left out",
                            nHatStencil.cells.size(), (long)m.nCells());
            }
            if (nHatHostGradient)
            {
                interfaceProps::calculateNHatBoundary(f.alpha1, f.interface, m, g, fvp, nHatStencil, nHb);
                return;
            }
            const int nSt = static_cast<int>(nHatStencil.cells.size());
            dStAcc.resize(3*static_cast<std::size_t>(nSt));
            if (nSt > 0)
            {
                nHatStencilInternalKernel<<<(nSt + 255)/256, 256>>>(
                    nSt,
                    dStCells.data(),
                    dStStart.data(),
                    dStFaces.data(),
                    dm.owner.data(),
                    dm.nei.data(),
                    dm.w.data(),
                    dm.Sfx.data(),
                    dm.Sfy.data(),
                    dm.Sfz.data(),
                    aDev.data(),
                    nHatOwnerOnly,
                    dStAcc.data(),
                    dStAcc.data() + nSt,
                    dStAcc.data() + 2*static_cast<std::size_t>(nSt));
                cudaCheck(cudaGetLastError(), "nHatStencilInternalKernel");
            }
            std::vector<scalar> a3;
            dStAcc.copyTo(a3);
            std::vector<vector> acc(static_cast<std::size_t>(nSt));
            for (std::size_t k = 0; k < acc.size(); ++k)
            {
                acc[k] = vector{a3[k], a3[k + acc.size()], a3[k + 2*acc.size()]};
            }
            interfaceProps::finishNHatBoundary(f.alpha1, f.interface, g, fvp, nHatStencil, acc, nHb);
            // BRAE_CONTROL_NHAT_BOUNDARY_CHECK=1: calculateK whole as well, and every patch face's normal
            // compared -- the identity check for a mesh whose runs do not reproduce (a coupled pair's products
            // sum atomically), where two runs cannot be compared file for file. BIT FOR BIT where the host formed
            // the gradient (BRAE_CONTROL_NHAT_HOST_GRADIENT=1): the same arithmetic in the same order. Where the
            // kernel formed it, within 6e-7 of the largest normal on the boundary: the kernel's sums and the
            // host's differ in the last bit of a term, which is all there is of the gradient of a uniform alpha,
            // and nHat divides it by deltaN. MEASURED on RAS/mixerVesselAMI over two steps: the widest gap
            // 3.3e-12 of a largest normal 5.3e-05 (6.2e-08 of it); the bound is a decade above. With the patch
            // faces' terms left out the first face caught is 5.0e-09 off, with the neighbour side's 1.8e-09.
            static const bool boundaryCheck = std::getenv("BRAE_CONTROL_NHAT_BOUNDARY_CHECK") != nullptr;
            if (boundaryCheck)
            {
                SurfaceScalarField whole;
                std::vector<scalar> Kwhole;
                interfaceProps::calculateK(f.alpha1, f.interface, m, g, fvp, false, whole, Kwhole);
                scalar largest = 0;
                for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                {
                    if (fvp[pi].type == "empty") continue;
                    for (const scalar v : whole.boundary[pi])
                    {
                        largest = std::max(largest, std::abs(v));
                    }
                }
                const scalar allowed = nHatHostGradient ? scalar(0) : scalar(6e-7)*largest;
                static scalar worst = -1;
                for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                {
                    if (fvp[pi].type == "empty") continue;
                    for (std::size_t i = 0; i < whole.boundary[pi].size(); ++i)
                    {
                        const scalar gap = std::abs(nHb.boundary[pi][i] - whole.boundary[pi][i]);
                        if (gap > worst && largest > 0)
                        {
                            worst = gap;
                            std::printf("  nHat boundary check: the widest gap so far %.3e of a largest normal "
                                        "%.3e (patch %s)\n", gap, largest, fvp[pi].name.c_str());
                        }
                        if (gap <= allowed) continue;
                        char buf[320];
                        std::snprintf(buf, sizeof(buf),
                                      "brae interFoam: BRAE_CONTROL_NHAT_BOUNDARY_CHECK: the boundary normal of "
                                      "patch %s, face %zu is %.17g from the boundary's own cells and %.17g from "
                                      "calculateK whole (allowed %.3e).", fvp[pi].name.c_str(), i,
                                      nHb.boundary[pi][i], whole.boundary[pi][i], allowed);
                        throw std::runtime_error(buf);
                    }
                }
            }
            return;
        }
        // NOT A CASE THE GAUSS BOUNDARY-ONLY FORM REPRODUCES: a leastSquares or cellLimited `nHat` (RAS/
        // electrostaticDeposition's `default cellLimited leastSquares 1`, the one shipped tutorial), or a
        // stencil a pair leaves unusable. The hook took calculateK WHOLE there, for a boundary normal: the
        // least-squares fit and its limiter over every cell, the gradient at every face, the internal faces'
        // normal and the curvature. Two forms replace it, each calculateK's patch normal to the bit:
        //   * A LEAST-SQUARES nHat ON A USABLE STENCIL: the fit and the limiter at the patches' face cells
        //     alone (calculateNHatBoundaryOfSubsetGradient) -- they are local to a cell, and the functions
        //     that take the subset are the whole-mesh functions' own loops;
        //   * ANYTHING ELSE: the whole mesh's cell gradient and calculateK's boundary half
        //     (calculateNHatBoundaryOfWholeGradient), without what lies between and after.
        // MEASURED 2026-10-05 on RAS/electrostaticDeposition (54,390 cells, 6,642 patch faces, six calls a
        // step), a call: calculateK whole 3.65 ms; the whole gradient and the boundary half 2.85 (the fit
        // tensor 0.85, the fit 0.73, the limiter 1.22, the boundary half 0.04).
        //   BRAE_CONTROL_NHAT_FULL=1: calculateK whole, as before
        //   BRAE_CONTROL_NHAT_WHOLE_GRADIENT=1: the second form where the first would apply
        //   BRAE_CONTROL_NHAT_BOUNDARY_CHECK=1: calculateK whole as well, and every patch face's normal compared,
        //     bitwise, with a count of the compared normals that were not zero (refused with a contact angle,
        //     whose curvature pass would then be made twice)
        //   BRAE_CONTROL_NHAT_SUBSET_SHORT=1: a gate's CONTROL, deliberately wrong: every other face of the
        //     subset is left out of the first form (one face would do where alpha varies across it, and changes
        //     nothing where it does not: the last face of the list, tried first, passed)
        //   BRAE_CONTROL_NHAT_WHOLE_GRADIENT_STALE=1: another: the second form hands back the normal of its
        //     first call at every later one
        static const bool wholeCheck = std::getenv("BRAE_CONTROL_NHAT_BOUNDARY_CHECK") != nullptr;
        static const bool wholeGradient = std::getenv("BRAE_CONTROL_NHAT_WHOLE_GRADIENT") != nullptr;
        static const bool wholeStale = std::getenv("BRAE_CONTROL_NHAT_WHOLE_GRADIENT_STALE") != nullptr;
        static const bool subsetShort = std::getenv("BRAE_CONTROL_NHAT_SUBSET_SHORT") != nullptr;
        if (nHatFull)
        {
            static bool announcedFull = false;
            if (!announcedFull)
            {
                announcedFull = true;
                std::printf("  nHat: the alpha hooks take calculateK whole (BRAE_CONTROL_NHAT_FULL)\n");
            }
            std::vector<scalar> Kb;
            interfaceProps::calculateK(f.alpha1, f.interface, m, g, fvp, false, nHb, Kb);
            return;
        }
        const bool atSubset = !wholeGradient && interfaceProps::nHatBoundaryOfSubsetApplies(f.interface, nHatStencil);
        static int announcedForm = -1;
        if (announcedForm != (atSubset ? 1 : 0))
        {
            announcedForm = atSubset ? 1 : 0;
            if (atSubset)
            {
                std::printf("  nHat: the alpha hooks take the boundary normal from a least-squares gradient at "
                            "the boundary's own cells (%zu of %ld, %zu faces); BRAE_CONTROL_NHAT_WHOLE_GRADIENT=1 "
                            "takes the whole mesh's gradient, BRAE_CONTROL_NHAT_FULL=1 calculateK whole\n",
                            nHatStencil.subset.cells.size(), (long)m.nCells(), nHatStencil.subset.faces.size());
            }
            else
            {
                std::printf("  nHat: the alpha hooks take the boundary normal from the whole mesh's gradient, "
                            "without the internal faces' normal or the curvature; BRAE_CONTROL_NHAT_FULL=1 takes "
                            "calculateK whole\n");
            }
            if (atSubset && subsetShort)
            {
                std::printf("  *** CONTROL MODE: every other face of the boundary cells' subset is left out of "
                            "the gradient. This run is deliberately wrong. ***\n");
            }
            if (!atSubset && wholeStale)
            {
                std::printf("  *** CONTROL MODE: the boundary normal handed back is the first call's. This run "
                            "is deliberately wrong. ***\n");
            }
        }
        if (atSubset)
        {
            static unsigned long long shortened = 0;
            if (subsetShort && shortened != nHatStencilId && !nHatStencil.subset.faces.empty())
            {
                shortened = nHatStencilId;
                std::vector<label> kept;
                for (std::size_t k = 0; k < nHatStencil.subset.faces.size(); k += 2)
                {
                    kept.push_back(nHatStencil.subset.faces[k]);
                }
                nHatStencil.subset.faces = kept;
            }
            interfaceProps::calculateNHatBoundaryOfSubsetGradient(f.alpha1, f.interface, m, g, fvp, nHatStencil,
                                                                  nHb);
        }
        else
        {
            static SurfaceScalarField firstNormal;
            if (wholeStale && firstNormal.boundary.size() == fvp.size())
            {
                nHb = firstNormal;
            }
            else
            {
                interfaceProps::calculateNHatBoundaryOfWholeGradient(f.alpha1, f.interface, m, g, fvp, nHb);
                if (wholeStale)
                {
                    firstNormal = nHb;
                }
            }
        }
        if (!wholeCheck) return;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (f.alpha1.boundary[pi]->contactAngleTheta0() < scalar(0)) continue;
            throw std::runtime_error(
                "brae interFoam (device): BRAE_CONTROL_NHAT_BOUNDARY_CHECK on a case whose nHat is not Gauss "
                "linear and whose patch `" + fvp[pi].name + "` is a contact angle: the check would make that "
                "patch's curvature pass twice.");
        }
        SurfaceScalarField whole;
        std::vector<scalar> Kwhole;
        interfaceProps::calculateK(f.alpha1, f.interface, m, g, fvp, false, whole, Kwhole);
        std::size_t faces = 0;
        std::size_t nonZero = 0;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            // an `empty` patch the stencil leaves out takes zeros, by design (NHatBoundaryStencil::skipEmpty)
            if (atSubset && nHatStencil.skipEmpty && fvp[pi].type == "empty") continue;
            // a normal that is zero holds a sign and nothing of the gradient: said, so that a fixture whose
            // patches have no normal gradient is seen for what it is
            for (const scalar v : whole.boundary[pi])
            {
                nonZero += v != scalar(0) ? 1 : 0;
            }
            if (whole.boundary[pi].size() == nHb.boundary[pi].size()
             && (whole.boundary[pi].empty()
              || std::memcmp(whole.boundary[pi].data(), nHb.boundary[pi].data(),
                             whole.boundary[pi].size()*sizeof(scalar)) == 0))
            {
                faces += whole.boundary[pi].size();
                continue;
            }
            std::size_t at = 0;
            while (at < whole.boundary[pi].size() && at < nHb.boundary[pi].size()
                && std::memcmp(&whole.boundary[pi][at], &nHb.boundary[pi][at], sizeof(scalar)) == 0)
            {
                ++at;
            }
            char buf[400];
            std::snprintf(buf, sizeof(buf),
                          "brae interFoam (device): BRAE_CONTROL_NHAT_BOUNDARY_CHECK: the boundary normal of "
                          "patch %s, face %zu of %zu is %.17g from %s and %.17g from calculateK whole.",
                          fvp[pi].name.c_str(), at, whole.boundary[pi].size(),
                          at < nHb.boundary[pi].size() ? (double)nHb.boundary[pi][at] : 0.0,
                          atSubset ? "the gradient at the boundary's cells" : "the whole gradient alone",
                          at < whole.boundary[pi].size() ? (double)whole.boundary[pi][at] : 0.0);
            throw std::runtime_error(buf);
        }
        static long checked = 0;
        static std::size_t mostNonZero = 0;
        ++checked;
        if (checked <= 10 || checked % 1000 == 0 || nonZero > mostNonZero)
        {
            mostNonZero = nonZero > mostNonZero ? nonZero : mostNonZero;
            std::printf("  nHat %s check: %ld calls, each %zu patch faces' normal calculateK's, bitwise; at most "
                        "%zu of them not zero\n", atSubset ? "boundary-cells gradient" : "whole-gradient",
                        checked, faces, mostNonZero);
        }
    };
