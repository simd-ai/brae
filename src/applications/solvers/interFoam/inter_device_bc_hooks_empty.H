// inter_device_bc_hooks_empty.H -- the alpha and forces hooks' empty-patch plumbing
//
// PART OF runInterFoamDevice (inter_driver_device.cu), INCLUDED IN PLACE inside it; not a standalone header.
// How the alpha and forces hooks leave an empty patch's entries on the GPU: the plan, the packing and run-by-run
// uploads, the empty-face kernels, the bitwise check against the host's whole build and the poison control; alpha's
// patch values up (evaluated, stored, relaxed), the mixture's boundary, the boundary normal up.
//
// These lines were cut verbatim from inter_driver_device.cu by tools/split/split_interfoam_bc.py. They compile in the
// enclosing function's scope, read and write its locals, and the names they declare stay in scope after the
// #include. A change here is a change to that function; tools/split/check_tu_identity.py compares the
// translation unit with an unsplit one.
//
// ---- inter_driver_device.cu, verbatim ----
    // THE ALPHA AND FORCES HOOKS LEAVE AN `empty` PATCH'S ENTRIES ON THE GPU (2026-10-06), as the momentum and
    // pressure hooks do. brae's empty patch has faces -- two a cell on a 2-D mesh, 320,000 of
    // laminar/waves/streamFunction's 324,160 boundary faces -- and at every call the hooks evaluated alpha
    // there, built the mixture's boundary, a zero normal, a zero snGrad and a zero flux on them on the host and
    // uploaded all of it. Now the host works on the other patches and uploads those run by run, and an empty
    // face's entry is written by a kernel with what the host's own arithmetic gave there: alpha's and nu's are
    // the cell's (EmptyPatchField::evaluate; the mixture's nu of the cell's alpha), the normal's and the two
    // snGrads' a zero, the surface-tension flux's (sigma*K of the cell) times that zero.
    // A RELAXED CORRECTOR (MULESCorr with more than one: damBreak and its kin) IS IN, since 2026-10-06. The
    // relaxation ASSIGNS each patch 0.5*(its evaluate on the post-MULES cells) + 0.5*(alpha10's value); on an
    // empty patch both are the cell's, and 0.5*a + 0.5*b is one rounding of an exact sum whichever way the
    // products are fused, so the entry is the relaxed cell's -- mirrored like any other, and held bitwise by
    // the check. alpha's divergence coefficients (the MULESCorr pre-solve's) go the same way: the other
    // patches' up by runs, an empty face's by a kernel from the device's flux.
    // NOT where the host's whole lists are read: the host closure, a CrankNicolson writer's kept patches, a
    // boundary normal taken from anything but the Gauss stencil with its empty patches left out,
    // BRAE_CONTROL_FORCES_CHECK, and a field on an empty patch that is not the empty class.
    // AND NOT ON A SMALL MESH: an upload by runs and a kernel are more device calls than the one upload they
    // replace, and a few thousand empty faces cost the host less than that. MEASURED 2026-10-06, ms a step with
    // the entries kept on the GPU / built on the host, damBreak and its refinements: 2,268 cells (4,536 empty
    // faces) 6.7 / 6.4, damBreakLeakage at that size 16.4 / 15.3; 9,072 cells 8.7 / 9.1; 36,288 cells 17.6 /
    // 18.7; 580,608 cells 213 / 233. So the entries stay on the GPU from 16,000 empty faces up
    // (BRAE_HOOKS_EMPTY_MIN_FACES sets the number; the gates on small fixtures set 0).
    //   BRAE_CONTROL_HOOKS_EMPTY_FROM_HOST=1: as before -- the identity gate's other arm
    //   BRAE_CONTROL_HOOKS_EMPTY_CHECK=1: the host builds every array whole as before as well, and one bit's
    //     difference from what the device holds stops the run and names the array and the face -- the gate's
    //     oracle, which the written files cannot be (most of these entries are multiplied by zero)
    //   BRAE_CONTROL_HOOKS_EMPTY_WRONG=<alpha|alphaRelaxed|divCoeffs|normal|flux|snGradRho|nu|snGradPrgh>: a
    //     gate's CONTROL, deliberately wrong -- that array's kernel writes 1 on the empty faces
    //   BRAE_CONTROL_HOOKS_EMPTY_POISON=1: NaN into the host's lists the hooks no longer fill (alpha's patch
    //     values, the mixture's boundary and rho's kept patch values on an empty patch): no reader takes them
    struct HooksEmptyPlan
    {
        std::vector<DeviceBoundaryRange> ranges;
        std::size_t nBndAll = 0;
        std::size_t nHostFaces = 0;
        bool kept = false;
    };
    static const bool hooksEmptyFromHost = std::getenv("BRAE_CONTROL_HOOKS_EMPTY_FROM_HOST") != nullptr;
    static const bool hooksEmptyCheck = std::getenv("BRAE_CONTROL_HOOKS_EMPTY_CHECK") != nullptr;
    static const bool hooksEmptyPoison = std::getenv("BRAE_CONTROL_HOOKS_EMPTY_POISON") != nullptr;
    static const std::string hooksEmptyWrong =
        std::getenv("BRAE_CONTROL_HOOKS_EMPTY_WRONG") ? std::getenv("BRAE_CONTROL_HOOKS_EMPTY_WRONG") : "";
    if (!hooksEmptyWrong.empty())
    {
        std::printf("  *** CONTROL MODE: the empty faces' entries of `%s` are written as 1. This run is deliberately "
                    "wrong. ***\n", hooksEmptyWrong.c_str());
    }
    const bool hooksEmptyNever = hooksEmptyFromHost || hostClosure
                              || (writer && writer->writesCrankNicolson())
                              || nHatFull || nHatEmptyCells
                              || std::getenv("BRAE_CONTROL_NHAT_BOUNDARY_CHECK") != nullptr
                              || std::getenv("BRAE_CONTROL_NHAT_WHOLE_GRADIENT") != nullptr
                              || std::getenv("BRAE_CONTROL_FORCES_CHECK") != nullptr;
    static const std::size_t hooksEmptyMinFaces = std::getenv("BRAE_HOOKS_EMPTY_MIN_FACES")
        ? static_cast<std::size_t>(std::max(0L, std::atol(std::getenv("BRAE_HOOKS_EMPTY_MIN_FACES"))))
        : std::size_t(16000);
    const auto notEmptyPatch = [&](std::size_t pi)
    {
        return fvp[pi].type != "empty";
    };
    const auto emptyPatch = [&](std::size_t pi)
    {
        return fvp[pi].type == "empty";
    };
    auto hooksEmptyPlan = [&]()
    {
        HooksEmptyPlan plan;
        plan.ranges = deviceNonEmptyBoundaryRanges(fvp, plan.nBndAll);
        for (const DeviceBoundaryRange& r : plan.ranges)
        {
            plan.nHostFaces += r.n;
        }
        if (hooksEmptyNever || plan.nHostFaces == plan.nBndAll
         || plan.nBndAll != static_cast<std::size_t>(dm.nBndFaces)
         || plan.nBndAll - plan.nHostFaces < hooksEmptyMinFaces)
        {
            return plan;
        }
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (fvp[pi].type != "empty") continue;
            if (!dynamic_cast<const EmptyPatchField<scalar>*>(f.alpha1.boundary[pi].get())
             || !dynamic_cast<const EmptyPatchField<scalar>*>(f.p_rgh.boundary[pi].get()))
            {
                return plan;
            }
        }
        nHatStencilCurrent();
        plan.kept = interfaceProps::nHatBoundaryOnlyApplies(f.interface, false, nHatStencil);
        static bool said = false;
        if (plan.kept && !said)
        {
            said = true;
            std::printf("  hooks%s%s: an empty patch's entries of alpha, the mixture, the normal and the forces' "
                        "face arrays stay on the GPU (%zu of %zu boundary faces); "
                        "BRAE_CONTROL_HOOKS_EMPTY_FROM_HOST=1 builds them on the host\n",
                        hooksEmptyCheck ? " [CHECKED against the host's whole build, bitwise]" : "",
                        (hooksEmptyPoison && !hooksEmptyCheck) ? " [the host's lists there POISONED with NaN]" : "",
                        plan.nBndAll - plan.nHostFaces, plan.nBndAll);
        }
        return plan;
    };
    DeviceBuffer<scalar> hooksStage;
    // the patches that are not empty, packed in patch order...
    const auto packLists = [&](const std::vector<std::vector<scalar>>& b)
    {
        std::vector<scalar> v;
        for (std::size_t pi = 0; pi < fvp.size() && pi < b.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type) || fvp[pi].type == "empty") continue;
            v.insert(v.end(), b[pi].begin(), b[pi].end());
        }
        return v;
    };
    const auto packValues = [&](const GeometricField<scalar>& vf)
    {
        std::vector<scalar> v;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type) || fvp[pi].type == "empty") continue;
            const std::vector<scalar>& b = vf.boundary[pi]->value();
            v.insert(v.end(), b.begin(), b.end());
        }
        return v;
    };
    // ...and up into `to`, an array's boundary part: one copy to the stage, then a device copy a run (a copy
    // from the host costs its call, not its bytes)
    auto runsUp = [&](
        scalar* to,
        const std::vector<scalar>& packed,
        const HooksEmptyPlan& plan,
        const char* what)
    {
        if (packed.size() != plan.nHostFaces)
        {
            throw std::runtime_error(std::string("brae interFoam: ") + what + " has "
                                     + std::to_string(packed.size()) + " entries on the patches that are not "
                                     "empty, which hold " + std::to_string(plan.nHostFaces) + " faces.");
        }
        if (packed.empty()) return;
        hooksStage.copyFrom(packed);
        std::size_t from = 0;
        for (const DeviceBoundaryRange& r : plan.ranges)
        {
            cudaCheck(cudaMemcpyAsync(to + r.at, hooksStage.data() + from, r.n*sizeof(scalar),
                                      cudaMemcpyDeviceToDevice, cudaStreamPerThread), what);
            from += r.n;
        }
        cudaCheck(cudaStreamSynchronize(cudaStreamPerThread), what);
    };
    // the empty faces' entries: a constant, the face's cell, or (factor * the cell's value) times a zero
    const auto emptySet = [&](
        scalar* o,
        scalar value,
        const char* name)
    {
        const int nB = dm.nBndFaces;
        emptyFacesSetKernel<<<(nB + 255)/256, 256>>>(
            nB,
            dm.bndIsEmpty.data(),
            hooksEmptyWrong == name ? scalar(1) : value,
            o);
        cudaCheck(cudaGetLastError(), "emptyFacesSet");
    };
    const auto emptyMirror = [&](
        scalar* o,
        const DeviceBuffer<scalar>& cells,
        const char* name)
    {
        if (hooksEmptyWrong == name)
        {
            emptySet(o, scalar(1), name);
            return;
        }
        const int nB = dm.nBndFaces;
        mirrorEmptyScalarKernel<<<(nB + 255)/256, 256>>>(
            nB,
            dm.bndIsEmpty.data(),
            dm.bndCell.data(),
            cells.data(),
            o,
            1);
        cudaCheck(cudaGetLastError(), "mirrorEmptyScalar");
    };
    const auto emptyCellTimesZero = [&](
        scalar* o,
        const DeviceBuffer<scalar>& cells,
        scalar factor,
        const char* name)
    {
        const int nB = dm.nBndFaces;
        emptyFacesCellTimesKernel<<<(nB + 255)/256, 256>>>(
            nB,
            dm.bndIsEmpty.data(),
            dm.bndCell.data(),
            cells.data(),
            factor,
            hooksEmptyWrong == name ? scalar(1) : scalar(0),
            o);
        cudaCheck(cudaGetLastError(), "emptyFacesCellTimes");
    };
    // BRAE_CONTROL_HOOKS_EMPTY_CHECK: `d` from `offset` on is the host's whole build `want`, bit for bit
    const auto hooksHeld = [&](
        const char* what,
        const DeviceBuffer<scalar>& d,
        std::size_t offset,
        const std::vector<scalar>& want)
    {
        const std::vector<scalar> got = d.host();
        const bool sized = got.size() == offset + want.size();
        if (sized && (want.empty()
                   || std::memcmp(got.data() + offset, want.data(), want.size()*sizeof(scalar)) == 0))
        {
            static std::map<std::string, long> calls;
            const long n = ++calls[what];
            long decade = 1;
            while (decade*10 <= n)
            {
                decade *= 10;
            }
            if (n == decade)
            {
                std::printf("  hooks empty check: %s, %zu boundary faces the host's whole build, bitwise "
                            "(%ld calls)\n", what, want.size(), n);
            }
            return;
        }
        std::size_t at = 0;
        while (sized && at < want.size() && std::memcmp(&got[offset + at], &want[at], sizeof(scalar)) == 0)
        {
            ++at;
        }
        char line[320];
        std::snprintf(line, sizeof(line), "brae interFoam: BRAE_CONTROL_HOOKS_EMPTY_CHECK: %s, boundary face %zu "
                      "of %zu (the device holds %zu): the device holds %.17g, the host builds %.17g.", what, at,
                      want.size(), got.size() - (sized ? offset : 0),
                      (sized && at < want.size()) ? got[offset + at] : 0.0, at < want.size() ? want[at] : 0.0);
        throw std::runtime_error(line);
    };
    const auto poisonEmptyLists = [&](std::vector<std::vector<scalar>>& b)
    {
        for (std::size_t pi = 0; pi < fvp.size() && pi < b.size(); ++pi)
        {
            if (fvp[pi].type != "empty") continue;
            b[pi].assign(b[pi].size(), std::numeric_limits<scalar>::quiet_NaN());
        }
    };
    // alpha's patch values onto the device, three ways:
    //   evaluated  the caller's OpenFOAM statement evaluates the patches: the host's evaluate here, and an empty
    //              face's entry mirrored from `cells`, the device's alpha the host has just taken
    //   stored     nothing is evaluated: the stored values go up, and an empty face's entry is the one the last
    //              mirroring call left (`cells` null)
    //   relaxed    the caller has made the relaxed corrector's evaluate and assignment (relaxBoundary): the values
    //              go up, and an empty face's entry is mirrored from `cells`, the RELAXED cells
    enum class AlphaUp
    {
        evaluated,
        stored,
        relaxed
    };
    auto alphaBoundaryUp = [&](
        const HooksEmptyPlan& ep,
        AlphaUp how,
        const DeviceBuffer<scalar>* cells,
        DeviceBuffer<scalar>& aBnd)
    {
        const bool evaluates = how == AlphaUp::evaluated;
        if (!ep.kept)
        {
            if (evaluates)
            {
                f.alpha1.evaluateBoundary();
            }
            aBnd.copyFrom(patchValues(f.alpha1, fvp));
            return;
        }
        if (evaluates && hooksEmptyCheck)
        {
            f.alpha1.evaluateBoundary();
        }
        else if (evaluates)
        {
            f.alpha1.evaluateBoundaryWhere(notEmptyPatch);
        }
        if (cells)
        {
            aBnd.resize(ep.nBndAll);
        }
        else if (aBnd.size() != ep.nBndAll)
        {
            throw std::runtime_error("brae interFoam: alpha's stored patch values are asked for a device array "
                                     "that holds no empty face's entry yet.");
        }
        runsUp(aBnd.data(), packValues(f.alpha1), ep, "alpha's patch values");
        if (cells)
        {
            emptyMirror(aBnd.data(), *cells, how == AlphaUp::relaxed ? "alphaRelaxed" : "alpha");
        }
        if (hooksEmptyCheck)
        {
            const char* what = how == AlphaUp::evaluated ? "alpha's patch values, evaluated"
                             : how == AlphaUp::stored ? "alpha's patch values, stored"
                             : "alpha's patch values, relaxed";
            hooksHeld(what, aBnd, 0, patchValues(f.alpha1, fvp));
        }
        else if (hooksEmptyPoison)
        {
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (fvp[pi].type != "empty") continue;
                f.alpha1.boundary[pi]->setValue(std::vector<scalar>(
                    static_cast<std::size_t>(fvp[pi].size), std::numeric_limits<scalar>::quiet_NaN()));
            }
        }
    };
    auto mixtureBoundary = [&](const HooksEmptyPlan& ep)
    {
        const bool leftOut = ep.kept && !hooksEmptyCheck;
        updateMixtureBoundary(f, fvp, leftOut ? MixturePatches::notEmpty : MixturePatches::all);
        if (leftOut && hooksEmptyPoison)
        {
            poisonEmptyLists(f.rhoBnd);
            poisonEmptyLists(f.muBnd);
            poisonEmptyLists(f.nuBnd);
        }
    };
    auto normalUp = [&](
        const HooksEmptyPlan& ep,
        const SurfaceScalarField& nHb,
        DeviceBuffer<scalar>& nBnd)
    {
        if (!ep.kept)
        {
            nBnd.copyFrom(flattenPatches(nHb.boundary, fvp));
            return;
        }
        nBnd.resize(ep.nBndAll);
        runsUp(nBnd.data(), packLists(nHb.boundary), ep, "the boundary normal");
        emptySet(nBnd.data(), scalar(0), "normal");
        if (hooksEmptyCheck)
        {
            hooksHeld("the boundary normal", nBnd, 0, flattenPatches(nHb.boundary, fvp));
        }
    };
    // the host's lists the hooks left for an empty patch, made what a whole build holds: alpha's values from
    // the cells the last hook took, the mixture's boundary from those
    auto hooksHostWhole = [&]()
    {
        f.alpha1.evaluateBoundaryWhere(emptyPatch);
        updateMixtureBoundary(f, fvp, MixturePatches::emptyOnly);
    };
