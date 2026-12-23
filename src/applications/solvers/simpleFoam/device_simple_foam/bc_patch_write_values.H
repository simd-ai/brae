// the patch values written with p: fixedFluxPressure's gradient, the fans' jump
// In place in device_simple_foam.cu, at namespace scope.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
    std::map<std::string, std::vector<scalar>> DeviceSimpleSolver::fixedFluxPressureGradients(
        const std::vector<FvPatch>& fvp) const
    {
        std::map<std::string, std::vector<scalar>> out;
        if (dbP_.nSnGradFaces == 0)
        {
            return out;
        }
        const std::vector<label> mask = dbP_.snGradMask.host();
        const std::vector<scalar> g = dbP_.refGrad.host();
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type) || fvp[pi].size == 0)
            {
                continue;
            }
            const std::size_t st = static_cast<std::size_t>(patchStart_[pi]);
            if (!mask[st])
            {
                continue;
            }
            out[fvp[pi].name] = std::vector<scalar>(g.begin() + static_cast<std::ptrdiff_t>(st),
                                                    g.begin() + static_cast<std::ptrdiff_t>(st + static_cast<std::size_t>(fvp[pi].size)));
        }
        return out;
    }

    std::map<std::string, std::pair<std::vector<scalar>, std::vector<scalar>>> DeviceSimpleSolver::fanPatchValues(
        const std::vector<FvPatch>& fvp) const
    {
        std::map<std::string, std::pair<std::vector<scalar>, std::vector<scalar>>> out;
        // a jump cyclicAMI pair: each side's evaluate, w*p_own + (1 - w)*(interp(p) - jump) (coupledFvPatchField::
        // evaluate over jumpCyclicAMIFvPatchField::patchNeighbourField, :96-133), and the owner's jump, which
        // fixedJumpAMIFvPatchField::write writes on the owner side only (:163-175)
        if (!amiJumpPairs_.empty() && hasAMI_)
        {
            DeviceBuffer<scalar> fv;
            deviceAmiFaceValue(ami_, dp_, fv, pAmiJumpPtr());
            const std::vector<scalar> h = fv.host();
            const bool appliedAmi = pAmiJump_.size() > 0;
            for (const AmiJumpPair& f : amiJumpPairs_)
            {
                const auto o = h.begin() + f.ownStart;
                const auto nb = h.begin() + f.nbrStart;
                std::vector<scalar> jo(static_cast<std::size_t>(f.nOwn), scalar(0));
                if (appliedAmi)
                {
                    jo.assign(pAmiJumpHost_.begin() + f.ownStart, pAmiJumpHost_.begin() + f.ownStart + f.nOwn);
                }
                out[fvp[static_cast<std::size_t>(f.ownPatch)].name] = {std::vector<scalar>(o, o + f.nOwn), jo};
                out[fvp[static_cast<std::size_t>(f.nbrPatch)].name] = {std::vector<scalar>(nb, nb + f.nNbr), {}};
            }
        }
        if (fanPairs_.empty())
        {
            return out;
        }
        const std::vector<scalar> pc = dp_.host();
        const bool applied = pJump_.size() > 0;
        for (const FanPair& f : fanPairs_)
        {
            const std::size_t n = static_cast<std::size_t>(f.n);
            std::vector<scalar> vo(n);
            std::vector<scalar> vn(n);
            std::vector<scalar> jo(n);
            for (std::size_t i = 0; i < n; ++i)
            {
                const scalar J = applied ? pJumpHost_[static_cast<std::size_t>(f.ownStart) + i] : scalar(0);
                const scalar po = pc[static_cast<std::size_t>(f.ownCells[i])];
                const scalar pn = pc[static_cast<std::size_t>(f.nbrCells[i])];
                vo[i] = f.ownW[i]*po + (scalar(1) - f.ownW[i])*(pn - J);
                vn[i] = f.nbrW[i]*pn + (scalar(1) - f.nbrW[i])*(po + J);
                jo[i] = J;
            }
            out[fvp[static_cast<std::size_t>(f.ownPatch)].name] = {vo, jo};
            out[fvp[static_cast<std::size_t>(f.nbrPatch)].name] = {vn, {}};   // the neighbour writes no jump
        }
        return out;
    }
