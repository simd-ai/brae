// swirlFanVelocity
// In place in device_simple_foam.cu, at namespace scope.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
    void DeviceSimpleSolver::uploadSwirlJump()
    {
        if (swirlPairs_.empty())
        {
            return;
        }
        std::vector<scalar> h[3];
        for (int k = 0; k < 3; ++k)
        {
            h[k].assign(static_cast<std::size_t>(cyc_.n), scalar(0));
        }
        for (const SwirlPair& s : swirlPairs_)
        {
            for (label i = 0; i < s.n; ++i)
            {
                const vector& J = s.jump[static_cast<std::size_t>(i)];
                const scalar c[3] = {J.x, J.y, J.z};
                for (int k = 0; k < 3; ++k)
                {
                    h[k][static_cast<std::size_t>(s.ownStart + i)] = c[k];
                    h[k][static_cast<std::size_t>(s.nbrStart + i)] = -c[k];
                }
            }
        }
        for (int k = 0; k < 3; ++k)
        {
            cyc_.uJump[k].copyFrom(h[k]);
        }
    }

    void DeviceSimpleSolver::setSwirlStartPressure(const std::vector<std::pair<label, std::vector<scalar>>>& byPatch)
    {
        for (SwirlPair& s : swirlPairs_)
        {
            for (const auto& e : byPatch)
            {
                if (e.first != s.ownPatch && e.first != s.nbrPatch)
                {
                    continue;
                }
                if (static_cast<label>(e.second.size()) != s.n)
                {
                    throw std::runtime_error("brae: p's `value` on the swirlFanVelocity pair's patch '"
                                             + fvp_[static_cast<std::size_t>(e.first)].name + "' has "
                                             + std::to_string(e.second.size()) + " values on a patch of "
                                             + std::to_string(s.n) + " faces.");
                }
                (e.first == s.ownPatch ? s.pOwn : s.pNbr) = e.second;
            }
        }
    }

    std::vector<std::pair<label, std::vector<scalar>>> DeviceSimpleSolver::jumpPatchStartValues(
        const FieldData<scalar>& pFd,
        const std::vector<FvPatch>& fvp)
    {
        std::vector<std::pair<label, std::vector<scalar>>> out;
        for (const PatchFieldData<scalar>& pd : pFd.boundary)
        {
            const bool jumpType = pd.type == "fan" || pd.type == "fixedJump" || pd.type == "uniformJump"
                               || pd.type == "porousBafflePressure";
            if (!jumpType || !pd.hasValue)
            {
                continue;
            }
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (fvp[pi].name != pd.name)
                {
                    continue;
                }
                const std::size_t n = static_cast<std::size_t>(fvp[pi].size);
                std::vector<scalar> v = pd.valueUniform ? std::vector<scalar>(n, pd.uniformValue) : pd.values;
                if (v.size() == n)
                {
                    out.push_back({static_cast<label>(pi), std::move(v)});
                }
            }
        }
        return out;
    }

    void DeviceSimpleSolver::setHeldPressureFaces(const FieldData<scalar>& pFd, const std::vector<FvPatch>& fvp)
    {
        if (compressible_ || dbP_.n == 0)
        {
            return;
        }
        std::vector<label> mask(static_cast<std::size_t>(dbP_.n), 0);
        std::vector<scalar> start;
        bool anyHeld = false, anyStart = false;
        // p relaxed in some iteration of the run: only then can a held face differ from its evaluate
        const bool relaxed = ctl_.relaxP < 1 || ctl_.relaxPFinal < 1;
        label off = 0;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type))
            {
                continue;
            }
            const std::size_t n = static_cast<std::size_t>(fvp[pi].size);
            for (const PatchFieldData<scalar>& pd : pFd.boundary)
            {
                if (pd.name != fvp[pi].name)
                {
                    continue;
                }
                const bool snGrad = pd.type == "fixedFluxPressure" || pd.type == "fixedFluxExtrapolatedPressure";
                if (!snGrad && pd.type != "inletOutlet" && pd.type != "outletInlet")
                {
                    break;
                }
                for (std::size_t i = 0; i < n; ++i)
                {
                    mask[static_cast<std::size_t>(off) + i] = 1;
                }
                anyHeld = true;
                if (snGrad && relaxed && pd.hasValue && pd.hasGradient)
                {
                    const std::vector<scalar> v = pd.valueUniform ? std::vector<scalar>(n, pd.uniformValue) : pd.values;
                    if (v.size() != n)
                    {
                        throw std::runtime_error("brae: p's `value` on patch '" + pd.name + "' gives "
                                                 + std::to_string(v.size()) + " values for " + std::to_string(n)
                                                 + " faces.");
                    }
                    if (start.empty())
                    {
                        DeviceBuffer<scalar> pb;
                        deviceBCValue(dbP_, dp_, pb);
                        start = pb.host();
                    }
                    for (std::size_t i = 0; i < n; ++i)
                    {
                        start[static_cast<std::size_t>(off) + i] = v[i];
                    }
                    anyStart = true;
                }
                break;
            }
            off += fvp[pi].size;
        }
        if (off != dbP_.n)
        {
            throw std::runtime_error("brae: p's held faces do not span the device boundary");
        }
        if (!anyHeld)
        {
            return;
        }
        pHeldMask_.copyFrom(mask);
        if (anyStart)
        {
            // only the fixedFluxPressure faces that read a value differ from their evaluate here
            std::vector<label> startMask(mask.size(), 0);
            const std::vector<label> sg = dbP_.snGradMask.host();
            for (std::size_t j = 0; j < mask.size(); ++j)
            {
                startMask[j] = (mask[j] && j < sg.size() && sg[j]) ? 1 : 0;
            }
            DeviceBuffer<scalar> pb;
            deviceBCValue(dbP_, dp_, pb);
            std::vector<scalar> held = pb.host();
            for (std::size_t j = 0; j < held.size(); ++j)
            {
                if (startMask[j])
                {
                    held[j] = start[j];
                }
            }
            pHeld_.copyFrom(held);
            pHeldStartMask_.copyFrom(startMask);
            pHeldStart_ = true;
            pHeldValid_ = true;
        }
    }

    void DeviceSimpleSolver::evaluateSwirlPressure()
    {
        if (swirlPairs_.empty())
        {
            return;
        }
        const std::vector<scalar> pc = dp_.host();
        const bool applied = pJump_.size() > 0 && !pJumpHost_.empty();
        for (SwirlPair& s : swirlPairs_)
        {
            for (label i = 0; i < s.n; ++i)
            {
                const std::size_t k = static_cast<std::size_t>(i);
                const scalar J = applied ? pJumpHost_[static_cast<std::size_t>(s.ownStart + i)] : scalar(0);
                const scalar po = pc[static_cast<std::size_t>(s.ownCells[k])];
                const scalar pn = pc[static_cast<std::size_t>(s.nbrCells[k])];
                s.pOwn[k] = s.ownW[k]*po + (scalar(1) - s.ownW[k])*(pn - J);
                s.pNbr[k] = s.nbrW[k]*pn + (scalar(1) - s.nbrW[k])*(po + J);
            }
        }
    }

    void DeviceSimpleSolver::updateSwirlJump(
        scalar t,
        bool afterPressure)
    {
        if (swirlPairs_.empty())
        {
            return;
        }
        static const bool ignored = std::getenv("BRAE_CONTROL_SWIRL_JUMP_IGNORED") != nullptr;
        if (ignored)
        {
            return;
        }
        for (SwirlPair& s : swirlPairs_)
        {
            if (!compressible_)
            {
                s.jump = swirlFanJump(s.spec, t, s.pOwn, s.pNbr, s.tanDir, s.rMag);
                continue;
            }
            // rhoSimpleFoam's phi is a mass flux, so deltaP is divided by rho's patch value on the owner side
            // (swirlFanVelocityFvPatchField.C:55-58), as it stands at this read (swirlPairRho)
            const std::vector<scalar> rhoB = swirlPairRho(s, afterPressure);
            s.jump = swirlFanJump(s.spec, t, s.pOwn, s.pNbr, s.tanDir, s.rMag, &rhoB);
            if (!afterPressure)
            {
                s.pOwnThermo = s.pOwn;
            }
        }
        uploadSwirlJump();
    }

    std::vector<scalar> DeviceSimpleSolver::swirlPairRho(
        const SwirlPair& s,
        bool afterPressure) const
    {
        const std::size_t n = static_cast<std::size_t>(s.n);
        std::vector<scalar> r(n);
        if (afterPressure)
        {
            // pcEqn.H:1's `rho = thermo.rho()` copied heRhoThermo's rho_ onto the registered rho, patch values included
            // (setCompressible refuses pEqn.H and hePsiThermo): on the pair rho(p_b, T_b) as this iteration's EEqn
            // thermo.correct() formed it (heRhoThermo.C:102-140), p_b the owner's value the momentum assembly found (p
            // has not moved between them) and T_b = THE(he_b), he_b the coupled evaluate of the solved he, which for an
            // hConst perfectGas is the same interpolation of T's cells, rho = p/(R T) (perfectGasI.H)
            const std::vector<scalar> Tc = th_.T.host();
            for (std::size_t i = 0; i < n; ++i)
            {
                const scalar To = Tc[static_cast<std::size_t>(s.ownCells[i])];
                const scalar Tn = Tc[static_cast<std::size_t>(s.nbrCells[i])];
                const scalar Tb = s.ownW[i]*To + (scalar(1) - s.ownW[i])*Tn;
                r[i] = s.pOwnThermo[i]/(tc_.R*Tb);
            }
            return r;
        }
        // the momentum assembly: before the first rho.relax() of a start with no rho file, createFields' copy of thermo's
        // rho(p_b, T_b) (rhoStart, revalidateAfterThermo); after it, and from a rho file (its cyclic patch evaluates on
        // construction, cyclicFvPatchField.C:75-78), the coupled evaluate of the registered rho's cells, w rho_own +
        // (1 - w) rho_nbr (coupledFvPatchField.C:134-152), which rho.relax() leaves (GeometricField.C:1094,
        // GeometricFieldFunctions.C:99)
        if (!pairRhoRelaxed_ && !s.rhoStart.empty())
        {
            return s.rhoStart;
        }
        const std::vector<scalar> rc = th_.rho.host();
        for (std::size_t i = 0; i < n; ++i)
        {
            const scalar ro = rc[static_cast<std::size_t>(s.ownCells[i])];
            const scalar rn = rc[static_cast<std::size_t>(s.nbrCells[i])];
            r[i] = s.ownW[i]*ro + (scalar(1) - s.ownW[i])*rn;
        }
        return r;
    }

    std::map<std::string, std::pair<std::vector<vector>, std::vector<vector>>> DeviceSimpleSolver::swirlPatchValues(
        const std::vector<FvPatch>& fvp) const
    {
        std::map<std::string, std::pair<std::vector<vector>, std::vector<vector>>> out;
        if (swirlPairs_.empty())
        {
            return out;
        }
        const std::vector<scalar> u[3] = {Uk_[0].host(), Uk_[1].host(), Uk_[2].host()};
        const auto cellU = [&](label c)
        {
            const std::size_t j = static_cast<std::size_t>(c);
            return vector{u[0][j], u[1][j], u[2][j]};
        };
        for (const SwirlPair& s : swirlPairs_)
        {
            const std::size_t n = static_cast<std::size_t>(s.n);
            std::vector<vector> vo(n);
            std::vector<vector> vn(n);
            for (std::size_t i = 0; i < n; ++i)
            {
                const vector& J = s.jump[i];
                const vector Uo = cellU(s.ownCells[i]);
                const vector Un = cellU(s.nbrCells[i]);
                vo[i] = s.ownW[i]*Uo + (scalar(1) - s.ownW[i])*(Un - J);
                vn[i] = s.nbrW[i]*Un + (scalar(1) - s.nbrW[i])*(Uo + J);
            }
            out[fvp[static_cast<std::size_t>(s.ownPatch)].name] = {vo, s.jump};
            out[fvp[static_cast<std::size_t>(s.nbrPatch)].name] = {vn, {}};   // the neighbour writes no jump
        }
        return out;
    }

    std::map<std::string, std::string> DeviceSimpleSolver::swirlWriteEntries(int precision) const
    {
        std::map<std::string, std::string> out;
        for (const SwirlPair& s : swirlPairs_)
        {
            out[fvp_[static_cast<std::size_t>(s.ownPatch)].name] = swirlFanWriteTail(s.spec, precision);
        }
        return out;
    }
