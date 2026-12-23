// the jump pairs' jump (fan, fixedJump, uniformJump, porousBafflePressure, the AMI jumps)
// In place in device_simple_foam.cu, at namespace scope.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
    void DeviceSimpleSolver::setAmiJumpPair(
        const AmiJumpPair& f,
        const std::vector<scalar>& Jown,
        std::vector<scalar>& into) const
    {
        for (label i = 0; i < f.nOwn; ++i)
        {
            into[static_cast<std::size_t>(f.ownStart + i)] = Jown[static_cast<std::size_t>(i)];
        }
        // the non-owner's jump(): cyclicAMIPatch().interpolate(nbrPatch.jump()), the owner's jump AMI-interpolated onto
        // this side (fixedJumpAMIFvPatchField.C:113-133), and patchNeighbourField negates it there (jumpCyclicAMI
        // FvPatchField.C:126-130)
        for (label i = 0; i < f.nNbr; ++i)
        {
            scalar v = 0;
            const label b = f.nbrOff[static_cast<std::size_t>(i)];
            const label e = f.nbrOff[static_cast<std::size_t>(i) + 1];
            for (label k = b; k < e; ++k)
            {
                v += f.nbrW[static_cast<std::size_t>(k)]*Jown[static_cast<std::size_t>(f.nbrFace[static_cast<std::size_t>(k)])];
            }
            into[static_cast<std::size_t>(f.nbrStart + i)] = -v;
        }
    }

    void DeviceSimpleSolver::computeFanJump()
    {
        // uniformJumpAMI: the owner's jumpTable(t) at this assembly's time (uniformJumpAMIFvPatchField.C:107-121);
        // fixedJumpAMI is held from construction. CONTROL BRAE_CONTROL_UNIFORM_JUMP_FROZEN=1, as the cyclic's: the table
        // read at the first assembly's time and held
        if (!amiJumpPairs_.empty() && pAmiJump_.size())
        {
            static const bool frozen = std::getenv("BRAE_CONTROL_UNIFORM_JUMP_FROZEN") != nullptr;
            static const scalar firstTime = time_;
            for (const AmiJumpPair& f : amiJumpPairs_)
            {
                if (f.spec.kind != JumpCyclicSpec::Kind::Uniform)
                {
                    continue;
                }
                const std::vector<scalar> J(static_cast<std::size_t>(f.nOwn), f.spec.table.value(frozen ? firstTime : time_));
                setAmiJumpPair(f, J, pAmiJumpPending_);
            }
        }
        if (fanPairs_.empty() || !pJump_.size())
        {
            return;
        }
        const std::vector<scalar> phiCyc = cyc_.phi.host();
        // rhoSimpleFoam's mass flux: a fan's and a porousBafflePressure's jump read it divided by rho's patch value on the
        // owner side (setCompressible), the registered rho's (th_.rho) as this corrector finds it
        std::vector<scalar> rhoCells;
        if (compressible_)
        {
            rhoCells = th_.rho.host();
        }
        for (FanPair& f : fanPairs_)
        {
            std::vector<scalar> phip(phiCyc.begin() + f.ownStart, phiCyc.begin() + f.ownStart + f.n);
            // mode nonDimensional reads rpm and dm at the step's time (fanFvPatchFields.C:125-126)
            f.curve.setTime(time_);
            // fixedJump: held from construction; uniformJump and porousBafflePressure: their own rule (jumpPairJump)
            if (!f.isFan && f.spec.kind == JumpCyclicSpec::Kind::Fixed)
            {
                continue;
            }
            std::vector<scalar> rhoB;
            if (compressible_ && (f.isFan || f.spec.kind == JumpCyclicSpec::Kind::Porous))
            {
                rhoB = jumpPairRho(f, rhoCells);
            }
            // fanFvPatchFields.C:55-64: volFlowRate = max(phi_p, 0), divided by rho_p under a mass flux
            if (f.isFan && !rhoB.empty())
            {
                for (label i = 0; i < f.n; ++i)
                {
                    phip[static_cast<std::size_t>(i)] /= rhoB[static_cast<std::size_t>(i)];
                }
            }
            const std::vector<scalar> J = f.isFan ? f.curve.jump(fvp_[static_cast<std::size_t>(f.ownPatch)], phip)
                                                  : jumpPairJump(f, phip, rhoB);
            for (label i = 0; i < f.n; ++i)
            {
                pJumpPending_[static_cast<std::size_t>(f.ownStart + i)] = J[static_cast<std::size_t>(i)];
                pJumpPending_[static_cast<std::size_t>(f.nbrStart + i)] = -J[static_cast<std::size_t>(i)];
            }
        }
    }

    std::vector<scalar> DeviceSimpleSolver::jumpPairJump(
        const FanPair& f,
        const std::vector<scalar>& phip,
        const std::vector<scalar>& rhoB) const
    {
        const FvPatch& pp = fvp_[static_cast<std::size_t>(f.ownPatch)];
        const std::size_t n = static_cast<std::size_t>(f.n);
        std::vector<scalar> J(n, scalar(0));
        if (f.spec.kind == JumpCyclicSpec::Kind::Uniform)
        {
            // uniformJumpFvPatchField.C:111-125: setJump(jumpTable(t)) with t the time of this assembly.
            // CONTROL BRAE_CONTROL_UNIFORM_JUMP_FROZEN=1: the table read at the first assembly's time and held
            static const bool frozen = std::getenv("BRAE_CONTROL_UNIFORM_JUMP_FROZEN") != nullptr;
            static const scalar firstTime = time_;
            const scalar v = f.spec.table.value(frozen ? firstTime : time_);
            std::fill(J.begin(), J.end(), v);
            return J;
        }
        // porousBafflePressureFvPatchField.C:137-180, the shared law (porousBafflePressureJump): a kinematic p takes the
        // jump as it is, rhoSimpleFoam's p in Pa under its mass flux times rho_p (:174-180). nu_p is the constant laminar
        // nu, mu_b/rho_p under the mass flux (setCompressible refuses a Sutherland mu)
        const bool massFlux = !rhoB.empty();
        std::vector<scalar> nu(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            nu[i] = massFlux ? tc_.mu0/rhoB[i] : ctl_.nu;
        }
        return porousBafflePressureJump(f.spec, pp, phip, rhoB, nu, massFlux, massFlux);
    }

    std::vector<scalar> DeviceSimpleSolver::jumpPairRho(
        const FanPair& f,
        const std::vector<scalar>& rhoCells) const
    {
        // before the first rho.relax() of a start with no rho file: createFields' copy of thermo.rho() on the pair
        // (revalidateAfterThermo). After it, and from a rho file (its cyclic patch evaluates on construction,
        // cyclicFvPatchField.C:75-78): the coupled evaluate of the cells, w rho_own + (1 - w) rho_nbr
        // (coupledFvPatchField.C:134-152). CONTROL BRAE_CONTROL_JUMP_PAIR_RHO_OWN_CELL=1: the owner cell's rho
        static const bool ownCell = std::getenv("BRAE_CONTROL_JUMP_PAIR_RHO_OWN_CELL") != nullptr;
        // under SIMPLEC the pressure stage starts from pcEqn.H:1's `rho = thermo.rho()`, which copies thermo's patch values
        // onto the pair (GeometricField::operator=), so both of this iteration's calcFanJump reads (the assembly's and,
        // with a pressure limit, the evaluate after it) find thermo's rho(p_b, T_b), whatever rho.relax() left before
        if (!f.rhoThermo.empty() && !ownCell)
        {
            return f.rhoThermo;
        }
        if (!pairRhoRelaxed_ && !f.rhoStart.empty() && !ownCell)
        {
            return f.rhoStart;
        }
        std::vector<scalar> r(static_cast<std::size_t>(f.n));
        for (std::size_t i = 0; i < r.size(); ++i)
        {
            const scalar ro = rhoCells[static_cast<std::size_t>(f.ownCells[i])];
            const scalar rn = rhoCells[static_cast<std::size_t>(f.nbrCells[i])];
            r[i] = ownCell ? ro : f.ownW[i]*ro + (scalar(1) - f.ownW[i])*rn;
        }
        return r;
    }

    void DeviceSimpleSolver::formPairRhoThermo()
    {
        // pcEqn.H:1 copies heRhoThermo's rho_ onto the registered rho, patch values included, and heRhoThermo::calculate
        // formed rho_ on the pair as rho(p_b, T_b) at this iteration's EEqn thermo.correct() (heRhoThermo.C:102-140):
        // perfectGas, p_b/(R T_b) (setCompressible refuses the rest). T_b is T's coupled evaluate of the solved cells,
        // w T_own + (1 - w) T_nbr (coupledFvPatchField.C:134-152; he_b's, inverted, for hConst). p_b is p's owner-side
        // patch value as EEqn found it, untouched since the last pressure stage: on the first iteration the `value` the
        // fan read at construction (nothing evaluates p before it); after a pressure stage the jump cyclic's evaluate,
        // w p_own + (1 - w)(p_nbr - J) with J the owner's jump (jumpCyclicFvPatchField.C:95-128), which p.relax()'s blend
        // replaces by the plain interpolation of the relaxed cells (GeometricField.C:1094, coupled re-evaluation) unless
        // pressureControl's limit evaluates p again after it (pcEqn.H:96-104: true whenever pMin or pMax is set).
        // CONTROL BRAE_CONTROL_SIMPLEC_PAIR_RHO_RELAXED=1: not formed, the coupled evaluate of the relaxed cells read under
        // SIMPLEC as under SIMPLE (the release's reading)
        // A fan naming `rho thermo:rho` reads that field itself (fanFvPatchFields.C:60-64), heRhoThermo's rho_ as the same
        // EEqn thermo.correct() formed it, under SIMPLE too. CONTROL BRAE_CONTROL_FAN_RHO_REGISTERED=1: such a fan reads
        // the registered rho, the name dropped (the release's reading)
        static const bool relaxedRead = std::getenv("BRAE_CONTROL_SIMPLEC_PAIR_RHO_RELAXED") != nullptr;
        static const bool fanRegistered = std::getenv("BRAE_CONTROL_FAN_RHO_REGISTERED") != nullptr;
        const auto reads = [&](const FanPair& f)
        {
            return ctl_.consistent ? !relaxedRead : (f.isFan && f.curve.thermoRho && !fanRegistered);
        };
        const bool first = pairRhoThermoForms_ == 0;
        ++pairRhoThermoForms_;
        const bool carriesJump = !ctl_.relaxFieldPNamed || rc_.limitMaxP || rc_.limitMinP;
        // only the pairs' owner and neighbour cells come down, gathered on the device: every pair's owner cells, then its
        // neighbour cells, in fanPairs_ order (pairCellStart_ holds each pair's offset), listed once
        if (first)
        {
            std::vector<label> cells;
            pairCellStart_.clear();
            for (const FanPair& f : fanPairs_)
            {
                pairCellStart_.push_back(cells.size());
                cells.insert(cells.end(), f.ownCells.begin(), f.ownCells.begin() + f.n);
                cells.insert(cells.end(), f.nbrCells.begin(), f.nbrCells.begin() + f.n);
            }
            pairCells_ = DeviceBuffer<label>(cells);
        }
        deviceGatherCells(th_.T, pairCells_, pairT_);
        deviceGatherCells(dp_, pairCells_, pairP_);
        const std::vector<scalar> Tg = pairT_.host();
        const std::vector<scalar> pg = pairP_.host();
        const bool applied = pJump_.size() > 0 && !pJumpHost_.empty();
        for (std::size_t fi = 0; fi < fanPairs_.size(); ++fi)
        {
            FanPair& f = fanPairs_[fi];
            if ((!f.isFan && f.spec.kind != JumpCyclicSpec::Kind::Porous) || !reads(f))
            {
                f.rhoThermo.clear();
                continue;
            }
            const std::size_t n = static_cast<std::size_t>(f.n);
            const std::size_t own0 = pairCellStart_[fi];
            const std::size_t nbr0 = own0 + n;
            f.rhoThermo.resize(n);
            for (std::size_t i = 0; i < n; ++i)
            {
                const scalar Tb = f.ownW[i]*Tg[own0 + i] + (scalar(1) - f.ownW[i])*Tg[nbr0 + i];
                scalar pb;
                if (first && f.pStart.size() == n)
                {
                    pb = f.pStart[i];
                }
                else
                {
                    const scalar J = (applied && carriesJump) ? pJumpHost_[static_cast<std::size_t>(f.ownStart) + i]
                                                              : scalar(0);
                    pb = f.ownW[i]*pg[own0 + i] + (scalar(1) - f.ownW[i])*(pg[nbr0 + i] - J);
                }
                f.rhoThermo[i] = pb/(tc_.R*Tb);
            }
        }
    }

    void DeviceSimpleSolver::setJumpPairStartPressure(const std::vector<std::pair<label, std::vector<scalar>>>& byOwnerPatch)
    {
        for (const auto& b : byOwnerPatch)
        {
            for (FanPair& f : fanPairs_)
            {
                if (f.ownPatch == b.first && b.second.size() == static_cast<std::size_t>(f.n))
                {
                    f.pStart = b.second;
                }
            }
        }
    }

    bool DeviceSimpleSolver::applyFanJump()
    {
        // CONTROL BRAE_CONTROL_FAN_JUMP_FROM_PHIHBYA=1: the jump from the pair's flux as it stands here, phiHbyA's
        static const bool fromPhiHbyA = std::getenv("BRAE_CONTROL_FAN_JUMP_FROM_PHIHBYA") != nullptr;
        if (fromPhiHbyA)
        {
            computeFanJump();
        }
        bool moved = false;
        if (!amiJumpPairs_.empty() && pAmiJump_.size() && pAmiJumpPending_ != pAmiJumpHost_)
        {
            pAmiJumpHost_ = pAmiJumpPending_;
            pAmiJump_.copyFrom(pAmiJumpHost_);
            moved = true;
        }
        if (fanPairs_.empty() || !pJump_.size() || pJumpPending_ == pJumpHost_)
        {
            return moved;
        }
        pJumpHost_ = pJumpPending_;
        // same size, so the same device block: a captured graph that reads pJump_ reads the new values
        pJump_.copyFrom(pJumpHost_);
        return true;
    }
