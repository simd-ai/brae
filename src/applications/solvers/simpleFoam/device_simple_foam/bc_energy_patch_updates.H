// T's per-step updates: heat addition, fixed patch T, expressions
// In place in device_simple_foam.cu, at namespace scope.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
    void DeviceSimpleSolver::setTHeatAddition(const std::vector<THeatAdditionPatch>& patches)
    {
        tHeat_.clear();
        if (patches.empty()) return;
        const std::size_t nB = static_cast<std::size_t>(dbHe_.n);
        if (!compressible_
            || TFixMask_.size() != nB
            || TFixBnd_.size() != nB
            || dbHe_.refValue.size() != nB
            || dbHe_.bcType.size() != nB)
        {
            throw std::runtime_error("brae: an outletMappedUniformInletHeatAddition T patch needs the fixed-value T faces "
                                     "(setFixedBoundaryT) and the energy boundary (setCompressible) before it is bound.");
        }
        // thermo.Cp(pp, pT, outletPatchID) (.C:171): hConst's constant Cp; the liquid's Cp(T) is not carried here
        if (tc_.model != ThermoModel::perfectGas)
        {
            throw std::runtime_error("brae: an outletMappedUniformInletHeatAddition T patch under a thermo whose Cp is not "
                                     "hConst's constant: not ported. Refused.");
        }
        const std::vector<label> fixed = TFixMask_.host();
        const std::vector<label> heType = dbHe_.bcType.host();
        for (const THeatAdditionPatch& e : patches)
        {
            const std::size_t first = static_cast<std::size_t>(e.bndOffset);
            const std::size_t n = static_cast<std::size_t>(e.nFaces);
            if (first + n > nB
                || static_cast<std::size_t>(e.outletOffset + e.outletFaces) > nB
                || e.outletMagSf.size() != static_cast<std::size_t>(e.outletFaces))
            {
                throw std::runtime_error("brae: an outletMappedUniformInletHeatAddition T patch: its faces or its outlet's "
                                         "fall outside the device boundary arrays.");
            }
            // The update writes TFixBnd_ and dbHe_.refValue, which only a fixed-value face reads.
            for (std::size_t i = first; i < first + n; ++i)
            {
                if (!fixed[i] || heType[i] != 1)
                {
                    throw std::runtime_error("brae: an outletMappedUniformInletHeatAddition T patch on a face this driver "
                                             "does not hold as a fixed-value T and energy face.");
                }
            }
            tHeat_.push_back(e);
        }
    }

    // outletMappedUniformInletHeatAdditionFvPatchField::updateCoeffs (.C:123-188, src/thermoTools), where rhoSimpleFoam
    // reaches it: the EEqn's fvMatrix constructor, through fixedEnergy's Tw.evaluate() (fixedEnergyFvPatchScalarField.C:
    // 105-109), once an iteration as the expressions above. With the outlet's net flux above SMALL, the flux-weighted mean
    // of the outlet's T values plus Q/(gSum(phi)*gAverage(Cp)), clamped to [TMin, TMax]; otherwise the area-weighted mean.
    // The outlet's T values are the last thermo.correct()'s (heThermo::calculate sets a non-fixed T_b from he_b), the flux
    // the solver's own, a mass flux; Q a constant, so Q(average) is Q. Sums in face order as gSum's. CONTROL
    // BRAE_CONTROL_HEAT_ADDITION_FROZEN=1: never updated, the file's `value` held (the fail-proof of its rows,
    // tests/bc_rows/rows_map.py)
    void DeviceSimpleSolver::updateTHeatAddition()
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_HEAT_ADDITION_FROZEN") != nullptr;
        if (tHeat_.empty() || frozen)
        {
            return;
        }
        DeviceBuffer<scalar> Tb;
        deviceThermoTBoundary(dbP_, dp_, dbHe_, th_.he, tc_, &th_.T, &TFixMask_, &TFixBnd_, Tb);
        const std::vector<scalar> tb = Tb.host();
        const std::vector<scalar> phi = phiBnd_.host();
        for (const THeatAdditionPatch& e : tHeat_)
        {
            // the outlet's (constant) Cp on each of its faces (mapped::heatAdditionT averages it as gAverage does)
            const std::vector<scalar> cp(static_cast<std::size_t>(e.outletFaces), tc_.Cp);
            const scalar T = mapped::heatAdditionT(phi, tb, e.outletOffset, e.outletFaces, e.outletMagSf, cp, e.Q, e.TMin,
                                                   e.TMax);
            setFixedPatchT(static_cast<std::size_t>(e.bndOffset), std::vector<scalar>(static_cast<std::size_t>(e.nFaces), T));
        }
    }

    void DeviceSimpleSolver::setFixedPatchT(
        std::size_t off,
        const std::vector<scalar>& TwNew)
    {
        if (TwNew.empty()) return;
        const std::size_t bytes = TwNew.size() * sizeof(scalar);
        // he_b = HE(p_b, T_b): p_b is read only by the liquid's internal-energy form, e = h(T) - p/rho(T)
        std::vector<scalar> heNew(TwNew.size());
        if (tc_.model == ThermoModel::liquidH2O)
        {
            const EnergyForm form = tc_.internalEnergy ? EnergyForm::sensibleInternalEnergy
                                                       : EnergyForm::sensibleEnthalpy;
            std::vector<scalar> pw(TwNew.size(), scalar(0));
            if (tc_.internalEnergy && dbP_.n == dbHe_.n)
            {
                DeviceBuffer<scalar> pB;
                deviceBCValue(dbP_, dp_, pB);
                cudaCheck(cudaMemcpy(pw.data(), pB.data() + off, bytes, cudaMemcpyDeviceToHost),
                          "T patch p_b D2H");
            }
            for (std::size_t i = 0; i < heNew.size(); ++i)
            {
                heNew[i] = h2oEnergy(form, pw[i], TwNew[i]);
            }
        }
        else
        {
            for (std::size_t i = 0; i < heNew.size(); ++i)
            {
                heNew[i] = hConstTToHe(TwNew[i], tc_);
            }
        }
        cudaCheck(cudaMemcpy(TFixBnd_.data() + off, TwNew.data(), bytes, cudaMemcpyHostToDevice),
                  "T patch value H2D");
        cudaCheck(cudaMemcpy(dbHe_.refValue.data() + off, heNew.data(), bytes, cudaMemcpyHostToDevice),
                  "T patch energy value H2D");
    }

    // uniformFixedValueFvPatchField::updateCoeffs (uniformFixedValueFvPatchField.C:171-182) at the point rhoSimpleFoam
    // reaches it: the EEqn's fvMatrix constructor updates he's patches (fvMatrix.C:396), fixedEnergy::updateCoeffs
    // evaluates T's patch and sets he_b = HE(p_b, T_b) from it (fixedEnergyFvPatchScalarField.C:105-109). Once per
    // iteration: thermo.correct() keeps a fixesValue T_b and recomputes he_b from it (hePsiThermo.C:106-119), and
    // nothing else in the step evaluates T's patch. The time is timeOutputValue(), the iteration's (setExpressionTime).
    // TBnd_ is left as it is: alphaEff(patchi) in this EEqn reads alpha_b from the last thermo.correct(), i.e. from the
    // previous T_b, and the post-pressure refresh then takes the new T_b from TFixBnd_ (liquid) or he_b (gas).
    void DeviceSimpleSolver::evaluateTExpressions()
    {
        for (std::size_t k = 0; k < tExpr_.size(); ++k)
        {
            const TExpressionPatch& e = tExpr_[k];
            const label n = e.fvp->size;
            if (n == 0) continue;
            const std::size_t off = static_cast<std::size_t>(e.bndOffset);
            const std::size_t bytes = static_cast<std::size_t>(n) * sizeof(scalar);
            std::vector<scalar> Tw(static_cast<std::size_t>(n));
            cudaCheck(cudaMemcpy(Tw.data(), TFixBnd_.data() + off, bytes, cudaMemcpyDeviceToHost),
                      "T expression patch value D2H");
            DeviceBuffer<scalar> gathered;
            deviceGatherIndexed(th_.T, tExprFaceCells_[k], gathered);
            std::vector<scalar> Tc = gathered.host();
            std::vector<vector> Uc(static_cast<std::size_t>(n));
            deviceGatherIndexed(Uk_[0], tExprFaceCells_[k], gathered);
            const std::vector<scalar> ux = gathered.host();
            deviceGatherIndexed(Uk_[1], tExprFaceCells_[k], gathered);
            const std::vector<scalar> uy = gathered.host();
            deviceGatherIndexed(Uk_[2], tExprFaceCells_[k], gathered);
            const std::vector<scalar> uz = gathered.host();
            for (std::size_t i = 0; i < Uc.size(); ++i)
            {
                Uc[i] = vector{ux[i], uy[i], uz[i]};
            }
            const DefaultPathTExprContext ctx(
                exprTime_,
                exprDeltaT_,
                *e.fvp,
                e.fn->spec().origin,
                std::move(Tw),
                std::move(Tc),
                std::move(Uc));
            const std::vector<scalar> TwNew = e.fn->value(exprTime_, ctx, n);
            setFixedPatchT(off, TwNew);
        }
        // a `table` uniformValue, uniform over its patch: refValueFunc_->value(t) (uniformFixedValueFvPatchField.C:178)
        for (const TTablePatch& e : tTable_)
        {
            if (e.nFaces == 0) continue;
            const std::vector<scalar> TwNew(static_cast<std::size_t>(e.nFaces), e.fn.value(exprTime_));
            setFixedPatchT(static_cast<std::size_t>(e.bndOffset), TwNew);
        }
        // ...and the heat-addition inlet, at the same constructor (unit MAP2)
        updateTHeatAddition();
    }
