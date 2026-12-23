// T's patches: expressions, tables, the thermal conditions, fixed rho
// In place in device_simple_foam.cu, at namespace scope.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
    namespace
    {

    // The registry an `expression` PatchFunction1 on T reads on this driver, holding what OpenFOAM's EEqn holds when
    // fixedEnergy::updateCoeffs calls Tw.evaluate() (fixedEnergyFvPatchScalarField.C:105-109): T's cells as the last
    // thermo.correct() left them; T's patch value as the last evaluation set it (the file `value` at the first, which
    // the dictionary constructor does not evaluate: uniformFixedValueFvPatchField.C:57-75); U's cells straight out of
    // the momentum predictor. snGrad(T) is fixedValue's deltaCoeffs*(T_b - T_c), as the OF-mirror's context takes it
    // (rhoSimpleFoam.cu). Any other name, U's patch value included, is refused by name: this driver does not hold it
    // at the point OpenFOAM reads it, and reading another field in its place is the substitution the refusal prevents.
    class DefaultPathTExprContext : public PatchExprContext
    {
    public:
        DefaultPathTExprContext(
            scalar time,
            scalar deltaT,
            const FvPatch& fvp,
            const std::string& origin,
            std::vector<scalar> Tw,
            std::vector<scalar> Tc,
            std::vector<vector> Uc)
            : time_(time),
              deltaT_(deltaT),
              fvp_(fvp),
              origin_(origin),
              Tw_(std::move(Tw)),
              Tc_(std::move(Tc)),
              Uc_(std::move(Uc))
        {}
        scalar timeValue() const override { return time_; }
        scalar deltaT() const override { return deltaT_; }
        bool scalarPatchValue(
            const std::string& name,
            std::vector<scalar>& out) const override
        {
            if (!carriedScalar(name, "the patch value")) return false;
            out = Tw_;
            return true;
        }
        bool scalarPatchInternal(
            const std::string& name,
            std::vector<scalar>& out) const override
        {
            if (!carriedScalar(name, "internalField()")) return false;
            out = Tc_;
            return true;
        }
        bool scalarPatchSnGrad(
            const std::string& name,
            std::vector<scalar>& out) const override
        {
            if (name == "U") refuse("snGrad(U)");
            if (!carriedScalar(name, "snGrad()")) return false;
            out.resize(Tw_.size());
            for (std::size_t i = 0; i < out.size(); ++i)
            {
                out[i] = fvp_.deltaCoeffs[i] * (Tw_[i] - Tc_[i]);
            }
            return true;
        }
        bool vectorPatchValue(
            const std::string& name,
            std::vector<vector>& /*out*/) const override
        {
            if (name == "U") refuse("U's patch value");
            return false;
        }
        bool vectorPatchInternal(
            const std::string& name,
            std::vector<vector>& out) const override
        {
            if (name != "U") return false;
            out = Uc_;
            return true;
        }
        std::string registeredNames() const override { return "T, internalField(U)"; }
    private:
        // T is served; U falls through to the vector accessors; any other name is refused here, by name.
        bool carriedScalar(
            const std::string& name,
            const char* what) const
        {
            if (name != "T" && name != "U") refuse("`" + name + "` (" + what + ")");
            return name == "T";
        }
        [[noreturn]] void refuse(const std::string& what) const
        {
            throw std::runtime_error(
                "brae: " + origin_ + ": the expression reads " + what + ", which rhoSimpleFoam's default device path "
                "does not register for an expression (it carries T -- value, internalField, snGrad -- and "
                "internalField(U)). Refusing rather than substituting; BRAE_RHOSIMPLEFOAM_MIRROR=1 registers p, rho, "
                "the energy, k, epsilon, nut and alphat too.");
        }
        scalar              time_;
        scalar              deltaT_;
        const FvPatch&      fvp_;
        std::string         origin_;
        std::vector<scalar> Tw_;
        std::vector<scalar> Tc_;
        std::vector<vector> Uc_;
    };

    } // namespace

    void DeviceSimpleSolver::setTExpressions(const std::vector<TExpressionPatch>& patches)
    {
        tExpr_.clear();
        tExprFaceCells_.clear();
        if (patches.empty()) return;
        const std::size_t nB = static_cast<std::size_t>(dbHe_.n);
        if (!compressible_
            || TFixMask_.size() != nB
            || TFixBnd_.size() != nB
            || dbHe_.refValue.size() != nB
            || dbHe_.bcType.size() != nB)
        {
            throw std::runtime_error("brae: an `expression` uniformValue on T needs the fixed-value T faces "
                                     "(setFixedBoundaryT) and the energy boundary (setCompressible) before it is bound.");
        }
        const std::vector<label> fixed = TFixMask_.host();
        const std::vector<label> heType = dbHe_.bcType.host();
        for (const TExpressionPatch& e : patches)
        {
            if (!e.fvp || !e.fn) throw std::runtime_error("brae: an `expression` uniformValue on T bound without its patch.");
            const std::size_t first = static_cast<std::size_t>(e.bndOffset);
            const std::size_t n = static_cast<std::size_t>(e.fvp->size);
            if (first + n > nB)
            {
                throw std::runtime_error("brae: T patch '" + e.fvp->name + "': its `expression` faces fall outside the "
                                         "device boundary arrays.");
            }
            // The evaluation writes TFixBnd_ and dbHe_.refValue, which only a fixed-value face reads.
            for (std::size_t i = first; i < first + n; ++i)
            {
                if (!fixed[i] || heType[i] != 1)
                {
                    throw std::runtime_error("brae: T patch '" + e.fvp->name + "': an `expression` uniformValue on a face "
                                             "this driver does not hold as a fixed-value T and energy face.");
                }
            }
            DeviceBuffer<label> faceCells;
            faceCells.copyFrom(e.fvp->faceCells);
            tExpr_.push_back(e);
            tExprFaceCells_.push_back(std::move(faceCells));
        }
    }

    void DeviceSimpleSolver::setTTables(const std::vector<TTablePatch>& patches)
    {
        tTable_.clear();
        if (patches.empty()) return;
        const std::size_t nB = static_cast<std::size_t>(dbHe_.n);
        if (!compressible_
            || TFixMask_.size() != nB
            || TFixBnd_.size() != nB
            || dbHe_.refValue.size() != nB
            || dbHe_.bcType.size() != nB)
        {
            throw std::runtime_error("brae: a `table` uniformValue on T needs the fixed-value T faces "
                                     "(setFixedBoundaryT) and the energy boundary (setCompressible) before it is bound.");
        }
        const std::vector<label> fixed = TFixMask_.host();
        const std::vector<label> heType = dbHe_.bcType.host();
        for (const TTablePatch& e : patches)
        {
            const std::size_t first = static_cast<std::size_t>(e.bndOffset);
            const std::size_t n = static_cast<std::size_t>(e.nFaces);
            if (first + n > nB)
            {
                throw std::runtime_error("brae: a `table` uniformValue on T: its faces fall outside the device boundary arrays.");
            }
            // The evaluation writes TFixBnd_ and dbHe_.refValue, which only a fixed-value face reads.
            for (std::size_t i = first; i < first + n; ++i)
            {
                if (!fixed[i] || heType[i] != 1)
                {
                    throw std::runtime_error("brae: a `table` uniformValue on T on a face this driver does not hold as a "
                                             "fixed-value T and energy face.");
                }
            }
            tTable_.push_back(e);
        }
    }

    void DeviceSimpleSolver::setThermalPatches(
        std::vector<ThermalPatch> patches,
        bool pPrevIterRegistered)
    {
        thermal_.clear();
        heImplicitOut_.resize(0);
        if (patches.empty())
        {
            return;
        }
        const ThermalPatch& first = patches.front();
        const std::string who = "brae: T patch '" + first.name + "' (" + first.type + "): ";
        const std::size_t nB = static_cast<std::size_t>(dbHe_.n);
        // the perfect gas's linear he(T) turns the coefficients into he's (mixedEnergyFvPatchScalarField.C:118-129); the
        // liquid's correlations are not carried for these conditions
        if (!compressible_ || tc_.model != ThermoModel::perfectGas)
        {
            throw std::runtime_error(who + "this driver carries the thermal conditions on a perfect gas (hConst) only.");
        }
        // kappaMethod lookup of a field other than T: the fields this solver registers by the EEqn's construction, whose
        // patch values updateThermalPatches hands in as the registry holds them there (unit VFUT). The registry there
        // (MEASURED, local OpenFOAM v2412 on the bc_rows rho fixture, kOmegaSST and heRhoThermo, objectRegistry debug at the
        // first update): T, e, p, rho, pPrevIter, rhoPrevIter, thermo:rho, thermo:psi, thermo:mu, thermo:alpha, alphat,
        // nut, k, omega. thermo:rho is a heRhoThermo's (rhoThermo.C:44-60; psiThermo has none), pPrevIter and rhoPrevIter
        // exist where the field is relaxed (solutionControlTemplates.C:36-50, solution.C:320-327), nut and alphat under a
        // turbulence model, k and omega under kOmegaSST. Every other name is refused here: OpenFOAM stops on a name it
        // does not register (temperatureCoupledBase.C:383-389), and another model's fields (epsilon, nuTilda, ...) are not
        // carried
        std::vector<std::string> carried = {"p", "rho", "thermo:psi", "thermo:mu", "thermo:alpha"};
        carried.push_back(tc_.internalEnergy ? "e" : "h");
        if (tc_.rhoThermoType)
        {
            carried.push_back("thermo:rho");
        }
        if (pPrevIterRegistered)
        {
            carried.push_back("pPrevIter");
        }
        if (tc_.rhoFieldRelaxed)
        {
            carried.push_back("rhoPrevIter");
        }
        if (ctl_.turbulent)
        {
            carried.push_back("nut");
            carried.push_back("alphat");
        }
        if (ctl_.modelName == "kOmegaSST")
        {
            carried.push_back("k");
            carried.push_back("omega");
        }
        checkThermalKappaLookup(patches, carried, "rhoSimpleFoam");
        bool needMixed = false;
        for (const ThermalPatch& tp : patches)
        {
            needMixed = needMixed || (tp.kind != ThermalPatchKind::totalTemperature
                                      && tp.kind != ThermalPatchKind::inletOutletTotalTemperature);
        }
        if (TFixMask_.size() != nB
            || TFixBnd_.size() != nB
            || dbHe_.bcType.size() != nB
            || dbHe_.refValue.size() != nB
            || dbHe_.deltaCoeffs.size() != nB
            || dbHe_.magSf.size() != nB
            || dbHe_.faceCell.size() != nB
            || (needMixed && (dbHe_.mixedMask.size() != nB
                              || dbHe_.valueFraction.size() != nB
                              || dbHe_.refGrad.size() != nB)))
        {
            throw std::runtime_error(who + "the thermal conditions need the fixed-value T faces (setFixedBoundaryT) and the "
                                     "energy boundary (setCompressible) before they are bound.");
        }
        const std::vector<label> heType = dbHe_.bcType.host();
        const std::vector<label> io = dbHe_.ioMask.size() == nB ? dbHe_.ioMask.host() : std::vector<label>(nB, 0);
        const std::vector<label> mixed = needMixed ? dbHe_.mixedMask.host() : std::vector<label>(nB, 0);
        const std::vector<label> fixed = TFixMask_.host();
        const std::vector<label> faceCell = dbHe_.faceCell.host();
        std::vector<label> cells;
        for (const ThermalPatch& tp : patches)
        {
            const std::size_t off = static_cast<std::size_t>(tp.bndOffset);
            const std::size_t n = static_cast<std::size_t>(tp.nFaces);
            if (off + n > nB)
            {
                throw std::runtime_error("brae: T patch '" + tp.name + "': its faces fall outside the device boundary arrays.");
            }
            for (std::size_t i = off; i < off + n; ++i)
            {
                bool held = false;
                if (tp.kind == ThermalPatchKind::totalTemperature)
                {
                    held = fixed[i] && heType[i] == 1 && !io[i];
                }
                else if (tp.kind == ThermalPatchKind::inletOutletTotalTemperature)
                {
                    held = io[i] != 0;
                }
                else
                {
                    held = heType[i] == 5 && mixed[i];
                }
                if (!held)
                {
                    throw std::runtime_error("brae: T patch '" + tp.name + "' (" + tp.type + "): a face this driver does not "
                                             "hold as the condition's base type in the energy boundary.");
                }
                cells.push_back(faceCell[i]);
            }
        }
        // ...and, after every patch's own, each coupled condition's neighbour's face cells in the neighbour patch's face
        // order, which its face map (nbrMap, nearestPatchFace) reads them by
        for (ThermalPatch& tp : patches)
        {
            if (!isCoupledThermalKind(tp.kind))
            {
                continue;
            }
            const std::size_t noff = static_cast<std::size_t>(tp.nbrOffset);
            const std::size_t nn = static_cast<std::size_t>(tp.nbrFaces);
            if (tp.nbrThermal < 0
                || static_cast<std::size_t>(tp.nbrThermal) >= patches.size()
                || noff + nn > nB
                || tp.nbrMap.size() != static_cast<std::size_t>(tp.nFaces))
            {
                throw std::runtime_error("brae: T patch '" + tp.name + "' (" + tp.type + "): the pair it samples was not "
                                         "resolved before the thermal conditions were bound.");
            }
            for (const label j : tp.nbrMap)
            {
                if (j < 0 || static_cast<std::size_t>(j) >= nn)
                {
                    throw std::runtime_error("brae: T patch '" + tp.name + "' (" + tp.type + "): its face map points "
                                             "outside the neighbour patch.");
                }
            }
            tp.nbrCellOff = static_cast<label>(cells.size());
            for (std::size_t j = noff; j < noff + nn; ++j)
            {
                cells.push_back(faceCell[j]);
            }
        }
        thermalFaceCells_.copyFrom(cells);
        // the radiation model's qr on the faces of each condition naming qr, then on its neighbour's faces where it names
        // qrNbr (in the neighbour's face order, which its nbrMap reads)
        std::vector<label> qrFaces;
        for (ThermalPatch& tp : patches)
        {
            if (tp.qrName != "none")
            {
                tp.qrOff = static_cast<label>(qrFaces.size());
                for (label i = 0; i < tp.nFaces; ++i)
                {
                    qrFaces.push_back(tp.bndOffset + i);
                }
            }
            if (tp.qrNbrName != "none")
            {
                if (!isCoupledThermalKind(tp.kind))
                {
                    throw std::logic_error("brae: T patch '" + tp.name + "' names qrNbr without a neighbour.");
                }
                tp.qrNbrOff = static_cast<label>(qrFaces.size());
                for (label j = 0; j < tp.nbrFaces; ++j)
                {
                    qrFaces.push_back(tp.nbrOffset + j);
                }
            }
        }
        if (!qrFaces.empty())
        {
            thermalQrFaces_.copyFrom(qrFaces);
        }
        // externalWallHeatFluxTemperature does not fix T's value (externalWallHeatFluxTemperatureFvPatchScalarField.H:
        // 255-258), so heRhoThermo::calculate inverts its T_b from the solved he_b (heRhoThermo.C:112-141) where every
        // other mixed T keeps the assembly's evaluate: its faces leave the mixed hold (holdInletOutletT). MEASURED on the
        // bc_rows rho fixture's power arm, iteration 1: OpenFOAM's T_b 353.237-353.382 across the patch (the solved cells
        // plus refGrad/deltaCoeffs), brae's held 353.1075 on every face (the start's uniform 300 plus the same), T top
        // 1.1e-03 off with T internal within 9.5e-13.
        // CONTROL BRAE_CONTROL_THERMAL_EWHF_HELD=1: those faces held as every other mixed T's
        static const bool ewhfHeld = std::getenv("BRAE_CONTROL_THERMAL_EWHF_HELD") != nullptr;
        // fixedIncidentRadiation is a fixedGradient (fixedIncidentRadiationFvPatchScalarField.H), which does not fix T's
        // value either (fvPatchField's fixesValue() false; fixedGradientFvPatchField.H overrides nothing there): its
        // faces leave the hold too. MEASURED on the bc_rows radiation fixture's top wall (rows_radiation.py,
        // fixedIncidentRadiation), iteration 1 with every iteration written: gradient and T internal within 1e-16 of
        // OpenFOAM, T_b held at 301.979 on every face (the start's 300 plus gradient/deltaCoeffs) where OpenFOAM's is
        // 301.985-301.996, T top 5.3e-05 off; 5.9e-06 on qr at iteration 20 (Arrhenius 6895744, 6895654).
        // CONTROL BRAE_CONTROL_THERMAL_INCIDENT_HELD=1: those faces held as a mixed T's
        static const bool incidentHeld = std::getenv("BRAE_CONTROL_THERMAL_INCIDENT_HELD") != nullptr;
        if (needMixed)
        {
            std::vector<label> hold = mixed;
            for (const ThermalPatch& tp : patches)
            {
                const bool ewhf = tp.kind == ThermalPatchKind::externalPower
                               || tp.kind == ThermalPatchKind::externalFlux
                               || tp.kind == ThermalPatchKind::externalCoefficient;
                const bool incident = tp.kind == ThermalPatchKind::fixedIncidentRadiation;
                if (!(ewhf && !ewhfHeld) && !(incident && !incidentHeld))
                {
                    continue;
                }
                for (label i = 0; i < tp.nFaces; ++i)
                {
                    hold[static_cast<std::size_t>(tp.bndOffset + i)] = 0;
                }
            }
            mixedHoldMask_.copyFrom(hold);
        }
        // useImplicit on turbulentTemperatureRadCoupledMixed (ThermalPatch::useImplicit, thermal_patch_fields.cuh has
        // OpenFOAM's chain): on this single-region solver the assembly adds no face, so the patch's faces leave the energy
        // matrix's boundary diagonal and source at the solve (fvScalarMatrix.C:189-214), after EEqn.relax() has read their
        // internal coefficients (fvMatrix.C:1102-1246); deviceSolveScalarTransport's implicitOut. MEASURED, local OpenFOAM
        // v2412 on the bc_rows rho fixture at iteration 20: 2.222e-03 from useImplicit false with both sides implicit,
        // 2.203e-03 with the master alone (k bottom).
        // CONTROL BRAE_CONTROL_USE_IMPLICIT_ASSEMBLY_OFF=1: the faces kept in the matrix, useImplicit false's form
        static const bool implicitOff = std::getenv("BRAE_CONTROL_USE_IMPLICIT_ASSEMBLY_OFF") != nullptr;
        std::vector<label> implicitOut(nB, 0);
        bool anyImplicit = false;
        for (const ThermalPatch& tp : patches)
        {
            if (!tp.useImplicit || implicitOff)
            {
                continue;
            }
            anyImplicit = true;
            for (label i = 0; i < tp.nFaces; ++i)
            {
                implicitOut[static_cast<std::size_t>(tp.bndOffset + i)] = 1;
            }
        }
        if (anyImplicit)
        {
            heImplicitOut_.copyFrom(implicitOut);
        }
        thermal_ = std::move(patches);
    }

    // The thermal conditions' updateCoeffs where rhoSimpleFoam runs them: the EEqn's fvMatrix constructor updates he's
    // patches (fvMatrix.C:396), and mixedEnergy::updateCoeffs evaluates T's patch first (Tw.evaluate(), mixedEnergyFvPatch
    // ScalarField.C:118), which runs the condition's updateCoeffs on what stands at that moment: the cells' T and T's patch
    // values of the last thermo.correct(), alpha_b of it and alphat_b of the last turbulence correct (kappaEff(patchi),
    // alphaEff(patchi)), the flux of the last pEqn, U's patch values after the momentum solve, psi_b of the last
    // thermo.correct(). mixedEnergy then takes refValue = he(p_b, Tw.refValue), refGrad = Cpv Tw.refGrad (+ deltaCoeffs (he(Tw)
    // - he(Tw on the face cells)), which is 0 for a single-specie mixture) and valueFraction (:120-129); fixedEnergy he(T_b)
    // (fixedEnergyFvPatchScalarField.C:105-109, setFixedPatchT). Nothing else in the iteration updates T's patches.
    // CONTROL BRAE_CONTROL_THERMAL_PATCHES_FROZEN=1: the coefficients the patches were built with, never updated.
    void DeviceSimpleSolver::updateThermalPatches(const DeviceBuffer<scalar>& alphaEffBnd, const DeviceBuffer<scalar>& rhoBnd)
    {
        if (thermal_.empty())
        {
            return;
        }
        static const bool frozen = std::getenv("BRAE_CONTROL_THERMAL_PATCHES_FROZEN") != nullptr;
        if (frozen)
        {
            return;
        }
        const std::size_t nB = static_cast<std::size_t>(dbHe_.n);
        if (alphaEffBnd.size() != nB || TBnd_.size() != nB || phiBnd_.size() != nB || rhoBnd.size() != nB
            || muBnd_.size() != nB)
        {
            throw std::runtime_error("brae: the thermal conditions on T need alphaEff's, T's, the flux's, rho's and mu's "
                                     "patch values on every boundary face.");
        }
        // a patch's run of the device boundary arrays on the host (a 2-D mesh's empty patches stay on the device)
        auto slice = [](const DeviceBuffer<scalar>& b, std::size_t off, std::size_t n)
        {
            std::vector<scalar> h(n);
            if (n)
            {
                cudaCheck(cudaMemcpy(h.data(), b.data() + off, n * sizeof(scalar), cudaMemcpyDeviceToHost),
                          "thermal patch slice D2H");
            }
            return h;
        };
        auto put = [](DeviceBuffer<scalar>& b, std::size_t off, const std::vector<scalar>& h)
        {
            if (!h.empty())
            {
                cudaCheck(cudaMemcpy(b.data() + off, h.data(), h.size() * sizeof(scalar), cudaMemcpyHostToDevice),
                          "thermal patch slice H2D");
            }
        };
        auto slice2 = [](const std::vector<scalar>& all, std::size_t off, std::size_t n)
        {
            return std::vector<scalar>(all.begin() + off, all.begin() + off + n);
        };
        // the face cells' T and, where a condition names it, the radiation model's qr on its faces as the model's last
        // calculate() left them (OpenFOAM's T update in the EEqn's construction precedes the fvOption's correct(), so qr
        // is the previous iteration's, or the start's as P1 reads it, READ_IF_PRESENT, P1.C:66-77): one buffer, one copy,
        // nothing added where no condition names qr
        const std::size_t nTc = thermalFaceCells_.size();
        const std::size_t nQr = thermalQrFaces_.size();
        if (nQr && !radiation_)
        {
            throw std::runtime_error("brae: a T condition names the radiative flux qr, which only the radiation model "
                                     "registers; the case has none. Refused.");
        }
        DeviceBuffer<scalar> gathered;
        gathered.resize(nTc + nQr);
        deviceGatherIndexedInto(th_.T, thermalFaceCells_, gathered.data());
        if (nQr)
        {
            deviceGatherIndexedInto(radiation_->qrPatchDevice(), thermalQrFaces_, gathered.data() + nTc);
        }
        const std::vector<scalar> TcAll = gathered.host();
        const scalar* qrAll = nQr ? TcAll.data() + nTc : nullptr;
        bool needU = false;
        for (const ThermalPatch& tp : thermal_)
        {
            needU = needU || tp.kind == ThermalPatchKind::totalTemperature
                 || tp.kind == ThermalPatchKind::inletOutletTotalTemperature;
        }
        DeviceBuffer<scalar> ub[3];
        if (needU)
        {
            for (int k = 0; k < 3; ++k)
            {
                deviceBCValue(dbU_.comp[k], Uk_[k], ub[k]);
            }
        }
        const scalar Cpv = tc_.internalEnergy ? thermoCv(tc_) : tc_.Cp;
        // thermalInertia's thermo->rho(patchi) (turbulentTemperatureRadCoupledMixedFvPatchScalarField.C:591, :617), and
        // thermo:rho looked up: a heRhoThermo's rho_ boundary, which its last calculate() formed at the EEqn's
        // thermo.correct() of the iteration before from the p_b of that moment (rhoThermo.C:239-242, heRhoThermo.C:
        // 102-140; rhoBndEEqn_), the constructor's at this run's first iteration, p_b and T_b being the start's then
        // (rhoBnd_); a hePsiThermo's p_b psi_b at the current p_b (psiThermo.C:156-159; rhoBnd_)
        bool needRhoThermo = false;
        for (const ThermalPatch& tp : thermal_)
        {
            const bool look = tp.kappaMethod == ThermalKappaMethod::lookupField;
            needRhoThermo = needRhoThermo || tp.thermalInertia || (look && tp.kappaName == "thermo:rho");
        }
        const bool rhoThermoStored = tc_.rhoThermoType && rhoBndEEqn_.size() == nB;
        const DeviceBuffer<scalar>& rhoThermo = rhoThermoStored ? rhoBndEEqn_ : rhoBnd_;
        if (needRhoThermo && (!ofUpdatePoints_ || rhoThermo.size() != nB))
        {
            throw std::runtime_error("brae: thermalInertia and kappaMethod lookup of thermo:rho need the thermo's rho on every "
                                     "boundary face at OpenFOAM's update points; this run has neither.");
        }
        // kappaMethod lookup of a registered field (checkThermalKappaLookup's names), every boundary face's value as the
        // registry holds it at the EEqn's construction, formed once per name asked for. None of these moves in the pass
        // (only T's patches do, which lookup of T reads apart). OpenFOAM's iteration is UEqn, EEqn, pEqn, turbulence
        // ->correct() (rhoSimpleFoam.C:73-87), so at the EEqn:
        // - p: p_b as pEqn.H's p.relax() and pressureControl left it (pBoundary, what p is written with); pPrevIter is
        //   simpleControl::loop's copy of p at the iteration's top (simpleControl.C:157, solutionControlTemplates.C:36-53),
        //   which nothing has moved since;
        // - rho: the registered rho as pEqn.H's rho.relax() left it (rhoBnd), and rhoPrevIter its copy at the top;
        // - thermo:rho: rhoThermo above;
        // - thermo:psi, thermo:mu, thermo:alpha and e|h: what the last thermo.correct() formed from T_b (heRhoThermo.C:
        //   102-145, hePsiThermo.C:97-138): psi = 1/(R T_b) (perfectGas.H), mu (muBnd_), alphah(mu) (transportAlpha), and
        //   he itself, whose patch values the EEqn's solve left and T_b was inverted from (hConstTToHe of the T_b it gave,
        //   the pass's entry values);
        // - nut and alphat: the last correctNut's (nutBoundary, alphatBoundary: what each is written with);
        // - k and omega: the last kOmegaSST::correct()'s (kBoundary, epsBoundary).
        std::map<std::string, std::vector<scalar>> lookedUp;
        const std::vector<scalar> TbAll = TBnd_.host();
        auto lookupValues = [&](const std::string& name) -> const std::vector<scalar>&
        {
            auto hit = lookedUp.find(name);
            if (hit != lookedUp.end())
            {
                return hit->second;
            }
            std::vector<scalar> v;
            if (name == "p" || name == "pPrevIter")
            {
                v = pBoundary();
            }
            else if (name == "rho" || name == "rhoPrevIter")
            {
                v = rhoBnd.host();
            }
            else if (name == "thermo:rho")
            {
                v = rhoThermo.host();
            }
            else if (name == "thermo:psi")
            {
                v.resize(TbAll.size());
                for (std::size_t i = 0; i < v.size(); ++i)
                {
                    v[i] = 1.0/(tc_.R*TbAll[i]);
                }
            }
            else if (name == "thermo:mu" || name == "thermo:alpha")
            {
                v = muBnd_.host();
                if (name == "thermo:alpha")
                {
                    for (scalar& x : v)
                    {
                        x = transportAlpha(x, tc_);
                    }
                }
            }
            else if (name == (tc_.internalEnergy ? "e" : "h"))
            {
                v.resize(TbAll.size());
                for (std::size_t i = 0; i < v.size(); ++i)
                {
                    v[i] = hConstTToHe(TbAll[i], tc_);
                }
            }
            else if (name == "nut")
            {
                v = nutBoundary();
            }
            else if (name == "alphat")
            {
                v = alphatBoundary();
            }
            else if (name == "k")
            {
                v = kBoundary();
            }
            else if (name == "omega")
            {
                v = epsBoundary();
            }
            else
            {
                throw std::logic_error("brae: kappaMethod lookup of `" + name + "` passed the start-up check unhandled.");
            }
            if (v.size() != nB)
            {
                throw std::runtime_error("brae: kappaMethod lookup of `" + name + "` found no patch values on every boundary "
                                         "face at the energy's update.");
            }
            return lookedUp.emplace(name, std::move(v)).first->second;
        };
        std::size_t cellOff = 0;
        // each coupled patch's T as its evaluate in this assembly leaves it, for a later patch of the pair to read
        std::vector<std::vector<scalar>> evaluated(thermal_.size());
        for (std::size_t k = 0; k < thermal_.size(); ++k)
        {
            ThermalPatch& tp = thermal_[k];
            const std::size_t off = static_cast<std::size_t>(tp.bndOffset);
            const std::size_t n = static_cast<std::size_t>(tp.nFaces);
            const std::vector<scalar> Tb = slice(TBnd_, off, n);
            const std::vector<scalar> aEff = slice(alphaEffBnd, off, n);
            const std::vector<scalar> phi = slice(phiBnd_, off, n);
            const std::vector<scalar> dc = slice(dbHe_.deltaCoeffs, off, n);
            const std::vector<scalar> magSf = slice(dbHe_.magSf, off, n);
            // smoluchowskiJumpT's mu_b and rho_b: thermo:mu's patch values of the last thermo.correct(), and the solver's
            // registered rho as pEqn.H left it (the field lookupPatchField("rho") finds, the one alphat's update reads)
            std::vector<scalar> muB;
            std::vector<scalar> rhoB;
            if (tp.kind == ThermalPatchKind::smoluchowski)
            {
                muB = slice(muBnd_, off, n);
                rhoB = slice(rhoBnd, off, n);
            }
            const std::vector<scalar> Tc(TcAll.begin() + static_cast<std::ptrdiff_t>(cellOff),
                                         TcAll.begin() + static_cast<std::ptrdiff_t>(cellOff + n));
            cellOff += n;
            std::vector<scalar> ux, uy, uz, psi;
            if (needU)
            {
                ux = slice(ub[0], off, n);
                uy = slice(ub[1], off, n);
                uz = slice(ub[2], off, n);
            }
            // psi = 1/(R T) (perfectGas.H), at the T_b of the last thermo.correct()
            psi.resize(n);
            for (std::size_t i = 0; i < n; ++i)
            {
                psi[i] = 1.0/(tc_.R*Tb[i]);
            }
            ThermalPatchInputs in;
            in.Tb = Tb.data();
            in.Tc = Tc.data();
            in.alphaEff = aEff.data();
            in.Cp = tc_.Cp;
            in.CpByCpv = thermoCpByCpv(tc_);
            in.phi = phi.data();
            in.Ux = needU ? ux.data() : nullptr;
            in.Uy = needU ? uy.data() : nullptr;
            in.Uz = needU ? uz.data() : nullptr;
            in.psi = psi.data();
            in.muB = muB.empty() ? nullptr : muB.data();
            in.rhoB = rhoB.empty() ? nullptr : rhoB.data();
            in.Pr = tc_.Pr;
            in.deltaCoeffs = dc.data();
            in.magSf = magSf.data();
            in.deltaT = pfDeltaT_;
            in.timeIndex = pfTimeIndex_;
            in.time = time_;
            in.qr = qrAll;
            // the coupled conditions read the other patch of their pair, mapped face by face (mappedPatchBase::
            // distribute): its face cells' T (patchInternalField), its alphaEff and deltaCoeffs (its kappa(), KDelta),
            // and its T on the patch (thermalBaffle1D's nbrTp, thermalBaffle1DFvPatchScalarField.C:378-380). That last is
            // the neighbour's evaluate in THIS assembly where the neighbour comes first: the energy's patches update in
            // patch order (fvMatrix.C:396, GeometricBoundaryField::updateCoeffs), and mixedEnergy's update evaluates T's
            // patch before the next one runs (mixedEnergyFvPatchScalarField.C:118); otherwise it is what the last
            // thermo.correct() kept (the file's value before the first). CONTROLS: BRAE_CONTROL_THERMAL_COUPLING_OWN_SIDE=1
            // reads this side's own arrays in place of the neighbour's (the sampling's fail-proof);
            // BRAE_CONTROL_THERMAL_BAFFLE_NEIGHBOUR_LAST_ITERATION=1 reads the neighbour's T as the last thermo.correct()
            // kept it whatever the order
            std::vector<scalar> TcNbr;
            std::vector<scalar> aNbr;
            std::vector<scalar> dcNbr;
            std::vector<scalar> TbNbr;
            std::vector<scalar> kappaB;
            std::vector<scalar> kappaBNbr;
            if (tp.kappaMethod == ThermalKappaMethod::lookupField)
            {
                const std::vector<scalar>& all = lookupValues(tp.kappaName);
                kappaB.assign(all.begin() + off, all.begin() + off + n);
                in.kappaB = kappaB.data();
            }
            // thermalInertia's own side: Cp(p_b, Tp) is hConst's Cp (perfectGas adds nothing, hConstThermoI.H), rho the
            // thermo's (rhoThermo above), and T's old-time patch values the patch's own Tp. rhoSimpleFoam forms one EEqn an
            // iteration and touches T non-const only at thermo.correct() (heRhoThermo.C:66, :207-222), which stores no old
            // time within its own time index (GeometricField.C:904-919): so the first condition to ask T.oldTime() in an
            // iteration creates or stores it as T stands (:945-975), before any patch of the pass has moved, and every later
            // one reads that copy, in which its own patch is still its Tp. A restart has no T_0 to read: created NO_WRITE
            // (:949-958) and given no old level of its own, it is never written (:935-938)
            std::vector<scalar> CpB;
            std::vector<scalar> rhoThermoB;
            std::vector<scalar> CpNbr;
            std::vector<scalar> rhoThermoNbr;
            if (tp.thermalInertia)
            {
                CpB.assign(n, tc_.Cp);
                rhoThermoB = slice(rhoThermo, off, n);
                in.TpOld = Tb.data();
                in.CpB = CpB.data();
                in.rhoThermoB = rhoThermoB.data();
            }
            if (isCoupledThermalKind(tp.kind))
            {
                static const bool ownSide = std::getenv("BRAE_CONTROL_THERMAL_COUPLING_OWN_SIDE") != nullptr;
                static const bool lastIteration =
                    std::getenv("BRAE_CONTROL_THERMAL_BAFFLE_NEIGHBOUR_LAST_ITERATION") != nullptr;
                const std::size_t nk = static_cast<std::size_t>(tp.nbrThermal);
                const std::size_t noff = static_cast<std::size_t>(tp.nbrOffset);
                const std::size_t nn = static_cast<std::size_t>(tp.nbrFaces);
                const std::vector<scalar> aN = slice(alphaEffBnd, noff, nn);
                const std::vector<scalar> dcN = slice(dbHe_.deltaCoeffs, noff, nn);
                const bool fresh = nk < k && !lastIteration && evaluated[nk].size() == nn;
                const std::vector<scalar> TbN = fresh ? evaluated[nk] : slice(TBnd_, noff, nn);
                // the neighbour's looked-up field on its own patch (nbrField.kappa(nbrField)), and thermalInertia's
                // neighbour thermo rho there (:583-596): neither moves within the pass
                const ThermalPatch& nbr = thermal_[nk];
                const bool nbrLookup = nbr.kappaMethod == ThermalKappaMethod::lookupField;
                const std::vector<scalar> kN = nbrLookup ? slice2(lookupValues(nbr.kappaName), ownSide ? off : noff,
                                                                  ownSide ? n : nn)
                                                         : std::vector<scalar>();
                const std::vector<scalar> rhoN = tp.thermalInertia ? slice(rhoThermo, ownSide ? off : noff,
                                                                           ownSide ? n : nn)
                                                                   : std::vector<scalar>();
                TcNbr.resize(n);
                aNbr.resize(n);
                dcNbr.resize(n);
                TbNbr.resize(n);
                kappaBNbr.resize(nbrLookup ? n : 0);
                rhoThermoNbr.resize(tp.thermalInertia ? n : 0);
                for (std::size_t i = 0; i < n; ++i)
                {
                    const std::size_t j = static_cast<std::size_t>(tp.nbrMap[i]);
                    TcNbr[i] = ownSide ? Tc[i] : TcAll[static_cast<std::size_t>(tp.nbrCellOff) + j];
                    aNbr[i] = ownSide ? aEff[i] : aN[j];
                    dcNbr[i] = ownSide ? dc[i] : dcN[j];
                    TbNbr[i] = ownSide ? Tb[i] : TbN[j];
                    if (nbrLookup)
                    {
                        kappaBNbr[i] = kN[ownSide ? i : j];
                    }
                    if (tp.thermalInertia)
                    {
                        rhoThermoNbr[i] = rhoN[ownSide ? i : j];
                    }
                }
                in.nbr = &thermal_[nk];
                in.TcNbr = TcNbr.data();
                in.alphaEffNbr = aNbr.data();
                in.deltaCoeffsNbr = dcNbr.data();
                in.TbNbr = TbNbr.data();
                in.kappaBNbr = nbrLookup ? kappaBNbr.data() : nullptr;
                if (tp.thermalInertia)
                {
                    CpNbr.assign(n, tc_.Cp);
                    in.CpNbr = CpNbr.data();
                    in.rhoThermoNbr = rhoThermoNbr.data();
                }
            }
            ThermalPatchCoeffs c;
            thermalPatchCoeffs(tp, in, c);
            if (tp.kind == ThermalPatchKind::fixedIncidentRadiation)
            {
                tp.lastGradient = c.refGrad;
            }
            if (isCoupledThermalKind(tp.kind))
            {
                evaluated[k] = thermalEvaluate(c, in, n);
            }
            if (tp.kind == ThermalPatchKind::totalTemperature || tp.kind == ThermalPatchKind::inletOutletTotalTemperature)
            {
                // fixedEnergy's he_b, and inletOutlet's inletValue (the switch on neg(phi) is the energy boundary's own)
                setFixedPatchT(off, c.refValue);
                continue;
            }
            std::vector<scalar> heRef(n);
            std::vector<scalar> heGrad(n);
            for (std::size_t i = 0; i < n; ++i)
            {
                heRef[i] = hConstTToHe(c.refValue[i], tc_);
                heGrad[i] = Cpv*c.refGrad[i];
            }
            put(dbHe_.valueFraction, off, c.valueFraction);
            put(dbHe_.refValue, off, heRef);
            put(dbHe_.refGrad, off, heGrad);
        }
    }

    void DeviceSimpleSolver::setFixedRho(
        std::vector<label> faces,
        std::vector<scalar> values)
    {
        if (faces.size() != values.size())
        {
            throw std::logic_error("brae: setFixedRho: " + std::to_string(faces.size()) + " faces and "
                                   + std::to_string(values.size()) + " values.");
        }
        for (const label f : faces)
        {
            if (f < 0 || f >= dbP_.n)
            {
                throw std::logic_error("brae: setFixedRho: a face outside the device boundary arrays.");
            }
        }
        fixedRhoFaces_.copyFrom(faces);
        fixedRhoValues_.copyFrom(values);
    }

    // `rho = thermo.rho()` is GeometricField::operator=, which leaves a fixedValue patch as it is (fixedValueFvPatchField.H:
    // 202-216), and rho.relax()'s operator== then blends that value with its own prevIter, the same value: fixedRho's
    // updateCoeffs (psi_b p_b, fixedRhoFvPatchScalarField.C:100-113) is never called in rhoSimpleFoam. So the registered
    // rho's patch keeps the file's value, where brae assigned thermo's. MEASURED with local OpenFOAM v2412 on the bc_rows
    // rho fixture's inlet (value 1.5): 1.5 written at iteration 20, against 1.1589 under `calculated`, nut on the inlet
    // 8.4e-01 apart. CONTROL BRAE_CONTROL_FIXED_RHO_ASSIGNED=1: thermo's rho_b assigned there as on every other face
    void DeviceSimpleSolver::holdFixedRho()
    {
        static const bool assigned = std::getenv("BRAE_CONTROL_FIXED_RHO_ASSIGNED") != nullptr;
        if (assigned || fixedRhoFaces_.size() == 0 || rhoBndP_.size() != static_cast<std::size_t>(dbP_.n))
        {
            return;
        }
        deviceScatterCells(fixedRhoValues_, fixedRhoFaces_, rhoBndP_);
    }
