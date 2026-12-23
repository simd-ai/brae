// the coded and expression conditions (codedFixedValue, codedMixed, exprFixedValue, exprMixed)
// In place in device_simple_foam.cu, at namespace scope.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
    void DeviceSimpleSolver::addCodedBC(
        const std::string& name,
        const std::string& code,
        int offset,
        int count,
        int target,
        bool mixed,
        const CodedBcExtras& extras)
    {
        SolverCodedBC cbc;
        const bool vec = (target == 0);   // U is vector; p/k/second are scalar
        cbc.kernel = mixed ? (vec ? compileCodedMixedVectorBc(name, code, extras) : compileCodedMixedScalarBc(name, code, extras))
                           : (vec ? compileCodedVectorBc(name, code, extras)      : compileCodedScalarBc(name, code, extras));
        cbc.offset = offset;
        cbc.count  = count;
        cbc.target = target;
        cbc.mixed  = mixed;
        // the redirect starts from the coded patch's own state, written and read back (codedFixedValueFvPatchField.C:
        // 249-260, codedMixedFvPatchField.C:238-250), which is the file's until the first update
        if (vec)
        {
            for (int k = 0; k < 3; ++k)
            {
                deviceCopy(cbc.rRef[k], dbU_.comp[k].refValue);
                deviceCopy(cbc.rGrad[k], dbU_.comp[k].refGrad);
                deviceCopy(cbc.rFrac[k], dbU_.comp[k].valueFraction);
            }
        }
        else if (target == 1)
        {
            deviceCopy(cbc.rRef[0], dbP_.refValue);
            deviceCopy(cbc.rGrad[0], dbP_.refGrad);
            deviceCopy(cbc.rFrac[0], dbP_.valueFraction);
        }
        // a codedFixedValue p face is blended by p.relax() like the other p faces whose value an update moves
        // (relaxFacesP_; GeometricField::relax, operator==), and the coded patch carries the blend while its redirect keeps
        // the snippet's value. MEASURED on the bc_rows rhoSimpleFoam codedFixedValue p_outlet_time arm (p relaxation 0.3,
        // which U = HbyA - rAU*grad(p) reads before the pressure limit's evaluate): the snippet's value kept, nut 5.2e-08
        // from OpenFOAM at step 20 and 1.6e-05 restarted (Arrhenius 6738707); blended, 2.9e-12 (6738230). CONTROL
        // BRAE_CONTROL_CODED_P_UNRELAXED=1: the snippet's value kept through p.relax()
        static const bool pUnrelaxed = std::getenv("BRAE_CONTROL_CODED_P_UNRELAXED") != nullptr;
        if (target == 1 && !mixed && !pUnrelaxed)
        {
            for (int i = 0; i < count; ++i)
            {
                relaxFacesP_.push_back(static_cast<label>(offset + i));
            }
        }
        codedBCs_.push_back(std::move(cbc));
    }

    void DeviceSimpleSolver::setLastCodedPatch(const std::string& patch)
    {
        if (codedBCs_.empty())
        {
            throw std::runtime_error("brae: setLastCodedPatch('" + patch + "') with no coded condition registered");
        }
        codedBCs_.back().patch = patch;
    }

    void DeviceSimpleSolver::addExprBC(ExprPatchBC bc)
    {
        // an exprFixedValue p face is blended by p.relax() like the other p faces whose value an update moves
        // (relaxFacesP_; GeometricField::relax, operator==)
        if (bc.target == 1 && !bc.mixed)
        {
            for (int i = 0; i < bc.count; ++i)
            {
                relaxFacesP_.push_back(static_cast<label>(bc.offset + i));
            }
        }
        exprBCs_.push_back(std::move(bc));
    }

    // The registry an expression condition reads here: time() and deltaT(), no field. A field the expression names is
    // refused by name at its first evaluation (PatchExprFunction1): at this update point its value is not the one
    // OpenFOAM's updateCoeffs reads at each assembly of the condition's field.
    class ExprBCTimeContext : public PatchExprContext
    {
    public:
        ExprBCTimeContext(
            scalar time,
            scalar deltaT)
            : time_(time),
              deltaT_(deltaT)
        {}
        scalar timeValue() const override { return time_; }
        scalar deltaT() const override { return deltaT_; }
        bool scalarPatchValue(
            const std::string&,
            std::vector<scalar>&) const override
        {
            return false;
        }
        bool scalarPatchInternal(
            const std::string&,
            std::vector<scalar>&) const override
        {
            return false;
        }
        bool scalarPatchSnGrad(
            const std::string&,
            std::vector<scalar>&) const override
        {
            return false;
        }
        bool vectorPatchValue(
            const std::string&,
            std::vector<vector>&) const override
        {
            return false;
        }
        bool vectorPatchInternal(
            const std::string&,
            std::vector<vector>&) const override
        {
            return false;
        }
        std::string registeredNames() const override
        {
            return "no field: brae's exprFixedValue and exprMixed read time(), deltaT(), constants and their variables";
        }
    private:
        scalar time_;
        scalar deltaT_;
    };

    void DeviceSimpleSolver::evaluateExprBCs(unsigned targetMask)
    {
        // exprFixedValueFvPatchField.C:187-223 and exprMixedFvPatchField.C:285-383 (driver_.clearVariables, then each
        // expression): time() is Time::value() and deltaT() Time::deltaTValue() (exprDriver.C:266-294), the iteration's
        static const bool frozen = std::getenv("BRAE_CONTROL_EXPR_BC_FROZEN") != nullptr;
        if (frozen)
        {
            return;
        }
        const ExprBCTimeContext ctx(time_, pfDeltaT_);
        for (const ExprPatchBC& e : exprBCs_)
        {
            if (e.count == 0 || (targetMask & (1u << e.target)) == 0)
            {
                continue;
            }
            DeviceBoundary& db = (e.target == 1) ? dbP_ : (e.target == 2) ? dbK_ : dbEps_;
            const std::size_t n = static_cast<std::size_t>(e.count);
            auto put = [&](DeviceBuffer<scalar>& buf,
                           const std::shared_ptr<const PatchExprFunction1>& fn,
                           scalar otherwise,
                           const char* what)
            {
                std::vector<scalar> v(n, otherwise);
                if (fn)
                {
                    v = fn->value(time_, ctx, static_cast<label>(e.count));
                }
                if (v.size() != n || static_cast<std::size_t>(e.offset) + n > buf.size())
                {
                    throw std::runtime_error("brae: expression patch '" + e.patch + "': " + what + " does not fit the "
                                             "patch's slice of the device boundary");
                }
                cudaCheck(cudaMemcpy(buf.data() + e.offset,
                                     v.data(),
                                     n * sizeof(scalar),
                                     cudaMemcpyHostToDevice),
                          "expression patch H2D");
            };
            put(db.refValue, e.value, scalar(0), "refValue");
            if (e.mixed)
            {
                put(db.refGrad, e.gradient, scalar(0), "refGrad");
                put(db.valueFraction, e.fraction, e.fractionConstant, "valueFraction");
            }
        }
    }

    // OpenFOAM's coded U and p patches: updateCoeffs copies the redirect's state after the redirect's own updateCoeffs,
    // which runs the snippet only where the redirect is not updated() (codedFixedValueFvPatchField.C:277-296,
    // codedMixedFvPatchField.C:272-291, the templates' updateCoeffs); evaluate evaluates the redirect, clearing its flag,
    // then runs fvPatchField's, which calls updateCoeffs where the coded patch is not updated() and clears that flag
    // (codedFixedValueFvPatchField.C:300-313, fvPatchField.C:336-345). Two evaluates between two updates leave the
    // redirect updated(), so the next update copies the state the snippet set at the second evaluate. A SIMPLE iteration
    // evaluates U twice (the momentum solve, pEqn.H's U.correctBoundaryConditions()): the next momentum assembly copies
    // the state the snippet set at the previous iteration's time, and the flux phiHbyA carries it. MEASURED on the bc_rows
    // codedFixedValue time arm, simpleFoam: OpenFOAM's inlet phi at iterations 1, 2, 3 is the snippet's at times 1, 1, 2,
    // and brae, running it fresh at each assembly, was 1, 2, 3, p 82 % apart at iteration 2 (Arrhenius 6730220); with
    // this, 2.0e-11 at step 20 (6730351). p is evaluated twice where rhoSimpleFoam's pressure limit re-evaluates it after
    // the solve (pEqn.H:90-103), once a construction elsewhere: on the rhoSimpleFoam codedFixedValue p_outlet_time arm the
    // snippet run fresh at each pEqn constructor was 6.0e-03 from OpenFOAM in U (6738231), 2.9e-12 with this (6738230).
    // CONTROLS BRAE_CONTROL_CODED_U_NO_REDIRECT=1 and
    // BRAE_CONTROL_CODED_P_NO_REDIRECT=1: the snippet run fresh at each update, as before.
    bool DeviceSimpleSolver::codedNoRedirect(int target)
    {
        static const bool uNoRedirect = std::getenv("BRAE_CONTROL_CODED_U_NO_REDIRECT") != nullptr;
        static const bool pNoRedirect = std::getenv("BRAE_CONTROL_CODED_P_NO_REDIRECT") != nullptr;
        return (target == 0) ? uNoRedirect : pNoRedirect;
    }

    void DeviceSimpleSolver::codedRedirectUpdate(SolverCodedBC& cbc)
    {
        if (cbc.rUpdated)
        {
            return;
        }
        if (cbc.target == 0 && cbc.mixed)
        {
            launchCodedMixedVectorBc(cbc.kernel,
                                     cbc.offset,
                                     cbc.count,
                                     time_,
                                     pfDeltaT_,
                                     bndCfX_,
                                     bndCfY_,
                                     bndCfZ_,
                                     Uk_[0],
                                     Uk_[1],
                                     Uk_[2],
                                     dbU_.comp[0].faceCell,
                                     cbc.rRef[0],
                                     cbc.rRef[1],
                                     cbc.rRef[2],
                                     cbc.rGrad[0],
                                     cbc.rGrad[1],
                                     cbc.rGrad[2],
                                     cbc.rFrac[0],
                                     cbc.rFrac[1],
                                     cbc.rFrac[2]);
        }
        else if (cbc.target == 0)
        {
            launchCodedVectorBc(cbc.kernel,
                                cbc.offset,
                                cbc.count,
                                time_,
                                pfDeltaT_,
                                bndCfX_,
                                bndCfY_,
                                bndCfZ_,
                                Uk_[0],
                                Uk_[1],
                                Uk_[2],
                                dbU_.comp[0].faceCell,
                                cbc.rRef[0],
                                cbc.rRef[1],
                                cbc.rRef[2]);
        }
        else if (cbc.mixed)
        {
            launchCodedMixedScalarBc(cbc.kernel,
                                     cbc.offset,
                                     cbc.count,
                                     time_,
                                     pfDeltaT_,
                                     bndCfX_,
                                     bndCfY_,
                                     bndCfZ_,
                                     dp_,
                                     dbP_.faceCell,
                                     cbc.rRef[0],
                                     cbc.rGrad[0],
                                     cbc.rFrac[0]);
        }
        else
        {
            launchCodedScalarBc(cbc.kernel,
                                cbc.offset,
                                cbc.count,
                                time_,
                                pfDeltaT_,
                                bndCfX_,
                                bndCfY_,
                                bndCfZ_,
                                dp_,
                                dbP_.faceCell,
                                cbc.rRef[0]);
        }
        cbc.rUpdated = true;
    }

    void DeviceSimpleSolver::codedUpdate(SolverCodedBC& cbc)
    {
        const int nComp = (cbc.target == 0) ? 3 : 1;
        auto boundaryOf = [&](int k) -> DeviceBoundary&
        {
            return (cbc.target == 0) ? dbU_.comp[k] : dbP_;
        };
        if (codedNoRedirect(cbc.target))
        {
            // the snippet on the coded patch's own state, at once
            cbc.rUpdated = false;
            for (int k = 0; k < nComp; ++k)
            {
                deviceCopy(cbc.rRef[k], boundaryOf(k).refValue);
                deviceCopy(cbc.rGrad[k], boundaryOf(k).refGrad);
                deviceCopy(cbc.rFrac[k], boundaryOf(k).valueFraction);
            }
        }
        else if (cbc.cUpdated)
        {
            return;
        }
        codedRedirectUpdate(cbc);
        const std::size_t off = static_cast<std::size_t>(cbc.offset);
        const std::size_t bytes = static_cast<std::size_t>(cbc.count) * sizeof(scalar);
        auto copySlice = [&](DeviceBuffer<scalar>& to, const DeviceBuffer<scalar>& from)
        {
            if (bytes == 0)
            {
                return;
            }
            cudaCheck(cudaMemcpy(to.data() + off,
                                 from.data() + off,
                                 bytes,
                                 cudaMemcpyDeviceToDevice),
                      "coded redirect copy");
        };
        for (int k = 0; k < nComp; ++k)
        {
            copySlice(boundaryOf(k).refValue, cbc.rRef[k]);
            if (cbc.mixed)
            {
                copySlice(boundaryOf(k).refGrad, cbc.rGrad[k]);
                copySlice(boundaryOf(k).valueFraction, cbc.rFrac[k]);
            }
        }
        cbc.cUpdated = !codedNoRedirect(cbc.target);
    }

    void DeviceSimpleSolver::codedEvaluate(int target)
    {
        if (codedNoRedirect(target))
        {
            return;
        }
        for (SolverCodedBC& cbc : codedBCs_)
        {
            if (cbc.target != target)
            {
                continue;
            }
            // the redirect's evaluate, then fvPatchField's on the coded patch
            if (!cbc.rUpdated)
            {
                codedRedirectUpdate(cbc);
            }
            cbc.rUpdated = false;
            if (!cbc.cUpdated)
            {
                codedUpdate(cbc);
            }
            cbc.cUpdated = false;
        }
    }

    void DeviceSimpleSolver::launchCodedScalar(const SolverCodedBC& cbc)
    {
        DeviceBoundary& db = (cbc.target == 1) ? dbP_ : (cbc.target == 2) ? dbK_ : dbEps_;
        const DeviceBuffer<scalar>& fld = (cbc.target == 1) ? dp_ : (cbc.target == 2) ? dk_ : de_;
        if (cbc.mixed)
        {
            launchCodedMixedScalarBc(cbc.kernel,
                                     cbc.offset,
                                     cbc.count,
                                     time_,
                                     pfDeltaT_,
                                     bndCfX_,
                                     bndCfY_,
                                     bndCfZ_,
                                     fld,
                                     db.faceCell,
                                     db.refValue,
                                     db.refGrad,
                                     db.valueFraction);
        }
        else
        {
            launchCodedScalarBc(cbc.kernel,
                                cbc.offset,
                                cbc.count,
                                time_,
                                pfDeltaT_,
                                bndCfX_,
                                bndCfY_,
                                bndCfZ_,
                                fld,
                                db.faceCell,
                                db.refValue);
        }
    }

    // OpenFOAM updates p's patches in the pEqn constructor (fvMatrix.C:396), after the momentum predictor, whose grad(p)
    // reads them as the last p.relax() left them. The paths that take OpenFOAM's update points (ofUpdatePoints_) run p's
    // coded and expression conditions there, as totalPressure's. CONTROL BRAE_CONTROL_CODED_P_AT_MOMENTUM=1: at the
    // momentum assembly, as before.
    bool DeviceSimpleSolver::codedPAtPressure() const
    {
        static const bool atMomentum = std::getenv("BRAE_CONTROL_CODED_P_AT_MOMENTUM") != nullptr;
        return ofUpdatePoints_ && !atMomentum;
    }

    bool DeviceSimpleSolver::updateCodedAndExprP()
    {
        bool any = false;
        for (SolverCodedBC& cbc : codedBCs_)
        {
            if (cbc.target == 1)
            {
                codedUpdate(cbc);
                any = true;
            }
        }
        for (const ExprPatchBC& e : exprBCs_)
        {
            if (e.target == 1)
            {
                any = true;
            }
        }
        if (any)
        {
            evaluateExprBCs(1u << 1);
        }
        return any;
    }

    // OpenFOAM updates k's and epsilon's or omega's patches in the turbulence correction, not at the momentum assembly:
    // epsilon_ or omega_.boundaryFieldRef().updateCoeffs() at its top (kEpsilon.C:247, kOmegaSSTBase.C:541), k in kEqn's
    // constructor (kEpsilon.C:273, kOmegaSSTBase.C:600). Until then the closure's gradients read the values the last
    // evaluate left, kOmegaSST's CDkOmega fvc::grad(k_) among them (kOmegaSSTBase.C:557), which correctTurbulence hands
    // them (kStored, epsStored) taken before these updates. MEASURED on the bc_rows exprFixedValue k_inlet_time arm,
    // simpleFoam under kOmegaSST: run at the momentum assembly, k 1.348e-07 from OpenFOAM at step 20, the exprMixed arms
    // whose valueFraction is below 1 7.0e-07 to 8.1e-07, and pimpleFoam's k_inlet 9.0e-06 in nut (Arrhenius 6730351,
    // 6738231); here, every arm of the six expression rows within 1.7e-11 (6738230). CONTROL
    // BRAE_CONTROL_CODED_TURB_AT_MOMENTUM=1: at the momentum assembly, as before.
    bool DeviceSimpleSolver::codedTurbulenceAtClosure() const
    {
        static const bool atMomentum = std::getenv("BRAE_CONTROL_CODED_TURB_AT_MOMENTUM") != nullptr;
        return ofUpdatePoints_ && !atMomentum;
    }

    // A fixedValue kind's updateCoeffs assigns the patch value (fixedValueFvPatchField's operator==, which codedFixedValue
    // and exprFixedValue take: codedFixedValueFvPatchField.C:277-296, exprFixedValueFvPatchField.C:187-223), so the
    // gradients after it read the new value: CDkOmega's fvc::grad(omega) after omega_.boundaryFieldRef().updateCoeffs()
    // (kOmegaSSTBase.C:541-557), kEqn's after its constructor. A mixed kind moves only its coefficients until evaluate.
    void DeviceSimpleSolver::storeCodedAndExprFixedFaces(
        int target,
        DeviceBuffer<scalar>& stored)
    {
        const DeviceBoundary& db = (target == 2) ? dbK_ : dbEps_;
        if (stored.size() != db.refValue.size())
        {
            return;
        }
        auto copySlice = [&](int offset, int count)
        {
            if (count <= 0)
            {
                return;
            }
            cudaCheck(cudaMemcpy(stored.data() + offset,
                                 db.refValue.data() + offset,
                                 static_cast<std::size_t>(count) * sizeof(scalar),
                                 cudaMemcpyDeviceToDevice),
                      "coded or expression stored value");
        };
        for (const SolverCodedBC& cbc : codedBCs_)
        {
            if (cbc.target == target && !cbc.mixed)
            {
                copySlice(cbc.offset, cbc.count);
            }
        }
        for (const ExprPatchBC& e : exprBCs_)
        {
            if (e.target == target && !e.mixed)
            {
                copySlice(e.offset, e.count);
            }
        }
    }

    void DeviceSimpleSolver::updateCodedAndExprTurbulence(int target)
    {
        for (const SolverCodedBC& cbc : codedBCs_)
        {
            if (cbc.target == target)
            {
                launchCodedScalar(cbc);
            }
        }
        evaluateExprBCs(1u << target);
    }

    std::vector<DeviceSimpleSolver::CodedMixedState> DeviceSimpleSolver::codedMixedState(int target) const
    {
        std::vector<CodedMixedState> out;
        for (const SolverCodedBC& cbc : codedBCs_)
        {
            if (!cbc.mixed || cbc.target != target)
            {
                continue;
            }
            CodedMixedState st;
            st.patch = cbc.patch;
            const std::size_t a = static_cast<std::size_t>(cbc.offset);
            const std::size_t n = static_cast<std::size_t>(cbc.count);
            auto slice = [&](const DeviceBuffer<scalar>& b)
            {
                const std::vector<scalar> h = b.host();
                if (a + n > h.size())
                {
                    throw std::runtime_error("brae: codedMixed patch '" + cbc.patch + "' lies outside its device boundary");
                }
                return std::vector<scalar>(h.begin() + static_cast<std::ptrdiff_t>(a),
                                           h.begin() + static_cast<std::ptrdiff_t>(a + n));
            };
            if (target == 0)
            {
                st.comps = 3;
                std::vector<scalar> rv[3], rg[3];
                for (int k = 0; k < 3; ++k)
                {
                    rv[k] = slice(dbU_.comp[k].refValue);
                    rg[k] = slice(dbU_.comp[k].refGrad);
                }
                for (std::size_t i = 0; i < n; ++i)
                {
                    for (int k = 0; k < 3; ++k)
                    {
                        st.refValue.push_back(rv[k][i]);
                        st.refGrad.push_back(rg[k][i]);
                    }
                }
                st.valueFraction = slice(dbU_.comp[0].valueFraction);
            }
            else
            {
                const DeviceBoundary& db = (target == 1) ? dbP_ : (target == 2) ? dbK_ : dbEps_;
                st.refValue = slice(db.refValue);
                st.refGrad = slice(db.refGrad);
                st.valueFraction = slice(db.valueFraction);
            }
            out.push_back(std::move(st));
        }
        // ...and an exprMixed patch's, whose state the last evaluateExprBCs set (exprMixedFvPatchField.C:385-391 writes
        // mixed's entries first)
        for (const ExprPatchBC& e : exprBCs_)
        {
            if (!e.mixed || e.target != target || target == 0)
            {
                continue;
            }
            const DeviceBoundary& db = (target == 1) ? dbP_ : (target == 2) ? dbK_ : dbEps_;
            const std::size_t a = static_cast<std::size_t>(e.offset);
            const std::size_t n = static_cast<std::size_t>(e.count);
            auto slice = [&](const DeviceBuffer<scalar>& b)
            {
                const std::vector<scalar> h = b.host();
                if (a + n > h.size())
                {
                    throw std::runtime_error("brae: exprMixed patch '" + e.patch + "' lies outside its device boundary");
                }
                return std::vector<scalar>(h.begin() + static_cast<std::ptrdiff_t>(a),
                                           h.begin() + static_cast<std::ptrdiff_t>(a + n));
            };
            CodedMixedState st;
            st.patch = e.patch;
            st.refValue = slice(db.refValue);
            st.refGrad = slice(db.refGrad);
            st.valueFraction = slice(db.valueFraction);
            out.push_back(std::move(st));
        }
        // ...and the mapped mixed pair's on U (unit MAP2), as the last updateMapped2U set them: mappedMixedFvPatchField.C:
        // 234-239 and mappedMixedFieldFvPatchField.C:192-198 end in mixedFvPatchField::write
        if (target == 0)
        {
            std::vector<scalar> rv[3];
            std::vector<scalar> rg[3];
            std::vector<scalar> vf;
            for (const Mapped2U& e : mapped2U_)
            {
                if (e.kind != Mapped2U::Mixed)
                {
                    continue;
                }
                if (vf.empty())
                {
                    for (int k = 0; k < 3; ++k)
                    {
                        rv[k] = dbU_.comp[k].refValue.host();
                        rg[k] = dbU_.comp[k].refGrad.host();
                    }
                    vf = dbU_.comp[0].valueFraction.host();
                }
                const std::size_t a = static_cast<std::size_t>(e.offset);
                const std::size_t n = static_cast<std::size_t>(e.count);
                if (a + n > vf.size() || a + n > rg[0].size())
                {
                    throw std::runtime_error("brae: mapped mixed patch '" + e.name + "' lies outside its device boundary");
                }
                CodedMixedState st;
                st.patch = e.name;
                st.comps = 3;
                for (std::size_t i = a; i < a + n; ++i)
                {
                    for (int k = 0; k < 3; ++k)
                    {
                        st.refValue.push_back(rv[k][i]);
                        st.refGrad.push_back(rg[k][i]);
                    }
                    st.valueFraction.push_back(vf[i]);
                }
                out.push_back(std::move(st));
            }
        }
        return out;
    }
