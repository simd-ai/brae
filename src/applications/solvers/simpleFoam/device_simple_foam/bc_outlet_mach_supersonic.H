// outletMachNumberPressure and supersonicFreestream
// In place in device_simple_foam.cu, at namespace scope.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
    // outletMachNumberPressureFvPatchScalarField::updateCoeffs (.C:142-242, mach_number_patch_fields.cuh) where rhoSimpleFoam
    // runs it: pEqn.H's matrix construction (stage 1, every non-orthogonal pass) and, under a pressure limit, the
    // p.correctBoundaryConditions() after the U correction (stage 2). It reads p.oldTime()'s and U.oldTime()'s patch values,
    // and an old level is created by its first oldTime() call as a copy of the field as it stands, then stored again only
    // at the next time index's first change of the field (GeometricField.C:904-980). So in the process's first iteration p's
    // old level is the start value at the first update and that update's own value after it (the next fvMatrix
    // constructor's boundaryFieldRef() stores it, fvMatrix.C:396), and U's is U as the momentum solve left it; from the
    // second iteration on both are the previous iteration's end (constrainPressure's p.boundaryFieldRef() and UEqn's matrix
    // store them), captured at stage 0. U_b is U's patch values as they stand, rho_b the registered rho's (lookupPatchField
    // "rho", rhoBndP_: pEqn.H assigns it after both updates), gamma thermo.gamma()'s, Cp/(Cp - R) on a perfect gas with
    // hConst (species::thermo::gamma, thermoI.H). CONTROLS BRAE_CONTROL_OUTLET_MACH_FROZEN=1: the file's value held;
    // BRAE_CONTROL_OUTLET_MACH_PB_CURRENT=1: pb the patch's value as it stands at each update, not the old level's
    void DeviceSimpleSolver::updateOutletMachP(int stage)
    {
        if (outletMachP_.empty())
        {
            return;
        }
        static const bool frozen = std::getenv("BRAE_CONTROL_OUTLET_MACH_FROZEN") != nullptr;
        static const bool pbCurrent = std::getenv("BRAE_CONTROL_OUTLET_MACH_PB_CURRENT") != nullptr;
        if (frozen)
        {
            return;
        }
        const std::string who = "brae: p patch '" + outletMachP_.front().name + "' (outletMachNumberPressure): ";
        // thermo.gamma() is carried for a perfect gas with hConst (ThermoCoeffs); phi must be a mass flux (.C:162-166)
        if (!compressible_ || tc_.model != ThermoModel::perfectGas)
        {
            throw std::runtime_error(who + "this driver carries it on a compressible perfect gas only.");
        }
        if (stage == 0 && outletMachFirst_)
        {
            return;
        }
        const std::size_t nB = static_cast<std::size_t>(dbP_.n);
        if (rhoBndP_.size() != nB)
        {
            throw std::runtime_error(who + "it needs the registered rho's patch values on every boundary face.");
        }
        std::vector<scalar> rv = dbP_.refValue.host();
        const std::vector<vector> Ub = UPatchValuesNow();
        if (rv.size() != nB || Ub.size() != nB)
        {
            throw std::runtime_error(who + "p's and U's boundary arrays do not span the same faces.");
        }
        if (stage == 0)
        {
            for (OutletMachP& e : outletMachP_)
            {
                e.pOld.assign(rv.begin() + e.start, rv.begin() + e.start + e.count);
                e.UOld.assign(Ub.begin() + e.start, Ub.begin() + e.start + e.count);
            }
            return;
        }
        const std::vector<scalar> rho = rhoBndP_.host();
        // species::thermo::gamma: Cp/(Cp - CpMCv), hConst's Cp_ + perfectGas::Cp (0), perfectGas::CpMCv = R
        const scalar Cp = tc_.Cp + scalar(0);
        const scalar gammaFace = Cp/(Cp - tc_.R);
        for (OutletMachP& e : outletMachP_)
        {
            const std::size_t s = static_cast<std::size_t>(e.start);
            const std::size_t n = static_cast<std::size_t>(e.count);
            if (outletMachFirst_)
            {
                e.pOld.assign(rv.begin() + s, rv.begin() + s + n);
                e.UOld.assign(Ub.begin() + s, Ub.begin() + s + n);
            }
            const std::vector<scalar> pbNow(rv.begin() + s, rv.begin() + s + n);
            const std::vector<vector> UbNow(Ub.begin() + s, Ub.begin() + s + n);
            const std::vector<scalar> rhoNow(rho.begin() + s, rho.begin() + s + n);
            const std::vector<scalar> gamma(n, gammaFace);
            const std::vector<scalar> pbNew = outletMachNumberPressure(e.c, "brae: p patch '" + e.name + "': ",
                                                                       pbCurrent ? pbNow : e.pOld, UbNow, e.UOld, gamma,
                                                                       rhoNow, e.magSf);
            for (std::size_t i = 0; i < n; ++i)
            {
                rv[s + i] = pbNew[i];
            }
            // the process's first update creates p's old level before its operator==; the next constructor stores the
            // updated field in it
            if (outletMachFirst_)
            {
                e.pOld = pbNew;
            }
        }
        outletMachFirst_ = false;
        dbP_.refValue.copyFrom(rv);
    }

    // supersonicFreestreamFvPatchVectorField::updateCoeffs (.C:155-285, mach_number_patch_fields.cuh) where rhoSimpleFoam
    // runs it: UEqn's matrix construction, on the cells the iteration starts from, and pEqn.H's U.correctBoundaryConditions()
    // after the U correction (the momentum solve's evaluate cleared updated()), on the corrected cells. p_b is p's patch
    // values as they stand (pb), psi_b thermo:psi's, 1/(R T_b) on a perfect gas (perfectGasI.H), and T_b T's, both as the
    // last thermo.correct() left them (TBnd_). It sets refValue and valueFraction; the value is the next evaluate's blend,
    // and the assembly's fvc::grad(U) reads the stored one (UbStored_). CONTROL BRAE_CONTROL_SUPERSONIC_FREESTREAM_FROZEN=1:
    // the constructor's refValue (the file's value) and valueFraction 1 held
    void DeviceSimpleSolver::updateSupersonicFreestreamU(const DeviceBuffer<scalar>& pb)
    {
        if (supersonicU_.empty())
        {
            return;
        }
        static const bool frozen = std::getenv("BRAE_CONTROL_SUPERSONIC_FREESTREAM_FROZEN") != nullptr;
        if (frozen)
        {
            return;
        }
        const std::string who = "brae: U patch '" + supersonicU_.front().name + "' (supersonicFreestream): ";
        if (!compressible_ || tc_.model != ThermoModel::perfectGas)
        {
            throw std::runtime_error(who + "this driver carries it on a compressible perfect gas only.");
        }
        // Without a momentum predictor OpenFOAM does not evaluate U between the assembly's update and the corrector's
        // U.correctBoundaryConditions(), which then keeps the assembly's coefficients (fvPatchField::evaluate)
        if (!ctl_.momentumPredictor)
        {
            throw std::runtime_error(who + "momentumPredictor is off, under which the patch keeps the assembly's "
                                     "coefficients through the corrector; not carried by this driver.");
        }
        const std::size_t nB = static_cast<std::size_t>(dbU_.n);
        if (TBnd_.size() != nB || pb.size() != nB)
        {
            throw std::runtime_error(who + "it needs p's and T's patch values on every boundary face.");
        }
        if (supersonicCells_.size() == 0)
        {
            std::vector<label> cells;
            for (const SupersonicU& e : supersonicU_)
            {
                cells.insert(cells.end(), e.faceCells.begin(), e.faceCells.end());
            }
            supersonicCells_.copyFrom(cells);
        }
        std::vector<scalar> Uc[3];
        for (int k = 0; k < 3; ++k)
        {
            DeviceBuffer<scalar> gathered;
            deviceGatherIndexed(Uk_[k], supersonicCells_, gathered);
            Uc[k] = gathered.host();
        }
        const std::vector<scalar> ph = pb.host();
        const std::vector<scalar> Tb = TBnd_.host();
        std::vector<scalar> ref[3];
        std::vector<scalar> vfk[3];
        for (int k = 0; k < 3; ++k)
        {
            ref[k] = dbU_.comp[k].refValue.host();
            vfk[k] = dbU_.comp[k].valueFraction.host();
        }
        std::size_t cellOff = 0;
        for (const SupersonicU& e : supersonicU_)
        {
            const std::size_t s = static_cast<std::size_t>(e.start);
            const std::size_t n = static_cast<std::size_t>(e.count);
            std::vector<vector> U(n);
            std::vector<scalar> pp(n);
            std::vector<scalar> psi(n);
            std::vector<scalar> T(n);
            for (std::size_t i = 0; i < n; ++i)
            {
                U[i] = vector{Uc[0][cellOff + i], Uc[1][cellOff + i], Uc[2][cellOff + i]};
                pp[i] = ph[s + i];
                T[i] = Tb[s + i];
                // perfectGas::psi(p, T) = 1.0/(R()*T)
                psi[i] = 1.0/(tc_.R*T[i]);
            }
            cellOff += n;
            std::vector<vector> Up;
            std::vector<scalar> vf;
            supersonicFreestream(e.c, "brae: U patch '" + e.name + "': ", U, e.nf, pp, psi, T, Up, vf);
            for (std::size_t i = 0; i < n; ++i)
            {
                ref[0][s + i] = Up[i].x;
                ref[1][s + i] = Up[i].y;
                ref[2][s + i] = Up[i].z;
                for (int k = 0; k < 3; ++k)
                {
                    vfk[k][s + i] = vf[i];
                }
            }
        }
        for (int k = 0; k < 3; ++k)
        {
            dbU_.comp[k].refValue.copyFrom(ref[k]);
            dbU_.comp[k].valueFraction.copyFrom(vfk[k]);
        }
    }
