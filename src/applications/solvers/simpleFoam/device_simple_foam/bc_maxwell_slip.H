// maxwellSlipU (and the slip patches' values now)
// In place in device_simple_foam.cu, at namespace scope.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
    // maxwellSlipU (rhoCentralFoam's BCs) under this driver: partialSlip faces of the device boundary (symMask 2), whose
    // slip fraction and reference the symmetry update turns into the per-component blend (transformSlipComponents);
    // updateMaxwellSlipU writes the two at each of the patch's updates
    void DeviceSimpleSolver::setMaxwellSlip(std::vector<MaxwellSlipPatch> patches)
    {
        maxwell_.clear();
        if (patches.empty())
        {
            return;
        }
        const std::string who = "brae: U patch '" + patches.front().name + "' (maxwellSlipU): ";
        // psi_b = 1/(R T_b) (perfectGas.H) is the only equation of state carried here
        if (!compressible_ || tc_.model != ThermoModel::perfectGas)
        {
            throw std::runtime_error(who + "this driver carries it on a perfect gas only.");
        }
        // Without a momentum predictor OpenFOAM does not evaluate U between the assembly's update and the corrector's
        // U.correctBoundaryConditions(), which then finds the patch updated() and keeps the assembly's coefficients
        // (fvPatchField::evaluate); the patch's values in between are the last iteration's. Not carried here
        if (!ctl_.momentumPredictor)
        {
            throw std::runtime_error(who + "momentumPredictor is off, under which the patch keeps the previous iteration's "
                                     "values through the assembly; not carried by this driver.");
        }
        const std::size_t nB = static_cast<std::size_t>(dbU_.n);
        if (dbU_.slipFraction.size() != nB
            || dbU_.slipRef[0].size() != nB
            || dbU_.slipRef[1].size() != nB
            || dbU_.slipRef[2].size() != nB
            || dbU_.comp[0].symMask.size() != nB)
        {
            throw std::runtime_error(who + "the device boundary carries no partialSlip faces to update.");
        }
        // thermal creep's fvc::grad(T) is Gauss linear on the cells and T's patch values (the driver refuses another
        // grad(T) scheme); across a coupled interface the gradient takes the neighbour's cells, not carried here
        bool creep = false;
        for (const MaxwellSlipPatch& mp : patches)
        {
            creep = creep || mp.thermalCreep;
        }
        if (creep && (hasCyclic_ || hasAMI_))
        {
            throw std::runtime_error(who + "thermalCreep on a mesh with a coupled interface: its fvc::grad(T) across the "
                                     "interface is not carried here.");
        }
        const std::vector<label> sym = dbU_.comp[0].symMask.host();
        const std::vector<label> faceCell = dbU_.comp[0].faceCell.host();
        std::vector<label> cells;
        std::vector<label> mask(nB, 0);
        std::vector<scalar> ub[3] = {std::vector<scalar>(nB, 0), std::vector<scalar>(nB, 0), std::vector<scalar>(nB, 0)};
        for (const MaxwellSlipPatch& mp : patches)
        {
            const std::size_t off = static_cast<std::size_t>(mp.bndOffset);
            const std::size_t n = static_cast<std::size_t>(mp.nFaces);
            if (off + n > nB || mp.Uwall.size() != n || mp.value.size() != n)
            {
                throw std::runtime_error("brae: U patch '" + mp.name + "' (maxwellSlipU): its faces fall outside the device "
                                         "boundary arrays.");
            }
            for (std::size_t i = 0; i < n; ++i)
            {
                if (sym[off + i] != 2)
                {
                    throw std::runtime_error("brae: U patch '" + mp.name + "' (maxwellSlipU): face " + std::to_string(i)
                                             + " is not a partialSlip face of the device boundary.");
                }
                mask[off + i] = 1;
                cells.push_back(faceCell[off + i]);
                // the value it was read with, which the first assembly's fvc::grad(U) reads
                ub[0][off + i] = mp.value[i].x;
                ub[1][off + i] = mp.value[i].y;
                ub[2][off + i] = mp.value[i].z;
            }
        }
        maxwellMask_.copyFrom(mask);
        maxwellCells_.copyFrom(cells);
        for (int k = 0; k < 3; ++k)
        {
            UbMaxwell_[k].copyFrom(ub[k]);
        }
        maxwell_ = std::move(patches);
    }

    // maxwellSlipUFvPatchVectorField::updateCoeffs (.C:148-192), curvature off (the factory refuses it):
    //     C1 = sqrt(psi_b*piByTwo)*(2 - a)/a, valueFraction = 1/(1 + deltaCoeffs*C1*(mu_b/rho_b)), refValue = Uwall
    //     thermalCreep: refValue -= 3 nu/(4 T_b) transform(I - n n, grad(T)_b)
    // in OpenFOAM's operation order. grad(T)_b is gaussGrad's patch value, the face cell's gradient plus
    // n (snGrad(T) - n & it) (gaussGrad.C, correctBoundaryConditions), with T's snGrad taken as (T_b - T_c) deltaCoeffs,
    // whose normal part (I - n n) removes, as rhoCentralFoam's port does (rhoCentralSlipBCs.cu). mu_b and psi_b are thermo:mu's and thermo:psi's patch values, from T_b as the last
    // thermo.correct() left it (TBnd_); rho_b is the registered rho's (lookupPatchField("rho"), rhoBndP_), which pEqn.H
    // assigns after the corrector's U.correctBoundaryConditions(), so both updates of an iteration read the previous tail's.
    // CONTROL BRAE_CONTROL_MAXWELL_SLIP_FROZEN=1: the constructor's valueFraction 1 and refValue the read value for the
    // whole run, a no-slip wall for a wall at rest
    void DeviceSimpleSolver::updateMaxwellSlipU()
    {
        if (maxwell_.empty())
        {
            return;
        }
        static const bool frozen = std::getenv("BRAE_CONTROL_MAXWELL_SLIP_FROZEN") != nullptr;
        if (frozen)
        {
            return;
        }
        const std::size_t nB = static_cast<std::size_t>(dbU_.n);
        if (TBnd_.size() != nB || rhoBndP_.size() != nB || dbU_.comp[0].deltaCoeffs.size() != nB)
        {
            throw std::runtime_error("brae: maxwellSlipU needs T's and the registered rho's patch values on every boundary "
                                     "face.");
        }
        DeviceBuffer<scalar> muB;
        deviceThermoMuBoundary(TBnd_, tc_, muB);
        auto slice = [](const DeviceBuffer<scalar>& b, std::size_t off, std::size_t n)
        {
            std::vector<scalar> h(n);
            if (n)
            {
                cudaCheck(cudaMemcpy(h.data(), b.data() + off, n * sizeof(scalar), cudaMemcpyDeviceToHost),
                          "maxwellSlipU slice D2H");
            }
            return h;
        };
        auto put = [](DeviceBuffer<scalar>& b, std::size_t off, const std::vector<scalar>& h)
        {
            if (!h.empty())
            {
                cudaCheck(cudaMemcpy(b.data() + off, h.data(), h.size() * sizeof(scalar), cudaMemcpyHostToDevice),
                          "maxwellSlipU slice H2D");
            }
        };
        // thermal creep's fvc::grad(T): Gauss linear on thermo's T and its patch values as they stand, at the faces' cells
        bool creep = false;
        for (const MaxwellSlipPatch& mp : maxwell_)
        {
            creep = creep || mp.thermalCreep;
        }
        std::vector<scalar> gc[3];
        std::vector<scalar> TcAll;
        if (creep)
        {
            DeviceBuffer<scalar> g[3];
            deviceGaussGrad(dm_, th_.T, TBnd_, g[0], g[1], g[2]);
            for (int k = 0; k < 3; ++k)
            {
                DeviceBuffer<scalar> gathered;
                deviceGatherIndexed(g[k], maxwellCells_, gathered);
                gc[k] = gathered.host();
            }
            DeviceBuffer<scalar> gathered;
            deviceGatherIndexed(th_.T, maxwellCells_, gathered);
            TcAll = gathered.host();
        }
        // constant::mathematical::piByTwo
        const scalar piByTwo = 0.5*M_PI;
        std::size_t cellOff = 0;
        for (const MaxwellSlipPatch& mp : maxwell_)
        {
            const std::size_t off = static_cast<std::size_t>(mp.bndOffset);
            const std::size_t n = static_cast<std::size_t>(mp.nFaces);
            const std::vector<scalar> Tb = slice(TBnd_, off, n);
            const std::vector<scalar> rho = slice(rhoBndP_, off, n);
            const std::vector<scalar> mu = slice(muB, off, n);
            const std::vector<scalar> dc = slice(dbU_.comp[0].deltaCoeffs, off, n);
            std::vector<scalar> nf[3];
            if (mp.thermalCreep)
            {
                nf[0] = slice(dbU_.nx, off, n);
                nf[1] = slice(dbU_.ny, off, n);
                nf[2] = slice(dbU_.nz, off, n);
            }
            const scalar a = mp.accommodationCoeff;
            std::vector<scalar> vf(n);
            std::vector<scalar> r[3] = {std::vector<scalar>(n), std::vector<scalar>(n), std::vector<scalar>(n)};
            for (std::size_t i = 0; i < n; ++i)
            {
                // perfectGas::psi = 1/(R T)
                const scalar psi = 1.0/(tc_.R*Tb[i]);
                const scalar C1 = std::sqrt(psi*piByTwo)*(2.0 - a)/a;
                const scalar nu = mu[i]/rho[i];
                vf[i] = 1.0/(1.0 + dc[i]*C1*nu);
                scalar R[3] = {mp.Uwall[i].x, mp.Uwall[i].y, mp.Uwall[i].z};
                if (mp.thermalCreep)
                {
                    const std::size_t j = cellOff + i;
                    const scalar nv[3] = {nf[0][i], nf[1][i], nf[2][i]};
                    const scalar g[3] = {gc[0][j], gc[1][j], gc[2][j]};
                    const scalar sn = (Tb[i] - TcAll[j])*dc[i];
                    const scalar d = sn - (nv[0]*g[0] + nv[1]*g[1] + nv[2]*g[2]);
                    scalar gb[3];
                    for (int k = 0; k < 3; ++k)
                    {
                        gb[k] = g[k] + nv[k]*d;
                    }
                    // (I - n n) & grad(T)_b, row by row of the tensor
                    const scalar f = (3.0*nu)/(4.0*Tb[i]);
                    for (int k = 0; k < 3; ++k)
                    {
                        scalar t = 0;
                        for (int l = 0; l < 3; ++l)
                        {
                            const scalar Ikl = k == l ? scalar(1) : scalar(0);
                            t += (Ikl - nv[k]*nv[l])*gb[l];
                        }
                        R[k] = R[k] - f*t;
                    }
                }
                r[0][i] = R[0];
                r[1][i] = R[1];
                r[2][i] = R[2];
            }
            cellOff += n;
            put(dbU_.slipFraction, off, vf);
            for (int k = 0; k < 3; ++k)
            {
                put(dbU_.slipRef[k], off, r[k]);
            }
        }
    }

    void DeviceSimpleSolver::maxwellSlipState(
        std::size_t i,
        std::vector<scalar>& valueFraction,
        std::vector<vector>& refValue) const
    {
        const MaxwellSlipPatch& mp = maxwell_.at(i);
        const std::size_t off = static_cast<std::size_t>(mp.bndOffset);
        const std::size_t n = static_cast<std::size_t>(mp.nFaces);
        const std::vector<scalar> vf = dbU_.slipFraction.host();
        const std::vector<scalar> rx = dbU_.slipRef[0].host();
        const std::vector<scalar> ry = dbU_.slipRef[1].host();
        const std::vector<scalar> rz = dbU_.slipRef[2].host();
        valueFraction.assign(vf.begin() + static_cast<std::ptrdiff_t>(off),
                             vf.begin() + static_cast<std::ptrdiff_t>(off + n));
        refValue.resize(n);
        for (std::size_t j = 0; j < n; ++j)
        {
            refValue[j] = vector{rx[off + j], ry[off + j], rz[off + j]};
        }
    }

    std::vector<vector> DeviceSimpleSolver::UPatchValuesNow() const
    {
        DeviceBuffer<scalar> b[3];
        for (int k = 0; k < 3; ++k)
        {
            deviceBCValue(dbU_.comp[k], Uk_[k], b[k]);
        }
        if (freestreamStored())
        {
            const DeviceBuffer<scalar>* stored[3] = {&UbStored_[0], &UbStored_[1], &UbStored_[2]};
            deviceStoredFreestreamValues(dbU_, stored, b);
        }
        const std::vector<scalar> x = b[0].host();
        const std::vector<scalar> y = b[1].host();
        const std::vector<scalar> z = b[2].host();
        std::vector<vector> v(x.size());
        for (std::size_t i = 0; i < v.size(); ++i)
        {
            v[i] = vector{x[i], y[i], z[i]};
        }
        return v;
    }
