// the pressure family: totalPressure (and its psi form), hydrostatic, syringe, plenum, p tables
// In place in device_simple_foam.cu, at namespace scope.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
    namespace
    {
    // totalPressureFvPatchScalarField.C:175-197, the high-speed branch, face by face: psi_b = 1/(R T_b) (perfectGas.H), and
    // each field product rounded alone as OpenFOAM's field operations round them (no contraction into an FMA)
    __global__ void totalPressurePsiSimpleK(
        int n,
        const label* __restrict__ faces,
        const scalar* __restrict__ gamma,
        scalar R,
        const scalar* __restrict__ TBnd,
        const scalar* __restrict__ p0,
        const scalar* __restrict__ phi,
        const scalar* __restrict__ ux,
        const scalar* __restrict__ uy,
        const scalar* __restrict__ uz,
        scalar* __restrict__ ref)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n)
        {
            return;
        }
        const label k = faces[i];
        const scalar psi = scalar(1) / __dmul_rn(R, TBnd[k]);
        const scalar ng = (phi[k] < 0) ? scalar(1) : scalar(0);   // Foam::neg
        const scalar m = __dadd_rn(__dadd_rn(__dmul_rn(ux[k], ux[k]), __dmul_rn(uy[k], uy[k])), __dmul_rn(uz[k], uz[k]));
        const scalar g = gamma[i];
        if (g > 1)
        {
            const scalar gM1ByG = (g - 1) / g;
            const scalar head = __dmul_rn(__dmul_rn(__dmul_rn(__dmul_rn(scalar(0.5), psi), gM1ByG), ng), m);
            ref[k] = p0[k] / pow(scalar(1.0) + head, scalar(1.0) / gM1ByG);
        }
        else
        {
            const scalar head = __dmul_rn(__dmul_rn(__dmul_rn(scalar(0.5), psi), ng), m);
            ref[k] = p0[k] / (scalar(1.0) + head);
        }
    }
    } // namespace

    namespace
    {
    // u[k] += r[i] on a list of boundary faces, a component at a time
    __global__ void addAtFacesK(
        int n,
        const label* __restrict__ faces,
        const scalar* __restrict__ rx,
        const scalar* __restrict__ ry,
        const scalar* __restrict__ rz,
        scalar* __restrict__ ux,
        scalar* __restrict__ uy,
        scalar* __restrict__ uz)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n)
        {
            return;
        }
        const label k = faces[i];
        ux[k] = ux[k] + rx[i];
        uy[k] = uy[k] + ry[i];
        uz[k] = uz[k] + rz[i];
    }
    } // namespace

    // the boundary rho the total-pressure family reads: `registered` (the solver's rho), but on the faces of a patch naming
    // `rho thermo:rho`, thermo's (thermoRhoBoundary: the last EEqn's thermo.correct(), as OpenFOAM's registry holds it at
    // the update). Two device copies per update, no host transfer. Before, those patches read the registered rho, the
    // name dropped. CONTROL BRAE_CONTROL_TOTAL_PRESSURE_RHO_REGISTERED=1: the registered rho everywhere, as before
    const DeviceBuffer<scalar>* DeviceSimpleSolver::totalPressureRho(const DeviceBuffer<scalar>* registered)
    {
        static const bool registeredOnly = std::getenv("BRAE_CONTROL_TOTAL_PRESSURE_RHO_REGISTERED") != nullptr;
        if (!registered || tpThermoRho_.empty() || registeredOnly)
        {
            return registered;
        }
        return &withThermoRhoRuns(*registered, tpThermoRho_, tpRhoNamed_);
    }

    // `registered` on the boundary layout with the runs' faces taken from thermo:rho (thermoRhoBoundary), into `out`: two
    // or more device copies, no host transfer
    const DeviceBuffer<scalar>& DeviceSimpleSolver::withThermoRhoRuns(
        const DeviceBuffer<scalar>& registered,
        const std::vector<FaceRange>& runs,
        DeviceBuffer<scalar>& out) const
    {
        const DeviceBuffer<scalar>& th = thermoRhoBoundary("(rho thermo:rho)");
        const std::size_t n = registered.size();
        if (out.size() != n)
        {
            out.resize(n);
        }
        cudaCheck(cudaMemcpyAsync(out.data(),
                                  registered.data(),
                                  n*sizeof(scalar),
                                  cudaMemcpyDeviceToDevice),
                  "rho thermo:rho (registered)");
        for (const FaceRange& r : runs)
        {
            cudaCheck(cudaMemcpyAsync(out.data() + r.start,
                                      th.data() + r.start,
                                      static_cast<std::size_t>(r.count)*sizeof(scalar),
                                      cudaMemcpyDeviceToDevice),
                      "rho thermo:rho (runs)");
        }
        return out;
    }

    void DeviceSimpleSolver::setTotalPressurePsi(const std::vector<TotalPressurePsi>& v)
    {
        if (v.empty())
        {
            return;
        }
        // the branch is taken where p is a pressure (:163); rhoSimpleFoam's is, and its psi is the perfect gas's
        if (!compressible_ || tc_.model != ThermoModel::perfectGas)
        {
            throw std::runtime_error("brae: totalPressure's psi branch is carried on a perfect-gas rhoSimpleFoam p only "
                                     "(psi = 1/(R T), perfectGas.H).");
        }
        std::vector<label> faces;
        std::vector<scalar> gamma;
        for (const TotalPressurePsi& e : v)
        {
            for (label i = 0; i < e.count; ++i)
            {
                faces.push_back(e.start + i);
                gamma.push_back(e.gamma);
            }
        }
        tpPsiFaces_.copyFrom(faces);
        tpPsiGamma_.copyFrom(gamma);
    }

    void DeviceSimpleSolver::updatePressureFamilyState()
    {
        // CONTROL BRAE_CONTROL_PRESSURE_FAMILY_STATE_FROZEN=1: the values the patches start from, held
        static const bool frozen = std::getenv("BRAE_CONTROL_PRESSURE_FAMILY_STATE_FROZEN") != nullptr;
        if ((syringeP_.empty() && plenumP_.empty()) || frozen)
        {
            return;
        }
        // what each face holds (*this), phi on the patch as it stands, and U's patch values (plenumPressure's
        // lookupPatchField(U)), as the last evaluate left them
        std::vector<scalar> rv = dbP_.refValue.host();
        const std::vector<scalar> phi = phiBnd_.host();
        std::vector<scalar> ub[3];
        if (!plenumP_.empty())
        {
            for (int c = 0; c < 3; ++c)
            {
                DeviceBuffer<scalar> b;
                deviceBCValue(dbU_.comp[c], Uk_[c], b);
                ub[c] = b.host();
            }
        }
        for (SyringeP& e : syringeP_)
        {
            // syringePressureFvPatchScalarField.C:201-219: sum((*this*psi)*phi) of a volumetric flux, sum(phi) of a mass one
            scalar fluxTerm = 0;
            for (label i = 0; i < e.count; ++i)
            {
                const std::size_t f = static_cast<std::size_t>(e.start + i);
                fluxTerm += compressible_ ? phi[f] : (rv[f]*e.st.psi)*phi[f];
            }
            const scalar ps = e.st.update(pfTimeIndex_, time_, pfDeltaT_, fluxTerm);
            for (label i = 0; i < e.count; ++i)
            {
                rv[static_cast<std::size_t>(e.start + i)] = ps;
            }
        }
        for (PlenumP& e : plenumP_)
        {
            // plenumPressureFvPatchScalarField.C:212-243: -gSum(rho*phi) of a volumetric flux, -gSum(phi) of a mass one, and
            // OpenFOAM's FatalError on a volumetric flux without `rho` and on a mass flux with it
            if (compressible_ == e.st.hasRho)
            {
                throw std::runtime_error("brae: plenumPressure patch '" + e.name + "': " + (compressible_
                    ? std::string("The density must be not specified when using a mass flux.")
                    : std::string("The density must be specified when using a volumetric flux."))
                    + " (plenumPressureFvPatchScalarField.C:213-243)");
            }
            // CONTROL BRAE_CONTROL_PLENUM_RHO_ONE=1: the volumetric flux weighted by 1, not by `rho` (unit VTP)
            static const bool rhoOne = std::getenv("BRAE_CONTROL_PLENUM_RHO_ONE") != nullptr;
            const scalar rho = rhoOne ? scalar(1) : e.st.rho;
            scalar sum = 0;
            for (label i = 0; i < e.count; ++i)
            {
                const std::size_t f = static_cast<std::size_t>(e.start + i);
                sum += compressible_ ? phi[f] : rho*phi[f];
            }
            const scalar plenumPressure = e.st.advance(pfTimeIndex_, pfDeltaT_, -sum);
            for (label i = 0; i < e.count; ++i)
            {
                const std::size_t f = static_cast<std::size_t>(e.start + i);
                rv[f] = e.st.faceValue(plenumPressure, vector{ub[0][f], ub[1][f], ub[2][f]}, rv[f], phi[f]);
            }
        }
        dbP_.refValue.copyFrom(rv);
    }

    std::map<std::string, std::string> DeviceSimpleSolver::pressureFamilyStateEntries() const
    {
        std::map<std::string, std::string> out;
        for (const SyringeP& e : syringeP_)
        {
            std::ostringstream os;
            os << std::setprecision(17);
            os << "        ams             " << e.st.ams << ";\n";
            out[e.name] = os.str();
        }
        for (const PlenumP& e : plenumP_)
        {
            std::ostringstream os;
            os << std::setprecision(17);
            os << "        plenumDensity   " << e.st.plenumDensity << ";\n";
            os << "        plenumTemperature " << e.st.plenumTemperature << ";\n";
            out[e.name] = os.str();
        }
        return out;
    }

    void DeviceSimpleSolver::updateHydrostaticP()
    {
        if (uhFacesP_.empty())
        {
            return;
        }
        std::vector<scalar> rv = dbP_.refValue.host();
        for (std::size_t i = 0; i < uhFacesP_.size(); ++i)
        {
            rv[static_cast<std::size_t>(uhFacesP_[i])] = uhValueP_[i];
        }
        dbP_.refValue.copyFrom(rv);
    }

    // uniformFixedValue's updateCoeffs on a p table, operator==(refValueFunc_->value(t)) at timeOutputValue()
    // (uniformFixedValueFvPatchField.C:171-182). CONTROL BRAE_CONTROL_P_TABLE_FROZEN=1: the start value throughout
    void DeviceSimpleSolver::updatePTables()
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_P_TABLE_FROZEN") != nullptr;
        if (pTables_.empty() || frozen)
        {
            return;
        }
        std::vector<scalar> rv = dbP_.refValue.host();
        for (const PTable& e : pTables_)
        {
            if (e.start < 0 || e.start + e.count > static_cast<label>(rv.size()))
            {
                throw std::runtime_error("brae: a `table` uniformValue on p: its faces fall outside the device boundary arrays.");
            }
            const scalar v = e.fn.value(time_);
            for (label i = e.start; i < e.start + e.count; ++i)
            {
                rv[static_cast<std::size_t>(i)] = v;
            }
        }
        dbP_.refValue.copyFrom(rv);
    }

    void DeviceSimpleSolver::updateTotalPressure()
    {
        // p0(t) BEFORE p_b, as uniformTotalPressure's updateCoeffs samples it (uniformTotalPressureFvPatchScalarField.C:151)
        if (!tvP0_.empty())
        {
            std::vector<scalar> p0h = dbP_.p0.host();
            for (const auto& e : tvP0_)
            {
                const scalar v = e.f.value(time_);
                for (label i = 0; i < e.count; ++i)
                {
                    const label f = e.start + i;
                    if (f >= 0 && f < (label)p0h.size()) p0h[f] = v;
                }
            }
            dbP_.p0.copyFrom(p0h);
        }
        // fanPressure: the fan's operating point depends on the flow it is currently passing, so p0
        // has to be re-derived from THIS step's boundary flux before the total-pressure update runs.
        // OF does the same inside fanPressureFvPatchScalarField::updateCoeffs, which then defers to
        // totalPressure with the shifted p0.
        // CONTROL BRAE_CONTROL_FAN_PRESSURE_UNSHIFTED=1: p0 never shifted, totalPressure at the file's p0
        static const bool fanUnshifted = std::getenv("BRAE_CONTROL_FAN_PRESSURE_UNSHIFTED") != nullptr;
        // On a mass flux the volumetric rate is gSum(phip/rhop) (fanPressureFvPatchScalarField.C:170-174), rhop the patch's
        // `rho` -- totalPressure's rhoName_, the rho its dynamic head below reads (tpRho). CONTROL
        // BRAE_CONTROL_FAN_PRESSURE_MASS_FLUX=1: the mass flux summed as if it were the volumetric rate
        static const bool fanMassFlux = std::getenv("BRAE_CONTROL_FAN_PRESSURE_MASS_FLUX") != nullptr;
        if (!fanP0_.empty() && !fanUnshifted)
        {
            const std::vector<scalar> phih = phiBnd_.host();
            std::vector<scalar> rhoh;
            if (compressible_ && !fanMassFlux)
            {
                static const bool rhoThermoBnd = std::getenv("BRAE_CONTROL_RHO_THERMO_BOUNDARY") != nullptr;
                const bool registered = ofUpdatePoints_ && !rhoThermoBnd && rhoBndP_.size() == rhoBnd_.size();
                rhoh = totalPressureRho(registered ? &rhoBndP_ : &rhoBnd_)->host();
            }
            std::vector<scalar> p0h = dbP_.p0.host();
            for (const auto& e : fanP0_)
            {
                scalar sum = 0;
                for (label i = 0; i < e.count; ++i)
                {
                    const label f = e.start + i;
                    if (f >= 0 && f < (label)phih.size())
                    {
                        sum += rhoh.empty() ? phih[f] : phih[f]/rhoh[f];
                    }
                }
                // fanPressureFvPatchScalarField.C:184-218: nonDimensional scales the rate before the curve and the
                // rise after it, rpm and dm at the step's time (FanNonDimensional)
                scalar volFlowRate = e.dir * sum;
                scalar rpm = 0;
                scalar meanDiam = 0;
                const bool scaled = e.nonDimensional && !FanNonDimensional::unscaled();
                if (scaled)
                {
                    rpm = e.nd.rpm.value(time_);
                    meanDiam = e.nd.dm.value(time_);
                    volFlowRate = 120.0*volFlowRate/FanNonDimensional::stabilised(rpm, meanDiam);
                }
                scalar pdFan = e.dp(std::max(volFlowRate, scalar(0)));
                if (scaled)
                {
                    pdFan = FanNonDimensional::rise(pdFan, rpm, meanDiam);
                }
                const scalar v = e.p0 - e.dir * pdFan;
                for (label i = 0; i < e.count; ++i)
                {
                    const label f = e.start + i;
                    if (f >= 0 && f < (label)p0h.size()) p0h[f] = v;
                }
            }
            dbP_.p0.copyFrom(p0h);
        }
        DeviceBuffer<scalar> ubx, uby, ubz;
        deviceBCValue(dbU_.comp[0], Uk_[0], ubx);
        deviceBCValue(dbU_.comp[1], Uk_[1], uby);
        deviceBCValue(dbU_.comp[2], Uk_[2], ubz);
        // rotatingTotalPressure: Up = U_b + om ^ (Cf - axisHat*(axisHat & Cf)), om = omega(t), on its faces
        // (rotatingTotalPressureFvPatchScalarField.C:108-119). CONTROL BRAE_CONTROL_ROTATING_TOTAL_PRESSURE_NO_ROTATION=1:
        // U_b alone, totalPressure's
        static const bool noRotation = std::getenv("BRAE_CONTROL_ROTATING_TOTAL_PRESSURE_NO_ROTATION") != nullptr;
        if (!rotTotalP_.empty() && !noRotation)
        {
            std::vector<label> faces;
            std::vector<scalar> rx;
            std::vector<scalar> ry;
            std::vector<scalar> rz;
            for (const RotatingTotalP& e : rotTotalP_)
            {
                const std::vector<vector> rot = RotatingTotalPressurePatchField::rotationVelocity(
                    e.Cf,
                    static_cast<label>(e.Cf.size()),
                    e.omega.value(time_));
                for (std::size_t i = 0; i < rot.size(); ++i)
                {
                    faces.push_back(e.start + static_cast<label>(i));
                    rx.push_back(rot[i].x);
                    ry.push_back(rot[i].y);
                    rz.push_back(rot[i].z);
                }
            }
            DeviceBuffer<label> fd;
            DeviceBuffer<scalar> rxd;
            DeviceBuffer<scalar> ryd;
            DeviceBuffer<scalar> rzd;
            fd.copyFrom(faces);
            rxd.copyFrom(rx);
            ryd.copyFrom(ry);
            rzd.copyFrom(rz);
            const int n = static_cast<int>(faces.size());
            addAtFacesK<<<nBlocks(n), TPB>>>(
                n,
                fd.data(),
                rxd.data(),
                ryd.data(),
                rzd.data(),
                ubx.data(),
                uby.data(),
                ubz.data());
            cudaCheck(cudaGetLastError(), "rotatingTotalPressure");
        }
        // p in Pa: the rho-weighted dynamic head, rho the patch's `rho` entry (totalPressureFvPatchScalarField.C, rhoName_
        // "rho"), the solver's registered and relaxed rho (rhoBndP_). On the momentum assembly's points (and under
        // BRAE_CONTROL_RHO_THERMO_BOUNDARY=1) thermo's boundary rho, as before.
        static const bool rhoThermoBoundary = std::getenv("BRAE_CONTROL_RHO_THERMO_BOUNDARY") != nullptr;
        const DeviceBuffer<scalar>* tpRho = nullptr;
        if (compressible_)
        {
            tpRho = (ofUpdatePoints_ && !rhoThermoBoundary && rhoBndP_.size() == rhoBnd_.size()) ? &rhoBndP_ : &rhoBnd_;
            tpRho = totalPressureRho(tpRho);
        }
        deviceUpdateTotalPressure(dbP_, phiBnd_, ubx, uby, ubz, tpRho);
        // ...and a psi-named patch's high-speed branch in place of that low-speed value (setTotalPressurePsi). Before it the
        // factory refused psi on every driver: bc rows rhoSimpleFoam/totalPressure_psi and uniformTotalPressure_psi
        // (Arrhenius 6724051). CONTROL BRAE_CONTROL_TOTAL_PRESSURE_PSI_LOW_SPEED=1: the low-speed value kept
        static const bool psiLowSpeed = std::getenv("BRAE_CONTROL_TOTAL_PRESSURE_PSI_LOW_SPEED") != nullptr;
        if (tpPsiFaces_.size() && !psiLowSpeed)
        {
            const int n = static_cast<int>(tpPsiFaces_.size());
            totalPressurePsiSimpleK<<<nBlocks(n), TPB>>>(
                n,
                tpPsiFaces_.data(),
                tpPsiGamma_.data(),
                tc_.R,
                TBnd_.data(),
                dbP_.p0.data(),
                phiBnd_.data(),
                ubx.data(),
                uby.data(),
                ubz.data(),
                dbP_.refValue.data());
            cudaCheck(cudaGetLastError(), "totalPressure (psi)");
        }
    }
