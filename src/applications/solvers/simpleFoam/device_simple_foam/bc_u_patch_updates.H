// U's generic updates: fixedMean, copiedFixedValue (k), fixedShearStress, fluxCorrectedVelocity
// In place in device_simple_foam.cu, at namespace scope.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
    void DeviceSimpleSolver::fluxCorrectedSnGradValuesU(DeviceBuffer<scalar>* ub)
    {
        for (int k = 0; k < 3; ++k)
        {
            deviceBCValue(dbU_.comp[k], Uk_[k], ub[k]);
            DeviceBuffer<scalar> c;
            deviceGatherPatchInternal(dbU_.comp[k], Uk_[k], c);
            const int n = static_cast<int>(ub[k].size());
            takeMaskedK<<<nBlocks(n), TPB>>>(
                n,
                fcMaskU_.data(),
                c.data(),
                ub[k].data());
            cudaCheck(cudaGetLastError(), "fluxCorrectedVelocity snGrad values");
        }
    }

    // fixedMean's and fixedMeanOutletInlet's updateCoeffs on U (fixedMeanFvPatchField.C:98-127,
    // fixedMeanOutletInletFvPatchField.C:107-136): the cells' values held to the patch's area-weighted mean, into refValue,
    // which is the value on a fixedMean face and on an outletInlet face the switch fixes. The patch-wide sums are made on
    // the host over the small boundary gather. CONTROL BRAE_CONTROL_FIXED_MEAN_U_FROZEN=1: the file's value for the run.
    void DeviceSimpleSolver::updateFixedMeanU()
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_FIXED_MEAN_U_FROZEN") != nullptr;
        if (fixedMeanU_.empty() || frozen)
        {
            return;
        }
        std::vector<scalar> c[3];
        std::vector<scalar> rv[3];
        for (int k = 0; k < 3; ++k)
        {
            DeviceBuffer<scalar> pin;
            deviceGatherPatchInternal(dbU_.comp[k], Uk_[k], pin);
            c[k] = pin.host();
            rv[k] = dbU_.comp[k].refValue.host();
        }
        const std::vector<scalar> aSf = dbU_.comp[0].magSf.host();
        for (const FixedMeanU& e : fixedMeanU_)
        {
            if (e.start < 0 || e.start + e.count > static_cast<label>(aSf.size()))
            {
                throw std::runtime_error("brae: a fixedMean U patch lies outside U's boundary faces");
            }
            std::vector<vector> pif(static_cast<std::size_t>(e.count));
            std::vector<vector> out(static_cast<std::size_t>(e.count));
            for (label j = 0; j < e.count; ++j)
            {
                const std::size_t q = static_cast<std::size_t>(e.start + j);
                pif[static_cast<std::size_t>(j)] = vector{c[0][q], c[1][q], c[2][q]};
            }
            fixedMeanValues(e.meanValue, aSf.data() + e.start, pif.data(), e.count, out.data());
            for (label j = 0; j < e.count; ++j)
            {
                const std::size_t q = static_cast<std::size_t>(e.start + j);
                rv[0][q] = out[static_cast<std::size_t>(j)].x;
                rv[1][q] = out[static_cast<std::size_t>(j)].y;
                rv[2][q] = out[static_cast<std::size_t>(j)].z;
            }
        }
        for (int k = 0; k < 3; ++k)
        {
            dbU_.comp[k].refValue.copyFrom(rv[k]);
        }
        // fixedMean ends in fixedValue's operator== (.C:124-126): the stored value the assembly's fvc::grad(U) reads moves
        // with it, as updateScaledProfileU's does. outletInlet's update moves refValue and the switch only.
        if (freestreamStored() && hasFixedMeanFixedU_)
        {
            deviceStoreRefValues(dbU_, fmFixedFaceU_, UbStored_);
        }
    }

    // copiedFixedValue's updateCoeffs on k, operator==(lookupPatchField(sourceFieldName))
    // (copiedFixedValueFvPatchScalarField.C:95-108), in kEqn's constructor: nut's patch values as the last correctNut left
    // them, or validate()'s on the first correction. CONTROL BRAE_CONTROL_COPIED_FIXED_VALUE_FROZEN=1: the file's value.
    void DeviceSimpleSolver::updateCopiedK()
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_COPIED_FIXED_VALUE_FROZEN") != nullptr;
        if (!hasCopiedK_ || frozen)
        {
            return;
        }
        const int n = dbK_.n;
        if (nutBndAll_.size() != static_cast<std::size_t>(n) || copiedFaceK_.size() != static_cast<std::size_t>(n))
        {
            throw std::runtime_error("brae: a copiedFixedValue k patch reached its copy before nut's patch values were "
                                     "made on k's boundary faces");
        }
        takeMaskedK<<<nBlocks(n), TPB>>>(
            n,
            copiedFaceK_.data(),
            nutBndAll_.data(),
            dbK_.refValue.data());
        cudaCheck(cudaGetLastError(), "copiedFixedValue k");
    }

    // nuEff(patchi) of the momentum transport model, on every face of U's boundary: nut(patchi) + nu(patchi)
    // (RASModel.H:250, LESModel.H, laminarModel.C:228 with nut 0), nu(patchi) = transport_.mu(patchi)/rho_.boundaryField()
    // under a compressible model (CompressibleTurbulenceModel.H:127-131), rho_ the solver's registered rho. nut's patch values
    // are the last correctNut's (nutBndAll_), mu's the last thermo correct's (muBnd_).
    std::vector<scalar> DeviceSimpleSolver::patchNuEffNow()
    {
        const std::size_t nb = static_cast<std::size_t>(dbU_.comp[0].n);
        std::vector<scalar> nut(nb, scalar(0));
        if (nutBndAll_.size() == nb)
        {
            nut = nutBndAll_.host();
        }
        else if (ctl_.turbulent)
        {
            throw std::runtime_error("brae: nuEff on U's patches was asked for before nut's patch values were made");
        }
        std::vector<scalar> nuEff(nb);
        if (compressible_)
        {
            const DeviceBuffer<scalar>& rhoB = turbulenceRhoBnd();
            if (muBnd_.size() != nb || rhoB.size() != nb)
            {
                throw std::runtime_error("brae: nuEff on U's patches was asked for before mu's and rho's patch values were made");
            }
            const std::vector<scalar> mu = muBnd_.host();
            const std::vector<scalar> rho = rhoB.host();
            for (std::size_t i = 0; i < nb; ++i)
            {
                nuEff[i] = nut[i] + mu[i]/rho[i];
            }
        }
        else
        {
            if (nuBndConst_.size() != nb)
            {
                throw std::runtime_error("brae: nuEff on U's patches was asked for before nu's patch values were made");
            }
            const std::vector<scalar> nu = nuBndConst_.host();
            for (std::size_t i = 0; i < nb; ++i)
            {
                nuEff[i] = nut[i] + nu[i];
            }
        }
        return nuEff;
    }

    // fixedShearStress's updateCoeffs on U (fixedShearStressFvPatchVectorField.C:99-126): nuEff on the patch, the cells as
    // they stand, ry the patch's deltaCoeffs, and
    //     U_b = tauHat*(tauHat & (tau0*(1/(ry*nuEff)) + U_c)),   tauHat = tau0/(mag(tau0) + ROOTVSMALL)
    // set with operator== (fixedValue): refValue, and the stored value the assembly's fvc::grad(U) reads. Called where U's
    // updateCoeffs runs: in the momentum fvMatrix's constructor, and in every U.correctBoundaryConditions() after an
    // evaluate (each corrector's). CONTROL BRAE_CONTROL_FIXED_SHEAR_STRESS_FROZEN=1: the patch held at its first value.
    void DeviceSimpleSolver::updateFixedShearStressU()
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_FIXED_SHEAR_STRESS_FROZEN") != nullptr;
        if (fixedShearU_.empty() || frozen)
        {
            return;
        }
        std::vector<scalar> c[3];
        std::vector<scalar> rv[3];
        for (int k = 0; k < 3; ++k)
        {
            DeviceBuffer<scalar> pin;
            deviceGatherPatchInternal(dbU_.comp[k], Uk_[k], pin);
            c[k] = pin.host();
            rv[k] = dbU_.comp[k].refValue.host();
        }
        const std::vector<scalar> nuEff = patchNuEffNow();
        const scalar rootVSmall = 1.0e-150;   // ROOTVSMALL, double precision
        for (const FixedShearStressU& e : fixedShearU_)
        {
            if (e.start < 0 || e.start + e.count > static_cast<label>(nuEff.size()))
            {
                throw std::runtime_error("brae: a fixedShearStress U patch lies outside U's boundary faces");
            }
            const vector tau0 = e.tau0;
            const scalar magTau0 = std::sqrt(tau0.x*tau0.x + tau0.y*tau0.y + tau0.z*tau0.z);
            const scalar d = magTau0 + rootVSmall;
            const vector tauHat{tau0.x/d, tau0.y/d, tau0.z/d};
            for (label j = 0; j < e.count; ++j)
            {
                const std::size_t q = static_cast<std::size_t>(e.start + j);
                const scalar s = 1.0/(fssDeltaCoeffs_[q]*nuEff[q]);
                const vector t{tau0.x*s + c[0][q], tau0.y*s + c[1][q], tau0.z*s + c[2][q]};
                const scalar th = tauHat.x*t.x + tauHat.y*t.y + tauHat.z*t.z;
                rv[0][q] = tauHat.x*th;
                rv[1][q] = tauHat.y*th;
                rv[2][q] = tauHat.z*th;
            }
        }
        for (int k = 0; k < 3; ++k)
        {
            dbU_.comp[k].refValue.copyFrom(rv[k]);
        }
        if (freestreamStored())
        {
            deviceStoreRefValues(dbU_, fssFaceU_, UbStored_);
        }
    }

    namespace
    {
    // fluxCorrectedVelocity's evaluate on the faces of mask (fluxCorrectedVelocityFvPatchVectorField.C:90-121):
    // zeroGradient's value, the cells', then U_b - n*(n & U_b) + n*phi/magSf, n*phi/(rho_b*magSf) under a mass flux
    // (rhoB non-null). Written to the faces' stored values, which deviceBCValue returns while ioFresh is set.
    __global__ void fluxCorrectedUK(
        int n,
        const label* __restrict__ mask,
        const scalar* __restrict__ nx,
        const scalar* __restrict__ ny,
        const scalar* __restrict__ nz,
        const scalar* __restrict__ magSf,
        const scalar* __restrict__ phiB,
        const scalar* __restrict__ rhoB,
        const scalar* __restrict__ cx,
        const scalar* __restrict__ cy,
        const scalar* __restrict__ cz,
        bool zeroGradientOnly,
        scalar* __restrict__ sx,
        scalar* __restrict__ sy,
        scalar* __restrict__ sz)
    {
        const int i = blockIdx.x*blockDim.x + threadIdx.x;
        if (i >= n || !mask[i])
        {
            return;
        }
        if (zeroGradientOnly)
        {
            sx[i] = cx[i];
            sy[i] = cy[i];
            sz[i] = cz[i];
            return;
        }
        const scalar n0 = nx[i];
        const scalar n1 = ny[i];
        const scalar n2 = nz[i];
        const scalar un = __dadd_rn(__dadd_rn(__dmul_rn(n0, cx[i]), __dmul_rn(n1, cy[i])), __dmul_rn(n2, cz[i]));
        const scalar den = rhoB ? __dmul_rn(rhoB[i], magSf[i]) : magSf[i];
        const scalar p = phiB[i];
        sx[i] = __dadd_rn(__dsub_rn(cx[i], __dmul_rn(n0, un)), __dmul_rn(n0, p)/den);
        sy[i] = __dadd_rn(__dsub_rn(cy[i], __dmul_rn(n1, un)), __dmul_rn(n1, p)/den);
        sz[i] = __dadd_rn(__dsub_rn(cz[i], __dmul_rn(n2, un)), __dmul_rn(n2, p)/den);
    }
    }

    // fluxCorrectedVelocity's evaluate on U, from the cells and the boundary flux as they stand: called where OpenFOAM
    // evaluates U's boundary (after the momentum solve, after every corrector's velocity correction). rho_b the registered
    // rho (lookupPatchField(rhoName_), .C:113-115: rhoBndP_) under a mass flux. CONTROL
    // BRAE_CONTROL_FLUX_CORRECTED_U_ZERO_GRADIENT=1: zeroGradient's value alone, the normal component left the cells'.
    void DeviceSimpleSolver::updateFluxCorrectedU()
    {
        if (!hasFluxCorrectedU_)
        {
            return;
        }
        static const bool zeroGradientOnly = std::getenv("BRAE_CONTROL_FLUX_CORRECTED_U_ZERO_GRADIENT") != nullptr;
        const int n = dbU_.comp[0].n;
        const std::size_t un = static_cast<std::size_t>(n);
        if (phiBnd_.size() != un || dbU_.nx.size() != un)
        {
            throw std::runtime_error("brae: a fluxCorrectedVelocity U patch reached its evaluate before the boundary flux "
                                     "was made");
        }
        const scalar* rhoB = nullptr;
        if (compressible_)
        {
            if (rhoBndP_.size() != un)
            {
                throw std::runtime_error("brae: a fluxCorrectedVelocity U patch under a mass flux reached its evaluate "
                                         "before the registered rho's patch values were set");
            }
            rhoB = rhoBndP_.data();
        }
        DeviceBuffer<scalar> pin[3];
        for (int k = 0; k < 3; ++k)
        {
            deviceGatherPatchInternal(dbU_.comp[k], Uk_[k], pin[k]);
        }
        fluxCorrectedUK<<<nBlocks(n), TPB>>>(
            n,
            fcMaskU_.data(),
            dbU_.nx.data(),
            dbU_.ny.data(),
            dbU_.nz.data(),
            dbU_.comp[0].magSf.data(),
            phiBnd_.data(),
            rhoB,
            pin[0].data(),
            pin[1].data(),
            pin[2].data(),
            zeroGradientOnly,
            dbU_.comp[0].ioStored.data(),
            dbU_.comp[1].ioStored.data(),
            dbU_.comp[2].ioStored.data());
        cudaCheck(cudaGetLastError(), "fluxCorrectedVelocity U");
    }
