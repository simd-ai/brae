// alphat's thermal conditions (alphatJayatilleke, alphatWallFunction and the rest)
// In place in device_simple_foam.cu, at namespace scope.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
    void DeviceSimpleSolver::setAlphatPrt(const std::vector<scalar>& prtFace)
    {
        if (!prtFace.empty()) prtBnd_.copyFrom(prtFace);
    }

    void DeviceSimpleSolver::setAlphatThermal(
        const std::vector<label>& kind,
        const std::vector<AlphatJayatillekeCase>& jay,
        const std::vector<scalar>& convL,
        const std::vector<scalar>& alphatRead)
    {
        const std::size_t n = static_cast<std::size_t>(dbHe_.n);
        if (!compressible_ || kind.size() != n || jay.size() != n || convL.size() != n || alphatRead.size() != n)
        {
            throw std::runtime_error("brae: alphat's thermal conditions are set per boundary face of the compressible solver; "
                                     "the driver handed a different number of faces.");
        }
        // alpha_w is the thermo's alphahe on the patch and Cp_w its Cp(p_w, T_w): this path forms both for the gas, as
        // deviceAlphaEffBoundary does, and not for the liquid's correlations
        if (tc_.model == ThermoModel::liquidH2O)
        {
            throw std::runtime_error("brae: compressible::alphatJayatillekeWallFunction and convectiveHeatTransfer on alphat "
                                     "with a liquid's thermo: this driver forms their alpha_w and Cp_w for a perfect gas only. "
                                     "Refused.");
        }
        alphatThermal_.copyFrom(kind);
        alphatJay_.copyFrom(jay);
        alphatConvL_.copyFrom(convL);
        alphatThermalB_.copyFrom(alphatRead);
        anyAlphatThermal_ = true;
        alphatThermalValidated_ = false;
    }

    namespace
    {

    // alphat's thermal conditions on their faces (alphatThermalFaceValue, the law rhoCentralFoam's closure runs too), from
    // alphat's patch value as it stands: both laws lag it. alpha_w = transport alpha of mu_w and CpByCpv, as
    // deviceAlphaEffBoundary forms alphaEff(patchi) (heThermo.C:880-898); he's snGrad deltaCoeffs*(he_w - he_c), a
    // fixedValue's (fvPatchField::snGrad)
    __global__ void alphatThermalLegacyK(
        int n,
        ThermoCoeffs c,
        const label* __restrict__ kind,
        const AlphatJayatillekeCase* __restrict__ jay,
        const scalar* __restrict__ convL,
        const label* __restrict__ cell,
        const scalar* __restrict__ yW,
        const scalar* __restrict__ dcU,
        const scalar* __restrict__ k,
        const scalar* __restrict__ Ux,
        const scalar* __restrict__ Uy,
        const scalar* __restrict__ Uz,
        const scalar* __restrict__ Ubx,
        const scalar* __restrict__ Uby,
        const scalar* __restrict__ Ubz,
        const scalar* __restrict__ rhoB,
        const scalar* __restrict__ muB,
        const scalar* __restrict__ nuB,
        const scalar* __restrict__ nutB,
        const scalar* __restrict__ TB,
        const scalar* __restrict__ dcHe,
        const scalar* __restrict__ heB,
        const scalar* __restrict__ he,
        int control,
        scalar* __restrict__ alphatB)
    {
        const int i = blockIdx.x*blockDim.x + threadIdx.x;
        if (i >= n || !kind[i]) return;
        const int cl = cell[i];
        alphatB[i] = alphatThermalFaceValue(
            kind[i],
            jay[i],
            convL[i],
            Ux[cl],
            Uy[cl],
            Uz[cl],
            Ubx[i],
            Uby[i],
            Ubz[i],
            dcU[i],
            yW[i],
            k[cl],
            rhoB[i],
            muB[i],
            nuB[i],
            nutB[i],
            transportAlpha(muB[i], c),
            thermoCpByCpv(c),
            thermoCpOf(scalar(0), TB[i], c),
            dcHe[i]*(heB[i] - he[cl]),
            alphatB[i],
            control);
    }

    // alphaEff(patchi) = CpByCpv*(alpha_w + alphat_w) on the thermal conditions' faces, alphat_w their own value
    __global__ void alphaEffThermalK(
        int n,
        ThermoCoeffs c,
        const label* __restrict__ kind,
        const scalar* __restrict__ muB,
        const scalar* __restrict__ alphatB,
        scalar* __restrict__ alphaEffB)
    {
        const int i = blockIdx.x*blockDim.x + threadIdx.x;
        if (i >= n || !kind[i]) return;
        alphaEffB[i] = thermoCpByCpv(c)*(transportAlpha(muB[i], c) + alphatB[i]);
    }

    } // namespace

    // EddyDiffusivity::correctNut's alphat_.correctBoundaryConditions() (EddyDiffusivity.C:37-40) on the thermal conditions:
    // compressible::alphatJayatillekeWallFunction (alphatJayatillekeWallFunctionFvPatchScalarField.C:220-324) and
    // convectiveHeatTransfer (convectiveHeatTransferFvPatchScalarField.C:106-158), on the fields as they stand: rho_w the
    // turbulence model's rho (turbulenceRhoBnd), mu_w and nu_w the last thermo correct's, nut_w the patch nut correctNut
    // has just made (nutBndAll_), k, U and he as the step left them. CONTROLS, deliberately wrong:
    // BRAE_CONTROL_ALPHAT_JAYATILLEKE_AS_WALL_FUNCTION=1 runs alphatWallFunction's rho_w*nut_w/Prt on the Jayatilleke faces;
    // BRAE_CONTROL_CONVECTIVE_HTC_FROZEN=1 holds the convectiveHeatTransfer faces at the file's value
    void DeviceSimpleSolver::updateAlphatThermal()
    {
        if (!anyAlphatThermal_) return;
        const int n = dbHe_.n;
        const DeviceBuffer<scalar>& rhoB = turbulenceRhoBnd();
        const std::size_t nb = static_cast<std::size_t>(n);
        if (rhoB.size() != nb || muBnd_.size() != nb || nuWallBnd_.size() != nb || nutBndAll_.size() != nb
            || TBnd_.size() != nb || bndY_.size() != nb || dbU_.comp[0].n != n || !dk_.size())
        {
            throw std::runtime_error("brae: alphat's thermal conditions read rho, mu, nu, nut, T and y on every boundary face "
                                     "and k in the cells; this solver holds them on a different set of faces.");
        }
        static const bool jayCtl = std::getenv("BRAE_CONTROL_ALPHAT_JAYATILLEKE_AS_WALL_FUNCTION") != nullptr;
        static const bool convCtl = std::getenv("BRAE_CONTROL_CONVECTIVE_HTC_FROZEN") != nullptr;
        static bool said = false;
        if ((jayCtl || convCtl) && !said)
        {
            std::printf("  *** CONTROL MODE: alphat's %s. This run is deliberately wrong. ***\n",
                        jayCtl ? "Jayatilleke wall function runs as alphatWallFunction"
                               : "convectiveHeatTransfer holds its file value");
            said = true;
        }
        DeviceBuffer<scalar> uB[3];
        for (int k = 0; k < 3; ++k)
        {
            deviceBCValue(dbU_.comp[k], Uk_[k], uB[k]);
        }
        DeviceBuffer<scalar> heB;
        deviceBCValue(dbHe_, th_.he, heB);
        alphatThermalLegacyK<<<nBlocks(n), TPB>>>(
            n,
            tc_,
            alphatThermal_.data(),
            alphatJay_.data(),
            alphatConvL_.data(),
            dbHe_.faceCell.data(),
            bndY_.data(),
            dbU_.comp[0].deltaCoeffs.data(),
            dk_.data(),
            Uk_[0].data(),
            Uk_[1].data(),
            Uk_[2].data(),
            uB[0].data(),
            uB[1].data(),
            uB[2].data(),
            rhoB.data(),
            muBnd_.data(),
            nuWallBnd_.data(),
            nutBndAll_.data(),
            TBnd_.data(),
            dbHe_.deltaCoeffs.data(),
            heB.data(),
            th_.he.data(),
            jayCtl ? alphatThermalControlJayatillekeAsWallFunction
                   : (convCtl ? alphatThermalControlConvectiveFrozen : alphatThermalControlNone),
            alphatThermalB_.data());
        cudaCheck(cudaGetLastError(), "alphat thermal conditions");
    }

    void DeviceSimpleSolver::alphaEffThermalPatches(DeviceBuffer<scalar>& alphaEffBnd) const
    {
        if (!anyAlphatThermal_) return;
        const int n = dbHe_.n;
        if (alphaEffBnd.size() != static_cast<std::size_t>(n) || muBnd_.size() != static_cast<std::size_t>(n))
        {
            throw std::runtime_error("brae: alphaEff on alphat's thermal conditions is formed on every boundary face; the "
                                     "energy equation's patch diffusivity has a different size.");
        }
        alphaEffThermalK<<<nBlocks(n), TPB>>>(
            n,
            tc_,
            alphatThermal_.data(),
            muBnd_.data(),
            alphatThermalB_.data(),
            alphaEffBnd.data());
        cudaCheck(cudaGetLastError(), "alphaEff on alphat's thermal conditions");
    }
