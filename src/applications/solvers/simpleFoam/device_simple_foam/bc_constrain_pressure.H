// constrainPressure: fixedFluxPressure's gradient
// In place in device_simple_foam.cu, at namespace scope.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
    // constrainPressure (constrainPressure.C:37-78): each fixedFluxPressure face's gradient becomes
    //     (phiHbyA_b - rho_b (Sf_b & U_b)) / (magSf_b * den_b)
    // rAtU_b the owner cell's (rAtU is calculated, from 1/A's extrapolatedCalculated). Incompressible (simpleFoam's and
    // pimpleFoam's pEqn.H, the geometricOneField overload): rho_b = 1, den_b = rAtU_b. rhoSimpleFoam (pEqn.H:12
    // constrainPressure(p, rho, U, phiHbyA, rhorAUf, MRF), pcEqn.H:16 with rhorAtU): rho_b the registered rho's patch value
    // that weighted phiHbyA (rhoBndP_), den_b = rho_b rAtU_b, since fvc::interpolate(rho*rAU) on a patch face and rhorAtU's
    // patch value are both the product's patch value. The driver refused the patch before: run without this it would keep
    // its construction-time gradient, zeroGradient under the boundary's name. Where U fixes the value the two fluxes are the
    // same number (constrainHbyA puts U_b in HbyA_b, ddtCorr is zero there), so the gradient is zero and only another U
    // condition moves it. U's patch values are the stored ones, as U.boundaryField() holds them. CONTROL
    // BRAE_CONTROL_FIXED_FLUX_PRESSURE_FROZEN=1: the file's gradient, never updated.
    void DeviceSimpleSolver::constrainPressureGradients(
        const DeviceMesh& dm,
        const DeviceBuffer<scalar>& phiHb,
        const DeviceBuffer<scalar>& rAtU)
    {
        if (dbP_.nSnGradFaces == 0)
        {
            return;
        }
        static const bool fixedFluxFrozen = std::getenv("BRAE_CONTROL_FIXED_FLUX_PRESSURE_FROZEN") != nullptr;
        // MRF.relative belongs inside constrainPressure (constrainPressure.C:70) and is not in the kernel: on a
        // rotating zone the relative flux at a wall does not cancel
        if (mrf_.active)
        {
            throw std::runtime_error(
                "brae: fixedFluxPressure together with MRF needs MRF.relative inside constrainPressure "
                "(constrainPressure.C:70), which is not ported. Refusing rather than setting the gradient from the "
                "absolute flux.");
        }
        if (compressible_ && rhoBndP_.size() != static_cast<std::size_t>(dbP_.n))
        {
            throw std::logic_error("brae: the compressible constrainPressure has no registered boundary rho (rhoBndP_)");
        }
        if (fixedFluxFrozen)
        {
            return;
        }
        DeviceBuffer<scalar> ub[3];
        for (int k = 0; k < 3; ++k)
        {
            deviceBCValue(dbU_.comp[k], Uk_[k], ub[k]);
        }
        if (freestreamStored())
        {
            const DeviceBuffer<scalar>* stored[3] = {&UbStored_[0], &UbStored_[1], &UbStored_[2]};
            deviceStoredFreestreamValues(dbU_, stored, ub);
        }
        if (ioStoredU())
        {
            const DeviceBuffer<scalar>* io[3] = {&UbIo_[0], &UbIo_[1], &UbIo_[2]};
            deviceStoredInletOutletValues(dbU_, io, ub);
        }
        DeviceBuffer<scalar> sfUBnd;
        DeviceBuffer<scalar> rAtUBnd;
        deviceBoundaryFlux(dm, ub[0], ub[1], ub[2], sfUBnd);
        deviceOwnerGather(dm, rAtU, rAtUBnd);
        if (compressible_)
        {
            DeviceBuffer<scalar> den;
            deviceHadamard(den, rhoBndP_, rAtUBnd);
            deviceConstrainPressure(dbP_, phiHb, sfUBnd, rhoBndP_.data(), den);
        }
        else
        {
            deviceConstrainPressure(dbP_, phiHb, sfUBnd, nullptr, rAtUBnd);
        }
    }
