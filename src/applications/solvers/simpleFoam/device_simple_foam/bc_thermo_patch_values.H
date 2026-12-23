// the energy and density patch values the thermo and the flow-rate patches read; validate()'s nut
// In place in device_simple_foam.cu, at namespace scope.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
    namespace
    {
    // dst[i] = src[i] wherever mask[i]
    __global__ void takeMaskedK(
        int n,
        const label* __restrict__ mask,
        const scalar* __restrict__ src,
        scalar* __restrict__ dst)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n)
        {
            return;
        }
        if (mask[i])
        {
            dst[i] = src[i];
        }
    }

    // An inletOutlet T's patch value as Tw.evaluate() makes it (inletOutletFvPatchField::updateCoeffs, mixedFvPatchField::evaluate):
    // the inletValue where the flux is inflow, the cell's T where it is outflow. inletValue is null when the caller has none, and
    // those faces keep what they hold
    __global__ void inletOutletTK(
        int n,
        const label* __restrict__ ioMask,
        const label* __restrict__ bcType,
        const label* __restrict__ faceCell,
        const scalar* __restrict__ Tcell,
        const scalar* __restrict__ inletValue,
        scalar* __restrict__ TBnd)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n)
        {
            return;
        }
        if (!ioMask[i])
        {
            return;
        }
        if (bcType[i] == 1)
        {
            if (inletValue)
            {
                TBnd[i] = inletValue[i];
            }
            return;
        }
        TBnd[i] = Tcell[faceCell[i]];
    }

    // psi_b/rho_b for a perfect gas: psi = 1/(R T) (perfectGas.H), over the boundary rho that weighted phiHbyA
    __global__ void psiOverRhoBoundaryK(
        int n,
        scalar R,
        const scalar* __restrict__ TBnd,
        const scalar* __restrict__ rhoBnd,
        scalar* __restrict__ out)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n)
        {
            return;
        }
        out[i] = scalar(1) / (R * TBnd[i] * rhoBnd[i]);
    }
    } // namespace

    void DeviceSimpleSolver::heldPressureFaces(DeviceBuffer<scalar>& pb) const
    {
        const DeviceBuffer<label>& mask = pHeldStart_ ? pHeldStartMask_ : pHeldMask_;
        if (!pHeldValid_ || pHeld_.size() != pb.size() || mask.size() != pb.size())
        {
            return;
        }
        takeMaskedK<<<nBlocks(dbP_.n), TPB>>>(dbP_.n, mask.data(), pHeld_.data(), pb.data());
        cudaCheck(cudaGetLastError(), "p held faces");
    }

    // A mixed T patch fixes its value (mixedFvPatchField.H:197), so thermo's calculate() keeps T_b there and makes he, psi,
    // rho, mu and alpha from it (hePsiThermo.C:73-85; heRhoThermo.C the same): an inletOutlet T keeps what the EEqn's assembly
    // evaluated (mixedEnergyFvPatchScalarField::updateCoeffs -> Tw.evaluate(): the inletValue on inflow, the PRE-solve cell on
    // outflow) until the next EEqn. brae made T_b from the solved energy, one iteration ahead on every outflow face, and the
    // outlet's rho, psi and written T with it.
    void DeviceSimpleSolver::holdInletOutletT(DeviceBuffer<scalar>& TBnd) const
    {
        if (TBnd.size() == 0 || TioHeld_.size() != TBnd.size() || dbHe_.ioMask.size() != TBnd.size())
        {
            return;
        }
        const int n = static_cast<int>(TBnd.size());
        takeMaskedK<<<nBlocks(n), TPB>>>(
            n,
            dbHe_.ioMask.data(),
            TioHeld_.data(),
            TBnd.data());
        cudaCheck(cudaGetLastError(), "holdInletOutletT");
        // ...and a plain mixed T the same way: its Tw.evaluate() inside the same updateCoeffs blends refValue with the
        // PRE-solve cell (vf Tref + (1 - vf)(T_c + refGrad/deltaCoeffs)), and thermo keeps that until the next EEqn. TioHeld_
        // holds it there: deviceThermoTBoundary before the solve, which inletOutletTK leaves alone off the ioMask. MEASURED
        // on the bc_rows rho fixture's mixed row (valueFraction 0.3, refValue 350, the walls' T 300 at the start), every
        // iteration written: iteration 1 T internal within 9.4e-13 of OpenFOAM, T on the patch 2.6e-04 off (OpenFOAM's 315
        // = 0.3 x 350 + 0.7 x 300, brae's from the solved cells), rho there the same, nut on it 2.3e-05 (Arrhenius 6704680).
        // CONTROL BRAE_CONTROL_RHO_T_MIXED_POST_SOLVE=1: the mixed faces' T_b from the solved energy, as before.
        static const bool mixedPostSolve = std::getenv("BRAE_CONTROL_RHO_T_MIXED_POST_SOLVE") != nullptr;
        if (!mixedPostSolve && dbHe_.mixedMask.size() == TBnd.size())
        {
            // mixedHoldMask_: the mixed faces less externalWallHeatFluxTemperature's (setThermalPatches)
            const DeviceBuffer<label>& hold = mixedHoldMask_.size() == TBnd.size() ? mixedHoldMask_ : dbHe_.mixedMask;
            takeMaskedK<<<nBlocks(n), TPB>>>(
                n,
                hold.data(),
                TioHeld_.data(),
                TBnd.data());
            cudaCheck(cudaGetLastError(), "holdMixedT");
        }
    }

    // A flowRateInletVelocity or flowRateOutletVelocity naming `rho thermo:rho` (flowRateDensity) divides by that registered
    // field's patch values (flowRateInletVelocityFvPatchVectorField.C:215-221, flowRateOutletVelocity...C:199-205).
    // heRhoThermo's rho_ is thermo:rho (rhoThermo.C:50), set at the thermo's construction and at each thermo.correct()
    // (heRhoThermo.C calculate) only, so at the momentum assembly it is the last EEqn's and at pEqn.H's
    // U.correctBoundaryConditions() this iteration's EEqn's, where the registered rho is still the last tail's (pEqn.H:105
    // comes after). brae keeps both: rhoBndEEqn_ from each EEqn, and before the first the step top's rhoBnd_, the thermo
    // of the start's p and T (also what a construction's evaluate reads). MEASURED (local OpenFOAM v2412,
    // tests/bc_rows/rows_vfuv.py): `rho thermo:rho` against `rho rho`, U inlet 3.9e-03 with rho relaxed 0.5 and the outlet
    // 8.6e-04 with rho relaxed 0.1. psiThermo registers no thermo:rho (OpenFOAM takes the constant there): refused.
    const DeviceBuffer<scalar>& DeviceSimpleSolver::thermoRhoBoundary(const std::string& patch) const
    {
        const std::size_t n = static_cast<std::size_t>(dbP_.n);
        if (!compressible_ || !tc_.rhoThermoType)
        {
            throw std::runtime_error("brae: the flow-rate velocity patch '" + patch + "' names `rho thermo:rho`, which only "
                                     "a heRhoThermo registers (rhoThermo.C:50), and this run has none (OpenFOAM then takes "
                                     "the constant rhoInlet|rhoOutlet). Refused.");
        }
        if (rhoBndEEqn_.size() == n)
        {
            return rhoBndEEqn_;
        }
        if (rhoBnd_.size() != n)
        {
            throw std::runtime_error("brae: the flow-rate velocity patch '" + patch + "' (rho thermo:rho) reached its update "
                                     "before thermo's boundary rho was formed");
        }
        return rhoBnd_;
    }

    // CompressibleTurbulenceModel reads the solver's rho through rho_: nu(patchi) = mu_b/rho_b (CompressibleTurbulenceModel.H),
    // mut = rho*nut, and phi()/interpolate(rho_) for divU -- the registered field pEqn.H relaxed, not thermo's.
    // CONTROL BRAE_CONTROL_RHO_TURB_THERMO_STATE=1: thermo's boundary rho, as before.
    const DeviceBuffer<scalar>& DeviceSimpleSolver::turbulenceRhoBnd() const
    {
        static const bool thermoState = std::getenv("BRAE_CONTROL_RHO_TURB_THERMO_STATE") != nullptr;
        if (ofUpdatePoints_ && compressible_ && !thermoState && rhoBndP_.size() == rhoBnd_.size())
        {
            return rhoBndP_;
        }
        return rhoBnd_;
    }

    // See the header. enterOpenFoamUpdatePoints is what pimpleStep calls before its first assembly, and the only readers of what
    // it sets (solveMomentumPredictor, correctTurbulence) run after that call either way. Without it, the evaluation took an
    // inletOutlet face's construction coefficients (fixedValue(inletValue)) where validate() reads the stored value: restarts
    // and starts from a developed field moved, pimple_tjunction_sst_vs_openfoam's restart by 5.6e-03 and
    // pimple_des_step_vs_openfoam by 1.1e-03 (Arrhenius 6230035). CONTROL BRAE_CONTROL_NUT_VALIDATE_CONSTRUCTION_COEFFS=1: the
    // evaluation without it, as at 80b5e86b.
    void DeviceSimpleSolver::validateNutBoundary()
    {
        static const bool constructionCoeffs = std::getenv("BRAE_CONTROL_NUT_VALIDATE_CONSTRUCTION_COEFFS") != nullptr;
        if (!constructionCoeffs)
        {
            enterOpenFoamUpdatePoints();
        }
        refreshNutBoundary();
    }
