// EEqn's fvMatrix constructor: alphaEff on the patches, the thermal conditions, inletOutlet T
// In place in device_simple_foam.cu, inside DeviceSimpleSolver::rhoSimpleStep.
// It declares alphaEffBnd, which the function reads after it.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
        // alphaEff on the PATCHES, so the alphatWallFunction actually reaches the wall heat flux.
        // ALWAYS when compressible, not just when turbulent. OF's laplacian uses the PATCH diffusivity,
        // alpha_b = alphah(p_b, T_b) evaluated at the BOUNDARY temperature. With transport const that
        // equals the adjacent cell value and the distinction is invisible; under sutherland a 700 K wall
        // against a 370 K first cell makes mu_b ~1.6x the cell mu, and using the cell value understates
        // the wall heat flux by that much while converging perfectly.
        // alphat's patch values are the last correctNut's (EddyDiffusivity.C:96-101, alphatWallFunctionFvPatchScalarField.C:
        // 104-125): rho_b*nut_b/Prt with rho_b the turbulence model's rho, the solver's registered and relaxed rho
        // (rhoBndP_, as pEqn.H's rho.relax() left it), not thermo's. They differ by the relaxation wherever rho is relaxed.
        // CONTROL BRAE_CONTROL_RHO_THERMO_BOUNDARY=1: thermo's boundary rho (rhoBnd_), as before.
        static const bool rhoThermoBoundary = std::getenv("BRAE_CONTROL_RHO_THERMO_BOUNDARY") != nullptr;
        const DeviceBuffer<scalar>& alphatRho =
            (ofUpdatePoints_ && !rhoThermoBoundary && rhoBndP_.size() == rhoBnd_.size()) ? rhoBndP_ : rhoBnd_;
        DeviceBuffer<scalar> alphaEffBnd;
        if (compressible_)
            deviceAlphaEffBoundary(muBnd_, alphatRho,
                                   ctl_.turbulent ? &nutBndAll_ : nullptr,
                                   prtBnd_.size() ? &prtBnd_ : nullptr,
                                   TBnd_, tc_, alphaEffBnd);
        // ...and on alphat's thermal conditions, alphaEff(patchi) with alphat's own patch value there, which the last
        // correctNut's update left (updateAlphatThermal): validate()'s at the first iteration
        if (compressible_ && anyAlphatThermal_)
        {
            if (!alphatThermalValidated_)
            {
                throw std::runtime_error("brae: alphat's thermal conditions are updated at validate()'s correctNut, the first "
                                         "momentum assembly with the patch nut held (OpenFOAM's update points); this run "
                                         "reached the energy equation without it. Refused.");
            }
            alphaEffThermalPatches(alphaEffBnd);
        }
        // the thermal conditions' updateCoeffs in the EEqn's construction (updateThermalPatches), before the assembly and the
        // evaluate of T's patches below read their coefficients
        if (compressible_)
        {
            updateThermalPatches(alphaEffBnd, alphatRho);
        }
        // the energy's laplacian under `limited corrected <psi>`: deviceSolveEnergy carries no cap, so it is refused rather than
        // run the whole correction; rhoSimpleFoam's mirror (BRAE_RHOSIMPLEFOAM_MIRROR=cuda) carries it on he
        if (ctl_.nonOrth && lapLimit(ctl_, "energy") < scalar(1))
            throw std::runtime_error("brae: the energy equation under laplacianSchemes `limited corrected "
                                     + std::to_string(ctl_.nonOrthLimit) + "`: this driver's energy laplacian takes the whole "
                                       "non-orthogonal correction; refused (BRAE_RHOSIMPLEFOAM_MIRROR=cuda carries the cap)");
        // useImplicit beside a coupled interface on the energy: OpenFOAM's assembled solve re-creates each coupled patch's
        // interface as a plain cyclicFvPatchField or cyclicAMIFvPatchField on the assembly's patch (fvMatrix.C:477-552), a
        // jump cyclic's jump not carried over, which this driver does not port and no gate holds
        if (heImplicitOut_.size() && (eCyc || eAmi))
        {
            throw std::runtime_error("brae: a T patch sets useImplicit on a mesh with a cyclic or cyclicAMI pair in the "
                                     "energy equation: OpenFOAM's assembled solve re-creates the pair's interface on the "
                                     "assembly (fvMatrix.C:477-552), which this driver does not port; refused.");
        }
        // T on its inletOutlet faces as this EEqn's assembly evaluates it, before the solve moves he (holdInletOutletT): the
        // inletValue on inflow, the cell's T on outflow, T's own values (inletOutletTK). deviceThermoTBoundary runs first for
        // the liquid's he refValue, which it re-derives on those faces at the current p_b (mixedEnergyFvPatchScalarField's
        // updateCoeffs); its T is overwritten there. The liquid kernel returned the inletValue on every inletOutlet face whatever
        // the flux (the face's fixed mask is its type at set-up), and the gas kernel inverted he_b, the cell's he, where
        // OpenFOAM copies the cell's T. MEASURED on squareBendLiq as shipped (its coded massFlowRate a constant 5), five
        // iterations, every solve pinned: the outlet's T 7.2e-02 from OpenFOAM at iteration 2 and 1.0e-01 at 5, the rest
        // within 8.1e-03 (Arrhenius 6293432).
        if (tIoHold && compressible_ && dbHe_.n)
        {
            // a held T patch (holdEnergyStart) is evaluated here too: Tw.evaluate() in this assembly's updateCoeffs
            // (mixedEnergyFvPatchScalarField.C:118) gives T the blend of the pre-solve cells, while he keeps the held value
            // until the solve. MEASURED on the bc_rows rhoSimpleFoam/uniformMixed three-entry arm with the hold in force here:
            // T held at the file's 350 through iteration 1's thermo.correct() where OpenFOAM's is 0.3 x 350 + 0.7 x 300, k on
            // the patch 2.271e-04 from OpenFOAM's (Arrhenius 6715316); T evaluated here, 2.8e-12 (6715584)
            setHeldEnergyFresh(0);
            deviceThermoTBoundary(dbP_, dp_, dbHe_, th_.he, tc_, &th_.T, &TFixMask_, &TFixBnd_, TioHeld_);
            setHeldEnergyFresh(1);
            const bool haveInletValue = TFixBnd_.size() == static_cast<std::size_t>(dbHe_.n);
            inletOutletTK<<<nBlocks(dbHe_.n), TPB>>>(
                dbHe_.n,
                dbHe_.ioMask.data(),
                dbHe_.bcType.data(),
                dbHe_.faceCell.data(),
                th_.T.data(),
                haveInletValue ? TFixBnd_.data() : nullptr,
                TioHeld_.data());
            cudaCheck(cudaGetLastError(), "inletOutletT");
        }
